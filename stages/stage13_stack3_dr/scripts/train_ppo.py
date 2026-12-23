from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

STAGE_DIR = Path(__file__).resolve().parent.parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from envs.biped_16dof_hybrid_env import Biped16DofHybridWalkEnv  # noqa: E402


class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_path: Path, train_env: VecNormalize) -> None:
        super().__init__(verbose=0)
        self.save_path = save_path
        self.train_env = train_env

    def _on_step(self) -> bool:
        self.train_env.save(str(self.save_path))
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default="20261223_stack3_hybrid_800k")
    parser.add_argument("--total-timesteps", type=int, default=800_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = STAGE_DIR / "runs" / args.run_name
    models_dir = run_dir / "models"
    ckpt_dir = models_dir / "checkpoints"
    logs_dir = run_dir / "logs"
    tb_dir = logs_dir / "tb"
    eval_dir = logs_dir / "eval_logs"
    for d in (models_dir, ckpt_dir, tb_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_vec = make_vec_env(
        Biped16DofHybridWalkEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
    )
    train_env = VecNormalize(train_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_vec = DummyVecEnv([lambda: Biped16DofHybridWalkEnv(reset_noise_scale=0.0)])
    eval_env = VecNormalize(eval_vec, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=args.lr,
        n_steps=2048 // args.n_envs,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(tb_dir),
        seed=args.seed,
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir),
        log_path=str(eval_dir),
        eval_freq=max(1, 20_000 // args.n_envs),
        n_eval_episodes=3,
        deterministic=True,
        callback_on_new_best=SaveVecNormalizeCallback(models_dir / "vec_normalize.pkl", train_env),
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(1, 200_000 // args.n_envs),
        save_path=str(ckpt_dir),
        name_prefix="stage13_hybrid",
        save_vecnormalize=True,
    )

    print(f"[INFO] Entrenando Stage 13 Clean Walk (16D hybrid MG996R+SG92R, stack=3, 150D obs, kp=12, NO DR) en {run_dir}")
    model.learn(total_timesteps=args.total_timesteps, callback=CallbackList([eval_cb, ckpt_cb]), tb_log_name="PPO_stage13_hybrid")

    model.save(str(models_dir / "final_model.zip"))
    if not (models_dir / "vec_normalize.pkl").exists():
        train_env.save(str(models_dir / "vec_normalize.pkl"))

    train_env.close()
    eval_env.close()
    print(f"[DONE] Guardado en {models_dir}")


if __name__ == "__main__":
    main()
