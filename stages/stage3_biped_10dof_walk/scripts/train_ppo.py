from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

STAGE_DIR = Path(__file__).resolve().parent.parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from envs.biped_10dof_walk_env import Biped10DofWalkEnv, DEFAULT_TORQUE_LIMIT  # noqa: E402


class SaveVecNormalizeCallback(BaseCallback):
    """Guarda vec_normalize.pkl cuando EvalCallback encuentra un nuevo mejor modelo."""

    def __init__(self, save_path: Path, train_env: VecNormalize, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_path = save_path
        self.train_env = train_env

    def _on_step(self) -> bool:
        self.train_env.save(str(self.save_path))
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrenamiento PPO de caminata (CPG + residual) para bipedo 10 GDL"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Nombre de la corrida dentro de stage3_biped_10dof_walk/runs/",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=250_000,
        help="Pasos totales de entrenamiento (default: 250000)",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Cantidad de entornos paralelos (default: 4)",
    )
    parser.add_argument(
        "--torque-limit",
        type=float,
        default=DEFAULT_TORQUE_LIMIT,
        help="Limite de torque de actuadores en N*m (default: 1.1)",
    )
    parser.add_argument(
        "--gait-freq",
        type=float,
        default=1.0,
        help="Frecuencia del CPG en Hz (default: 1.0)",
    )
    parser.add_argument(
        "--target-vx",
        type=float,
        default=0.15,
        help="Velocidad objetivo hacia adelante en m/s (default: 0.15)",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=15_000,
        help="Frecuencia de evaluacion en timesteps totales (default: 15000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_name = args.run_name or f"ppo_walk_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = STAGE_DIR / "runs" / run_name
    tb_dir = run_dir / "tb"
    run_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = {
        "torque_limit": args.torque_limit,
        "gait_freq": args.gait_freq,
        "target_vx": args.target_vx,
    }
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv

    train_env = make_vec_env(
        Biped10DofWalkEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
        vec_env_cls=vec_cls,
    )
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = make_vec_env(
        Biped10DofWalkEnv,
        n_envs=1,
        seed=args.seed + 1000,
        env_kwargs={**env_kwargs, "reset_noise_scale": 0.01},
        vec_env_cls=DummyVecEnv,
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False

    vecnorm_path = run_dir / "vec_normalize.pkl"
    save_vecnorm_cb = SaveVecNormalizeCallback(
        save_path=vecnorm_path, train_env=train_env
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir),
        log_path=str(run_dir / "eval_logs"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vecnorm_cb,
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048 // args.n_envs if args.n_envs <= 4 else 512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [128, 128]},
        tensorboard_log=str(tb_dir),
        seed=args.seed,
        verbose=1,
    )

    print(f"[INFO] Iniciando entrenamiento en: {run_dir}")
    print(
        f"[INFO] torque_limit = +/-{args.torque_limit} N*m | n_envs = {args.n_envs} | "
        f"gait_freq = {args.gait_freq} Hz | target_vx = {args.target_vx} m/s"
    )

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=eval_callback,
            tb_log_name="PPO",
            progress_bar=False,
        )
    finally:
        model.save(str(run_dir / "final_model"))
        train_env.save(str(vecnorm_path))
        train_env.close()
        eval_env.close()
        print(f"[INFO] Guardado final_model.zip y vec_normalize.pkl en: {run_dir}")


if __name__ == "__main__":
    main()
