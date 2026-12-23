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
STAGES_DIR = STAGE_DIR.parent
REPO_DIR = STAGES_DIR.parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from envs.biped_16dof_push_dr_env import (  # noqa: E402
    Biped14DofWalkEnv as Biped10DofWalkEnv,
    DEFAULT_ACTION_SCALE,
    DEFAULT_TORQUE_LIMIT,
)

DEFAULT_INIT_MODEL = (
    STAGES_DIR
    / "stage11_upper_body"
    / "runs"
    / "20261223_16dof_arm_swing_100k"
    / "models"
    / "best_model.zip"
)
DEFAULT_INIT_VECNORM = (
    STAGES_DIR
    / "stage11_upper_body"
    / "runs"
    / "20261223_16dof_arm_swing_100k"
    / "models"
    / "vec_normalize.pkl"
)


class SaveVecNormalizeCallback(BaseCallback):
    """Guarda vec_normalize.pkl en models/ cuando EvalCallback encuentra nuevo mejor modelo."""

    def __init__(self, save_path: Path, train_env: VecNormalize, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_path = save_path
        self.train_env = train_env

    def _on_step(self) -> bool:
        self.train_env.save(str(self.save_path))
        return True


def parse_args() -> argparse.Namespace:
    default_run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_push_dr"
    parser = argparse.ArgumentParser(
        description="Fine-tuning PPO Stage 12 Push + Domain Randomization (16 GDL + braceo CPG)"
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=default_run_name,
        help="Nombre de la corrida dentro de stage10_soft_kp/runs/",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=1_000_000,
        help="Pasos de fine-tuning (default: 1000000)",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=2,
        help="Entornos paralelos con SubprocVecEnv (default: 2)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Learning rate para fine-tuning (default: 5e-5)",
    )
    parser.add_argument(
        "--torque-limit",
        type=float,
        default=DEFAULT_TORQUE_LIMIT,
        help="Limite de torque en N*m (default: 1.1)",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=DEFAULT_ACTION_SCALE,
        help="Escala de accion residual en rad (default: 0.15)",
    )
    parser.add_argument(
        "--init-model",
        type=str,
        default=str(DEFAULT_INIT_MODEL),
        help="Checkpoint base solo lectura (.zip)",
    )
    parser.add_argument(
        "--init-vecnorm",
        type=str,
        default=str(DEFAULT_INIT_VECNORM),
        help="VecNormalize base solo lectura (.pkl)",
    )
    parser.add_argument("--eval-freq", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    init_model_path = Path(args.init_model)
    init_vecnorm_path = Path(args.init_vecnorm)
    if not init_model_path.exists():
        raise FileNotFoundError(f"No se encontro checkpoint base: {init_model_path}")
    if not init_vecnorm_path.exists():
        raise FileNotFoundError(f"No se encontro VecNormalize base: {init_vecnorm_path}")

    run_dir = STAGE_DIR / "runs" / args.run_name
    models_dir = run_dir / "models"
    logs_dir = run_dir / "logs"
    tb_dir = logs_dir / "tb"
    eval_logs_dir = logs_dir / "eval_logs"
    media_dir = run_dir / "media"
    for d in (models_dir, tb_dir, eval_logs_dir, media_dir):
        d.mkdir(parents=True, exist_ok=True)

    env_kwargs = {
        "torque_limit": args.torque_limit,
        "action_scale": args.action_scale,
    }
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv

    raw_train_env = make_vec_env(
        Biped10DofWalkEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
        vec_env_cls=vec_cls,
    )
    train_env = VecNormalize.load(str(init_vecnorm_path), raw_train_env)
    train_env.training = True
    train_env.norm_reward = True

    raw_eval_env = make_vec_env(
        Biped10DofWalkEnv,
        n_envs=1,
        seed=args.seed + 1000,
        env_kwargs={**env_kwargs, "reset_noise_scale": 0.01},
        vec_env_cls=DummyVecEnv,
    )
    eval_env = VecNormalize.load(str(init_vecnorm_path), raw_eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    vecnorm_out_path = models_dir / "vec_normalize.pkl"
    save_vecnorm_cb = SaveVecNormalizeCallback(
        save_path=vecnorm_out_path, train_env=train_env
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir),
        log_path=str(eval_logs_dir),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vecnorm_cb,
    )

    model = PPO.load(
        str(init_model_path),
        env=train_env,
        tensorboard_log=str(tb_dir),
        learning_rate=args.lr,
        device="cpu",
    )
    model.lr_schedule = lambda _: args.lr

    print(f"[INFO] Fine-tuning Stage 10 Soft KP (kp=8.4, kv=0.55, action_scale={args.action_scale}) en: {run_dir}")
    print(f"[INFO] Base (solo lectura): {init_model_path}")
    print(f"[INFO] n_envs = {args.n_envs} ({vec_cls.__name__}) | lr = {args.lr} | steps = {args.total_timesteps}")

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=eval_callback,
            tb_log_name="PPO_stage10_soft_kp",
            reset_num_timesteps=True,
            progress_bar=False,
        )
    finally:
        model.save(str(models_dir / "final_model"))
        if not vecnorm_out_path.exists():
            train_env.save(str(vecnorm_out_path))
        train_env.close()
        eval_env.close()
        print(f"[INFO] Guardado final_model.zip y vec_normalize.pkl en: {models_dir}")


if __name__ == "__main__":
    main()
