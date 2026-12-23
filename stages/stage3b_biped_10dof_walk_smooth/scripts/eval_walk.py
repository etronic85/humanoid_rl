from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

STAGE_DIR = Path(__file__).resolve().parent.parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from envs.biped_10dof_walk_env import Biped10DofWalkEnv, DEFAULT_TORQUE_LIMIT  # noqa: E402


def resolve_run_dir(run_dir_arg: str | None) -> Path:
    if run_dir_arg is not None:
        p = Path(run_dir_arg)
        if not p.is_absolute():
            p = STAGE_DIR / p
        if not p.exists():
            raise FileNotFoundError(f"No existe el directorio de corrida: {p}")
        return p

    runs_root = STAGE_DIR / "runs"
    if not runs_root.exists():
        raise FileNotFoundError(f"No existe la carpeta de corridas: {runs_root}")
    candidates = sorted(
        [d for d in runs_root.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No hay corridas guardadas en: {runs_root}")
    return candidates[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluacion interactiva en visor MuJoCo de caminata bipedo 10 GDL"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Ruta a la corrida (default: la mas reciente en runs/)",
    )
    parser.add_argument(
        "--use-best",
        action="store_true",
        help="Cargar best_model.zip en lugar de final_model.zip",
    )
    parser.add_argument(
        "--infinite",
        action="store_true",
        help="Ejecutar episodios de forma indefinida hasta cerrar el visor",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Cantidad de episodios si no se usa --infinite (default: 5)",
    )
    parser.add_argument(
        "--torque-limit",
        type=float,
        default=DEFAULT_TORQUE_LIMIT,
        help="Limite de torque de actuadores en N*m (default: 1.1)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Desactivar camara de seguimiento automatico de la pelvis",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Usar politica estocastica en lugar de determinista",
    )
    parser.add_argument(
        "--slow-mo",
        type=float,
        default=1.0,
        help="Factor de velocidad de reproduccion (ej. 0.5 = mitad de velocidad)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args.run_dir)

    model_name = "best_model.zip" if args.use_best else "final_model.zip"
    model_path = run_dir / model_name
    if not model_path.exists():
        fallback = run_dir / ("final_model.zip" if args.use_best else "best_model.zip")
        if fallback.exists():
            print(f"[WARN] No se encontro {model_name}, usando {fallback.name}")
            model_path = fallback
        else:
            raise FileNotFoundError(f"No se encontro modelo en: {run_dir}")

    vecnorm_path = run_dir / "vec_normalize.pkl"

    raw_env = Biped10DofWalkEnv(
        torque_limit=args.torque_limit,
        max_episode_steps=None if args.infinite else 500,
        reset_noise_scale=0.01,
    )
    vec_env = DummyVecEnv([lambda: raw_env])

    if vecnorm_path.exists():
        vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"[INFO] VecNormalize cargado desde: {vecnorm_path}")
    else:
        print("[WARN] No se encontro vec_normalize.pkl; evaluando sin normalizacion.")

    model = PPO.load(str(model_path), env=vec_env)
    print(f"[INFO] Modelo cargado: {model_path}")
    print(
        f"[INFO] torque_limit = +/-{args.torque_limit} N*m | "
        f"infinite = {args.infinite} | track_cam = {not args.no_track}"
    )

    obs = vec_env.reset()
    ep = 0
    ep_reward = 0.0
    ep_steps = 0
    ep_vx_list: list[float] = []

    step_dt = raw_env.dt / max(args.slow_mo, 1e-3)

    with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
        if not args.no_track:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = raw_env.pelvis_body_id
            viewer.cam.distance = 1.2
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15

        while viewer.is_running():
            t0 = time.perf_counter()
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, rewards, dones, infos = vec_env.step(action)
            ep_reward += float(rewards[0])
            ep_steps += 1
            ep_vx_list.append(float(infos[0].get("vx", 0.0)))

            viewer.sync()

            if dones[0]:
                ep += 1
                mean_vx = float(np.mean(ep_vx_list)) if ep_vx_list else 0.0
                print(
                    f"[EP {ep}] steps={ep_steps} | return={ep_reward:.2f} | "
                    f"mean_vx={mean_vx:.3f} m/s | pelvis_x={infos[0].get('pelvis_x', 0.0):.2f} m"
                )
                ep_reward = 0.0
                ep_steps = 0
                ep_vx_list.clear()
                if not args.infinite and ep >= args.episodes:
                    break

            elapsed = time.perf_counter() - t0
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)

    vec_env.close()


if __name__ == "__main__":
    main()
