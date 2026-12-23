from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

REPO_DIR = Path(__file__).resolve().parent.parent.parent
STAGE13_DIR = REPO_DIR / "stages" / "stage13_stack3_dr"
OUT_DIR = Path(__file__).resolve().parent
if str(STAGE13_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE13_DIR))

from envs.biped_16dof_hybrid_env import (  # noqa: E402
    Biped16DofHybridWalkEnv,
    MG996R_IDX,
    SG92R_IDX,
)

RUN_DIR = STAGE13_DIR / "runs" / "20261223_stack3_hybrid_800k"
MODEL_PATH = RUN_DIR / "models" / "best_model.zip"
VECNORM_PATH = RUN_DIR / "models" / "vec_normalize.pkl"


def quat_to_roll_pitch_deg(quat: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


def main() -> None:
    venv = DummyVecEnv([lambda: Biped16DofHybridWalkEnv(reset_noise_scale=0.0, max_episode_steps=500)])
    venv = VecNormalize.load(str(VECNORM_PATH), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(str(MODEL_PATH), env=venv)

    raw_env: Biped16DofHybridWalkEnv = venv.venv.envs[0]
    m, d = raw_env.model, raw_env.data
    renderer = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.distance = 1.15
    cam.azimuth = 135
    cam.elevation = -15

    obs = venv.reset()
    ep_ret, steps, fell = 0.0, 0, False
    rolls, pitches, vxs, zs, lz, rz, slips, d_acts = [], [], [], [], [], [], [], []
    taus_all, frames = [], []
    flight_steps = 0
    prev_a = np.zeros(raw_env.action_dim, dtype=np.float64)

    for step in range(500):
        action, _ = model.predict(obs, deterministic=True)
        act_vec = np.asarray(action[0], dtype=np.float64)
        if step > 0:
            d_acts.append(float(np.mean(np.abs(act_vec - prev_a))))
        prev_a = act_vec.copy()

        obs, rew, done, info = venv.step(action)
        ep_ret += float(rew[0])
        steps += 1
        inf = info[0]

        r_deg, p_deg = quat_to_roll_pitch_deg(raw_env._sensor("imu_quat"))
        rolls.append(abs(r_deg))
        pitches.append(abs(p_deg))
        vxs.append(float(inf["vx"]))
        zs.append(float(inf["pelvis_z"]))
        lz.append(float(inf["left_foot_z"]))
        rz.append(float(inf["right_foot_z"]))
        taus_all.append(d.actuator_force.copy())

        lc, rc = inf["left_contact"] > 0.5, inf["right_contact"] > 0.5
        if not lc and not rc:
            flight_steps += 1
        if lc:
            vl = raw_env._site_linear_velocity(raw_env.left_foot_site_id)
            slips.append(float(np.hypot(vl[0], vl[1])))
        if rc:
            vr = raw_env._site_linear_velocity(raw_env.right_foot_site_id)
            slips.append(float(np.hypot(vr[0], vr[1])))

        cam.lookat[:] = [float(d.xpos[raw_env.pelvis_body_id, 0]), 0.0, 0.25]
        renderer.update_scene(d, camera=cam)
        frames.append(renderer.render().copy())

        if done[0]:
            if steps < 500:
                fell = True
            break

    renderer.close()
    taus = np.asarray(taus_all, dtype=np.float64)
    tau_mg = taus[:, MG996R_IDX]
    tau_sg = taus[:, SG92R_IDX]

    metrics = {
        "status": "OK" if not fell else "CAÍDA",
        "steps": steps,
        "return": round(ep_ret, 2),
        "dist_x_m": round(float(d.xpos[raw_env.pelvis_body_id, 0]), 3),
        "drift_y_m": round(float(abs(d.xpos[raw_env.pelvis_body_id, 1])), 3),
        "vx_mean_mps": round(float(np.mean(vxs)), 3),
        "pelvis_z_mean_m": round(float(np.mean(zs)), 3),
        "pelvis_z_min_m": round(float(np.min(zs)), 3),
        "roll_mean_deg": round(float(np.mean(rolls)), 2),
        "roll_max_deg": round(float(np.max(rolls)), 2),
        "pitch_mean_deg": round(float(np.mean(pitches)), 2),
        "pitch_max_deg": round(float(np.max(pitches)), 2),
        "clearance_max_l_cm": round(float(np.max(lz) * 100.0), 2),
        "clearance_max_r_cm": round(float(np.max(rz) * 100.0), 2),
        "flight_pct": round(100.0 * flight_steps / max(1, steps), 2),
        "slip_mean_mps": round(float(np.mean(slips)) if slips else 0.0, 4),
        "mg996r_torque_rms_nm": round(float(np.sqrt(np.mean(tau_mg**2))), 3),
        "mg996r_torque_max_nm": round(float(np.max(np.abs(tau_mg))), 3),
        "mg996r_sat_pct": round(float(np.mean(np.abs(tau_mg) >= 0.99 * 0.70) * 100.0), 2),
        "sg92r_torque_rms_nm": round(float(np.sqrt(np.mean(tau_sg**2))), 3),
        "sg92r_torque_max_nm": round(float(np.max(np.abs(tau_sg))), 3),
        "sg92r_sat_pct": round(float(np.mean(np.abs(tau_sg) >= 0.99 * 0.18) * 100.0), 2),
        "smoothness_da": round(float(np.mean(d_acts)) if d_acts else 0.0, 4),
    }

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT_DIR / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        w.writeheader()
        w.writerow(metrics)
    imageio.mimsave(str(OUT_DIR / "benchmark_10s.mp4"), frames, fps=50)

    readme = f"""# Stage 13 (`stage13_stack3_walk`) — Benchmark 10 s (16 GDL Híbrido MG996R + SG92R)

- **Modelo:** `{MODEL_PATH}`
- **Hardware:** 10× MG996R (`±0.70 N·m`, `5 rad/s`) + 6× SG92R (`±0.18 N·m`, `7 rad/s`), `kp=12.0`, `stack=3` (`150D` obs), `action_scale` selectivo.

| Métrica | Valor |
|---|---:|
| **Supervivencia** | **{metrics['status']} ({metrics['steps']}/500)** |
| **Return** | `{metrics['return']}` |
| **Distancia X / Deriva Y** | `{metrics['dist_x_m']} m` / `{metrics['drift_y_m']} m` |
| **Velocidad media `vx`** | `{metrics['vx_mean_mps']} m/s` (obj `0.15 m/s`) |
| **`|Roll|` (media / máx)** | `{metrics['roll_mean_deg']}°` / `{metrics['roll_max_deg']}°` |
| **`|Pitch|` (media / máx)** | `{metrics['pitch_mean_deg']}°` / `{metrics['pitch_max_deg']}°` |
| **Despeje máx L / R** | `{metrics['clearance_max_l_cm']} cm` / `{metrics['clearance_max_r_cm']} cm` |
| **Vuelo / Slip** | `{metrics['flight_pct']}%` / `{metrics['slip_mean_mps']} m/s` |
| **MG996R (`±0.70 N·m`) RMS / Pico / Sat** | `{metrics['mg996r_torque_rms_nm']}` / `{metrics['mg996r_torque_max_nm']} N·m` (**`{metrics['mg996r_sat_pct']}%`**) |
| **SG92R (`±0.18 N·m`) RMS / Pico / Sat** | `{metrics['sg92r_torque_rms_nm']}` / `{metrics['sg92r_torque_max_nm']} N·m` (**`{metrics['sg92r_sat_pct']}%`**) |
| **Suavidad `mean |Δa|`** | `{metrics['smoothness_da']}` |
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Stage 13 Hybrid Walk 10s</title>
<style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px}}
table{{border-collapse:collapse;width:540px;background:#1e293b;border-radius:8px;overflow:hidden}}
th,td{{padding:9px 14px;border-bottom:1px solid #334155}}th{{text-align:left;color:#94a3b8}}td{{text-align:right;font-weight:600}}</style>
</head><body><h1>Stage 13 — Caminata 10 s (16 GDL Híbrido MG996R + SG92R, Stack=3)</h1>
<table>
<tr><th>Supervivencia</th><td>{metrics['status']} ({metrics['steps']}/500)</td></tr>
<tr><th>Return</th><td>{metrics['return']}</td></tr>
<tr><th>Distancia X / Deriva Y</th><td>{metrics['dist_x_m']} m / {metrics['drift_y_m']} m</td></tr>
<tr><th>Velocidad media vx</th><td>{metrics['vx_mean_mps']} m/s</td></tr>
<tr><th>|Roll| media / máx</th><td>{metrics['roll_mean_deg']}° / {metrics['roll_max_deg']}°</td></tr>
<tr><th>|Pitch| media / máx</th><td>{metrics['pitch_mean_deg']}° / {metrics['pitch_max_deg']}°</td></tr>
<tr><th>Despeje máx L / R</th><td>{metrics['clearance_max_l_cm']} / {metrics['clearance_max_r_cm']} cm</td></tr>
<tr><th>Vuelo / Slip</th><td>{metrics['flight_pct']}% / {metrics['slip_mean_mps']} m/s</td></tr>
<tr><th>MG996R (±0.70 N·m) RMS / Sat</th><td>{metrics['mg996r_torque_rms_nm']} N·m / {metrics['mg996r_sat_pct']}%</td></tr>
<tr><th>SG92R (±0.18 N·m) RMS / Sat</th><td>{metrics['sg92r_torque_rms_nm']} N·m / {metrics['sg92r_sat_pct']}%</td></tr>
<tr><th>Suavidad mean |Δa|</th><td>{metrics['smoothness_da']}</td></tr>
</table></body></html>"""
    (OUT_DIR / "reporte_stage13_walk.html").write_text(html, encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    venv.close()


if __name__ == "__main__":
    main()
