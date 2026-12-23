from __future__ import annotations

import csv
import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

REPO_DIR = Path(__file__).resolve().parent.parent.parent
STAGE11_DIR = REPO_DIR / "stages" / "stage11_upper_body"
STAGE12_DIR = REPO_DIR / "stages" / "stage12_push_dr"
OUT_DIR = Path(__file__).resolve().parent
STAGE11_RESULTS_PATH = REPO_DIR / "tests" / "stage11_stress_perturbation" / "results.json"

if str(STAGE11_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE11_DIR))

from envs.biped_14dof_walk_env import Biped14DofWalkEnv  # noqa: E402

RUN_DIR = STAGE12_DIR / "runs" / "20261223_push_dr_500k"
MODEL_PATH = RUN_DIR / "models" / "best_model.zip"
VECNORM_PATH = RUN_DIR / "models" / "vec_normalize.pkl"

TOTAL_STEPS = 500
DT = 0.02
PUSH_TIMES = [2.0, 5.0, 8.0]
PUSH_DUR = 0.15


def quat_to_roll_pitch_deg(quat: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


SCENARIOS: list[dict[str, Any]] = [
    {"id": "01_baseline", "group": "Baseline", "label": "Baseline (sin perturbaciones)", "record": True},
    {"id": "02_push_lat_2N", "group": "Push Lateral", "label": "Empujón lateral ±2 N", "push_axis": 1, "push_mag": 2.0, "record": True},
    {"id": "03_push_lat_4N", "group": "Push Lateral", "label": "Empujón lateral ±4 N", "push_axis": 1, "push_mag": 4.0, "record": True},
    {"id": "04_push_lat_6N", "group": "Push Lateral", "label": "Empujón lateral ±6 N", "push_axis": 1, "push_mag": 6.0, "record": True},
    {"id": "05_push_fb_2N", "group": "Push Frontal/Trasero", "label": "Empujón frontal/trasero ±2 N", "push_axis": 0, "push_mag": 2.0},
    {"id": "06_push_fb_4N", "group": "Push Frontal/Trasero", "label": "Empujón frontal/trasero ±4 N", "push_axis": 0, "push_mag": 4.0, "record": True},
    {"id": "07_push_fb_6N", "group": "Push Frontal/Trasero", "label": "Empujón frontal/trasero ±6 N", "push_axis": 0, "push_mag": 6.0, "record": True},
    {"id": "08_friction_0.4", "group": "Fricción", "label": "Fricción piso 0.4 (liso)", "friction": 0.4},
    {"id": "09_friction_0.6", "group": "Fricción", "label": "Fricción piso 0.6", "friction": 0.6},
    {"id": "10_friction_1.2", "group": "Fricción", "label": "Fricción piso 1.2 (goma)", "friction": 1.2},
    {"id": "11_imu_noise_0.5deg", "group": "IMU Ruido", "label": "Ruido IMU ±0.5°", "imu_noise_deg": 0.5},
    {"id": "12_imu_noise_1.0deg", "group": "IMU Ruido", "label": "Ruido IMU ±1.0°", "imu_noise_deg": 1.0},
    {"id": "13_obs_delay_1step", "group": "Latencia", "label": "Latencia obs 1 paso (20 ms)", "obs_delay": 1},
    {"id": "14_obs_delay_2step", "group": "Latencia", "label": "Latencia obs 2 pasos (40 ms)", "obs_delay": 2},
    {"id": "15_kp_rand_15pct", "group": "Actuadores", "label": "Variación kp ±15% servos", "kp_rand": 0.15},
]


def run_scenario(sc: dict[str, Any], model: PPO, renderer: mujoco.Renderer, cam: mujoco.MjvCamera) -> tuple[dict[str, Any], list[np.ndarray]]:
    rng = np.random.default_rng(42)

    def make_env():
        return Biped14DofWalkEnv(freeze_arms=True, arm_swing=True, reset_noise_scale=0.0, max_episode_steps=TOTAL_STEPS)

    venv = DummyVecEnv([make_env])
    venv = VecNormalize.load(str(VECNORM_PATH), venv)
    venv.training = False
    venv.norm_reward = False

    raw_env: Biped14DofWalkEnv = venv.venv.envs[0]
    m, d = raw_env.model, raw_env.data

    if "friction" in sc:
        m.geom_friction[raw_env.floor_geom_id, 0] = float(sc["friction"])
    if "kp_rand" in sc:
        scale = rng.uniform(1.0 - sc["kp_rand"], 1.0 + sc["kp_rand"], size=m.nu)
        m.actuator_gainprm[:, 0] *= scale
        m.actuator_biasprm[:, 1] *= scale

    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
    obs_norm = venv.reset()

    delay = int(sc.get("obs_delay", 0))
    obs_buf: deque[np.ndarray] = deque([obs_norm.copy() for _ in range(delay + 1)], maxlen=delay + 1)

    imu_noise_rad = math.radians(float(sc.get("imu_noise_deg", 0.0)))
    push_axis = sc.get("push_axis", None)
    push_mag = float(sc.get("push_mag", 0.0))
    push_signs = [1.0, -1.0, 1.0]

    rolls_abs, pitches_abs, vxs, slips, d_acts, taus_leg = [], [], [], [], [], []
    flight_steps = 0
    prev_a = np.zeros(raw_env.action_dim, dtype=np.float64)
    steps_done = 0
    fell = False
    frames: list[np.ndarray] = []
    rec_times: list[float | None] = [None, None, None]
    push_ended = [False, False, False]

    for step in range(TOTAL_STEPS):
        t = step * DT
        d.xfrc_applied[torso_id, :] = 0.0
        if push_axis is not None:
            for idx, tp in enumerate(PUSH_TIMES):
                if tp <= t < tp + PUSH_DUR:
                    d.xfrc_applied[torso_id, push_axis] = push_signs[idx] * push_mag
                elif t >= tp + PUSH_DUR:
                    push_ended[idx] = True

        obs_in = obs_buf[0].copy()
        if imu_noise_rad > 0.0:
            obs_in[0, 0:3] += rng.normal(0.0, imu_noise_rad * 2.0, size=3)
            obs_in[0, 3:6] += rng.normal(0.0, imu_noise_rad * 4.0, size=3)

        action, _ = model.predict(obs_in, deterministic=True)
        act_vec = np.asarray(action[0], dtype=np.float64)
        if step > 0:
            d_acts.append(float(np.mean(np.abs(act_vec - prev_a))))
        prev_a = act_vec.copy()

        obs_norm, _, dones, infos = venv.step(action)
        obs_buf.append(obs_norm.copy())
        steps_done += 1

        info = infos[0]
        r_deg, p_deg = quat_to_roll_pitch_deg(raw_env._sensor("imu_quat"))
        rolls_abs.append(abs(r_deg))
        pitches_abs.append(abs(p_deg))
        vxs.append(float(info["vx"]))

        lc = bool(info["left_contact"] > 0.5)
        rc = bool(info["right_contact"] > 0.5)
        if not lc and not rc:
            flight_steps += 1
        if lc:
            vl = raw_env._site_linear_velocity(raw_env.left_foot_site_id)
            slips.append(float(np.hypot(vl[0], vl[1])))
        if rc:
            vr = raw_env._site_linear_velocity(raw_env.right_foot_site_id)
            slips.append(float(np.hypot(vr[0], vr[1])))

        taus_leg.append(d.actuator_force[:10].copy())

        if push_axis is not None:
            for idx, tp in enumerate(PUSH_TIMES):
                if push_ended[idx] and rec_times[idx] is None:
                    if abs(r_deg) < 3.5 and abs(p_deg) < 4.5:
                        rec_times[idx] = round(max(0.0, t - (tp + PUSH_DUR)), 3)

        if sc.get("record", False) and (step % 2 == 0):
            cam.lookat[:] = [float(d.xpos[raw_env.pelvis_body_id, 0]), 0.0, 0.25]
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())

        if dones[0]:
            if steps_done < TOTAL_STEPS:
                fell = True
            break

    d.xfrc_applied[torso_id, :] = 0.0
    taus_arr = np.asarray(taus_leg, dtype=np.float64)
    valid_recs = [r for r in rec_times if r is not None]
    venv.close()

    return {
        "id": sc["id"],
        "group": sc["group"],
        "label": sc["label"],
        "steps": steps_done,
        "fell": fell,
        "status": "OK" if not fell else "CAÍDA",
        "recovery_mean_s": round(float(np.mean(valid_recs)), 3) if valid_recs else None,
        "roll_mean_deg": round(float(np.mean(rolls_abs)), 2),
        "roll_max_deg": round(float(np.max(rolls_abs)), 2),
        "pitch_mean_deg": round(float(np.mean(pitches_abs)), 2),
        "pitch_max_deg": round(float(np.max(pitches_abs)), 2),
        "vx_mean": round(float(np.mean(vxs)), 3),
        "dist_x": round(float(d.xpos[raw_env.pelvis_body_id, 0]), 3),
        "drift_y": round(float(abs(d.xpos[raw_env.pelvis_body_id, 1])), 3),
        "slip_mean": round(float(np.mean(slips)) if slips else 0.0, 4),
        "flight_pct": round(100.0 * flight_steps / max(1, steps_done), 2),
        "torque_rms": round(float(np.sqrt(np.mean(taus_arr**2))), 3),
        "sat_pct": round(float(np.mean(np.abs(taus_arr) >= 0.99 * 1.1) * 100.0), 2),
        "smoothness_da": round(float(np.mean(d_acts)) if d_acts else 0.0, 4),
    }, frames


def build_html(res12: list[dict[str, Any]], res11_map: dict[str, dict[str, Any]]) -> str:
    n_ok12 = sum(1 for r in res12 if not r["fell"])
    n_ok11 = sum(1 for r in res11_map.values() if not r["fell"])
    rows = []
    for r in res12:
        r11 = res11_map.get(r["id"])
        b12 = '<span class="ok">OK</span>' if not r["fell"] else '<span class="fail">CAÍDA</span>'
        b11 = (('<span class="ok">OK</span>' if not r11["fell"] else '<span class="fail">CAÍDA</span>') + f' ({r11["steps"]})') if r11 else "—"
        rec = f'{r["recovery_mean_s"]:.2f} s' if r["recovery_mean_s"] is not None else "—"
        rows.append(
            f"<tr><td><b>{r['label']}</b></td><td>{b11}</td><td>{b12} ({r['steps']}/500)</td>"
            f"<td>{rec}</td><td>{r['roll_max_deg']}°</td><td>{r['pitch_max_deg']}°</td>"
            f"<td>{r['vx_mean']}</td><td>{r['dist_x']} m</td><td>{r['drift_y']} m</td>"
            f"<td>{r['torque_rms']} N·m</td><td>{r['sat_pct']}%</td><td>{r['smoothness_da']}</td></tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Stage 12 Push-DR vs Stage 11</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
.cards {{ display: flex; gap: 16px; margin: 16px 0 24px; flex-wrap: wrap; }}
.card {{ background: #1e293b; padding: 14px 20px; border-radius: 10px; min-width: 180px; }}
.card .v {{ font-size: 24px; font-weight: 700; color: #38bdf8; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #0b1220; color: #94a3b8; }}
.ok {{ background: #166534; color: #dcfce7; padding: 2px 7px; border-radius: 4px; font-weight: 600; }}
.fail {{ background: #991b1b; color: #fee2e2; padding: 2px 7px; border-radius: 4px; font-weight: 600; }}
</style></head><body>
<h1>Comparativa Sim-to-Real: Stage 11 vs Stage 12 (Push + Domain Randomization)</h1>
<div class="cards">
  <div class="card"><div>Stage 11 (sin DR)</div><div class="v">{n_ok11} / 15</div></div>
  <div class="card"><div>Stage 12 (Push + DR)</div><div class="v" style="color:#22c55e">{n_ok12} / 15</div></div>
  <div class="card"><div>Robot</div><div class="v" style="font-size:15px">16 GDL + Braceo CPG</div></div>
</div>
<table>
<thead><tr>
<th>Escenario</th><th>Stage 11</th><th>Stage 12</th><th>Recup. Push</th>
<th>|Roll| máx</th><th>|Pitch| máx</th><th>vx (m/s)</th><th>Dist X</th><th>Deriva Y</th>
<th>Torque RMS</th><th>Sat %</th><th>|Δa|</th>
</tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></body></html>"""


def build_readme(res12: list[dict[str, Any]], res11_map: dict[str, dict[str, Any]]) -> str:
    n_ok12 = sum(1 for r in res12 if not r["fell"])
    n_ok11 = sum(1 for r in res11_map.values() if not r["fell"])
    lines = [
        "# Stage 12 (`stage12_push_dr`) — Comparativa de Estrés vs Stage 11",
        "",
        f"- **Stage 11 (sin DR):** **{n_ok11} / 15** escenarios superados",
        f"- **Stage 12 (Push + DR, +150k steps):** **{n_ok12} / 15** escenarios superados",
        "",
        "| Escenario | Stage 11 | Stage 12 | Recup. Push | `|Roll|` máx | `|Pitch|` máx | `vx` | Torque RMS | Sat % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res12:
        r11 = res11_map.get(r["id"])
        s11 = f"{r11['status']} ({r11['steps']})" if r11 else "—"
        rec = f"{r['recovery_mean_s']:.2f} s" if r["recovery_mean_s"] is not None else "—"
        lines.append(
            f"| {r['label']} | {s11} | **{r['status']}** ({r['steps']}/500) | {rec} | "
            f"{r['roll_max_deg']}° | {r['pitch_max_deg']}° | {r['vx_mean']} | {r['torque_rms']} N·m | {r['sat_pct']}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    res11_map = {}
    if STAGE11_RESULTS_PATH.exists():
        for item in json.loads(STAGE11_RESULTS_PATH.read_text(encoding="utf-8")):
            res11_map[item["id"]] = item

    model = PPO.load(str(MODEL_PATH))
    tmp_env = Biped14DofWalkEnv(freeze_arms=True, arm_swing=True)
    renderer = mujoco.Renderer(tmp_env.model, height=368, width=480)
    cam = mujoco.MjvCamera()
    cam.distance = 1.15
    cam.azimuth = 135
    cam.elevation = -15

    results, all_frames = [], []
    for sc in SCENARIOS:
        res, frames = run_scenario(sc, model, renderer, cam)
        results.append(res)
        all_frames.extend(frames)
        r11 = res11_map.get(res["id"])
        s11 = f"{r11['status']}({r11['steps']})" if r11 else "-"
        print(
            f"[{res['status']:5s}] {res['id']:20s} | st11={s11:10s} -> st12={res['steps']:3d}/500 | "
            f"vx={res['vx_mean']:.3f} | roll={res['roll_max_deg']:5.2f}° | pitch={res['pitch_max_deg']:5.2f}° | sat={res['sat_pct']:5.2f}%"
        )

    renderer.close()
    tmp_env.close()

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    (OUT_DIR / "reporte_stage12.html").write_text(build_html(results, res11_map), encoding="utf-8")
    (OUT_DIR / "README.md").write_text(build_readme(results, res11_map), encoding="utf-8")
    if all_frames:
        imageio.mimsave(str(OUT_DIR / "stress_test_10s.mp4"), all_frames, fps=25)
    print(f"\n[DONE] Guardado todo en {OUT_DIR}")


if __name__ == "__main__":
    main()
