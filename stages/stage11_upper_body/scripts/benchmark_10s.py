from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

STAGE_DIR = Path(__file__).resolve().parent.parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from envs.biped_14dof_walk_env import (  # noqa: E402
    Biped14DofWalkEnv as Biped10DofWalkEnv,
    DEFAULT_ACTION_SCALE,
    DEFAULT_TORQUE_LIMIT,
)


def quat_to_roll_pitch_deg(quat: np.ndarray) -> tuple[float, float]:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    return math.degrees(roll), math.degrees(pitch)


def _find_model_in_run(run_dir: Path, use_best: bool) -> tuple[Path, Path | None]:
    names = ["best_model.zip", "final_model.zip"] if use_best else ["final_model.zip", "best_model.zip"]
    search_dirs = [run_dir / "models", run_dir]
    model_path: Path | None = None
    vecnorm_path: Path | None = None

    for d in search_dirs:
        if model_path is None:
            for n in names:
                cand = d / n
                if cand.exists():
                    model_path = cand
                    break
        if vecnorm_path is None:
            for vn in ("vec_normalize.pkl", "vecnormalize.pkl"):
                cand = d / vn
                if cand.exists():
                    vecnorm_path = cand
                    break

    if model_path is None:
        raise FileNotFoundError(f"No se encontro modelo en: {run_dir} ni en {run_dir / 'models'}")
    return model_path, vecnorm_path


def resolve_run_and_model(
    args: argparse.Namespace,
) -> tuple[Path, Path | None, Path | None]:
    if args.open_loop:
        out_dir = (
            Path(args.output_dir)
            if args.output_dir
            else STAGE_DIR / "runs" / "open_loop_baseline"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir, None, None

    if args.model_path is not None:
        model_path = Path(args.model_path)
        if not model_path.is_absolute():
            model_path = STAGE_DIR / model_path
        if not model_path.exists():
            raise FileNotFoundError(f"No existe el modelo: {model_path}")
        run_dir = model_path.parent.parent if model_path.parent.name == "models" else model_path.parent
        vecnorm_path = None
        for d in (model_path.parent, run_dir):
            for vn in ("vec_normalize.pkl", "vecnormalize.pkl"):
                if (d / vn).exists():
                    vecnorm_path = d / vn
                    break
            if vecnorm_path is not None:
                break
    else:
        if args.run_dir is not None:
            run_dir = Path(args.run_dir)
            if not run_dir.is_absolute():
                run_dir = STAGE_DIR / run_dir
        else:
            runs_root = STAGE_DIR / "runs"
            candidates = sorted(
                [d for d in runs_root.iterdir() if d.is_dir()],
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise FileNotFoundError(f"No se encontraron corridas en: {runs_root}")
            run_dir = candidates[0]

        if not run_dir.exists():
            raise FileNotFoundError(f"No existe el directorio de corrida: {run_dir}")
        model_path, vecnorm_path = _find_model_in_run(run_dir, args.use_best)

    out_dir = Path(args.output_dir) if args.output_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, model_path, vecnorm_path


def _svg_line_chart(
    title: str,
    ts: list[float],
    series: list[tuple[str, list[float], str]],
    y_unit: str,
    ref_line: tuple[float, str] | None = None,
    width: int = 560,
    height: int = 210,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 16, 28, 28
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_y = [v for _, vals, _ in series for v in vals]
    if ref_line is not None:
        all_y.append(ref_line[0])
    y_min = min(all_y) if all_y else 0.0
    y_max = max(all_y) if all_y else 1.0
    if abs(y_max - y_min) < 1e-6:
        y_min -= 0.5
        y_max += 0.5
    margin = 0.08 * (y_max - y_min)
    y_min -= margin
    y_max += margin

    t_max = max(ts) if ts else 10.0

    def sx(t: float) -> float:
        return pad_l + (t / max(t_max, 1e-6)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h

    lines_svg = []
    for frac in (0.0, 0.5, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        lines_svg.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            f'stroke="#2a3441" stroke-dasharray="3,3"/>'
        )
        lines_svg.append(
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="10" '
            f'text-anchor="end">{yv:.2f}</text>'
        )

    if ref_line is not None:
        ry = sy(ref_line[0])
        lines_svg.append(
            f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{width - pad_r}" y2="{ry:.1f}" '
            f'stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )

    legend_items = []
    for idx, (label, vals, color) in enumerate(series):
        pts = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in zip(ts, vals))
        lines_svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>'
        )
        lx = pad_l + idx * 125
        legend_items.append(
            f'<rect x="{lx}" y="{height - 14}" width="10" height="4" fill="{color}"/>'
            f'<text x="{lx + 14}" y="{height - 9}" fill="#cbd5e1" font-size="10">{label}</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#111827"/>'
        f'<text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">'
        f'{title} ({y_unit})</text>'
        + "".join(lines_svg)
        + "".join(legend_items)
        + "</svg>"
    )


def write_html_report(
    html_path: Path,
    results: dict[str, Any],
    series: dict[str, list[float]],
    video_name: str | None,
) -> None:
    s = results["survival"]
    p = results["progress"]
    st = results["stability"]
    gc = results["gait_contact"]
    ac = results["actuators"]
    ts = series["t"]

    chart_vx = _svg_line_chart(
        "Velocidad hacia adelante (vx)",
        ts,
        [("vx", series["vx"], "#38bdf8")],
        "m/s",
        ref_line=(p["target_vx_mps"], "obj"),
    )
    chart_z = _svg_line_chart(
        "Altura de pelvis (z)",
        ts,
        [("pelvis_z", series["z"], "#34d399")],
        "m",
    )
    chart_ang = _svg_line_chart(
        "Estabilidad IMU (Roll / Pitch)",
        ts,
        [("roll", series["roll"], "#f472b6"), ("pitch", series["pitch"], "#a78bfa")],
        "deg",
    )
    chart_feet = _svg_line_chart(
        "Despeje de pies (z)",
        ts,
        [
            ("pie izq", [v * 100.0 for v in series["lz"]], "#22d3ee"),
            ("pie der", [v * 100.0 for v in series["rz"]], "#fb923c"),
        ],
        "cm",
    )

    video_html = (
        f"""
        <section class="card">
          <h2>Video de simulacion (10 s @ 50 Hz)</h2>
          <video controls loop autoplay muted playsinline style="width:100%;max-width:720px;border-radius:8px;display:block;margin:0 auto;">
            <source src="{video_name}" type="video/mp4">
            Tu navegador no soporta reproduccion MP4.
          </video>
        </section>
        """
        if video_name
        else ""
    )

    status_color = "#22c55e" if s["completed_10s"] else "#ef4444"
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Benchmark 10s - Stage 10 Soft KP</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .subtitle {{ color: #94a3b8; margin: 0 0 20px; font-size: 14px; }}
    .grid-kpi {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .kpi {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 14px; }}
    .kpi .label {{ font-size: 12px; color: #94a3b8; }}
    .kpi .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
    .card h2 {{ margin: 0 0 12px; font-size: 16px; color: #f8fafc; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; }}
    .chart-svg {{ width: 100%; height: auto; border: 1px solid #1f2937; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #1f2937; }}
    th {{ color: #94a3b8; font-weight: 600; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Benchmark 10s — Bipedo 10 GDL (Stage 10 Soft KP)</h1>
    <p class="subtitle">Modo: <b>{results['mode']}</b> | kp={results['kp']:.2f}, kv={results['kv']:.2f}, action_scale={results['action_scale_rad']:.2f} rad | Torque limite: &plusmn;{results['torque_limit_nm']:.2f} N&middot;m</p>

    <div class="grid-kpi">
      <div class="kpi"><div class="label">Supervivencia</div><div class="value" style="color:{status_color}">{s['status']}</div></div>
      <div class="kpi"><div class="label">Distancia X</div><div class="value">{p['distance_x_m']:+.3f} m</div></div>
      <div class="kpi"><div class="label">Velocidad media vx</div><div class="value">{p['mean_vx_mps']:+.3f} m/s</div></div>
      <div class="kpi"><div class="label">Fase de vuelo</div><div class="value">{gc['flight_pct']:.1f}%</div></div>
      <div class="kpi"><div class="label">Torque RMS / Pico</div><div class="value">{ac['torque_rms_nm']:.2f} / {ac['torque_peak_nm']:.2f} N&middot;m</div></div>
      <div class="kpi"><div class="label">Saturacion</div><div class="value">{ac['torque_saturation_pct']:.1f}%</div></div>
    </div>

    {video_html}

    <section class="card">
      <h2>Series de tiempo (10 s)</h2>
      <div class="charts">
        {chart_vx}
        {chart_z}
        {chart_ang}
        {chart_feet}
      </div>
    </section>

    <section class="card">
      <h2>Detalle de metricas</h2>
      <table>
        <tr><th>Categoria</th><th>Metrica</th><th>Valor</th></tr>
        <tr><td>Supervivencia</td><td>Pasos completados / Return</td><td>{s['steps_completed']}/500 ({s['duration_s']:.2f} s) | Return {s['total_reward']:.2f}</td></tr>
        <tr><td>Estabilidad</td><td>Altura pelvis z (media / min)</td><td>{st['pelvis_z_mean_m']:.3f} m / {st['pelvis_z_min_m']:.3f} m</td></tr>
        <tr><td>Estabilidad</td><td>|Roll| (media / max)</td><td>{st['roll_abs_mean_deg']:.2f}&deg; / {st['roll_abs_max_deg']:.2f}&deg;</td></tr>
        <tr><td>Estabilidad</td><td>|Pitch| (media / max)</td><td>{st['pitch_abs_mean_deg']:.2f}&deg; / {st['pitch_abs_max_deg']:.2f}&deg;</td></tr>
        <tr><td>Marcha</td><td>Despeje max pie izq / der</td><td>{gc['left_foot_z_max_cm']:.2f} cm / {gc['right_foot_z_max_cm']:.2f} cm</td></tr>
        <tr><td>Marcha</td><td>Apoyo doble / simple / vuelo</td><td>{gc['double_support_pct']:.1f}% / {gc['single_support_pct']:.1f}% / {gc['flight_pct']:.1f}%</td></tr>
        <tr><td>Contacto</td><td>Deslizamiento medio en apoyo</td><td>{gc['mean_contact_slip_mps']:.4f} m/s</td></tr>
        <tr><td>Actuadores</td><td>Suavidad de accion (mean |&Delta;a|)</td><td>{ac['action_smoothness_mean_abs_delta']:.4f}</td></tr>
      </table>
    </section>
  </div>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")


def write_readme(
    readme_path: Path,
    results: dict[str, Any],
    video_rel: str | None,
    csv_rel: str | None,
) -> None:
    s = results["survival"]
    p = results["progress"]
    st = results["stability"]
    gc = results["gait_contact"]
    ac = results["actuators"]

    artifacts = ["- [metrics.json](metrics.json)", "- [media/benchmark_10s.html](media/benchmark_10s.html)"]
    if video_rel:
        artifacts.append(f"- [{video_rel}]({video_rel})")
    if csv_rel:
        artifacts.append(f"- [{csv_rel}]({csv_rel})")

    md = f"""# Benchmark 10s — `{results['mode']}` (Stage 10 Soft KP)

- **Modelo**: `{results['model_path'] or 'Open-Loop CPG (accion residual = 0)'}`
- **Parametros PD**: `kp={results['kp']:.2f}`, `kv={results['kv']:.2f}` (`kv/kp={results['kv']/results['kp']:.4f}`), `action_scale={results['action_scale_rad']:.2f} rad`
- **Torque limite**: `±{results['torque_limit_nm']:.2f} N·m` | **CPG**: `{results['gait_freq_hz']:.2f} Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **{s['status']}** (`{s['steps_completed']}/500`, Return `{s['total_reward']:.2f}`) |
| **Avance** | Distancia X / Deriva Y | `{p['distance_x_m']:+.3f} m` / `{p['lateral_drift_y_m']:+.3f} m` |
| **Avance** | Velocidad media `vx` (obj) | `{p['mean_vx_mps']:+.3f} m/s` (`{p['target_vx_mps']:.2f} m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `{st['pelvis_z_mean_m']:.3f} m` / `{st['pelvis_z_min_m']:.3f} m` |
| **Estabilidad** | `|roll|` (media / max) | `{st['roll_abs_mean_deg']:.2f}°` / `{st['roll_abs_max_deg']:.2f}°` |
| **Estabilidad** | `|pitch|` (media / max) | `{st['pitch_abs_mean_deg']:.2f}°` / `{st['pitch_abs_max_deg']:.2f}°` |
| **Marcha** | Despeje max pie izq / der | `{gc['left_foot_z_max_cm']:.2f} cm` / `{gc['right_foot_z_max_cm']:.2f} cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `{gc['double_support_pct']:.1f}%` / `{gc['single_support_pct']:.1f}%` / `{gc['flight_pct']:.1f}%` |
| **Contacto** | Deslizamiento medio en apoyo | `{gc['mean_contact_slip_mps']:.4f} m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `{ac['torque_rms_nm']:.3f}` / `{ac['torque_peak_nm']:.3f} N·m` (`{ac['torque_saturation_pct']:.1f}%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `{ac['action_smoothness_mean_abs_delta']:.4f}` |

## Archivos generados
{chr(10).join(artifacts)}
"""
    readme_path.write_text(md, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark estandarizado de 10 s (metrics.json + media/ + README.md)"
    )
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--use-best", action="store_true")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--open-loop", action="store_true")
    parser.add_argument("--torque-limit", type=float, default=DEFAULT_TORQUE_LIMIT)
    parser.add_argument("--action-scale", type=float, default=DEFAULT_ACTION_SCALE)
    parser.add_argument("--gait-freq", type=float, default=1.0)
    parser.add_argument("--target-vx", type=float, default=0.15)
    parser.add_argument("--save-csv", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--render", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir, model_path, vecnorm_path = resolve_run_and_model(args)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    total_steps = 500
    raw_env = Biped10DofWalkEnv(
        torque_limit=args.torque_limit,
        action_scale=args.action_scale,
        gait_freq=args.gait_freq,
        target_vx=args.target_vx,
        max_episode_steps=total_steps,
        reset_noise_scale=0.0,
    )

    vec_env = DummyVecEnv([lambda: raw_env])
    model: PPO | None = None

    if not args.open_loop:
        if vecnorm_path is not None:
            vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
            vec_env.training = False
            vec_env.norm_reward = False
        assert model_path is not None
        model = PPO.load(str(model_path), env=vec_env, device="cpu")

    obs = vec_env.reset()
    x0 = float(raw_env.data.xpos[raw_env.pelvis_body_id, 0])
    y0 = float(raw_env.data.xpos[raw_env.pelvis_body_id, 1])

    renderer: mujoco.Renderer | None = None
    cam: mujoco.MjvCamera | None = None
    frames: list[np.ndarray] = []
    if not args.no_video:
        renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = raw_env.pelvis_body_id
        cam.distance = 1.15
        cam.azimuth = 135
        cam.elevation = -15

    ts_list, xs, ys, zs, vxs = [], [], [], [], []
    rolls_signed, pitches_signed = [], []
    rolls_abs, pitches_abs = [], []
    lz_list, rz_list = [], []
    double_support_steps = 0
    single_support_steps = 0
    flight_steps = 0
    slip_speeds: list[float] = []
    torques_all: list[np.ndarray] = []
    saturated_steps = 0
    action_deltas: list[float] = []
    prev_act = np.zeros(raw_env.action_dim, dtype=np.float64)

    csv_rows: list[dict[str, float]] = []
    steps_completed = 0
    fell = False
    total_reward = 0.0

    viewer_ctx = (
        mujoco.viewer.launch_passive(raw_env.model, raw_env.data)
        if args.render
        else None
    )

    try:
        if viewer_ctx is not None:
            viewer_ctx.__enter__()
            viewer_ctx.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer_ctx.cam.trackbodyid = raw_env.pelvis_body_id
            viewer_ctx.cam.distance = 1.2
            viewer_ctx.cam.azimuth = 135
            viewer_ctx.cam.elevation = -15

        for step_idx in range(total_steps):
            t0 = time.perf_counter()

            if args.open_loop:
                action = np.zeros((1, raw_env.action_dim), dtype=np.float32)
            else:
                assert model is not None
                action, _ = model.predict(obs, deterministic=True)

            act_vec = np.asarray(action[0], dtype=np.float64)
            delta_a = float(np.mean(np.abs(act_vec - prev_act)))
            if step_idx > 0:
                action_deltas.append(delta_a)
            prev_act = act_vec.copy()

            obs, rewards, dones, infos = vec_env.step(action)
            total_reward += float(rewards[0])
            steps_completed += 1

            info = infos[0]
            px = float(info["pelvis_x"])
            pz = float(info["pelvis_z"])
            vx = float(info["vx"])
            vy = float(info["vy"])
            lz = float(info["left_foot_z"])
            rz = float(info["right_foot_z"])
            lc = bool(info["left_contact"] > 0.5)
            rc = bool(info["right_contact"] > 0.5)

            if dones[0] and step_idx < total_steps - 1:
                py = ys[-1] if ys else y0
                roll_deg = rolls_signed[-1] if rolls_signed else 0.0
                pitch_deg = pitches_signed[-1] if pitches_signed else 0.0
                act_forces = torques_all[-1] if torques_all else np.zeros(raw_env.model.nu)
                slip = 0.0
            else:
                py = float(raw_env.data.xpos[raw_env.pelvis_body_id, 1])
                roll_deg, pitch_deg = quat_to_roll_pitch_deg(raw_env._sensor("imu_quat"))
                act_forces = raw_env.data.actuator_force.copy()

                slip_vals = []
                if lc:
                    vl = raw_env._site_linear_velocity(raw_env.left_foot_site_id)
                    slip_vals.append(float(math.hypot(vl[0], vl[1])))
                if rc:
                    vr = raw_env._site_linear_velocity(raw_env.right_foot_site_id)
                    slip_vals.append(float(math.hypot(vr[0], vr[1])))
                slip = float(np.mean(slip_vals)) if slip_vals else 0.0

                if renderer is not None and cam is not None:
                    renderer.update_scene(raw_env.data, camera=cam)
                    frames.append(renderer.render())

            ts_list.append(round(steps_completed * raw_env.dt, 4))
            xs.append(px)
            ys.append(py)
            zs.append(pz)
            vxs.append(vx)
            rolls_signed.append(roll_deg)
            pitches_signed.append(pitch_deg)
            rolls_abs.append(abs(roll_deg))
            pitches_abs.append(abs(pitch_deg))
            lz_list.append(lz)
            rz_list.append(rz)

            if lc and rc:
                double_support_steps += 1
            elif lc or rc:
                single_support_steps += 1
            else:
                flight_steps += 1

            if lc or rc:
                slip_speeds.append(slip)

            torques_all.append(act_forces)
            peak_step_torque = float(np.max(np.abs(act_forces)))
            if peak_step_torque >= 0.99 * args.torque_limit:
                saturated_steps += 1

            if args.save_csv:
                csv_rows.append(
                    {
                        "t_s": ts_list[-1],
                        "x_m": px,
                        "y_m": py,
                        "z_m": pz,
                        "vx_mps": vx,
                        "vy_mps": vy,
                        "roll_deg": roll_deg,
                        "pitch_deg": pitch_deg,
                        "left_foot_z_m": lz,
                        "right_foot_z_m": rz,
                        "left_contact": float(lc),
                        "right_contact": float(rc),
                        "contact_slip_mps": slip,
                        "torque_peak_nm": peak_step_torque,
                        "action_delta_mean": delta_a,
                    }
                )

            if viewer_ctx is not None:
                if not viewer_ctx.is_running():
                    break
                viewer_ctx.sync()
                elapsed = time.perf_counter() - t0
                if elapsed < raw_env.dt:
                    time.sleep(raw_env.dt - elapsed)

            if dones[0]:
                if steps_completed < total_steps:
                    fell = True
                break
    finally:
        if renderer is not None:
            renderer.close()
        if viewer_ctx is not None:
            viewer_ctx.__exit__(None, None, None)
        vec_env.close()

    duration_s = steps_completed * raw_env.dt
    dist_x = (xs[-1] - x0) if xs else 0.0
    drift_y = (ys[-1] - y0) if ys else 0.0
    mean_vx = float(np.mean(vxs)) if vxs else 0.0

    torques_mat = np.vstack(torques_all) if torques_all else np.zeros((1, raw_env.model.nu))
    torque_rms = float(np.sqrt(np.mean(torques_mat**2)))
    torque_peak = float(np.max(np.abs(torques_mat)))
    sat_pct = 100.0 * saturated_steps / max(steps_completed, 1)

    results: dict[str, Any] = {
        "mode": "open_loop" if args.open_loop else "ppo_deterministic",
        "model_path": str(model_path) if model_path else None,
        "xml_path": str(raw_env.xml_path),
        "kp": raw_env.kp,
        "kv": raw_env.kv,
        "action_scale_rad": raw_env.action_scale,
        "torque_limit_nm": args.torque_limit,
        "gait_freq_hz": args.gait_freq,
        "survival": {
            "completed_10s": not fell and steps_completed == total_steps,
            "status": "OK" if (not fell and steps_completed == total_steps) else f"CAIDA en t={duration_s:.2f} s",
            "steps_completed": steps_completed,
            "duration_s": round(duration_s, 3),
            "total_reward": round(total_reward, 2),
        },
        "progress": {
            "distance_x_m": round(dist_x, 4),
            "lateral_drift_y_m": round(drift_y, 4),
            "mean_vx_mps": round(mean_vx, 4),
            "target_vx_mps": args.target_vx,
        },
        "stability": {
            "pelvis_z_mean_m": round(float(np.mean(zs)), 4),
            "pelvis_z_min_m": round(float(np.min(zs)), 4),
            "roll_abs_mean_deg": round(float(np.mean(rolls_abs)), 3),
            "roll_abs_max_deg": round(float(np.max(rolls_abs)), 3),
            "pitch_abs_mean_deg": round(float(np.mean(pitches_abs)), 3),
            "pitch_abs_max_deg": round(float(np.max(pitches_abs)), 3),
        },
        "gait_contact": {
            "left_foot_z_max_cm": round(float(np.max(lz_list)) * 100.0, 3),
            "right_foot_z_max_cm": round(float(np.max(rz_list)) * 100.0, 3),
            "double_support_pct": round(100.0 * double_support_steps / max(steps_completed, 1), 2),
            "single_support_pct": round(100.0 * single_support_steps / max(steps_completed, 1), 2),
            "flight_pct": round(100.0 * flight_steps / max(steps_completed, 1), 2),
            "mean_contact_slip_mps": round(float(np.mean(slip_speeds)) if slip_speeds else 0.0, 4),
        },
        "actuators": {
            "torque_rms_nm": round(torque_rms, 4),
            "torque_peak_nm": round(torque_peak, 4),
            "torque_saturation_pct": round(sat_pct, 2),
            "action_smoothness_mean_abs_delta": round(
                float(np.mean(action_deltas)) if action_deltas else 0.0, 4
            ),
        },
    }

    json_path = out_dir / "metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    video_name: str | None = None
    video_rel: str | None = None
    if frames:
        import imageio.v2 as imageio

        video_name = "benchmark_10s.mp4"
        video_path = media_dir / video_name
        imageio.mimsave(str(video_path), frames, fps=50, codec="libx264")
        video_rel = f"media/{video_name}"

    csv_rel: str | None = None
    if args.save_csv and csv_rows:
        csv_path = media_dir / "benchmark_10s.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        csv_rel = "media/benchmark_10s.csv"

    html_path = media_dir / "benchmark_10s.html"
    write_html_report(
        html_path,
        results,
        {
            "t": ts_list,
            "vx": vxs,
            "z": zs,
            "roll": rolls_signed,
            "pitch": pitches_signed,
            "lz": lz_list,
            "rz": rz_list,
        },
        video_name=video_name,
    )

    readme_path = out_dir / "README.md"
    write_readme(readme_path, results, video_rel=video_rel, csv_rel=csv_rel)

    print("=" * 64)
    print(f"BENCHMARK 10s | Modo: {results['mode']} | kp={raw_env.kp:.2f}, kv={raw_env.kv:.2f}, action_scale={raw_env.action_scale:.2f}")
    if model_path:
        print(f"Modelo: {model_path}")
    print("-" * 64)
    print(
        f"[Supervivencia] {results['survival']['status']} "
        f"({steps_completed}/{total_steps} pasos, {duration_s:.2f} s) | Return: {total_reward:.2f}"
    )
    print(
        f"[Avance]        dist_X: {dist_x:+.3f} m | deriva_Y: {drift_y:+.3f} m | "
        f"vx_media: {mean_vx:+.3f} m/s (obj: {args.target_vx:.2f} m/s)"
    )
    print(
        f"[Estabilidad]   z_pelvis: media={results['stability']['pelvis_z_mean_m']:.3f} m, "
        f"min={results['stability']['pelvis_z_min_m']:.3f} m"
    )
    print(
        f"                |roll|: media={results['stability']['roll_abs_mean_deg']:.2f} deg, "
        f"max={results['stability']['roll_abs_max_deg']:.2f} deg | "
        f"|pitch|: media={results['stability']['pitch_abs_mean_deg']:.2f} deg, "
        f"max={results['stability']['pitch_abs_max_deg']:.2f} deg"
    )
    print(
        f"[Marcha]        pie_izq_max={results['gait_contact']['left_foot_z_max_cm']:.2f} cm | "
        f"pie_der_max={results['gait_contact']['right_foot_z_max_cm']:.2f} cm"
    )
    print(
        f"                apoyo doble={results['gait_contact']['double_support_pct']:.1f}% | "
        f"simple={results['gait_contact']['single_support_pct']:.1f}% | "
        f"vuelo={results['gait_contact']['flight_pct']:.1f}% | "
        f"slip={results['gait_contact']['mean_contact_slip_mps']:.4f} m/s"
    )
    print(
        f"[Actuadores]    torque_RMS={torque_rms:.3f} N*m | pico={torque_peak:.3f} N*m | "
        f"saturacion={sat_pct:.1f}% | suavidad |da|={results['actuators']['action_smoothness_mean_abs_delta']:.4f}"
    )
    print("-" * 64)
    print(f"[Guardado] JSON:   {json_path}")
    if video_name:
        print(f"[Guardado] Video:  {media_dir / video_name}")
    print(f"[Guardado] HTML:   {html_path}")
    print(f"[Guardado] README: {readme_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
