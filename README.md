# Humanoid RL — Bípedo 16 GDL con Actuadores Comerciales (MuJoCo + PPO)

Simulación y entrenamiento por aprendizaje por refuerzo residual (CPG + PPO + `VecNormalize`) para un robot bípedo compacto diseñado para transferencia Sim-to-Real en **ESP32 + PCA9685**.

## Hardware y actuadores

| Articulaciones | Servo | Torque máx. | Velocidad máx. |
|---|---|---:|---:|
| `hip_roll`, `hip_pitch`, `knee_pitch`, `ankle_pitch`, `ankle_roll` (10×) | **MG996R** | `±0.70–1.10 N·m` | `~5 rad/s` |
| `hip_yaw` (2×) + `shoulder_pitch`, `shoulder_roll` (4×) | **SG92R / MG90S** | `±0.18–0.22 N·m` | `~7 rad/s` |

## Evolución de etapas (`stages/` y `tests/`)

- **`stage1`–`stage3d`:** balance IMU, postura 10 GDL y caminata CPG + PPO (`soft_kp`).
- **`stage10_soft_kp`:** 10 GDL con `kp=8.4, kv=0.55` → **`0.0%` saturación**, `vx = 0.158 m/s`, `|roll| máx 1.64°`.
- **`stage11_upper_body`:** suma torso (batería baja) + brazos con braceo CPG en contrafase (`1.79 kg`, 16 GDL) → `500/500`, `vx = 0.145 m/s`, `deriva Y = 0.000 m`, `sat 2.8%`.
- **`stage12_push_dr`:** Domain Randomization de empujones + latencia (`20 ms`) + fricción + ruido IMU → **10/15 escenarios de estrés superados** (`tests/stage12/`).
- **`stage13_stack3_dr`:** 16 GDL híbrido (`MG996R ±0.70 N·m` + `SG92R ±0.18 N·m`), `kp=12`, `stack=3` (40 ms) y `action_scale` selectivo (`tests/stage13_stack3_walk/`).

## Instalación rápida

```bash
git clone https://github.com/etronic85/humanoid_rl.git
cd humanoid_rl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
