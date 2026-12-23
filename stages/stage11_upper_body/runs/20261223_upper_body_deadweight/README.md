# Benchmark 10s — `ppo_deterministic` (Stage 10 Soft KP)

- **Modelo**: `/home/macevedo/Robots2027/humanoid_rl/stages/stage11_upper_body/runs/20261223_upper_body_deadweight/models/best_model.zip`
- **Parametros PD**: `kp=8.40`, `kv=0.55` (`kv/kp=0.0655`), `action_scale=0.15 rad`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `2519.45`) |
| **Avance** | Distancia X / Deriva Y | `+1.467 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.147 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.291 m` / `0.281 m` |
| **Estabilidad** | `|roll|` (media / max) | `1.09°` / `1.78°` |
| **Estabilidad** | `|pitch|` (media / max) | `1.25°` / `3.33°` |
| **Marcha** | Despeje max pie izq / der | `3.79 cm` / `3.71 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `25.8%` / `74.2%` / `0.0%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0090 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.334` / `1.100 N·m` (`3.2%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.0937` |

## Archivos generados
- [metrics.json](metrics.json)
- [media/benchmark_10s.html](media/benchmark_10s.html)
- [media/benchmark_10s.mp4](media/benchmark_10s.mp4)
