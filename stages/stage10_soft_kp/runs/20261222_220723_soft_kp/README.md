# Benchmark 10s — `ppo_deterministic` (Stage 10 Soft KP)

- **Modelo**: `/home/macevedo/Robots2027/humanoid_rl/stages/stage10_soft_kp/runs/20261222_220723_soft_kp/models/best_model.zip`
- **Parametros PD**: `kp=8.40`, `kv=0.55` (`kv/kp=0.0655`), `action_scale=0.15 rad`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `2570.33`) |
| **Avance** | Distancia X / Deriva Y | `+1.571 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.158 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.293 m` / `0.287 m` |
| **Estabilidad** | `|roll|` (media / max) | `0.54°` / `1.64°` |
| **Estabilidad** | `|pitch|` (media / max) | `0.97°` / `3.73°` |
| **Marcha** | Despeje max pie izq / der | `3.80 cm` / `3.58 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `25.8%` / `74.2%` / `0.0%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0125 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.302` / `0.963 N·m` (`0.0%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.0946` |

## Archivos generados
- [metrics.json](metrics.json)
- [media/benchmark_10s.html](media/benchmark_10s.html)
- [media/benchmark_10s.mp4](media/benchmark_10s.mp4)
