# Benchmark 10s — `ppo_deterministic` (Stage 3b Smooth)

- **Modelo**: `/home/macevedo/humanoid_rl/stage3c_biped_10dof_walk_low_torque/runs/stage3c_walk_low_torque/models/best_model.zip`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `1972.16`) |
| **Avance** | Distancia X / Deriva Y | `+1.369 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.137 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.292 m` / `0.281 m` |
| **Estabilidad** | `|roll|` (media / max) | `2.80°` / `10.91°` |
| **Estabilidad** | `|pitch|` (media / max) | `2.62°` / `8.75°` |
| **Marcha** | Despeje max pie izq / der | `5.97 cm` / `4.38 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `16.4%` / `79.6%` / `4.0%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0322 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.461` / `1.100 N·m` (`40.2%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.2694` |

## Archivos generados
- [benchmark_10s.json](benchmark_10s.json)
- [benchmark_10s.html](benchmark_10s.html)
- [benchmark_10s.mp4](benchmark_10s.mp4)
