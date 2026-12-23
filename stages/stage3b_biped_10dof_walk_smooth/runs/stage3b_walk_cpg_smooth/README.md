# Benchmark 10s — `ppo_deterministic` (Stage 3b Smooth)

- **Modelo**: `/home/macevedo/humanoid_rl/stage3b_biped_10dof_walk_smooth/runs/stage3b_walk_cpg_smooth/models/best_model.zip`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `2270.83`) |
| **Avance** | Distancia X / Deriva Y | `+1.574 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.158 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.292 m` / `0.281 m` |
| **Estabilidad** | `|roll|` (media / max) | `2.72°` / `15.71°` |
| **Estabilidad** | `|pitch|` (media / max) | `2.53°` / `8.87°` |
| **Marcha** | Despeje max pie izq / der | `4.86 cm` / `5.66 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `15.4%` / `83.8%` / `0.8%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0329 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.470` / `1.100 N·m` (`42.4%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.2790` |

## Archivos generados
- [benchmark_10s.json](benchmark_10s.json)
- [benchmark_10s.html](benchmark_10s.html)
- [benchmark_10s.mp4](benchmark_10s.mp4)
