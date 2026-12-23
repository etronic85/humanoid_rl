# Benchmark 10s — `ppo_deterministic`

- **Modelo**: `/home/macevedo/humanoid_rl/stage3_biped_10dof_walk/runs/stage3_walk_cpg_250k/best_model.zip`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `2327.85`) |
| **Avance** | Distancia X / Deriva Y | `+1.378 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.139 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.292 m` / `0.278 m` |
| **Estabilidad** | `|roll|` (media / max) | `4.25°` / `16.40°` |
| **Estabilidad** | `|pitch|` (media / max) | `2.69°` / `9.75°` |
| **Marcha** | Despeje max pie izq / der | `4.79 cm` / `6.60 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `18.0%` / `77.4%` / `4.6%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0320 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.496` / `1.100 N·m` (`49.2%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.3407` |

## Archivos generados
- [benchmark_10s.json](benchmark_10s.json)
- [benchmark_10s.html](benchmark_10s.html)
- [benchmark_10s.mp4](benchmark_10s.mp4)
