# Benchmark 10s — `ppo_deterministic` (Stage 3b Smooth)

- **Modelo**: `/home/macevedo/humanoid_rl/stage3d_biped_10dof_walk_soft_kp/runs/stage3d_walk_soft_kp/models/best_model.zip`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `2373.43`) |
| **Avance** | Distancia X / Deriva Y | `+1.232 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.123 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.289 m` / `0.280 m` |
| **Estabilidad** | `|roll|` (media / max) | `1.57°` / `4.75°` |
| **Estabilidad** | `|pitch|` (media / max) | `1.81°` / `6.36°` |
| **Marcha** | Despeje max pie izq / der | `3.38 cm` / `1.80 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `35.0%` / `65.0%` / `0.0%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0186 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.345` / `1.100 N·m` (`4.4%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.1946` |

## Archivos generados
- [benchmark_10s.json](benchmark_10s.json)
- [benchmark_10s.html](benchmark_10s.html)
- [benchmark_10s.mp4](benchmark_10s.mp4)
