# Benchmark 10s — `open_loop`

- **Modelo**: `Open-Loop CPG (accion residual = 0)`
- **Torque limite**: `±1.10 N·m` | **CPG**: `1.00 Hz`

## Resumen de metricas

| Categoria | Metrica | Valor |
|---|---|---|
| **Supervivencia** | Estado (10 s / 500 pasos) | **OK** (`500/500`, Return `1870.35`) |
| **Avance** | Distancia X / Deriva Y | `+0.406 m` / `+0.000 m` |
| **Avance** | Velocidad media `vx` (obj) | `+0.041 m/s` (`0.15 m/s`) |
| **Estabilidad** | Altura pelvis `z` (media / min) | `0.288 m` / `0.279 m` |
| **Estabilidad** | `|roll|` (media / max) | `6.50°` / `16.35°` |
| **Estabilidad** | `|pitch|` (media / max) | `3.65°` / `11.71°` |
| **Marcha** | Despeje max pie izq / der | `1.61 cm` / `1.55 cm` |
| **Marcha** | Apoyo doble / simple / vuelo | `43.8%` / `56.2%` / `0.0%` |
| **Contacto** | Deslizamiento medio en apoyo | `0.0445 m/s` |
| **Actuadores** | Torque RMS / Pico / Saturacion | `0.370` / `1.100 N·m` (`1.0%`) |
| **Actuadores** | Suavidad de accion (`mean |Δa|`) | `0.0000` |

## Archivos generados
- [benchmark_10s.json](benchmark_10s.json)
- [benchmark_10s.html](benchmark_10s.html)
- [benchmark_10s.mp4](benchmark_10s.mp4)
