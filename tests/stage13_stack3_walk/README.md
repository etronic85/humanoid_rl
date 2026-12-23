# Stage 13 (`stage13_stack3_walk`) — Benchmark 10 s (16 GDL Híbrido MG996R + SG92R)

- **Modelo:** `/home/macevedo/Robots2027/humanoid_rl/stages/stage13_stack3_dr/runs/20261223_stack3_hybrid_800k/models/best_model.zip`
- **Hardware:** 10× MG996R (`±0.70 N·m`, `5 rad/s`) + 6× SG92R (`±0.18 N·m`, `7 rad/s`), `kp=12.0`, `stack=3` (`150D` obs), `action_scale` selectivo.

| Métrica | Valor |
|---|---:|
| **Supervivencia** | **OK (500/500)** |
| **Return** | `1956.01` |
| **Distancia X / Deriva Y** | `0.0 m` / `0.0 m` |
| **Velocidad media `vx`** | `0.01 m/s` (obj `0.15 m/s`) |
| **`|Roll|` (media / máx)** | `4.5°` / `9.62°` |
| **`|Pitch|` (media / máx)** | `2.99°` / `6.94°` |
| **Despeje máx L / R** | `1.85 cm` / `0.92 cm` |
| **Vuelo / Slip** | `0.0%` / `0.0119 m/s` |
| **MG996R (`±0.70 N·m`) RMS / Pico / Sat** | `0.353` / `0.7 N·m` (**`7.66%`**) |
| **SG92R (`±0.18 N·m`) RMS / Pico / Sat** | `0.067` / `0.18 N·m` (**`5.87%`**) |
| **Suavidad `mean |Δa|`** | `0.0366` |
