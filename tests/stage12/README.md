# Stage 12 (`stage12_push_dr`) — Comparativa de Estrés vs Stage 11

- **Stage 11 (sin DR):** **9 / 15** escenarios superados
- **Stage 12 (Push + DR, +150k steps):** **10 / 15** escenarios superados

| Escenario | Stage 11 | Stage 12 | Recup. Push | `|Roll|` máx | `|Pitch|` máx | `vx` | Torque RMS | Sat % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (sin perturbaciones) | OK (500) | **OK** (500/500) | — | 2.4° | 3.84° | 0.153 | 0.41 N·m | 0.78% |
| Empujón lateral ±2 N | CAÍDA (302) | **OK** (500/500) | 0.14 s | 6.64° | 4.99° | 0.151 | 0.417 N·m | 1.3% |
| Empujón lateral ±4 N | CAÍDA (136) | **CAÍDA** (136/500) | 0.01 s | 20.98° | 40.73° | 0.189 | 0.461 N·m | 3.46% |
| Empujón lateral ±6 N | CAÍDA (139) | **CAÍDA** (134/500) | 0.51 s | 22.39° | 43.82° | 0.198 | 0.435 N·m | 1.72% |
| Empujón frontal/trasero ±2 N | OK (500) | **OK** (500/500) | 0.01 s | 2.61° | 3.93° | 0.154 | 0.415 N·m | 1.12% |
| Empujón frontal/trasero ±4 N | CAÍDA (129) | **CAÍDA** (129/500) | 0.41 s | 2.46° | 41.15° | 0.232 | 0.438 N·m | 1.32% |
| Empujón frontal/trasero ±6 N | CAÍDA (121) | **CAÍDA** (121/500) | 0.25 s | 2.38° | 44.39° | 0.251 | 0.428 N·m | 1.57% |
| Fricción piso 0.4 (liso) | OK (500) | **OK** (500/500) | — | 2.4° | 3.84° | 0.153 | 0.41 N·m | 0.78% |
| Fricción piso 0.6 | OK (500) | **OK** (500/500) | — | 2.4° | 3.84° | 0.153 | 0.41 N·m | 0.78% |
| Fricción piso 1.2 (goma) | OK (500) | **OK** (500/500) | — | 2.4° | 3.84° | 0.153 | 0.41 N·m | 0.78% |
| Ruido IMU ±0.5° | OK (500) | **OK** (500/500) | — | 2.41° | 3.85° | 0.153 | 0.41 N·m | 0.86% |
| Ruido IMU ±1.0° | OK (500) | **OK** (500/500) | — | 2.44° | 3.87° | 0.153 | 0.41 N·m | 0.84% |
| Latencia obs 1 paso (20 ms) | OK (500) | **OK** (500/500) | — | 1.94° | 5.04° | 0.135 | 0.413 N·m | 0.62% |
| Latencia obs 2 pasos (40 ms) | CAÍDA (63) | **CAÍDA** (86/500) | — | 5.96° | 43.96° | 0.205 | 0.474 N·m | 8.95% |
| Variación kp ±15% servos | OK (500) | **OK** (500/500) | — | 2.14° | 3.45° | 0.157 | 0.412 N·m | 1.02% |
