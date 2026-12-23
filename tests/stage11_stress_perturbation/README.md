# Stage 11 — Batería de Pruebas de Estrés y Perturbación (Sim-to-Real)

- **Modelo evaluado (solo lectura):** `/home/macevedo/Robots2027/humanoid_rl/stages/stage11_upper_body/runs/20261223_16dof_arm_swing_100k/models/best_model.zip`
- **Robot:** Bípedo 16 GDL (`1.79 kg`, 10× MG996R `±1.10 N·m` + 6× MG90S `±0.22 N·m`, braceo CPG activo)
- **Resultado global:** **9 / 15 escenarios superados** sin caídas.

## Resultados por escenario (10 s / 500 pasos @ 50 Hz)

| Escenario | Supervivencia | Recup. Push | `|Roll|` med/máx | `|Pitch|` med/máx | `vx` (m/s) | Dist X | Deriva Y | Slip | Vuelo | Torque RMS | Sat % | `mean |Δa|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (sin perturbaciones) | **OK** (500/500) | — | 0.99° / 1.88° | 1.22° / 2.91° | 0.145 | 0.0 m | 0.0 m | 0.0149 | 0.0% | 0.399 N·m | 0.28% | 0.0943 |
| Empujón lateral ±2 N | **CAÍDA** (302/500) | 0.44 s | 2.27° / 40.09° | 2.13° / 15.97° | 0.142 | 0.0 m | 0.0 m | 0.0198 | 0.0% | 0.449 N·m | 3.41% | 0.0963 |
| Empujón lateral ±4 N | **CAÍDA** (136/500) | 0.55 s | 3.07° / 16.55° | 4.52° / 38.8° | 0.181 | 0.0 m | 0.0 m | 0.0266 | 0.0% | 0.453 N·m | 3.09% | 0.0968 |
| Empujón lateral ±6 N | **CAÍDA** (139/500) | 0.61 s | 5.4° / 26.63° | 6.19° / 40.74° | 0.189 | 0.0 m | 0.0 m | 0.0258 | 0.0% | 0.431 N·m | 1.58% | 0.0983 |
| Empujón frontal/trasero ±2 N | **OK** (500/500) | 0.01 s | 1.05° / 2.27° | 1.43° / 4.5° | 0.146 | 0.0 m | 0.0 m | 0.0146 | 0.0% | 0.407 N·m | 0.62% | 0.0964 |
| Empujón frontal/trasero ±4 N | **CAÍDA** (129/500) | 0.41 s | 0.87° / 1.88° | 3.55° / 44.17° | 0.228 | 0.0 m | 0.0 m | 0.0372 | 0.0% | 0.428 N·m | 1.16% | 0.0947 |
| Empujón frontal/trasero ±6 N | **CAÍDA** (121/500) | 0.25 s | 0.92° / 1.88° | 3.51° / 44.9° | 0.247 | 0.0 m | 0.0 m | 0.0352 | 0.0% | 0.418 N·m | 0.99% | 0.0962 |
| Fricción piso 0.4 (liso) | **OK** (500/500) | — | 0.99° / 1.88° | 1.22° / 2.91° | 0.145 | 0.0 m | 0.0 m | 0.0149 | 0.0% | 0.399 N·m | 0.28% | 0.0943 |
| Fricción piso 0.6 | **OK** (500/500) | — | 0.99° / 1.88° | 1.22° / 2.91° | 0.145 | 0.0 m | 0.0 m | 0.0149 | 0.0% | 0.399 N·m | 0.28% | 0.0943 |
| Fricción piso 1.2 (goma) | **OK** (500/500) | — | 0.99° / 1.88° | 1.22° / 2.91° | 0.145 | 0.0 m | 0.0 m | 0.0149 | 0.0% | 0.399 N·m | 0.28% | 0.0943 |
| Ruido IMU ±0.5° | **OK** (500/500) | — | 0.99° / 1.95° | 1.22° / 2.92° | 0.145 | 0.0 m | 0.0 m | 0.0136 | 0.0% | 0.399 N·m | 0.3% | 0.0944 |
| Ruido IMU ±1.0° | **OK** (500/500) | — | 0.99° / 1.98° | 1.22° / 2.94° | 0.145 | 0.0 m | 0.0 m | 0.0147 | 0.0% | 0.399 N·m | 0.3% | 0.095 |
| Latencia obs 1 paso (20 ms) | **OK** (500/500) | — | 1.21° / 2.32° | 2.9° / 7.54° | 0.129 | 0.0 m | 0.0 m | 0.0109 | 0.0% | 0.42 N·m | 1.2% | 0.103 |
| Latencia obs 2 pasos (40 ms) | **CAÍDA** (63/500) | — | 4.92° / 19.45° | 10.52° / 41.23° | 0.286 | 0.0 m | 0.0 m | 0.0375 | 0.0% | 0.471 N·m | 6.83% | 0.101 |
| Variación kp ±15% servos | **OK** (500/500) | — | 0.85° / 1.41° | 1.2° / 3.39° | 0.151 | 0.0 m | 0.0 m | 0.0142 | 0.0% | 0.406 N·m | 0.52% | 0.0931 |

## Conclusiones
- **Escenarios superados sin caídas (9/15):** Baseline (sin perturbaciones), Empujón frontal/trasero ±2 N, Fricción piso 0.4 (liso), Fricción piso 0.6, Fricción piso 1.2 (goma), Ruido IMU ±0.5°, Ruido IMU ±1.0°, Latencia obs 1 paso (20 ms), Variación kp ±15% servos.
- **Escenarios con caída (6/15):** Empujón lateral ±2 N (302/500), Empujón lateral ±4 N (136/500), Empujón lateral ±6 N (139/500), Empujón frontal/trasero ±4 N (129/500), Empujón frontal/trasero ±6 N (121/500), Latencia obs 2 pasos (40 ms) (63/500)

## Archivos generados
- `reporte_stage11.html`
- `stress_test_10s.mp4`
- `results.json` / `results.csv`
