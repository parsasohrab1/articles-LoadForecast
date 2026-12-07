# LoadRecal real-data evidence

- **Data:** UCI ElectricityLoadDiagrams20112014 (DOI 10.24432/C58C86), CC BY 4.0
- **Clients analysed:** 30 (continuously active filter; subset for runtime)
- **Split:** fit 2012 · calibration 2013H1 · test 2013H2–2014
- **Median relative MAE (ridge):** 0.103

| Rule | Mean coverage | Share within ±2 pts of 90% | Median rel. width |
|---|---:|---:|---:|
| fixed | 0.887 | 0.367 | 0.407 |
| adaptive scaled γ=0.02 | 0.897 | 1.000 | 0.445 |

Hour-of-day coverage range (fixed): 0.814–0.961;
adaptive scaled: 0.879–0.913.
