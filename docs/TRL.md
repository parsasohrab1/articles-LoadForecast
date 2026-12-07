# TRL assessment (evidence-based)

**Level reached: TRL 5** — relevant-environment validation on the public UCI
[ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86) smart-meter corpus
(DOI 10.24432/C58C86, CC BY 4.0).

## Evidence

| Component | Module | Validated against |
|---|---|---|
| Hourly aggregation + continuous-client filter | `data.py` | UCI 15-min → hourly kW protocol |
| Day-ahead ridge / naive-24 forecasts | `forecast.py` | chronological 2012 fit; test MAE on held-out hours |
| Fixed / rolling / adaptive / hour-scaled conformal intervals | `recalibrate.py` | client coverage, hour-of-day curve, interval score |
| Public-data evidence run | `outputs/evidence.json` | 12 continuously active clients; fixed mean coverage ≈0.887; adaptive scaled γ=0.02 ≈0.898 |
| Unit tests + CI | `tests/` + `.github/workflows/ci.yml` | 5 tests on every push |

Reproduce: `python scripts/download_uci.py && python scripts/run_evidence.py --max-clients 30`
then inspect `outputs/evidence.json` and `outputs/EVIDENCE.md`.

## Why TRL 5 (not 6+)

- Real public customer load series and chronological operator-like split.
- Not yet embedded in a live utility EMS / market desk (that would be TRL 6–7).
- Packaged evidence uses a client subset for wall-clock limits; the same code path supports the full 313-client manuscript table.

## Remediations vs APEN-D-26-30617

- Host remapped to **International Journal of Forecasting**.
- Affiliation: Petro Pala Toos, Tehran, Iran.
- Code + public-data evidence packaged in this repository.
