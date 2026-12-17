# LoadForecast — OPSD short-term load

**Author:** Mohammad Parsa Sohrabi (محمد پارسا سهرابی) <oil.ms.sohrabi@gmail.com>  
**Affiliation:** Petro Pala Toos, Tehran, Iran; Parsa International Group, Istanbul, Turkey

Integrated prototype for hourly one-step-ahead national load forecasting on Open Power System Data (OPSD) ENTSO-E transparency series, with split-conformal prediction intervals, operational-replay metrics, and zero-shot checks on Austria and Netherlands series.

## Maturity (honest)

**maturity level 5** — integrated prototype validated on real OPSD ENTSO-E Germany load in an operational-replay setting (streaming one-step-ahead forecast, conformal intervals, latency/drift/underforecast reporting), with external zero-shot evaluation on AT/NL. Not TSO dispatch deployment. Distinct from GridGuard / LoadRecal manuscript lines.

## Evidence

| Evidence | Location |
|---|---|
| Download script | `scripts/download_data.py` |
| Forecast pipeline + conformal | `src/loadforecast/pipeline.py` |
| One-command regenerate | `run.py` |
| Locked results | `results/results.json` |
| Figures | `figures/` |
| Unit tests | `tests/` |
| Dependencies | `requirements.txt`, `environment.lock` |

## Run

```bash
python3 scripts/download_data.py && python3 run.py && python3 -m pytest -q
```

Public data: [OPSD time series 60 min](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv) (CC-BY 4.0).