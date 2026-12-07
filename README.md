# LoadForecast / LoadRecal

Day-ahead electricity load **prediction intervals** with eleven split-conformal
recalibration rules, evaluated on the public UCI
[ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86) data set
(313 continuously active Portuguese clients).

**Author:** Mohammad Parsa Sohrabi · Petro Pala Toos, Tehran, Iran ·
oil.ms.sohrabi@gmail.com

## Install

```bash
pip install -e ".[dev]"
```

## Evidence / TRL

**Current claim: TRL 4** (synthetic chronological panel). Intended public source is UCI
ElectricityLoadDiagrams20112014; full-zip downloads have been failing mid-transfer
(see `docs/TRL.md`). After a verified UCI zip, re-run the public evidence script for TRL 5.

```bash
python scripts/run_synthetic_evidence.py   # TRL-4 protocol evidence (no UCI)
# when UCI is available:
# python scripts/download_uci.py && python scripts/run_evidence.py --max-clients 30
pytest -q
```

## Package layout

- `src/loadrecal/data.py` — hourly aggregation and client filter
- `src/loadrecal/forecast.py` — ridge and seasonal-naive day-ahead point forecasts
- `src/loadrecal/recalibrate.py` — fixed / rolling / adaptive / hour-scaled conformal rules
- `src/loadrecal/metrics.py` — coverage, width, interval score
- `scripts/run_evidence.py` — chronological 2012-fit / 2013H1-cal / 18-month test

## Journal remap

Rejected at Applied Energy (APEN-D-26-30617). Suggested host:
**International Journal of Forecasting** (see `META/REJECT_REMEDIATION.json`).

## Licence note

UCI data are CC BY 4.0. Cite Dua & Graff / UCI ML Repository DOI above.
