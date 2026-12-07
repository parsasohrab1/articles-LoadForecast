# TRL assessment (evidence-based)

**Level reached: TRL 4** for the recalibration components on a **synthetic multi-client
panel** that mirrors the chronological protocol. **TRL 5 is not claimed.**

## Why not TRL 5 yet

The intended relevant environment is the public UCI
[ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86) smart-meter corpus
(`https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip`).
Repeated downloads failed mid-transfer (ChunkedEncodingError / Windows schannel close);
partial archives (~50–140 MB) raised `zipfile.BadZipFile` despite a PK header. Incomplete
files were deleted. Until a complete, `ZipFile`-verified archive is available and
`scripts/run_evidence.py` is re-run, public-data relevant-environment validation is blocked.

## Evidence in this repository

| Component | Module | Validated against |
|---|---|---|
| Chronological masks (2012 fit / 2013H1 cal / 18-mo test) | `data.py` | unit tests + synthetic panel |
| Ridge / naive-24 day-ahead forecasts | `forecast.py` | synthetic client series |
| Fixed / rolling / adaptive / hour-scaled conformal rules | `recalibrate.py` | coverage & interval score on synthetic panel |
| CI | `tests/` + `.github/workflows/ci.yml` | 5 LoadForecast tests (part of 9 with CO2Store) |

Reproduce synthetic evidence: `python scripts/run_synthetic_evidence.py` → `outputs/evidence.json`.

## Path to TRL 5

1. Obtain a complete UCI zip (curl `-L --retry`; verify with `ZipFile.testzip()`).
2. `python scripts/run_evidence.py --max-clients 30` (or 313 for the full manuscript table).
3. Update this file and the Word pack with measured client coverage / hour curves from `outputs/`.

## Remediations vs APEN-D-26-30617

- Host remapped to **International Journal of Forecasting**.
- Affiliation: Petro Pala Toos, Tehran, Iran.
- Code package + CI shipped; public-data TRL 5 deferred pending UCI download success.
