# LoadForecast — OPSD day-ahead / short-term load

**Host note:** Product repository for the accompanying manuscript; TRL5 evidence below.

**Author:** Mohammad Parsa Sohrabi <oil.ms.sohrabi@gmail.com>
**Affiliation:** Petro Pala Toos, Tehran, Iran; Parsa International Group, Istanbul, Turkey
**Slug:** `loadforecast`

## TRL claim (honest)

TRL5 — integrated prototype validated on real Open Power System Data ENTSO-E transparency load series for Germany in a relevant operational-replay environment (hourly streaming forecast with conformal intervals, latency/drift/failure-case reporting), with external zero-shot validation on Austria and Netherlands load series. Not TSO dispatch deployment. Distinct from GridGuard/LoadRecal packs (different claim + series framing).

## Evidence table

| Evidence | Present | Location |
|---|---|---|
| Download script | yes | scripts/download_data.py |
| Integrated prototype + results | yes | run.py, results/, figures/ |
| Unit tests | yes | tests/ |
| Held-out / temporal / LOO splits | yes | results.json |
| External independent dataset/unit | yes | results.json external_validation |
| Operational replay (latency/drift/failures) | yes | results.json operational_replay |
| environment.lock | yes | environment.lock |

## One-command run

```bash
python scripts/download_data.py && python run.py && python -m pytest -q
```
