# LoadRecal evidence (synthetic protocol run)

- **Claimed TRL:** 4 (component validation). **Not TRL 5** — UCI public meter download failed
  (ChunkedEncodingError / schannel close; incomplete zip ~50–140 MB, BadZipFile).
- **Intended data:** ElectricityLoadDiagrams20112014
  (https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip, DOI 10.24432/C58C86, CC BY 4.0).
- **This run:** synthetic panel n=12 clients, chronological 2012-fit /
  2013H1-cal / 2013H2+ test masks matching the manuscript protocol.
- Median relative MAE: 0.034
- Fixed mean coverage: 0.901
- Adaptive scaled γ=0.02 mean coverage: 0.900

Re-run public-data TRL 5 after a complete verified UCI zip:
`python scripts/download_uci.py && python scripts/run_evidence.py --max-clients 30`
