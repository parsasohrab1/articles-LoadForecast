#!/usr/bin/env python3
"""Download OPSD time_series and extract DE/AT/NL load actual+forecast columns."""
from pathlib import Path
import csv, io, urllib.request
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"; DATA.mkdir(parents=True, exist_ok=True)
out = DATA/"de_at_nl_load_60min.csv"
if out.exists() and out.stat().st_size > 1000:
    print("skip", out); raise SystemExit(0)
url = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
keep = {"utc_timestamp","DE_load_actual_entsoe_transparency","DE_load_forecast_entsoe_transparency",
        "AT_load_actual_entsoe_transparency","AT_load_forecast_entsoe_transparency",
        "NL_load_actual_entsoe_transparency","NL_load_forecast_entsoe_transparency"}
print("fetch", url)
req = urllib.request.Request(url, headers={"User-Agent":"loadforecast/1.0"})
with urllib.request.urlopen(req, timeout=600) as r, open(out,"w",newline="",encoding="utf-8") as w:
    text = io.TextIOWrapper(r, encoding="utf-8")
    reader = csv.DictReader(text)
    fields = [c for c in reader.fieldnames if c in keep]
    writer = csv.DictWriter(w, fieldnames=fields); writer.writeheader()
    n=0
    for row in reader:
        if row.get("DE_load_actual_entsoe_transparency"):
            writer.writerow({k: row.get(k,"") for k in fields}); n+=1
print("wrote", n, "rows")
