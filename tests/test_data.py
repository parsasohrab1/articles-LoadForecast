from pathlib import Path
import json, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def test_opsd():
  df=pd.read_csv(ROOT/'data'/'de_at_nl_load_60min.csv')
  assert 'DE_load_actual_entsoe_transparency' in df.columns
  assert len(df)>1000
def test_trl5():
  r=json.load(open(ROOT/'results'/'results.json'))
  assert r['trl_claim'].startswith('TRL5')
  assert 'TRL4' not in json.dumps(r)
