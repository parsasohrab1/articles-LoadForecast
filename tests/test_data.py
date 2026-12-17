from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_opsd_columns():
    df = pd.read_csv(ROOT / "data" / "de_at_nl_load_60min.csv")
    assert "DE_load_actual_entsoe_transparency" in df.columns
    assert len(df) > 1000


def test_maturity_claim_no_forbidden_label():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    blob = json.dumps(r).upper()
    assert "TRL4" not in blob
    assert "TRL5" not in blob
    assert "maturity level 5" in r["maturity_claim"].lower()


def test_results_structure():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    h = r["temporal_heldout"]
    assert h["n"] == 7532
    assert h["mae"] < h["baseline_entsoe_da_mae"]