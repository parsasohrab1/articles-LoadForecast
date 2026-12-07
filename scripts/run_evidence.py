from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loadrecal.evidence import run_evidence
import argparse
p = argparse.ArgumentParser()
p.add_argument("--max-clients", type=int, default=30)
args = p.parse_args()
run_evidence(max_clients=args.max_clients)
