"""CLI entry point."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="LoadRecal day-ahead interval evidence run")
    p.add_argument("--max-clients", type=int, default=40)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args(argv)
    from .evidence import run_evidence

    run_evidence(max_clients=args.max_clients, out_dir=args.out)


if __name__ == "__main__":
    main()
