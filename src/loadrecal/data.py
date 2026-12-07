"""UCI ElectricityLoadDiagrams20112014 loading and hourly aggregation."""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
UCI_DOI = "https://doi.org/10.24432/C58C86"


def _zip_ok(zip_path: Path) -> bool:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            bad = zf.testzip()
            return bad is None and len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def download_uci(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "electricityloaddiagrams20112014.zip"
    alt = raw_dir / "uci_eld.zip"
    if (not zip_path.exists() or not _zip_ok(zip_path)) and alt.exists() and _zip_ok(alt):
        shutil.copy2(alt, zip_path)
    if zip_path.exists() and not _zip_ok(zip_path):
        print("Removing corrupt/truncated UCI zip:", zip_path)
        zip_path.unlink(missing_ok=True)
    if not zip_path.exists():
        print("Downloading UCI ElectricityLoadDiagrams20112014 ...")
        curl = shutil.which("curl") or shutil.which("curl.exe")
        if curl:
            cmd = [
                curl,
                "-L",
                "--retry",
                "5",
                "--retry-delay",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "30",
                "-o",
                str(zip_path),
                UCI_URL,
            ]
            subprocess.check_call(cmd)
        else:
            urlretrieve(UCI_URL, zip_path)
        if not _zip_ok(zip_path):
            raise zipfile.BadZipFile(f"Downloaded archive failed ZipFile check: {zip_path}")
    txts = [p for p in raw_dir.glob("**/*.txt") if p.name.startswith("LD2011")]
    if not txts:
        txts = list(raw_dir.glob("**/*.txt"))
    if not txts:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw_dir)
        txts = [p for p in raw_dir.glob("**/*.txt") if "MACOSX" not in str(p)]
    if not txts:
        raise FileNotFoundError("No .txt found after unzip")
    return txts[0]


def load_hourly(
    txt_path: Path,
    max_clients: int | None = None,
    zero_frac_max: float = 0.01,
) -> tuple[pd.DataFrame, list[str]]:
    """Return hourly kW DataFrame and kept client ids.

    Time stamps mark interval ends and are shifted by one 15-min interval before
    averaging to hourly kW, matching the manuscript protocol.
    """
    cols = list(pd.read_csv(txt_path, sep=";", nrows=0).columns)
    stamp_col = cols[0]
    all_clients = cols[1:]

    # Screen continuously active clients on a capped column set for speed.
    screen_n = min(len(all_clients), max(80, (max_clients or 20) * 4))
    screen_cols = all_clients[:screen_n]
    sample = pd.read_csv(
        txt_path,
        sep=";",
        index_col=0,
        usecols=[stamp_col] + screen_cols,
        decimal=",",
        low_memory=False,
    )
    sample.index = pd.to_datetime(sample.index, format="mixed")
    sample.index = sample.index - pd.Timedelta(minutes=15)
    for c in sample.columns:
        sample[c] = pd.to_numeric(sample[c], errors="coerce")
    span = sample.resample("h").mean().loc["2012-01-01":"2014-12-31"]
    keep: list[str] = []
    for c in span.columns:
        x = span[c].to_numpy(dtype=float)
        if np.isfinite(x).sum() < 0.95 * len(x):
            continue
        zero_frac = float(np.mean(np.nan_to_num(x, nan=0.0) <= 0.0))
        if zero_frac <= zero_frac_max:
            keep.append(c)
    if max_clients is not None:
        keep = keep[:max_clients]
    if not keep:
        raise RuntimeError("No clients passed the continuous-activity filter")

    df = pd.read_csv(
        txt_path,
        sep=";",
        index_col=0,
        usecols=[stamp_col] + keep,
        decimal=",",
        low_memory=False,
    )
    df.index = pd.to_datetime(df.index, format="mixed")
    df.index = df.index - pd.Timedelta(minutes=15)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    hourly = df.resample("h").mean()
    return hourly[keep], keep


def chronological_masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """2012 fit, 2013H1 calibration, 2013H2-2014 test (18 months)."""
    t = pd.DatetimeIndex(index)
    fit = np.asarray((t >= "2012-01-01") & (t < "2013-01-01"))
    cal = np.asarray((t >= "2013-01-01") & (t < "2013-07-01"))
    test = np.asarray((t >= "2013-07-01") & (t < "2015-01-01"))
    return {"fit": fit, "cal": cal, "test": test}


def make_synthetic_panel(
    n_clients: int = 8,
    n_hours: int = 24 * 900,
    seed: int = 0,
) -> tuple[pd.DataFrame, list[str]]:
    """Small synthetic panel for unit tests (seasonal + client scale)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2012-01-01", periods=n_hours, freq="h")
    hour = idx.hour.to_numpy()
    data = {}
    for i in range(n_clients):
        scale = 0.5 + i * 0.15
        base = scale * (
            1.2
            + 0.4 * np.sin(2 * np.pi * hour / 24)
            + 0.2 * np.sin(2 * np.pi * np.arange(n_hours) / (24 * 365))
        )
        noise = rng.normal(0, 0.05 * scale, size=n_hours)
        data[f"MT_{i:03d}"] = np.clip(base + noise, 0.01, None)
    return pd.DataFrame(data, index=idx), list(data)
