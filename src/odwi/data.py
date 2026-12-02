"""Load and clean the UCC 5G production dataset (Raca, Leahy, Sreenan, Quinlan, MMSys 2020).

83 traces logged at about 1 Hz by G-NetTrack Pro, a non-rooted Android app, on an Irish
operator's live network: file downloads, Netflix and Amazon Prime streaming, static and in a
car. The dataset is GPL-3.0 and is downloaded at a pinned commit, not redistributed.

Cleaning (each step is counted in the returned report):
* timestamps with several rows keep the last row; the trace is put on a 1 s grid and gaps of
  up to 3 s are filled (channel KPIs carried forward, bitrate linearly interpolated); longer
  gaps split the trace into segments, and features never cross a segment boundary;
* "-" means missing; NRxRSRQ uses 2147483647 as a missing-value sentinel.
"""

from __future__ import annotations

import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

UPSTREAM = "https://github.com/uccmisl/5Gdataset.git"
UPSTREAM_COMMIT = "306d92eba81cb4f1195d8b8eba625666a02a10ec"

CHANNEL = ["RSRP", "RSRQ", "SNR", "CQI", "RSSI", "NRxRSRP", "NRxRSRQ"]
MAX_GAP_S = 3


@dataclass
class Trace:
    name: str           # e.g. Download/Driving/B_2019.12.16_13.40.04
    app: str            # Download | Netflix | Amazon_Prime
    mobility: str       # Driving | Static
    frame: pd.DataFrame  # 1 s grid: KPIs, dl_mbps, ul_mbps, speed, mode_5g, handover, segment
    report: dict = field(default_factory=dict)


def fetch(raw_dir: Path) -> Path:
    repo = raw_dir / "5Gdataset"
    if not repo.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", UPSTREAM, str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", UPSTREAM_COMMIT], cwd=repo, check=True)
    out = raw_dir / "extracted"
    if not out.exists():
        with zipfile.ZipFile(repo / "5G-production-dataset.zip") as z:
            z.extractall(out)
    return out / "5G-production-dataset"


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rep = {"rows": len(raw)}
    df = raw.copy()
    df["ts"] = pd.to_datetime(df.Timestamp, format="%Y.%m.%d_%H.%M.%S")
    rep["duplicate_timestamps"] = int(df.ts.duplicated(keep="last").sum())
    df = df.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    for c in CHANNEL + ["DL_bitrate", "UL_bitrate", "Speed"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    sentinel = df.NRxRSRQ.abs() > 1e6
    rep["nrxrsrq_sentinels"] = int(sentinel.sum())
    df.loc[sentinel, "NRxRSRQ"] = np.nan
    df["mode_5g"] = (df.NetworkMode == "5G").astype(float)
    df["cell"] = df.CellID.astype(str)

    grid = pd.date_range(df.index[0], df.index[-1], freq="1s")
    g = df.reindex(grid)
    missing = g.DL_bitrate.isna()
    # Segment ids: a new segment starts after a gap longer than MAX_GAP_S seconds.
    run = missing.ne(missing.shift()).cumsum()
    gap_len = missing.groupby(run).transform("sum").where(missing, 0)
    long_gap = gap_len > MAX_GAP_S
    rep["filled_seconds"] = int((missing & ~long_gap).sum())
    rep["dropped_seconds_in_long_gaps"] = int(long_gap.sum())
    keep_cols = CHANNEL + ["Speed", "mode_5g", "cell"]
    g[keep_cols] = g[keep_cols].ffill(limit=MAX_GAP_S)
    for c in ("DL_bitrate", "UL_bitrate"):
        g[c] = g[c].interpolate(limit=MAX_GAP_S, limit_area="inside")
    g["segment"] = long_gap.cumsum()
    g = g[~long_gap].copy()
    g["handover"] = (g.cell != g.cell.shift()).astype(float)
    g.iloc[0, g.columns.get_loc("handover")] = 0.0
    out = pd.DataFrame({
        **{c: g[c] for c in CHANNEL},
        "speed_kmh": g.Speed,
        "mode_5g": g.mode_5g,
        "handover": g.handover,
        "dl_mbps": g.DL_bitrate / 1000.0,  # kbit/s -> Mbit/s
        "ul_mbps": g.UL_bitrate / 1000.0,
        "segment": g.segment.astype(int),
    }).reset_index(drop=True)
    rep["seconds"] = len(out)
    return out, rep


def load_all(root: Path) -> list[Trace]:
    traces = []
    for f in sorted(root.glob("*/*/**/*.csv")):
        rel = f.relative_to(root).as_posix()
        if "__MACOSX" in rel:
            continue
        parts = rel.split("/")
        frame, rep = clean(pd.read_csv(f, na_values=["-"]))
        traces.append(Trace(rel.removesuffix(".csv"), parts[0], parts[1], frame, rep))
    if not traces:
        raise FileNotFoundError(f"no traces under {root}; run `odwi fetch`")
    return traces
