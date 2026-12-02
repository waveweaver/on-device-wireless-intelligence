"""Per-second feature windows and targets.

At each second t the model may only use what a phone app could read up to and including t:
the last HIST seconds of channel KPIs (RSRP, RSRQ, SNR, CQI, NR RSRP/RSRQ), network mode,
handovers (serving-cell changes), and the app's own downlink throughput. GPS speed is kept
out of every model input (it is used only to label mobility).

Targets:
  cap_mbps     mean downlink throughput over the next HORIZON seconds (t+1 .. t+HORIZON)
  drop_next    1 if cap_mbps < DROP_RATIO x the mean of the last HIST seconds
  driving      1 for traces recorded in a car
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .data import Trace

HIST = 10
HORIZON = 5
DROP_RATIO = 0.5
CHANNEL_FEATURES = ["RSRP", "RSRQ", "SNR", "CQI", "NRxRSRP", "NRxRSRQ"]


def _roll(s: pd.Series, how: str) -> pd.Series:
    r = s.rolling(HIST, min_periods=HIST)
    return getattr(r, how)()


def trace_features(tr: Trace) -> pd.DataFrame:
    parts = []
    for seg, f in tr.frame.groupby("segment", sort=False):
        f = f.reset_index(drop=True)
        out = pd.DataFrame(index=f.index)
        for c in CHANNEL_FEATURES:
            out[f"{c}_mean"] = _roll(f[c], "mean")
            out[f"{c}_std"] = _roll(f[c], "std")
            out[f"{c}_last"] = f[c]
            out[f"{c}_delta"] = f[c] - f[c].shift(HIST - 1)
        dl = f.dl_mbps
        out["dl_mean"] = _roll(dl, "mean")
        out["dl_std"] = _roll(dl, "std")
        out["dl_last"] = dl
        out["dl_max"] = _roll(dl, "max")
        # Harmonic mean of the last 5 s, the classic estimator in adaptive video players.
        out["dl_hmean5"] = 5.0 / (1.0 / dl.clip(lower=0.01)).rolling(5, min_periods=5).sum()
        out["mode_5g_share"] = _roll(f.mode_5g, "mean")
        out["handovers"] = _roll(f.handover, "sum")
        fut = dl[::-1].rolling(HORIZON, min_periods=HORIZON).mean()[::-1].shift(-1)
        out["cap_mbps"] = fut
        out["drop_next"] = (fut < DROP_RATIO * out.dl_mean).astype(float).where(fut.notna())
        out["t"] = np.arange(len(f))
        out["segment"] = seg
        parts.append(out)
    df = pd.concat(parts, ignore_index=True)
    df["trace"], df["app"], df["mobility"] = tr.name, tr.app, tr.mobility
    df["driving"] = float(tr.mobility == "Driving")
    return df.dropna(subset=[c for c in df.columns if c.endswith("_mean") and
                             not c.startswith("NRx")] + ["dl_hmean5"])


def feature_columns(df: pd.DataFrame, include_throughput: bool = True) -> list[str]:
    cols = [c for c in df.columns if any(c.startswith(p) for p in CHANNEL_FEATURES)]
    cols += ["mode_5g_share", "handovers"]
    if include_throughput:
        cols += ["dl_mean", "dl_std", "dl_last", "dl_max", "dl_hmean5"]
    return cols


def split_traces(traces: list[Trace], seed: str = "odwi") -> dict[str, str]:
    """Whole traces go to train / val / test, stratified by (app, mobility): in each group
    the traces are ordered by a hash and dealt 3:1:1. Deterministic."""
    out: dict[str, str] = {}
    groups: dict[tuple[str, str], list[str]] = {}
    for t in traces:
        groups.setdefault((t.app, t.mobility), []).append(t.name)
    for names in groups.values():
        names.sort(key=lambda n: hashlib.sha256((seed + n).encode()).hexdigest())
        for i, n in enumerate(names):
            out[n] = ("train", "train", "train", "val", "test")[i % 5]
    return out
