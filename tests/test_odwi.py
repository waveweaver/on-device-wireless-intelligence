import numpy as np
import pandas as pd
import pytest

from odwi.abr import LADDER, simulate
from odwi.data import Trace, clean
from odwi.features import HIST, HORIZON, split_traces, trace_features
from odwi.models import Standardizer


def raw_frame(n=60, start="2019.12.01_10.00.00", gap_at=None, gap_len=0, dup_at=None):
    ts = pd.date_range(pd.to_datetime(start, format="%Y.%m.%d_%H.%M.%S"), periods=n, freq="1s")
    if gap_at is not None:
        ts = ts[:gap_at].append(ts[gap_at:] + pd.Timedelta(seconds=int(gap_len)))
    df = pd.DataFrame({
        "Timestamp": ts.strftime("%Y.%m.%d_%H.%M.%S"), "Speed": 30, "NetworkMode": "5G",
        "CellID": 12, "RSRP": -90.0, "RSRQ": -11.0, "SNR": 5.0, "CQI": 11.0, "RSSI": -80.0,
        "NRxRSRP": -91.0, "NRxRSRQ": -12.0, "DL_bitrate": np.arange(n) * 1000.0,
        "UL_bitrate": 10.0})
    if dup_at is not None:
        df = pd.concat([df.iloc[:dup_at + 1], df.iloc[[dup_at]], df.iloc[dup_at + 1:]])
    return df


def test_clean_removes_duplicates_and_sentinels():
    raw = raw_frame(dup_at=10)
    raw.loc[raw.index[5], "NRxRSRQ"] = 2147483647
    out, rep = clean(raw)
    assert rep["duplicate_timestamps"] == 1
    assert rep["nrxrsrq_sentinels"] == 1
    assert len(out) == 60
    assert out.dl_mbps.iloc[3] == pytest.approx(3.0)  # kbit/s -> Mbit/s


def test_short_gaps_filled_long_gaps_split_segments():
    out, rep = clean(raw_frame(gap_at=20, gap_len=2))
    assert out.segment.nunique() == 1 and rep["filled_seconds"] == 2
    out, rep = clean(raw_frame(gap_at=20, gap_len=10))
    assert out.segment.nunique() == 2 and rep["dropped_seconds_in_long_gaps"] == 10


def test_features_use_only_the_past_and_target_only_the_future():
    out, _ = clean(raw_frame(n=40))
    f = trace_features(Trace("Download/Static/x", "Download", "Static", out))
    row = f[f.t == 20].iloc[0]
    # dl_mbps at second s equals s (from the synthetic ramp)
    assert row.dl_last == pytest.approx(20.0)
    assert row.dl_mean == pytest.approx(np.mean(np.arange(20 - HIST + 1, 21)))
    assert row.cap_mbps == pytest.approx(np.mean(np.arange(21, 21 + HORIZON)))
    assert "speed_kmh" not in f.columns


def test_features_never_cross_a_long_gap():
    out, _ = clean(raw_frame(n=60, gap_at=30, gap_len=10))
    f = trace_features(Trace("Download/Static/x", "Download", "Static", out))
    for _, g in f.groupby("segment"):
        assert g.t.min() == HIST - 1  # each segment restarts its history window


def test_split_keeps_traces_whole_and_covers_every_group():
    traces = [Trace(f"{a}/{m}/t{i}", a, m, pd.DataFrame()) for a in ("Download", "Netflix")
              for m in ("Driving", "Static") for i in range(10)]
    s = split_traces(traces)
    assert len(s) == 40
    for a in ("Download", "Netflix"):
        for m in ("Driving", "Static"):
            got = {s[f"{a}/{m}/t{i}"] for i in range(10)}
            assert got == {"train", "val", "test"}
    assert split_traces(traces) == s  # deterministic


def test_standardizer_imputes_with_training_median():
    x = np.array([[1.0, 10.0], [3.0, np.nan], [5.0, 30.0]])
    sc = Standardizer().fit(x)
    z = sc.transform(np.array([[np.nan, np.nan]]))
    assert np.allclose(z, (sc.median - sc.mean) / sc.std)


def test_abr_perfect_estimate_never_rebuffers_on_constant_link():
    cap = np.full(300, 12.0)
    r = simulate(cap, lambda t, h: 12.0)
    assert r["rebuffer_s_per_min"] == pytest.approx(0.0)
    assert r["mean_bitrate_mbps"] == 8.0  # highest rung <= 0.9 x 12


def test_abr_overestimate_causes_rebuffering():
    cap = np.full(300, 3.0)
    good = simulate(cap, lambda t, h: 3.0)
    bad = simulate(cap, lambda t, h: 100.0)
    assert bad["rebuffer_s_per_min"] > good["rebuffer_s_per_min"]
    assert bad["mean_bitrate_mbps"] == LADDER.max()
