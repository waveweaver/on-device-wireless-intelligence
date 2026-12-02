"""What the capacity predictor is worth to an application: trace-driven adaptive video.

A SIMULATION, not a measurement on a phone. Each held-out file-download trace supplies the
per-second throughput the network delivered, which is used as the capacity available to a
simulated video player:

* 2 s chunks, bitrate ladder 1 / 2.5 / 5 / 8 / 16 / 25 / 40 Mbps, 30 s maximum buffer,
  playback starts once 4 s are buffered;
* before each chunk the player picks the highest bitrate <= 0.9 x its throughput estimate.

Estimators compared:
  harmonic mean   of the last 5 chunk download rates (what rate-based players use)
  ML predictor    the deployed MLP's next-5 s prediction at the request time
  oracle          the true mean throughput over the next 5 s (an upper bound, not achievable)

QoE (linear, as in Yin et al., SIGCOMM 2015): mean bitrate - 8 x rebuffer seconds per
minute - 0.5 x mean absolute bitrate change between chunks (all in Mbps).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LADDER = np.array([1.0, 2.5, 5.0, 8.0, 16.0, 25.0, 40.0])
CHUNK_S, MAX_BUF_S, START_BUF_S, SAFETY = 2.0, 30.0, 4.0, 0.9


def simulate(cap: np.ndarray, estimate) -> dict:
    """cap: Mbps per second. estimate(t, history) -> Mbps; t = current time in seconds."""
    t, buf, played, rebuf, started = 0.0, 0.0, 0.0, 0.0, False
    history: list[float] = []
    rates: list[float] = []
    T = len(cap) - 6
    while t < T:
        est = estimate(t, history)
        rate = LADDER[LADDER <= SAFETY * est].max(initial=LADDER[0])
        need = rate * CHUNK_S  # megabits
        t0 = t
        while need > 1e-9 and t < T:  # download, one second of capacity at a time
            sec = int(t)
            avail = max(cap[sec], 1e-3) * (sec + 1 - t)
            take = min(need, avail)
            dt = take / max(cap[sec], 1e-3)
            need -= take
            t += dt
            if started:
                stall = max(0.0, dt - buf)
                rebuf += stall
                played += min(dt, buf)
                buf = max(0.0, buf - dt)
        if need > 1e-9:
            break
        history.append(rate * CHUNK_S / max(t - t0, 1e-6))
        rates.append(rate)
        buf += CHUNK_S
        if not started and buf >= START_BUF_S:
            started = True
        if buf > MAX_BUF_S:  # wait for the buffer to drain before the next request
            wait = buf - MAX_BUF_S
            t += wait
            played += wait
            buf = MAX_BUF_S
    r = np.array(rates)
    minutes = max(played + rebuf, 1e-6) / 60.0
    switch = float(np.mean(np.abs(np.diff(r)))) if len(r) > 1 else 0.0
    mean_rate = float(r.mean()) if len(r) else 0.0
    return {"mean_bitrate_mbps": mean_rate, "rebuffer_s_per_min": rebuf / minutes,
            "mean_switch_mbps": switch, "chunks": len(r),
            "qoe": mean_rate - 8.0 * rebuf / minutes - 0.5 * switch}


def run(test_df: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    """test_df: feature rows of held-out Download traces (one per second, with columns trace,
    segment, t, dl_last, cap_mbps); predictions: the deployed model's output for each row."""
    d = test_df.assign(pred=predictions)
    rows = []
    for trace, g in d.groupby("trace"):
        seg = g.segment.value_counts().idxmax()  # longest continuous segment
        g = g[g.segment == seg].sort_values("t")
        cap = g.dl_last.to_numpy()  # throughput delivered in each second
        pred = g.pred.to_numpy()
        future = g.cap_mbps.to_numpy()

        def harmonic(t, hist, cap=cap):
            h = hist[-5:]
            return len(h) / sum(1.0 / max(x, 1e-3) for x in h) if h else cap[0]

        def ml(t, hist, pred=pred):
            return pred[min(int(t), len(pred) - 1)]

        def oracle(t, hist, future=future, cap=cap):
            v = future[min(int(t), len(future) - 1)]
            return v if np.isfinite(v) else cap[min(int(t), len(cap) - 1)]

        for name, est in (("harmonic mean", harmonic), ("ML predictor", ml),
                          ("oracle (upper bound)", oracle)):
            rows.append({"trace": trace, "estimator": name, "seconds": len(cap),
                         **simulate(cap, est)})
    return pd.DataFrame(rows)
