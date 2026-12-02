"""Train and evaluate the three tasks. Confidence intervals resample whole test traces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from .data import load_all
from .features import feature_columns, split_traces, trace_features


def build(root: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    traces = load_all(root)
    split = split_traces(traces)
    df = pd.concat([trace_features(t) for t in traces], ignore_index=True)
    df["split"] = df.trace.map(split)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    rep = pd.DataFrame([{"trace": t.name, **t.report} for t in traces])
    rep.to_csv(cache.parent / "cleaning_report.csv", index=False)
    return df


def trace_bootstrap(groups, err, n_boot=1000, seed=0):
    f = pd.DataFrame({"g": groups, "e": err}).groupby("g").e.agg(["sum", "count"])
    s, c = f["sum"].to_numpy(), f["count"].to_numpy()
    w = np.random.default_rng(seed).multinomial(len(s), np.full(len(s), 1 / len(s)), n_boot)
    b = (w @ s) / (w @ c)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def capacity(df: pd.DataFrame, out: Path, seed: int = 0):
    """Task A: next-5 s downlink throughput on the file-download traces (which keep the link
    busy, so throughput tracks what the network can deliver)."""
    d = df[(df.app == "Download") & df.cap_mbps.notna()]
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    cols = feature_columns(d)
    sc = M.Standardizer().fit(tr[cols].to_numpy())
    preds = dict(M.baselines(te))
    h = M.hgb("regression", seed).fit(sc.transform(tr[cols].to_numpy()),
                                      np.log1p(tr.cap_mbps))
    preds["gradient boosting"] = np.expm1(h.predict(sc.transform(te[cols].to_numpy())))
    net = M.train_mlp(sc.transform(tr[cols].to_numpy()), np.log1p(tr.cap_mbps.to_numpy()),
                      sc.transform(va[cols].to_numpy()), np.log1p(va.cap_mbps.to_numpy()),
                      "regression", seed=seed)
    preds["MLP 64-32 (deployed)"] = np.expm1(M.predict_mlp(net, sc.transform(te[cols].to_numpy())))
    y = te.cap_mbps.to_numpy()
    rows = []
    for name, p in preds.items():
        p = np.clip(p, 0, None)
        err = np.abs(p - y)
        lo, hi = trace_bootstrap(te.trace.to_numpy(), err, seed=seed)
        within = np.abs(p - y) <= 0.25 * np.maximum(y, 1.0)
        row = {"model": name, "mae_mbps": err.mean(), "mae_ci_lo": lo, "mae_ci_hi": hi,
               "median_abs_err": np.median(err), "within_25pct": within.mean()}
        for mob in ("Driving", "Static"):
            m = (te.mobility == mob).to_numpy()
            row[f"mae_{mob.lower()}"] = err[m].mean()
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "capacity.csv", index=False)
    meta = {"features": cols, "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
            "test_traces": int(te.trace.nunique())}
    return res, net, sc, cols, meta, te


def drop_warning(df: pd.DataFrame, out: Path, seed: int = 0) -> pd.DataFrame:
    """Task C: will throughput over the next 5 s fall below half of the last 10 s?"""
    from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

    d = df[(df.app == "Download") & df["drop_next"].notna() & (df.dl_mean > 1.0)]
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    cols = feature_columns(d)
    sc = M.Standardizer().fit(tr[cols].to_numpy())
    scores = {
        # heuristic: the last second already fell below half the recent mean
        "rule: last < 0.5 x mean": (va.dl_last / va.dl_mean.clip(lower=1e-6) < 0.5)
        .astype(float).to_numpy(),
    }
    h = M.hgb("classification", seed).fit(sc.transform(tr[cols].to_numpy()), tr["drop_next"])
    net = M.train_mlp(sc.transform(tr[cols].to_numpy()), tr["drop_next"].to_numpy(),
                      sc.transform(va[cols].to_numpy()), va["drop_next"].to_numpy(),
                      "classification", seed=seed)
    rows = []
    for name, f_val, f_te in [
        ("rule: last < 0.5 x mean", scores["rule: last < 0.5 x mean"],
         (te.dl_last / te.dl_mean.clip(lower=1e-6) < 0.5).astype(float).to_numpy()),
        ("gradient boosting", h.predict_proba(sc.transform(va[cols].to_numpy()))[:, 1],
         h.predict_proba(sc.transform(te[cols].to_numpy()))[:, 1]),
        ("MLP 64-32", M.predict_mlp(net, sc.transform(va[cols].to_numpy())),
         M.predict_mlp(net, sc.transform(te[cols].to_numpy()))),
    ]:
        p, r, t = precision_recall_curve(va["drop_next"], f_val)
        f1 = 2 * p * r / np.maximum(p + r, 1e-12)
        thr = t[np.nanargmax(f1[:-1])] if len(t) else 0.5
        flag = f_te >= thr
        yt = te["drop_next"].to_numpy().astype(bool)
        rows.append({"model": name, "pr_auc": average_precision_score(yt, f_te),
                     "f1": f1_score(yt, flag), "precision": (flag & yt).sum() / max(1, flag.sum()),
                     "recall": (flag & yt).sum() / max(1, yt.sum()),
                     "base_rate": yt.mean(), "test_rows": len(te)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "drop_warning.csv", index=False)
    return res


def mobility(df: pd.DataFrame, out: Path, seed: int = 0) -> pd.DataFrame:
    """Task B: driving or static, from 10 s of radio KPIs only (no GPS speed, no throughput),
    on all traces. Reported per window and per trace (majority vote)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    cols = feature_columns(df, include_throughput=False)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    sc = M.Standardizer().fit(tr[cols].to_numpy())
    rows = []
    for name, model in (("logistic regression", LogisticRegression(max_iter=2000)),
                        ("gradient boosting", M.hgb("classification", seed))):
        model.fit(sc.transform(tr[cols].to_numpy()), tr.driving)
        p = model.predict(sc.transform(te[cols].to_numpy()))
        per_trace = pd.DataFrame({"t": te.trace, "y": te.driving, "p": p}).groupby("t").mean()
        rows.append({"model": name,
                     "window_balanced_accuracy": balanced_accuracy_score(te.driving, p),
                     "trace_accuracy": float(((per_trace.p > 0.5) == (per_trace.y > 0.5)).mean()),
                     "test_traces": len(per_trace)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "mobility.csv", index=False)
    return res


def run(root: Path, out: Path, cache: Path, seed: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    df = build(root, cache)
    cap, net, sc, cols, meta, te = capacity(df, out, seed)
    print(cap.round(3).to_string(), flush=True)
    drop = drop_warning(df, out, seed)
    print(drop.round(3).to_string(), flush=True)
    mob = mobility(df, out, seed)
    print(mob.round(3).to_string(), flush=True)
    (out / "capacity_meta.json").write_text(json.dumps(meta, indent=2))
    return {"net": net, "scaler": sc, "cols": cols, "test": te}
