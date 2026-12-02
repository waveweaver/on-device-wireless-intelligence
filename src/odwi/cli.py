"""``odwi fetch | all`` - every result in reports/ comes from one ``odwi all`` run."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="odwi")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="reports/results")
    p.add_argument("--models", default="models")
    p.add_argument("cmd", choices=["fetch", "all"])
    args = p.parse_args(argv)

    from .data import fetch

    root = fetch(Path(args.raw))
    if args.cmd == "fetch":
        print(root)
        return

    from . import abr, export
    from . import models as M
    from .pipeline import run
    from .report import write

    out = Path(args.out)
    r = run(root, out, Path("data/features.parquet"))
    import pandas as pd

    df = pd.read_parquet("data/features.parquet")
    tr = df[(df.app == "Download") & (df.split == "train") & df.cap_mbps.notna()]
    dep = export.run(r["net"], r["scaler"], r["cols"], r["test"], tr[r["cols"]].to_numpy(),
                     Path(args.models), out)
    print(dep["variants"].round(4).to_string())
    pred = np.clip(np.expm1(M.predict_mlp(r["net"], r["scaler"].transform(
        r["test"][r["cols"]].to_numpy()))), 0, None)
    abr.run(r["test"], pred).to_csv(out / "abr.csv", index=False)
    (out / "run_metadata.json").write_text(json.dumps({
        "python": platform.python_version(), "seed": 0,
        "upstream_commit": __import__("odwi.data", fromlist=["x"]).UPSTREAM_COMMIT}, indent=2))
    write(out.parent)


if __name__ == "__main__":
    main()
