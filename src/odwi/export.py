"""Package the capacity MLP for devices and measure what quantisation costs.

The exported graph is self-contained: raw KPI features in (NaN allowed), Mbps out. Missing
values are replaced by the training medians and features standardised inside the graph, so an
app only has to fill a float array.

Variants compared on the same test windows:
  PyTorch fp32         the trained model
  ONNX fp32            torch.onnx export
  ONNX int8 dynamic    onnxruntime quantize_dynamic: int8 weights, activations quantised at run time
  ONNX int8 static     onnxruntime quantize_static, QDQ format, calibrated on 1,000 training windows
  C++ fp32 / int8      the hand-written runtime in cpp/ (measured by its own benchmark)
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np

MAX_MBPS = 2000.0  # output bound; the dataset's highest one-second rate is 533 Mbps


def deploy_module(net, scaler):
    import torch
    import torch.nn as nn

    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("median", torch.tensor(scaler.median, dtype=torch.float32))
            self.register_buffer("mean", torch.tensor(scaler.mean, dtype=torch.float32))
            self.register_buffer("std", torch.tensor(scaler.std, dtype=torch.float32))
            self.net = net

        def forward(self, x):
            x = torch.where(torch.isnan(x), self.median, x)
            y = self.net((x - self.mean) / self.std)
            # Bound the log-space output so out-of-range inputs cannot overflow exp(), then
            # exp(y) - 1 (the ONNX exporter has no expm1 operator).
            y = torch.clamp(y, max=float(np.log1p(MAX_MBPS)))
            return torch.clamp(torch.exp(y) - 1.0, min=0.0)

    return Deploy().eval()


def export_onnx(module, n_in: int, path: Path) -> None:
    import torch

    x = torch.zeros(1, n_in)
    torch.onnx.export(module, (x,), str(path), input_names=["features"],
                      output_names=["mbps"], dynamic_axes={"features": {0: "batch"},
                                                           "mbps": {0: "batch"}},
                      opset_version=17, dynamo=False)


def quantize(fp32: Path, calib: np.ndarray, out_dir: Path) -> dict[str, Path]:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    dyn, sta = out_dir / "capacity_int8_dynamic.onnx", out_dir / "capacity_int8_static.onnx"
    quantize_dynamic(str(fp32), str(dyn), weight_type=QuantType.QInt8)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib[i:i + 1] for i in range(len(calib)))

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"features": x}

    quantize_static(str(fp32), str(sta), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True)
    return {"ONNX int8 dynamic": dyn, "ONNX int8 static": sta}


def latency_us(sess, x: np.ndarray, runs: int = 3000) -> float:
    one = x[:1]
    for _ in range(200):
        sess.run(None, {"features": one})
    times = []
    for i in range(runs):
        row = x[i % len(x):i % len(x) + 1]
        t0 = time.perf_counter()
        sess.run(None, {"features": row})
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e6)


def write_cpp_weights(net, scaler, path: Path) -> None:
    """Little-endian binary for cpp/: magic, n_layers, then per layer (out, in, W row-major,
    b), then the imputation/standardisation vectors."""
    import torch.nn as nn

    linears = [m for m in net if isinstance(m, nn.Linear)]
    with path.open("wb") as f:
        f.write(b"ODWI")
        f.write(struct.pack("<I", len(linears)))
        for lin in linears:
            w = lin.weight.detach().numpy().astype("<f4")
            b = lin.bias.detach().numpy().astype("<f4")
            f.write(struct.pack("<II", w.shape[0], w.shape[1]))
            f.write(w.tobytes())
            f.write(b.tobytes())
        for v in (scaler.median, scaler.mean, scaler.std):
            f.write(np.asarray(v, dtype="<f4").tobytes())
        f.write(struct.pack("<f", float(np.log1p(MAX_MBPS))))


def golden(onnx_fp32: Path, scaler, path: Path, seed: int = 0) -> None:
    """Synthetic inputs (with NaNs) and the ONNX fp32 outputs, for the C++ parity test.
    Synthetic on purpose: no dataset rows are committed. Drawn around the training
    distribution (mean + std * N(0, 1)), so they exercise the realistic operating range."""
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    n_in = len(scaler.mean)
    x = (scaler.mean + scaler.std * rng.normal(0, 1, (64, n_in))).astype(np.float32)
    x[rng.random(x.shape) < 0.05] = np.nan
    y = ort.InferenceSession(str(onnx_fp32)).run(None, {"features": x})[0][:, 0]
    with path.open("wb") as f:
        f.write(struct.pack("<II", *x.shape))
        f.write(x.astype("<f4").tobytes())
        f.write(y.astype("<f4").tobytes())


def run(net, scaler, cols, test_df, train_x: np.ndarray, models_dir: Path, out: Path) -> dict:
    import onnxruntime as ort
    import torch

    models_dir.mkdir(parents=True, exist_ok=True)
    mod = deploy_module(net, scaler)
    fp32 = models_dir / "capacity_fp32.onnx"
    export_onnx(mod, len(cols), fp32)
    calib = train_x[np.random.default_rng(0).choice(len(train_x), 1000, replace=False)]
    paths = {"ONNX fp32": fp32, **quantize(fp32, calib.astype(np.float32), models_dir)}

    x = test_df[cols].to_numpy().astype(np.float32)
    y = test_df.cap_mbps.to_numpy()
    with torch.no_grad():
        ref = mod(torch.tensor(x)).numpy()[:, 0]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    rows = [{"variant": "PyTorch fp32", "mae_mbps": float(np.abs(ref - y).mean()),
             "max_abs_diff_vs_pytorch": 0.0, "size_bytes": None, "latency_us_batch1": None}]
    for name, p in paths.items():
        sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        pred = sess.run(None, {"features": x})[0][:, 0]
        rows.append({"variant": name, "mae_mbps": float(np.abs(pred - y).mean()),
                     "max_abs_diff_vs_pytorch": float(np.abs(pred - ref).max()),
                     "size_bytes": p.stat().st_size, "latency_us_batch1": latency_us(sess, x)})
    write_cpp_weights(net, scaler, models_dir / "capacity_mlp.bin")
    golden(fp32, scaler, models_dir / "golden.bin")
    (models_dir / "features.json").write_text(json.dumps(cols, indent=1))
    import pandas as pd

    res = pd.DataFrame(rows)
    res.to_csv(out / "deployment.csv", index=False)
    return {"variants": res}
