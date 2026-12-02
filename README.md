# on-device-wireless-intelligence

Small models that run on a phone and predict what the 5G link will do next, using only what
the phone can see (signal quality, cell changes, recent throughput):

* the downlink throughput over the next 5 s,
* an early warning that throughput is about to drop,
* whether the user is driving or static.

The throughput model is exported to ONNX (fp32 and int8) and to a small header-only C++
runtime that runs one prediction in about 4 µs. The predictor is also plugged into an
adaptive video player simulation, to check whether better forecasts give a better viewing
experience.

The data is **real measurements** from a commercial network: the UCC 5G dataset (Raca et
al., MMSys 2020), 83 traces logged on Android phones in Ireland, static and in a car. All
experiments are offline, on recorded traces.

## Data and evaluation

* **Cleaning.** 188,711 raw rows → 200,626 seconds on a 1 s grid:
  * 7,968 duplicate timestamps removed;
  * 997 `2147483647` sentinel values in NRxRSRQ blanked;
  * gaps of up to 3 s filled;
  * longer gaps split a trace, and features never cross the split.
* **Features.** 31 features per second: mean, std, last value and change over a 10 s window
  for RSRP, RSRQ, SNR, CQI and neighbour-cell RSRP/RSRQ, plus share of time on 5G, handovers,
  and recent throughput statistics.
* **Split.** Whole traces go to train, validation or test (3:1:1, stratified by app and
  mobility), so test traces are never seen in training.
* **Confidence intervals.** 95% CIs resample whole test traces.

## Results

### Next-5 s throughput (file-download traces)

| Model | MAE (Mbps) | 95% CI | Within 25% | MAE driving | MAE static |
|---|---:|---|---:|---:|---:|
| Last value | 26.2 | 8.3-39.5 | 38.0% | 14.4 | 35.0 |
| Mean of last 10 s | 26.8 | 8.1-39.8 | 36.5% | 15.8 | 34.9 |
| Harmonic mean of last 5 s | 39.9 | 11.3-60.6 | 22.5% | 20.1 | 54.6 |
| **Gradient boosting** | **20.4** | 7.0-30.9 | **40.2%** | **12.3** | **26.5** |
| MLP 64-32 (deployed) | 21.5 | 7.2-32.5 | 37.5% | 12.9 | 27.9 |

The models cut the error by 18-22% compared with the last value. The CIs are wide because
there are only 4 file-download test traces. The small MLP is close to gradient boosting and
is the one exported, because it runs in a few microseconds without a tree library.

### Throughput-drop warning (next 5 s below half of the last 10 s; 15.7% of seconds)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Rule: last value < 0.5 × 10 s mean | 0.221 | 0.311 | 0.412 | 0.354 |
| **Gradient boosting** | **0.422** | **0.362** | **0.698** | **0.477** |
| MLP 64-32 | 0.403 | 0.343 | 0.654 | 0.450 |

Radio KPIs nearly double the PR-AUC of the throughput-only rule. Precision stays low: about
two in three warnings are false alarms.

### Driving vs static, from radio KPIs only

Logistic regression on the radio features (no GPS, no speed):
* per 10 s window: 79.8% balanced accuracy;
* per trace, by majority vote: 14 of the 15 test traces classified correctly.

### Deployment of the MLP

| Variant | MAE (Mbps) | Size | Latency, batch 1 |
|---|---:|---:|---:|
| PyTorch fp32 | 21.47 | – | – |
| ONNX fp32 (ONNX Runtime, called from Python) | 21.47 | 18.1 KiB | 48.8 µs |
| ONNX int8, dynamic quantization | 21.36 | 10.0 KiB | 59.4 µs |
| ONNX int8, static quantization | 22.21 | 11.3 KiB | 56.2 µs |
| **C++ runtime, fp32** (`cpp/`) | 21.47 | 20 KiB | **3.8 µs** |
| C++ runtime, int8 | – | – | 5.1 µs |

* C++ latencies are medians of 5 Google Benchmark repetitions on an 8-core x86 laptop CPU
  (AVX2). Their coefficient of variation is under 1%.
* ONNX Runtime latencies include the Python call overhead, which is most of the time for a
  model this small.
* int8 halves the file size, but for a 31-64-32-1 network it is **slower** than fp32 in both
  runtimes, because quantizing the input and dequantizing the output costs more than the
  arithmetic it saves.
* Static quantization also loses accuracy. Some individual predictions move by up to
  440 Mbps, because the calibration range does not cover rare peak-throughput inputs.

### Does a better predictor help video streaming?

A rate-based player streams 2 s chunks from a 1-40 Mbps bitrate ladder over the recorded
test traces, choosing each bitrate from a throughput estimate. QoE follows Yin et al.
(SIGCOMM 2015): mean bitrate − 8 × rebuffering s/min − 0.5 × mean switch size.

| Estimator | Mean bitrate (Mbps) | Rebuffering (s/min) | Mean switch (Mbps) | QoE |
|---|---:|---:|---:|---:|
| ML predictor (MLP) | 20.6 | 0.22 | 3.17 | 17.3 |
| **Harmonic mean of last 5 s** | **21.1** | 0.26 | **1.26** | **18.4** |
| Oracle (true future throughput) | 21.0 | 0.16 | 2.37 | 18.5 |

**The ML predictor does not improve QoE.** It rebuffers a little less than the harmonic
mean, but it switches bitrate far more often, which costs more QoE than it saves. The harmonic
mean is already within 1% of the oracle. A lower MAE does not by itself make a better player.
The predictor would need to be tuned for the player's objective, not for MAE.

## Reproduce

```bash
pip install -e ".[dev]"
odwi all                 # fetches the dataset at the pinned commit, then runs everything
pytest -q                # unit tests on synthetic traces

# C++ runtime (Linux / macOS)
cmake -S cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
ctest --test-dir build   # parity with ONNX Runtime on the committed golden inputs
build/runtime_bench
# Windows: cpp\build_msvc.cmd (Visual Studio 2022, CMake and Ninja on PATH)
```

`odwi all` writes every table in [reports/summary.md](reports/summary.md) and the files in
`reports/results/` and `models/`.

## Layout

```
src/odwi/data.py       fetch, clean and grid the traces
src/odwi/features.py   10 s window features, trace-level split
src/odwi/models.py     baselines, gradient boosting, the MLP
src/odwi/pipeline.py   the three prediction tasks, with trace bootstrap CIs
src/odwi/export.py     ONNX export, int8 quantization, C++ weight file, golden data
src/odwi/abr.py        adaptive video player simulation
cpp/                   header-only C++ runtime (fp32 + int8), GoogleTest parity tests, benchmark
models/                exported models (trained on the dataset, see ATTRIBUTION.md)
```

## Limitations

* 83 traces from one operator in one country, recorded in 2019-2020. There are only 4
  file-download test traces, hence the wide CIs.
* The logs come from a non-rooted Android app that samples about once per second. There are
  no PHY-layer measurements.
* The video player is a simulation over recorded throughput, so the player's own traffic
  does not affect the network.

## License

Code: MIT ([LICENSE](LICENSE)). The UCC 5G dataset is GPL-3.0 and is downloaded at run time,
not redistributed. The small model files in `models/` were trained on it
([ATTRIBUTION.md](ATTRIBUTION.md)).
