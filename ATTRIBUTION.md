# Attribution

## Data

[uccmisl/5Gdataset](https://github.com/uccmisl/5Gdataset) at commit
`306d92eba81cb4f1195d8b8eba625666a02a10ec`, GPL-3.0, by D. Raca, D. Leahy, C. J. Sreenan and
J. J. Quinlan (University College Cork). It is downloaded by `odwi fetch` and not committed.
If you use it, cite:

> D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan, "Beyond Throughput, The Next Generation:
> A 5G Dataset with Channel and Context Metrics," ACM Multimedia Systems Conference (MMSys),
> 2020.

The traces were recorded with G-NetTrack Pro on an Irish operator's network in 2019-2020.

The committed model files (`models/`) are trained on this data. `models/golden.bin` contains
synthetic inputs only, not dataset rows.

## Software

PyTorch (BSD-3-Clause), ONNX (Apache-2.0), ONNX Runtime (MIT), scikit-learn (BSD-3-Clause),
pandas and NumPy (BSD-3-Clause) as Python libraries; GoogleTest (BSD-3-Clause) and Google
Benchmark (Apache-2.0), fetched by CMake at build time. No third-party code is copied.

## Methods

* The harmonic-mean throughput estimator and the rate-based player follow common practice in
  adaptive streaming, e.g. J. Jiang, V. Sekar, H. Zhang, "Improving Fairness, Efficiency, and
  Stability in HTTP-based Adaptive Video Streaming with FESTIVE," CoNEXT 2012.
* The linear QoE model follows X. Yin, A. Jindal, V. Sekar, B. Sinopoli, "A Control-Theoretic
  Approach for Dynamic Adaptive Video Streaming over HTTP," SIGCOMM 2015.
