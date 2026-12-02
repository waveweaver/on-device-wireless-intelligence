// Single-prediction latency of the C++ runtime (fp32 and int8), as an app would call it.
#include <benchmark/benchmark.h>

#include <random>
#include <vector>

#include "odwi/mlp_runtime.hpp"

#ifndef ODWI_MODELS_DIR
#define ODWI_MODELS_DIR "models"
#endif

static void run(benchmark::State& state, bool int8) {
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    std::mt19937 rng(1);
    std::normal_distribution<float> z(0.0f, 20.0f);
    std::vector<std::vector<float>> xs(256, std::vector<float>(m.n_inputs()));
    for (auto& x : xs)
        for (auto& v : x) v = z(rng);
    size_t i = 0;
    for (auto _ : state) {
        benchmark::DoNotOptimize(m.predict(xs[i++ & 255], int8));
    }
    state.counters["weight_bytes"] =
        static_cast<double>(int8 ? m.int8_weight_bytes() : m.fp32_weight_bytes());
}

static void BM_Fp32(benchmark::State& s) { run(s, false); }
static void BM_Int8(benchmark::State& s) { run(s, true); }
BENCHMARK(BM_Fp32);
BENCHMARK(BM_Int8);
BENCHMARK_MAIN();
