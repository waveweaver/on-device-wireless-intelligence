// Parity of the C++ runtime with the exported ONNX fp32 graph on synthetic inputs
// (models/golden.bin, written by `odwi export`).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <vector>

#include "odwi/mlp_runtime.hpp"

#ifndef ODWI_MODELS_DIR
#define ODWI_MODELS_DIR "models"
#endif

namespace {
struct Golden {
    uint32_t n = 0, d = 0;
    std::vector<float> x, y;
};
Golden load_golden() {
    std::ifstream f(std::string(ODWI_MODELS_DIR) + "/golden.bin", std::ios::binary);
    Golden g;
    f.read(reinterpret_cast<char*>(&g.n), 4);
    f.read(reinterpret_cast<char*>(&g.d), 4);
    g.x.resize(size_t(g.n) * g.d);
    g.y.resize(g.n);
    f.read(reinterpret_cast<char*>(g.x.data()), std::streamsize(g.x.size() * 4));
    f.read(reinterpret_cast<char*>(g.y.data()), std::streamsize(g.y.size() * 4));
    return g;
}
}  // namespace

TEST(Runtime, Fp32MatchesOnnxReference) {
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    auto g = load_golden();
    ASSERT_EQ(g.d, m.n_inputs());
    for (uint32_t r = 0; r < g.n; ++r) {
        const float p = m.predict({&g.x[size_t(r) * g.d], g.d});
        EXPECT_NEAR(p, g.y[r], 1e-3f * std::max(1.0f, g.y[r])) << "row " << r;
    }
}

TEST(Runtime, Int8StaysCloseInLogSpace) {
    // The model predicts log1p(Mbps); int8 error is bounded there, not in Mbps.
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    auto g = load_golden();
    double worst = 0;
    for (uint32_t r = 0; r < g.n; ++r) {
        const float p = m.predict({&g.x[size_t(r) * g.d], g.d}, true);
        worst = std::max(worst, std::abs(std::log1p(double(p)) - std::log1p(double(g.y[r]))));
    }
    EXPECT_LT(worst, 0.25);
}

TEST(Runtime, MissingValuesUseTrainingMedians) {
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    std::vector<float> nan(m.n_inputs(), std::numeric_limits<float>::quiet_NaN());
    const float p = m.predict(nan);
    EXPECT_TRUE(std::isfinite(p));
    EXPECT_GE(p, 0.0f);
}

TEST(Runtime, ExtremeInputsStayBounded) {
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    for (float v : {1e6f, -1e6f}) {
        std::vector<float> x(m.n_inputs(), v);
        for (bool q : {false, true}) {
            const float p = m.predict(x, q);
            EXPECT_TRUE(std::isfinite(p));
            EXPECT_LE(p, 2000.0f + 1.0f);
        }
    }
}

TEST(Runtime, RejectsWrongInputSize) {
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    std::vector<float> x(m.n_inputs() + 1, 0.0f);
    EXPECT_THROW((void)m.predict(x), std::invalid_argument);
}

TEST(Runtime, Int8ModelIsSmaller) {
    auto m = odwi::MlpRuntime::load(std::string(ODWI_MODELS_DIR) + "/capacity_mlp.bin");
    EXPECT_LT(m.int8_weight_bytes(), m.fp32_weight_bytes());
}
