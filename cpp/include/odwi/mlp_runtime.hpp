// Header-only inference for the capacity MLP exported by `odwi export` (capacity_mlp.bin).
//
// Input: raw features as the app collects them (NaN = missing). Output: predicted downlink
// throughput for the next 5 s in Mbps. The runtime reproduces the exported graph:
//   x <- NaN ? median : x;  z <- (x - mean) / std;  hidden layers: ReLU(W z + b);
//   y <- min(W_out h + b_out, max_log);   Mbps <- max(exp(y) - 1, 0)
// Two paths: fp32, and int8 (per-output-row symmetric weight scales, the activation vector
// quantised with one dynamic scale per layer, int32 accumulation).
// No heap allocation after load(): buffers are sized once.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace odwi {

struct Layer {
    uint32_t out = 0, in = 0;
    std::vector<float> w, b;     // fp32 weights [out][in], bias [out]
    std::vector<int8_t> qw;      // int8 weights
    std::vector<float> scale;    // per output row
};

class MlpRuntime {
public:
    static MlpRuntime load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        char magic[4];
        f.read(magic, 4);
        if (std::memcmp(magic, "ODWI", 4) != 0) throw std::runtime_error("bad magic");
        MlpRuntime m;
        uint32_t n = 0;
        read(f, &n, 1);
        m.layers_.resize(n);
        for (auto& l : m.layers_) {
            read(f, &l.out, 1);
            read(f, &l.in, 1);
            l.w.resize(size_t(l.out) * l.in);
            l.b.resize(l.out);
            read(f, l.w.data(), l.w.size());
            read(f, l.b.data(), l.b.size());
        }
        const uint32_t n_in = m.layers_.front().in;
        for (auto* v : {&m.median_, &m.mean_, &m.std_}) {
            v->resize(n_in);
            read(f, v->data(), n_in);
        }
        read(f, &m.max_log_, 1);
        if (!f) throw std::runtime_error("truncated model file");
        m.quantize();
        size_t widest = n_in;
        for (const auto& l : m.layers_) widest = std::max<size_t>(widest, l.out);
        m.a_.resize(widest);
        m.b_.resize(widest);
        m.q_.resize(widest);
        return m;
    }

    [[nodiscard]] size_t n_inputs() const { return median_.size(); }

    [[nodiscard]] float predict(std::span<const float> x, bool int8 = false) const {
        if (x.size() != n_inputs()) throw std::invalid_argument("wrong feature count");
        for (size_t i = 0; i < x.size(); ++i) {
            const float v = std::isnan(x[i]) ? median_[i] : x[i];
            a_[i] = (v - mean_[i]) / std_[i];
        }
        float* in = a_.data();
        float* out = b_.data();
        for (size_t k = 0; k < layers_.size(); ++k) {
            const auto& l = layers_[k];
            const bool last = k + 1 == layers_.size();
            int8 ? dense_int8(l, in, out) : dense_fp32(l, in, out);
            if (!last)
                for (uint32_t j = 0; j < l.out; ++j) out[j] = std::max(out[j], 0.0f);
            std::swap(in, out);
        }
        return std::max(std::exp(std::min(in[0], max_log_)) - 1.0f, 0.0f);
    }

    [[nodiscard]] size_t fp32_weight_bytes() const {
        size_t s = 0;
        for (const auto& l : layers_) s += (l.w.size() + l.b.size()) * sizeof(float);
        return s + 3 * median_.size() * sizeof(float);
    }
    [[nodiscard]] size_t int8_weight_bytes() const {
        size_t s = 0;
        for (const auto& l : layers_)
            s += l.qw.size() + (l.b.size() + l.scale.size()) * sizeof(float);
        return s + 3 * median_.size() * sizeof(float);
    }

private:
    template <class T>
    static void read(std::ifstream& f, T* dst, size_t n) {
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n * sizeof(T)));
    }

    void quantize() {
        for (auto& l : layers_) {
            l.qw.resize(l.w.size());
            l.scale.resize(l.out);
            for (uint32_t j = 0; j < l.out; ++j) {
                float m = 0;
                for (uint32_t i = 0; i < l.in; ++i) m = std::max(m, std::abs(l.w[j * l.in + i]));
                const float s = std::max(m, 1e-12f) / 127.0f;
                l.scale[j] = s;
                for (uint32_t i = 0; i < l.in; ++i)
                    l.qw[j * l.in + i] = static_cast<int8_t>(
                        std::clamp(std::round(l.w[j * l.in + i] / s), -127.0f, 127.0f));
            }
        }
    }

    static void dense_fp32(const Layer& l, const float* x, float* y) {
        for (uint32_t j = 0; j < l.out; ++j) {
            const float* w = &l.w[size_t(j) * l.in];
            float acc = l.b[j];
            for (uint32_t i = 0; i < l.in; ++i) acc += w[i] * x[i];
            y[j] = acc;
        }
    }

    void dense_int8(const Layer& l, const float* x, float* y) const {
        float m = 0;
        for (uint32_t i = 0; i < l.in; ++i) m = std::max(m, std::abs(x[i]));
        const float sx = std::max(m, 1e-12f) / 127.0f;
        for (uint32_t i = 0; i < l.in; ++i)
            q_[i] = static_cast<int8_t>(std::clamp(std::round(x[i] / sx), -127.0f, 127.0f));
        for (uint32_t j = 0; j < l.out; ++j) {
            const int8_t* w = &l.qw[size_t(j) * l.in];
            int32_t acc = 0;
            for (uint32_t i = 0; i < l.in; ++i) acc += int32_t(w[i]) * int32_t(q_[i]);
            y[j] = float(acc) * sx * l.scale[j] + l.b[j];
        }
    }

    std::vector<Layer> layers_;
    std::vector<float> median_, mean_, std_;
    float max_log_ = 0.0f;  // output bound in log1p(Mbps)
    mutable std::vector<float> a_, b_;
    mutable std::vector<int8_t> q_;
};

}  // namespace odwi
