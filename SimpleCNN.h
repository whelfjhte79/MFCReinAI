#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _CUDA_GPU_
// This header keeps CUDA compatibility guards, but does not call kernels directly.
#include "kernel.cuh"
#endif

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cnn {

using V1D = std::vector<float>;
using V2D = std::vector<V1D>;
using V3D = std::vector<V2D>;
using V4D = std::vector<V3D>;
using V5D = std::vector<V4D>;

enum class LAYER {
    Conv, Pool, Act, Padding, FC, Norm, Dropout, Flatten, None
};

enum class POOLING {
    Max, Average, Min
};

enum class ACTIVATION {
    None, Error, Sigmoid, ReLU, Leaky_ReLU, TanH, Maxout, ELU, Softmax
};

enum class OPTIMIZER {
    GD, Mini_SGD, Momentum, Adagrad, RMSProp, Adam, Nadam
};

enum class LOSS {
    MSE, RMSE, BinaryCrossentropy, CategoricalCrossentropy, SparseCategoricalCrossentropy
};

namespace detail {

inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

inline float clampFloat(float value, float low, float high) {
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

inline float clippedExp(float value) {
    return std::exp(clampFloat(value, -80.0f, 80.0f));
}

inline void checkRectangular(const V2D& data, const char* message) {
    if (data.empty())
        return;
    const size_t w = data[0].size();
    for (size_t y = 0; y < data.size(); ++y)
        require(data[y].size() == w, message);
}

inline void checkRectangular(const V3D& data, const char* message) {
    if (data.empty())
        return;
    const size_t h = data[0].size();
    const size_t w = h ? data[0][0].size() : 0;
    for (size_t c = 0; c < data.size(); ++c) {
        require(data[c].size() == h, message);
        checkRectangular(data[c], message);
        if (h)
            require(data[c][0].size() == w, message);
    }
}

inline void checkRectangular(const V4D& data, const char* message) {
    if (data.empty())
        return;
    const size_t c = data[0].size();
    const size_t h = c ? data[0][0].size() : 0;
    const size_t w = (c && h) ? data[0][0][0].size() : 0;
    for (size_t n = 0; n < data.size(); ++n) {
        require(data[n].size() == c, message);
        for (size_t ch = 0; ch < data[n].size(); ++ch) {
            require(data[n][ch].size() == h, message);
            checkRectangular(data[n][ch], message);
            if (h)
                require(data[n][ch][0].size() == w, message);
        }
    }
}

template <typename T>
inline void write(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
inline bool read(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return in.good();
}

inline void writeV1D(std::ostream& out, const V1D& data) {
    const uint32_t n = static_cast<uint32_t>(data.size());
    write(out, n);
    if (n)
        out.write(reinterpret_cast<const char*>(data.data()), sizeof(float) * n);
}

inline bool readV1D(std::istream& in, V1D& data, uint32_t maxSize = 100000000u) {
    uint32_t n = 0;
    if (!read(in, n) || n > maxSize)
        return false;
    data.resize(n);
    if (n)
        in.read(reinterpret_cast<char*>(data.data()), sizeof(float) * n);
    return in.good();
}

inline void writeV2D(std::ostream& out, const V2D& data) {
    const uint32_t rows = static_cast<uint32_t>(data.size());
    write(out, rows);
    for (size_t r = 0; r < data.size(); ++r)
        writeV1D(out, data[r]);
}

inline bool readV2D(std::istream& in, V2D& data, uint32_t maxRows = 1000000u) {
    uint32_t rows = 0;
    if (!read(in, rows) || rows > maxRows)
        return false;
    data.resize(rows);
    for (uint32_t r = 0; r < rows; ++r)
        if (!readV1D(in, data[r]))
            return false;
    return true;
}

inline void writeV3D(std::ostream& out, const V3D& data) {
    const uint32_t a = static_cast<uint32_t>(data.size());
    write(out, a);
    for (size_t i = 0; i < data.size(); ++i)
        writeV2D(out, data[i]);
}

inline bool readV3D(std::istream& in, V3D& data, uint32_t maxA = 100000u) {
    uint32_t a = 0;
    if (!read(in, a) || a > maxA)
        return false;
    data.resize(a);
    for (uint32_t i = 0; i < a; ++i)
        if (!readV2D(in, data[i]))
            return false;
    return true;
}

inline void writeV4D(std::ostream& out, const V4D& data) {
    const uint32_t a = static_cast<uint32_t>(data.size());
    write(out, a);
    for (size_t i = 0; i < data.size(); ++i)
        writeV3D(out, data[i]);
}

inline bool readV4D(std::istream& in, V4D& data, uint32_t maxA = 100000u) {
    uint32_t a = 0;
    if (!read(in, a) || a > maxA)
        return false;
    data.resize(a);
    for (uint32_t i = 0; i < a; ++i)
        if (!readV3D(in, data[i]))
            return false;
    return true;
}

inline V3D zeros3D(size_t c, size_t h, size_t w) {
    return V3D(c, V2D(h, V1D(w, 0.0f)));
}

inline V4D zeros4D(size_t n, size_t c, size_t h, size_t w) {
    return V4D(n, zeros3D(c, h, w));
}

} // namespace detail

class Tensor4D {
public:
    Tensor4D() {}
    Tensor4D(int n, int c, int h, int w, float value = 0.0f) {
        reset(n, c, h, w, value);
    }

    void reset(int n, int c, int h, int w, float value = 0.0f) {
        N = std::max(0, n);
        C = std::max(0, c);
        H = std::max(0, h);
        W = std::max(0, w);
        data.assign(static_cast<size_t>(N) * C * H * W, value);
    }

    float& operator()(int n, int c, int y, int x) {
        return data[index(n, c, y, x)];
    }

    const float& operator()(int n, int c, int y, int x) const {
        return data[index(n, c, y, x)];
    }

    size_t index(int n, int c, int y, int x) const {
        return ((static_cast<size_t>(n) * C + c) * H + y) * W + x;
    }

    bool empty() const { return data.empty(); }
    size_t size() const { return data.size(); }

    static Tensor4D fromV4D(const V4D& src) {
        detail::checkRectangular(src, "Tensor4D::fromV4D: non-rectangular input");
        if (src.empty() || src[0].empty() || src[0][0].empty())
            return Tensor4D();

        Tensor4D t(static_cast<int>(src.size()),
            static_cast<int>(src[0].size()),
            static_cast<int>(src[0][0].size()),
            static_cast<int>(src[0][0][0].size()));

        for (int n = 0; n < t.N; ++n)
            for (int c = 0; c < t.C; ++c)
                for (int y = 0; y < t.H; ++y)
                    for (int x = 0; x < t.W; ++x)
                        t(n, c, y, x) = src[n][c][y][x];
        return t;
    }

    V4D toV4D() const {
        V4D out = detail::zeros4D(N, C, H, W);
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < C; ++c)
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x)
                        out[n][c][y][x] = (*this)(n, c, y, x);
        return out;
    }

    int N = 0, C = 0, H = 0, W = 0;
    std::vector<float> data;
};

class MemoryManager {
public:
    template <typename T>
    void clear(T& data) {
        T empty;
        data.swap(empty);
    }

    void deleteV2D(V2D* data) { if (data) clear(*data); }
    void deleteV3D(V3D* data) { if (data) clear(*data); }
    void deleteV4D(V4D* data) { if (data) clear(*data); }
};

class RandomGen {
public:
    RandomGen(float minValue, float maxValue)
        : m_rng(std::random_device{}()), m_floatDist(minValue, maxValue), m_intDist(0, 1), m_useInt(false) {}

    RandomGen(int minValue, int maxValue)
        : m_rng(std::random_device{}()), m_floatDist(0.0f, 1.0f), m_intDist(minValue, maxValue), m_useInt(true) {}

    float getGenRandNumber() { return m_floatDist(m_rng); }
    float getGenRandInt() { return static_cast<float>(m_intDist(m_rng)); }

    void randGen(V1D& data) {
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = m_useInt ? getGenRandInt() : getGenRandNumber();
    }

    void randGen(V2D& data) {
        for (size_t i = 0; i < data.size(); ++i)
            randGen(data[i]);
    }

    void randGen(V3D& data, bool initialized) {
        if (!initialized)
            for (size_t i = 0; i < data.size(); ++i)
                randGen(data[i]);
    }

private:
    std::mt19937 m_rng;
    std::uniform_real_distribution<float> m_floatDist;
    std::uniform_int_distribution<int> m_intDist;
    bool m_useInt;
};

class Optimizer {
public:
    Optimizer() {}
    explicit Optimizer(OPTIMIZER opt) : m_type(opt) {}

    void setType(OPTIMIZER opt) { m_type = opt; }
    OPTIMIZER type() const { return m_type; }

    float update(float weight, float gradient, float& m, float& v, int step, float learningRate) const {
        gradient = clip(gradient);

        if (m_type == OPTIMIZER::GD || m_type == OPTIMIZER::Mini_SGD)
            return weight - learningRate * gradient;

        if (m_type == OPTIMIZER::Momentum) {
            m = m_momentum * m + gradient;
            return weight - learningRate * m;
        }

        if (m_type == OPTIMIZER::Adagrad) {
            v += gradient * gradient;
            return weight - learningRate * gradient / (std::sqrt(v) + m_epsilon);
        }

        if (m_type == OPTIMIZER::RMSProp) {
            v = m_rho * v + (1.0f - m_rho) * gradient * gradient;
            return weight - learningRate * gradient / (std::sqrt(v) + m_epsilon);
        }

        const int safeStep = std::max(step, 1);
        m = m_beta1 * m + (1.0f - m_beta1) * gradient;
        v = m_beta2 * v + (1.0f - m_beta2) * gradient * gradient;

        const float mHat = m / (1.0f - std::pow(m_beta1, static_cast<float>(safeStep)));
        const float vHat = v / (1.0f - std::pow(m_beta2, static_cast<float>(safeStep)));

        if (m_type == OPTIMIZER::Nadam) {
            const float gHat = gradient / (1.0f - std::pow(m_beta1, static_cast<float>(safeStep)));
            const float nesterov = m_beta1 * mHat + (1.0f - m_beta1) * gHat;
            return weight - learningRate * nesterov / (std::sqrt(vHat) + m_epsilon);
        }

        return weight - learningRate * mHat / (std::sqrt(vHat) + m_epsilon);
    }

    void setClip(float clipValue) {
        m_clip = clipValue > 0.0f ? clipValue : 1.0f;
    }

    float clip(float value) const {
        if (value > m_clip) return m_clip;
        if (value < -m_clip) return -m_clip;
        return value;
    }

private:
    OPTIMIZER m_type = OPTIMIZER::Adam;
    float m_beta1 = 0.9f;
    float m_beta2 = 0.999f;
    float m_epsilon = 1e-7f;
    float m_clip = 5.0f;
    float m_momentum = 0.9f;
    float m_rho = 0.9f;
};

inline float activateValue(float value, ACTIVATION act) {
    if (act == ACTIVATION::ReLU) return value > 0.0f ? value : 0.0f;
    if (act == ACTIVATION::Leaky_ReLU) return value > 0.0f ? value : 0.01f * value;
    if (act == ACTIVATION::TanH) return std::tanh(value);
    if (act == ACTIVATION::Sigmoid) return 1.0f / (1.0f + detail::clippedExp(-value));
    if (act == ACTIVATION::ELU) return value >= 0.0f ? value : 0.1f * (detail::clippedExp(value) - 1.0f);
    return value;
}

inline float activationDerivativeFromActivated(float activatedValue, ACTIVATION act) {
    if (act == ACTIVATION::ReLU) return activatedValue > 0.0f ? 1.0f : 0.0f;
    if (act == ACTIVATION::Leaky_ReLU) return activatedValue > 0.0f ? 1.0f : 0.01f;
    if (act == ACTIVATION::TanH) return 1.0f - activatedValue * activatedValue;
    if (act == ACTIVATION::Sigmoid) return activatedValue * (1.0f - activatedValue);
    if (act == ACTIVATION::ELU) return activatedValue >= 0.0f ? 1.0f : activatedValue + 0.1f;
    return 1.0f;
}

inline void applySoftmax(V1D& data) {
    if (data.empty())
        return;

    float maxValue = -std::numeric_limits<float>::max();
    for (size_t i = 0; i < data.size(); ++i)
        maxValue = std::max(maxValue, data[i]);

    float sum = 0.0f;
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = detail::clippedExp(data[i] - maxValue);
        sum += data[i];
    }

    sum = std::max(sum, 1e-8f);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] /= sum;
}

inline V1D softmaxBackwardVector(const V1D& softmaxOutput, const V1D& gradOutput) {
    V1D grad(gradOutput.size(), 0.0f);
    float dot = 0.0f;
    const size_t n = std::min(softmaxOutput.size(), gradOutput.size());
    for (size_t i = 0; i < n; ++i)
        dot += softmaxOutput[i] * gradOutput[i];
    for (size_t i = 0; i < n; ++i)
        grad[i] = softmaxOutput[i] * (gradOutput[i] - dot);
    return grad;
}

inline void applyActivation(V1D& data, ACTIVATION act) {
    if (act == ACTIVATION::Softmax) {
        applySoftmax(data);
        return;
    }
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = activateValue(data[i], act);
}

inline void applyActivation(V2D& data, ACTIVATION act) {
    for (size_t i = 0; i < data.size(); ++i)
        applyActivation(data[i], act);
}

inline void applyActivation(V4D& data, ACTIVATION act) {
    for (size_t n = 0; n < data.size(); ++n)
        for (size_t c = 0; c < data[n].size(); ++c)
            for (size_t y = 0; y < data[n][c].size(); ++y)
                applyActivation(data[n][c][y], act);
}

class Layer {
public:
    virtual ~Layer() {}

    LAYER getLayerType() const { return layerType; }
    virtual ACTIVATION getActivationType() const { return act; }

    virtual V4D getData4D() const { return data4D; }
    virtual V3D getData3D() const { return data3D; }
    virtual V2D getData2D() const { return data2D; }
    virtual V1D getData1D() const { return data1D; }

    virtual void setData(const V4D& data) { data4D = data; }
    virtual void setData(const V3D& data) { data3D = data; }
    virtual void setData(const V2D& data) { data2D = data; }
    virtual void setData(const V1D& data) { data1D = data; }
    virtual void setTraining(bool training) { m_training = training; }

    virtual V4D calculate(const V4D& data) { return data; }
    virtual V2D calculate(const V4D& data, LAYER) { return flatten(data); }
    virtual V2D calculate(const V2D& data) { return data; }

    virtual V4D backward4D(const V4D& delta, Optimizer&, float, int, bool = false) { return delta; }
    virtual V2D backward2D(const V2D& delta, Optimizer&, float, int, bool = false) { return delta; }

    virtual V3D* getFilter3D() { return &filter3D; }
    virtual V4D* getFilter4D() { return &filter4D; }
    virtual void setFilter3D(V3D* filter) { filter3D = filter ? *filter : V3D(); }
    virtual void setFilter4D(V4D* filter) { filter4D = filter ? *filter : V4D(); }
    virtual V2D* getWeight2D() { return &weight2D; }
    virtual V3D* getWeight3D() { weight3DCompat = V3D(1, weight2D); return &weight3DCompat; }
    virtual void setWeight3D(V3D* weight) { if (weight && !weight->empty()) weight2D = (*weight)[0]; }
    virtual V1D* getBias1D() { return &bias1D; }
    virtual const V2D& getLastGradWeight2D() const { return emptyGrad2D; }

    virtual bool save(std::ostream&) const { return true; }
    virtual bool load(std::istream&) { return true; }

    static V2D flatten(const V4D& data) {
        detail::checkRectangular(data, "flatten: non-rectangular V4D input");
        V2D flat(data.size());
        for (size_t n = 0; n < data.size(); ++n) {
            size_t total = 0;
            for (size_t c = 0; c < data[n].size(); ++c)
                for (size_t y = 0; y < data[n][c].size(); ++y)
                    total += data[n][c][y].size();
            flat[n].reserve(total);
            for (size_t c = 0; c < data[n].size(); ++c)
                for (size_t y = 0; y < data[n][c].size(); ++y)
                    for (size_t x = 0; x < data[n][c][y].size(); ++x)
                        flat[n].push_back(data[n][c][y][x]);
        }
        return flat;
    }

    LAYER layerType = LAYER::None;
    int filterRowCol = 0;
    int filterSize = 0; // Conv: output channel count
    int stride = 1;
    int paddingSize = 0;
    ACTIVATION act = ACTIVATION::None;
    POOLING poolingName = POOLING::Max;
    int denseSize = 0;

protected:
    V4D data4D;
    V3D data3D;
    V2D data2D;
    V1D data1D;
    V4D delta4D;
    V2D delta2D;
    V3D filter3D;
    V4D filter4D;
    V2D weight2D;
    V3D weight3DCompat;
    V1D bias1D;
    bool m_training = true;
    V2D emptyGrad2D;
};

class Activation : public Layer {
public:
    explicit Activation(ACTIVATION activation = ACTIVATION::ReLU) {
        layerType = LAYER::Act;
        act = activation;
    }

    V1D calculate1D(const V1D& data) {
        V1D out = data;
        applyActivation(out, act);
        last1D = out;
        return out;
    }

    V2D calculate2D(const V2D& data) {
        V2D out = data;
        applyActivation(out, act);
        data2D = out;
        last2D = out;
        return out;
    }

    V2D calculate(const V2D& data) override {
        return calculate2D(data);
    }

    V4D calculate(const V4D& data) override {
        data4D = data;
        V4D out = data;
        applyActivation(out, act);
        last4D = out;
        return out;
    }

    V4D backward4D(const V4D& delta, Optimizer& opt, float, int, bool preActivated = false) override {
        V4D result = delta;
        if (!preActivated) {
            for (size_t n = 0; n < result.size(); ++n)
                for (size_t c = 0; c < result[n].size(); ++c)
                    for (size_t y = 0; y < result[n][c].size(); ++y)
                        for (size_t x = 0; x < result[n][c][y].size(); ++x)
                            result[n][c][y][x] = opt.clip(result[n][c][y][x] *
                                activationDerivativeFromActivated(last4D[n][c][y][x], act));
        }
        delta4D = result;
        return result;
    }

    V2D backward2D(const V2D& delta, Optimizer& opt, float, int, bool preActivated = false) override {
        V2D result = delta;
        if (!preActivated) {
            if (act == ACTIVATION::Softmax) {
                for (size_t n = 0; n < result.size(); ++n)
                    result[n] = softmaxBackwardVector(last2D[n], result[n]);
            }
            else {
                for (size_t n = 0; n < result.size(); ++n)
                    for (size_t i = 0; i < result[n].size(); ++i)
                        result[n][i] *= activationDerivativeFromActivated(last2D[n][i], act);
            }

            for (size_t n = 0; n < result.size(); ++n)
                for (size_t i = 0; i < result[n].size(); ++i)
                    result[n][i] = opt.clip(result[n][i]);
        }
        delta2D = result;
        return result;
    }

    bool save(std::ostream& out) const override {
        detail::write(out, static_cast<int>(act));
        return out.good();
    }

    bool load(std::istream& in) override {
        int actValue = 0;
        if (!detail::read(in, actValue))
            return false;
        layerType = LAYER::Act;
        act = static_cast<ACTIVATION>(actValue);
        return true;
    }

private:
    V1D last1D;
    V2D last2D;
    V4D last4D;
};

class Padding : public Layer {
public:
    explicit Padding(int padding = 1) {
        layerType = LAYER::Padding;
        paddingSize = std::max(0, padding);
    }

    V2D padding2D(const V2D& data, int padding) const {
        detail::checkRectangular(data, "padding2D: non-rectangular input");
        if (data.empty() || padding <= 0)
            return data;

        const int h = static_cast<int>(data.size());
        const int w = static_cast<int>(data[0].size());
        V2D out(h + padding * 2, V1D(w + padding * 2, 0.0f));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                out[y + padding][x + padding] = data[y][x];
        return out;
    }

    V4D calculate(const V4D& data) override {
        detail::checkRectangular(data, "Padding: non-rectangular V4D input");
        data4D = data;
        if (paddingSize <= 0)
            return data;

        V4D out(data.size());
        for (size_t n = 0; n < data.size(); ++n) {
            out[n].resize(data[n].size());
            for (size_t c = 0; c < data[n].size(); ++c)
                out[n][c] = padding2D(data[n][c], paddingSize);
        }
        return out;
    }

    V4D backward4D(const V4D& delta, Optimizer&, float, int, bool = false) override {
        if (paddingSize <= 0)
            return delta;
        detail::checkRectangular(delta, "Padding backward: non-rectangular delta");

        V4D out(delta.size());
        for (size_t n = 0; n < delta.size(); ++n) {
            out[n].resize(delta[n].size());
            for (size_t c = 0; c < delta[n].size(); ++c) {
                const int h = static_cast<int>(delta[n][c].size()) - paddingSize * 2;
                const int w = h > 0 ? static_cast<int>(delta[n][c][0].size()) - paddingSize * 2 : 0;
                out[n][c].assign(std::max(h, 0), V1D(std::max(w, 0), 0.0f));
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        out[n][c][y][x] = delta[n][c][y + paddingSize][x + paddingSize];
            }
        }
        delta4D = out;
        return out;
    }

    bool save(std::ostream& out) const override {
        detail::write(out, paddingSize);
        return out.good();
    }

    bool load(std::istream& in) override {
        layerType = LAYER::Padding;
        return detail::read(in, paddingSize);
    }
};

class Conv : public Layer {
public:
    Conv(int filterRowColValue = 3,
        int filterSizeValue = 1,
        int strideValue = 1,
        int paddingValue = 0,
        ACTIVATION activation = ACTIVATION::ReLU) {
        layerType = LAYER::Conv;
        filterRowCol = std::max(1, filterRowColValue);
        filterSize = std::max(1, filterSizeValue);
        stride = std::max(1, strideValue);
        paddingSize = std::max(0, paddingValue);
        act = activation;
    }

    Conv(int filterRowColValue,
        int filterSizeValue,
        int strideValue,
        int paddingValue,
        ACTIVATION activation,
        const V3D& legacyFilter) : Conv(filterRowColValue, filterSizeValue, strideValue, paddingValue, activation) {
        pendingLegacyFilter3D = legacyFilter;
    }

    Conv(int filterRowColValue,
        int filterSizeValue,
        int strideValue,
        int paddingValue,
        ACTIVATION activation,
        const V4D& filter) : Conv(filterRowColValue, filterSizeValue, strideValue, paddingValue, activation) {
        filter4D = filter;
        filterSize = static_cast<int>(filter4D.size());
        initialized = !filter4D.empty();
        inputChannels = initialized && !filter4D[0].empty() ? static_cast<int>(filter4D[0].size()) : 0;
        resetOptimizerState();
        refreshFilter3DCompat();
    }

    void setFilter4D(V4D* filter) override {
        filter4D = filter ? *filter : V4D();
        filterSize = static_cast<int>(filter4D.size());
        initialized = !filter4D.empty();
        inputChannels = initialized && !filter4D[0].empty() ? static_cast<int>(filter4D[0].size()) : 0;
        resetOptimizerState();
        refreshFilter3DCompat();
    }

    V4D* getFilter4D() override { return &filter4D; }

    V3D* getFilter3D() override {
        refreshFilter3DCompat();
        return &filter3D;
    }

    void setFilter3D(V3D* filter) override {
        pendingLegacyFilter3D = filter ? *filter : V3D();
        initialized = false;
        filter4D.clear();
        filter3D = pendingLegacyFilter3D;
    }

    V4D calculate(const V4D& data) override {
        detail::checkRectangular(data, "Conv: non-rectangular V4D input");
        data4D = data;
        V4D padded = data;
        if (paddingSize > 0) {
            Padding p(paddingSize);
            padded = p.calculate(padded);
        }

        const int batch = static_cast<int>(padded.size());
        const int channels = batch > 0 ? static_cast<int>(padded[0].size()) : 0;
        const int inH = channels > 0 ? static_cast<int>(padded[0][0].size()) : 0;
        const int inW = inH > 0 ? static_cast<int>(padded[0][0][0].size()) : 0;
        detail::require(batch > 0 && channels > 0 && inH > 0 && inW > 0, "Conv: empty input");

        initialize(channels);
        lastInput = padded;

        const int outH = (inH - filterRowCol) / stride + 1;
        const int outW = (inW - filterRowCol) / stride + 1;
        detail::require(outH > 0 && outW > 0, "Conv: filter is larger than input");

        V4D out = detail::zeros4D(batch, filterSize, outH, outW);
        preActivation = detail::zeros4D(batch, filterSize, outH, outW);

#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int n = 0; n < batch; ++n) {
            for (int oc = 0; oc < filterSize; ++oc) {
                for (int oy = 0; oy < outH; ++oy) {
                    for (int ox = 0; ox < outW; ++ox) {
                        float sum = bias1D[oc];
                        for (int ic = 0; ic < channels; ++ic) {
                            for (int ky = 0; ky < filterRowCol; ++ky) {
                                const int iy = oy * stride + ky;
                                for (int kx = 0; kx < filterRowCol; ++kx) {
                                    const int ix = ox * stride + kx;
                                    sum += padded[n][ic][iy][ix] * filter4D[oc][ic][ky][kx];
                                }
                            }
                        }
                        preActivation[n][oc][oy][ox] = sum;
                        out[n][oc][oy][ox] = activateValue(sum, act);
                    }
                }
            }
        }

        return out;
    }

    V4D backward4D(const V4D& delta, Optimizer& opt, float learningRate, int step, bool preActivated = false) override {
        detail::checkRectangular(delta, "Conv backward: non-rectangular delta");
        detail::require(!lastInput.empty(), "Conv backward: forward must be called before backward");

        V4D dz = delta;
        if (!preActivated) {
            for (size_t n = 0; n < dz.size(); ++n)
                for (size_t oc = 0; oc < dz[n].size(); ++oc)
                    for (size_t y = 0; y < dz[n][oc].size(); ++y)
                        for (size_t x = 0; x < dz[n][oc][y].size(); ++x)
                            dz[n][oc][y][x] *= activationDerivativeFromActivated(
                                activateValue(preActivation[n][oc][y][x], act), act);
        }

        const int batch = static_cast<int>(lastInput.size());
        const int channels = static_cast<int>(lastInput[0].size());
        const int inH = static_cast<int>(lastInput[0][0].size());
        const int inW = static_cast<int>(lastInput[0][0][0].size());
        const int outH = dz.empty() || dz[0].empty() ? 0 : static_cast<int>(dz[0][0].size());
        const int outW = outH > 0 ? static_cast<int>(dz[0][0][0].size()) : 0;

        V4D prev = detail::zeros4D(batch, channels, inH, inW);
        V4D gradFilter = detail::zeros4D(filterSize, channels, filterRowCol, filterRowCol);
        V1D gradBias(filterSize, 0.0f);

        for (int n = 0; n < batch; ++n) {
            for (int oc = 0; oc < filterSize; ++oc) {
                for (int oy = 0; oy < outH; ++oy) {
                    for (int ox = 0; ox < outW; ++ox) {
                        const float d = opt.clip(dz[n][oc][oy][ox]);
                        gradBias[oc] += d;
                        for (int ic = 0; ic < channels; ++ic) {
                            for (int ky = 0; ky < filterRowCol; ++ky) {
                                const int iy = oy * stride + ky;
                                for (int kx = 0; kx < filterRowCol; ++kx) {
                                    const int ix = ox * stride + kx;
                                    gradFilter[oc][ic][ky][kx] += lastInput[n][ic][iy][ix] * d;
                                    prev[n][ic][iy][ix] += filter4D[oc][ic][ky][kx] * d;
                                }
                            }
                        }
                    }
                }
            }
        }

        const float denom = static_cast<float>(std::max(1, batch));
        for (int oc = 0; oc < filterSize; ++oc) {
            for (int ic = 0; ic < channels; ++ic) {
                for (int ky = 0; ky < filterRowCol; ++ky) {
                    for (int kx = 0; kx < filterRowCol; ++kx) {
                        filter4D[oc][ic][ky][kx] = opt.update(
                            filter4D[oc][ic][ky][kx],
                            gradFilter[oc][ic][ky][kx] / denom,
                            filterM[oc][ic][ky][kx],
                            filterV[oc][ic][ky][kx],
                            step,
                            learningRate);
                    }
                }
            }
            bias1D[oc] = opt.update(bias1D[oc], gradBias[oc] / denom, biasM[oc], biasV[oc], step, learningRate);
        }
        refreshFilter3DCompat();

        if (paddingSize > 0) {
            Padding p(paddingSize);
            prev = p.backward4D(prev, opt, learningRate, step);
        }

        delta4D = prev;
        return prev;
    }

    bool save(std::ostream& out) const override {
        detail::write(out, filterRowCol);
        detail::write(out, filterSize);
        detail::write(out, stride);
        detail::write(out, paddingSize);
        detail::write(out, static_cast<int>(act));
        detail::write(out, inputChannels);
        detail::writeV4D(out, filter4D);
        detail::writeV1D(out, bias1D);
        return out.good();
    }

    bool load(std::istream& in) override {
        int actValue = 0;
        if (!detail::read(in, filterRowCol) || !detail::read(in, filterSize) || !detail::read(in, stride) ||
            !detail::read(in, paddingSize) || !detail::read(in, actValue) || !detail::read(in, inputChannels))
            return false;
        act = static_cast<ACTIVATION>(actValue);
        if (!detail::readV4D(in, filter4D) || !detail::readV1D(in, bias1D))
            return false;
        initialized = !filter4D.empty();
        resetOptimizerState();
        refreshFilter3DCompat();
        layerType = LAYER::Conv;
        return true;
    }

private:
    bool initialized = false;
    int inputChannels = 0;
    V3D pendingLegacyFilter3D;
    V4D lastInput;
    V4D preActivation;
    V4D filterM;
    V4D filterV;
    V1D biasM;
    V1D biasV;

    void initialize(int channels) {
        if (initialized) {
            detail::require(inputChannels == channels, "Conv: input channel count changed after initialization");
            detail::require(static_cast<int>(filter4D.size()) == filterSize, "Conv: invalid output channel count");
            return;
        }

        inputChannels = channels;

        if (!pendingLegacyFilter3D.empty()) {
            detail::checkRectangular(pendingLegacyFilter3D, "Conv: invalid legacy V3D filter");
            filter4D = detail::zeros4D(filterSize, channels, filterRowCol, filterRowCol);
            for (int oc = 0; oc < filterSize; ++oc) {
                const V2D& src = pendingLegacyFilter3D[std::min<size_t>(oc, pendingLegacyFilter3D.size() - 1)];
                for (int ic = 0; ic < channels; ++ic)
                    for (int ky = 0; ky < filterRowCol; ++ky)
                        for (int kx = 0; kx < filterRowCol; ++kx)
                            filter4D[oc][ic][ky][kx] = src[ky][kx];
            }
        }
        else {
            std::mt19937 rng(std::random_device{}());
            const float fanIn = static_cast<float>(std::max(1, filterRowCol * filterRowCol * channels));
            const float scale = (act == ACTIVATION::ReLU || act == ACTIVATION::Leaky_ReLU)
                ? std::sqrt(2.0f / fanIn)
                : std::sqrt(6.0f / static_cast<float>(std::max(1, filterRowCol * filterRowCol * (channels + filterSize))));
            std::uniform_real_distribution<float> dist(-scale, scale);

            filter4D = detail::zeros4D(filterSize, channels, filterRowCol, filterRowCol);
            for (int oc = 0; oc < filterSize; ++oc)
                for (int ic = 0; ic < channels; ++ic)
                    for (int ky = 0; ky < filterRowCol; ++ky)
                        for (int kx = 0; kx < filterRowCol; ++kx)
                            filter4D[oc][ic][ky][kx] = dist(rng);
        }

        bias1D.assign(filterSize, 0.0f);
        resetOptimizerState();
        refreshFilter3DCompat();
        initialized = true;
    }

    void resetOptimizerState() {
        filterM = detail::zeros4D(filter4D.size(),
            filter4D.empty() ? 0 : filter4D[0].size(),
            (filter4D.empty() || filter4D[0].empty()) ? 0 : filter4D[0][0].size(),
            (filter4D.empty() || filter4D[0].empty() || filter4D[0][0].empty()) ? 0 : filter4D[0][0][0].size());
        filterV = filterM;
        if (bias1D.size() != filter4D.size())
            bias1D.assign(filter4D.size(), 0.0f);
        biasM.assign(bias1D.size(), 0.0f);
        biasV.assign(bias1D.size(), 0.0f);
    }

    void refreshFilter3DCompat() {
        filter3D.clear();
        if (filter4D.empty())
            return;
        filter3D.resize(filter4D.size());
        for (size_t oc = 0; oc < filter4D.size(); ++oc)
            filter3D[oc] = filter4D[oc].empty() ? V2D() : filter4D[oc][0];
    }
};

class Pooling : public Layer {
public:
    explicit Pooling(POOLING pooling = POOLING::Max, int pool = 2, int strideValue = 2) {
        layerType = LAYER::Pool;
        poolingName = pooling;
        poolSize = std::max(1, pool);
        stride = std::max(1, strideValue);
    }

    V4D calculate(const V4D& data) override {
        detail::checkRectangular(data, "Pooling: non-rectangular V4D input");
        data4D = data;
        detail::require(!data.empty() && !data[0].empty(), "Pooling: empty input");

        mask = data;
        for (size_t n = 0; n < mask.size(); ++n)
            for (size_t c = 0; c < mask[n].size(); ++c)
                for (size_t y = 0; y < mask[n][c].size(); ++y)
                    std::fill(mask[n][c][y].begin(), mask[n][c][y].end(), 0.0f);

        const int batch = static_cast<int>(data.size());
        const int channels = static_cast<int>(data[0].size());
        const int inH = static_cast<int>(data[0][0].size());
        const int inW = inH > 0 ? static_cast<int>(data[0][0][0].size()) : 0;
        const int outH = (inH - poolSize) / stride + 1;
        const int outW = (inW - poolSize) / stride + 1;
        detail::require(outH > 0 && outW > 0, "Pooling: pool size is larger than input");

        V4D out = detail::zeros4D(batch, channels, outH, outW);
        for (int n = 0; n < batch; ++n) {
            for (int c = 0; c < channels; ++c) {
                for (int oy = 0; oy < outH; ++oy) {
                    for (int ox = 0; ox < outW; ++ox) {
                        const int baseY = oy * stride;
                        const int baseX = ox * stride;

                        if (poolingName == POOLING::Average) {
                            float sum = 0.0f;
                            for (int ky = 0; ky < poolSize; ++ky)
                                for (int kx = 0; kx < poolSize; ++kx)
                                    sum += data[n][c][baseY + ky][baseX + kx];
                            const float inv = 1.0f / static_cast<float>(poolSize * poolSize);
                            out[n][c][oy][ox] = sum * inv;
                            for (int ky = 0; ky < poolSize; ++ky)
                                for (int kx = 0; kx < poolSize; ++kx)
                                    mask[n][c][baseY + ky][baseX + kx] += inv;
                        }
                        else {
                            int pickY = 0;
                            int pickX = 0;
                            float best = data[n][c][baseY][baseX];
                            for (int ky = 0; ky < poolSize; ++ky) {
                                for (int kx = 0; kx < poolSize; ++kx) {
                                    const float v = data[n][c][baseY + ky][baseX + kx];
                                    if ((poolingName == POOLING::Max && v > best) ||
                                        (poolingName == POOLING::Min && v < best)) {
                                        best = v;
                                        pickY = ky;
                                        pickX = kx;
                                    }
                                }
                            }
                            out[n][c][oy][ox] = best;
                            mask[n][c][baseY + pickY][baseX + pickX] += 1.0f;
                        }
                    }
                }
            }
        }
        return out;
    }

    V4D backward4D(const V4D& delta, Optimizer&, float, int, bool = false) override {
        detail::require(!mask.empty(), "Pooling backward: forward must be called before backward");
        V4D out = mask;
        for (size_t n = 0; n < out.size(); ++n)
            for (size_t c = 0; c < out[n].size(); ++c)
                for (size_t y = 0; y < out[n][c].size(); ++y)
                    std::fill(out[n][c][y].begin(), out[n][c][y].end(), 0.0f);

        for (size_t n = 0; n < delta.size(); ++n) {
            for (size_t c = 0; c < delta[n].size(); ++c) {
                for (size_t oy = 0; oy < delta[n][c].size(); ++oy) {
                    for (size_t ox = 0; ox < delta[n][c][oy].size(); ++ox) {
                        const int baseY = static_cast<int>(oy) * stride;
                        const int baseX = static_cast<int>(ox) * stride;
                        for (int ky = 0; ky < poolSize; ++ky)
                            for (int kx = 0; kx < poolSize; ++kx)
                                out[n][c][baseY + ky][baseX + kx] +=
                                    mask[n][c][baseY + ky][baseX + kx] * delta[n][c][oy][ox];
                    }
                }
            }
        }
        delta4D = out;
        return out;
    }

    bool save(std::ostream& out) const override {
        detail::write(out, static_cast<int>(poolingName));
        detail::write(out, poolSize);
        detail::write(out, stride);
        return out.good();
    }

    bool load(std::istream& in) override {
        int poolValue = 0;
        if (!detail::read(in, poolValue) || !detail::read(in, poolSize) || !detail::read(in, stride))
            return false;
        layerType = LAYER::Pool;
        poolingName = static_cast<POOLING>(poolValue);
        return true;
    }

private:
    int poolSize = 2;
    V4D mask;
};

class Flatten : public Layer {
public:
    Flatten() { layerType = LAYER::Flatten; }

    V2D calculate(const V4D& data, LAYER) override {
        data4D = data;
        return Layer::flatten(data);
    }

    V4D backwardFrom2D(const V2D& delta) {
        detail::require(delta.size() == data4D.size(), "Flatten backward: batch size mismatch");
        V4D out = data4D;
        for (size_t n = 0; n < out.size(); ++n) {
            size_t idx = 0;
            for (size_t c = 0; c < out[n].size(); ++c)
                for (size_t y = 0; y < out[n][c].size(); ++y)
                    for (size_t x = 0; x < out[n][c][y].size(); ++x)
                        out[n][c][y][x] = idx < delta[n].size() ? delta[n][idx++] : 0.0f;
        }
        delta4D = out;
        return out;
    }

    bool load(std::istream&) override {
        layerType = LAYER::Flatten;
        return true;
    }
};

class FullyConnected : public Layer {
public:
    explicit FullyConnected(int dense = 1, ACTIVATION activation = ACTIVATION::None) {
        layerType = LAYER::FC;
        denseSize = std::max(1, dense);
        act = activation;
    }

    FullyConnected(int dense, ACTIVATION activation, const V3D& weight) : FullyConnected(dense, activation) {
        if (!weight.empty())
            weight2D = weight[0];
        initialized = !weight2D.empty();
        if (initialized) {
            denseSize = weight2D.empty() ? denseSize : static_cast<int>(weight2D[0].size());
            inputSize = static_cast<int>(weight2D.size());
            resetOptimizerState();
        }
    }

    V2D calculate(const V2D& data) override {
        detail::require(!data.empty(), "FullyConnected: empty input");
        data2D = data;
        const int input = static_cast<int>(data[0].size());
        for (size_t n = 0; n < data.size(); ++n)
            detail::require(static_cast<int>(data[n].size()) == input, "FullyConnected: inconsistent input width");
        initialize(input);

        lastInput = data;
        V2D out(data.size(), V1D(denseSize, 0.0f));

#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int n = 0; n < static_cast<int>(data.size()); ++n) {
            for (int o = 0; o < denseSize; ++o) {
                float sum = bias1D[o];
                for (int i = 0; i < input; ++i)
                    sum += data[n][i] * weight2D[i][o];
                out[n][o] = sum;
            }
            applyActivation(out[n], act);
        }
        lastOutput = out;
        return out;
    }

    V2D backward2D(const V2D& delta, Optimizer& opt, float learningRate, int step, bool preActivated = false) override {
        detail::require(!lastInput.empty(), "FullyConnected backward: forward must be called before backward");
        V2D dz = delta;
        detail::require(dz.size() == lastInput.size(), "FullyConnected backward: batch size mismatch");

        if (!preActivated) {
            if (act == ACTIVATION::Softmax) {
                for (size_t n = 0; n < dz.size(); ++n)
                    dz[n] = softmaxBackwardVector(lastOutput[n], dz[n]);
            }
            else {
                for (size_t n = 0; n < dz.size(); ++n)
                    for (size_t o = 0; o < dz[n].size(); ++o)
                        dz[n][o] *= activationDerivativeFromActivated(lastOutput[n][o], act);
            }
        }

        for (size_t n = 0; n < dz.size(); ++n)
            for (size_t o = 0; o < dz[n].size(); ++o)
                dz[n][o] = opt.clip(dz[n][o]);

        V2D prev(lastInput.size(), V1D(lastInput[0].size(), 0.0f));
        V2D gradW(weight2D.size(), V1D(denseSize, 0.0f));
        V1D gradB(denseSize, 0.0f);

        for (size_t n = 0; n < dz.size(); ++n) {
            for (int o = 0; o < denseSize; ++o) {
                gradB[o] += dz[n][o];
                for (size_t i = 0; i < lastInput[n].size(); ++i) {
                    gradW[i][o] += lastInput[n][i] * dz[n][o];
                    prev[n][i] += weight2D[i][o] * dz[n][o];
                }
            }
        }

        const float denom = static_cast<float>(std::max<size_t>(1, dz.size()));
        lastGradWeight2D = gradW;
        for (size_t i = 0; i < lastGradWeight2D.size(); ++i)
            for (size_t o = 0; o < lastGradWeight2D[i].size(); ++o)
                lastGradWeight2D[i][o] /= denom;
        lastGradBias1D = gradB;
        for (size_t o = 0; o < lastGradBias1D.size(); ++o)
            lastGradBias1D[o] /= denom;

        for (size_t i = 0; i < weight2D.size(); ++i)
            for (int o = 0; o < denseSize; ++o)
                weight2D[i][o] = opt.update(weight2D[i][o], lastGradWeight2D[i][o],
                    weightM[i][o], weightV[i][o], step, learningRate);

        for (int o = 0; o < denseSize; ++o)
            bias1D[o] = opt.update(bias1D[o], lastGradBias1D[o], biasM[o], biasV[o], step, learningRate);

        delta2D = prev;
        return prev;
    }

    const V2D& getLastGradWeight2D() const override { return lastGradWeight2D; }

    bool save(std::ostream& out) const override {
        detail::write(out, denseSize);
        detail::write(out, static_cast<int>(act));
        detail::writeV2D(out, weight2D);
        detail::writeV1D(out, bias1D);
        return out.good();
    }

    bool load(std::istream& in) override {
        int actValue = 0;
        if (!detail::read(in, denseSize) || !detail::read(in, actValue))
            return false;
        act = static_cast<ACTIVATION>(actValue);
        if (!detail::readV2D(in, weight2D) || !detail::readV1D(in, bias1D))
            return false;
        initialized = !weight2D.empty();
        inputSize = static_cast<int>(weight2D.size());
        resetOptimizerState();
        layerType = LAYER::FC;
        return true;
    }

private:
    bool initialized = false;
    int inputSize = 0;
    V2D lastInput;
    V2D lastOutput;
    V2D weightM;
    V2D weightV;
    V1D biasM;
    V1D biasV;
    V2D lastGradWeight2D;
    V1D lastGradBias1D;

    void initialize(int input) {
        if (initialized) {
            detail::require(inputSize == input, "FullyConnected: input size changed after initialization");
            return;
        }

        inputSize = input;
        std::mt19937 rng(std::random_device{}());
        const float scale = (act == ACTIVATION::ReLU || act == ACTIVATION::Leaky_ReLU)
            ? std::sqrt(2.0f / static_cast<float>(std::max(1, inputSize)))
            : std::sqrt(6.0f / static_cast<float>(std::max(1, inputSize + denseSize)));
        std::uniform_real_distribution<float> dist(-scale, scale);

        weight2D.assign(inputSize, V1D(denseSize, 0.0f));
        for (int i = 0; i < inputSize; ++i)
            for (int o = 0; o < denseSize; ++o)
                weight2D[i][o] = dist(rng);

        bias1D.assign(denseSize, 0.0f);
        resetOptimizerState();
        initialized = true;
    }

    void resetOptimizerState() {
        weightM.assign(weight2D.size(), V1D(weight2D.empty() ? 0 : weight2D[0].size(), 0.0f));
        weightV = weightM;
        if (bias1D.size() != static_cast<size_t>(denseSize))
            bias1D.assign(denseSize, 0.0f);
        biasM.assign(bias1D.size(), 0.0f);
        biasV.assign(bias1D.size(), 0.0f);
        lastGradWeight2D.assign(weight2D.size(), V1D(weight2D.empty() ? 0 : weight2D[0].size(), 0.0f));
        lastGradBias1D.assign(bias1D.size(), 0.0f);
    }
};

class BatchNorm : public Layer {
public:
    explicit BatchNorm(float epsilon = 1e-5f, float momentum = 0.9f) : m_epsilon(epsilon), m_momentum(momentum) {
        layerType = LAYER::Norm;
    }

    V2D calculate(const V2D& data) override {
        detail::require(!data.empty(), "BatchNorm: empty 2D input");
        const int batch = static_cast<int>(data.size());
        const int features = static_cast<int>(data[0].size());
        initialize(features);
        last2D = data;
        xhat2D.assign(batch, V1D(features, 0.0f));
        V2D out(batch, V1D(features, 0.0f));

        V1D mean(features, 0.0f), var(features, 0.0f);
        if (m_training) {
            for (int n = 0; n < batch; ++n)
                for (int f = 0; f < features; ++f)
                    mean[f] += data[n][f];
            for (int f = 0; f < features; ++f)
                mean[f] /= static_cast<float>(batch);
            for (int n = 0; n < batch; ++n)
                for (int f = 0; f < features; ++f) {
                    const float d = data[n][f] - mean[f];
                    var[f] += d * d;
                }
            for (int f = 0; f < features; ++f) {
                var[f] /= static_cast<float>(batch);
                runningMean[f] = m_momentum * runningMean[f] + (1.0f - m_momentum) * mean[f];
                runningVar[f] = m_momentum * runningVar[f] + (1.0f - m_momentum) * var[f];
            }
        }
        else {
            mean = runningMean;
            var = runningVar;
        }

        invStd.assign(features, 0.0f);
        for (int f = 0; f < features; ++f)
            invStd[f] = 1.0f / std::sqrt(var[f] + m_epsilon);

        for (int n = 0; n < batch; ++n)
            for (int f = 0; f < features; ++f) {
                xhat2D[n][f] = (data[n][f] - mean[f]) * invStd[f];
                out[n][f] = gamma[f] * xhat2D[n][f] + beta[f];
            }
        data2D = out;
        return out;
    }

    V4D calculate(const V4D& data) override {
        detail::checkRectangular(data, "BatchNorm: non-rectangular 4D input");
        detail::require(!data.empty() && !data[0].empty(), "BatchNorm: empty 4D input");
        const int batch = static_cast<int>(data.size());
        const int channels = static_cast<int>(data[0].size());
        const int h = static_cast<int>(data[0][0].size());
        const int w = h ? static_cast<int>(data[0][0][0].size()) : 0;
        initialize(channels);
        last4D = data;
        xhat4D = detail::zeros4D(batch, channels, h, w);
        V4D out = detail::zeros4D(batch, channels, h, w);
        const float count = static_cast<float>(std::max(1, batch * h * w));

        V1D mean(channels, 0.0f), var(channels, 0.0f);
        if (m_training) {
            for (int n = 0; n < batch; ++n)
                for (int c = 0; c < channels; ++c)
                    for (int y = 0; y < h; ++y)
                        for (int x = 0; x < w; ++x)
                            mean[c] += data[n][c][y][x];
            for (int c = 0; c < channels; ++c)
                mean[c] /= count;
            for (int n = 0; n < batch; ++n)
                for (int c = 0; c < channels; ++c)
                    for (int y = 0; y < h; ++y)
                        for (int x = 0; x < w; ++x) {
                            const float d = data[n][c][y][x] - mean[c];
                            var[c] += d * d;
                        }
            for (int c = 0; c < channels; ++c) {
                var[c] /= count;
                runningMean[c] = m_momentum * runningMean[c] + (1.0f - m_momentum) * mean[c];
                runningVar[c] = m_momentum * runningVar[c] + (1.0f - m_momentum) * var[c];
            }
        }
        else {
            mean = runningMean;
            var = runningVar;
        }

        invStd.assign(channels, 0.0f);
        for (int c = 0; c < channels; ++c)
            invStd[c] = 1.0f / std::sqrt(var[c] + m_epsilon);

        for (int n = 0; n < batch; ++n)
            for (int c = 0; c < channels; ++c)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        xhat4D[n][c][y][x] = (data[n][c][y][x] - mean[c]) * invStd[c];
                        out[n][c][y][x] = gamma[c] * xhat4D[n][c][y][x] + beta[c];
                    }
        data4D = out;
        return out;
    }

    V2D backward2D(const V2D& delta, Optimizer& opt, float learningRate, int step, bool = false) override {
        const int batch = static_cast<int>(delta.size());
        const int features = batch ? static_cast<int>(delta[0].size()) : 0;
        V2D dx(batch, V1D(features, 0.0f));
        V1D gradGamma(features, 0.0f), gradBeta(features, 0.0f);
        const float m = static_cast<float>(std::max(1, batch));

        for (int n = 0; n < batch; ++n)
            for (int f = 0; f < features; ++f) {
                gradGamma[f] += delta[n][f] * xhat2D[n][f];
                gradBeta[f] += delta[n][f];
            }

        for (int f = 0; f < features; ++f) {
            float sumD = 0.0f, sumDX = 0.0f;
            for (int n = 0; n < batch; ++n) {
                sumD += delta[n][f];
                sumDX += delta[n][f] * xhat2D[n][f];
            }
            for (int n = 0; n < batch; ++n)
                dx[n][f] = opt.clip((gamma[f] * invStd[f] / m) *
                    (m * delta[n][f] - sumD - xhat2D[n][f] * sumDX));
        }

        for (int f = 0; f < features; ++f) {
            gamma[f] = opt.update(gamma[f], gradGamma[f] / m, gammaM[f], gammaV[f], step, learningRate);
            beta[f] = opt.update(beta[f], gradBeta[f] / m, betaM[f], betaV[f], step, learningRate);
        }
        return dx;
    }

    V4D backward4D(const V4D& delta, Optimizer& opt, float learningRate, int step, bool = false) override {
        const int batch = static_cast<int>(delta.size());
        const int channels = batch ? static_cast<int>(delta[0].size()) : 0;
        const int h = channels ? static_cast<int>(delta[0][0].size()) : 0;
        const int w = h ? static_cast<int>(delta[0][0][0].size()) : 0;
        V4D dx = detail::zeros4D(batch, channels, h, w);
        V1D gradGamma(channels, 0.0f), gradBeta(channels, 0.0f);
        const float m = static_cast<float>(std::max(1, batch * h * w));

        for (int n = 0; n < batch; ++n)
            for (int c = 0; c < channels; ++c)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        gradGamma[c] += delta[n][c][y][x] * xhat4D[n][c][y][x];
                        gradBeta[c] += delta[n][c][y][x];
                    }

        for (int c = 0; c < channels; ++c) {
            float sumD = 0.0f, sumDX = 0.0f;
            for (int n = 0; n < batch; ++n)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        sumD += delta[n][c][y][x];
                        sumDX += delta[n][c][y][x] * xhat4D[n][c][y][x];
                    }
            for (int n = 0; n < batch; ++n)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        dx[n][c][y][x] = opt.clip((gamma[c] * invStd[c] / m) *
                            (m * delta[n][c][y][x] - sumD - xhat4D[n][c][y][x] * sumDX));
        }

        for (int c = 0; c < channels; ++c) {
            gamma[c] = opt.update(gamma[c], gradGamma[c] / m, gammaM[c], gammaV[c], step, learningRate);
            beta[c] = opt.update(beta[c], gradBeta[c] / m, betaM[c], betaV[c], step, learningRate);
        }
        return dx;
    }

    bool save(std::ostream& out) const override {
        detail::write(out, m_epsilon);
        detail::write(out, m_momentum);
        detail::writeV1D(out, gamma);
        detail::writeV1D(out, beta);
        detail::writeV1D(out, runningMean);
        detail::writeV1D(out, runningVar);
        return out.good();
    }

    bool load(std::istream& in) override {
        if (!detail::read(in, m_epsilon) || !detail::read(in, m_momentum))
            return false;
        if (!detail::readV1D(in, gamma) || !detail::readV1D(in, beta) ||
            !detail::readV1D(in, runningMean) || !detail::readV1D(in, runningVar))
            return false;
        resetOptimizerState();
        layerType = LAYER::Norm;
        return true;
    }

private:
    float m_epsilon = 1e-5f;
    float m_momentum = 0.9f;
    V1D gamma, beta, runningMean, runningVar, invStd;
    V1D gammaM, gammaV, betaM, betaV;
    V2D last2D, xhat2D;
    V4D last4D, xhat4D;

    void initialize(int size) {
        if (static_cast<int>(gamma.size()) == size)
            return;
        gamma.assign(size, 1.0f);
        beta.assign(size, 0.0f);
        runningMean.assign(size, 0.0f);
        runningVar.assign(size, 1.0f);
        resetOptimizerState();
    }

    void resetOptimizerState() {
        gammaM.assign(gamma.size(), 0.0f);
        gammaV.assign(gamma.size(), 0.0f);
        betaM.assign(beta.size(), 0.0f);
        betaV.assign(beta.size(), 0.0f);
    }
};

class Dropout : public Layer {
public:
    explicit Dropout(float rate = 0.5f) : m_rate(detail::clampFloat(rate, 0.0f, 0.95f)), m_rng(std::random_device{}()) {
        layerType = LAYER::Dropout;
    }

    V2D calculate(const V2D& data) override {
        if (!m_training || m_rate <= 0.0f)
            return data;
        std::bernoulli_distribution keep(1.0 - m_rate);
        const float scale = 1.0f / (1.0f - m_rate);
        mask2D.assign(data.size(), data.empty() ? V1D() : V1D(data[0].size(), 0.0f));
        V2D out = data;
        for (size_t n = 0; n < out.size(); ++n)
            for (size_t i = 0; i < out[n].size(); ++i) {
                mask2D[n][i] = keep(m_rng) ? scale : 0.0f;
                out[n][i] *= mask2D[n][i];
            }
        return out;
    }

    V4D calculate(const V4D& data) override {
        if (!m_training || m_rate <= 0.0f)
            return data;
        std::bernoulli_distribution keep(1.0 - m_rate);
        const float scale = 1.0f / (1.0f - m_rate);
        mask4D = data;
        V4D out = data;
        for (size_t n = 0; n < out.size(); ++n)
            for (size_t c = 0; c < out[n].size(); ++c)
                for (size_t y = 0; y < out[n][c].size(); ++y)
                    for (size_t x = 0; x < out[n][c][y].size(); ++x) {
                        mask4D[n][c][y][x] = keep(m_rng) ? scale : 0.0f;
                        out[n][c][y][x] *= mask4D[n][c][y][x];
                    }
        return out;
    }

    V2D backward2D(const V2D& delta, Optimizer&, float, int, bool = false) override {
        if (mask2D.empty())
            return delta;
        V2D out = delta;
        for (size_t n = 0; n < out.size(); ++n)
            for (size_t i = 0; i < out[n].size(); ++i)
                out[n][i] *= mask2D[n][i];
        return out;
    }

    V4D backward4D(const V4D& delta, Optimizer&, float, int, bool = false) override {
        if (mask4D.empty())
            return delta;
        V4D out = delta;
        for (size_t n = 0; n < out.size(); ++n)
            for (size_t c = 0; c < out[n].size(); ++c)
                for (size_t y = 0; y < out[n][c].size(); ++y)
                    for (size_t x = 0; x < out[n][c][y].size(); ++x)
                        out[n][c][y][x] *= mask4D[n][c][y][x];
        return out;
    }

    bool save(std::ostream& out) const override {
        detail::write(out, m_rate);
        return out.good();
    }

    bool load(std::istream& in) override {
        layerType = LAYER::Dropout;
        return detail::read(in, m_rate);
    }

private:
    float m_rate = 0.5f;
    std::mt19937 m_rng;
    V2D mask2D;
    V4D mask4D;
};

class CNN {
public:
    CNN() {}
    CNN(V4D& imageValue, V1D label) : image(imageValue), label1D(std::move(label)) {}
    CNN(V4D& imageValue, V1D label, V4D& testImageValue, V1D testLabelValue)
        : image(imageValue), label1D(std::move(label)), testImage(testImageValue), testLabel(std::move(testLabelValue)) {}

    CNN(const CNN&) = delete;
    CNN& operator=(const CNN&) = delete;
    CNN(CNN&&) noexcept = default;
    CNN& operator=(CNN&&) noexcept = default;

    void add(Layer* layer) {
        detail::require(layer != nullptr, "CNN::add: null layer");
        layers.emplace_back(layer);
    }

    void add(std::unique_ptr<Layer> layer) {
        detail::require(layer != nullptr, "CNN::add: null layer");
        layers.emplace_back(std::move(layer));
    }

    void clear() {
        layers.clear();
        output.clear();
        step = 0;
    }

    size_t layerCount() const { return layers.size(); }

    void addConv(int filterRowCol, int filterSize, int stride = 1, int padding = 0,
        ACTIVATION act = ACTIVATION::ReLU) {
        add(new Conv(filterRowCol, filterSize, stride, padding, act));
    }

    void addPadding(int padding = 1) { add(new Padding(padding)); }
    void addPooling(POOLING pooling = POOLING::Max) { add(new Pooling(pooling, 2, 2)); }
    void addPooling(POOLING pooling, int poolSize, int strideValue) { add(new Pooling(pooling, poolSize, strideValue)); }
    void addActivation(ACTIVATION act = ACTIVATION::ReLU) { add(new Activation(act)); }
    void addBatchNorm(float epsilon = 1e-5f, float momentum = 0.9f) { add(new BatchNorm(epsilon, momentum)); }
    void addDropout(float rate = 0.5f) { add(new Dropout(rate)); }
    void addFlatten() { add(new Flatten()); }
    void addDense(int dense, ACTIVATION act = ACTIVATION::None) { add(new FullyConnected(dense, act)); }

    void compile(OPTIMIZER optimizerType, LOSS lossType, float lr = 0.0001f) {
        optimizer.setType(optimizerType);
        loss = lossType;
        learningRate = lr;
    }

    void setLearningRate(float lr) { learningRate = lr; }
    void setGradientClip(float clipValue) { optimizer.setClip(clipValue); }

    void setTraining(bool training) {
        m_training = training;
        for (size_t i = 0; i < layers.size(); ++i)
            layers[i]->setTraining(training);
    }

    V2D feedforward(const V4D& input) {
        if (layers.empty())
            return V2D();

        bool has4D = true;
        V4D current4D = input;
        V2D current2D;

        for (size_t i = 0; i < layers.size(); ++i) {
            Layer* layer = layers[i].get();
            if (layer->getLayerType() == LAYER::Conv ||
                layer->getLayerType() == LAYER::Pool ||
                layer->getLayerType() == LAYER::Padding ||
                layer->getLayerType() == LAYER::Norm ||
                layer->getLayerType() == LAYER::Dropout) {
                if (has4D)
                    current4D = layer->calculate(current4D);
                else
                    current2D = layer->calculate(current2D);
            }
            else if (layer->getLayerType() == LAYER::Act) {
                if (has4D)
                    current4D = layer->calculate(current4D);
                else
                    current2D = layer->calculate(current2D);
            }
            else if (layer->getLayerType() == LAYER::Flatten) {
                detail::require(has4D, "CNN::feedforward: Flatten requires 4D input");
                current2D = layer->calculate(current4D, LAYER::Flatten);
                has4D = false;
            }
            else if (layer->getLayerType() == LAYER::FC) {
                if (has4D) {
                    current2D = Layer::flatten(current4D);
                    has4D = false;
                }
                current2D = layer->calculate(current2D);
            }
        }

        output = current2D;
        return output;
    }

    V2D feedforward(const V2D& input) {
        V2D current = input;
        for (size_t i = 0; i < layers.size(); ++i) {
            const LAYER type = layers[i]->getLayerType();
            if (type == LAYER::FC || type == LAYER::Act || type == LAYER::Norm || type == LAYER::Dropout)
                current = layers[i]->calculate(current);
        }
        output = current;
        return output;
    }

    void feedforward(int) {
        if (!imageSet.empty())
            output = feedforward(imageSet.front());
        else if (!image.empty())
            output = feedforward(image);
    }

    V1D predict(const V3D& singleImage) {
        const bool oldTraining = m_training;
        setTraining(false);
        V4D batch(1, singleImage);
        V2D out = feedforward(batch);
        setTraining(oldTraining);
        return out.empty() ? V1D() : out[0];
    }

    V1D predictVector(const V1D& input) {
        const bool oldTraining = m_training;
        setTraining(false);
        V2D batch(1, input);
        V2D out = feedforward(batch);
        setTraining(oldTraining);
        return out.empty() ? V1D() : out[0];
    }

    V2D predict(const V4D& batch) {
        const bool oldTraining = m_training;
        setTraining(false);
        V2D out = feedforward(batch);
        setTraining(oldTraining);
        return out;
    }

    float trainVectorMSE(const V1D& input, const V1D& target, float lr = -1.0f) {
        setTraining(true);
        V2D batch(1, input);
        V2D targetBatch(1, target);
        V2D out = feedforward(batch);
        V2D grad = derivativeLoss(targetBatch, out, LOSS::MSE);
        backwardFromGradient(grad, false, lr > 0.0f ? lr : learningRate);
        return lossFunc(targetBatch, out, LOSS::MSE);
    }

    void trainVectorGradient(const V1D& input, const V1D& gradOutput, bool preActivatedOutput, float lr = -1.0f) {
        setTraining(true);
        V2D batch(1, input);
        V2D grad(1, gradOutput);
        feedforward(batch);
        backwardFromGradient(grad, preActivatedOutput, lr > 0.0f ? lr : learningRate);
    }

    void fit(int epochs, int batchSize) {
        if (batchSize <= 0)
            batchSize = 1;
        detail::require(!image.empty(), "CNN::fit: image dataset is empty");
        detail::require(label1D.size() >= image.size(), "CNN::fit: label count is smaller than image count");

        std::vector<size_t> order(image.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(std::random_device{}());
        setTraining(true);

        for (int epoch = 0; epoch < epochs; ++epoch) {
            if (shuffleEachEpoch)
                std::shuffle(order.begin(), order.end(), rng);

            for (size_t start = 0; start < order.size(); start += static_cast<size_t>(batchSize)) {
                const size_t end = std::min(order.size(), start + static_cast<size_t>(batchSize));
                V4D batch;
                V1D labels;
                batch.reserve(end - start);
                labels.reserve(end - start);
                for (size_t i = start; i < end; ++i) {
                    batch.push_back(image[order[i]]);
                    labels.push_back(label1D[order[i]]);
                }

                V2D out = feedforward(batch);
                V2D target = oneHotEncoding(labels, out.empty() ? 0 : static_cast<int>(out[0].size()));
                V2D grad = derivativeLoss(target, out, loss);
                backwardFromGradient(grad,
                    loss == LOSS::CategoricalCrossentropy || loss == LOSS::SparseCategoricalCrossentropy,
                    learningRate);
            }
        }
    }

    using BatchLoader = std::function<bool(int epoch, int batchIndex, V4D& batch, V1D& labels)>;

    void fitGenerator(int epochs, BatchLoader loader) {
        detail::require(static_cast<bool>(loader), "CNN::fitGenerator: loader is empty");
        setTraining(true);
        for (int epoch = 0; epoch < epochs; ++epoch) {
            for (int batchIndex = 0;; ++batchIndex) {
                V4D batch;
                V1D labels;
                if (!loader(epoch, batchIndex, batch, labels))
                    break;
                if (batch.empty())
                    continue;
                V2D out = feedforward(batch);
                V2D target = oneHotEncoding(labels, out.empty() ? 0 : static_cast<int>(out[0].size()));
                V2D grad = derivativeLoss(target, out, loss);
                backwardFromGradient(grad,
                    loss == LOSS::CategoricalCrossentropy || loss == LOSS::SparseCategoricalCrossentropy,
                    learningRate);
            }
        }
    }

    void backward(int) {
        V2D target = oneHotEncoding(target1D, output.empty() ? 0 : static_cast<int>(output[0].size()));
        V2D grad = derivativeLoss(target, output, loss);
        backwardFromGradient(grad,
            loss == LOSS::CategoricalCrossentropy || loss == LOSS::SparseCategoricalCrossentropy,
            learningRate);
    }

    void backwardFromGradient(V2D grad, bool preActivatedOutput, float lr) {
        ++step;
        bool gradIs2D = true;
        bool isOutputSide = true;
        V4D grad4D;

        for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
            Layer* layer = layers[i].get();
            const bool skipOutputActivationDerivative = isOutputSide && preActivatedOutput;
            const LAYER type = layer->getLayerType();

            if (type == LAYER::FC) {
                detail::require(gradIs2D, "CNN::backward: FC received 4D gradient");
                grad = layer->backward2D(grad, optimizer, lr, step, skipOutputActivationDerivative);
                gradIs2D = true;
            }
            else if (type == LAYER::Flatten) {
                Flatten* flatten = dynamic_cast<Flatten*>(layer);
                detail::require(flatten != nullptr, "CNN::backward: invalid Flatten layer");
                grad4D = flatten->backwardFrom2D(grad);
                gradIs2D = false;
            }
            else if (type == LAYER::Act || type == LAYER::Norm || type == LAYER::Dropout) {
                if (gradIs2D)
                    grad = layer->backward2D(grad, optimizer, lr, step, skipOutputActivationDerivative);
                else
                    grad4D = layer->backward4D(grad4D, optimizer, lr, step, skipOutputActivationDerivative);
            }
            else {
                if (gradIs2D)
                    break;
                grad4D = layer->backward4D(grad4D, optimizer, lr, step, skipOutputActivationDerivative);
            }

            isOutputSide = false;
        }
    }

    float lossFunc(const V2D& target, const V2D& out, LOSS lossType) const {
        if (target.empty() || out.empty())
            return 0.0f;
        detail::require(target.size() == out.size(), "lossFunc: batch size mismatch");

        float lossValue = 0.0f;
        const float eps = 1e-6f;
        for (size_t n = 0; n < out.size(); ++n) {
            detail::require(target[n].size() == out[n].size(), "lossFunc: output size mismatch");
            for (size_t i = 0; i < out[n].size(); ++i) {
                const float t = target[n][i];
                const float y = out[n][i];
                if (lossType == LOSS::MSE || lossType == LOSS::RMSE) {
                    const float e = y - t;
                    lossValue += e * e;
                }
                else if (lossType == LOSS::BinaryCrossentropy) {
                    lossValue -= t * std::log(std::max(y, eps)) +
                        (1.0f - t) * std::log(std::max(1.0f - y, eps));
                }
                else {
                    lossValue -= t * std::log(std::max(y, eps));
                }
            }
        }

        lossValue /= static_cast<float>(std::max<size_t>(1, out.size()));
        if (lossType == LOSS::RMSE)
            return std::sqrt(lossValue);
        return lossValue;
    }

    V2D derivativeLoss(const V2D& target, const V2D& out, LOSS lossType) const {
        V2D grad = out;
        if (target.empty() || out.empty())
            return grad;
        detail::require(target.size() == out.size(), "derivativeLoss: batch size mismatch");

        const float eps = 1e-6f;
        float rmse = 0.0f;
        if (lossType == LOSS::RMSE)
            rmse = std::max(lossFunc(target, out, LOSS::RMSE), eps);

        for (size_t n = 0; n < out.size(); ++n) {
            detail::require(target[n].size() == out[n].size(), "derivativeLoss: output size mismatch");
            for (size_t i = 0; i < out[n].size(); ++i) {
                if (lossType == LOSS::MSE) {
                    grad[n][i] = 2.0f * (out[n][i] - target[n][i]);
                }
                else if (lossType == LOSS::RMSE) {
                    grad[n][i] = (out[n][i] - target[n][i]) / rmse;
                }
                else if (lossType == LOSS::BinaryCrossentropy) {
                    grad[n][i] = -(target[n][i] / std::max(out[n][i], eps)) +
                        ((1.0f - target[n][i]) / std::max(1.0f - out[n][i], eps));
                }
                else {
                    grad[n][i] = out[n][i] - target[n][i];
                }
            }
        }
        return grad;
    }

    V2D oneHotEncoding(const V1D& label, int outputSize) const {
        V2D encoded(label.size(), V1D(std::max(outputSize, 0), 0.0f));
        for (size_t i = 0; i < label.size(); ++i) {
            const int idx = static_cast<int>(label[i]);
            if (idx >= 0 && idx < outputSize)
                encoded[i][idx] = 1.0f;
        }
        return encoded;
    }

    void normalization(V4D& images) {
        for (size_t n = 0; n < images.size(); ++n)
            for (size_t c = 0; c < images[n].size(); ++c)
                for (size_t y = 0; y < images[n][c].size(); ++y)
                    for (size_t x = 0; x < images[n][c][y].size(); ++x)
                        images[n][c][y][x] /= 255.0f;
    }

    V4D zeroFillToFit(const V4D& images) {
        size_t maxC = 0, maxH = 0, maxW = 0;
        for (size_t n = 0; n < images.size(); ++n) {
            maxC = std::max(maxC, images[n].size());
            for (size_t c = 0; c < images[n].size(); ++c) {
                maxH = std::max(maxH, images[n][c].size());
                for (size_t y = 0; y < images[n][c].size(); ++y)
                    maxW = std::max(maxW, images[n][c][y].size());
            }
        }

        V4D fitted(images.size(), V3D(maxC, V2D(maxH, V1D(maxW, 0.0f))));
        for (size_t n = 0; n < images.size(); ++n)
            for (size_t c = 0; c < images[n].size(); ++c)
                for (size_t y = 0; y < images[n][c].size(); ++y)
                    for (size_t x = 0; x < images[n][c][y].size(); ++x)
                        fitted[n][c][y][x] = images[n][c][y][x];
        return fitted;
    }

    float accuracy(const V4D& images, const V1D& labels) {
        V2D out = predict(images);
        if (out.empty() || labels.empty())
            return 0.0f;
        int correct = 0;
        const size_t n = std::min(out.size(), labels.size());
        for (size_t i = 0; i < n; ++i) {
            const int pred = static_cast<int>(std::max_element(out[i].begin(), out[i].end()) - out[i].begin());
            if (pred == static_cast<int>(labels[i]))
                ++correct;
        }
        return n ? static_cast<float>(correct) / static_cast<float>(n) : 0.0f;
    }

    float evaluateLoss(const V4D& images, const V1D& labels) {
        V2D out = predict(images);
        V2D target = oneHotEncoding(labels, out.empty() ? 0 : static_cast<int>(out[0].size()));
        return lossFunc(target, out, loss);
    }

    float gradientCheckVectorMSE(const V1D& input, const V1D& target, float epsilon = 1e-3f) {
        setTraining(false);
        feedforward(V2D(1, input));

        Layer* candidate = nullptr;
        V2D* weights = nullptr;
        for (size_t i = 0; i < layers.size(); ++i) {
            V2D* w = layers[i]->getWeight2D();
            if (w && !w->empty() && !(*w)[0].empty()) {
                candidate = layers[i].get();
                weights = w;
                break;
            }
        }
        if (!candidate || !weights)
            return 0.0f;

        const float original = (*weights)[0][0];
        (*weights)[0][0] = original + epsilon;
        const float lossPlus = lossFunc(V2D(1, target), feedforward(V2D(1, input)), LOSS::MSE);
        (*weights)[0][0] = original - epsilon;
        const float lossMinus = lossFunc(V2D(1, target), feedforward(V2D(1, input)), LOSS::MSE);
        (*weights)[0][0] = original;

        V2D out = feedforward(V2D(1, input));
        V2D grad = derivativeLoss(V2D(1, target), out, LOSS::MSE);
        backwardFromGradient(grad, false, 0.0f);

        const V2D& analyticGrad = candidate->getLastGradWeight2D();
        if (analyticGrad.empty() || analyticGrad[0].empty())
            return std::numeric_limits<float>::infinity();

        const float numerical = (lossPlus - lossMinus) / (2.0f * epsilon);
        return std::abs(numerical - analyticGrad[0][0]);
    }

    bool save(const std::string& filename) const {
        std::ofstream out(filename, std::ios::binary);
        return out.good() && saveBinary(out);
    }

    bool load(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        return in.good() && loadBinary(in);
    }

    bool saveBinary(std::ostream& out) const {
        const uint32_t magic = 0x334E4E43u; // CNN3
        const uint32_t version = 3u;
        const uint32_t count = static_cast<uint32_t>(layers.size());
        detail::write(out, magic);
        detail::write(out, version);
        detail::write(out, count);
        for (size_t i = 0; i < layers.size(); ++i) {
            const uint32_t type = static_cast<uint32_t>(layers[i]->getLayerType());
            detail::write(out, type);
            if (!layers[i]->save(out))
                return false;
        }
        return out.good();
    }

    bool loadBinary(std::istream& in) {
        uint32_t magic = 0;
        uint32_t version = 0;
        uint32_t count = 0;
        if (!detail::read(in, magic) || magic != 0x334E4E43u)
            return false;
        if (!detail::read(in, version) || version != 3u)
            return false;
        if (!detail::read(in, count) || count > 256u)
            return false;

        std::vector<std::unique_ptr<Layer>> loaded;
        loaded.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t type = 0;
            if (!detail::read(in, type))
                return false;

            std::unique_ptr<Layer> layer;
            const LAYER layerType = static_cast<LAYER>(type);
            if (layerType == LAYER::Conv) layer.reset(new Conv());
            else if (layerType == LAYER::Pool) layer.reset(new Pooling());
            else if (layerType == LAYER::Act) layer.reset(new Activation());
            else if (layerType == LAYER::Padding) layer.reset(new Padding());
            else if (layerType == LAYER::FC) layer.reset(new FullyConnected());
            else if (layerType == LAYER::Norm) layer.reset(new BatchNorm());
            else if (layerType == LAYER::Dropout) layer.reset(new Dropout());
            else if (layerType == LAYER::Flatten) layer.reset(new Flatten());
            else return false;

            if (!layer->load(in))
                return false;
            loaded.push_back(std::move(layer));
        }

        layers.swap(loaded);
        step = 0;
        output.clear();
        return true;
    }

    bool shuffleEachEpoch = true;
    V2D output;

private:
    V4D image;
    V1D label1D;
    V4D testImage;
    V1D testLabel;
    V5D imageSet;
    V1D target1D;
    LOSS loss = LOSS::MSE;
    Optimizer optimizer;
    float learningRate = 0.0001f;
    int step = 0;
    bool m_training = true;
    std::vector<std::unique_ptr<Layer>> layers;
};

} // namespace cnn
