#pragma once

#include "SimpleNNCommon.h"

namespace cnn {

class LSTMLayer {
public:
    LSTMLayer(int hidden = 16, bool returnSequencesValue = false)
        : hiddenSize(std::max(1, hidden)), returnSequences(returnSequencesValue) {}

    int outputSize() const { return hiddenSize; }
    bool returnsSequences() const { return returnSequences; }

    void setReturnSequences(bool value) { returnSequences = value; }

    V3D forward(const V3D& input) {
        detail::checkRectangular(input, "LSTMLayer::forward: input must be [batch][time][features]");
        detail::require(!input.empty() && !input[0].empty() && !input[0][0].empty(),
            "LSTMLayer::forward: empty input");

        const int batch = static_cast<int>(input.size());
        const int timeSteps = static_cast<int>(input[0].size());
        const int features = static_cast<int>(input[0][0].size());
        initialize(features);

        lastInput = input;
        xCache = input;
        hPrevCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        cPrevCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        fCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        iCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        gCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        oCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        cCache = detail::zeros3D(batch, timeSteps, hiddenSize);
        hCache = detail::zeros3D(batch, timeSteps, hiddenSize);

        for (int n = 0; n < batch; ++n) {
            V1D hPrev(hiddenSize, 0.0f);
            V1D cPrev(hiddenSize, 0.0f);
            for (int t = 0; t < timeSteps; ++t) {
                hPrevCache[n][t] = hPrev;
                cPrevCache[n][t] = cPrev;

                for (int h = 0; h < hiddenSize; ++h) {
                    float zf = bf[h];
                    float zi = bi[h];
                    float zg = bg[h];
                    float zo = bo[h];

                    for (int j = 0; j < inputSize; ++j) {
                        const float x = input[n][t][j];
                        zf += x * Wf[j][h];
                        zi += x * Wi[j][h];
                        zg += x * Wg[j][h];
                        zo += x * Wo[j][h];
                    }
                    for (int j = 0; j < hiddenSize; ++j) {
                        const float hp = hPrev[j];
                        zf += hp * Uf[j][h];
                        zi += hp * Ui[j][h];
                        zg += hp * Ug[j][h];
                        zo += hp * Uo[j][h];
                    }

                    const float f = activateValue(zf, ACTIVATION::Sigmoid);
                    const float ii = activateValue(zi, ACTIVATION::Sigmoid);
                    const float g = std::tanh(zg);
                    const float o = activateValue(zo, ACTIVATION::Sigmoid);
                    const float c = f * cPrev[h] + ii * g;
                    const float hh = o * std::tanh(c);

                    fCache[n][t][h] = f;
                    iCache[n][t][h] = ii;
                    gCache[n][t][h] = g;
                    oCache[n][t][h] = o;
                    cCache[n][t][h] = c;
                    hCache[n][t][h] = hh;
                }

                hPrev = hCache[n][t];
                cPrev = cCache[n][t];
            }
        }

        if (returnSequences)
            return hCache;

        V3D out(batch, V2D(1, V1D(hiddenSize, 0.0f)));
        for (int n = 0; n < batch; ++n)
            out[n][0] = hCache[n][timeSteps - 1];
        return out;
    }

    V3D backward(const V3D& gradOutput, Optimizer& optimizer, float learningRate, int step) {
        detail::require(!lastInput.empty(), "LSTMLayer::backward: forward must be called first");
        const int batch = static_cast<int>(lastInput.size());
        const int timeSteps = static_cast<int>(lastInput[0].size());

        V3D dhAll = detail::zeros3D(batch, timeSteps, hiddenSize);
        if (returnSequences) {
            detail::require(gradOutput.size() == static_cast<size_t>(batch), "LSTMLayer::backward: batch mismatch");
            for (int n = 0; n < batch; ++n) {
                detail::require(gradOutput[n].size() == static_cast<size_t>(timeSteps), "LSTMLayer::backward: time mismatch");
                for (int t = 0; t < timeSteps; ++t) {
                    detail::require(gradOutput[n][t].size() == static_cast<size_t>(hiddenSize), "LSTMLayer::backward: hidden mismatch");
                    dhAll[n][t] = gradOutput[n][t];
                }
            }
        }
        else {
            detail::require(gradOutput.size() == static_cast<size_t>(batch), "LSTMLayer::backward: batch mismatch");
            for (int n = 0; n < batch; ++n) {
                detail::require(gradOutput[n].size() == 1u, "LSTMLayer::backward: expected [batch][1][hidden]");
                dhAll[n][timeSteps - 1] = gradOutput[n][0];
            }
        }

        V3D dx = detail::zeros3D(batch, timeSteps, inputSize);
        zeroGradients();

        for (int n = 0; n < batch; ++n) {
            V1D dhNext(hiddenSize, 0.0f);
            V1D dcNext(hiddenSize, 0.0f);

            for (int t = timeSteps - 1; t >= 0; --t) {
                V1D dh(hiddenSize, 0.0f);
                V1D dc(hiddenSize, 0.0f);

                for (int h = 0; h < hiddenSize; ++h) {
                    dh[h] = optimizer.clip(dhAll[n][t][h] + dhNext[h]);
                    const float tanhC = std::tanh(cCache[n][t][h]);
                    dc[h] = optimizer.clip(dcNext[h] + dh[h] * oCache[n][t][h] * (1.0f - tanhC * tanhC));
                }

                V1D dzf(hiddenSize, 0.0f), dzi(hiddenSize, 0.0f), dzg(hiddenSize, 0.0f), dzo(hiddenSize, 0.0f);
                V1D dhPrev(hiddenSize, 0.0f), dcPrev(hiddenSize, 0.0f);

                for (int h = 0; h < hiddenSize; ++h) {
                    const float f = fCache[n][t][h];
                    const float ii = iCache[n][t][h];
                    const float g = gCache[n][t][h];
                    const float o = oCache[n][t][h];
                    const float cPrev = cPrevCache[n][t][h];
                    const float tanhC = std::tanh(cCache[n][t][h]);

                    const float df = dc[h] * cPrev;
                    const float di = dc[h] * g;
                    const float dg = dc[h] * ii;
                    const float dOutputGate = dh[h] * tanhC;

                    dzf[h] = optimizer.clip(df * f * (1.0f - f));
                    dzi[h] = optimizer.clip(di * ii * (1.0f - ii));
                    dzg[h] = optimizer.clip(dg * (1.0f - g * g));
                    dzo[h] = optimizer.clip(dOutputGate * o * (1.0f - o));
                    dcPrev[h] = optimizer.clip(dc[h] * f);
                }

                for (int j = 0; j < inputSize; ++j) {
                    for (int h = 0; h < hiddenSize; ++h) {
                        const float x = lastInput[n][t][j];
                        gWf[j][h] += x * dzf[h];
                        gWi[j][h] += x * dzi[h];
                        gWg[j][h] += x * dzg[h];
                        gWo[j][h] += x * dzo[h];

                        dx[n][t][j] += Wf[j][h] * dzf[h] + Wi[j][h] * dzi[h] +
                            Wg[j][h] * dzg[h] + Wo[j][h] * dzo[h];
                    }
                }

                for (int j = 0; j < hiddenSize; ++j) {
                    for (int h = 0; h < hiddenSize; ++h) {
                        const float hp = hPrevCache[n][t][j];
                        gUf[j][h] += hp * dzf[h];
                        gUi[j][h] += hp * dzi[h];
                        gUg[j][h] += hp * dzg[h];
                        gUo[j][h] += hp * dzo[h];

                        dhPrev[j] += Uf[j][h] * dzf[h] + Ui[j][h] * dzi[h] +
                            Ug[j][h] * dzg[h] + Uo[j][h] * dzo[h];
                    }
                }

                for (int h = 0; h < hiddenSize; ++h) {
                    gbf[h] += dzf[h];
                    gbi[h] += dzi[h];
                    gbg[h] += dzg[h];
                    gbo[h] += dzo[h];
                }

                dhNext = dhPrev;
                dcNext = dcPrev;
            }
        }

        const float denom = static_cast<float>(std::max(1, batch));
        applyGradients(optimizer, learningRate, step, denom);
        lastGradInput = dx;
        return dx;
    }

    bool save(std::ostream& out) const {
        detail::write(out, hiddenSize);
        detail::write(out, inputSize);
        detail::write(out, returnSequences);
        detail::writeV2D(out, Wf); detail::writeV2D(out, Wi); detail::writeV2D(out, Wg); detail::writeV2D(out, Wo);
        detail::writeV2D(out, Uf); detail::writeV2D(out, Ui); detail::writeV2D(out, Ug); detail::writeV2D(out, Uo);
        detail::writeV1D(out, bf); detail::writeV1D(out, bi); detail::writeV1D(out, bg); detail::writeV1D(out, bo);
        return out.good();
    }

    bool load(std::istream& in) {
        if (!detail::read(in, hiddenSize) || !detail::read(in, inputSize) || !detail::read(in, returnSequences))
            return false;
        if (!detail::readV2D(in, Wf) || !detail::readV2D(in, Wi) || !detail::readV2D(in, Wg) || !detail::readV2D(in, Wo)) return false;
        if (!detail::readV2D(in, Uf) || !detail::readV2D(in, Ui) || !detail::readV2D(in, Ug) || !detail::readV2D(in, Uo)) return false;
        if (!detail::readV1D(in, bf) || !detail::readV1D(in, bi) || !detail::readV1D(in, bg) || !detail::readV1D(in, bo)) return false;
        initialized = true;
        resetOptimizerState();
        return true;
    }

private:
    int hiddenSize = 16;
    int inputSize = 0;
    bool returnSequences = false;
    bool initialized = false;

    V2D Wf, Wi, Wg, Wo;
    V2D Uf, Ui, Ug, Uo;
    V1D bf, bi, bg, bo;

    V2D mWf, mWi, mWg, mWo, vWf, vWi, vWg, vWo;
    V2D mUf, mUi, mUg, mUo, vUf, vUi, vUg, vUo;
    V1D mbf, mbi, mbg, mbo, vbf, vbi, vbg, vbo;

    V2D gWf, gWi, gWg, gWo;
    V2D gUf, gUi, gUg, gUo;
    V1D gbf, gbi, gbg, gbo;

    V3D lastInput, xCache, hPrevCache, cPrevCache;
    V3D fCache, iCache, gCache, oCache, cCache, hCache;
    V3D lastGradInput;

    void initialize(int features) {
        if (initialized) {
            detail::require(inputSize == features, "LSTMLayer: input size changed after initialization");
            return;
        }

        inputSize = features;
        std::mt19937 rng(std::random_device{}());
        const float scaleX = std::sqrt(1.0f / static_cast<float>(std::max(1, inputSize)));
        const float scaleH = std::sqrt(1.0f / static_cast<float>(std::max(1, hiddenSize)));
        std::uniform_real_distribution<float> distX(-scaleX, scaleX);
        std::uniform_real_distribution<float> distH(-scaleH, scaleH);

        Wf = detail::zeros2D(inputSize, hiddenSize); Wi = detail::zeros2D(inputSize, hiddenSize);
        Wg = detail::zeros2D(inputSize, hiddenSize); Wo = detail::zeros2D(inputSize, hiddenSize);
        Uf = detail::zeros2D(hiddenSize, hiddenSize); Ui = detail::zeros2D(hiddenSize, hiddenSize);
        Ug = detail::zeros2D(hiddenSize, hiddenSize); Uo = detail::zeros2D(hiddenSize, hiddenSize);

        for (int i = 0; i < inputSize; ++i) {
            for (int h = 0; h < hiddenSize; ++h) {
                Wf[i][h] = distX(rng); Wi[i][h] = distX(rng); Wg[i][h] = distX(rng); Wo[i][h] = distX(rng);
            }
        }
        for (int i = 0; i < hiddenSize; ++i) {
            for (int h = 0; h < hiddenSize; ++h) {
                Uf[i][h] = distH(rng); Ui[i][h] = distH(rng); Ug[i][h] = distH(rng); Uo[i][h] = distH(rng);
            }
        }

        bf.assign(hiddenSize, 1.0f); // forget gate bias: common stable default
        bi.assign(hiddenSize, 0.0f);
        bg.assign(hiddenSize, 0.0f);
        bo.assign(hiddenSize, 0.0f);

        resetOptimizerState();
        initialized = true;
    }

    static V2D like2D(const V2D& src) {
        V2D out(src.size());
        for (size_t i = 0; i < src.size(); ++i)
            out[i].assign(src[i].size(), 0.0f);
        return out;
    }

    static V1D like1D(const V1D& src) {
        return V1D(src.size(), 0.0f);
    }

    void resetOptimizerState() {
        mWf = like2D(Wf); mWi = like2D(Wi); mWg = like2D(Wg); mWo = like2D(Wo);
        vWf = like2D(Wf); vWi = like2D(Wi); vWg = like2D(Wg); vWo = like2D(Wo);
        mUf = like2D(Uf); mUi = like2D(Ui); mUg = like2D(Ug); mUo = like2D(Uo);
        vUf = like2D(Uf); vUi = like2D(Ui); vUg = like2D(Ug); vUo = like2D(Uo);
        mbf = like1D(bf); mbi = like1D(bi); mbg = like1D(bg); mbo = like1D(bo);
        vbf = like1D(bf); vbi = like1D(bi); vbg = like1D(bg); vbo = like1D(bo);
    }

    void zeroGradients() {
        gWf = like2D(Wf); gWi = like2D(Wi); gWg = like2D(Wg); gWo = like2D(Wo);
        gUf = like2D(Uf); gUi = like2D(Ui); gUg = like2D(Ug); gUo = like2D(Uo);
        gbf = like1D(bf); gbi = like1D(bi); gbg = like1D(bg); gbo = like1D(bo);
    }

    static void update2D(V2D& w, const V2D& g, V2D& m, V2D& v, const Optimizer& opt, float lr, int step, float denom) {
        for (size_t i = 0; i < w.size(); ++i)
            for (size_t j = 0; j < w[i].size(); ++j)
                w[i][j] = opt.update(w[i][j], g[i][j] / denom, m[i][j], v[i][j], step, lr);
    }

    static void update1D(V1D& w, const V1D& g, V1D& m, V1D& v, const Optimizer& opt, float lr, int step, float denom) {
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = opt.update(w[i], g[i] / denom, m[i], v[i], step, lr);
    }

    void applyGradients(const Optimizer& opt, float lr, int step, float denom) {
        update2D(Wf, gWf, mWf, vWf, opt, lr, step, denom); update2D(Wi, gWi, mWi, vWi, opt, lr, step, denom);
        update2D(Wg, gWg, mWg, vWg, opt, lr, step, denom); update2D(Wo, gWo, mWo, vWo, opt, lr, step, denom);
        update2D(Uf, gUf, mUf, vUf, opt, lr, step, denom); update2D(Ui, gUi, mUi, vUi, opt, lr, step, denom);
        update2D(Ug, gUg, mUg, vUg, opt, lr, step, denom); update2D(Uo, gUo, mUo, vUo, opt, lr, step, denom);
        update1D(bf, gbf, mbf, vbf, opt, lr, step, denom); update1D(bi, gbi, mbi, vbi, opt, lr, step, denom);
        update1D(bg, gbg, mbg, vbg, opt, lr, step, denom); update1D(bo, gbo, mbo, vbo, opt, lr, step, denom);
    }
};

class DenseLayer {
public:
    DenseLayer(int dense = 1, ACTIVATION activation = ACTIVATION::None)
        : denseSize(std::max(1, dense)), act(activation) {}

    V2D forward(const V2D& input) {
        detail::require(!input.empty(), "DenseLayer::forward: empty input");
        const int in = static_cast<int>(input[0].size());
        for (size_t n = 0; n < input.size(); ++n)
            detail::require(input[n].size() == static_cast<size_t>(in), "DenseLayer::forward: inconsistent input width");
        initialize(in);
        lastInput = input;
        V2D out(input.size(), V1D(denseSize, 0.0f));
        for (size_t n = 0; n < input.size(); ++n) {
            for (int o = 0; o < denseSize; ++o) {
                float sum = bias[o];
                for (int i = 0; i < inputSize; ++i)
                    sum += input[n][i] * weight[i][o];
                out[n][o] = sum;
            }
            applyActivation(out[n], act);
        }
        lastOutput = out;
        return out;
    }

    V2D backward(const V2D& gradOutput, Optimizer& optimizer, float learningRate, int step, bool preActivated = false) {
        V2D dz = gradOutput;
        detail::require(dz.size() == lastInput.size(), "DenseLayer::backward: batch mismatch");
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

        V2D gradInput(lastInput.size(), V1D(inputSize, 0.0f));
        V2D gradW = detail::zeros2D(inputSize, denseSize);
        V1D gradB(denseSize, 0.0f);

        for (size_t n = 0; n < dz.size(); ++n) {
            for (int o = 0; o < denseSize; ++o) {
                const float d = optimizer.clip(dz[n][o]);
                gradB[o] += d;
                for (int i = 0; i < inputSize; ++i) {
                    gradW[i][o] += lastInput[n][i] * d;
                    gradInput[n][i] += weight[i][o] * d;
                }
            }
        }

        const float denom = static_cast<float>(std::max<size_t>(1, dz.size()));
        for (int i = 0; i < inputSize; ++i)
            for (int o = 0; o < denseSize; ++o)
                weight[i][o] = optimizer.update(weight[i][o], gradW[i][o] / denom, weightM[i][o], weightV[i][o], step, learningRate);
        for (int o = 0; o < denseSize; ++o)
            bias[o] = optimizer.update(bias[o], gradB[o] / denom, biasM[o], biasV[o], step, learningRate);
        return gradInput;
    }

    int outputSize() const { return denseSize; }
    ACTIVATION activation() const { return act; }

    bool save(std::ostream& out) const {
        detail::write(out, denseSize);
        detail::write(out, inputSize);
        detail::write(out, static_cast<int>(act));
        detail::writeV2D(out, weight);
        detail::writeV1D(out, bias);
        return out.good();
    }

    bool load(std::istream& in) {
        int actValue = 0;
        if (!detail::read(in, denseSize) || !detail::read(in, inputSize) || !detail::read(in, actValue)) return false;
        act = static_cast<ACTIVATION>(actValue);
        if (!detail::readV2D(in, weight) || !detail::readV1D(in, bias)) return false;
        initialized = true;
        resetOptimizerState();
        return true;
    }

private:
    int denseSize = 1;
    int inputSize = 0;
    ACTIVATION act = ACTIVATION::None;
    bool initialized = false;
    V2D weight, weightM, weightV;
    V1D bias, biasM, biasV;
    V2D lastInput, lastOutput;

    void initialize(int input) {
        if (initialized) {
            detail::require(inputSize == input, "DenseLayer: input size changed after initialization");
            return;
        }
        inputSize = input;
        std::mt19937 rng(std::random_device{}());
        const float scale = (act == ACTIVATION::ReLU || act == ACTIVATION::Leaky_ReLU)
            ? std::sqrt(2.0f / static_cast<float>(std::max(1, inputSize)))
            : std::sqrt(6.0f / static_cast<float>(std::max(1, inputSize + denseSize)));
        std::uniform_real_distribution<float> dist(-scale, scale);
        weight = detail::zeros2D(inputSize, denseSize);
        for (int i = 0; i < inputSize; ++i)
            for (int o = 0; o < denseSize; ++o)
                weight[i][o] = dist(rng);
        bias.assign(denseSize, 0.0f);
        resetOptimizerState();
        initialized = true;
    }

    void resetOptimizerState() {
        weightM = detail::zeros2D(weight.size(), weight.empty() ? 0 : weight[0].size());
        weightV = weightM;
        biasM.assign(bias.size(), 0.0f);
        biasV.assign(bias.size(), 0.0f);
    }
};

class LSTM {
public:
    LSTM() {}
    LSTM(const V3D& sequenceData, const V2D& targetData) : sequences(sequenceData), targets(targetData) {}
    LSTM(const V3D& sequenceData, const V1D& classLabels) : sequences(sequenceData), labels(classLabels) {}

    LSTM(const LSTM&) = delete;
    LSTM& operator=(const LSTM&) = delete;
    LSTM(LSTM&&) noexcept = default;
    LSTM& operator=(LSTM&&) noexcept = default;

    void clear() {
        lstmLayers.clear();
        denseLayers.clear();
        output.clear();
        step = 0;
    }

    void addLSTM(int hiddenSize, bool returnSequences = false) {
        if (!lstmLayers.empty())
            lstmLayers.back().setReturnSequences(true);
        lstmLayers.emplace_back(hiddenSize, returnSequences);
    }

    void addDense(int dense, ACTIVATION act = ACTIVATION::None) {
        denseLayers.emplace_back(dense, act);
    }

    void compile(OPTIMIZER optimizerType, LOSS lossType, float lr = 0.001f) {
        optimizer.setType(optimizerType);
        loss = lossType;
        learningRate = lr;
    }

    void setLearningRate(float lr) { learningRate = lr; }
    void setGradientClip(float clipValue) { optimizer.setClip(clipValue); }

    V2D feedforward(const V3D& input) {
        detail::require(!lstmLayers.empty(), "LSTM::feedforward: add at least one LSTM layer");
        V3D current = input;
        for (size_t i = 0; i < lstmLayers.size(); ++i)
            current = lstmLayers[i].forward(current);

        lastSequenceOutput = current;
        V2D current2D = sequenceToBatchFeatures(current);
        for (size_t i = 0; i < denseLayers.size(); ++i)
            current2D = denseLayers[i].forward(current2D);
        output = current2D;
        return output;
    }

    V1D predictOne(const V2D& singleSequence) {
        V3D batch(1, singleSequence);
        V2D out = feedforward(batch);
        return out.empty() ? V1D() : out[0];
    }

    V2D predict(const V3D& batchSequences) {
        return feedforward(batchSequences);
    }

    float trainBatch(const V3D& batchSequences, const V2D& batchTargets, float lr = -1.0f) {
        V2D out = feedforward(batchSequences);
        V2D grad = derivativeLoss2D(batchTargets, out, loss);
        backwardFromGradient(grad,
            loss == LOSS::CategoricalCrossentropy || loss == LOSS::SparseCategoricalCrossentropy,
            lr > 0.0f ? lr : learningRate);
        return lossFunc2D(batchTargets, out, loss);
    }

    float trainBatchLabels(const V3D& batchSequences, const V1D& batchLabels, float lr = -1.0f) {
        V2D out = feedforward(batchSequences);
        V2D target = oneHotEncoding(batchLabels, out.empty() ? 0 : static_cast<int>(out[0].size()));
        V2D grad = derivativeLoss2D(target, out, loss);
        backwardFromGradient(grad,
            loss == LOSS::CategoricalCrossentropy || loss == LOSS::SparseCategoricalCrossentropy,
            lr > 0.0f ? lr : learningRate);
        return lossFunc2D(target, out, loss);
    }

    void fit(int epochs, int batchSize) {
        detail::require(!sequences.empty(), "LSTM::fit: sequence dataset is empty");
        if (batchSize <= 0) batchSize = 1;

        const bool hasClassLabels = !labels.empty();
        detail::require(hasClassLabels || !targets.empty(), "LSTM::fit: labels or targets are required");
        detail::require(!hasClassLabels || labels.size() >= sequences.size(), "LSTM::fit: label count is smaller than sequence count");
        detail::require(hasClassLabels || targets.size() >= sequences.size(), "LSTM::fit: target count is smaller than sequence count");

        std::vector<size_t> order(sequences.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(std::random_device{}());

        for (int epoch = 0; epoch < epochs; ++epoch) {
            if (shuffleEachEpoch)
                std::shuffle(order.begin(), order.end(), rng);

            for (size_t start = 0; start < order.size(); start += static_cast<size_t>(batchSize)) {
                const size_t end = std::min(order.size(), start + static_cast<size_t>(batchSize));
                V3D batch;
                batch.reserve(end - start);
                for (size_t i = start; i < end; ++i)
                    batch.push_back(sequences[order[i]]);

                if (hasClassLabels) {
                    V1D bLabels;
                    bLabels.reserve(end - start);
                    for (size_t i = start; i < end; ++i)
                        bLabels.push_back(labels[order[i]]);
                    trainBatchLabels(batch, bLabels);
                }
                else {
                    V2D bTargets;
                    bTargets.reserve(end - start);
                    for (size_t i = start; i < end; ++i)
                        bTargets.push_back(targets[order[i]]);
                    trainBatch(batch, bTargets);
                }
            }
        }
    }

    using BatchLoader = std::function<bool(int epoch, int batchIndex, V3D& batch, V2D& batchTargets, V1D& batchLabels)>;

    void fitGenerator(int epochs, BatchLoader loader) {
        detail::require(static_cast<bool>(loader), "LSTM::fitGenerator: loader is empty");
        for (int epoch = 0; epoch < epochs; ++epoch) {
            for (int batchIndex = 0;; ++batchIndex) {
                V3D batch;
                V2D batchTargets;
                V1D batchLabels;
                if (!loader(epoch, batchIndex, batch, batchTargets, batchLabels))
                    break;
                if (batch.empty())
                    continue;
                if (!batchLabels.empty())
                    trainBatchLabels(batch, batchLabels);
                else
                    trainBatch(batch, batchTargets);
            }
        }
    }

    void backwardFromGradient(V2D grad, bool preActivatedOutput, float lr) {
        ++step;
        bool isOutputSide = true;

        for (int i = static_cast<int>(denseLayers.size()) - 1; i >= 0; --i) {
            const bool skipActivation = isOutputSide && preActivatedOutput;
            grad = denseLayers[static_cast<size_t>(i)].backward(grad, optimizer, lr, step, skipActivation);
            isOutputSide = false;
        }

        V3D gradSeq = batchFeaturesToSequence(grad, lastSequenceOutput);
        for (int i = static_cast<int>(lstmLayers.size()) - 1; i >= 0; --i)
            gradSeq = lstmLayers[static_cast<size_t>(i)].backward(gradSeq, optimizer, lr, step);
    }

    float lossFunc(const V2D& target, const V2D& out, LOSS lossType) const {
        return lossFunc2D(target, out, lossType);
    }

    V2D derivativeLoss(const V2D& target, const V2D& out, LOSS lossType) const {
        return derivativeLoss2D(target, out, lossType);
    }

    void setShuffleEachEpoch(bool enabled) { shuffleEachEpoch = enabled; }

    void save(const std::string& filename) const {
        std::ofstream out(filename, std::ios::binary);
        saveBinary(out);
    }

    void load(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        loadBinary(in);
    }

    bool saveBinary(std::ostream& out) const {
        const uint32_t magic = 0x3154534Cu; // LST1
        const uint32_t version = 1u;
        detail::write(out, magic);
        detail::write(out, version);
        detail::write(out, static_cast<uint32_t>(lstmLayers.size()));
        for (size_t i = 0; i < lstmLayers.size(); ++i)
            lstmLayers[i].save(out);
        detail::write(out, static_cast<uint32_t>(denseLayers.size()));
        for (size_t i = 0; i < denseLayers.size(); ++i)
            denseLayers[i].save(out);
        return out.good();
    }

    bool loadBinary(std::istream& in) {
        uint32_t magic = 0, version = 0, lstmCount = 0, denseCount = 0;
        if (!detail::read(in, magic) || magic != 0x3154534Cu) return false;
        if (!detail::read(in, version) || version != 1u) return false;
        if (!detail::read(in, lstmCount) || lstmCount > 128u) return false;
        std::vector<LSTMLayer> loadedLstm;
        loadedLstm.reserve(lstmCount);
        for (uint32_t i = 0; i < lstmCount; ++i) {
            LSTMLayer layer;
            if (!layer.load(in)) return false;
            loadedLstm.push_back(std::move(layer));
        }
        if (!detail::read(in, denseCount) || denseCount > 128u) return false;
        std::vector<DenseLayer> loadedDense;
        loadedDense.reserve(denseCount);
        for (uint32_t i = 0; i < denseCount; ++i) {
            DenseLayer layer;
            if (!layer.load(in)) return false;
            loadedDense.push_back(std::move(layer));
        }
        lstmLayers.swap(loadedLstm);
        denseLayers.swap(loadedDense);
        step = 0;
        return true;
    }

    V2D output;

private:
    V3D sequences;
    V2D targets;
    V1D labels;
    LOSS loss = LOSS::MSE;
    Optimizer optimizer;
    float learningRate = 0.001f;
    int step = 0;
    bool shuffleEachEpoch = true;
    std::vector<LSTMLayer> lstmLayers;
    std::vector<DenseLayer> denseLayers;
    V3D lastSequenceOutput;

    static V2D sequenceToBatchFeatures(const V3D& seq) {
        detail::require(!seq.empty() && !seq[0].empty(), "sequenceToBatchFeatures: empty sequence");
        V2D out(seq.size());
        for (size_t n = 0; n < seq.size(); ++n)
            out[n] = seq[n].back();
        return out;
    }

    static V3D batchFeaturesToSequence(const V2D& grad, const V3D& sequenceShape) {
        detail::require(sequenceShape.size() == grad.size(), "batchFeaturesToSequence: batch mismatch");
        const size_t batch = sequenceShape.size();
        const size_t timeSteps = sequenceShape.empty() ? 0 : sequenceShape[0].size();
        const size_t features = (timeSteps && !sequenceShape[0].empty()) ? sequenceShape[0][0].size() : 0;
        V3D out(batch, V2D(timeSteps, V1D(features, 0.0f)));
        for (size_t n = 0; n < batch; ++n) {
            detail::require(!out[n].empty(), "batchFeaturesToSequence: empty time dimension");
            detail::require(grad[n].size() == features, "batchFeaturesToSequence: feature mismatch");
            out[n][timeSteps - 1] = grad[n];
        }
        return out;
    }
};

} // namespace cnn
