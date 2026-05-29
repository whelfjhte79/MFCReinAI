#pragma once

#include "SimpleCNN.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

#define INPUT_NODES 16
#define ACTION_NODES 4
#define EPS 1e-8

struct ObstacleRect {
    double left, top, right, bottom;
};

struct State {
    double v[INPUT_NODES];
};

class CoreAI {
public:
    CoreAI()
        : m_rng(std::random_device{}()) {
        BuildNetworks();
        LoadModel("model.bin");
    }

    int GetUpdateCount() const { return m_updateCount; }
    double GetLastLoss() const { return m_lastLoss; }
    int GetBufferSize() const { return static_cast<int>(m_states.size()); }

    int GetAction(const State& s) {
        cnn::V1D probs = ActorForward(s);
        NormalizeProbabilities(probs);

        for (int i = 0; i < ACTION_NODES; ++i)
            m_last_probs[i] = probs[i];

        std::uniform_real_distribution<double> dist(0.0, 1.0);
        const double r = dist(m_rng);
        double sum = 0.0;
        for (int i = 0; i < ACTION_NODES; ++i) {
            sum += probs[i];
            if (r <= sum)
                return i;
        }
        return ACTION_NODES - 1;
    }

    void StoreTransition(State s, int action, double reward, State next_s, bool done) {
        if (action < 0 || action >= ACTION_NODES)
            return;

        m_states.push_back(s);
        m_actions.push_back(action);
        m_rewards.push_back(reward);
        m_nextStates.push_back(next_s);
        m_dones.push_back(done);
        m_old_probs.push_back(std::max(m_last_probs[action], EPS));
    }

    void Train() {
        if (m_states.empty())
            return;

        const int N = static_cast<int>(m_states.size());
        const double gamma = 0.99;
        const double lambda = 0.95;
        const double clipEps = 0.2;
        const float lrActor = 0.00008f;
        const float lrCritic = 0.0002f;
        const int epochs = 4;

        std::vector<double> values(N, 0.0);
        std::vector<double> advantages(N, 0.0);
        std::vector<double> returns(N, 0.0);

        for (int i = 0; i < N; ++i)
            values[i] = ForwardCritic(m_states[i]);

        double gae = 0.0;
        for (int i = N - 1; i >= 0; --i) {
            const double nonTerminal = m_dones[i] ? 0.0 : 1.0;
            const double nextValue = ForwardCritic(m_nextStates[i]);
            const double delta = m_rewards[i] + gamma * nextValue * nonTerminal - values[i];
            gae = delta + gamma * lambda * nonTerminal * gae;
            advantages[i] = gae;
            returns[i] = gae + values[i];
        }

        NormalizeAdvantages(advantages);

        double actorLoss = 0.0;
        double criticLoss = 0.0;

        for (int epoch = 0; epoch < epochs; ++epoch) {
            for (int i = 0; i < N; ++i) {
                cnn::V1D input = ToInput(m_states[i]);
                cnn::V1D probs = m_actor.predictVector(input);
                NormalizeProbabilities(probs);

                const int action = m_actions[i];
                const double oldProb = std::max(m_old_probs[i], EPS);
                const double ratio = probs[action] / oldProb;
                const double clippedRatio = Clamp(ratio, 1.0 - clipEps, 1.0 + clipEps);
                const double adv = advantages[i];

                bool useGradient = true;
                if (adv >= 0.0 && ratio > 1.0 + clipEps)
                    useGradient = false;
                if (adv < 0.0 && ratio < 1.0 - clipEps)
                    useGradient = false;

                cnn::V1D policyGrad(ACTION_NODES, 0.0f);
                if (useGradient) {
                    const float scale = static_cast<float>(adv * ratio);
                    for (int a = 0; a < ACTION_NODES; ++a)
                        policyGrad[a] = scale * probs[a];
                    policyGrad[action] -= scale;
                }

                m_actor.trainVectorGradient(input, policyGrad, true, lrActor);

                cnn::V1D targetValue(1, static_cast<float>(returns[i]));
                criticLoss += m_critic.trainVectorMSE(input, targetValue, lrCritic);

                const double unclippedObjective = ratio * adv;
                const double clippedObjective = clippedRatio * adv;
                actorLoss += -((adv >= 0.0)
                    ? std::min(unclippedObjective, clippedObjective)
                    : std::max(unclippedObjective, clippedObjective));
            }
        }

        m_lastLoss = (criticLoss + std::abs(actorLoss) * 0.01) / std::max(1, N * epochs);
        ++m_updateCount;

        if (m_updateCount % 25 == 0)
            SaveModel("model.bin");

        ClearBuffer();
    }

    State MakeState(double x, double y, double vx, double vy,
        double tx, double ty, double w, double h) {
        static const std::vector<ObstacleRect> noObstacles;
        return MakeState(x, y, vx, vy, tx, ty, w, h, noObstacles);
    }

    State MakeState(double x, double y, double vx, double vy,
        double tx, double ty, double w, double h,
        const std::vector<ObstacleRect>& obstacles) {
        State s = {};

        const double safeW = std::max(w, 1.0);
        const double safeH = std::max(h, 1.0);
        const double maxDist = std::sqrt(safeW * safeW + safeH * safeH);

        s.v[0] = (tx - x) / safeW;
        s.v[1] = (ty - y) / safeH;
        s.v[2] = vx / 20.0;
        s.v[3] = vy / 20.0;
        s.v[4] = x / safeW;
        s.v[5] = (safeW - x) / safeW;
        s.v[6] = y / safeH;
        s.v[7] = (safeH - y) / safeH;

        double nearestDist = maxDist;
        double nearestDx = 0.0;
        double nearestDy = 0.0;
        for (size_t i = 0; i < obstacles.size(); ++i) {
            const ObstacleRect& r = obstacles[i];
            const double cx = (r.left + r.right) * 0.5;
            const double cy = (r.top + r.bottom) * 0.5;
            const double dist = DistanceToRect(x, y, r);
            if (dist < nearestDist) {
                nearestDist = dist;
                nearestDx = (cx - x) / safeW;
                nearestDy = (cy - y) / safeH;
            }
        }

        s.v[8] = nearestDx;
        s.v[9] = nearestDy;
        s.v[10] = Clamp(nearestDist / std::max(maxDist, 1.0), 0.0, 1.0);
        s.v[11] = DirectPathBlocked(x, y, tx, ty, obstacles) ? 1.0 : 0.0;

        double rayUp = y;
        double rayDown = safeH - y;
        double rayLeft = x;
        double rayRight = safeW - x;
        ComputeRayDistances(x, y, safeW, safeH, obstacles, rayUp, rayDown, rayLeft, rayRight);

        s.v[12] = Clamp(rayUp / safeH, 0.0, 1.0);
        s.v[13] = Clamp(rayDown / safeH, 0.0, 1.0);
        s.v[14] = Clamp(rayLeft / safeW, 0.0, 1.0);
        s.v[15] = Clamp(rayRight / safeW, 0.0, 1.0);

        return s;
    }

    void SaveModel(const char* filename) {
        std::ofstream out(filename, std::ios::binary);
        if (!out)
            return;

        const uint32_t magic = 0x314F5050u; // PPO1
        const uint32_t version = 1u;
        Write(out, magic);
        Write(out, version);
        m_actor.saveBinary(out);
        m_critic.saveBinary(out);
    }

    void LoadModel(const char* filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in)
            return;

        uint32_t magic = 0;
        uint32_t version = 0;
        if (!Read(in, magic) || magic != 0x314F5050u)
            return;
        if (!Read(in, version) || version != 1u)
            return;

        cnn::CNN loadedActor;
        cnn::CNN loadedCritic;
        if (!loadedActor.loadBinary(in) || !loadedCritic.loadBinary(in))
            return;

        m_actor = std::move(loadedActor);
        m_critic = std::move(loadedCritic);
        ConfigureNetworks();
    }

private:
    cnn::CNN m_actor;
    cnn::CNN m_critic;
    std::mt19937 m_rng;

    std::vector<State> m_states;
    std::vector<State> m_nextStates;
    std::vector<int> m_actions;
    std::vector<double> m_rewards;
    std::vector<double> m_old_probs;
    std::vector<bool> m_dones;

    double m_last_probs[ACTION_NODES] = { 0.25, 0.25, 0.25, 0.25 };
    int m_updateCount = 0;
    double m_lastLoss = 0.0;

    void BuildNetworks() {
        m_actor.addDense(96, cnn::ACTIVATION::TanH);
        m_actor.addDense(64, cnn::ACTIVATION::TanH);
        m_actor.addDense(ACTION_NODES, cnn::ACTIVATION::Softmax);

        m_critic.addDense(96, cnn::ACTIVATION::TanH);
        m_critic.addDense(64, cnn::ACTIVATION::TanH);
        m_critic.addDense(1, cnn::ACTIVATION::None);

        ConfigureNetworks();
    }

    void ConfigureNetworks() {
        m_actor.compile(cnn::OPTIMIZER::Adam, cnn::LOSS::CategoricalCrossentropy, 0.00008f);
        m_actor.setGradientClip(1.0f);
        m_critic.compile(cnn::OPTIMIZER::Adam, cnn::LOSS::MSE, 0.0002f);
        m_critic.setGradientClip(1.0f);
    }

    cnn::V1D ToInput(const State& s) const {
        cnn::V1D input(INPUT_NODES, 0.0f);
        for (int i = 0; i < INPUT_NODES; ++i)
            input[i] = static_cast<float>(Clamp(s.v[i], -2.0, 2.0));
        return input;
    }

    cnn::V1D ActorForward(const State& s) {
        cnn::V1D probs = m_actor.predictVector(ToInput(s));
        if (probs.size() != ACTION_NODES)
            probs.assign(ACTION_NODES, 1.0f / ACTION_NODES);
        return probs;
    }

    double ForwardCritic(const State& s) {
        cnn::V1D value = m_critic.predictVector(ToInput(s));
        return value.empty() ? 0.0 : value[0];
    }

    static void NormalizeProbabilities(cnn::V1D& probs) {
        if (probs.size() != ACTION_NODES)
            probs.assign(ACTION_NODES, 1.0f / ACTION_NODES);

        float sum = 0.0f;
        for (int i = 0; i < ACTION_NODES; ++i) {
            if (!std::isfinite(probs[i]) || probs[i] < 0.0f)
                probs[i] = 0.0f;
            sum += probs[i];
        }

        if (sum <= 0.0f) {
            probs.assign(ACTION_NODES, 1.0f / ACTION_NODES);
            return;
        }

        for (int i = 0; i < ACTION_NODES; ++i)
            probs[i] /= sum;
    }

    static void NormalizeAdvantages(std::vector<double>& advantages) {
        if (advantages.empty())
            return;

        double mean = std::accumulate(advantages.begin(), advantages.end(), 0.0) /
            static_cast<double>(advantages.size());
        double var = 0.0;
        for (size_t i = 0; i < advantages.size(); ++i) {
            const double d = advantages[i] - mean;
            var += d * d;
        }
        const double stddev = std::sqrt(var / static_cast<double>(advantages.size()) + EPS);
        for (size_t i = 0; i < advantages.size(); ++i)
            advantages[i] = (advantages[i] - mean) / stddev;
    }

    void ClearBuffer() {
        m_states.clear();
        m_nextStates.clear();
        m_actions.clear();
        m_rewards.clear();
        m_old_probs.clear();
        m_dones.clear();
    }

    static double Clamp(double value, double low, double high) {
        if (value < low) return low;
        if (value > high) return high;
        return value;
    }

    static bool PointInRect(double x, double y, const ObstacleRect& r) {
        return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
    }

    static double DistanceToRect(double x, double y, const ObstacleRect& r) {
        const double dx = std::max(std::max(r.left - x, 0.0), x - r.right);
        const double dy = std::max(std::max(r.top - y, 0.0), y - r.bottom);
        if (dx <= 0.0 && dy <= 0.0)
            return 0.0;
        return std::sqrt(dx * dx + dy * dy);
    }

    static bool DirectPathBlocked(double x1, double y1, double x2, double y2,
        const std::vector<ObstacleRect>& obstacles) {
        const int samples = 24;
        for (size_t i = 0; i < obstacles.size(); ++i) {
            for (int s = 0; s <= samples; ++s) {
                const double t = static_cast<double>(s) / samples;
                const double x = x1 + (x2 - x1) * t;
                const double y = y1 + (y2 - y1) * t;
                if (PointInRect(x, y, obstacles[i]))
                    return true;
            }
        }
        return false;
    }

    static void ComputeRayDistances(double x, double y, double w, double h,
        const std::vector<ObstacleRect>& obstacles,
        double& up, double& down, double& left, double& right) {
        up = y;
        down = h - y;
        left = x;
        right = w - x;

        for (size_t i = 0; i < obstacles.size(); ++i) {
            const ObstacleRect& r = obstacles[i];
            if (x >= r.left && x <= r.right) {
                if (r.bottom <= y)
                    up = std::min(up, y - r.bottom);
                if (r.top >= y)
                    down = std::min(down, r.top - y);
            }
            if (y >= r.top && y <= r.bottom) {
                if (r.right <= x)
                    left = std::min(left, x - r.right);
                if (r.left >= x)
                    right = std::min(right, r.left - x);
            }
        }
    }

    template <typename T>
    static void Write(std::ostream& out, const T& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    template <typename T>
    static bool Read(std::istream& in, T& value) {
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        return in.good();
    }
};
