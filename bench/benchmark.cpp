#include "sampling085.h"
#include "random.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(S85_ACCELERATE)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#elif defined(S85_OPENBLAS)
#include <cblas.h>
#endif

using sampling085::Random;
using Clock = std::chrono::steady_clock;
struct Layer {
    int in, out;
    std::vector<float> weight, bias;
    Layer(int a, int b, Random &rng) : in(a), out(b), weight(size_t(a) * b), bias(b) {
        const double scale = std::sqrt(6.0 / in);
        for (float &w : weight)
            w = float((2 * rng.unit() - 1) * scale);
        for (float &v : bias)
            v = float((rng.unit() - .5) * .02);
    }
    void run(const float *x, float *y, bool relu) const {
#if defined(S85_ACCELERATE) || defined(S85_OPENBLAS)
        cblas_sgemv(CblasRowMajor, CblasNoTrans, out, in, 1, weight.data(), in, x, 1, 0, y, 1);
#else
        for (int i = 0; i < out; ++i) {
            float sum = 0;
            for (int j = 0; j < in; ++j)
                sum += weight[size_t(i) * in + j] * x[j];
            y[i] = sum;
        }
#endif
        for (int i = 0; i < out; ++i) {
            float z = y[i] + bias[i];
            y[i] = relu ? std::max(z, 0.f) : z;
        }
    }
};
struct MLP {
    Layer l1, l2, l3;
    std::vector<float> h1, h2, p;
    MLP(int d, int h, int m, Random &rng)
        : l1(d, h, rng), l2(h, h, rng), l3(h, m, rng), h1(h), h2(h), p(m) {}
    void run(const float *x) {
        l1.run(x, h1.data(), true);
        l2.run(h1.data(), h2.data(), true);
        l3.run(h2.data(), p.data(), false);
        float peak = *std::max_element(p.begin(), p.end()), total = 0;
        for (float &v : p)
            total += (v = std::exp(v - peak));
        for (float &v : p)
            v /= total;
    }
};
enum Method { MLP_ONLY, ONE, IID, C, D, METHODS };
static double quantile(std::vector<double> x, double f) {
    std::sort(x.begin(), x.end());
    double t = (x.size() - 1) * f;
    return x[size_t(t)] + (t - size_t(t)) * (x[size_t(std::ceil(t))] - x[size_t(t)]);
}
struct Work {
    int input, hidden, m, steps, rounds;
    Random setup;
    MLP net;
    std::vector<float> observations;
    std::vector<double> cdf;
    double checksum = 0;
    Work(int d, int h, int actions, int iterations, int repeats, uint64_t seed)
        : input(d), hidden(h), m(actions), steps(iterations), rounds(repeats), setup{seed},
          net(d, h, actions, setup), observations(size_t(d) * 1024), cdf(actions) {
        for (float &v : observations)
            v = float((2 * setup.unit() - 1) * std::sqrt(3.0));
    }
    double measure(Method method, s85_sampler *s, int n, int count, int offset,
                   std::vector<int32_t> &actions, std::vector<double> &weights) {
        Random rng{uint64_t(732451 + offset)};
        double sum = 0;
        auto start = Clock::now();
        for (int step = 0; step < count; ++step) {
            auto state = size_t((step + offset) % 1024);
            net.run(observations.data() + state * input);
            if (method == MLP_ONLY)
                sum += net.p[state % net.p.size()];
            else if (method == ONE || method == IID) {
                double total = 0;
                for (int k = 0; k < m; ++k)
                    cdf[k] = (total += net.p[k]);
                int draws = method == ONE ? 1 : n;
                for (int j = 0; j < draws; ++j) {
                    auto it = std::upper_bound(cdf.begin(), cdf.end(), rng.between(0, total));
                    actions[j] = int32_t(it - cdf.begin());
                }
                sum += actions[(step % draws)];
            } else {
                if (s85_step(s, net.p.data(), m, method == C ? S85_C : S85_D, actions.data(),
                             weights.data()))
                    throw std::runtime_error("native draw failed");
                int j = step % n;
                sum += actions[j] + weights[j];
            }
        }
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / count;
        checksum += sum;
        return us;
    }
    void bench(int n) {
        std::unique_ptr<s85_sampler, decltype(&s85_destroy)> s(s85_create(n, 14711 + n),
                                                               s85_destroy);
        if (!s)
            throw std::runtime_error("could not create sampler");
        std::vector<int32_t> a(n);
        std::vector<double> w(n);
        std::array<std::vector<double>, METHODS> times;
        for (int j = 0; j < METHODS; ++j)
            measure(Method(j), s.get(), n, std::min(steps, 400), 0, a, w);
        for (int r = 0; r < rounds; ++r) {
            for (int j = 0; j < METHODS; ++j) {
                Method method = Method((j + r + n) % METHODS);
                times[method].push_back(measure(method, s.get(), n, steps, 67 * r, a, w));
            }
        }
        std::printf("%d,%d,%d,%d,%d,%d", n, input, hidden, m, steps, rounds);
        for (auto &batch : times)
            for (double f : {.5, .25, .75})
                std::printf(",%.4f", quantile(batch, f));
        std::puts("");
        std::fflush(stdout);
    }
};
int main(int argc, char **argv) {
    int input = 64, hidden = 128, m = 100, steps = 2400, rounds = 9;
    std::vector<int> sizes;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (i + 1 == argc)
                throw std::invalid_argument("flag requires value");
            int value = std::stoi(argv[++i]);
            if (value <= 0)
                throw std::invalid_argument("expected positive integer");
            if (key == "--input")
                input = value;
            else if (key == "--hidden")
                hidden = value;
            else if (key == "--actions")
                m = value;
            else if (key == "--steps")
                steps = value;
            else if (key == "--rounds")
                rounds = value;
            else if (key == "--n")
                sizes.push_back(value);
            else
                throw std::invalid_argument("unknown argument");
        }
        if (sizes.empty())
            sizes = {2, 3, 4, 5, 6, 7, 8};
        Work work(input, hidden, m, steps, rounds, 863071);
        std::cout << "n,input,hidden,actions,steps,rounds";
        for (auto method : {"mlp", "one", "iid", "c", "d"})
            for (auto stat : {"median", "p25", "p75"})
                std::cout << "," << method << "_" << stat << "_us";
        std::cout << "\n";
        for (int n : sizes)
            work.bench(n);
        std::cerr << "checksum " << work.checksum << "\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
