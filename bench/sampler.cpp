// Single-threaded C ABI benchmark. A second library enables interleaved A/B runs.
#include "sampling085.h"
#include "random.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using sampling085::Random;
static constexpr int policies = 1024;

struct Library {
    const char *name;
    void *handle;
    template <typename T> T symbol(const char *s) {
        auto p = dlsym(handle, s);
        if (!p)
            throw std::runtime_error(s);
        return reinterpret_cast<T>(p);
    }
    decltype(&s85_create) create;
    decltype(&s85_destroy) destroy;
    decltype(&s85_prepare) prepare;
    decltype(&s85_draw) draw;
    decltype(&s85_step) step;
    decltype(&s85_bound) bound;
    Library(const char *label, const char *path) : name(label), handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle)
            throw std::runtime_error(dlerror());
        create = symbol<decltype(create)>("s85_create");
        destroy = symbol<decltype(destroy)>("s85_destroy");
        prepare = symbol<decltype(prepare)>("s85_prepare");
        draw = symbol<decltype(draw)>("s85_draw");
        step = symbol<decltype(step)>("s85_step");
        bound = symbol<decltype(bound)>("s85_bound");
    }
};

static std::vector<float> make_policies(int m) {
    Random rng{20261209};
    std::vector<float> result(size_t(m)*policies);
    for (int s = 0; s < policies; ++s) {
        double total = 0;
        float *p = result.data() + size_t(s)*m;
        for (int j = 0; j < m; ++j) {
            const double z = std::sqrt(-2*std::log(rng.unit())) * std::cos(6.283185307179586*rng.unit());
            total += (p[j] = float(std::exp(z)));
        }
        for (int j = 0; j < m; ++j)
            p[j] = float(p[j]/total);
    }
    return result;
}

static double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    double x = (v.size()-1)*q;
    size_t i = size_t(x);
    return v[i] + (x-i)*(v[size_t(std::ceil(x))]-v[i]);
}

static void report(const Library &lib, int n, int m, const char *repeats, const char *op,
                   int steps, const std::vector<double> &times) {
    std::printf("%d,%d,%s,%s,%s,%d,%zu,%.6f,%.6f,%.6f,%.10g\n", m,n,lib.name,repeats,op,
                steps,times.size(),quantile(times,.5),quantile(times,.25),quantile(times,.75),
                lib.bound(n,S85_C));
}

int main(int argc, char **argv) {
    try {
        const char *current = nullptr, *baseline = nullptr;
        int m = 100, steps = 5000, rounds = 11;
        for (int i = 1; i < argc; ++i) {
            std::string flag(argv[i]);
            if (i+1 == argc)
                throw std::runtime_error("missing flag value");
            const char *v = argv[++i];
            if (flag == "--library") current = v;
            else if (flag == "--baseline") baseline = v;
            else if (flag == "--actions") m = std::stoi(v);
            else if (flag == "--steps") steps = std::stoi(v);
            else if (flag == "--rounds") rounds = std::stoi(v);
            else throw std::runtime_error("unknown flag " + flag);
        }
        if (!current || m < 16 || steps < 1 || rounds < 1)
            throw std::runtime_error("supply --library PATH, actions >= 16 and positive steps/rounds");
        std::vector<Library> libs;
        libs.emplace_back("current",current);
        if (baseline) libs.emplace_back("baseline",baseline);
        const auto inputs = make_policies(m);
        double checksum = 0;
        std::puts("actions,n,library,allow_repeats,operation,steps,rounds,median_us,p25_us,p75_us,C_bound");
        for (int n = 9; n <= 16; ++n) {
            std::vector<int32_t> a(n);
            std::vector<double> w(n);
            for (size_t b = 0; b < libs.size(); ++b) {
                auto &lib = libs[(b+n)%libs.size()];
                auto start = Clock::now();
                auto *s = lib.create(n, 17);
                double cold = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                if (!s) throw std::runtime_error("create failed");
                lib.destroy(s);
                report(lib,n,m,"","first_create",1,{cold});
            }
            // Rotate the starting case and run each round on identical inputs/seeds.
            int cases = int(libs.size())*4;
            std::vector<std::vector<double>> times(cases);
            for (int r = 0; r < rounds; ++r) {
                const int offset = (r*137 + n*83) % policies;
                for (int k = 0; k < cases; ++k) {
                    int i = (r + k) % cases;
                    auto &lib = libs[i%libs.size()];
                    int task = i/int(libs.size());
                    bool fused = task%2;
                    auto mode = task/2 ? S85_C_DISTINCT : S85_C;
                    auto *s = lib.create(n, 3917+r);
                    if (!s || lib.prepare(s, inputs.data()+size_t(offset)*m, m))
                        throw std::runtime_error("prepare failed");
                    auto run = [&](int count) {
                        for (int j = 0; j < count; ++j) {
                            auto *p = inputs.data()+size_t((offset+j)%policies)*m;
                            int status = fused ? lib.step(s,p,m,mode,a.data(),w.data())
                                               : lib.draw(s,mode,a.data(),w.data());
                            if (status) throw std::runtime_error("sampling failed");
                            checksum += a[0] + w[0];
                        }
                    };
                    run(128);
                    auto start = Clock::now();
                    run(steps);
                    times[i].push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/steps);
                    lib.destroy(s);
                }
            }
            for (int i = 0; i < cases; ++i) {
                int task = i/int(libs.size());
                report(libs[i%libs.size()],n,m,task/2 ? "false" : "true",
                       task%2 ? "step" : "draw",steps,times[i]);
            }
            std::fflush(stdout);
        }
        std::fprintf(stderr,"checksum %.9g\n",checksum);
        for (auto &lib : libs) dlclose(lib.handle);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"%s\n",e.what());
        return EXIT_FAILURE;
    }
}
