#include "sampling085.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

// Run with no executables on PATH. This client uses only the public C header
// and the shared library, including for conditional and distinct large draws.
static bool exercise(int n) {
    const int m = n + 5;
    std::unique_ptr<s85_sampler, decltype(&s85_destroy)> handle(s85_create(n, 137), s85_destroy);
    std::vector<float> p(m);
    std::vector<int32_t> order(m), actions(n);
    std::vector<double> weights(n), posterior(n);
    for (int i = 0; i < m; ++i) {
        p[i] = float(1 + i % 11);
        order[i] = m - 1 - i;
    }
    if (!handle || s85_prepare_ranked(handle.get(), p.data(), m, order.data()))
        return false;
    for (auto mode : {S85_C, S85_D, S85_C_DISTINCT, S85_D_DISTINCT}) {
        const int anchor = m / 3;
        const bool distinct = mode == S85_C_DISTINCT || mode == S85_D_DISTINCT;
        const bool d = mode == S85_D || mode == S85_D_DISTINCT;
        for (int forced = 0; forced <= int(d); ++forced) {
            int status;
            if (forced) {
                auto draw = distinct ? s85_draw_given_first_distinct : s85_draw_given_first;
                status = draw(handle.get(), anchor, actions.data(), weights.data());
            } else {
                status = s85_draw(handle.get(), mode, actions.data(), weights.data());
            }
            if (status || (forced && actions.front() != anchor))
                return false;
            double probability;
            if (s85_query(handle.get(), mode, actions.data(), &probability, posterior.data()) ||
                !(probability >= 0 && probability <= 1))
                return false;
            std::vector<bool> seen(m);
            double total = 0;
            for (int i = 0; i < n; ++i) {
                const int a = actions[i];
                if (a < 0 || a >= m || (distinct && seen[a]) || !(weights[i] >= 0) ||
                    std::abs(weights[i] - posterior[i]) > 1e-11)
                    return false;
                seen[a] = true;
                total += weights[i];
            }
            if (!(std::abs(total - 1) < 1e-10))
                return false;
        }
    }
    return s85_prepare(handle.get(), p.data(), 1) == 0 &&
           s85_draw(handle.get(), S85_D_DISTINCT, actions.data(), weights.data()) ==
               S85_INSUFFICIENT_SUPPORT;
}

int main() {
    for (int n : {2, 21, 82, 83, 139, 658, 659, 1329, 100000}) {
        if (!exercise(n)) {
            std::fprintf(stderr, "Standalone sampler failed for %d slots\n", n);
            return 1;
        }
    }
    std::puts("Standalone C API passed for every strategy family");
}
