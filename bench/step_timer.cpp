#include "sampling085.h"
#include <chrono>

// Time the whole loop in C++ using callers' existing policy and output buffers.
// The Python benchmark supplies the same policy bank to all three measurements.
// Accept the function pointer explicitly because both loaded releases have
// the same library name. Each sampler handle must go to its own release.
extern "C" double s85_time_steps(decltype(&s85_step) step, s85_sampler *s, const float *const *policies,
                                 int policy_count, int actions, s85_mode mode, int start, int calls,
                                 int32_t *ids, double *weights) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    for (int i = 0; i < calls; ++i) {
        if (step(s, policies[(start + i) % policy_count], actions, mode, ids, weights))
            return -1;
    }
    return std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / calls;
}
