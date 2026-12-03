#pragma once
#include <cmath>
#include <cstdint>
#include <limits>

namespace sampling085 {
struct Random {
    uint64_t state;
    uint64_t word() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t limit) {
        __uint128_t product = (__uint128_t)word() * limit;
        if ((uint64_t)product < limit) {
            const uint64_t threshold = -limit % limit;
            while ((uint64_t)product < threshold)
                product = (__uint128_t)word() * limit;
        }
        return (uint64_t)(product >> 64);
    }
    // Extend the mantissa in the left tail instead of allocating an atom at zero.
    double unit() {
        uint64_t x = word();
        int exponent = -64;
        while (x == 0) {
            x = word();
            exponent -= 64;
        }
        double value = (double)x;
        if (x < (UINT64_C(1) << 53))
            value += (double)(word() >> 11) * 0x1p-53;
        const double u = std::ldexp(value, exponent);
        return u < 1.0 ? u : std::nextafter(1.0, 0.0);
    }
    double between(double lo, double hi) {
        const double x = lo + (hi - lo) * unit();
        return x < hi ? x : std::nextafter(hi, lo);
    }
};
} // namespace sampling085
