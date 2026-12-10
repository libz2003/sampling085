#pragma once
#include "random.hpp"
#include "../third_party/wide-integer/uintwide_t.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sampling085::certified {
using math::wide_integer::uintwide_t;
using Big = uintwide_t<512, uint32_t>;
using DoubleBig = uintwide_t<1024, uint32_t>;
using U256 = uintwide_t<256, uint32_t>;
using U128 = __uint128_t;

inline Big big128(U128 x) {
    return (Big(uint64_t(x >> 64)) << 64) | uint64_t(x);
}

inline Big random_below(const Big &limit, Random &rng) {
    if (limit <= UINT64_MAX)
        return Big(rng.below(static_cast<uint64_t>(limit)));
    const unsigned bits = msb(limit - 1) + 1;
    Big x;
    do {
        x = 0;
        for (unsigned j = 0; j < bits; j += 64)
            x = (x << 64) | rng.word();
        x &= (Big(1) << bits) - 1;
    } while (!(x < limit));
    return x;
}

// Two doubles carry about 106 significant bits, including when subtracting nearby
// normalized action and cell endpoints. The residuals are computed with one rounding.
struct Quick {
    double hi = 0, lo = 0;
    Quick() = default;
    Quick(int x) : hi(x) {}
    explicit Quick(double x) : hi(x) {}
    static Quick pair(double a, double b) {
        Quick r;
        r.hi = a + b;
        const double from_b = r.hi - a;
        r.lo = (a - (r.hi - from_b)) + (b - from_b);
        return r;
    }
    static Quick integer(uint64_t x) {
        return Quick(double(x >> 32) * 0x1p32) + Quick(double(uint32_t(x)));
    }
    static Quick whole(const Big &x) {
        Quick v;
        for (int j = int(x.crepresentation().size()) - 1; j >= 0; --j) {
            v.hi *= 0x1p32;
            v.lo *= 0x1p32;
            v = v + Quick(double(x.crepresentation()[j]));
        }
        return v;
    }
    static Quick ratio(const Big &a, const Big &b) {
        return whole(a) / whole(b);
    }
    static Quick ratio(uint64_t a, uint64_t b) {
        return integer(a) / integer(b);
    }
    static Quick uniform(Random &rng) {
        // Add a midpoint to two 52-bit words. The low half stays exact in a
        // double, so the generated value lies strictly between zero and one.
        const double high = double(rng.word() >> 12) * 0x1p-52;
        const double low = (double(rng.word() >> 12) + 0.5) * 0x1p-104;
        return pair(high, low);
    }
    double value() const {
        return hi + lo;
    }
    friend bool operator<(Quick a, Quick b) {
        return a.hi == b.hi ? a.lo < b.lo : a.hi < b.hi;
    }
    friend Quick operator+(Quick a, Quick b) {
        const double s = a.hi + b.hi, v = s - a.hi;
        return pair(s, ((a.hi - (s - v)) + (b.hi - v)) + (a.lo + b.lo));
    }
    friend Quick operator-(Quick a, Quick b) {
        b.hi = -b.hi;
        b.lo = -b.lo;
        return a + b;
    }
    friend Quick operator*(Quick a, Quick b) {
        const double p = a.hi * b.hi;
        return pair(p, std::fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi));
    }
    friend Quick operator/(Quick a, Quick b) {
        const double q = a.hi / b.hi;
        const auto r = a - b * Quick(q);
        return pair(q, (r.hi + r.lo) / b.hi);
    }
    friend Quick root(Quick x) {
        if (x.hi <= 0)
            return Quick(0);
        const double y = std::sqrt(x.hi);
        return pair(y, (std::fma(-y, y, x.hi) + x.lo) / (2 * y));
    }
};

// Positive float32 policy masses can be 2^-308 of their sum. 448 fractional
// bits preserve those intervals, with headroom for the continuous inverse.
struct Precise {
    static constexpr unsigned bits = 448;
    Big raw{};
    Precise() = default;
    Precise(int x) : raw(Big(uint32_t(x)) << bits) {}
    static Precise from(Big x) {
        Precise v;
        v.raw = x;
        return v;
    }
    static Precise integer(uint64_t x) {
        return from(Big(x) << bits);
    }
    static Precise ratio(const Big &a, const Big &b) {
        return from(Big(((DoubleBig(a) << bits) + (DoubleBig(b) >> 1)) / DoubleBig(b)));
    }
    static Precise ratio(uint64_t a, uint64_t b) {
        return ratio(Big(a), Big(b));
    }
    static Precise uniform(Random &rng) {
        Big v;
        for (unsigned j = 0; j < bits / 64; ++j)
            v = (v << 64) | rng.word();
        return from(v);
    }
    double value() const {
        return std::ldexp(static_cast<double>(raw), -int(bits));
    }
    friend bool operator<(const Precise &a, const Precise &b) {
        return a.raw < b.raw;
    }
    friend Precise operator+(const Precise &a, const Precise &b) {
        return from(a.raw + b.raw);
    }
    friend Precise operator-(const Precise &a, const Precise &b) {
        return from(a.raw - b.raw);
    }
    friend Precise operator*(const Precise &a, const Precise &b) {
        return from(Big((DoubleBig(a.raw) * DoubleBig(b.raw) + (DoubleBig(1) << (bits - 1))) >> bits));
    }
    friend Precise operator/(const Precise &a, const Precise &b) {
        return ratio(a.raw, b.raw);
    }
    friend Precise root(const Precise &x) {
        return from(Big(sqrt(DoubleBig(x.raw) << bits)));
    }
};

template <class R> R between(const R &lo, const R &hi, Random &rng) {
    R x = lo + (hi - lo) * R::uniform(rng);
    if (lo < hi && !(x < hi))
        return lo + (hi - lo) * R::ratio(1, 2);
    return x;
}
template <class R> double portion(const R &lo, const R &hi, const R &a, const R &b) {
    if (!(lo < hi))
        return !(lo < a) && lo < b ? 1.0 : 0.0;
    const R &left = std::max(lo, a), &right = std::min(hi, b);
    if (!(left < right))
        return 0;
    if (!(lo < a) && !(b < hi))
        return 1;
    return (right - left).value() / (hi - lo).value();
}
inline constexpr double impossible = -std::numeric_limits<double>::infinity();
struct LogSum {
    double top = impossible, count = 0;
    void add(double x) {
        if (x == impossible)
            return;
        if (x > top) {
            count = 1 + count * std::exp(top - x);
            top = x;
        } else
            count += std::exp(x - top);
    }
    double log() const {
        return count ? top + std::log(count) : impossible;
    }
};
struct Evidence {
    double logp = impossible;
    std::vector<double> w;
};
} // namespace sampling085::certified
