// Integer coordinates for ranked float32 policies with very small interior intervals.
#pragma once
#include "random.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sampling085 {
// A float32 mass in units of 2^-149 needs at most 277 bits. At most INT_MAX
// terms and a grid denominator of at most 2^120 give a product below 2^428.
struct RankInt {
    static constexpr int words = 7;
    std::array<uint64_t, words> limb{};

    static RankInt mass(float p) {
        uint32_t bits;
        std::memcpy(&bits, &p, sizeof(bits));
        const unsigned exp = bits >> 23, shift = exp ? exp - 1 : 0;
        const uint64_t significand = exp ? (bits & 0x7fffffU) | 0x800000U : bits;
        RankInt a;
        a.limb[shift / 64] = significand << (shift % 64);
        if (shift % 64)
            a.limb[shift / 64 + 1] = significand >> (64 - shift % 64);
        return a;
    }
    friend bool operator<(const RankInt &a, const RankInt &b) {
        for (int i = words - 1; i >= 0; --i)
            if (a.limb[i] != b.limb[i])
                return a.limb[i] < b.limb[i];
        return false;
    }
    friend RankInt operator+(const RankInt &a, const RankInt &b) {
        RankInt out;
        uint64_t carry = 0;
        for (int i = 0; i < words; ++i) {
            const __uint128_t t = __uint128_t(a.limb[i]) + b.limb[i] + carry;
            out.limb[i] = uint64_t(t);
            carry = uint64_t(t >> 64);
        }
        assert(carry == 0);
        return out;
    }
    friend RankInt operator-(const RankInt &a, const RankInt &b) {
        RankInt out;
        uint64_t borrow = 0;
        for (int i = 0; i < words; ++i) {
            const __uint128_t sub = __uint128_t(b.limb[i]) + borrow;
            borrow = a.limb[i] < sub;
            out.limb[i] = a.limb[i] - uint64_t(sub);
        }
        assert(borrow == 0);
        return out;
    }
    RankInt times(__uint128_t factor) const {
        RankInt out;
        for (int part = 0; part < 2; ++part) {
            const uint64_t f = uint64_t(factor >> (part * 64));
            if (!f)
                continue;
            uint64_t carry = 0;
            for (int i = part; i < words; ++i) {
                const __uint128_t v = __uint128_t(limb[i - part]) * f + out.limb[i] + carry;
                out.limb[i] = uint64_t(v);
                carry = uint64_t(v >> 64);
            }
            assert(!carry);
        }
        return out;
    }
    double value() const {
        double result = 0;
        for (int i = words - 1; i >= 0; --i)
            result = std::ldexp(result, 64) + double(limb[i]);
        return result;
    }
    static RankInt between(Random &rng, const RankInt &lo, const RankInt &hi) {
        const RankInt limit = hi - lo;
        int top = words - 1;
        while (top && !limit.limb[top])
            --top;
        assert(limit.limb[top]);
        const uint64_t mask = UINT64_MAX >> __builtin_clzll(limit.limb[top]);
        RankInt x;
        do {
            x.limb[top] = rng.word() & mask;
            for (int i = 0; i < top; ++i)
                x.limb[i] = rng.word();
        } while (!(x < limit));
        return lo + x;
    }
};

struct RankLattice {
    using Grid = std::vector<RankInt>;
    Grid ends;                   // begins at zero, in tail order
    std::vector<int> rank_by_id; // -1 for zero mass
    std::vector<Grid> grids;     // one grid per table component or Fisher construction
    RankInt total_mass;
    template <class LabelAt>
    void prepare(const float *p, int m, int positive, LabelAt label_at, __uint128_t denominator) {
        ends.resize(size_t(positive) + 1);
        rank_by_id.assign(m, -1);
        total_mass = {};
        for (int k = 0; k < positive; ++k) {
            const int label = label_at(k);
            rank_by_id[label] = k;
            total_mass = total_mass + RankInt::mass(p[label]);
            ends[k + 1] = total_mass.times(denominator);
        }
    }
    template <class KnotAt> void set_grid(size_t which, size_t count, KnotAt numerator) {
        auto &grid = grids[which];
        grid.resize(count);
        for (size_t j = 0; j < count; ++j)
            grid[j] = total_mass.times(numerator(j));
    }
    int rank(const RankInt &x) const {
        return int(std::upper_bound(ends.begin() + 1, ends.end(), x) - ends.begin()) - 1;
    }
    RankInt position(Random &rng, int forced) const {
        if (forced < 0)
            return RankInt::between(rng, ends.front(), ends.back());
        const int k = rank_by_id[forced];
        return RankInt::between(rng, ends[k], ends[k + 1]);
    }
    double probability(int label) const {
        const int k = rank_by_id[label];
        return (ends[k + 1] - ends[k]).value() / ends.back().value();
    }
    double overlap(size_t which, int j, int label) const {
        const auto &g = grids[which];
        const int k = rank_by_id[label];
        const auto &lo = std::max(g[j], ends[k]), &hi = std::min(g[j + 1], ends[k + 1]);
        return lo < hi ? (hi - lo).value() / (g[j + 1] - g[j]).value() : 0;
    }
};
} // namespace sampling085
