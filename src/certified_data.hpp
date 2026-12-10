#pragma once
#include "certified_numeric.hpp"
#include <cstring>

extern "C" {
extern const unsigned char s85_finite_data[], s85_finite_end[], s85_grid_data[], s85_grid_end[];
}
namespace sampling085::certified {
class Record {
    const unsigned char *p, *end;
    static uint32_t u32(const unsigned char *s) {
        return uint32_t(s[0]) | uint32_t(s[1]) << 8 | uint32_t(s[2]) << 16 | uint32_t(s[3]) << 24;
    }
    Record(const unsigned char *a, const unsigned char *b) : p(a), end(b) {}

public:
    static Record lookup(int key, bool grid = false) {
        const auto *data = grid ? s85_grid_data : s85_finite_data,
                   *last = grid ? s85_grid_end : s85_finite_end;
        if (std::memcmp(data, "S85PACK1", 8))
            throw std::runtime_error("invalid coefficients");
        const size_t count = u32(data + 8);
        size_t lo = 0, hi = count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (u32(data + 12 + 8 * mid) < uint32_t(key))
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == count || (!grid && u32(data + 12 + 8 * lo) != uint32_t(key)))
            throw std::runtime_error("missing certified budget");
        return Record(data + u32(data + 16 + 8 * lo),
                      lo + 1 == count ? last : data + u32(data + 24 + 8 * lo));
    }
    template <class U = uint64_t> U number() {
        U result = 0;
        for (unsigned shift = 0; p < end && shift < std::numeric_limits<U>::digits; shift += 7) {
            unsigned x = *p++;
            result |= U(x & 127) << shift;
            if (x < 128)
                return result;
        }
        throw std::runtime_error("invalid coefficient integer");
    }
    int64_t signed64() {
        const uint64_t v = number();
        return (v & 1) ? -1 - int64_t(v >> 1) : int64_t(v >> 1);
    }
    __int128_t signed128() {
        const U128 v = number<U128>();
        return (v & 1) ? -1 - __int128_t(v >> 1) : __int128_t(v >> 1);
    }
};

struct Masses {
    std::vector<uint64_t> small;
    std::vector<Big> wide;
    bool precise = false;
    explicit Masses(const float *p, const std::vector<int> &ids) {
        int low = 255, high = 0;
        for (int a : ids) {
            uint32_t bits;
            std::memcpy(&bits, p + a, 4);
            int exponent = std::max(1, int(bits >> 23));
            low = std::min(low, exponent);
            high = std::max(high, exponent);
        }
        const int count_bits = 32 - __builtin_clz(unsigned(ids.size()));
        const bool fits = 24 + high - low + count_bits <= 64;
        double total = 0, minimum = std::numeric_limits<double>::max();
        if (fits)
            small.push_back(0);
        else
            wide.emplace_back(0);
        for (int a : ids) {
            uint32_t bits;
            std::memcpy(&bits, p + a, 4);
            int exponent = bits >> 23;
            const uint32_t sig = (bits & 0x7fffff) | (exponent ? 0x800000 : 0);
            const int shift = std::max(1, exponent) - low;
            if (fits)
                small.push_back(small.back() + (uint64_t(sig) << shift));
            else
                wide.push_back(wide.back() + (Big(sig) << shift));
            total += p[a];
            minimum = std::min(minimum, double(p[a]));
        }
        precise = minimum / total < 0x1p-50;
    }
    int choose(Random &rng) const {
        if (!small.empty())
            return int(std::upper_bound(small.begin(), small.end(), rng.below(small.back())) -
                       small.begin()) -
                   1;
        const Big x = random_below(wide.back(), rng);
        return int(std::upper_bound(wide.begin(), wide.end(), x) - wide.begin()) - 1;
    }
};
template <class R> struct CDF {
    std::vector<R> edge;
    CDF(const Masses &p, bool reverse) {
        auto fill = [&](const auto &cuts) {
            edge.reserve(cuts.size());
            if (reverse)
                for (auto it = cuts.rbegin(); it != cuts.rend(); ++it)
                    edge.push_back(R::ratio(cuts.back() - *it, cuts.back()));
            else
                for (const auto &x : cuts)
                    edge.push_back(R::ratio(x, cuts.back()));
        };
        if (!p.small.empty())
            fill(p.small);
        else
            fill(p.wide);
    }
    int label(const R &x) const {
        return std::min(int(edge.size()) - 2,
                        int(std::upper_bound(edge.begin(), edge.end(), x) - edge.begin()) - 1);
    }
};
} // namespace sampling085::certified
