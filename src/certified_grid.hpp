#pragma once
#include "certified_rows.hpp"
#include <array>

namespace sampling085::certified {
template <class R> struct DualSlot {
    // At uniform phase v the slot weight is left*(1-v) + right*v.
    // Position integrates that weight, so its inverse gives the phase for D.
    R lo, hi, left, right;
    R inverse(const R &x) const {
        if (!(lo < x))
            return R(0);
        if (!(x < hi))
            return R(1);
        const R width = hi - lo, u = (x - lo) / width;
        if (!(left < right) && !(right < left))
            return u;
        if (!(R(0) < left))
            return root(u);
        const R complement = (hi - x) / width;
        if (!(R(0) < right))
            return u / (R(1) + root(complement));
        const R sum = left + right, a = left / sum, b = right / sum;
        const R rad = a < b ? a * a + (b - a) * u : b * b + (a - b) * complement;
        return u / (a + root(rad));
    }
    R position(const R &v) const {
        static const R half = R::ratio(1, 2);
        const R t = v * half;
        return lo + v * (left * (R(1) - t) + right * t);
    }
};
inline uint64_t ceil_root_ratio(U128 a, U128 b) {
    uint64_t z = uint64_t((a - 1) / b);
    uint64_t s = uint64_t(std::sqrt(double(z)));
    while (U128(s + 1) * (s + 1) <= z)
        ++s;
    while (U128(s) * s > z)
        --s;
    return 1 + s;
}
template <class R> class Grids {
    static constexpr uint64_t ticks_unit = UINT64_C(1) << 36;
    int n, tail_slots = 0, table_key = 0, last_code = -1, pad = 0;
    std::vector<R> grid;
    std::vector<uint64_t> ticks, codes{0};
    std::vector<DualSlot<R>> slots;
    std::vector<size_t> ends;
    std::unique_ptr<Rows<R>> tail;
    static uint64_t fourth(uint64_t x) {
        return (x * x) * (x * x);
    }
    void stratum(const R &l, const R &r) {
        slots.push_back({l, r, r - l, r - l});
        ends.push_back(slots.size());
    }
    void square(const R &extent, int count, bool mirror) {
        R prev = mirror ? R(1) - extent : R(0);
        const uint64_t den = uint64_t(count) * count;
        for (int j = 1; j <= count; ++j) {
            uint64_t i = mirror ? count - j : j;
            R next = extent * R::ratio(i * i, den);
            if (mirror)
                next = R(1) - next;
            stratum(prev, next);
            prev = next;
        }
    }
    template <class Node> void group(int nodes, Node at) {
        static const R half = R::ratio(1, 2);
        R point = at(0), left(0), lo = point;
        for (int j = 0; j < nodes; ++j) {
            R next = j + 1 < nodes ? at(j + 1) : point;
            R right = next - point, hi = point + right * half;
            slots.push_back({lo, hi, left, right});
            lo = hi;
            left = right;
            point = next;
        }
        ends.push_back(slots.size());
    }
    void quartic() {
        std::vector<int> counts;
        int used = 0, b = 256;
        for (; b <= 288; b += 2) {
            const uint64_t q = 2 * fourth(b);
            const U128 n2 = uint64_t(n) * uint64_t(n);
            counts = {int(ceil_root_ratio(n2 * 20, 17 * (q - 1)))};
            for (int j = 1; j < b; ++j) {
                uint64_t a = fourth(j), z = fourth(j + 1);
                counts.push_back(
                    int(ceil_root_ratio(n2 * 5 * (z - a) * (z - a), U128(51) * a * (q - z))));
            }
            int64_t cost = 2 * (std::accumulate(counts.begin(), counts.end(), int64_t(0)) + b - 1);
            if (cost <= n) {
                used = int(cost);
                break;
            }
        }
        if (b > 288)
            throw std::runtime_error("quartic slot budget");
        const uint64_t den = 2 * fourth(b);
        const R extent = R::ratio(1, den);
        square(extent, counts[0], false);
        for (bool rev : {false, true})
            for (int step = 1; step < b; ++step) {
                const int j = rev ? b - step : step;
                uint64_t a = fourth(j), z = fourth(j + 1);
                if (rev) {
                    uint64_t tmp = a;
                    a = den - z;
                    z = den - tmp;
                }
                int k = counts[j] + (!rev && j == b - 1 ? n - used : 0);
                const R lo = R::ratio(a, den), hi = R::ratio(z, den), width = R::ratio(z - a, den);
                group(k + 1, [&](int i) { return i == k ? hi : lo + width * R::ratio(i, k); });
            }
        square(extent, counts[0], true);
    }
    void build(int code) {
        if (last_code == code)
            return;
        last_code = -1;
        pad = 0;
        slots.clear();
        ends.clear();
        slots.reserve(n);
        if (n >= 100000)
            quartic();
        else {
            std::vector<int> cuts;
            for (size_t i = 1; i < ticks.size(); ++i)
                if ((ticks[i] + codes[code]) / ticks_unit != (ticks[i - 1] + codes[code]) / ticks_unit)
                    cuts.push_back(int(i));
            const int spare = n - int(grid.size()) - int(cuts.size()) - 2 * tail_slots;
            if (spare < 0)
                throw std::runtime_error("phase grid slot budget");
            if (table_key)
                pad = spare;
            else
                square(grid[0], tail_slots + spare, false);
            cuts.push_back(int(ticks.size()));
            int start = 0;
            for (int end : cuts) {
                group(end - start + 1, [&](int j) { return grid[start + j]; });
                start = end;
            }
            if (!table_key)
                square(grid[0], tail_slots, true);
        }
        if (int(slots.size()) + pad + (tail ? 2 * tail_slots : 0) != n)
            throw std::runtime_error("inconsistent certified layout");
        last_code = code;
    }

public:
    explicit Grids(int budget) : n(budget) {
        if (n >= 100000)
            return;
        auto rec = Record::lookup(n, true);
        const int len = int(rec.number());
        tail_slots = int(rec.number());
        table_key = int(rec.number());
        grid.resize(len);
        ticks.resize(len - 1);
        std::array<__int128_t, 4> state{};
        const Big den = Big(1) << 80;
        for (int i = 0; i < (len + 1) / 2; ++i) {
            auto d = rec.signed128();
            for (int j = 3; j >= 0; --j)
                d = state[j] += d;
            grid[i] = R::ratio(big128(U128(d)), den);
            grid[len - i - 1] = R(1) - grid[i];
        }
        state = {};
        codes.clear();
        for (auto &v : ticks) {
            auto d = rec.signed128();
            for (int j = 2; j >= 0; --j)
                d = state[j] += d;
            v = uint64_t(d);
            codes.push_back((-v) & (ticks_unit - 1));
        }
        std::sort(codes.begin(), codes.end());
        codes.erase(std::unique(codes.begin(), codes.end()), codes.end());
        if (table_key) {
            tail = std::make_unique<Rows<R>>(2000 + tail_slots, std::vector<uint64_t>{1}, 1);
            tail->set_extent(grid[0]);
        }
    }
    int num_codes() const {
        return int(codes.size());
    }
    int choose(Random &rng) const {
        return int(std::upper_bound(codes.begin(), codes.end(), rng.below(ticks_unit)) - codes.begin()) -
               1;
    }
    void draw(int code, const CDF<R> &p, const CDF<R> &reverse, Random &rng, int first, const R &x,
              int *out) {
        build(code);
        const int m = tail ? tail_slots : 0, top = int(p.edge.size()) - 2;
        int *labels = out + pad;
        if (tail) {
            Selection left, right;
            if (first >= 0 && x < grid[0])
                left = tail->anchor(x, rng).second;
            if (first >= 0 && !(x < R(1) - grid[0]))
                right = tail->anchor(R(1) - x, rng).second;
            tail->draw(0, p, rng, labels, left, first);
            int *end = out + n - m;
            tail->draw(0, reverse, rng, end, right, top - first);
            std::reverse(end, end + m);
            for (int j = 0; j < m; ++j)
                end[j] = top - end[j];
        }
        size_t start = 0;
        for (size_t stop : ends) {
            R v = R::uniform(rng);
            size_t anchor = stop;
            if (first >= 0 && !(x < slots[start].lo) && x < slots[stop - 1].hi) {
                auto it =
                    std::upper_bound(slots.begin() + start, slots.begin() + stop, x,
                                     [](const R &value, const DualSlot<R> &s) { return value < s.hi; });
                anchor = size_t(it - slots.begin());
                v = it->inverse(x);
            }
            for (size_t j = start; j < stop; ++j)
                labels[m + j] = j == anchor ? first : p.label(slots[j].position(v));
            start = stop;
        }
        std::fill_n(out, pad, labels[0]);
    }
    Evidence evidence(int code, const int *t, const CDF<R> &p, const CDF<R> &reverse) {
        build(code);
        if (pad && !std::all_of(t, t + pad, [&](int r) { return r == t[pad]; }))
            return {};
        const uint64_t next = code + 1 < num_codes() ? codes[code + 1] : ticks_unit;
        Evidence result{std::log(double(next - codes[code]) / ticks_unit), std::vector<double>(n)};
        const int m = tail ? tail_slots : 0, top = int(p.edge.size()) - 2;
        if (tail) {
            std::vector<int> rr(m);
            for (int j = 0; j < m; ++j)
                rr[j] = top - t[n - 1 - j];
            auto left = tail->evidence(t + pad, p)[0], right = tail->evidence(rr.data(), reverse)[0];
            if (left.logp == impossible || right.logp == impossible)
                return {};
            result.logp += left.logp + right.logp;
            std::copy(left.w.begin(), left.w.end(), result.w.begin() + pad);
            std::copy(right.w.rbegin(), right.w.rend(), result.w.end() - m);
        }
        size_t start = 0;
        static const R half = R::ratio(1, 2);
        for (size_t stop : ends) {
            R lo(0), hi(1);
            for (size_t i = start; i < stop; ++i) {
                const auto &s = slots[i];
                const int a = t[pad + m + i];
                const auto &l = p.edge[a], &r = p.edge[a + 1];
                if (!(s.lo < r) || !(l < s.hi))
                    return {};
                if (s.lo < l)
                    lo = std::max(lo, s.inverse(l));
                if (r < s.hi)
                    hi = std::min(hi, s.inverse(r));
                if (!(lo < hi))
                    return {};
            }
            result.logp += std::log((hi - lo).value());
            const double mid = ((lo + hi) * half).value();
            // A forced subnormal action can place the phase closer to 1 than
            // a double ulp. Keep the complementary endpoint weight positive.
            const double complement = (((R(1) - lo) + (R(1) - hi)) * half).value();
            for (size_t i = start; i < stop; ++i)
                result.w[pad + m + i] =
                    slots[i].left.value() * complement + slots[i].right.value() * mid;
            start = stop;
        }
        if (pad)
            std::fill_n(result.w.begin(), pad + 1, result.w[pad] / (pad + 1));
        return result;
    }
};
} // namespace sampling085::certified
