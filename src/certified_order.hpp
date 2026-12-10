#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sampling085::certified {
inline constexpr auto factorials = [] {
    std::array<uint64_t, 21> f{};
    f[0] = 1;
    for (int i = 1; i <= 20; ++i)
        f[i] = i * f[i - 1];
    return f;
}();
inline int bit_length(uint64_t x) {
    return x ? 64 - __builtin_clzll(x) : 0;
}
inline int marker(int rank, int first) {
    for (int r = 0;; ++r)
        if (r != rank && r != first)
            return r;
}
inline std::pair<int, int> marker_positions(int size, int code) {
    return code < size - 3 ? std::make_pair(0, code + 2) : std::make_pair(1, code - size + 6);
}

// Distinct tuples carry the layout and original multiplicities in their
// permutation. A group of up to 20 labels stores floor(log2(group!)) bits.
class TupleOrder {
    int n, codes, bits;
    static std::vector<int> fill(const std::vector<int> &t, int size) {
        std::vector<int> used = t, pool;
        used.erase(std::unique(used.begin(), used.end()), used.end());
        int missing = size - int(used.size()), r = 0;
        size_t j = 0;
        pool.reserve(size);
        while (missing) {
            if (j < used.size() && used[j] == r)
                ++j;
            else
                --missing;
            pool.push_back(r++);
        }
        pool.insert(pool.end(), used.begin() + j, used.end());
        return pool;
    }
    template <class Visit> static bool chunks(int size, Visit visit) {
        const int count = (size + 19LL) / 20, base = size / count, extra = size % count;
        int start = 0;
        for (int j = 0; j < count; ++j) {
            int length = base + (j < extra);
            if (!visit(start, length, bit_length(factorials[length]) - 1))
                return false;
            start += length;
        }
        return true;
    }
    std::vector<int> distinct(const std::vector<int> &t, int code, int first) const {
        auto pool = fill(t, n);
        std::vector<uint8_t> stream;
        for (int j = 0; j < bits; ++j)
            stream.push_back((code >> j) & 1);
        size_t k = 0;
        for (int r : pool) {
            while (k < t.size() && t[k] == r) {
                stream.push_back(1);
                ++k;
            }
            stream.push_back(0);
        }
        std::vector<int> out;
        out.reserve(n);
        if (first >= 0) {
            auto it = std::lower_bound(pool.begin(), pool.end(), first);
            if (it == pool.end() || *it != first)
                throw std::runtime_error("missing distinct anchor");
            pool.erase(it);
            out.push_back(first);
        }
        size_t pos = 0;
        chunks(int(pool.size()), [&](int offset, int length, int width) {
            uint64_t number = 0;
            for (int h = 0; h < width && pos + h < stream.size(); ++h)
                number |= uint64_t(stream[pos + h]) << h;
            pos += width;
            int *group = pool.data() + offset;
            for (int s = length; s > 0; --s) {
                const auto digit = number / factorials[s - 1];
                number %= factorials[s - 1];
                out.push_back(group[digit]);
                std::move(group + digit + 1, group + s, group + digit);
            }
            return true;
        });
        if (pos < stream.size())
            throw std::runtime_error("insufficient tuple capacity");
        return out;
    }
    bool read_distinct(const std::vector<int> &a, int first, std::vector<int> &t, int &code) const {
        auto pool = a;
        std::sort(pool.begin(), pool.end());
        if (std::adjacent_find(pool.begin(), pool.end()) != pool.end())
            return false;
        auto free = pool;
        if (first >= 0)
            free.erase(std::lower_bound(free.begin(), free.end(), first));
        std::vector<uint8_t> stream;
        if (!chunks(int(free.size()), [&](int offset, int length, int width) {
                auto *group = free.data() + offset;
                uint64_t number = 0;
                for (int s = length; s > 0; --s) {
                    const int want = a[(first >= 0) + offset + length - s];
                    auto *it = std::find(group, group + s, want);
                    if (it == group + s)
                        return false;
                    number += uint64_t(it - group) * factorials[s - 1];
                    std::move(it + 1, group + s, it);
                }
                if (number >= (UINT64_C(1) << width))
                    return false;
                for (int j = 0; j < width; ++j)
                    stream.push_back((number >> j) & 1);
                return true;
            }))
            return false;
        size_t pos = bits;
        code = 0;
        for (int j = 0; j < bits; ++j)
            code |= int(stream[j]) << j;
        if (code >= codes)
            return false;
        for (int r : pool) {
            while (pos < stream.size() && stream[pos]) {
                if (t.size() >= size_t(n))
                    return false;
                t.push_back(r);
                ++pos;
            }
            if (pos++ >= stream.size())
                return false;
        }
        return t.size() == size_t(n) &&
               std::find(stream.begin() + pos, stream.end(), 1) == stream.end() &&
               (first < 0 || std::binary_search(t.begin(), t.end(), first)) && fill(t, n) == pool;
    }

public:
    TupleOrder(int size, int layouts) : n(size), codes(layouts), bits(bit_length(layouts - 1)) {}
    std::vector<int> encode(const std::vector<int> &t, int code, int first, bool unique) const {
        if (unique)
            return distinct(t, code, first);
        auto out = t;
        if (first >= 0) {
            auto it = std::lower_bound(out.begin(), out.end(), first);
            if (it == out.end() || *it != first)
                throw std::runtime_error("missing anchor");
            std::rotate(out.begin(), it, it + 1);
        }
        auto start = out.begin() + (first >= 0);
        if (codes > 1) {
            if (*start != out.back())
                std::rotate(start, out.end() - code, out.end());
            else {
                auto [l, r] = marker_positions(int(out.end() - start), code);
                const int mark = marker(*start, first);
                start[l] = start[r] = mark;
            }
        }
        return out;
    }
    bool decode(const std::vector<int> &a, int first, bool unique, std::vector<int> &t,
                int &code) const {
        t.clear();
        code = 0;
        if (unique)
            return read_distinct(a, first, t, code);
        const auto start = a.begin() + (first >= 0);
        t.assign(start, a.end());
        if (codes == 1) {
            if (!std::is_sorted(t.begin(), t.end()))
                return false;
        } else {
            int size = int(t.size()), drops = 0, at = 0, prev = t.back();
            for (int j = 0; j < size; ++j) {
                if (prev > t[j]) {
                    ++drops;
                    at = j;
                }
                prev = t[j];
            }
            if (drops == 1 && at < codes) {
                code = at;
                std::rotate(t.begin(), t.begin() + at, t.end());
            } else if (drops == 2) {
                // At most two exceptional entries, so the median of five equals the common rank.
                std::array<int, 5> head{};
                std::copy_n(t.begin(), 5, head.begin());
                std::sort(head.begin(), head.end());
                const int rank = head[2], mark = marker(rank, first);
                int loc[2], count = 0;
                for (int j = 0; j < size; ++j)
                    if (t[j] != rank) {
                        if (t[j] != mark || count == 2)
                            return false;
                        loc[count++] = j;
                    }
                if (count != 2)
                    return false;
                code = loc[0] == 0 ? loc[1] - 2 : size - 3 + loc[1] - 3;
                if (code < 0 || code >= codes ||
                    marker_positions(size, code) != std::make_pair(loc[0], loc[1]))
                    return false;
                std::fill(t.begin(), t.end(), rank);
            } else
                return false;
        }
        if (first >= 0)
            t.insert(std::lower_bound(t.begin(), t.end(), first), first);
        return true;
    }
};
} // namespace sampling085::certified
