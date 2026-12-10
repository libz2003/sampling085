#include "sampling085.h"
#include "random.hpp"
#include "certified_sampler.hpp"
#include "rank_lattice.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <vector>

namespace {
using sampling085::Random;
using sampling085::RankInt;
using sampling085::RankLattice;
using Wide = __uint128_t;
constexpr int NMAX = 20;
constexpr int DIRECT_SCAN_LIMIT = 8;
constexpr uint64_t MIX = 1000000000ULL, ROW = 10000000000000ULL, WEIGHT = 10000000000ULL;
struct RawRow {
    uint64_t mass;
    uint16_t cell[NMAX];
    uint64_t weight[NMAX];
};
struct RawComponent {
    int n, k;
    uint32_t mix;
    const RawRow *rows;
    size_t count;
};
#include "small_tables.inc"
static_assert(sizeof(bounds) / sizeof(*bounds) == NMAX + 1, "table budget mismatch");
static_assert(NMAX < 32, "slot masks must fit in a uint32_t");

struct Interval {
    double lo, hi;
};
struct Policy {
    // Positive IEEE float bit patterns sort numerically. The low word encodes
    // the reverse-label tie break used in the tail coordinate.
    std::vector<uint64_t> sorted, scratch;
    static int32_t id(uint64_t key) {
        return int32_t(~uint32_t(key));
    }
    void sort_masses() {
        if (sorted.size() < 64) {
            std::sort(sorted.begin(), sorted.end());
            return;
        }
        std::array<std::array<int, 256>, 4> offsets{};
        const uint32_t first = uint32_t(sorted.front() >> 32);
        uint32_t varying = 0;
        for (auto key : sorted) {
            const uint32_t bits = uint32_t(key >> 32);
            varying |= bits ^ first;
            for (int b = 0; b < 4; ++b)
                ++offsets[b][(bits >> (8 * b)) & 255];
        }
        scratch.resize(sorted.size());
        for (int b = 0; b < 4; ++b) {
            if (((varying >> (8 * b)) & 255) == 0)
                continue;
            int next = 0;
            for (int &v : offsets[b]) {
                int len = v;
                v = next;
                next += len;
            }
            for (auto key : sorted)
                scratch[offsets[b][(key >> (32 + 8 * b)) & 255]++] = key;
            sorted.swap(scratch);
        }
    }
    std::vector<double> ends;
    std::vector<Interval> by_id;
    bool ready = false;
    bool needs_lattice = false;
    std::vector<uint8_t> seen;
    bool prepare(const float *p, int m, const int32_t *order) {
        ready = false;
        if (!p || m <= 0)
            return false;
        sorted.clear();
        sorted.reserve(m);
        by_id.assign(m, {0, 0});
        if (order)
            seen.assign(m, 0);
        for (int k = m - 1; k >= 0; --k) {
            const int i = order ? order[k] : k;
            if (order) {
                if (i < 0 || i >= m || seen[i])
                    return false;
                seen[i] = 1;
            }
            if (!std::isfinite(p[i]) || p[i] < 0)
                return false;
            if (p[i] > 0) {
                uint32_t bits;
                static_assert(sizeof(float) == sizeof(bits) &&
                                  std::numeric_limits<float>::is_iec559,
                              "IEEE 754 float32 input required");
                std::memcpy(&bits, p + i, sizeof(bits));
                sorted.push_back((uint64_t(bits) << 32) | ~uint32_t(i));
            }
        }
        if (sorted.empty())
            return false;
        // Work in the tail coordinate 1-x. Summing small masses first retains
        // positive float32 tails even when 1-p would round to one.
        if (!order)
            sort_masses();
        needs_lattice = false;
        ends.resize(sorted.size());
        double total = 0;
        for (size_t i = 0; i < sorted.size(); ++i)
            ends[i] = (total += p[id(sorted[i])]);
        double lo = 0;
        for (size_t i = 0; i < sorted.size(); ++i) {
            ends[i] /= total;
            const int label = id(sorted[i]);
            by_id[label] = {lo, ends[i]};
            // A supplied rank may place a tiny positive mass between large ones.
            // Switch before double rounding materially changes that interval.
            if (order && !needs_lattice) {
                const double width = p[label] / total;
                needs_lattice =
                    width < 0x1p-25 * lo || std::abs((ends[i] - lo) - width) > 1e-12 * width;
            }
            lo = ends[i];
        }
        return ready = true;
    }
    int32_t label(double x) const {
        auto it = std::upper_bound(ends.begin(), ends.end(), x);
        return id(sorted[it - ends.begin()]);
    }
};
struct Span {
    int lo, hi;
    double left, right;
    double at(int cell) const {
        if (cell < lo || cell > hi)
            return 0;
        return cell == lo ? left : cell == hi ? right : 1;
    }
};
template <class T> static int cell_at(const std::vector<T> &edges, const T &x) {
    return int(std::upper_bound(edges.begin() + 1, edges.end(), x) - edges.begin()) - 1;
}
static double magnitude(double x) {
    return x;
}
static double magnitude(const RankInt &x) {
    return x.value();
}
template <class T> static Span span(const std::vector<T> &edges, const T &left, const T &right) {
    const int lo = cell_at(edges, left);
    const int hi = int(std::lower_bound(edges.begin() + 1, edges.end(), right) - edges.begin()) - 1;
    const double width = magnitude(edges[lo + 1] - edges[lo]);
    if (lo == hi)
        return {lo, hi, magnitude(right - left) / width, 0};
    return {lo, hi, magnitude(edges[lo + 1] - left) / width,
            magnitude(right - edges[hi]) / magnitude(edges[hi + 1] - edges[hi])};
}
static Span action_span(const Policy &policy, const RankLattice *exact,
                        const std::vector<double> &edges, size_t grid, int label) {
    if (exact) {
        const int k = exact->rank_by_id[label];
        return span(exact->grids[grid], exact->ends[k], exact->ends[k + 1]);
    }
    const auto x = policy.by_id[label];
    return span(edges, x.lo, x.hi);
}
struct Band {
    int lo, end;
    double portion;
};
static int bands(Span s, Band out[3]) {
    int n = 0;
    out[n++] = {s.lo, s.lo + 1, s.left};
    if (s.hi > s.lo + 1)
        out[n++] = {s.lo + 1, s.hi, 1};
    if (s.hi > s.lo)
        out[n++] = {s.hi, s.hi + 1, s.right};
    return n;
}
struct Prefix {
    int stride = 0;
    std::vector<Wide> grid;
    void init(int k) {
        stride = k + 1;
        grid.resize(size_t(stride) * stride);
    }
    Wide &at(int i, int j) {
        return grid[size_t(i) * stride + j];
    }
    void finish() {
        for (int i = 1; i < stride; ++i) {
            Wide row = 0;
            for (int j = 1; j < stride; ++j) {
                row += at(i, j);
                at(i, j) = at(i - 1, j) + row;
            }
        }
    }
    double block(const Band &x, const Band &y) const {
        const Wide *lo = &grid[size_t(x.lo) * stride], *hi = &grid[size_t(x.end) * stride];
        return double((hi[y.end] - hi[y.lo]) - (lo[y.end] - lo[y.lo]));
    }
};
struct OrientedRow {
    std::array<uint16_t, NMAX> cell{};
    std::array<double, NMAX> weight{};
    double prob;
};
struct Posting {
    std::vector<int> offsets, ids;
};
struct Anchor {
    Wide end;
    int row, slot;
};
struct Component {
    int n, k;
    uint32_t mix;
    std::vector<OrientedRow> rows;
    std::vector<uint64_t> row_ends;
    std::vector<double> edges;
    std::vector<Wide> numerators;
    std::vector<std::vector<Anchor>> anchors;
    std::array<Posting, NMAX> lists;
    // Probability and first weighted mass, for C and first-marginal D respectively.
    std::array<Prefix, 4> prefix;
    explicit Component(const RawComponent &spec)
        : n(spec.n), k(spec.k), mix(spec.mix), anchors(k) {
        std::vector<Wide> cell_mass(k);
        if (n == 2)
            for (auto &p : prefix)
                p.init(k);
        uint64_t total = 0;
        rows.reserve(2 * spec.count);
        for (size_t i = 0; i < spec.count; ++i) {
            const RawRow &r = spec.rows[i];
            for (int mirror = 0; mirror < 2; ++mirror) {
                OrientedRow v{};
                v.prob = double(r.mass) / (2.0 * ROW);
                for (int s = 0; s < n; ++s) {
                    const int j = mirror ? r.cell[s] : k - 1 - r.cell[s];
                    v.cell[s] = j;
                    v.weight[s] = double(r.weight[s]) / WEIGHT;
                    cell_mass[j] += Wide(r.mass) * r.weight[s];
                    if (r.weight[s])
                        anchors[j].push_back({cell_mass[j], int(rows.size()), s});
                }
                if (n == 2) {
                    int a = v.cell[0] + 1, b = v.cell[1] + 1;
                    Wide h = Wide(r.mass) * r.weight[0], t = Wide(r.mass) * r.weight[1];
                    prefix[0].at(a, b) += r.mass;
                    prefix[1].at(a, b) += h;
                    prefix[2].at(a, b) += h;
                    prefix[2].at(b, a) += t;
                    prefix[3].at(a, b) += h * r.weight[0];
                    prefix[3].at(b, a) += t * r.weight[1];
                }
                rows.push_back(v);
                row_ends.push_back(total += r.mass);
            }
        }
        edges.push_back(0);
        Wide cumulative = 0, denom = Wide(2) * ROW * WEIGHT;
        numerators.push_back(0);
        for (auto value : cell_mass) {
            numerators.push_back(cumulative += value);
            edges.push_back(double(cumulative) / double(denom));
        }
        assert(cumulative == denom && total == 2 * ROW);
        if (n == 2) {
            for (auto &p : prefix)
                p.finish();
            return;
        }
        for (int s = 0; s < n; ++s) {
            auto &list = lists[s];
            list.offsets.assign(k + 1, 0);
            for (const auto &r : rows)
                ++list.offsets[r.cell[s] + 1];
            std::partial_sum(list.offsets.begin(), list.offsets.end(), list.offsets.begin());
            auto next = list.offsets;
            list.ids.resize(rows.size());
            for (size_t r = 0; r < rows.size(); ++r)
                list.ids[next[rows[r].cell[s]]++] = int(r);
        }
    }
    int draw_row(Random &rng) const {
        return int(std::upper_bound(row_ends.begin(), row_ends.end(), rng.below(2 * ROW)) -
                   row_ends.begin());
    }
    Anchor draw_anchor(Random &rng, int cell) const {
        const auto &list = anchors[cell];
        const Wide total = list.back().end;
        Wide pick;
        if (total <= std::numeric_limits<uint64_t>::max())
            pick = rng.below(uint64_t(total));
        else {
            const uint64_t high = uint64_t((total - 1) >> 64);
            do {
                pick = Wide(rng.below(high + 1)) << 64;
                pick |= rng.word();
            } while (pick >= total);
        }
        return *std::upper_bound(list.begin(), list.end(), pick,
                                 [](Wide x, const Anchor &a) { return x < a.end; });
    }
    void pair_query(const Span *s, bool anchored, double &q, double *w) const {
        Band bx[3], by[3];
        int nx = bands(s[0], bx), ny = bands(s[1], by);
        const int off = anchored ? 2 : 0;
        double p = 0, first = 0;
        for (int x = 0; x < nx; ++x)
            for (int y = 0; y < ny; ++y) {
                const double volume = bx[x].portion * by[y].portion;
                p += volume * prefix[off].block(bx[x], by[y]);
                first += volume * prefix[off + 1].block(bx[x], by[y]);
            }
        const double scale = double(mix) / MIX / (2.0 * ROW) / (anchored ? WEIGHT : 1);
        q += p * scale;
        w[0] += first * (scale / WEIGHT);
    }
    template <bool Scale>
    void tuple_query(const Span *s, bool anchored, double &q, double *w, int &scale) const {
        const double mixture = double(mix) / MIX;
        // Rotate the raw tuple so the size-biased slot is first. Outside D only
        // rotation zero occurs. The narrowest posting list determines the candidates.
        for (int start = 0; start < (anchored ? n : 1); ++start) {
            int first = 0, last = 0, best = 0, minimum = int(rows.size()) + 1;
            int slots[NMAX];
            for (int t = 0; t < n; ++t) {
                int slot = start + t;
                if (slot >= n)
                    slot -= n;
                slots[t] = slot;
                const auto &o = lists[slot].offsets;
                int a = o[s[t].lo], b = o[s[t].hi + 1];
                if (b - a < minimum) {
                    minimum = b - a;
                    first = a;
                    last = b;
                    best = slot;
                }
                if (!minimum)
                    break;
            }
            for (int i = first; i < last; ++i) {
                const auto &row = rows[lists[best].ids[i]];
                double mass = row.prob * mixture * (anchored ? row.weight[start] : 1);
                int exponent = 0;
                for (int t = 0; t < n; ++t) {
                    const double h = s[t].at(row.cell[slots[t]]);
                    if constexpr (Scale) {
                        int e;
                        mass *= std::frexp(h, &e);
                        exponent += e;
                    } else
                        mass *= h;
                    if (mass == 0)
                        break;
                }
                if (mass) {
                    // Distinct tiny interior actions can have a joint probability
                    // below DBL_MIN. Keep posterior sums on a common power of two.
                    if constexpr (Scale) {
                        if (q == 0 || exponent > scale) {
                            q = std::ldexp(q, scale - exponent);
                            for (int t = 0; t < n; ++t)
                                w[t] = std::ldexp(w[t], scale - exponent);
                            scale = exponent;
                        }
                        mass = std::ldexp(mass, exponent - scale);
                    }
                    q += mass;
                    for (int t = 0; t < n; ++t)
                        w[t] += mass * row.weight[slots[t]];
                }
            }
        }
    }
};
struct Table {
    std::vector<Component> parts;
    explicit Table(int n) {
        for (const auto &s : specs)
            if (s.n == n)
                parts.emplace_back(s);
    }
    const Component &choose(Random &rng) const {
        if (parts.size() == 1)
            return parts[0];
        uint64_t x = rng.below(MIX);
        for (auto &c : parts) {
            if (x < c.mix)
                return c;
            x -= c.mix;
        }
        return parts.back();
    }
    // Joint mass for a fixed first label (at tail rank first) and a consecutive
    // range of second labels. Use the range itself, so tiny off-diagonal masses
    // survive even when the diagonal probability rounds to the whole row.
    double pair_range(const Policy &p, const RankLattice *exact, int first, int lo, int hi,
                      bool anchored) const {
        if (lo == hi)
            return 0;
        double q = 0, first_mass = 0;
        for (size_t b = 0; b < parts.size(); ++b) {
            const auto &c = parts[b];
            Span s[2];
            if (exact) {
                const auto &e = exact->ends;
                s[0] = span(exact->grids[b], e[first], e[first + 1]);
                s[1] = span(exact->grids[b], e[lo], e[hi]);
            } else {
                const auto cut = [&](int k) { return k ? p.ends[k - 1] : 0.0; };
                s[0] = span(c.edges, cut(first), cut(first + 1));
                s[1] = span(c.edges, cut(lo), cut(hi));
            }
            c.pair_query(s, anchored, q, &first_mass);
        }
        return q;
    }
    // For larger C tables, index the output-label overlaps in each cell. A
    // repaired slot t is possible only if the raw label is one of a[0..t].
    // Most rows fail that cheap mask test before any posterior work is needed.
    static void distinct_c_component(const Component &c, const Span *spans, int support,
                                     double &q, int &scale, double *w) {
        const int n = c.n;
        std::array<uint32_t, max_table_cells> mask{};
        double replacement[NMAX];
        for (int t = 0; t < n; ++t) {
            replacement[t] = 1.0 / (support - t);
            for (int j = spans[t].lo; j <= spans[t].hi; ++j)
                mask[j] |= uint32_t(1) << t;
        }
        const auto &list = c.lists[0];
        for (int r = list.offsets[spans[0].lo]; r < list.offsets[spans[0].hi + 1]; ++r) {
            const auto &row = c.rows[list.ids[r]];
            uint32_t options[NMAX];
            int t = 0;
            for (; t < n; ++t) {
                options[t] = mask[row.cell[t]] & ((uint32_t(2) << t) - 1);
                if (!options[t])
                    break;
            }
            if (t != n)
                continue;
            double mass = row.prob * (double(c.mix) / MIX), posterior[NMAX]{};
            int exponent = 0;
            for (t = 0; t < n; ++t) {
                const uint32_t bits = options[t];
                if (!(bits & (bits - 1))) {
                    const int k = __builtin_ctz(bits);
                    const double factor = spans[k].at(row.cell[t]) * (k == t ? 1 : replacement[t]);
                    int shift;
                    mass *= std::frexp(factor, &shift);
                    exponent += shift;
                    posterior[k] += row.weight[t];
                } else {
                    double path[NMAX], factor = 0;
                    for (uint32_t left = bits; left; left &= left - 1) {
                        const int k = __builtin_ctz(left);
                        path[k] = spans[k].at(row.cell[t]) * (k == t ? 1 : replacement[t]);
                        factor += path[k];
                    }
                    if (!factor) {
                        mass = 0;
                        break;
                    }
                    int shift;
                    mass *= std::frexp(factor, &shift);
                    exponent += shift;
                    for (uint32_t left = bits; left; left &= left - 1) {
                        const int k = __builtin_ctz(left);
                        posterior[k] += row.weight[t] * (path[k] / factor);
                    }
                }
            }
            if (!mass)
                continue;
            if (q == 0 || exponent > scale) {
                q = std::ldexp(q, scale - exponent);
                for (int k = 0; k < n; ++k)
                    w[k] = std::ldexp(w[k], scale - exponent);
                scale = exponent;
            }
            mass = std::ldexp(mass, exponent - scale);
            q += mass;
            for (int k = 0; k < n; ++k)
                w[k] += mass * posterior[k];
        }
    }
    // For each latent row the original slots are independent. A new label at
    // slot t can come from itself, or from any earlier label followed by a
    // uniform replacement. Sum these paths and their weights given the output.
    bool distinct_query(const Policy &p, const RankLattice *exact, const int32_t *a,
                        bool anchored, double *w, double *prob, const Span *cached) const {
        const int n = parts[0].n, support = int(p.sorted.size());
        std::fill_n(w, n, 0.0);
        double q = 0;
        int scale = 0;
        for (size_t b = 0; b < parts.size(); ++b) {
            const auto &c = parts[b];
            Span local[NMAX];
            const Span *spans = cached ? cached : local;
            if (!cached)
                for (int t = 0; t < n; ++t)
                    local[t] = action_span(p, exact, c.edges, b, a[t]);
            if (!anchored && n > DIRECT_SCAN_LIMIT) {
                distinct_c_component(c, spans, support, q, scale, w);
                continue;
            }
            for (int start = 0; start < (anchored ? n : 1); ++start) {
                const auto &list = c.lists[start]; // the first label is always retained
                for (int r = list.offsets[spans[0].lo]; r < list.offsets[spans[0].hi + 1]; ++r) {
                    const auto &row = c.rows[list.ids[r]];
                    double mass = row.prob * (double(c.mix) / MIX);
                    if (anchored)
                        mass *= row.weight[start];
                    int exponent = 0;
                    double posterior[NMAX]{};
                    for (int t = 0; t < n; ++t) {
                        const int slot = (start + t) % n, cell = row.cell[slot];
                        double path[NMAX];
                        path[t] = spans[t].at(cell);
                        double factor = path[t];
                        for (int k = 0; k < t; ++k) {
                            path[k] = spans[k].at(cell) / (support - t);
                            factor += path[k];
                        }
                        if (factor == 0) {
                            mass = 0;
                            break;
                        }
                        int shift;
                        mass *= std::frexp(factor, &shift);
                        exponent += shift;
                        for (int k = 0; k <= t; ++k)
                            posterior[k] += row.weight[slot] * (path[k] / factor);
                    }
                    if (!mass)
                        continue;
                    if (q == 0 || exponent > scale) {
                        q = std::ldexp(q, scale - exponent);
                        for (int k = 0; k < n; ++k)
                            w[k] = std::ldexp(w[k], scale - exponent);
                        scale = exponent;
                    }
                    mass = std::ldexp(mass, exponent - scale);
                    q += mass;
                    for (int k = 0; k < n; ++k)
                        w[k] += mass * posterior[k];
                }
            }
        }
        if (prob)
            *prob = std::ldexp(q, scale);
        if (q)
            for (int k = 0; k < n; ++k)
                w[k] /= q;
        return q > 0;
    }
    template <bool Exact>
    bool query(const Policy &p, const RankLattice *exact, const int32_t *actions, bool anchored,
               double *weights, double *prob, const Span *cached) const {
        const int n = parts[0].n;
        std::fill_n(weights, n, 0.0);
        double q = 0;
        int scale = 0;
        for (size_t b = 0; b < parts.size(); ++b) {
            const auto &c = parts[b];
            Span local[NMAX];
            const Span *s = cached ? cached : local;
            if (!cached)
                for (int t = 0; t < n; ++t)
                    local[t] = action_span(p, Exact ? exact : nullptr, c.edges, b, actions[t]);
            if (n == 2)
                c.pair_query(s, anchored, q, weights);
            else
                c.tuple_query<Exact>(s, anchored, q, weights, scale);
        }
        if (prob)
            *prob = Exact ? std::ldexp(q, scale) : q;
        if (q == 0)
            return false;
        if (n == 2) {
            weights[0] = std::clamp(weights[0] / q, 0.0, 1.0);
            weights[1] = 1 - weights[0];
        } else
            for (int t = 0; t < n; ++t)
                weights[t] /= q;
        return true;
    }
};
static const Table *fixed_table(int n) {
    if (n < 2 || n > NMAX)
        return nullptr;
    static std::array<std::once_flag, NMAX + 1> flags;
    static std::array<std::unique_ptr<Table>, NMAX + 1> tables;
    std::call_once(flags[n], [n] { tables[n] = std::make_unique<Table>(n); });
    return tables[n].get();
}
static bool valid_mode(s85_mode m) {
    return m == S85_C || m == S85_D || m == S85_C_DISTINCT || m == S85_D_DISTINCT;
}
static bool distinct_mode(s85_mode m) {
    return m == S85_C_DISTINCT || m == S85_D_DISTINCT;
}
static s85_mode base_mode(s85_mode m) {
    return m == S85_D || m == S85_D_DISTINCT ? S85_D : S85_C;
}
} // namespace

struct s85_sampler {
    int n;
    Random rng;
    Policy policy;
    std::unique_ptr<RankLattice> table_lattice;
    std::unique_ptr<sampling085::CertifiedSampler> large;
    const Table *table;
    std::vector<uint8_t> chosen;
    struct SpanEntry {
        uint64_t generation = 0;
        int32_t label = -1;
        Span value{};
    };
    using SpanCache = std::array<SpanEntry, 256>;
    std::unique_ptr<SpanCache> span_cache;
    uint64_t generation = 0;
    bool queried = false;
    explicit s85_sampler(int count, uint64_t seed) : n(count), rng{seed}, table(fixed_table(n)) {}
    bool prepare(const float *p, int m, const int32_t *order) {
        if (!policy.prepare(p, m, order))
            return false;
        if (n > NMAX) {
            if (!large)
                large = std::make_unique<sampling085::CertifiedSampler>(n, rng);
            std::vector<int> ranked;
            ranked.reserve(policy.sorted.size());
            for (auto it = policy.sorted.rbegin(); it != policy.sorted.rend(); ++it)
                ranked.push_back(Policy::id(*it));
            large->prepare(p, m, std::move(ranked));
            return true;
        }
        if (++generation == 0)
            span_cache.reset();
        queried = false;
        if (!policy.needs_lattice) {
            table_lattice.reset();
            return true;
        }
        if (!table_lattice)
            table_lattice = std::make_unique<RankLattice>();
        table_lattice->prepare(p, m, int(policy.sorted.size()),
                               [&](int i) { return Policy::id(policy.sorted[i]); },
                               table ? Wide(2) * ROW * WEIGHT : Wide(1));
        if (table) {
            table_lattice->grids.resize(table->parts.size());
            for (size_t b = 0; b < table->parts.size(); ++b) {
                const auto &nums = table->parts[b].numerators;
                table_lattice->set_grid(b, nums.size(), [&](size_t j) { return nums[j]; });
            }
        }
        return true;
    }
    bool positive(int i) const {
        if (table_lattice)
            return table_lattice->rank_by_id[i] >= 0;
        return policy.by_id[i].lo < policy.by_id[i].hi;
    }
    int precise_label(const RankLattice &lattice, const RankInt &position) const {
        return Policy::id(policy.sorted[lattice.rank(position)]);
    }
    int sample_cell(const RankLattice *lattice, const std::vector<double> &edges,
                    size_t grid, int cell) {
        if (lattice) {
            const auto &g = lattice->grids[grid];
            return precise_label(*lattice, RankInt::between(rng, g[cell], g[cell + 1]));
        }
        return policy.label(rng.between(edges[cell], edges[cell + 1]));
    }
    // Only after a second query on the same policy are overlaps worth caching.
    // The label and generation tags make collisions and changes of order harmless.
    const Span *cached_spans(const int32_t *a, Span *out) {
        if (n <= DIRECT_SCAN_LIMIT || table->parts.size() != 1)
            return nullptr;
        if (!queried) {
            queried = true;
            return nullptr;
        }
        if (!span_cache) {
            span_cache.reset(new (std::nothrow) SpanCache);
            if (!span_cache)
                return nullptr;
        }
        for (int t = 0; t < n; ++t) {
            auto &entry = (*span_cache)[unsigned(a[t]) % span_cache->size()];
            if (entry.label != a[t] || entry.generation != generation) {
                entry.value = action_span(policy, table_lattice.get(), table->parts[0].edges, 0, a[t]);
                entry.label = a[t];
                entry.generation = generation;
            }
            out[t] = entry.value;
        }
        return out;
    }
    bool table_query(const int32_t *a, bool anchored, double *w, double *q = nullptr) {
        Span spans[NMAX];
        const Span *cached = cached_spans(a, spans);
        return table_lattice ? table->query<true>(policy, table_lattice.get(), a, anchored, w, q, cached)
                             : table->query<false>(policy, nullptr, a, anchored, w, q, cached);
    }
    bool choose_left(double left, double right) {
        if (left == 0 || right == 0)
            return left > 0;
        // Test the smaller tail directly, including probabilities far below 1 ulp of one.
        return left <= right ? rng.unit() < left / (left + right)
                             : rng.unit() >= right / (left + right);
    }
    bool distinct_pair(int32_t first, int32_t second, bool anchored, int32_t *drawn_second,
                       double *w, double *prob) {
        const auto &lattice = table_lattice;
        const int support = int(policy.sorted.size());
        const int rank = lattice ? lattice->rank_by_id[first]
                                 : int(std::lower_bound(policy.ends.begin(), policy.ends.end(),
                                                        policy.by_id[first].hi) - policy.ends.begin());
        const auto range = [&](int lo, int hi) {
            return table->pair_range(policy, lattice.get(), rank, lo, hi, anchored);
        };
        const double diagonal = range(rank, rank + 1);
        double keep = 1;
        if (diagonal > 0) {
            const double before = range(0, rank), after = range(rank + 1, support);
            const double off = before + after;
            if (off == 0) {
                if (drawn_second) {
                    int k = int(rng.below(support - 1));
                    *drawn_second = Policy::id(policy.sorted[k + (k >= rank)]);
                }
                w[0] = 1;
                w[1] = 0;
                if (prob)
                    *prob = diagonal / (support - 1);
                return true;
            }
            keep = off / (off + diagonal);
            if (drawn_second && second == first) {
                const bool before_first = choose_left(before, after);
                int lo = before_first ? 0 : rank + 1, hi = before_first ? rank : support;
                while (hi - lo > 1) {
                    const int mid = lo + (hi - lo) / 2;
                    if (choose_left(range(lo, mid), range(mid, hi)))
                        hi = mid;
                    else
                        lo = mid;
                }
                *drawn_second = second = Policy::id(policy.sorted[lo]);
            }
        }
        const int32_t pair[] = {first, second};
        if (!table_query(pair, anchored, w, prob))
            return false;
        if (diagonal > 0) {
            w[1] *= keep;
            w[0] = 1 - w[1];
            if (prob)
                *prob /= keep;
        }
        return true;
    }
    bool distinct_query(s85_mode mode, const int32_t *a, double *w, double *prob) {
        if (n == 2)
            return distinct_pair(a[0], a[1], mode == S85_D, nullptr, w, prob);
        Span spans[NMAX];
        return table->distinct_query(policy, table_lattice.get(), a, mode == S85_D, w, prob,
                                     cached_spans(a, spans));
    }
    bool has_repeat(const int32_t *a) {
        if (n == 2)
            return a[0] == a[1];
        chosen.resize(policy.by_id.size());
        bool repeat = false;
        for (int t = 0; t < n; ++t) {
            repeat |= chosen[a[t]] != 0;
            chosen[a[t]] = 1;
        }
        for (int t = 0; t < n; ++t)
            chosen[a[t]] = 0;
        return repeat;
    }
    void draw_original(s85_mode mode, int32_t forced, int32_t *a) {
        const bool anchored = mode == S85_D;
        const auto &lattice = table_lattice;
        const auto &c = table->choose(rng);
        const size_t grid = size_t(&c - table->parts.data());
        int start = 0, row;
        if (anchored) {
            int cell;
            if (lattice) {
                const auto pos = lattice->position(rng, forced);
                a[0] = forced >= 0 ? forced : precise_label(*lattice, pos);
                cell = cell_at(lattice->grids[grid], pos);
            } else {
                double pos;
                if (forced >= 0) {
                    auto x = policy.by_id[forced];
                    pos = rng.between(x.lo, x.hi);
                } else
                    pos = rng.unit();
                a[0] = forced >= 0 ? forced : policy.label(pos);
                cell = cell_at(c.edges, pos);
            }
            const Anchor anchor = c.draw_anchor(rng, cell);
            row = anchor.row;
            start = anchor.slot;
        } else
            row = c.draw_row(rng);
        for (int t = anchored ? 1 : 0; t < n; ++t) {
            int slot = start + t;
            if (slot >= n)
                slot -= n;
            const int j = c.rows[row].cell[slot];
            a[t] = sample_cell(lattice.get(), c.edges, grid, j);
        }
    }
    int draw(s85_mode mode, int32_t forced, int32_t *a, double *w) {
        if (n > NMAX)
            return large->draw(mode, forced, a, w);
        if (n == 1) {
            a[0] = forced >= 0 ? forced : table_lattice
                ? precise_label(*table_lattice, table_lattice->position(rng, -1)) : policy.label(rng.unit());
            w[0] = 1;
            return 0;
        }
        const auto base = base_mode(mode);
        const auto support = policy.sorted.size();
        if (distinct_mode(mode) && size_t(n) > support)
            return S85_INSUFFICIENT_SUPPORT;
        draw_original(base, forced, a);
        if (!distinct_mode(mode))
            return table_query(a, base == S85_D, w) ? 0 : -1;
        try {
            if (n == 2)
                return distinct_pair(a[0], a[1], base == S85_D, a + 1, w, nullptr) ? 0 : -1;
            chosen.resize(policy.by_id.size());
            for (int t = 0; t < n; ++t) {
                while (chosen[a[t]])
                    a[t] = Policy::id(policy.sorted[rng.below(support)]);
                chosen[a[t]] = 1;
            }
            for (int t = 0; t < n; ++t)
                chosen[a[t]] = 0;
            return distinct_query(base, a, w, nullptr) ? 0 : -1;
        } catch (...) {
            return -1;
        }
    }
};
extern "C" {
s85_sampler *s85_create(int n, uint64_t seed) {
    if (n < 1 || n == std::numeric_limits<int>::max())
        return nullptr;
    try {
        return new s85_sampler(n, seed);
    } catch (...) {
        return nullptr;
    }
}
void s85_destroy(s85_sampler *s) {
    delete s;
}
static int prepare_order(s85_sampler *s, const float *p, int m, const int32_t *order) {
    if (!s)
        return -1;
    try {
        return s->prepare(p, m, order) ? 0 : -1;
    } catch (...) {
        s->policy.ready = false;
        return -1;
    }
}
int s85_prepare(s85_sampler *s, const float *p, int m) {
    return prepare_order(s, p, m, nullptr);
}
int s85_prepare_ranked(s85_sampler *s, const float *p, int m, const int32_t *order) {
    if (!order) {
        if (s)
            s->policy.ready = false;
        return -1;
    }
    return prepare_order(s, p, m, order);
}
int s85_draw(s85_sampler *s, s85_mode mode, int32_t *actions, double *weights) {
    if (!s || !s->policy.ready || !valid_mode(mode) || !actions || !weights)
        return -1;
    try {
        return s->draw(mode, -1, actions, weights);
    } catch (...) {
        return -1;
    }
}
int s85_step(s85_sampler *s, const float *p, int m, s85_mode mode, int32_t *a, double *w) {
    if (s85_prepare(s, p, m))
        return -1;
    return s85_draw(s, mode, a, w);
}
int s85_step_ranked(s85_sampler *s, const float *p, int m, const int32_t *order, s85_mode mode,
                    int32_t *a, double *w) {
    if (s85_prepare_ranked(s, p, m, order))
        return -1;
    return s85_draw(s, mode, a, w);
}
static int given_first(s85_sampler *s, s85_mode mode, int32_t first, int32_t *a, double *w) {
    if (!s || !s->policy.ready || !a || !w || first < 0)
        return -1;
    if (size_t(first) >= s->policy.by_id.size() || (s->n <= NMAX && !s->positive(first)))
        return -1;
    try {
        return s->draw(mode, first, a, w);
    } catch (...) {
        return -1;
    }
}
int s85_draw_given_first(s85_sampler *s, int32_t first, int32_t *a, double *w) {
    return given_first(s, S85_D, first, a, w);
}
int s85_draw_given_first_distinct(s85_sampler *s, int32_t first, int32_t *a, double *w) {
    return given_first(s, S85_D_DISTINCT, first, a, w);
}
int s85_query(s85_sampler *s, s85_mode mode, const int32_t *a, double *prob, double *w) {
    if (!s || !s->policy.ready || !valid_mode(mode) || !a || !prob || !w)
        return -1;
    if (s->n > NMAX) {
        try {
            return s->large->query(mode, a, prob, w);
        } catch (...) {
            return -1;
        }
    }
    bool empty = false;
    for (int t = 0; t < s->n; ++t) {
        if (a[t] < 0 || size_t(a[t]) >= s->policy.by_id.size())
            return -1;
        empty = empty || !s->positive(a[t]);
    }
    const auto base = base_mode(mode);
    if (distinct_mode(mode) && s->n > 1) {
        if (size_t(s->n) > s->policy.sorted.size())
            return S85_INSUFFICIENT_SUPPORT;
        try {
            if (!empty && !s->has_repeat(a)) {
                s->distinct_query(base, a, w, prob);
                return 0;
            }
            empty = true;
        } catch (...) {
            return -1;
        }
    }
    if (empty) {
        *prob = 0;
        std::fill_n(w, s->n, 0.0);
        return 0;
    }
    if (s->n == 1) {
        const auto interval = s->policy.by_id[a[0]];
        *prob = s->table_lattice ? s->table_lattice->probability(a[0]) : interval.hi - interval.lo;
        w[0] = 1;
    } else
        s->table_query(a, base == S85_D, w, prob);
    return 0;
}
double s85_bound(int n, s85_mode mode) {
    if (n < 1 || !valid_mode(mode))
        return std::numeric_limits<double>::quiet_NaN();
    if (n <= NMAX)
        return bounds[n];
    // Both families, including distinct modes, inherit the certified C rule.
    const double cap = n <= 58 ? 0.849857 : n <= 82 ? 0.8499 : n <= 138 ? 0.8498 : 0.85;
    return cap / (double(n) * n);
}
}
