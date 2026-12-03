#include "sampling085.h"
#include "random.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace {
using sampling085::Random;
using Wide = __uint128_t;
constexpr int NMAX = 8;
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
#include "tables.inc"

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
    bool prepare(const float *p, int m) {
        ready = false;
        if (!p || m <= 0)
            return false;
        sorted.clear();
        sorted.reserve(m);
        by_id.assign(m, {0, 0});
        for (int i = m - 1; i >= 0; --i) {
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
        sort_masses();
        ends.resize(sorted.size());
        double total = 0;
        for (size_t i = 0; i < sorted.size(); ++i)
            ends[i] = (total += p[id(sorted[i])]);
        double lo = 0;
        for (size_t i = 0; i < sorted.size(); ++i) {
            ends[i] /= total;
            by_id[id(sorted[i])] = {lo, ends[i]};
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
static int cell_at(const std::vector<double> &edges, double x) {
    return int(std::upper_bound(edges.begin() + 1, edges.end(), x) - edges.begin()) - 1;
}
static Span span(const std::vector<double> &edges, Interval a) {
    const int lo = cell_at(edges, a.lo);
    const int hi = int(std::lower_bound(edges.begin() + 1, edges.end(), a.hi) - edges.begin()) - 1;
    const double width = edges[lo + 1] - edges[lo];
    if (lo == hi)
        return {lo, hi, (a.hi - a.lo) / width, 0};
    return {lo, hi, (edges[lo + 1] - a.lo) / width,
            (a.hi - edges[hi]) / (edges[hi + 1] - edges[hi])};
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
    double end;
    int row, slot;
};
struct Component {
    int n, k;
    uint32_t mix;
    std::vector<OrientedRow> rows;
    std::vector<uint64_t> row_ends;
    std::vector<double> edges;
    std::vector<std::vector<Anchor>> anchors;
    std::array<Posting, NMAX> lists;
    // Probability and first weighted mass, for C and first-marginal D respectively.
    std::array<Prefix, 4> prefix;
    explicit Component(const RawComponent &spec) : n(spec.n), k(spec.k), mix(spec.mix), anchors(k) {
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
                    anchors[j].push_back({double(cell_mass[j]), int(rows.size()), s});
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
        for (auto value : cell_mass)
            edges.push_back(double(cumulative += value) / double(denom));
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
    Anchor draw_anchor(Random &rng, double position) const {
        const auto &list = anchors[cell_at(edges, position)];
        double pick = rng.between(0, list.back().end);
        return *std::upper_bound(list.begin(), list.end(), pick,
                                 [](double x, const Anchor &a) { return x < a.end; });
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
    void tuple_query(const Span *s, bool anchored, double &q, double *w) const {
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
                for (int t = 0; t < n; ++t) {
                    mass *= s[t].at(row.cell[slots[t]]);
                    if (mass == 0)
                        break;
                }
                if (mass) {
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
    double query(const Policy &p, const int32_t *actions, bool anchored, double *weights) const {
        const int n = parts[0].n;
        std::fill_n(weights, n, 0.0);
        double q = 0;
        for (const auto &c : parts) {
            Span s[NMAX];
            for (int t = 0; t < n; ++t)
                s[t] = span(c.edges, p.by_id[actions[t]]);
            if (n == 2)
                c.pair_query(s, anchored, q, weights);
            else
                c.tuple_query(s, anchored, q, weights);
        }
        if (q > 0) {
            if (n == 2) {
                weights[0] = std::clamp(weights[0] / q, 0.0, 1.0);
                weights[1] = 1 - weights[0];
            } else
                for (int t = 0; t < n; ++t)
                    weights[t] /= q;
        }
        return q;
    }
};
template <int N> const Table *fixed() {
    static const Table table(N);
    return &table;
}
static const Table *fixed_table(int n) {
    switch (n) {
    case 2:
        return fixed<2>();
    case 3:
        return fixed<3>();
    case 4:
        return fixed<4>();
    case 5:
        return fixed<5>();
    case 6:
        return fixed<6>();
    case 7:
        return fixed<7>();
    case 8:
        return fixed<8>();
    default:
        return nullptr;
    }
}
constexpr double half_pi = 1.57079632679489661923;
static double fisher_bound(int n) {
    double s = std::sin(half_pi / n);
    return s * s;
}
static std::vector<double> fisher_edges(int n) {
    std::vector<double> e(size_t(n) + 1);
    for (int i = 0; i <= n / 2; ++i) {
        double s = std::sin(half_pi * (double(i) / n));
        e[i] = s * s;
        e[n - i] = 1 - e[i];
    }
    if (n % 2 == 0)
        e[n / 2] = 0.5;
    return e;
}
static bool valid_mode(s85_mode m) {
    return m == S85_C || m == S85_D;
}
} // namespace

struct s85_sampler {
    int n;
    Random rng;
    Policy policy;
    const Table *table;
    std::vector<double> edges_c, edges_d;
    explicit s85_sampler(int count, uint64_t seed) : n(count), rng{seed}, table(fixed_table(n)) {
        if (!table) {
            edges_c = fisher_edges(n);
            if (n > 1)
                edges_d = fisher_edges(n - 1);
        }
    }
    void fisher(s85_mode mode, int32_t forced, int32_t *a, double *w, const int32_t *query,
                double *prob) {
        const bool anchored = mode == S85_D && n > 1;
        const auto &e = anchored ? edges_d : edges_c;
        const double alpha = anchored ? s85_bound(n, S85_D) : 0;
        double q = 1;
        bool possible = true;
        if (anchored) {
            w[0] = alpha;
            if (query) {
                auto x = policy.by_id[query[0]];
                q = x.hi - x.lo;
            } else
                a[0] = forced >= 0 ? forced : policy.label(rng.unit());
        }
        for (int t = anchored ? 1 : 0; t < n; ++t) {
            const int j = n - 1 - t; // reverse from CDF coordinates to tail coordinates
            const double lo = e[j], hi = e[j + 1], width = hi - lo;
            w[t] = (1 - alpha) * width;
            if (query) {
                const auto x = policy.by_id[query[t]];
                const double overlap = std::min(hi, x.hi) - std::max(lo, x.lo);
                if (overlap <= 0) {
                    possible = false;
                    break;
                }
                q *= overlap / width;
            } else
                a[t] = forced >= 0 && n == 1 ? forced : policy.label(rng.between(lo, hi));
        }
        if (!possible) {
            q = 0;
            std::fill_n(w, n, 0.0);
        }
        if (prob)
            *prob = q;
    }
    int draw(s85_mode mode, int32_t forced, int32_t *a, double *w) {
        if (!table) {
            fisher(mode, forced, a, w, nullptr, nullptr);
            return 0;
        }
        const bool anchored = mode == S85_D;
        const auto &c = table->choose(rng);
        int start = 0, row;
        if (anchored) {
            double pos;
            if (forced >= 0) {
                auto x = policy.by_id[forced];
                pos = rng.between(x.lo, x.hi);
            } else
                pos = rng.unit();
            a[0] = forced >= 0 ? forced : policy.label(pos);
            const Anchor anchor = c.draw_anchor(rng, pos);
            row = anchor.row;
            start = anchor.slot;
        } else
            row = c.draw_row(rng);
        for (int t = anchored ? 1 : 0; t < n; ++t) {
            int slot = start + t;
            if (slot >= n)
                slot -= n;
            const int j = c.rows[row].cell[slot];
            a[t] = policy.label(rng.between(c.edges[j], c.edges[j + 1]));
        }
        return table->query(policy, a, anchored, w) > 0 ? 0 : -1;
    }
};
extern "C" {
s85_sampler *s85_create(int n, uint64_t seed) {
    if (n < 1 || n == std::numeric_limits<int>::max())
        return nullptr;
    if (n > NMAX && 1.0 - fisher_bound(n) == 1.0)
        return nullptr;
    try {
        auto s = std::make_unique<s85_sampler>(n, seed);
        for (const auto *e : {&s->edges_c, &s->edges_d})
            if (std::adjacent_find(e->begin(), e->end(), std::greater_equal<double>()) != e->end())
                return nullptr;
        return s.release();
    } catch (...) {
        return nullptr;
    }
}
void s85_destroy(s85_sampler *s) {
    delete s;
}
int s85_prepare(s85_sampler *s, const float *p, int m) {
    if (!s)
        return -1;
    try {
        return s->policy.prepare(p, m) ? 0 : -1;
    } catch (...) {
        s->policy.ready = false;
        return -1;
    }
}
int s85_draw(s85_sampler *s, s85_mode mode, int32_t *actions, double *weights) {
    if (!s || !s->policy.ready || !valid_mode(mode) || !actions || !weights)
        return -1;
    return s->draw(mode, -1, actions, weights);
}
int s85_step(s85_sampler *s, const float *p, int m, s85_mode mode, int32_t *a, double *w) {
    if (s85_prepare(s, p, m))
        return -1;
    return s85_draw(s, mode, a, w);
}
int s85_draw_given_first(s85_sampler *s, int32_t first, int32_t *a, double *w) {
    if (!s || !s->policy.ready || !a || !w || first < 0 || size_t(first) >= s->policy.by_id.size())
        return -1;
    auto x = s->policy.by_id[first];
    if (x.lo == x.hi)
        return -1;
    return s->draw(S85_D, first, a, w);
}
int s85_query(s85_sampler *s, s85_mode mode, const int32_t *a, double *prob, double *w) {
    if (!s || !s->policy.ready || !valid_mode(mode) || !a || !prob || !w)
        return -1;
    bool empty = false;
    for (int t = 0; t < s->n; ++t) {
        if (a[t] < 0 || size_t(a[t]) >= s->policy.by_id.size())
            return -1;
        auto x = s->policy.by_id[a[t]];
        empty = empty || x.lo == x.hi;
    }
    if (empty) {
        *prob = 0;
        std::fill_n(w, s->n, 0.0);
        return 0;
    }
    if (s->table)
        *prob = s->table->query(s->policy, a, mode == S85_D, w);
    else
        s->fisher(mode, -1, nullptr, w, a, prob);
    return 0;
}
double s85_bound(int n, s85_mode mode) {
    if (n < 1 || !valid_mode(mode))
        return std::numeric_limits<double>::quiet_NaN();
    if (n <= NMAX)
        return bounds[n];
    if (mode == S85_C)
        return fisher_bound(n);
    const double cap = fisher_bound(n - 1);
    return cap / (1 + cap);
}
}
