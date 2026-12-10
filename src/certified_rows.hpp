#pragma once
#include "certified_data.hpp"
#include <memory>
#include <numeric>

namespace sampling085::certified {
inline U128 below128(Random &rng, U128 total) {
    if (total <= UINT64_MAX)
        return rng.below(uint64_t(total));
    U128 pick;
    do {
        pick = U128(rng.below(uint64_t((total - 1) >> 64) + 1)) << 64;
        pick |= rng.word();
    } while (pick >= total);
    return pick;
}
struct Selection {
    int row = -1, slot = -1;
};
struct BinSlot {
    int cell;
    uint64_t rem, weight;
};
struct Row {
    uint64_t prior;
    double log_prior;
    std::vector<BinSlot> slots;
};
struct AnchorEntry {
    U128 end;
    Selection at;
};
struct RowState {
    std::vector<Row> rows;
    std::vector<uint64_t> prior_cdf;
    std::vector<std::vector<AnchorEntry>> by_cell;
    std::vector<U128> cell_mass;
    uint64_t prior_total = 0;
    void index(int cells, uint64_t offset) {
        by_cell.resize(cells);
        cell_mass.assign(cells, 0);
        for (int i = 0; i < int(rows.size()); ++i) {
            Row &r = rows[i];
            prior_cdf.push_back(prior_total += r.prior);
            for (int h = 0; h < int(r.slots.size()); ++h) {
                const auto &s = r.slots[h];
                auto add = [&](int j, uint64_t chance) {
                    const U128 amount = U128(r.prior) * s.weight * chance;
                    if (amount)
                        by_cell[j].push_back({cell_mass[j] += amount, {i, h}});
                };
                add(s.cell, offset - s.rem);
                if (s.rem)
                    add(s.cell + 1, s.rem);
            }
        }
        for (auto &r : rows)
            r.log_prior = std::log(double(r.prior) / prior_total);
    }
    Selection select(int j, Random &rng) const {
        const auto &list = by_cell[j];
        const auto pick = below128(rng, cell_mass[j]);
        return std::upper_bound(list.begin(), list.end(), pick,
                                [](U128 x, const AnchorEntry &a) { return x < a.end; })
            ->at;
    }
};
struct RowData {
    int slots, cells;
    uint64_t offset, weight_total;
    std::vector<RowState> states;
    explicit RowData(int key) {
        auto rec = Record::lookup(key);
        slots = int(rec.number());
        cells = int(rec.number());
        offset = rec.number();
        weight_total = rec.number();
        const bool reflect = rec.number() != 0;
        states.resize(rec.number());
        for (auto &state : states) {
            const int count = int(rec.number());
            state.rows.reserve(count * (1 + reflect));
            for (int j = 0; j < count; ++j) {
                Row r{rec.number(), 0, {}};
                for (int h = 0; h < slots; ++h) {
                    const auto z = rec.number(), w = rec.number();
                    r.slots.push_back({int(z / offset), z % offset, w});
                }
                state.rows.push_back(std::move(r));
            }
            if (reflect)
                for (int j = 0; j < count; ++j) {
                    Row r = state.rows[j];
                    std::reverse(r.slots.begin(), r.slots.end());
                    for (auto &s : r.slots) {
                        const uint64_t z = (cells - 1 - s.cell) * offset - s.rem;
                        s.cell = int(z / offset);
                        s.rem = z % offset;
                    }
                    state.rows.push_back(std::move(r));
                }
            state.index(cells, offset);
        }
    }
};

struct Span {
    int first, last;
    double head, tail;
    double at(int j) const {
        if (j < first || j > last)
            return 0;
        if (j == first)
            return head;
        return j == last ? tail : 1;
    }
};

template <class R> class Rows {
    RowData data;
    bool dilated;
    std::vector<R> levels, edges, knots, quantiles;
    std::vector<std::vector<Big>> phase_cdf;
    R extent;
    int state_index(int st) const {
        return data.states.size() == 1 ? 0 : st;
    }
    R physical(const R &x) const {
        size_t i = std::upper_bound(knots.begin(), knots.end(), x) - knots.begin() - 1;
        if (i + 1 == knots.size())
            return extent;
        return quantiles[i] +
               (x - knots[i]) * (quantiles[i + 1] - quantiles[i]) / (knots[i + 1] - knots[i]);
    }
    R inverse(const R &s) const {
        if (!(s < extent))
            return knots.back();
        size_t i = std::upper_bound(quantiles.begin(), quantiles.end(), s) - quantiles.begin() - 1;
        return knots[i] +
               (s - quantiles[i]) * (knots[i + 1] - knots[i]) / (quantiles[i + 1] - quantiles[i]);
    }
    R local(const R &x, int st) const {
        if (!(x < extent))
            return R(1);
        return dilated ? std::min(R(1), inverse(x) / levels[st]) : x / extent;
    }
    R global(const R &u, int st) const {
        return dilated ? physical(u * levels[st]) : u * extent;
    }
    Span span(const R &lo, const R &hi) const {
        if (!(lo < hi))
            return {1, 0, 0, 0};
        const int first = int(std::upper_bound(edges.begin(), edges.end(), lo) - edges.begin()) - 1;
        const int last = int(std::lower_bound(edges.begin(), edges.end(), hi) - edges.begin()) - 1;
        if (first > last || first < 0 || last >= data.cells)
            return {1, 0, 0, 0};
        return {first, last, portion(edges[first], edges[first + 1], lo, hi),
                portion(edges[last], edges[last + 1], lo, hi)};
    }

public:
    // The level numerators have a common denominator. Joint tail tables share
    // physical cells whose lengths are the expected weighted masses across phases.
    Rows(int key, const std::vector<uint64_t> &ys, uint64_t denominator, bool dilation = false)
        : data(key), dilated(dilation) {
        for (auto y : ys)
            levels.push_back(R::ratio(y, denominator));
        Big sum;
        for (auto y : ys)
            sum += y;
        extent = R::ratio(sum, Big(denominator) * ys.size());
        std::vector<Big> mass(data.cells);
        if (data.states.size() > 1)
            phase_cdf.resize(data.cells);
        for (size_t s = 0; s < data.states.size(); ++s)
            for (int j = 0; j < data.cells; ++j) {
                mass[j] +=
                    big128(data.states[s].cell_mass[j]) * (data.states.size() > 1 ? ys[s] : uint64_t(1));
                if (!phase_cdf.empty())
                    phase_cdf[j].push_back(mass[j]);
            }
        Big total = std::accumulate(mass.begin(), mass.end(), Big(0)), cum;
        edges.emplace_back(0);
        for (const auto &amount : mass) {
            cum += amount;
            edges.push_back(R::ratio(cum, total));
        }
        if (dilated) {
            auto sorted = ys;
            std::sort(sorted.begin(), sorted.end());
            sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
            knots.emplace_back(0);
            quantiles.emplace_back(0);
            for (uint64_t y : sorted) {
                Big q;
                for (uint64_t z : ys)
                    q += std::min(y, z);
                knots.push_back(R::ratio(y, denominator));
                quantiles.push_back(R::ratio(q, Big(denominator) * ys.size()));
            }
        }
    }
    // Grid tails can have an 80-bit extent. The stored row probabilities are
    // normalized on [0,1], so only the outer scale needs replacing.
    void set_extent(const R &a) {
        extent = a;
        levels[0] = a;
    }
    void draw(int st, const CDF<R> &p, Random &rng, int *out, Selection selected = {},
              int first = -1) const {
        const auto &state = data.states[state_index(st)];
        int r = selected.row;
        if (r < 0)
            r = int(std::upper_bound(state.prior_cdf.begin(), state.prior_cdf.end(),
                                     rng.below(state.prior_total)) -
                    state.prior_cdf.begin());
        const auto &slots = state.rows[r].slots;
        for (int t = 0; t < data.slots; ++t) {
            if (t == selected.slot) {
                out[t] = first;
                continue;
            }
            const auto &s = slots[t];
            const int j = s.cell + (s.rem && rng.below(data.offset) < s.rem);
            out[t] = p.label(global(between(edges[j], edges[j + 1], rng), st));
        }
    }
    std::pair<int, Selection> anchor(const R &x, Random &rng) const {
        const int k = int(levels.size());
        int st = 0;
        if (dilated) {
            const R v = inverse(x);
            std::vector<int> active;
            for (int i = 0; i < k; ++i)
                if (v < levels[i])
                    active.push_back(i);
            if (active.empty())
                throw std::runtime_error("empty tail anchor");
            st = active[rng.below(active.size())];
        } else if (data.states.size() == 1) {
            st = int(rng.below(k));
        } else {
            const auto j = std::upper_bound(edges.begin(), edges.end(), local(x, 0)) - edges.begin() - 1;
            if (j < 0 || j >= data.cells)
                throw std::runtime_error("invalid joint anchor");
            // Given a joint-tail cell, a phase has probability proportional to
            // its integer cell mass times its level numerator.
            const auto &prefix = phase_cdf[j];
            st = int(std::upper_bound(prefix.begin(), prefix.end(), random_below(prefix.back(), rng)) -
                     prefix.begin());
        }
        const int j =
            int(std::upper_bound(edges.begin(), edges.end(), local(x, st)) - edges.begin()) - 1;
        if (j < 0 || j >= data.cells)
            throw std::runtime_error("invalid anchor cell");
        return {st, data.states[state_index(st)].select(j, rng)};
    }
    std::vector<Evidence> evidence(const int *labels, const CDF<R> &p) const {
        std::vector<Evidence> result;
        const bool shared = data.states.size() == 1 && !dilated;
        for (int st = 0; st < (shared ? 1 : int(levels.size())); ++st) {
            const auto &state = data.states[state_index(st)];
            std::vector<Span> spans;
            for (int t = 0; t < data.slots; ++t)
                spans.push_back(span(local(p.edge[labels[t]], st), local(p.edge[labels[t] + 1], st)));
            std::vector<double> logs(state.rows.size(), impossible);
            LogSum total;
            for (size_t i = 0; i < state.rows.size(); ++i) {
                const Row &r = state.rows[i];
                double prob = r.log_prior;
                for (int t = 0; t < data.slots; ++t) {
                    const auto &s = r.slots[t];
                    const double a = spans[t].at(s.cell);
                    double v = a;
                    if (s.rem) {
                        const double b = spans[t].at(s.cell + 1);
                        if (a != b)
                            v = ((data.offset - s.rem) * a + s.rem * b) / data.offset;
                    }
                    if (!v) {
                        prob = impossible;
                        break;
                    }
                    if (v != 1)
                        prob += std::log(v);
                }
                logs[i] = prob;
                total.add(prob);
            }
            Evidence e{total.log(), std::vector<double>(data.slots, 0)};
            if (total.count) {
                const double scale = levels[st].value() / (total.count * data.weight_total);
                for (size_t i = 0; i < logs.size(); ++i)
                    if (logs[i] != impossible) {
                        const double pr = std::exp(logs[i] - total.top) * scale;
                        for (int t = 0; t < data.slots; ++t)
                            e.w[t] += pr * state.rows[i].slots[t].weight;
                    }
            }
            result.push_back(std::move(e));
        }
        if (shared)
            result.resize(levels.size(), result.front());
        return result;
    }
};
} // namespace sampling085::certified
