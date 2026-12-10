#pragma once
#include "certified_rows.hpp"

namespace sampling085::certified {
constexpr uint64_t chain_unit = UINT64_C(1) << 54;

struct Basis {
    U128 den;
    std::vector<U128> matrix, cdf;
};
inline std::vector<Basis> read_bases(int k) {
    auto rec = Record::lookup(4000 + k);
    std::vector<Basis> bases(k);
    for (auto &base : bases) {
        base.den = rec.number<U128>();
        base.matrix.resize(k * k);
        base.cdf.resize(k * k);
        for (int a = 0; a < k; ++a)
            for (int b = 0; b <= a; ++b)
                base.matrix[a * k + b] = base.matrix[b * k + a] = rec.number<U128>();
        for (int a = 0; a < k; ++a) {
            auto begin = base.matrix.begin() + a * k;
            std::partial_sum(begin, begin + k, base.cdf.begin() + a * k);
        }
    }
    return bases;
}
struct Node {
    uint64_t mean;
    std::vector<int64_t> offset;
    bool varying;
    Node(Record &r, int k) : mean(r.number()), offset(k) {
        const auto kind = r.number();
        if (kind == 2) {
            for (auto &x : offset)
                x = r.signed64();
            varying = true; // the published explicit vector selects the sum grouping
        } else {
            const int64_t u = r.signed64(), o = kind ? r.signed64() : 0, e = kind ? r.signed64() : 0;
            varying = kind || u;
            for (int i = 0; i < k; ++i) {
                int t = 1 - k + 2 * i;
                offset[i] = t * u + t * (k * k - t * t) * o + (3 * t * t - k * k + 1) * e;
            }
        }
    }
};
template <class R> class Transition {
    int k;
    const Basis *low, *high;
    Big numerator, denominator, coef0, coef1;
    bool both, use_right;
    std::vector<R> edges;
    std::vector<uint64_t> weights;
    std::vector<double> log_prob;
    int group(int a, int b) const {
        return both ? a + b : use_right ? b : a;
    }

public:
    Transition(const Node &from, const Node &to, const std::vector<Basis> &bases, Record &rec)
        : k(int(bases.size())), both(from.varying && to.varying), use_right(to.varying) {
        int upper = int(rec.number());
        numerator = rec.number<Big>();
        denominator = rec.number<Big>();
        high = &bases[upper];
        low = &bases[upper && numerator != denominator ? upper - 1 : upper];
        coef0 = (denominator - numerator) * big128(high->den);
        coef1 = numerator * big128(low->den);
        const Big den = denominator * big128(low->den) * big128(high->den);
        const int groups = both ? 2 * k - 1 : k;
        std::vector<U256> left(groups), right(groups);
        weights.resize(k * k);
        log_prob.resize(k * k);
        const double mix0 =
            static_cast<double>(denominator - numerator) / static_cast<double>(denominator);
        const double mix1 = static_cast<double>(numerator) / static_cast<double>(denominator);
        for (int a = 0; a < k; ++a)
            for (int b = 0; b < k; ++b) {
                const int at = a * k + b, g = group(a, b);
                const int64_t w = int64_t(to.mean - from.mean) + to.offset[b] - from.offset[a];
                const auto l = low->matrix[at], r = high->matrix[at];
                double p =
                    mix0 * (double(l) / double(low->den)) + mix1 * (double(r) / double(high->den));
                if (p && w < 0)
                    throw std::runtime_error("negative transition weight");
                weights[at] = p ? uint64_t(w) : 0;
                log_prob[at] = p ? std::log(p) : impossible;
                left[g] += U256(big128(l)) * weights[at];
                right[g] += U256(big128(r)) * weights[at];
            }
        const Big norm = den * k, unit = norm * chain_unit;
        Big cumulative = norm * from.mean;
        edges.push_back(R::ratio(from.mean, chain_unit));
        for (int g = 0; g < groups; ++g) {
            cumulative += coef0 * Big(left[g]) + coef1 * Big(right[g]);
            edges.push_back(R::ratio(cumulative, unit));
        }
        if (cumulative != norm * to.mean)
            throw std::runtime_error("invalid transition mass");
    }
    int sample_state(int state, Random &rng) const {
        const auto *base =
            (numerator == denominator || random_below(denominator, rng) < numerator) ? high : low;
        auto begin = base->cdf.begin() + k * state;
        return int(std::upper_bound(begin, begin + k, below128(rng, base->den)) - begin);
    }
    int sample(int a, int b, const CDF<R> &p, Random &rng) const {
        int j = group(a, b);
        return p.label(between(edges[j], edges[j + 1], rng));
    }
    std::pair<int, int> anchor(const R &x, Random &rng) const {
        int g = int(std::upper_bound(edges.begin(), edges.end(), x) - edges.begin()) - 1;
        std::vector<Big> prefix;
        std::vector<std::pair<int, int>> states;
        Big total;
        for (int a = 0; a < k; ++a)
            for (int b = 0; b < k; ++b)
                if (group(a, b) == g) {
                    const int at = a * k + b;
                    Big amount = (coef0 * big128(low->matrix[at]) + coef1 * big128(high->matrix[at])) *
                                 weights[at];
                    if (amount != 0) {
                        total += amount;
                        prefix.push_back(total);
                        states.emplace_back(a, b);
                    }
                }
        if (states.empty())
            throw std::runtime_error("empty transition anchor");
        auto pick = random_below(total, rng);
        return states[std::upper_bound(prefix.begin(), prefix.end(), pick) - prefix.begin()];
    }
    struct Entry {
        int a, b;
        double logp, w;
    };
    std::vector<Entry> emission(int label, const CDF<R> &p) const {
        const auto &lo = p.edge[label], &hi = p.edge[label + 1];
        std::vector<double> ll(edges.size() - 1);
        for (size_t j = 0; j < ll.size(); ++j) {
            const double v = portion(edges[j], edges[j + 1], lo, hi);
            ll[j] = v == 1 ? 0 : v ? std::log(v) : impossible;
        }
        std::vector<Entry> out;
        for (int a = 0; a < k; ++a)
            for (int b = 0; b < k; ++b) {
                const int at = k * a + b;
                double e = ll[group(a, b)];
                if (e != impossible && log_prob[at] != impossible)
                    out.push_back({a, b, log_prob[at] + e, double(weights[at]) / chain_unit});
            }
        return out;
    }
};

template <class R> class Chain {
    int m, k;
    std::vector<Basis> bases;
    std::vector<Transition<R>> ts;
    std::vector<R> edges;
    std::unique_ptr<Rows<R>> tail;

public:
    explicit Chain(int n) {
        auto rec = Record::lookup(n);
        m = int(rec.number());
        k = int(rec.number());
        const int tail_key = int(rec.number()), size = int(rec.number());
        bases = read_bases(k);
        std::vector<Node> nodes;
        for (int i = 0; i < size; ++i) {
            nodes.emplace_back(rec, k);
            edges.push_back(R::ratio(nodes.back().mean, chain_unit));
        }
        std::vector<uint64_t> ys;
        for (auto off : nodes.front().offset)
            ys.push_back(int64_t(nodes.front().mean) + off);
        tail = std::make_unique<Rows<R>>(1000 + tail_key, ys, chain_unit, tail_key >= 2000);
        ts.reserve(size - 1);
        for (int i = 0; i < size - 1; ++i)
            ts.emplace_back(nodes[i], nodes[i + 1], bases, rec);
    }
    void draw(const CDF<R> &p, const CDF<R> &reverse, Random &rng, int first, const R &x,
              int *out) const {
        const int count = int(ts.size()), top = int(p.edge.size()) - 2;
        std::vector<int> states(count + 1);
        Selection left, right;
        int start = 0, stop = 0, forced = -1;
        if (first < 0)
            states[0] = int(rng.below(k));
        else {
            const int i = int(std::upper_bound(edges.begin(), edges.end(), x) - edges.begin()) - 1;
            if (i < 0)
                std::tie(states[0], left) = tail->anchor(x, rng);
            else if (i == count) {
                int st;
                std::tie(st, right) = tail->anchor(R(1) - x, rng);
                states[count] = k - 1 - st;
                start = stop = count;
            } else {
                std::tie(states[i], states[i + 1]) = ts[i].anchor(x, rng);
                start = forced = i;
                stop = i + 1;
            }
        }
        for (int i = start - 1; i >= 0; --i)
            states[i] = ts[i].sample_state(states[i + 1], rng);
        for (int i = stop; i < count; ++i)
            states[i + 1] = ts[i].sample_state(states[i], rng);
        tail->draw(states[0], p, rng, out, left, first);
        for (int i = 0; i < count; ++i)
            out[m + i] = i == forced ? first : ts[i].sample(states[i], states[i + 1], p, rng);
        int *end = out + m + count;
        tail->draw(k - 1 - states[count], reverse, rng, end, right, top - first);
        std::reverse(end, end + m);
        for (int i = 0; i < m; ++i)
            end[i] = top - end[i];
    }
    Evidence evidence(const int *t, const CDF<R> &p, const CDF<R> &reverse) const {
        const int len = int(ts.size()), top = int(p.edge.size()) - 2;
        std::vector<int> reflected(m);
        for (int j = 0; j < m; ++j)
            reflected[j] = top - t[2 * m + len - 1 - j];
        auto left = tail->evidence(t, p), right = tail->evidence(reflected.data(), reverse);
        std::reverse(right.begin(), right.end());
        std::vector<std::vector<typename Transition<R>::Entry>> matrices;
        // Per-state log sums keep posteriors defined even when the joint underflows a double.
        std::vector<std::vector<double>> fw(len + 1, std::vector<double>(k));
        std::vector<double> back(k);
        for (int a = 0; a < k; ++a) {
            fw[0][a] = left[a].logp - std::log(k);
            back[a] = right[a].logp;
        }
        for (int i = 0; i < len; ++i) {
            matrices.push_back(ts[i].emission(t[m + i], p));
            if (matrices.back().empty())
                return {};
            std::vector<LogSum> v(k);
            for (const auto &e : matrices.back())
                v[e.b].add(fw[i][e.a] + e.logp);
            for (int b = 0; b < k; ++b)
                fw[i + 1][b] = v[b].log();
        }
        LogSum prob;
        for (int a = 0; a < k; ++a)
            prob.add(fw[len][a] + back[a]);
        if (!prob.count)
            return {};
        Evidence result{prob.log(), std::vector<double>(2 * m + len, 0)};
        for (int a = 0; a < k; ++a)
            if (right[a].logp != impossible) {
                const double posterior = std::exp(fw[len][a] + right[a].logp - prob.top) / prob.count;
                for (int j = 0; j < m; ++j)
                    result.w[m + len + j] += posterior * right[a].w[m - 1 - j];
            }
        for (int i = len - 1; i >= 0; --i) {
            std::vector<LogSum> v(k);
            double mean = 0, mass = 0;
            for (const auto &e : matrices[i]) {
                const double suffix = e.logp + back[e.b];
                v[e.a].add(suffix);
                const double z = std::exp(fw[i][e.a] + suffix - prob.top);
                mean += z * e.w;
                mass += z;
            }
            result.w[m + i] = mean / mass;
            for (int a = 0; a < k; ++a)
                back[a] = v[a].log();
        }
        for (int a = 0; a < k; ++a)
            if (left[a].logp != impossible) {
                const double posterior = std::exp(fw[0][a] + back[a] - prob.top) / prob.count;
                for (int j = 0; j < m; ++j)
                    result.w[j] += posterior * left[a].w[j];
            }
        return result;
    }
};
} // namespace sampling085::certified
