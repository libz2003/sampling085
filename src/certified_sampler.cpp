#include "certified_sampler.hpp"
#include "certified_chain.hpp"
#include "certified_grid.hpp"
#include "certified_order.hpp"
#include "sampling085.h"
#include <type_traits>

namespace sampling085 {
using namespace certified;
namespace {
struct Core {
    virtual ~Core() = default;
    virtual bool precise() const = 0;
    virtual void prepare(const Masses &p) = 0;
    virtual int codes() const = 0;
    virtual int generate(Random &rng, int first, std::vector<int> &t) = 0;
    virtual Evidence evidence(const std::vector<int> &t, int code) = 0;
};
template <class R> class TypedCore final : public Core {
    int n;
    std::unique_ptr<CDF<R>> p, reverse;
    std::unique_ptr<Rows<R>> rows;
    std::unique_ptr<Chain<R>> chain;
    std::unique_ptr<Grids<R>> grid;

public:
    explicit TypedCore(int size) : n(size) {
        if (n <= 82)
            rows = std::make_unique<Rows<R>>(n, std::vector<uint64_t>{1}, 1);
        else if (n <= 658)
            chain = std::make_unique<Chain<R>>(n);
        else
            grid = std::make_unique<Grids<R>>(n);
    }
    bool precise() const override {
        return std::is_same_v<R, Precise>;
    }
    void prepare(const Masses &m) override {
        p = std::make_unique<CDF<R>>(m, false);
        if (!rows)
            reverse = std::make_unique<CDF<R>>(m, true);
    }
    int codes() const override {
        return grid ? grid->num_codes() : 1;
    }
    int generate(Random &rng, int first, std::vector<int> &t) override {
        const int code = grid ? grid->choose(rng) : 0;
        R x = first < 0 ? R(0) : between(p->edge[first], p->edge[first + 1], rng);
        if (rows) {
            Selection sel = first < 0 ? Selection{} : rows->anchor(x, rng).second;
            rows->draw(0, *p, rng, t.data(), sel, first);
        } else if (chain)
            chain->draw(*p, *reverse, rng, first, x, t.data());
        else
            grid->draw(code, *p, *reverse, rng, first, x, t.data());
        return code;
    }
    Evidence evidence(const std::vector<int> &t, int code) override {
        if (rows)
            return rows->evidence(t.data(), *p)[0];
        if (chain)
            return chain->evidence(t.data(), *p, *reverse);
        return grid->evidence(code, t.data(), *p, *reverse);
    }
};
} // namespace
struct CertifiedSampler::Impl {
    int n;
    Random &rng;
    std::vector<int> ids, rank, count;
    std::vector<double> total, marginal;
    std::unique_ptr<Masses> mass;
    std::unique_ptr<Core> core;
    bool bound = false;
    Impl(int size, Random &random) : n(size), rng(random) {}
    void prepare(const float *p, int size, std::vector<int> order) {
        ids = std::move(order);
        rank.assign(size, -1);
        for (size_t j = 0; j < ids.size(); ++j)
            rank[ids[j]] = int(j);
        mass = std::make_unique<Masses>(p, ids);
        if (ids.size() <= size_t(n)) {
            marginal.resize(ids.size());
            auto probabilities = [&](const auto &cuts) {
                const double den = static_cast<double>(cuts.back());
                for (size_t j = 0; j < ids.size(); ++j)
                    marginal[j] = static_cast<double>(cuts[j + 1] - cuts[j]) / den;
            };
            if (!mass->small.empty())
                probabilities(mass->small);
            else
                probabilities(mass->wide);
        }
        count.assign(ids.size(), 0);
        total.assign(ids.size(), 0);
        bound = false;
        if (core && ids.size() > size_t(n) && core->precise() == mass->precise) {
            core->prepare(*mass);
            bound = true;
        }
    }
    void bind() {
        if (bound)
            return;
        if (!core || core->precise() != mass->precise) {
            if (mass->precise)
                core = std::make_unique<TypedCore<Precise>>(n);
            else
                core = std::make_unique<TypedCore<Quick>>(n);
        }
        core->prepare(*mass);
        bound = true;
    }
    std::vector<int> census(int first) const {
        const int spare = n - int(ids.size());
        std::vector<int> t(n, 0);
        std::iota(t.begin() + spare, t.end(), 0);
        if (first >= 0) {
            auto it = t.begin() + (first ? spare + first : 0);
            std::rotate(t.begin(), it, it + 1);
        }
        return t;
    }
    void census_weights(const std::vector<int> &a, double *w) const {
        const double split = marginal[0] / (n - int(ids.size()) + 1);
        for (int i = 0; i < n; ++i)
            w[i] = a[i] ? marginal[a[i]] : split;
    }
    bool score(const std::vector<int> &a, const std::vector<int> &t, int code, int first, double *q,
               double *w) {
        auto e = core->evidence(t, code);
        if (e.logp == impossible)
            return false;
        for (int r : a) {
            count[r] = 0;
            total[r] = 0;
        }
        for (int r : a)
            ++count[r];
        for (int i = 0; i < n; ++i)
            total[t[i]] += e.w[i];
        if (first >= 0 && !total[first])
            return false;
        // For D the joint mass of (ordered ranks, layout, first) is the C mass
        // times the total conditional C weight assigned to the first action.
        if (q)
            *q = std::exp(e.logp + (first >= 0 ? std::log(total[first]) : 0));
        for (int i = 0; i < n; ++i)
            w[i] = total[a[i]] / count[a[i]];
        return true;
    }
};
CertifiedSampler::CertifiedSampler(int n, Random &rng) : impl(std::make_unique<Impl>(n, rng)) {}
CertifiedSampler::~CertifiedSampler() = default;
void CertifiedSampler::prepare(const float *p, int size, std::vector<int> ids) {
    impl->prepare(p, size, std::move(ids));
}
int CertifiedSampler::draw(int mode, int first_id, int32_t *actions, double *w) {
    auto &s = *impl;
    if (first_id >= 0 && (size_t(first_id) >= s.rank.size() || s.rank[first_id] < 0))
        return -1;
    if ((mode & 2) && s.ids.size() < size_t(s.n))
        return S85_INSUFFICIENT_SUPPORT;
    int first = (mode & 1) ? (first_id >= 0 ? s.rank[first_id] : s.mass->choose(s.rng)) : -1;
    std::vector<int> a;
    if (s.ids.size() <= size_t(s.n)) {
        a = s.census(first);
        s.census_weights(a, w);
    } else {
        s.bind();
        std::vector<int> t(s.n);
        const int code = s.core->generate(s.rng, first, t);
        a = TupleOrder(s.n, s.core->codes()).encode(t, code, first, mode & 2);
        if (!s.score(a, t, code, first, nullptr, w))
            return -1;
    }
    for (int i = 0; i < s.n; ++i)
        actions[i] = s.ids[a[i]];
    return 0;
}
int CertifiedSampler::query(int mode, const int32_t *actions, double *q, double *w) {
    auto &s = *impl;
    std::vector<int> a(s.n);
    bool empty = false;
    for (int i = 0; i < s.n; ++i) {
        if (actions[i] < 0 || size_t(actions[i]) >= s.rank.size())
            return -1;
        a[i] = s.rank[actions[i]];
        empty |= a[i] < 0;
    }
    if ((mode & 2) && s.ids.size() < size_t(s.n))
        return S85_INSUFFICIENT_SUPPORT;
    if (!empty) {
        const int first = (mode & 1) ? a[0] : -1;
        if (s.ids.size() <= size_t(s.n)) {
            if (a == s.census(first)) {
                *q = first < 0 ? 1 : s.marginal[first];
                s.census_weights(a, w);
                return 0;
            }
        } else {
            s.bind();
            int code = 0;
            std::vector<int> t;
            if (TupleOrder(s.n, s.core->codes()).decode(a, first, mode & 2, t, code) &&
                s.score(a, t, code, first, q, w))
                return 0;
        }
    }
    *q = 0;
    std::fill_n(w, s.n, 0.0);
    return 0;
}
} // namespace sampling085
