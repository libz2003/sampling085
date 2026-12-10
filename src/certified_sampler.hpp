#pragma once
#include "random.hpp"
#include <memory>
#include <vector>

namespace sampling085 {
class CertifiedSampler {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    CertifiedSampler(int n, Random &rng);
    ~CertifiedSampler();
    // ids contains positive actions in descending target-value order.
    void prepare(const float *p, int size, std::vector<int> ids);
    int draw(int mode, int first, int32_t *a, double *w);
    int query(int mode, const int32_t *a, double *q, double *w);
};
} // namespace sampling085
