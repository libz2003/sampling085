// Prove positivity on every five-element principal submatrix using integers.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

using I = std::int64_t;
using W = __int128_t;
using Matrix = std::vector<std::vector<I>>;
constexpr I limit = I(1) << 40;

static W ceil_ratio(W a, I b) {
    return a / b + (a % b > 0);
}

static bool smaller_form(const Matrix& a, Matrix& z, int i, int remaining) {
    const I pivot = a[i][i];
    if (pivot <= 0) return false;
    const int k = static_cast<int>(a.size());
    for (int j = i+1; j < k; ++j) {
        for (int l = j; l < k; ++l) {
            // On each remaining support the exact Schur complement minus
            // this form has off-diagonal magnitudes < 1 and diagonal >= r.
            W entry = W(a[j][l]) - ceil_ratio(W(a[i][j])*a[i][l], pivot);
            if (j == l) entry -= remaining;
            if (entry < -limit || entry > limit) return false;
            z[j][l] = z[l][j] = static_cast<I>(entry);
        }
    }
    return true;
}

static bool check(const Matrix& a, std::uint64_t& count) {
    const int k = static_cast<int>(a.size());
    Matrix b(k, std::vector<I>(k)), c = b;
    for (int i = 0; i < k-4; ++i) {
        if (!smaller_form(a, b, i, 4)) return false;
        for (int j = i+1; j < k-3; ++j) {
            if (!smaller_form(b, c, j, 3)) return false;
            for (int h = j+1; h < k-2; ++h) {
                const I d = c[h][h];
                if (d <= 0) return false;
                for (int l = h+1; l < k-1; ++l) {
                    const I e = c[l][l], u = c[h][l];
                    const W minor2 = W(d)*e-W(u)*u;
                    if (minor2 <= 0) return false;
                    for (int t = l+1; t < k; ++t) {
                        const I p = c[h][t], q = c[l][t];
                        // Each entry is at most 2^40 in magnitude. The full
                        // cubic expression has magnitude < 6*2^120 < 2^127.
                        const W minor3 = minor2*c[t][t] - W(d)*q*q - W(e)*p*p
                                         + W(2)*u*p*q;
                        if (minor3 <= 0) {
                            std::cerr << "failed support " << i << ' ' << j << ' '
                                      << h << ' ' << l << ' ' << t << '\n';
                            return false;
                        }
                        ++count;
                    }
                }
            }
        }
    }
    return true;
}

int main() {
    int k;
    if (!(std::cin >> k) || k < 5 || k > 256) return 2;
    Matrix a(k, std::vector<I>(k));
    for (auto& row : a)
        for (I& v : row)
            if (!(std::cin >> v) || v < -limit || v > limit) return 2;
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < i; ++j)
            if (a[i][j] != a[j][i]) return 2;
    std::uint64_t count = 0;
    if (!check(a, count)) return 1;
    std::cout << count << '\n';
}
