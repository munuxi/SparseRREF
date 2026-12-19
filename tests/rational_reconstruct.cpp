// Build with C++20 and the same FLINT flags as main.cpp, adding -I.
#include "sparse_mat.h"
#include <cstdlib>

using namespace SparseRREF;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

static void check_height() {
    sparse_vec<rat_t, int> row;
    for (auto q : {rat_t(-7, 6u), rat_t(1, 6u), rat_t(3, 10u), rat_t(1, 15u)})
        row.push_back(int(row.nnz()), q);
    check(sparse_vec_denominator_lcm(row) == 30 && sparse_vec_height(row) == 35, "scaled maximum");
    rational_height a, b;
    for (int i = 0; i < 4; ++i)
        (i < 2 ? a : b).include(row[i]);
    a.merge(b);
    check(a.peak == 35 && a.den == 30, "merging partial heights");
    check(sparse_vec_height(sparse_vec<rat_t, int>{}) == 1, "empty height");
}

static void check_bounds() {
    // Bound 7. 5/2 has scaled numerator 15 at denominator 6. A new
    // denominator 5 then grows the LCM to 30, beyond the bound itself.
    const int_t mod = 101, bound = reconstruction_bound(mod);
    check(bound == 7, "reconstruction bound");
    rational_reconstruction state;
    for (int a : {17, 53, 20, 41, 0}) {
        rat_t q, expected;
        state.next(q, a, mod, bound);
        check(state.ok && Flint::rational_reconstruct(expected, a, mod) && q == expected,
              "reconstruction differs from FLINT");
    }
    check(state.height.den == 30 && state.height.peak == 75, "running height");
    rat_t q;
    state.next(q, 8, mod, bound);
    check(!state.ok, "accepted a residue with no bounded reconstruction");
}

static void check_rref(size_t threads, ulong bits) {
    rref_option_t opt;
    opt->method = 1;
    opt->pool.reset(threads);
    opt->pool.set_cleanup_func([] { flint_cleanup(); });
    sparse_mat<rat_t, int> m(12, 15);
    for (int i = 0; i < 12; ++i) {
        const int_t d = (int_t(1) << bits) + (i % 2 ? 1 : 3);
        m[i].push_back(i, rat_t(1));
        m[i].push_back(12, rat_t(int_t(-1), d));
        m[i].push_back(13, rat_t(int_t(2), d));
        m[i].push_back(14, rat_t(3));
    }
    const auto expected = m;
    const auto pivots = sparse_mat_rref_reconstruct(m, opt);
    check(!pivots.empty() && !opt->abort && m.nnz() == expected.nnz(), "rational RREF");
    for (size_t i = 0; i < m.nrow; ++i) {
        check(m[i].nnz() == expected[i].nnz(), "row length");
        for (size_t j = 0; j < m[i].nnz(); ++j)
            check(m[i](j) == expected[i](j) && m[i][j] == expected[i][j], "wrong rational entry");
    }
}

int main() {
    Flint::set_memory_functions();
    check_height();
    check_bounds();
    check_rref(1, 5);
    check_rref(1, 72);
    check_rref(4, 72);
    flint_cleanup_master();
    std::cout << "PASS common denominators, heights and rational RREF\n";
}
