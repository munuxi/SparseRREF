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

static void check_late_mismatch(bool deferred) {
    // The middle entry looks like -3/5 for three primes, then disagrees at 109.
    const int_t prefix = 101 * 103 * 107;
    const std::array<rat_t, 3> exact = {rat_t(1), rat_t(prefix - 3, int_t(5)), rat_t(-2, 7u)};
    std::array<rat_t, 3> q;
    std::array<int_t, 3> reference;
    rational_reconstruction_row row{0, {}, {}};
    int_t mod = 1;
    for (ulong p : {101, 103, 107, 109, 113, 127, 131, 137}) {
        const field_t F(FIELD_Fp, p);
        const int_t next = mod * p;
        const crt_ui_stream_t crt(mod, p);
        std::array<ulong, 3> a;
        for (size_t j = 0; j < q.size(); ++j) {
            a[j] = exact[j] % F.mod;
            reference[j] = p == 101 ? int_t(a[j]) : CRT(reference[j], mod, a[j], p);
        }
        // A failed row earlier in the block defers reconstruction, never verification or CRT.
        const bool attempt = !deferred || p < 107 || p > 113;
        row.update(q, a, next, reconstruction_bound(next), p == 101 ? nullptr : &crt, attempt);
        if (p <= 107)
            check(row.residues.empty() && q[1] == rat_t(-3, 5u), "premature candidate");
        if (p == 109) {
            check(!crt.matches(rat_t(1, 109u), 0), "noninvertible denominator");
            check(row.residues.size() == q.size() &&
                  std::equal(reference.begin(), reference.end(), row.residues.begin()), "lost CRT history");
        }
        mod = next;
    }
    check(row.residues.empty() && q == exact, "reconstruction after mismatch");
}

static void check_rref(size_t threads, ulong bits) {
    rref_option_t opt;
    opt->method = 1;
    opt->pool.reset(threads);
    opt->pool.set_cleanup_func([] { flint_cleanup(); });
    sparse_mat<rat_t, int> m(13, 15);
    for (int i = 0; i < 12; ++i) {
        const int_t d = (int_t(1) << bits) + (i % 2 ? 1 : 3);
        m[i].push_back(i, rat_t(1));
        m[i].push_back(12, rat_t(int_t(-1), d));
        m[i].push_back(13, rat_t(int_t(2), d));
        m[i].push_back(14, rat_t(3));
    }
    const auto expected = m;
    m[12] = m[0]; // The dependent row must stay empty across subsequent primes.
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
    check_late_mismatch(false);
    check_late_mismatch(true);
    check_rref(1, 5);
    check_rref(1, 72);
    check_rref(4, 72);
    flint_cleanup_master();
    std::cout << "PASS common denominators, heights and rational RREF\n";
}
