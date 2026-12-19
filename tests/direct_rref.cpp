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

template<class T, class I>
static void check_singleton_replay(const field_t& F, rref_option_t opt) {
    sparse_mat<T, I> mat(5, 4);
    mat[0].push_back(0, T(10)); // Outside the view, competing with row 1.
    mat[1].push_back(0, T(2));
    mat[2].push_back(0, T(1));
    mat[2].push_back(1, T(3));  // Becomes a singleton in the second round.
    for (I c = 0; c < 4; ++c) mat[3].push_back(c, T(1));
    mat[4].push_back(2, T(1));  // Outside the view, competing with a later pivot.
    auto expected = mat;
    sparse_mat_subview<T, I> view(expected, {1, 2, 3});
    const auto p = sparse_mat_rref_forward(view, F, opt);
    check(p.size() == 2 && p[0].size() == 2 && p[0][0].r == 1 && p[0][1].r == 2,
          "missing singleton rounds");
    triangular_solver_2(expected, p, F, opt);
    for (bool clear : {false, true}) {
        auto actual = mat;
        sparse_mat_direct_rref(actual, p, F, opt, clear);
        check(!opt->abort, "aborted singleton replay");
        for (int r : {1, 2, 3})
            check(actual[r] == expected[r], "changed a supplied pivot during replay");
        for (int r : {0, 4})
            check(clear ? actual[r].nnz() == 0 : actual[r] == mat[r], "row outside the view");
    }
}

template <typename T, typename I>
static void check_fill(const field_t& F, rref_option_t opt) {
    // The pivot order 3,1,5,0 is deliberately different from column order.
    const std::vector<std::vector<pivot_t<I>>> pivots = {
        {}, {{0,3}, {1,1}, {2,5}, {3,0}}, {}, {{4,4}, {5,2}, {6,6}}, {{7,8}}
    };
    sparse_mat<T,I> mat(9, 9);
    auto add = [&](size_t r, std::initializer_list<I> cols) {
        for (auto c : cols) mat[r].push_back(c, T(1));
    };
    add(0, {0,1,3});
    add(1, {0,1,5});
    add(2, {0,5});
    add(3, {0,7});
    mat[3][0] = T(2);
    add(4, {3,4});       // Pivot 0 appears, cancels, then appears again.
    add(5, {0,2,5});     // Pivot 0 cancels before its turn.
    add(6, {0,1,3,5,6}); // Every pivot in the first batch is present.
    add(7, {6,8});       // No hit until the second nonempty batch.
    add(8, {7});         // Outside the supplied pivots.

    const T half = scalar_inv(T(2), F);
    const T neg = scalar_neg(half, F);
    auto part = mat;
    schur_helper_buffer<T,I> scratch(opt->pool.get_thread_count(), mat.ncol);
    const auto combined = sparse_mat_direct_rref_part(part, pivots, F, opt, scratch);
    check(combined.size() == 8 && combined[0].c == 3 && combined[7].c == 8, "combined pivot order");
    for (bool back : {false, true}) {
        auto m = mat;
        opt->is_back_sub = back;
        sparse_mat_direct_rref(m, pivots, F, opt, back);
        check(!opt->abort, "aborted direct elimination");
        check(m[4].nnz() == 2 && m[4](0) == 4 && m[4](1) == 7 && m[4][1] == half, "reactivation");
        check(m[5].nnz() == 1 && m[5](0) == 2 && m[5][0] == 1, "cancellation");
        check(m[6].nnz() == 2 && m[6](0) == 6 && m[6](1) == 7 && m[6][1] == half, "dense batch");
        check(m[7].nnz() == 2 && m[7](0) == 7 && m[7][0] == neg && m[7](1) == 8, "late hit");
        check(back ? m[8].nnz() == 0 : m[8] == mat[8], "nonpivot row");
        if (back)
            check(m[0].nnz() == 2 && m[0](0) == 3 && m[0](1) == 7 && m[0][1] == neg, "back substitution");
        else
            check(m.rows == part.rows, "standalone partial elimination");
    }

    // Replay row 7 against the normalized pivot rows, checking the skip positions.
    const auto order = direct_pivot_order(mat.ncol, pivots);
    schur_helper<T,I> helper(scratch, 0);
    part[7] = mat[7];
    check(schur_complete_sparse(part, 7, pivots[1], order, F, helper) == 6 && part[7] == mat[7],
          "miss must return the first future pivot without changing the row");
    check(schur_complete_sparse(part, 7, pivots[3], order, F, helper) == 0,
          "a changed row must be checked again");
    check(schur_complete_sparse(part, 8, pivots[1], order, F, helper) == SIZE_MAX,
          "no future pivot");
}

static void check_group(rref_option_t opt) {
    // The first two batches cross the 4096-pivot grouping threshold. Eliminating
    // column 0 in the last row creates a hit in the second batch of the group.
    const field_t F(FIELD_Fp, 101);
    sparse_mat<ulong, int> m(4098, 4099);
    std::vector<std::vector<pivot_t<int>>> pivots(4);
    for (int r = 0; r < 4098; ++r) {
        m[r].push_back(r, 1);
        pivots[r == 0 ? 1 : r == 4097 ? 3 : 2].push_back({r,r});
    }
    m[0].push_back(1, 1);
    m[1].push_back(4098, 1);
    m[4097].push_back(0, 1);
    opt->is_back_sub = false;
    sparse_mat_direct_rref(m, pivots, F, opt);
    const auto& last = m[4097];
    check(!opt->abort && last.nnz() == 2 && last(0) == 4097 && last(1) == 4098 &&
          last[0] == 1 && last[1] == 1, "fill across grouped batches");
}

int main() {
    Flint::set_memory_functions();
    for (size_t threads : {1, 4}) {
        rref_option_t opt;
        opt->pool.reset(threads);
        opt->pool.set_cleanup_func([] { flint_cleanup(); });
        for (int method : {0, 1}) {
            opt->method = method;
            check_singleton_replay<ulong, int>(field_t(FIELD_Fp, 101), opt);
            check_singleton_replay<rat_t, uint32_t>(field_t(FIELD_QQ), opt);
        }
        opt->eliminate_one_nnz = false;
        check_fill<ulong, int>(field_t(FIELD_Fp, 101), opt);
        check_fill<rat_t, uint32_t>(field_t(FIELD_QQ), opt);
        check_group(opt);
    }
    flint_cleanup_master();
    std::cout << "PASS direct RREF pivot order, fill-in, cancellation and grouped batches\n";
}
