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
static sparse_mat<T, I> chain() {
    sparse_mat<T, I> mat(4, 9);
    const std::vector<std::vector<I>> cols{{0, 1}, {0, 3, 4, 5, 6}, {1, 2}, {2, 7, 8}};
    for (size_t r = 0; r < cols.size(); ++r)
        for (I c : cols[r])
            mat[r].push_back(c, T(1));
    return mat;
}

template<class T, class I>
static void check_reduction(const field_t& field, rref_option_t opt) {
    auto mat = chain<T, I>();
    opt->method = 1;
    const auto p = sparse_mat_rref(mat, field, opt);
    // W(2) = 3, W(1) = 2 + 3. At column 0, row 1 costs 5 and row 0 costs 7.
    check(p.size() == 3 && p[0].empty() && p[1].size() == 3 && p[2].size() == 1,
          "unexpected right search batches");
    for (I c = 0; c < 3; ++c)
        check(p[1][c].r == c + 1 && p[1][c].c == c, "wrong recursive row choice");
    check(p[2][0].r == 0 && p[2][0].c == 3, "missing residual pivot");

    const T neg = scalar_neg(T(1), field);
    for (size_t r = 0; r < 4; ++r) {
        const auto& row = mat[r];
        const size_t free_start = r == 0 ? 4 : 1;
        check(row.nnz() == free_start + 2, "unexpected reduced row length");
        for (size_t k = 0; k < free_start; ++k)
            check(row(k) == (r == 0 ? 3 + k : r - 1) && row[k] == T(1), "wrong row prefix");
        for (size_t k = free_start; k < row.nnz(); ++k)
            check(row(k) == 7 + k - free_start && row[k] == (r % 2 ? T(1) : neg),
                  "wrong reduced free entry");
    }
}

template<class T, class I>
static void check_short_row_fill(const field_t& field, rref_option_t opt) {
    sparse_mat<T, I> mat(6, 7);
    for (auto [r, c] : std::vector<pivot_t<I>>{
             {0, 0}, {0, 2}, {1, 1}, {1, 2}, {2, 2}, {2, 5}, {3, 3}, {3, 5},
             {4, 4}, {4, 5}, {5, 0}, {5, 1}, {5, 6}})
        mat[r].push_back(c, T(1));

    // Row 5 initially hits pivots 0 and 1. Both contribute to pivot 2,
    // which must also be eliminated before the next batch.
    opt->method = 1;
    const auto p = sparse_mat_rref_forward(mat, field, opt);
    check(p.size() == 3 && p[1].size() == 5 && p[2].size() == 1 &&
          p[2][0].r == 5 && p[2][0].c == 5, "wrong pivot after short row fill");
    const auto& row = mat[5];
    check(row.nnz() == 2 && row(0) == 5 && row[0] == T(1) &&
          row(1) == 6 && row[1] == scalar_inv(T(2), field), "unprocessed fill-in");
}

static void check_candidates() {
    sparse_mat<ulong, int> mat(4, 6);
    for (int c : {0, 2, 3, 4}) mat[0].push_back(c, 1);
    for (int r : {1, 2})
        for (int c : {0, 1}) mat[r].push_back(c, 1);
    for (int c : {1, 5}) mat[3].push_back(c, 1);
    // Rows 1 and 2 are blocked before column 0 is chosen. All three candidates
    // for column 0 cost 4. Break ties by row length, then original row index.
    for (auto order : {std::vector<size_t>{3, 2, 1, 0}, std::vector<size_t>{3, 1, 2, 0}}) {
        const auto p = pivots_search_right(mat, order);
        check(p.size() == 2 && p[0].c == 0 && p[0].r == 1 && p[1].c == 1 && p[1].r == 3,
              "wrong candidate group, tie break or pivot order");
    }
}

static void check_weights() {
    sparse_mat<ulong, uint32_t> mat(6, 8);
    const std::vector<std::vector<uint32_t>> cols{
        {0, 2, 5}, {0, 4, 5, 6, 7}, {0, 2, 3}, {0, 1, 3}, {0}, {}};
    for (size_t r = 0; r < cols.size(); ++r)
        for (auto c : cols[r]) mat[r].push_back(c, 1);
    const std::vector<size_t> rows{0, 1, 2, 3, 4, 5};
    const int64_t weights[]{-1, INT64_MAX, 1, 1, INT64_MAX, 0, 3, 4};
    const auto p = pivots_search_right(mat, rows, [&](int64_t c) { return weights[c]; });
    check(p.size() == 3 && p[0].c == 5 && p[0].r == 1 && p[1].c == 2 && p[1].r == 2 &&
          p[2].c == 3 && p[2].r == 3, "wrong weighted order, cost or exclusion");
    check(pivots_search_right(mat, rows, [](int64_t) { return -1; }).empty(), "all excluded");
    check(pivots_search_right(mat, {}).empty(), "empty row list");
}

static void check_saturation() {
    sparse_mat<ulong, int> mat(66, 67);
    for (int c : {0, 1}) mat[0].push_back(c, 1);
    for (int c : {0, 65, 66}) mat[1].push_back(c, 1);
    for (int c = 1; c <= 64; ++c)
        for (int j = c; j <= 64; ++j) mat[c + 1].push_back(j, 1);
    // The 64-column triangle has W(1) = 2^64 - 1. Adding 2 must not wrap to 1.
    const auto p = pivots_search_right(mat, perm_init(mat.nrow));
    check(p.size() == 65 && p[0].c == 0 && p[0].r == 1, "recursive cost overflow");
}

static void check_narrow_indices() {
    // Both the column and the last candidate's position can be UINT8_MAX.
    sparse_mat<ulong, uint8_t> mat(256, 256);
    mat[0].push_back(255, 1);
    mat[255].push_back(0, 1);
    mat[255].push_back(255, 1);
    const auto p = pivots_search_right(mat, perm_init(mat.nrow), [](int64_t c) { return 255 - c; });
    check(p.size() == 1 && p[0].c == 255 && p[0].r == 0, "truncated candidate link or column");
}

int main() {
    Flint::set_memory_functions();
    const field_t fp(FIELD_Fp, 101), qq(FIELD_QQ);
    check_candidates();
    check_weights();
    check_saturation();
    check_narrow_indices();
    for (size_t threads : {1, 4}) {
        rref_option_t opt;
        opt->pool.reset(threads);
        opt->pool.set_cleanup_func([] { flint_cleanup(); });
        check_reduction<ulong, int>(fp, opt);
        check_reduction<rat_t, uint32_t>(qq, opt);
        check_short_row_fill<ulong, int>(fp, opt);
        check_short_row_fill<rat_t, uint32_t>(qq, opt);
    }
    flint_cleanup_master();
    std::cout << "PASS recursive right search\n";
}
