// Build with C++20 and the same FLINT flags as main.cpp, adding -I.
#include "sparse_mat.h"
#include <stdexcept>

using namespace SparseRREF;

static_assert(valid_rref_method(0) && valid_rref_method(1));
static_assert(!valid_rref_method(-1) && !valid_rref_method(2) && !valid_rref_method(3));

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T, class I>
static void check_singleton_rounds(rref_option_t opt) {
    sparse_mat<T, I> mat(5, 3);
    mat[0].push_back(0, T(1)); // Outside the view.
    mat[1].push_back(0, T(1));
    mat[2].push_back(1, T(2));
    mat[2].push_back(2, T(3));
    mat[3].push_back(0, T(4));
    mat[3].push_back(1, T(5));
    mat[4].push_back(0, T(10));

    // Row 4 wins column 0 over row 1, exposing rows 3 and 2 in successive rounds.
    sparse_mat_subview<T, I> view(mat, {4, 1, 3, 2});
    constexpr I sv = index_sval<I>();
    std::vector<I> done(mat.nrow, sv);
    require(eliminate_row_with_one_nnz_rec(view, done, opt) == 3, "wrong singleton count");
    require(done == std::vector<I>{sv, sv, 2, 1, 0}, "wrong singleton pivots");
    require(mat[0].nnz() == 1 && mat[1].nnz() == 0, "wrong duplicate row eliminated");
    for (I c = 0; c < 3; ++c)
        require(mat[4-c].nnz() == 1 && mat[4-c](0) == c && mat[4-c][0] == T(1),
                "singleton pivot lost or not normalized");
}

template<class T, class I>
static void check_full_degree(const field_t& field, rref_option_t opt) {
    sparse_mat<T, I> mat(4, 5);
    for (auto [r, c] : std::vector<pivot_t<I>>{
             {0, 0}, {0, 2}, {1, 1}, {1, 2}, {2, 3}, {2, 4}, {3, 2}, {3, 4}})
        mat[r].push_back(c, T(1));

    // After the first batch, row 3 is the only active row. Both its columns
    // have active degree 1, but their full degrees are 3 and 2 respectively.
    const auto pivots = sparse_mat_rref(mat, field, opt);
    require(pivots.size() == 3 && pivots[0].empty() && pivots[1].size() == 3 &&
            pivots[2].size() == 1, "unexpected batch sizes");
    const auto& first = pivots[1];
    require(first[0].r == 0 && first[0].c == 0 && first[1].r == 1 && first[1].c == 1 &&
            first[2].r == 2 && first[2].c == 3, "unstable first batch");
    require(pivots[2][0].r == 3 && pivots[2][0].c == 4, "ignored frozen rows");
    const auto neg = scalar_neg(T(1), field);
    require(mat.nnz() == 8 && mat[2].find(2) && *mat[2].find(2) == neg &&
            !mat[2].find(4), "back substitution failed");
    const auto kernel = sparse_mat_rref_kernel(mat, pivots, field, opt);
    require(kernel.nrow == 5 && kernel.ncol == 1 && kernel.nnz() == 5, "kernel shape");
    for (I r = 0; r < 5; ++r)
        require(kernel[r].nnz() == 1 && kernel[r][0] == (r == 2 || r == 3 ? neg : T(1)),
                "kernel entry");
}

template<class T, class I>
static void check_inverse(const field_t& field, rref_option_t opt) {
    sparse_mat<T, I> mat(3, 3);
    mat[0].push_back(2, T(2));
    mat[1].push_back(0, T(1));
    mat[2].push_back(1, T(1));
    require(sparse_mat_inverse(mat, mat, field, opt) == 0, "in-place inverse failed");
    require(mat.ncol == 3 && mat.nrow == 3, "wrong inverse dimensions");
    for (I r = 0; r < 3; ++r)
        require(mat[r].nnz() == 1 && mat[r](0) == (r + 1) % 3 &&
                mat[r][0] == (r == 2 ? scalar_inv(T(2), field) : T(1)), "wrong inverse permutation");
}

static void check_ties(const field_t& field, rref_option_t opt) {
    sparse_mat<ulong, int> mat(5, 3);
    for (auto& row : mat.rows) {
        row.push_back(0, 1);
        row.push_back(1, 1);
    }
    // The first row visited and the smallest row in the matrix are both wrong.
    sparse_mat_subview<ulong, int> view(mat, {4, 3, 2, 1});
    const auto p = sparse_mat_rref_forward(view, field, opt);
    require(p.size() == 2 && p[1].size() == 1 && p[1][0].r == 1 && p[1][0].c == 0,
            "mutual tie must use the smallest active row index");
}

static void check_order(const field_t& field, rref_option_t opt) {
    sparse_mat<ulong, int> mat(3, 6);
    for (auto [r, c] : std::vector<pivot_t<int>>{
             {0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 3}, {2, 3}, {2, 4}, {2, 5}})
        mat[r].push_back(c, 1);
    opt->is_back_sub = false;
    const auto pivots = sparse_mat_rref(mat, field, opt);
    opt->is_back_sub = true;
    require(pivots.size() == 2 && pivots[1].size() == 3, "missing mutual pairs");
    const auto& p = pivots[1];
    require(p[0].c == 0 && p[1].c == 4 && p[2].c == 1, "wrong pivot order");
    for (size_t i = 0; i < p.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            require(!mat[p[i].r].find(p[j].c), "non-triangular pivot block");
}

static void check_weights(const field_t& field, rref_option_t opt) {
    sparse_mat<ulong, int> mat(2, 3);
    for (int c = 0; c < 3; ++c) mat[0].push_back(c, 1);
    mat[1].push_back(0, 1);
    opt->col_weight = [](int64_t c) {
        require(c >= 0 && c < 3, "invalid column passed to col_weight");
        return c == 0 ? -1 : 3 - c;
    };
    const auto p = sparse_mat_rref(mat, field, opt);
    require(p.size() == 2 && p[0].empty() && p[1].size() == 1 &&
            p[1][0].c == 2 && p[1][0].r == 0, "exclusion or weight tie-break failed");
}

int main() {
    try {
        Flint::set_memory_functions();
        const field_t fp(FIELD_Fp, 101), qq(FIELD_QQ);
        for (size_t threads : {1, 4}) {
            rref_option_t opt;
            require(opt->method == 0, "mutual search should be the default");
            opt->pool.reset(threads);
            opt->pool.set_cleanup_func([] { flint_cleanup(); });
            check_singleton_rounds<ulong, int>(opt);
            check_singleton_rounds<rat_t, uint32_t>(opt);
            check_singleton_rounds<bool, int>(opt);
            check_full_degree<ulong, int>(fp, opt);
            check_full_degree<rat_t, uint32_t>(qq, opt);
            check_inverse<ulong, int>(fp, opt);
            check_inverse<rat_t, uint32_t>(qq, opt);
            check_ties(fp, opt);
            check_order(fp, opt);
            check_weights(fp, opt);
        }
        flint_cleanup_master();
        std::cout << "PASS mutual pivot selection and reduction\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
