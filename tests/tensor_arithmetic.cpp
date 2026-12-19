// Build with C++20 and the same FLINT flags as main.cpp, adding -I.
#include "sparse_tensor.h"
#include <cstdlib>

using namespace SparseRREF;
using Tensor = sparse_tensor<ulong, int, SPARSE_COO>;

static void check(bool ok) {
    if (!ok) std::exit(EXIT_FAILURE);
}

static void check_product(const field_t& F, thread_pool& pool, int rows) {
    // Block boundaries fall inside B, even for a single entry of A.
    constexpr int n = int(product_parallel_threshold) + 3;
    Tensor A({3, 2}), B({n, 2}, n);
    for (int i = rows - 1; i >= 0; --i) A.push_back({i, 1}, i + 1);
    for (int j = n - 1; j >= 0; --j) B.push_back({j, 0}, j % 3 + 1);
    auto C = tensor_product(A, B, F, &pool);
    check(C.dims() == std::vector<size_t>{3, 2, n, 2} && C.nnz() == size_t(rows) * n);
    for (size_t k = 0; k < C.nnz(); ++k) {
        const int i = int(k / n), j = int(k % n);
        const auto p = C.index(k);
        check(p[0] == i && p[1] == 1 && p[2] == j && p[3] == 0);
        check(C.val(k) == ulong((i + 1) * (j % 3 + 1) % 7));
    }
}

template <typename T>
static void check_sum(const field_t& F) {
    for (bool overlap : {false, true}) {
        sparse_tensor<T, int, SPARSE_COO> A({1, 9}), B({1, 9});
        for (int j : {0, 2, 4, 6, 8}) A.push_back({0, j}, T(1));
        if (overlap) B.push_back({0, 2}, scalar_neg(T(1), F));
        else B.push_back({0, 1}, T(2));
        B.push_back({0, 3}, T(2));
        if (overlap) B.push_back({0, 4}, T(1));
        for (int j : {5, 7}) B.push_back({0, j}, T(2));
        const auto expected = tensor_add(A, B, F);
        tensor_sum_replace(A, B, F);
        check(A.nnz() == expected.nnz());
        for (size_t k = 0; k < A.nnz(); ++k)
            check(A.index_vector(k) == expected.index_vector(k) && A.val(k) == expected.val(k));
    }
}

int main() {
    Flint::set_memory_functions();
    thread_pool pool(4);
    const field_t F(FIELD_Fp, 7);
    check_product(F, pool, 1);
    check_product(F, pool, 3);
    check_sum<ulong>(F);
    check_sum<rat_t>(field_t(FIELD_QQ));

    Tensor M({2, 3});
    M.push_back({0, 2}, 2);
    M.push_back({1, 0}, 3);
    auto raw = M.transpose({1, 0}, &pool, false);
    auto sorted = M.transpose({1, 0}, &pool);
    check(!raw.check_sorted() && raw.index_vector(0) == std::vector<int>{2, 0} && raw.val(0) == 2);
    check(sorted.check_sorted() && sorted.index_vector(0) == std::vector<int>{0, 1} && sorted.val(0) == 3);

    // The example in einstein_sum encounters the free labels in order 0, 4, 3.
    Tensor A({2, 3, 5}), B({4, 3}), C({4, 6});
    A.push_back({1, 0, 4}, 2);
    A.push_back({1, 1, 0}, 3);
    B.push_back({2, 0}, 1);
    B.push_back({3, 1}, 1);
    C.push_back({2, 1}, 2);
    C.push_back({3, 5}, 2);
    auto D = einstein_sum<int, ulong>({&A, &B, &C}, {{0, 1, 4}, {2, 1}, {2, 3}}, F);
    check(D.dims() == std::vector<size_t>{2, 6, 5} && D.nnz() == 2);
    check(D.index_vector(0) == std::vector<int>{1, 1, 4} && D.val(0) == 4);
    check(D.index_vector(1) == std::vector<int>{1, 5, 0} && D.val(1) == 6);
}
