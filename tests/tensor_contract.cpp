// Build with C++20 and the same FLINT flags as main.cpp, adding -I.
#include "sparse_tensor.h"
#include <cstdlib>

using namespace SparseRREF;

static void check_axes(const field_t& F, thread_pool& pool) {
    using Tensor = sparse_tensor<ulong, int, SPARSE_COO>;
    // Reordering the entries of A groups two equal free tuples together.
    Tensor a({2, 3, 2}), b({2, 4}), v({3});
    a.push_back({1, 0, 0}, 3);
    a.push_back({0, 1, 1}, 1);
    a.push_back({1, 0, 1}, 4);
    b.push_back({0, 3}, 1);
    b.push_back({1, 3}, 1);
    v.push_back({0}, 2);
    auto c = tensor_contract_2(a, b, 2, F, &pool);
    if (c.dims() != std::vector<size_t>{2, 3, 4} || c.nnz() != 1 ||
        c.index_vector(0) != std::vector<int>{0, 1, 3} || c.val(0) != 1) std::exit(EXIT_FAILURE);
    auto d = tensor_contract_2(a, v, 1, F, &pool);
    if (d.dims() != std::vector<size_t>{2, 2} || d.nnz() != 2 ||
        d.index_vector(0) != std::vector<int>{1, 0} || d.val(0) != 6 ||
        d.index_vector(1) != std::vector<int>{1, 1} || d.val(1) != 1) std::exit(EXIT_FAILURE);
}

static void check_trace(const field_t& F, thread_pool& pool) {
    // The diagonal matches occur in two runs. Group them by the middle axis.
    constexpr int n = int(scan_parallel_threshold) / 2 + 1;
    sparse_tensor<ulong, int, SPARSE_COO> a({2, n, 2}, 2 * n);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < n; ++j)
            a.push_back({i, j, i}, i && j % 2 == 0 ? 6 : 1);
    for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
        auto c = tensor_contract(a, 2, 0, F, p);
        if (c.dim(0) != n || c.nnz() != n / 2) std::exit(EXIT_FAILURE);
        for (size_t k = 0; k < c.nnz(); ++k)
            if (c.index(k)[0] != int(2 * k + 1) || c.val(k) != 2) std::exit(EXIT_FAILURE);
    }
}

static void check_repeated_rows(const field_t& F, thread_pool& pool) {
    using Tensor = sparse_tensor<ulong, int, SPARSE_COO>;
    Tensor a({8, 30, 4}), b({4, 2, 32});
    const ulong neg = F.get_prime() - 1;
    // Long runs meet at every slot. Two cancel, and a third revives half the slots.
    for (int k = 63; k >= 0; --k) {
        b.push_back({0, k / 32, k % 32}, 1);
        b.push_back({1, k / 32, k % 32}, neg);
        if (k % 2) b.push_back({2, k / 32, k % 32}, 1);
    }
    // Consecutive copies include empty results. The same keys with different
    // coefficients must be distinguished even when the inputs need sorting.
    for (int i = 239; i >= 0; --i) {
        int kind = (i / 2) % 6;
        if (kind == 0) {
            a.push_back({i / 30, i % 30, 3}, 1); // no matching run
            continue;
        }
        if (kind >= 4) a.push_back({i / 30, i % 30, 2}, kind == 4 ? 1 : 0);
        if (kind >= 2) a.push_back({i / 30, i % 30, 1}, kind == 3 ? neg : 1);
        a.push_back({i / 30, i % 30, 0}, 1);
    }
    auto expected = tensor_dot(a, b, F);
    auto actual = tensor_dot(a, b, F, &pool);
    if (actual.dims() != expected.dims() || actual.nnz() != expected.nnz() ||
        actual.alloc() != actual.nnz()) std::exit(EXIT_FAILURE);
    for (size_t k = 0; k < actual.nnz(); ++k)
        if (actual.index_vector(k) != expected.index_vector(k) || actual.val(k) != expected.val(k))
            std::exit(EXIT_FAILURE);
}

static void check_cancelled_blocks(const field_t& F, thread_pool& pool) {
    // B has no free axes. Entire blocks can disappear before a surviving row.
    using Tensor = sparse_tensor<rat_t, int, SPARSE_COO>;
    const rat_t large("123456789012345678901234567890123456789/17");
    Tensor a({64, 2}), b({2});
    b.push_back({0}, large);
    b.push_back({1}, -large);
    for (int i = 0; i < 64; ++i) {
        a.push_back({i, 0}, 1);
        a.push_back({i, 1}, i == 48 ? 2 : 1);
    }
    auto c = tensor_dot(a, b, F, &pool);
    if (c.nnz() != 1 || c.alloc() != 1 || c.index(0)[0] != 48 || c.val(0) != -large)
        std::exit(EXIT_FAILURE);
    a.val(2 * 48 + 1) = 1;
    c = tensor_dot(a, b, F, &pool);
    if (c.dim(0) != 64 || c.nnz() || c.alloc()) std::exit(EXIT_FAILURE);
}

template <typename T>
static void check_contract(const field_t& F, thread_pool& pool, std::vector<size_t> dims, int rows = 300) {
    using tensor = sparse_tensor<T, int, SPARSE_COO>;
    tensor A({size_t(rows), 3}), B(dims);
    auto index = [&](int i, int k) {
        if (dims.size() == 2) return std::vector<int>{i, k};
        return std::vector<int>{i, k / 65, k % 65};
    };
    // The first two runs cancel completely. The third revives one slot and adds another.
    const T one(1), neg = scalar_neg(one, F), half = scalar_inv(T(2), F);
    B.push_back(index(2, 129), half);
    B.push_back(index(0, 65), one);
    B.push_back(index(1, 64), neg);
    B.push_back(index(0, 64), one);
    B.push_back(index(2, 64), one);
    B.push_back(index(1, 65), neg);

    dims[0] = rows;
    tensor expected(dims);
    for (int i = 0; i < rows; ++i) {
        const T a(1 + i % 5);
        for (int j = i % 3; j >= 0; --j)
            A.push_back({i, j}, a);
        if (i % 3 == 1) continue;
        expected.push_back(index(i, 64), a);
        if (i % 3 == 0) expected.push_back(index(i, 65), a);
        else expected.push_back(index(i, 129), scalar_mul(a, half, F));
    }
    for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
        const auto C = tensor_dot(A, B, F, p);
        if (C.dims() != dims || C.nnz() != expected.nnz() || C.alloc() != C.nnz())
            std::exit(EXIT_FAILURE);
        for (size_t k = 0; k < C.nnz(); ++k)
            if (C.index_vector(k) != expected.index_vector(k) || C.val(k) != expected.val(k))
                std::exit(EXIT_FAILURE);
    }
}

static void run_tests() {
    thread_pool pool(4);
    pool.set_cleanup_func([] { flint_cleanup(); });
    const field_t Fp(FIELD_Fp, 7), QQ(FIELD_QQ);
    check_axes(Fp, pool);
    check_trace(Fp, pool);
    check_repeated_rows(Fp, pool);
    check_repeated_rows(field_t(FIELD_Fp, 2), pool);
    check_repeated_rows(field_t(FIELD_Fp, 2147483647), pool);
    check_cancelled_blocks(QQ, pool);
    check_contract<ulong>(Fp, pool, {3, 2, 65}, 3); // Small enough to run inline with a pool.
    // Direct slots, compressed tuples, and tuples too wide to pack.
    for (auto dims : {std::vector<size_t>{3, 130}, {3, 2, 65}, {3, SIZE_MAX / 65 + 1, 65}}) {
        check_contract<ulong>(Fp, pool, dims);
        check_contract<rat_t>(QQ, pool, dims);
    }
}

int main() {
    Flint::set_memory_functions();
    run_tests();
    flint_cleanup_master();
}
