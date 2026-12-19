// Build with C++20 and the same FLINT flags as main.cpp, adding -I.
#include "sparse_tensor.h"
#include <cstdlib>

using namespace SparseRREF;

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
        if (C.dims() != dims || C.nnz() != expected.nnz()) std::exit(EXIT_FAILURE);
        for (size_t k = 0; k < C.nnz(); ++k)
            if (C.index_vector(k) != expected.index_vector(k) || C.val(k) != expected.val(k))
                std::exit(EXIT_FAILURE);
    }
}

int main() {
    Flint::set_memory_functions();
    thread_pool pool(4);
    const field_t Fp(FIELD_Fp, 7), QQ(FIELD_QQ);
    check_contract<ulong>(Fp, pool, {3, 2, 65}, 3); // Small enough to run inline with a pool.
    // Direct slots, compressed tuples, and tuples too wide to pack.
    for (auto dims : {std::vector<size_t>{3, 130}, {3, 2, 65}, {3, SIZE_MAX / 65 + 1, 65}}) {
        check_contract<ulong>(Fp, pool, dims);
        check_contract<rat_t>(QQ, pool, dims);
    }
}
