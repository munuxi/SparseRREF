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

template <typename T>
static void check_chain(const field_t& F, thread_pool& pool) {
    using Tensor = sparse_tensor<T, int, SPARSE_COO>;
    Tensor a({2, 64, 3}), b({3, 2, 4, 3}), c({3, 5}), d({2, 5});
    // Two shared axes in opposite orders, unsorted inputs and a cancelled link.
    for (int i = 63; i >= 0; --i) {
        a.push_back({1, i, 0}, 1 + i % 3);
        a.push_back({0, i, 1}, 1 + i % 3);
    }
    b.push_back({1, 0, 3, 2}, 1);
    b.push_back({0, 1, 3, 2}, scalar_neg(T(1), F));
    b.push_back({0, 1, 1, 0}, 2);
    b.push_back({1, 0, 0, 1}, 1);
    b.push_back({1, 0, 2, 0}, 3);
    c.push_back({2, 1}, 1);
    c.push_back({1, 4}, 2);
    c.push_back({0, 0}, 1);
    c.push_back({0, 3}, 2);
    d.push_back({1, 4}, 1);
    d.push_back({0, 3}, 1);
    d.push_back({1, 1}, 1);

    auto ab = tensor_contract(a, b, {0, 2}, {1, 0}, F);
    auto abc = tensor_dot(ab, c, F);
    auto expected = tensor_contract(abc, d, 2, 1, F).transpose({1, 2, 0});
    auto compare = [](const Tensor& result, const Tensor& ref) {
        if (result.dims() != ref.dims() || result.nnz() != ref.nnz() || !result.nnz())
            std::exit(EXIT_FAILURE);
        for (size_t k = 0; k < result.nnz(); ++k)
            if (result.index_vector(k) != ref.index_vector(k) || result.val(k) != ref.val(k))
                std::exit(EXIT_FAILURE);
    };
    Tensor v({3});
    v.push_back({0}, 1);
    v.push_back({2}, 2);
    auto reduced = tensor_dot(ab, v, F).transpose({1, 0});
    Tensor m({3, 3});
    m.push_back({0, 2}, 1);
    m.push_back({2, 0}, 1);
    // Rows reaching one and two runs must both combine duplicate COO entries.
    Tensor lhs({2, 2}), rhs({2, 3}), product({2, 3});
    lhs.push_back({0, 0}, 1);
    lhs.push_back({1, 0}, 1);
    lhs.push_back({1, 1}, 2);
    rhs.push_back({0, 1}, 1);
    rhs.push_back({1, 1}, 1);
    rhs.push_back({0, 2}, 2);
    rhs.push_back({0, 1}, scalar_neg(T(1), F));
    rhs.push_back({1, 1}, 2);
    product.push_back({0, 2}, 2);
    product.push_back({1, 1}, 6);
    product.push_back({1, 2}, 2);
    for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
        compare(tensor_dot(lhs, rhs, F, p), product);
        compare(einstein_sum<int, T>({&lhs, &rhs}, {{0, 1}, {1, 2}}, F, p), product);
        compare(einstein_sum<int, T>({&a, &b}, {{7, 30, 6}, {6, 7, 1, 9}}, F, p),
            ab.transpose({1, 2, 0}));
        compare(einstein_sum<int, T>({&a, &b, &c, &d},
            {{7, 30, 6}, {6, 7, 1, 9}, {9, 8}, {2, 8}}, F, p), expected);
        compare(einstein_sum<int, T>({&b, &d, &a, &c},
            {{6, 7, 1, 9}, {2, 8}, {7, 30, 6}, {9, 8}}, F, p), expected);
        // Folding the final vector must still restore the free axes in label order.
        compare(einstein_sum<int, T>({&a, &b, &v},
            {{7, 30, 6}, {6, 7, 1, 9}, {9}}, F, p), reduced);
        // Two successive tail contractions leave a scalar. Closing a cycle
        // instead must use the general join, even with the same input matrices.
        auto scalar = einstein_sum<int, T>({&v, &m, &m, &v}, {{0}, {0, 1}, {1, 2}, {2}}, F, p);
        auto trace = einstein_sum<int, T>({&m, &m, &m, &m}, {{0, 1}, {1, 2}, {2, 3}, {3, 0}}, F, p);
        if (scalar.rank() || scalar.nnz() != 1 || scalar.val(0) != 5 ||
            trace.rank() || trace.nnz() != 1 || trace.val(0) != 2)
            std::exit(EXIT_FAILURE);
    }
}

static void check_einstein(thread_pool& pool) {
    using Tensor = sparse_tensor<ulong, int, SPARSE_COO>;
    const field_t F(FIELD_Fp, 2147483647);
    constexpr int n = 128;
    Tensor a({n, 4}), b({n, 4}), c({n, n, n}), d({n, n, 4});
    Tensor x({n, 1}), y({1, n}), z({n, n}), v({n});
    for (int i = n - 1; i >= 0; --i) {
        a.push_back({i, i % 4}, 1);
        b.push_back({i, i % 4}, 1);
        c.push_back({i, i, i}, 1);
        d.push_back({i, i, 3 - i % 4}, 1);
        x.push_back({i, 0}, 1);
        y.push_back({0, i}, 1);
        z.push_back({i, i}, 1);
        v.push_back({i}, 1);
    }
    // The off-diagonal entry contributes to the cycle but not to the repeated label.
    z.push_back({1, 0}, 2);
    for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
        // A and B have no shared axes. Label 5 is common to three factors.
        auto t = einstein_sum<int, ulong>({&a, &b, &c, &d},
            {{5, 3}, {1, 2}, {5, 1, 9}, {5, 9, 0}}, F, p);
        if (t.dims() != std::vector<size_t>{4, 4, 4} || t.nnz() != 4)
            std::exit(EXIT_FAILURE);
        for (int i = 0; i < 4; ++i)
            if (t.index_vector(i) != std::vector<int>{i, 3 - i, 3 - i} || t.val(i) != n / 4)
                std::exit(EXIT_FAILURE);
        auto cycle = einstein_sum<int, ulong>({&x, &y, &z}, {{0, 1}, {1, 2}, {2, 0}}, F, p);
        auto separate = einstein_sum<int, ulong>({&z, &v, &v, &v},
            {{1, 1}, {2}, {1}, {2}}, F, p);
        if (cycle.rank() || cycle.nnz() != 1 || cycle.val(0) != n + 2 ||
            separate.rank() || separate.nnz() != 1 || separate.val(0) != n * n)
            std::exit(EXIT_FAILURE);
    }

    // Two fully contracted endpoints leave free axes on both inner factors.
    Tensor ends({2}), mid({2, 3, 2});
    ends.push_back({0}, 1);
    ends.push_back({1}, 2);
    mid.push_back({0, 2, 1}, 3);
    mid.push_back({1, 0, 1}, 5);
    for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
        auto result = einstein_sum<int, ulong>({&ends, &mid, &mid, &ends},
            {{4}, {4, 2, 5}, {5, 1, 6}, {6}}, F, p);
        if (result.dims() != std::vector<size_t>{3, 3} || result.nnz() != 2 ||
            result.index_vector(0) != std::vector<int>{0, 0} || result.val(0) != 100 ||
            result.index_vector(1) != std::vector<int>{0, 2} || result.val(1) != 30)
            std::exit(EXIT_FAILURE);
    }

    // A local trace, a higher diagonal and a scalar multiply two independent
    // contractions. Their free labels interleave, even with the inputs shuffled.
    Tensor tr({2, 2, 2, 2}), triple({2, 2, 2, 2, 2}), eye({2, 2}), scale(std::vector<size_t>{});
    for (int i = 0; i < 2; ++i) {
        tr.push_back({i, i, 0, 0}, 1);
        tr.push_back({i, i, 1, 1}, 2);
        triple.push_back({i, i, 0, 0, 0}, 2);
        eye.push_back({i, i}, 1);
    }
    tr.push_back({0, 1, 1, 0}, 6);
    triple.push_back({0, 1, 0, 0, 1}, 5);
    scale.push_back({}, 2);
    scale.push_back({}, 3);
    for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
        auto product = [&] {
            return einstein_sum<int, ulong>({&tr, &eye, &eye, &triple, &scale, &ends},
                {{1, 7, 8, 8}, {6, 2}, {7, 3}, {0, 6, 9, 9, 9}, {}, {4}}, F, p);
        };
        auto result = product();
        if (result.dims() != std::vector<size_t>(5, 2) || result.nnz() != 8)
            std::exit(EXIT_FAILURE);
        for (int i = 0; i < 8; ++i) {
            const int a = i / 4, b = i / 2 % 2;
            if (result.index_vector(i) != std::vector<int>{a, b, a, b, i % 2} ||
                result.val(i) != 30 * (1 + i % 2))
                std::exit(EXIT_FAILURE);
        }
        scale.val(1) = F.get_prime() - 2;
        auto zero = product();
        if (zero.dims() != result.dims() || zero.nnz())
            std::exit(EXIT_FAILURE);
        scale.val(1) = 3;
    }

    // A shared weight has duplicate entries and one coordinate that cancels.
    constexpr int rows = int(join_parallel_threshold) / 2;
    Tensor lhs({rows, 3}), rhs({3, 3}), weight({3});
    for (int i = 0; i < rows; ++i) {
        lhs.push_back({i, 0}, 1);
        lhs.push_back({i, 1}, 1 + i % 2);
    }
    rhs.push_back({0, 2}, 1);
    rhs.push_back({1, 2}, 1);
    lhs.push_back({0, 2}, 1);
    rhs.push_back({2, 1}, 1);
    weight.push_back({2}, 3);
    weight.push_back({0}, 2);
    weight.push_back({1}, 6);
    weight.push_back({0}, 6);
    weight.push_back({2}, 4);
    const field_t mod7(FIELD_Fp, 7);
    auto weighted = einstein_sum<int, ulong>({&lhs, &rhs, &weight},
        {{0, 1}, {1, 2}, {1}}, mod7, &pool);
    if (weighted.nnz() != rows / 2) std::exit(EXIT_FAILURE);
    for (int i = 0; i < rows / 2; ++i)
        if (weighted.index_vector(i) != std::vector<int>{2 * i + 1, 2} || weighted.val(i) != 6)
            std::exit(EXIT_FAILURE);

    // Interleaved axes, including groups crossing block boundaries and an
    // empty common prefix. Only two coordinates of the billion-wide axis occur.
    Tensor left({(rows + 362) / 363, 33, 11, 2}), right({2, 1000000000, 3, 2});
    for (int i = 0; i < rows; ++i) {
        left.push_back({i / 363, i / 11 % 33, i % 11, 0}, 1);
        if (i < rows / 3)
            left.push_back({i / 363, i / 11 % 33, i % 11, 1}, 1 + i % 2);
    }
    right.push_back({1, 700000000, 0, 0}, 6);
    right.push_back({0, 700000000, 0, 0}, 1);
    right.push_back({1, 42, 2, 0}, 3);
    right.push_back({0, 42, 1, 1}, 2);
    // A diagonal shared with both factors keeps this on the general join.
    Tensor gate({2, 2});
    gate.push_back({0, 0}, 1);
    gate.push_back({1, 1}, 1);
    gate.push_back({1, 0}, 3);
    const auto normal = tensor_dot(left, right, mod7);
    for (int reverse = 0; reverse < 2; ++reverse) {
        std::vector<size_t> l{0, 2, 4, 6}, r{6, 1, 3, 5}, perm{0, 3, 1, 4, 2, 5};
        if (reverse) {
            l = {1, 3, 5, 6};
            r = {6, 0, 2, 4};
            perm = {3, 0, 4, 1, 5, 2};
        }
        auto expected = normal.transpose(perm);
        for (auto p : std::array<thread_pool*, 2>{nullptr, &pool}) {
            auto result = einstein_sum<int, ulong>({&left, &right, &gate}, {l, r, {6, 6}}, mod7, p);
            if (result.dims() != expected.dims() || result.nnz() != expected.nnz())
                std::exit(EXIT_FAILURE);
            for (size_t k = 0; k < result.nnz(); ++k)
                if (result.index_vector(k) != expected.index_vector(k) || result.val(k) != expected.val(k))
                    std::exit(EXIT_FAILURE);
        }
    }

    // The two suffix axes have a huge product. A fixed prefix selects one pair,
    // while duplicate prefix entries require sparse accumulation.
    constexpr int wide = 4096;
    Tensor diag({wide, wide}), twice({wide, wide});
    for (int i = 0; i < wide; ++i) {
        diag.push_back({i, i}, 1);
        twice.push_back({i, i}, 1);
        twice.push_back({i, i}, 2);
    }
    for (auto first : {&diag, &twice}) {
        auto sparse = einstein_sum<int, ulong>({first, &diag, &diag},
            {{0, 3}, {3, 1}, {3, 2}}, mod7, &pool);
        if (sparse.nnz() != wide) std::exit(EXIT_FAILURE);
        for (int i = 0; i < wide; ++i)
            if (sparse.index_vector(i) != std::vector<int>{i, i, i} ||
                sparse.val(i) != (first == &diag ? 1 : 3))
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
    check_chain<ulong>(Fp, pool);
    check_chain<rat_t>(QQ, pool);
    check_einstein(pool);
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
