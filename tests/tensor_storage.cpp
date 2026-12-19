// Build with C++20 and the same FLINT flags as main.cpp, adding -I.
#include "sparse_tensor_type.h"
#include <cstdlib>

using namespace SparseRREF;
using COO = sparse_tensor<rat_t, int, SPARSE_COO>;
using CSR = sparse_tensor<rat_t, int, SPARSE_CSR>;
using Span = std::pair<int, int>;

static void check(bool ok) {
    if (!ok) std::exit(EXIT_FAILURE);
}

template <typename Tensor>
static void same(const Tensor& a, const Tensor& b) {
    check(a.dims() == b.dims() && a.data.rowptr == b.data.rowptr && a.nnz() == b.nnz());
    for (size_t k = 0; k < a.nnz(); ++k)
        check(a.index_vector(k) == b.index_vector(k) && a.val(k) == b.val(k));
}

template <typename Tensor>
static void check_empty_copy(const Tensor& src) {
    Tensor copy(src), assigned;
    assigned = src;
    check(copy.nnz() == 0 && assigned.nnz() == 0);
    same(src, copy);
    same(src, assigned);
}

static void check_copies() {
    const rat_t large("123456789012345678901234567890123456789/17");
    COO a({2, 3, 4}, 12);
    a.push_back({0, 0, 0}, large);
    a.push_back({1, 1, 2}, large);
    a.pop_back();
    COO b(a);
    same(a, b);
    check(b.alloc() == a.alloc() && b.data.valptr[1] == 0);
    a.val(0) = 7;
    check(b.val(0) == large);

    COO c({3, 2}, 16);
    c = b;
    same(b, c);
    check(c.alloc() == 16);
    for (int i = 1; i < 16; ++i) c.push_back({i / 12, i / 4 % 3, i % 4}, large);
    b.push_back({1, 1, 2}, large);
    check(b.alloc() == 12 && b.nnz() == 2 && b.val(1) == large);
    COO moved(std::move(c));
    check_empty_copy(c);
    b.clear();
    check_empty_copy(b);
    a = b;
    check(a.nnz() == 0);
    a = moved;
    same(a, moved);

    // A cleared COO can be reused as a scalar. Its only value has no coordinates.
    b.resize(1);
    b.val(0) = large;
    COO scalar(b), assigned;
    assigned = b;
    same(b, scalar);
    same(b, assigned);
    same(b, b.transpose({}));

    CSR csr(moved);
    csr.reserve(32);
    CSR copy(csr);
    same(csr, copy);
    check(copy.alloc() == 32);
    CSR moved_csr(std::move(copy));
    check_empty_copy(copy);
    same(csr, moved_csr);
    csr.clear();
    check_empty_copy(csr);
    check_empty_copy(CSR({0, 3}, 0));
}

static void check_scalar_state(thread_pool& pool) {
    // A cleared COO is a scalar: its struct nnz() (rowptr[dims[0]]) and the COO nnz() (rowptr[1])
    // must agree once it is resized into one value, and the struct operations must keep it so.
    COO a({2, 2}, 8);
    a.push_back({0, 1}, 3);
    a.clear();
    check(a.nnz() == 0 && a.data.nnz() == 0 && a.rank() == 0);
    a.resize(1);
    a.val(0) = 5;
    check(a.nnz() == 1 && a.data.nnz() == 1);
    a.shrink_to_fit();
    check(a.nnz() == 1 && a.alloc() == 1 && a.val(0) == 5);
    a.canonicalize();
    check(a.data.rowptr.size() == 2 && a.nnz() == 1 && a.val(0) == 5);
    a.sort_indices(&pool);
    check(a.nnz() == 1 && a.alloc() == 1 && a.val(0) == 5);
    const COO copy(a);
    same(a, copy);

    a.clear();
    a.insert({}, 4);
    check(a.nnz() == 1 && a.val(0) == 4);
    a.insert_add({}, 3);
    check(a.nnz() == 1 && a.val(0) == 7);
}

struct lifetime {
    static inline int alive = 0;
    lifetime() { ++alive; }
    lifetime(const lifetime&) { ++alive; }
    ~lifetime() { --alive; }
    lifetime& operator=(const lifetime&) = default;
};

static void check_rank_change() {
    // a rank-1 CSR tensor assigned a sparse matrix: colptr has to grow with the new rank
    CSR a({2, 3});
    a.push_back({0, 1}, 2);
    auto v = a.extract(0, 0);
    check(v.rank() == 1 && v.dims() == std::vector<size_t>{3});
    sparse_mat<rat_t, int> m(2, 2);
    m[1].push_back(0, 5);
    v = m;
    check(v.rank() == 2 && v.dims() == std::vector<size_t>{2, 2} && v.nnz() == 1);
    check(v.index(0)[0] == 0 && v.val(0) == 5);

    // extracting from a rank-1 tensor would be a rank-0 result, which CSR cannot express
    CSR w({2, 3});
    w.push_back({0, 1}, 2);
    auto s = w.extract(0, 0).extract(0, 1);
    check(s.nnz() == 0);
}

static void check_reinit() {
    {
        sparse_tensor<lifetime, int, SPARSE_COO> a({2, 2}, 12);
        a.init({3, 2}, 2);
        check(lifetime::alive == 2);
    }
    check(lifetime::alive == 0);
}

static void check_bad_perm() {
    // a perm that is not a permutation of the rank is reported, not read out of range
    COO a({2, 3});
    a.push_back({0, 1}, 2);
    check(a.transpose({0}).nnz() == 0);
    check(a.transpose({1, 1}).nnz() == 0);
    check(a.transpose({5, 0}).nnz() == 0);
    check(a.transpose({1, 0}).dims() == std::vector<size_t>{3, 2});
    same(a, a.transpose({1, 0}).transpose({1, 0}));
}

static void check_ordered_rows(thread_pool& pool) {
    const rat_t large("123456789012345678901234567890123456789/17");
    COO input({8, 3, 4}, 0);
    input.push_back({2, 1, 3}, large);
    input.push_back({2, 0, 1}, 2);
    input.push_back({2, 0, 1}, 3);
    input.push_back({5, 0, 2}, 4);
    const auto original = input;
    const CSR raw(std::move(input), &pool, false);
    check(raw.rowptr() == std::vector<size_t>{0, 0, 0, 3, 3, 3, 4, 4, 4});
    same(COO(raw), original);
    check(!raw.check_sorted() && CSR(COO(original)).check_sorted());
    same(CSR(COO({0, 4}), nullptr, false), CSR({0, 4}));
    same(CSR(COO({6, 3}), nullptr, false), CSR({6, 3}));

    COO reversed({3, 2});
    reversed.push_back({2, 0}, 1);
    reversed.push_back({0, 1}, 2);
    same(CSR(std::move(reversed), nullptr, false), CSR());

    sparse_tensor<ulong, uint32_t> v({5}, 2);
    v.push_back({0}, 2);
    v.push_back({4}, 3);
    const sparse_tensor<ulong, uint32_t, SPARSE_CSR> vec(std::move(v), nullptr, false);
    check(vec.rowptr() == std::vector<size_t>{0, 1, 1, 1, 1, 2});
    check(vec.alloc() == 2 && vec.val(0) == 2 && vec.val(1) == 3);
}

static void check_coo_conversion(thread_pool& pool) {
    // Only two occupied rows. The second row spans several blocks of the sorted permutation.
    COO input({100003, 50, 2});
    for (int j = 46; j >= 0; --j) input.push_back({99999, j, 1}, j + 1);
    input.push_back({2, 4, 0}, 9);
    CSR expected({100003, 50, 2}, 48);
    expected.push_back({2, 4, 0}, 9);
    for (int j = 0; j < 47; ++j) expected.push_back({99999, j, 1}, j + 1);
    same(CSR(input), expected);
    same(CSR(input, &pool), expected);
    CSR reused({2, 2}, 64);
    reused.convert_from_COO(input, &pool);
    same(reused, expected);
    check(reused.alloc() == 64);

    COO vector({8});
    vector.push_back({7}, 3);
    vector.push_back({0}, 5);
    reused.convert_from_COO(vector, &pool);
    check(reused.rowptr() == std::vector<size_t>{0, 1, 1, 1, 1, 1, 1, 1, 2});
    check(reused.val(0) == 5 && reused.val(1) == 3);
    reused.convert_from_COO(input, &pool);
    same(reused, expected);
    const COO empty({5, 2, 3}, 0);
    reused.convert_from_COO(empty, &pool);
    same(reused, CSR({5, 2, 3}));

    COO bad({5, 2});
    bad.push_back({5, 0}, 1);
    bad.push_back({1, 0}, 2);
    same(CSR(bad, &pool), CSR({5, 2}));
    bad.index(0)[0] = -1;
    same(CSR(bad), CSR({5, 2}));
}

static void check_layout(thread_pool& pool) {
    CSR a({5, 4, 7});
    a.push_back({0, 2, 5}, 1);
    a.push_back({0, 0, 1}, 2);
    a.push_back({0, 2, 2}, 3);
    a.push_back({3, 2, 0}, 4);
    a.push_back({3, 0, 6}, 5);
    const auto raw = a.transpose({1, 2, 0}, &pool, false);
    check(raw.dims() == std::vector<size_t>{4, 7, 5});
    check(raw.rowptr() == std::vector<size_t>{0, 2, 2, 5, 5});
    const int order[] = {2, 5, 1, 3, 4};
    for (size_t k = 0; k < raw.nnz(); ++k) {
        const auto src = a.index_vector(order[k] - 1);
        check(raw.index_vector(k) == std::vector<int>{src[1], src[2], src[0]});
        check(raw.val(k) == order[k]);
    }
    auto sorted = a.transpose({1, 2, 0}, &pool);
    check(sorted.check_sorted());
    same(a, a.transpose({0, 2, 1}, nullptr, false).transpose({0, 2, 1}, &pool, false));

    const COO input(a);
    const CSR serial(input), parallel(input, &pool);
    same(serial, parallel);
    check(parallel.check_sorted());
    same(serial, sorted.transpose({2, 0, 1}, &pool));
    same(a.extract(0, 0, &pool), serial.extract(0, 0));
    same(a.part({0, Span{0, 4}, Span{0, 7}}, &pool), serial.extract(0, 0));

    // One long row crosses several block boundaries, with empty rows on both sides.
    CSR x({9, 50, 2});
    x.push_back({1, 0, 0}, 1);
    for (int j = 0; j < 47; j++) x.push_back({4, j, j % 2}, j + 1);
    x.push_back({7, 0, 1}, 2);
    same(x.take(1, {4, 36}), x.take(1, {4, 36}, &pool));
    same(x.extract(2, 1), x.extract(2, 1, &pool));
    same(x.part({Span{2, 8}, Span{0, 50}, 0}), x.part({Span{2, 8}, Span{0, 50}, 0}, &pool));
    same(x.part({Span{2, 4}, Span{0, 50}, 0}), x.part({Span{2, 4}, Span{0, 50}, 0}, &pool));
    same(x.take(1, {48, 50}), x.take(1, {48, 50}, &pool));

    COO wide({counting_max_buckets + 1, 2});
    wide.push_back({2, 0}, 1);
    wide.push_back({1, 1}, 2);
    check(wide.gen_perm(&pool) == std::vector<size_t>{1, 0});
    wide.change_dims({2, 2});
    check(wide.gen_perm(&pool) == std::vector<size_t>{1, 0});
}

int main() {
    Flint::set_memory_functions();
    thread_pool pool(4);
    check_copies();
    check_scalar_state(pool);
    check_rank_change();
    check_reinit();
    check_bad_perm();
    check_ordered_rows(pool);
    check_coo_conversion(pool);
    check_layout(pool);
}
