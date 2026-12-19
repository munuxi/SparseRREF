/*
	Copyright (C) 2024-2026 Zhenjie Li (Li, Zhenjie)

	This file is part of SparseRREF. The SparseRREF is free software:
	you can redistribute it and/or modify it under the terms of the MIT
	License.
*/


#ifndef SPARSE_TENSOR_H
#define SPARSE_TENSOR_H

#include "sparse_tensor_type.h"
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>

namespace SparseRREF {
	// Visiting both operands in lexicographic order keeps the product sorted.
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_product(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B, const field_t& F,
		thread_pool* pool = nullptr) {

		std::vector<size_t> dimsB = B.dims();
		std::vector<size_t> dimsC = A.dims();
		dimsC.insert(dimsC.end(), dimsB.begin(), dimsB.end());

		const size_t rankA = A.rank();
		const size_t rankB = B.rank();
		const size_t nnzA = A.nnz();
		const size_t nnzB = B.nnz();
		if (nnzA == 0 || nnzB == 0)
			return sparse_tensor<T, index_t, SPARSE_COO>(dimsC);

		// every pair of entries gives one entry of the result, and the number of pairs can leave the
		// range of size_t: the capacity below would then be smaller than what the fill writes
		if (nnzA > std::numeric_limits<size_t>::max() / nnzB) {
			report_error("tensor_product: the result would hold more entries than size_t can count");
			return sparse_tensor<T, index_t, SPARSE_COO>(dimsC);
		}

		const size_t total = nnzA * nnzB;
		sparse_tensor<T, index_t, SPARSE_COO> C(dimsC, 0);
		C.data.reserve(total, /*for_overwrite=*/true);
		C.resize(total);

		// an already ordered tensor needs no permutation at all, and that is the usual case: the check
		// is one cheap pass over the indices, and when it succeeds the permutation (one size_t per
		// entry) is never built
		const bool idA = A.is_ordered_by(), idB = B.is_ordered_by();
		auto permA = idA ? std::vector<size_t>() : A.gen_perm(pool);
		auto permB = idB ? std::vector<size_t>() : B.gen_perm(pool);
		auto permA_at = [&](const size_t k) -> size_t { return idA ? k : permA[k]; };
		auto permB_at = [&](const size_t k) -> size_t { return idB ? k : permB[k]; };

		// Split the output so even one entry of A can use the whole pool.
		// Only the first pair in each block needs division and remainder.
		auto fill = [&](size_t first, const size_t last) {
			size_t row = first / nnzB, col = first % nnzB;
			while (first < last) {
				const auto posA = permA_at(row++);
				const auto indexA = A.index(posA);
				const auto& valA = A.val(posA);
				const size_t count = std::min(nnzB - col, last - first);
				for (size_t k = 0; k < count; k++) {
					const auto posB = permB_at(col + k);
					const auto indexB = B.index(posB);
					auto dst = C.index(first + k);
					for (size_t i = 0; i < rankA; i++)
						dst[i] = indexA[i];
					for (size_t i = 0; i < rankB; i++)
						dst[rankA + i] = indexB[i];
					C.val(first + k) = scalar_mul(valA, B.val(posB), F);
				}
				first += count;
				col = 0;
			}
			};

		if (pool != nullptr && total >= product_parallel_threshold) {
			const size_t nthread = pool->get_thread_count();
			const size_t nblocks = nnzA < 64 * nthread ? nthread : 8 * nthread;
			pool->detach_blocks(size_t(0), total, fill, nblocks);
			pool->wait();
		}
		else
			fill(0, total);

		return C;
	}

	// For sorted inputs with identical coordinates, C can be A itself.
	// Compact as we go so that cancellations never overwrite unread entries.
	template <typename index_t, typename T>
	bool tensor_add_same_indices(const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		sparse_tensor<T, index_t, SPARSE_COO>& C, const field_t& F) {
		const size_t n = A.nnz(), rank = A.rank();
		if (n != B.nnz())
			return false;
		if (&A != &B && rank && n && !std::equal(A.index(0), A.index(n), B.index(0)))
			return false;

		C.resize(n);
		size_t out = 0;
		for (size_t k = 0; k < n; ++k) {
			auto value = scalar_add(A.val(k), B.val(k), F);
			if (value == 0)
				continue;
			if (rank)
				s_copy(C.index(out), A.index(k), rank);
			C.val(out++) = std::move(value);
		}
		C.resize(out);
		return true;
	}

	// returned tensor is sorted
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_add(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const field_t& F) {

		// if one of the tensors is empty, it is ok that dims of A or B are not defined
		if (A.alloc() == 0)
			return B;
		if (B.alloc() == 0)
			return A;

		if (A.rank() != B.rank()) {
			std::cerr << "Error: tensor_add: The dimensions of the two tensors do not match." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		for (size_t i = 0; i < A.rank(); i++) {
			if (A.dim(i) != B.dim(i)) {
				std::cerr << "Error: tensor_add: The dimensions of the two tensors do not match." << std::endl;
				return sparse_tensor<T, index_t, SPARSE_COO>();
			}
		}

		auto rank = A.rank();

		// if one of the tensors is zero
		if (A.nnz() == 0)
			return B;
		if (B.nnz() == 0)
			return A;

		sparse_tensor<T, index_t, SPARSE_COO> C(A.dims(), 0);
		const bool idA = A.is_ordered_by();
		if (idA && tensor_add_same_indices(A, B, C, F)) {
			C.shrink_to_fit();
			return C;
		}
		C.reserve(A.nnz() + B.nnz());

		// an already ordered tensor needs no permutation at all: the check is one cheap pass over the
		// indices, and when it succeeds the permutation (one size_t per entry) is never built
		const bool idB = B.is_ordered_by();
		auto Aperm = idA ? std::vector<size_t>() : A.gen_perm();
		auto Bperm = idB ? std::vector<size_t>() : B.gen_perm();
		auto Aperm_at = [&](const size_t k) -> size_t { return idA ? k : Aperm[k]; };
		auto Bperm_at = [&](const size_t k) -> size_t { return idB ? k : Bperm[k]; };

		// double pointer
		size_t i = 0, j = 0;
		while (i < A.nnz() && j < B.nnz()) {
			auto posA = Aperm_at(i);
			auto posB = Bperm_at(j);
			auto indexA = A.index(posA);
			auto indexB = B.index(posB);
			int cmp = lexico_compare(indexA, indexB, rank);

			if (cmp < 0) {
				C.push_back(indexA, A.val(posA));
				i++;
			}
			else if (cmp > 0) {
				C.push_back(indexB, B.val(posB));
				j++;
			}
			else {
				auto val = scalar_add(A.val(posA), B.val(posB), F);

				if (val != 0)
					C.push_back(indexA, val);
				i++; j++;
			}
		}
		while (i < A.nnz()) {
			auto posA = Aperm_at(i);
			C.push_back(A.index(posA), A.val(posA));
			i++;
		}
		while (j < B.nnz()) {
			auto posB = Bperm_at(j);
			C.push_back(B.index(posB), B.val(posB));
			j++;
		}

		// the capacity was sized for the worst case, A.nnz() + B.nnz(); the entries that cancelled and
		// the ones only one of the two tensors holds leave part of it unused
		C.shrink_to_fit();
		return C;
	}

	// A += B, we assume that A and B are sorted
	template <typename index_t, typename T>
	void tensor_sum_replace(
		sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B, const field_t& F) {

		// if one of the tensors is empty, it is ok that dims of A or B are not defined
		if (A.alloc() == 0) {
			A = B;
			return;
		}
		if (B.alloc() == 0)
			return;

		auto rank = A.rank();

		if (A.rank() != B.rank()) {
			std::cerr << "Error: tensor_sum_replace: The dimensions of the two tensors do not match." << std::endl;
			return;
		}

		for (size_t i = 0; i < A.rank(); i++) {
			if (A.dim(i) != B.dim(i)) {
				std::cerr << "Error: tensor_sum_replace: The dimensions of the two tensors do not match." << std::endl;
				return;
			}
		}

		if (!A.check_sorted() || (&A != &B && !B.check_sorted())) {
			std::cerr << "Error: tensor_sum_replace: Both tensors must be sorted." << std::endl;
			return;
		}

		// if one of the tensors is zero
		if (A.nnz() == 0) {
			A = B;
			return;
		}
		if (B.nnz() == 0)
			return;

		if (tensor_add_same_indices(A, B, A, F))
			return;

		// double pointer, from the end to the beginning
		size_t ptr1 = A.nnz(), ptr2 = B.nnz();
		size_t ptr = A.nnz() + B.nnz();

		A.resize(ptr);

		while (ptr1 > 0 && ptr2 > 0) {
			int order = lexico_compare(A.index(ptr1 - 1), B.index(ptr2 - 1), rank);

			if (order == 0) {
				auto entry = scalar_add(A.val(ptr1 - 1), B.val(ptr2 - 1), F);
				if (entry != 0) {
					s_copy(A.index(ptr - 1), A.index(ptr1 - 1), rank);
					A.val(ptr - 1) = std::move(entry);
					ptr--;
				}
				ptr1--;
				ptr2--;
			}
			else if (order < 0) {
				s_copy(A.index(ptr - 1), B.index(ptr2 - 1), rank);
				A.val(ptr - 1) = B.val(ptr2 - 1);
				ptr2--;
				ptr--;
			}
			else {
				s_copy(A.index(ptr - 1), A.index(ptr1 - 1), rank);
				A.val(ptr - 1) = std::move(A.val(ptr1 - 1));
				ptr1--;
				ptr--;
			}
		}
		while (ptr2 > 0) {
			s_copy(A.index(ptr - 1), B.index(ptr2 - 1), rank);
			A.val(ptr - 1) = B.val(ptr2 - 1);
			ptr2--;
			ptr--;
		}

		// Only overlapping coordinates leave a gap before the merged suffix.
		if (ptr == ptr1)
			return;
		const size_t total = A.nnz();
		std::move(A.index(ptr), A.index(total), A.index(ptr1));
		std::move(A.data.valptr + ptr, A.data.valptr + total, A.data.valptr + ptr1);
		A.resize(ptr1 + (total - ptr));
	}

	// the result is sorted
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_contract(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const std::vector<size_t>& i1, const std::vector<size_t>& i2,
		const field_t& F, thread_pool* pool = nullptr) {

		using index_v = std::vector<index_t>;
		using index_p = index_t*;

		if (i1.size() != i2.size()) {
			std::cerr << "Error: tensor_contract: The size of the two contract sets do not match." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		if (i1.size() == 0) {
			return tensor_product(A, B, F, pool);
		}

		// the indices of a contract set have to be in range and pairwise distinct: a repeated index
		// would make the tail of the index vector a non permutation and silently misplace the entries
		if (!in_range_and_distinct(i1, A.rank()) || !in_range_and_distinct(i2, B.rank())) {
			std::cerr << "Error: tensor_contract: The contract indices are out of range or repeated." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		auto dimsA = A.dims();
		auto dimsB = B.dims();

		for (size_t k = 0; k < i1.size(); k++) {
			if (dimsA[i1[k]] != dimsB[i2[k]]) {
				std::cerr << "Error: tensor_contract: The dimensions of the two tensors do not match." << std::endl;
				return sparse_tensor<T, index_t, SPARSE_COO>();
			}
		}

		// the dimensions of the result
		std::vector<size_t> dimsC, index_perm_A, index_perm_B;
		for (size_t k = 0; k < dimsA.size(); k++) {
			// if k is not in i1, we add it to dimsC and index_perm_A
			if (std::find(i1.begin(), i1.end(), k) == i1.end()) {
				dimsC.push_back(dimsA[k]);
				index_perm_A.push_back(k);
			}
		}
		index_perm_A.insert(index_perm_A.end(), i1.begin(), i1.end());
		for (size_t k = 0; k < dimsB.size(); k++) {
			// if k is not in i2, we add it to dimsC and index_perm_B
			if (std::find(i2.begin(), i2.end(), k) == i2.end()) {
				dimsC.push_back(dimsB[k]);
				index_perm_B.push_back(k);
			}
		}
		// B is ordered by its contract tuple first: the entries that share one are then consecutive, so
		// a row of the result is built by looking each entry of A up in B instead of matching every pair
		// of rows
		index_perm_B.insert(index_perm_B.begin(), i2.begin(), i2.end());

		// an empty operand leaves the result empty: nothing below has to be built for it, and in
		// particular the other operand is not ordered
		sparse_tensor<T, index_t, SPARSE_COO> C(dimsC);
		if (A.nnz() == 0 || B.nnz() == 0)
			return C;

		// a tensor that already is in the contracted order needs no permutation, which is what the
		// callers hand in: the check is one cheap pass, and when it succeeds the permutation -- one
		// size_t per entry -- is never built
		const bool idA = A.is_ordered_by(&index_perm_A), idB = B.is_ordered_by(&index_perm_B);
		auto permA = idA ? std::vector<size_t>() : A.gen_perm(index_perm_A, pool);
		auto permB = idB ? std::vector<size_t>() : B.gen_perm(index_perm_B, pool);
		auto permA_at = [&](const size_t k) -> size_t { return idA ? k : permA[k]; };
		auto permB_at = [&](const size_t k) -> size_t { return idB ? k : permB[k]; };

		auto i1i2_size = i1.size();
		auto left_size_A = A.rank() - i1i2_size;
		auto left_size_B = B.rank() - i1i2_size;

		// Pack contract tuples and B's free tuples into mixed-radix keys when they fit.
		// A's free tuples are only needed to find row boundaries.
		constexpr uint32_t no_run = std::numeric_limits<uint32_t>::max();
		std::vector<size_t> cstride(i1i2_size, 1), stride_leftB(left_size_B, 1);
		bool keyed_contract = true, keyed_leftB = left_size_B > 0;
		for (size_t l = i1i2_size; l-- > 1;) {
			const size_t dim = dimsA[i1[l]];
			if (dim == 0 || cstride[l] > std::numeric_limits<size_t>::max() / dim) {
				keyed_contract = false;
				break;
			}
			cstride[l - 1] = cstride[l] * dim;
		}
		for (size_t l = left_size_B; l-- > 1;) {
			const size_t dim = dimsB[index_perm_B[i1i2_size + l]];
			if (dim == 0 || stride_leftB[l] > std::numeric_limits<size_t>::max() / dim) {
				keyed_leftB = false;
				break;
			}
			stride_leftB[l - 1] = stride_leftB[l] * dim;
		}

		// the loops above build the product of the dimensions past the first axis, and a key also adds
		// value * stride[0] of the first one: a key space that does not fit in a word would wrap around
		// and let two tuples share a key, so the packing is dropped and the tuples are compared
		constexpr size_t size_max = std::numeric_limits<size_t>::max();
		if (keyed_contract && (dimsA[i1[0]] == 0 || cstride[0] > size_max / dimsA[i1[0]]))
			keyed_contract = false;
		if (keyed_leftB && left_size_B >= 2
			&& (dimsB[index_perm_B[i1i2_size]] == 0 || stride_leftB[0] > size_max / dimsB[index_perm_B[i1i2_size]]))
			keyed_leftB = false;

		std::vector<index_t> index_A_cache, index_B_cache;
		std::vector<index_t> index_leftB_cache(left_size_B * B.nnz());
		std::vector<size_t> key_contract_A, key_contract_B, key_leftB;
		if (keyed_contract) {
			key_contract_A.resize(A.nnz());
			key_contract_B.resize(B.nnz());
		}
		// A single free index of B is already its own key.
		const bool single_leftB = left_size_B == 1;
		if (keyed_leftB && !single_leftB)
			key_leftB.resize(B.nnz());

		// Negative labels do not order like packed keys. B's free labels must also fit their
		// dimensions, since the dense accumulator uses the packed key as an array index.
		std::atomic<bool> invalid_key{ false };
		std::vector<size_t> rowptrA{ 0 };
		auto row_start = A.index(permA_at(0));
		for (size_t k = 0; k < A.nnz(); k++) {
			auto ptr = A.index(permA_at(k));
			for (size_t l = 0; l < left_size_A; l++) {
				const auto axis = index_perm_A[l];
				if (ptr[axis] != row_start[axis]) {
					rowptrA.push_back(k);
					row_start = ptr;
					break;
				}
			}
			if (keyed_contract) {
				size_t key = 0;
				for (size_t l = 0; l < i1i2_size; l++) {
					const auto value = ptr[i1[l]];
					if (value < 0)
						invalid_key.store(true, std::memory_order_relaxed);
					key += static_cast<size_t>(value) * cstride[l];
				}
				key_contract_A[k] = key;
			}
		}
		rowptrA.push_back(A.nnz());

		// the same work on B, which holds most of the entries of the pair: the entries of B are the
		// inner loop of the contraction, so this pass is the longest serial stretch left in the
		// parallel path and it is handed to the pool
		auto pack_B = [&](const size_t k) {
			auto ptr = B.index(permB_at(k));
			size_t free_key = 0;
			for (size_t l = 0; l < left_size_B; l++) {
				const auto axis = index_perm_B[i1i2_size + l];
				const auto value = ptr[axis];
				if (value < 0 || static_cast<size_t>(value) >= dimsB[axis])
					invalid_key.store(true, std::memory_order_relaxed);
				index_leftB_cache[k * left_size_B + l] = value;
				if (keyed_leftB && !single_leftB)
					free_key += static_cast<size_t>(value) * stride_leftB[l];
			}
			if (keyed_leftB && !single_leftB)
				key_leftB[k] = free_key;
			if (keyed_contract) {
				size_t key = 0;
				for (size_t l = 0; l < i1i2_size; l++) {
					const auto value = ptr[i2[l]];
					if (value < 0)
						invalid_key.store(true, std::memory_order_relaxed);
					key += static_cast<size_t>(value) * cstride[l];
				}
				key_contract_B[k] = key;
			}
			};

		const size_t nthread = pool == nullptr ? 1 : pool->get_thread_count();
		if (pool != nullptr && B.nnz() >= pack_parallel_threshold) {
			pool->detach_loop(0, B.nnz(), pack_B, 4 * nthread);
			pool->wait();
		}
		else {
			for (size_t k = 0; k < B.nnz(); k++)
				pack_B(k);
		}

		if (invalid_key.load(std::memory_order_relaxed)) {
			keyed_contract = false;
			keyed_leftB = false;
			key_contract_A.clear();
			key_contract_B.clear();
			key_leftB.clear();
		}
		const bool keyed_leftB_single = keyed_leftB && single_leftB;
		auto key_leftB_at = [&](const size_t k) -> size_t {
			return keyed_leftB_single ? static_cast<size_t>(index_leftB_cache[k * left_size_B]) : key_leftB[k];
			};
		if (!keyed_contract) {
			index_A_cache.resize(i1i2_size * A.nnz());
			index_B_cache.resize(i1i2_size * B.nnz());
			for (size_t k = 0; k < A.nnz(); k++) {
				auto ptr = A.index(permA_at(k));
				for (size_t l = 0; l < i1i2_size; l++)
					index_A_cache[k * i1i2_size + l] = ptr[i1[l]];
			}
			for (size_t k = 0; k < B.nnz(); k++) {
				auto ptr = B.index(permB_at(k));
				for (size_t l = 0; l < i1i2_size; l++)
					index_B_cache[k * i1i2_size + l] = ptr[i2[l]];
			}
		}

		// the values of B in the order of the permutation: the merge below walks the runs of B in that
		// order, so reading them through the permutation would gather at random; the values of A are
		// read once per run, which a gather is fine for, so they are not copied
		std::vector<T> val_B;
		if (!idB) {
			val_B.resize(B.nnz());
			if (pool != nullptr && B.nnz() >= pack_parallel_threshold) {
				pool->detach_loop(0, B.nnz(), [&](const size_t k) { val_B[k] = B.val(permB_at(k)); }, 4 * nthread);
				pool->wait();
			}
			else {
				for (size_t k = 0; k < B.nnz(); k++)
					val_B[k] = B.val(permB_at(k));
			}
		}
		// the value at a position of the permuted order, from the copy or from the tensor itself
		auto val_A_at = [&](const size_t k) -> const T& { return A.val(permA_at(k)); };
		auto val_B_at = [&](const size_t k) -> const T& { return idB ? B.val(k) : val_B[k]; };

		// the runs of B: consecutive entries that share the contract tuple
		auto compare_free = [&](size_t a, size_t b) {
			if (keyed_leftB)
				return key_leftB_at(a) < key_leftB_at(b) ? -1 : key_leftB_at(a) > key_leftB_at(b) ? 1 : 0;
			return lexico_compare(index_leftB_cache.data() + a * left_size_B,
				index_leftB_cache.data() + b * left_size_B, left_size_B);
		};
		std::vector<size_t> rowptrB{ 0 };
		bool distinct_B = true;
		for (size_t k = 1; k < B.nnz(); k++) {
			const bool new_run = keyed_contract ? key_contract_B[k] != key_contract_B[k - 1]
				: lexico_compare(index_B_cache.data() + (k - 1) * i1i2_size,
					index_B_cache.data() + k * i1i2_size, i1i2_size) != 0;
			if (new_run)
				rowptrB.push_back(k);
			else if (distinct_B && left_size_B && compare_free(k - 1, k) == 0)
				distinct_B = false;
		}
		rowptrB.push_back(B.nnz());

		const size_t runsB = rowptrB.size() - 1;

		// the contract tuple of the entries that start the runs, so that the search below reads one flat
		// array, and, when the tuple space is small enough to address directly, the run of each tuple,
		// so that looking the run of an entry of A up is one array read and not a binary search
		std::vector<size_t> run_key;
		std::vector<uint32_t> run_of_key;
		if (keyed_contract) {
			run_key.resize(runsB);
			for (size_t r = 0; r < runsB; r++)
				run_key[r] = key_contract_B[rowptrB[r]];

			// a run index is 32 bits, so a tensor with more runs keeps the binary search; the two caps
			// keep the table within 64 bytes per run and 64 MB in total, since a wide but sparsely used
			// tuple space is answered by the search anyway
			constexpr size_t max_run_table = 1u << 24;
			const size_t first_dim = dimsA[i1[0]];
			const bool tuples_fit = first_dim != 0 && cstride[0] <= std::numeric_limits<size_t>::max() / first_dim;
			const size_t tuples = tuples_fit ? cstride[0] * first_dim : 0;
			if (runsB < no_run && tuples_fit && tuples <= max_run_table && tuples <= 16 * runsB + (1u << 16)) {
				run_of_key.assign(tuples, no_run);
				for (size_t r = 0; r < runsB; r++) {
					// an index outside its dimension, which a hand made tensor can hold, falls outside
					// the table: such a run is left out, as the search skips a tuple no run holds
					if (run_key[r] < tuples)
						run_of_key[run_key[r]] = static_cast<uint32_t>(r);
				}
			}
		}

		// Remember non-tabulated lookups from the parallel work estimate.
		std::vector<uint32_t> run_of_entry;
		if (run_of_key.empty() && runsB < no_run && pool != nullptr && rowptrA.size() - 1 >= 2 * nthread)
			run_of_entry.assign(A.nnz(), no_run);

		// the runs of B that a row of A reaches: the entries of a row are ordered by their contract
		// tuple, so its run is found by binary search, starting at the run of the previous entry, or by
		// one read of the lookup table when the tuple space is small enough.
		// The work of a row is the number of entries of B it reads, which is what the rows are handed
		// out by when the contraction runs on several threads
		auto select = [&](const size_t k, std::vector<size_t>& run_first, std::vector<size_t>& run_last,
			std::vector<T>* run_val) {
			const bool tabulated = !run_of_key.empty();
			const bool work_only = run_val == nullptr;
			const bool cached_runs = !run_of_entry.empty();
			size_t work = 0;
			size_t lo = 0;
			for (size_t ptrA = rowptrA[k]; ptrA < rowptrA[k + 1]; ptrA++) {
				size_t run;

				if (!work_only && cached_runs) {
					const uint32_t cached = run_of_entry[ptrA];
					if (cached == no_run)
						continue;
					run = cached;
				}
				else if (tabulated) {
					const size_t key = key_contract_A[ptrA];
					if (key >= run_of_key.size())
						continue;
					const uint32_t r = run_of_key[key];
					if (r == no_run)
						continue;
					run = r;
				}
				else if (keyed_contract) {
					const size_t key = key_contract_A[ptrA];
					size_t low = lo, high = runsB;
					while (low < high) {
						const size_t mid = low + (high - low) / 2;
						if (key > run_key[mid])
							low = mid + 1;
						else
							high = mid;
					}

					// every remaining contract tuple of the row is larger than every one of B
					if (low == runsB)
						break;

					lo = low;

					if (key != run_key[low])
						continue;

					run = low;
				}
				else {
					auto key = index_A_cache.data() + ptrA * i1i2_size;
					size_t low = lo, high = runsB;
					while (low < high) {
						const size_t mid = low + (high - low) / 2;
						if (lexico_compare(index_B_cache.data() + rowptrB[mid] * i1i2_size, key, i1i2_size) < 0)
							low = mid + 1;
						else
							high = mid;
					}

					if (low == runsB)
						break;

					lo = low;

					if (lexico_compare(index_B_cache.data() + rowptrB[low] * i1i2_size, key, i1i2_size) != 0)
						continue;

					run = low;
				}

				if (work_only && cached_runs)
					run_of_entry[ptrA] = static_cast<uint32_t>(run);

				// the contract tuples of a row are distinct, so the runs it reaches are disjoint
				if (!work_only) {
					run_first.push_back(rowptrB[run]);
					run_last.push_back(rowptrB[run + 1]);
					run_val->push_back(val_A_at(ptrA));
				}
				work += rowptrB[run + 1] - rowptrB[run];
			}
			return work;
		};

		// Only rows reaching at least three runs use an accumulator. Keep the heap for
		// very wide or sparsely occupied key spaces.
		size_t width = keyed_leftB ? stride_leftB[0] * dimsC[left_size_A] : 0;
		if (!width || width > (1u << 21) || width / 32 > B.nnz() || runsB < 3 ||
			std::adjacent_find(rowptrA.begin(), rowptrA.end(),
				[](size_t first, size_t last) { return last - first >= 3; }) == rowptrA.end())
			width = 0;

		// A single index is its own slot. Rank longer free tuples in key order so that
		// only tuples that occur in B take a slot and the two-run merge keeps its order.
		if (width && !single_leftB) {
			std::vector<uint32_t> slot(width);
			for (auto key : key_leftB)
				slot[key] = 1;
			uint32_t count = 0;
			for (auto& s : slot)
				if (s) s = count++;
			width = count;
			for (auto& key : key_leftB)
				key = slot[key];
		}

		const size_t rows = rowptrA.size() - 1;
		const bool parallel = pool && rows >= 2 * nthread;
		const size_t workers = parallel ? nthread : 1;
		if (width > (64u << 20) / (sizeof(size_t) + workers * (sizeof(T) + 1)))
			width = 0;
		// All contributions to a slot have the same suffix. Any one of their
		// positions in B identifies it when the final coordinates are written.
		std::vector<size_t> free_entry(width);
		if (width)
			for (size_t b = 0; b < B.nnz(); b++)
				free_entry[key_leftB_at(b)] = b;
		dense_cache_t<T> sums(workers * width);
		std::vector<nonzero_cols> touched;
		if (width)
			touched.assign(workers, nonzero_cols(width));

		// Match only the contracted indices and values. The free indices of A
		// change the output prefix, but leave the suffixes and values intact.
		constexpr bool modular = std::is_same_v<T, ulong>;
		std::vector<size_t> previous;
		auto find_repeats = [&](size_t first, size_t last) {
			if constexpr (modular) {
				// A block reads only its own completed rows. Cap the table at 64K slots.
				const auto bits = std::min<size_t>(std::bit_width(last - first) + 1, 16);
				std::vector<size_t> table(size_t(1) << bits, rows);
				constexpr uint64_t multiplier = 0x9e3779b97f4a7c15ULL;
				for (size_t k = first; k < last; k++) {
					const size_t start = rowptrA[k], n = rowptrA[k + 1] - start;
					uint64_t hash = n;
					for (size_t p = start; p < start + n; p++) {
						hash = hash * multiplier + key_contract_A[p];
						hash = hash * multiplier + val_A_at(p);
					}
					auto& r = table[(hash * multiplier) >> (64 - bits)];
					// A collision just replaces the slot. Never reuse a row on hash alone.
					if (r != rows && rowptrA[r + 1] - rowptrA[r] == n) {
						const size_t other = rowptrA[r];
						size_t j = 0;
						while (j < n && key_contract_A[other + j] == key_contract_A[start + j]
							&& val_A_at(other + j) == val_A_at(start + j))
							j++;
						if (j == n) {
							previous[k] = r;
							continue;
						}
					}
					previous[k] = r = k;
				}
			}
		};

		auto contract_rows = [&](size_t first, size_t last, size_t worker, auto begin_row, auto emit) {
			std::vector<size_t> run_first, run_last, pos;
			std::vector<std::pair<size_t, size_t>> heap;
			std::vector<T> run_val;

			for (size_t k = first; k < last; k++) {
				if (!begin_row(k))
					continue;

				run_first.clear();
				run_last.clear();
				run_val.clear();
				select(k, run_first, run_last, &run_val);

				const size_t m = run_first.size();
				if (m == 0)
					continue;

				// The one- and two-run shortcuts require distinct tuples within each run.
				// The accumulator and heap also sum duplicate input coordinates.
				if (m == 1 && left_size_B > 0 && distinct_B) {
					for (size_t ptrB = run_first[0]; ptrB < run_last[0]; ptrB++)
						emit(ptrB, scalar_mul(run_val[0], val_B_at(ptrB), F));
				}
				// with no free index a run holds the entries that share the whole index vector, so the
				// row adds up to a single position and there is nothing to merge
				else if (left_size_B == 0) {
					T entry = 0;
					for (size_t j = 0; j < m; j++) {
						for (size_t ptrB = run_first[j]; ptrB < run_last[j]; ptrB++)
							entry = scalar_add(entry, scalar_mul(run_val[j], val_B_at(ptrB), F), F);
					}
					emit(0, std::move(entry));
				}
				// two runs merge with two pointers, which beats a heap of two entries
				else if (m == 2 && distinct_B) {
					size_t p0 = run_first[0], p1 = run_first[1];
					auto advance = [&](const size_t j, const size_t ptrB) {
						emit(ptrB, scalar_mul(run_val[j], val_B_at(ptrB), F));
						};

					while (p0 < run_last[0] && p1 < run_last[1]) {
						const int cmp = compare_free(p0, p1);
						if (cmp < 0) {
							advance(0, p0);
							p0++;
						}
						else if (cmp > 0) {
							advance(1, p1);
							p1++;
						}
						else {
							emit(p0, scalar_add(scalar_mul(run_val[0], val_B_at(p0), F),
								scalar_mul(run_val[1], val_B_at(p1), F), F));
							p0++;
							p1++;
						}
					}
					while (p0 < run_last[0])
						advance(0, p0++);
					while (p1 < run_last[1])
						advance(1, p1++);
				}
				else if (width) {
					const size_t offset = worker * width;
					auto& active = touched[worker];
					for (size_t j = 0; j < m; j++) {
						auto accumulate = [&](auto multiply) {
							for (size_t b = run_first[j]; b < run_last[j]; b++) {
								const size_t x = key_leftB_at(b);
								auto& sum = sums.data()[offset + x];
								auto product = multiply(val_B_at(b));
								if (active.test(x))
									sum = scalar_add(sum, product, F);
								else {
									active.insert(x);
									sum = std::move(product);
								}
							}
						};
						if constexpr (modular) {
							// Shoup needs a spare bit, and the division pays off on long runs.
							const ulong a = run_val[j], p = F.get_prime();
							if (F.mod.norm && a < p && run_last[j] - run_first[j] >= 8) {
								const ulong pre = n_mulmod_precomp_shoup(a, p);
								accumulate([&](ulong b) { return n_mulmod_shoup(a, b, pre, p); });
								continue;
							}
						}
						accumulate([&](const T& b) { return scalar_mul(run_val[j], b, F); });
					}
					// A partial sum can cancel and later become nonzero. Filter only at emission.
					active.enumerate_and_clear([&](size_t, size_t x) {
						emit(free_entry[x], std::move(sums.data()[offset + x]));
					});
				}
				// several runs are merged: the smallest of the entries that wait at their fronts comes
				// first, and the ones that share a free tuple are added up
				else {
					pos.resize(m);

					const bool keyed = keyed_leftB;

					// the heap holds the key of the entry at the front of a run next to the slot of that
					// run, so that two runs compare with one comparison; without keys their free tuples
					// are walked instead
					heap.clear();
					for (size_t j = 0; j < m; j++) {
						pos[j] = run_first[j];
						heap.emplace_back(keyed ? key_leftB_at(pos[j]) : 0, j);
					}

					auto free_front = [&](const size_t j) {
						return index_leftB_cache.data() + pos[j] * left_size_B;
						};
					auto later = [&](const std::pair<size_t, size_t>& a, const std::pair<size_t, size_t>& b) {
						if (keyed)
							return a.first > b.first;
						return lexico_compare(free_front(a.second), free_front(b.second), left_size_B) > 0;
						};
					// restore the heap after its front has been replaced: one sift down, where popping and
					// pushing would adjust it twice
					auto sift_down = [&](size_t i) {
						const size_t n = heap.size();
						for (;;) {
							size_t c = 2 * i + 1;
							if (c >= n)
								break;
							if (c + 1 < n && later(heap[c], heap[c + 1]))
								c++;
							if (!later(heap[i], heap[c]))
								break;
							std::swap(heap[i], heap[c]);
							i = c;
						}
						};
					std::make_heap(heap.begin(), heap.end(), later);

					while (!heap.empty()) {
						// free_min stays valid: only the positions move below, not the cache
						const size_t b = pos[heap.front().second];
						const index_p free_min = index_leftB_cache.data() + b * left_size_B;
						const size_t key_min = heap.front().first;
						T entry = 0;

						// the runs whose front holds the smallest free tuple share one entry
						do {
							const size_t j = heap.front().second;
							const size_t ptr = pos[j];
							// a run that still has entries keeps its place, an exhausted one loses its front
							if (++pos[j] < run_last[j]) {
								heap.front() = { keyed ? key_leftB_at(pos[j]) : 0, j };
								sift_down(0);
							}
							else {
								std::pop_heap(heap.begin(), heap.end(), later);
								heap.pop_back();
							}
							entry = scalar_add(entry, scalar_mul(run_val[j], val_B_at(ptr), F), F);
						} while (!heap.empty() && (keyed ? heap.front().first == key_min
							: lexico_compare(free_front(heap.front().second), free_min, left_size_B) == 0));

						emit(b, std::move(entry));
					}
				}
			}
		};

		auto set_prefix = [&](size_t k, index_v& index) {
			const auto prefix = A.index(permA_at(rowptrA[k]));
			for (size_t l = 0; l < left_size_A; l++)
				index[l] = prefix[index_perm_A[l]];
		};

		if (!parallel) {
			index_v index(dimsC.size());
			contract_rows(0, rows, 0, [&](size_t k) {
				set_prefix(k, index);
				return true;
			}, [&](size_t b, T&& value) {
				if (value == 0)
					return;
				if (left_size_B)
					std::copy_n(index_leftB_cache.data() + b * left_size_B, left_size_B, index.data() + left_size_A);
				C.push_back(index, value);
			});
			C.shrink_to_fit();
			return C;
		}

		size_t nblocks = rows < 64 * nthread ? nthread : 8 * nthread;

		// the work of a row is the number of entries of B that it reads, which varies widely from
		// row to row, so the rows are handed to the blocks by that work instead of by their number
		std::vector<size_t> work_till(rows + 1, 0);
		pool->detach_loop(0, rows, [&](const size_t k) {
			// only the work is needed, so the two vectors stay empty and no row allocates
			std::vector<size_t> run_first, run_last;
			work_till[k + 1] = select(k, run_first, run_last, nullptr);
		}, nblocks);
		pool->wait();
		for (size_t k = 0; k < rows; k++)
			work_till[k + 1] += work_till[k];

		const size_t allwork = work_till[rows];

		std::vector<std::pair<size_t, size_t>> ranges(nblocks);
		size_t start = 0;
		for (size_t i = 0; i < nblocks; i++) {
			const size_t target = static_cast<size_t>(static_cast<unsigned long long>(allwork) * (i + 1) / nblocks);
			size_t end = start;
			while (end < rows && work_till[end] < target)
				end++;
			if (end == start && end < rows)
				end++;
			ranges[i] = { start, end };
			start = end;
		}
		ranges[nblocks - 1].second = rows;

		// Keep each distinct result row once, as positions in B and coefficients.
		// Prefix sums over the block sizes then give disjoint final COO slices.
		const bool reuse = modular && keyed_contract && allwork / A.nnz() >= 32;
		const size_t max_row_nnz = left_size_B == 0 ? 1 : (width ? width : B.nnz());
		if (reuse)
			previous.resize(rows);
		auto assemble = [&](auto slot) {
			using slot_t = decltype(slot);
			using value_t = std::conditional_t<modular, slot_t, T>;
			using entry_t = std::pair<slot_t, value_t>;
			struct block {
				std::vector<size_t> offsets;
				std::vector<entry_t> entries;
			};
			// Blocks have roughly equal work. If many products collapse into the
			// same slots, use the last block on each worker to size the next one.
			const size_t initial = (128u << 20) / nblocks / sizeof(entry_t);
			std::vector<size_t> reserve_hint(workers, initial);
			std::vector<block> blocks(nblocks);
			std::vector<size_t> start_pos(nblocks + 1);
			pool->detach_sequence(0, nblocks, [&](size_t i) {
				const auto [first, last] = ranges[i];
				block part;
				if (reuse)
					find_repeats(first, last);

				// Allow for overlaps and avoid reserving space for repeated rows.
				size_t capacity = 0;
				for (size_t k = first; k < last; k++) {
					if (reuse && previous[k] != k)
						continue;
					const size_t work = work_till[k + 1] - work_till[k];
					capacity += std::min(work, max_row_nnz);
				}
				const size_t worker = thread_id();
				part.entries.reserve(std::min(capacity, reserve_hint[worker]));
				part.offsets.resize(last - first + 1);
				size_t repeated = 0;
				contract_rows(first, last, worker, [&](size_t k) {
					part.offsets[k - first] = part.entries.size();
					if (!reuse || previous[k] == k)
						return true;
					const size_t r = previous[k] - first;
					repeated += part.offsets[r + 1] - part.offsets[r];
					return false;
				}, [&](size_t b, T&& value) {
					if (value == 0)
						return;
					if constexpr (modular)
						part.entries.emplace_back(static_cast<slot_t>(b), static_cast<slot_t>(value));
					else
						part.entries.emplace_back(b, std::move(value));
				});
				const size_t used = part.entries.size();
				part.offsets.back() = used;
				start_pos[i + 1] = used + repeated;

				// Leave room for variation, but release large unused tails before
				// allocating C. Both growth and trimming stay local to this worker.
				reserve_hint[worker] = used < capacity / 2 ? std::min(initial, used + used / 4) : initial;
				if (used < part.entries.capacity() / 2)
					part.entries.shrink_to_fit();
				blocks[i] = std::move(part);
			});
			pool->wait();

			for (size_t i = 0; i < nblocks; i++)
				start_pos[i + 1] += start_pos[i];
			C.data.reserve(start_pos.back(), /*for_overwrite=*/true);
			C.resize(start_pos.back());

			pool->detach_sequence(0, nblocks, [&](size_t i) {
				const auto [first, last] = ranges[i];
				auto part = std::move(blocks[i]);
				index_v prefix(left_size_A);
				size_t out = start_pos[i];
				for (size_t k = first; k < last; k++) {
					const size_t r = (reuse ? previous[k] : k) - first;
					const size_t begin = part.offsets[r], end = part.offsets[r + 1];
					if (begin == end)
						continue;
					set_prefix(k, prefix);
					// Only plain modular coefficients can occur in more than one row.
					for (size_t j = begin; j < end; j++) {
						auto& [b, value] = part.entries[j];
						auto dst = C.index(out);
						C.val(out++) = std::move(value);
						if (left_size_A == 2 && left_size_B == 2) {
							std::copy_n(prefix.data(), 2, dst);
							std::copy_n(index_leftB_cache.data() + 2 * size_t(b), 2, dst + 2);
						}
						else {
							for (size_t l = 0; l < left_size_A; l++)
								dst[l] = prefix[l];
							for (size_t l = 0; l < left_size_B; l++)
								dst[left_size_A + l] = index_leftB_cache[b * left_size_B + l];
						}
					}
				}
			});
			pool->wait();
		};
		// Both the suffix position and a reduced coefficient must fit.
		if constexpr (modular) {
			const auto bound = std::max<uint64_t>(B.nnz(), F.get_prime());
			if (bound <= UINT16_MAX)
				assemble(uint16_t{});
			else if (bound <= UINT32_MAX)
				assemble(uint32_t{});
			else
				assemble(uint64_t{});
		}
		else
			assemble(size_t{});
		return C;
	}

	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_contract(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const size_t i, const size_t j, const field_t& F, thread_pool* pool = nullptr) {

		return tensor_contract(A, B, std::vector<size_t>{ i }, std::vector<size_t>{ j }, F, pool);
	}

	// contract the a-th index of A with the 0-th index of B, then move the remaining indices of B into
	// the slot of the contracted index: the result has rank A.rank() + B.rank() - 2 and the order
	// [A[0..a-1], B[1], A[a+1..], B[2..]], so that contracting with a matrix reads like a matrix
	// product. The result is sorted unless sort_ind is false.
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_contract_2(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const size_t a, const field_t& F, thread_pool* pool = nullptr, const bool sort_ind = true) {

		const size_t rankA = A.rank();
		const size_t rankB = B.rank();

		if (rankA == 0 || rankB == 0 || a >= rankA) {
			std::cerr << "Error: tensor_contract_2: cannot contract index " << a << " of a rank " << rankA
				<< " tensor with a rank " << rankB << " tensor." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		// tensor_contract returns the order [A except a] ++ [B except 0], so perm[i] is the old slot of
		// the new slot i, and the rank of the result fixes the size of perm
		auto C = tensor_contract(A, B, a, 0, F, pool);
		if (a + 1 == rankA || rankB == 1)
			return C;

		std::vector<size_t> perm;
		perm.reserve(rankA + rankB - 2);
		for (size_t k = 0; k < a; k++)
			perm.push_back(k);
		perm.push_back(rankA - 1);
		for (size_t k = a; k + 1 < rankA; k++)
			perm.push_back(k);
		for (size_t k = rankA; k + 1 < rankA + rankB - 1; k++)
			perm.push_back(k);

		C.transpose_replace(perm, pool, sort_ind);

		return C;
	}

	// self contraction: C[rest] = sum_k A[..., i=k, ..., j=k, ...], requires i != j
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_contract(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const size_t i, const size_t j, const field_t& F, thread_pool* pool = nullptr) {

		using index_v = std::vector<index_t>;
		using index_p = index_t*;

		if (i >= A.rank() || j >= A.rank()) {
			std::cerr << "Error: tensor_contract: cannot contract index " << i << " and " << j << " of a rank "
				<< A.rank() << " tensor." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		if (i == j) {
			std::cerr << "Error: tensor_contract: The two contraction indices must be different." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		const auto rank = A.rank();
		std::vector<size_t> dimsC, free_axes;
		for (size_t k = 0; k < rank; k++) {
			if (k != i && k != j) {
				dimsC.push_back(A.dim(k));
				free_axes.push_back(k);
			}
		}

		std::vector<size_t> equal_ind_list;

		// search for the same indices
		if (pool != nullptr && A.nnz() >= scan_parallel_threshold) {
			// the scan is a plain pass over the tensor and is what the serial version spends most of
			// its time on, so above the threshold it is worth handing its blocks to the pool
			const size_t nthread = pool->get_thread_count();
			const size_t nblocks = A.nnz() < 64 * nthread ? nthread : 8 * nthread;
			std::vector<std::vector<size_t>> parts(nblocks);

			pool->detach_loop(0, nblocks, [&](const size_t blk) {
				const size_t first = A.nnz() * blk / nblocks;
				const size_t last = A.nnz() * (blk + 1) / nblocks;
				auto& part = parts[blk];
				for (size_t k = first; k < last; k++) {
					if (A.index(k)[i] == A.index(k)[j])
						part.push_back(k);
				}
				}, nblocks);
			pool->wait();

			size_t total = 0;
			for (auto& part : parts)
				total += part.size();
			equal_ind_list.reserve(total);
			// the blocks cover increasing ranges of k, so the concatenation keeps the order
			for (auto& part : parts) {
				equal_ind_list.insert(equal_ind_list.end(), part.begin(), part.end());
				std::vector<size_t>().swap(part);
			}
		}
		else {
			for (size_t k = 0; k < A.nnz(); k++) {
				if (A.index(k)[i] == A.index(k)[j]) {
					equal_ind_list.push_back(k);
				}
			}
		}

		sparse_tensor<T, index_t, SPARSE_COO> C(dimsC, 0);
		if (equal_ind_list.empty())
			return C;

		// Only the free axes determine the output order. Sort the matches themselves.
		auto by_index = [&](size_t a, size_t b) {
			return lexico_compare(A.index(a), A.index(b), free_axes) < 0;
		};
		if (!std::is_sorted(equal_ind_list.begin(), equal_ind_list.end(), by_index))
			parallel_sort(equal_ind_list.begin(), equal_ind_list.end(), by_index, pool);

		std::vector<size_t> rowptr{ 0 };
		for (size_t k = 1; k < equal_ind_list.size(); k++)
			if (by_index(equal_ind_list[k - 1], equal_ind_list[k]))
				rowptr.push_back(k);
		rowptr.push_back(equal_ind_list.size());

		auto merge_rows = [&](auto& out, size_t first, size_t last) {
			index_v indexC(free_axes.size());
			for (size_t k = first; k < last; ++k) {
				T entry = 0;
				for (size_t m = rowptr[k]; m < rowptr[k + 1]; ++m)
					entry = scalar_add(entry, A.val(equal_ind_list[m]), F);
				if (entry == 0)
					continue;
				const auto src = A.index(equal_ind_list[rowptr[k]]);
				for (size_t l = 0; l < free_axes.size(); ++l)
					indexC[l] = src[free_axes[l]];
				out.push_back(indexC, entry);
			}
		};

		// the merge cost scales with the number of matched entries, so a small match set stays on one
		// thread even when a pool is available, since the dispatch overhead would dominate
		if (pool != nullptr && equal_ind_list.size() >= scan_parallel_threshold
			&& rowptr.size() - 1 >= 2 * pool->get_thread_count()) {
			const size_t nrows = rowptr.size() - 1;
			const size_t nthread = pool->get_thread_count();
			const size_t nblocks_max = nrows < 64 * nthread ? nthread : 8 * nthread;

			// a row is the set of entries that share the free tuple and its length varies widely, so
			// the blocks take whole rows and are cut by the accumulated length of the rows instead of
			// by their number
			std::vector<std::pair<size_t, size_t>> ranges;
			ranges.reserve(nblocks_max);
			const size_t target = rowptr[nrows] / nblocks_max + 1;
			size_t start = 0, work = 0;
			for (size_t k = 0; k + 1 < nrows; k++) {
				work += rowptr[k + 1] - rowptr[k];
				if (work >= target && ranges.size() + 1 < nblocks_max) {
					ranges.push_back({ start, k + 1 });
					start = k + 1;
					work = 0;
				}
			}
			ranges.push_back({ start, nrows });

			const size_t nblocks = ranges.size();

			// the blocks (not the threads) fix the order of the merged result, since the
			// scheduler decides which thread runs which block
			std::vector<sparse_tensor<T, index_t, SPARSE_COO>> Cs(nblocks, C);

			pool->detach_sequence(0, nblocks, [&](size_t blk) {
				merge_rows(Cs[blk], ranges[blk].first, ranges[blk].second);
			});
			pool->wait();

			// merge the results: the blocks cover increasing rows, so Cs is ordered
			size_t allnnz = 0;
			std::vector<size_t> start_pos(nblocks);
			for (size_t blk = 0; blk < nblocks; blk++) {
				start_pos[blk] = allnnz;
				allnnz += Cs[blk].nnz();
			}

			C.reserve(allnnz);
			C.resize(allnnz);
			pool->detach_loop(0, nblocks, [&](size_t blk) {
				auto tmpnnz = Cs[blk].nnz();
				T* valptr = C.data.valptr + start_pos[blk];
				index_p colptr = C.data.colptr + start_pos[blk] * C.rank();
				s_copy(colptr, Cs[blk].data.colptr, tmpnnz * C.rank());
				s_copy(valptr, Cs[blk].data.valptr, tmpnnz);
				Cs[blk].clear();
				});
			pool->wait();
		}
		else {
			merge_rows(C, 0, rowptr.size() - 1);
		}

		// the sequential path above grows C by push_back, so the result can hold twice what it needs;
		// the parallel merge already reserved exactly
		C.shrink_to_fit();
		return C;
	}

	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_dot(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const field_t& F, thread_pool* pool = nullptr) {

		// otherwise A.rank() - 1 wraps around
		if (A.rank() == 0 || B.rank() == 0) {
			std::cerr << "Error: tensor_dot: cannot contract a rank 0 tensor." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		return tensor_contract(A, B, A.rank() - 1, 0, F, pool);
	}

	// usually B is a matrix, and A is a tensor, we want to contract all the dimensions of A with B
	// e.g. change a basis of a tensor
	// we always require that B is sorted
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> tensor_transform(
		const sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const size_t start_index, const field_t& F, thread_pool* pool = nullptr) {

		auto rank = A.rank();
		if (start_index >= rank) {
			std::cerr << "Error: tensor_transform: cannot start at index " << start_index << " of a rank "
				<< rank << " tensor." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		// A keeps its relative index order (B's remaining indices are appended at the end), so the next
		// index to contract with B is again at start_index: i only counts the contractions
		auto C = tensor_contract(A, B, start_index, 0, F, pool);
		for (size_t i = start_index + 1; i < rank; i++) {
			C = tensor_contract(C, B, start_index, 0, F, pool);
		}

		return C;
	}

	template <typename index_t, typename T>
	void tensor_transform_replace(
		sparse_tensor<T, index_t, SPARSE_COO>& A,
		const sparse_tensor<T, index_t, SPARSE_COO>& B,
		const size_t start_index, const field_t& F, thread_pool* pool = nullptr) {

		auto rank = A.rank();
		if (start_index >= rank) {
			std::cerr << "Error: tensor_transform_replace: cannot start at index " << start_index << " of a rank "
				<< rank << " tensor." << std::endl;
			return;
		}

		// start_index does not move either, see tensor_transform
		for (size_t i = start_index; i < rank; i++) {
			A = tensor_contract(A, B, start_index, 0, F, pool);
		}
	}

	namespace detail {
		// The blocks share no output coordinates. Concatenate them in parallel
		// and restore label order if different factors' free axes interleave.
		template <typename tensor>
		tensor assemble_sum(std::vector<tensor>& parts, thread_pool* pool, bool ordered = false) {
			const size_t blocks = parts.size();
			tensor result(parts.front().dims(), 0);
			if (blocks == 1) {
				result = std::move(parts.front());
				result.shrink_to_fit();
			}
			else {
				std::vector<size_t> offsets(blocks + 1);
				for (size_t i = 0; i < blocks; i++)
					offsets[i + 1] = offsets[i] + parts[i].nnz();
				result.data.reserve(offsets.back(), /*for_overwrite=*/true);
				result.resize(offsets.back());
				pool->detach_sequence(size_t(0), blocks, [&](size_t i) {
					auto part = std::move(parts[i]);
					if (!part.nnz())
						return;
					std::copy_n(part.index(0), part.nnz() * part.rank(), result.index(offsets[i]));
					std::move(part.data.valptr, part.data.valptr + part.nnz(), result.data.valptr + offsets[i]);
				});
				pool->wait();
			}
			if (!ordered && !result.is_ordered_by())
				result.sort_indices(pool);
			return result;
		}

		// A bounded histogram estimates how many entries a matching key will
		// visit. Collisions only affect scheduling, never the actual join.
		inline constexpr size_t join_buckets = 1u << 16;

		// Cut only between output rows. Keep the prefix sum small even when
		// there are millions of rows, and never split a single large row.
		inline std::vector<size_t> join_blocks(size_t rows, size_t workers, auto row_work) {
			if (workers <= 1 || rows <= 1)
				return { 0, rows };
			const size_t stride = 1 + (rows - 1) / 4096;
			std::vector<double> prefix{ 0 };
			prefix.reserve(rows / stride + 2);
			for (size_t i = 0; i < rows; i += stride) {
				double work = 0;
				for (size_t r = i; r < std::min(rows, i + stride); r++)
					work += row_work(r);
				prefix.push_back(prefix.back() + work);
			}
			const double total = prefix.back();
			const size_t blocks = static_cast<size_t>(std::min<double>(4 * workers, 1 + total / join_parallel_threshold));
			std::vector<size_t> bounds{ 0 };
			for (size_t i = 1; i < blocks; i++) {
				auto it = std::lower_bound(prefix.begin(), prefix.end(), total * i / blocks);
				const size_t pos = (it - prefix.begin()) * stride;
				if (pos > bounds.back() && pos < rows)
					bounds.push_back(pos);
			}
			bounds.push_back(rows);
			return bounds;
		}

		// A path has one group of contracted axes between each pair of neighbors.
		template <typename index_t, typename T>
		std::optional<sparse_tensor<T, index_t, SPARSE_COO>> chain_sum(
			std::vector<sparse_tensor<T, index_t, SPARSE_COO>*> tensors,
			const auto& locations, const field_t& F, thread_pool* pool) {
			using tensor = sparse_tensor<T, index_t, SPARSE_COO>;
			using indices = std::vector<size_t>;
			size_t n = tensors.size();
			struct layer {
				indices in, free, out, dst;
				indices perm, rowptr;
				indices column, rep, next;
			};
			std::vector<std::map<size_t, indices>> edges(n);
			std::vector<layer> stages(n);
			indices dims;
			for (const auto& [label, loc] : locations) {
				const auto [i, axis] = loc.front();
				if (loc.size() == 1) {
					stages[i].free.push_back(axis);
					stages[i].dst.push_back(dims.size());
					dims.push_back(tensors[i]->dim(axis));
					continue;
				}
				if (loc.size() != 2)
					return std::nullopt;
				const auto [j, other] = loc.back();
				if (i == j || tensors[i]->dim(axis) != tensors[j]->dim(other))
					return std::nullopt;
				edges[i][j].push_back(axis);
				edges[j][i].push_back(other);
				if (edges[i].size() > 2 || edges[j].size() > 2)
					return std::nullopt;
			}

			// Follow the path even if the caller supplied the factors out of order.
			// Leave a fully contracted endpoint at the tail if possible.
			size_t head = n;
			for (size_t i = 0; i < n; i++)
				if (edges[i].size() == 1 && (head == n || stages[head].free.empty()))
					head = i;
			if (head == n)
				return std::nullopt;
			indices path{ head };
			while (!edges[path.back()].empty()) {
				const auto i = path.back(), j = edges[i].begin()->first;
				stages[i].out = std::move(edges[i].begin()->second);
				stages[j].in = std::move(edges[j].at(i));
				edges[j].erase(i);
				path.push_back(j);
			}
			if (path.size() != n)
				return std::nullopt;
			permute(path, tensors.data());
			permute(path, stages.data());

			auto reverse_path = [&] {
				std::reverse(tensors.begin(), tensors.begin() + n);
				std::reverse(stages.begin(), stages.begin() + n);
				for (size_t i = 0; i < n; i++)
					std::swap(stages[i].in, stages[i].out);
			};

			// A fully contracted tail can only remove coordinates from its neighbor.
			// Fold it once, instead of repeating that work for every left prefix.
			tensor ends[2];
			size_t side = 0;
			while (n > 2 && (stages[n - 1].free.empty() || stages.front().free.empty())) {
				if (!stages[n - 1].free.empty()) {
					reverse_path();
					side = 1;
				}
				auto& tail = ends[side];
				auto& s = stages[n - 2];
				tail = tensor_contract(*tensors[n - 2], *tensors[n - 1], s.out, stages[n - 1].in, F, pool);
				if (!tail.nnz())
					return tensor(dims);
				for (auto axes : { &s.in, &s.free })
					for (auto& axis : *axes)
						axis -= std::count_if(s.out.begin(), s.out.end(), [axis](size_t j) { return j < axis; });
				s.out.clear();
				--n;
				tensors[n - 1] = &tail;
			}
			if (n == 2) {
				auto result = tensor_contract(*tensors[0], *tensors[1], stages[0].out, stages[1].in, F, pool);
				// The binary operation preserves operand axis order. Restore label order.
				indices perm(dims.size());
				for (size_t i = 0; i < n; i++) {
					const auto& s = stages[i];
					auto order = perm_init(s.free.size());
					std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return s.free[a] < s.free[b]; });
					for (size_t j = 0; j < order.size(); j++)
						perm[s.dst[order[j]]] = (i ? stages[0].free.size() : 0) + j;
				}
				if (!is_identity_perm(perm))
					result.transpose_replace(perm, pool);
				return result;
			}

			// Compare the two possible first products by counting matching
			// pairs, without multiplying coefficients or storing either product.
			auto cost = [&](size_t i, size_t j, const indices& left, const indices& right) {
				const auto mask = std::bit_ceil(std::min(join_buckets, tensors[j]->nnz())) - 1;
				auto bucket = [mask](const auto* x, const indices& axes) {
					size_t h = 0;
					for (size_t k : axes)
						h = h * 1000003 + static_cast<size_t>(x[k]);
					return h & mask;
				};
				std::vector<size_t> freq(mask + 1);
				for (size_t e = 0; e < tensors[j]->nnz(); e++)
					++freq[bucket(tensors[j]->index(e), right)];
				double work = 0;
				for (size_t e = 0; e < tensors[i]->nnz(); e++)
					work += freq[bucket(tensors[i]->index(e), left)];
				// Prefer the leading output axis when the costs are close.
				return stages[i].dst.front() == 0 ? work : 2 * work;
			};
			if (cost(n - 1, n - 2, stages[n - 1].in, stages[n - 2].out) <
				cost(0, 1, stages[0].out, stages[1].in))
				reverse_path();

			// Number rows by the incoming labels, and columns by the free and
			// outgoing labels. Only tuples present in the input occupy a slot.
			constexpr size_t missing = std::numeric_limits<size_t>::max();
			size_t width = 0;
			for (size_t i = n; i-- > 0;) {
				const auto& a = *tensors[i];
				auto& s = stages[i];
				indices suffix = s.free;
				suffix.insert(suffix.end(), s.out.begin(), s.out.end());
				indices order = s.in;
				order.insert(order.end(), suffix.begin(), suffix.end());
				s.perm = a.gen_perm(order, pool);
				const auto& row_axes = i ? s.in : s.free;
				s.rowptr.push_back(0);
				for (size_t j = 1; j < a.nnz(); j++)
					if (lexico_compare(a.index(s.perm[j - 1]), a.index(s.perm[j]), row_axes))
						s.rowptr.push_back(j);
				s.rowptr.push_back(a.nnz());

				// Resolve a link once, even when many different prefixes reach it.
				auto lookup = [&](size_t e) {
					const auto& r = stages[i + 1];
					auto compare = [&](size_t k) {
						auto x = a.index(e);
						auto y = tensors[i + 1]->index(r.perm[r.rowptr[k]]);
						for (size_t l = 0; l < s.out.size(); l++) {
							if (x[s.out[l]] < y[r.in[l]]) return -1;
							if (x[s.out[l]] > y[r.in[l]]) return 1;
						}
						return 0;
					};
					size_t lo = 0, hi = r.rowptr.size() - 1;
					while (lo < hi) {
						size_t mid = lo + (hi - lo) / 2;
						if (compare(mid) > 0) lo = mid + 1;
						else hi = mid;
					}
					return lo + 1 < r.rowptr.size() && compare(lo) == 0 ? lo : missing;
				};
				if (i == 0) {
					s.next.resize(a.nnz());
					for (size_t e = 0; e < a.nnz(); e++)
						s.next[e] = lookup(e);
					break;
				}
				order = suffix;
				order.insert(order.end(), s.in.begin(), s.in.end());
				auto perm = a.gen_perm(order, pool);
				s.column.resize(a.nnz());
				for (auto e : perm) {
					if (s.rep.empty() || lexico_compare(a.index(s.rep.back()), a.index(e), suffix)) {
						s.rep.push_back(e);
						if (i + 1 < n)
							s.next.push_back(lookup(e));
					}
					s.column[e] = s.rep.size() - 1;
				}
				width += s.rep.size();
			}

			const auto& a = *tensors.front();
			const auto& first = stages.front();
			const size_t rows = first.rowptr.size() - 1;
			// Bound the additional per-worker accumulators, even for very wide chains.
			const size_t max_workers = std::max<size_t>(1, (64u << 20) / (sizeof(T) + 1) / width);
			const size_t limit = pool ? std::min<size_t>(pool->get_thread_count(), max_workers) : 1;
			const auto bounds = join_blocks(rows, limit, [&](size_t r) {
				const auto& ptr = stages[1].rowptr;
				double work = first.rowptr[r + 1] - first.rowptr[r];
				for (size_t p = first.rowptr[r]; p < first.rowptr[r + 1]; p++) {
					const auto row = first.next[first.perm[p]];
					if (row != missing)
						work += ptr[row + 1] - ptr[row];
				}
				return work;
			});
			const size_t blocks = bounds.size() - 1, workers = std::min(limit, blocks);
			std::vector<tensor> parts(blocks);
			auto run = [&](size_t worker) {
				std::vector<nonzero_cols> active;
				active.reserve(n);
				dense_cache_t<T> buffer(width);
				std::vector<T*> sums(n);
				size_t offset = 0;
				for (size_t i = 0; i < n; i++) {
					active.emplace_back(stages[i].rep.size());
					sums[i] = buffer.data() + offset;
					offset += stages[i].rep.size();
				}
				std::vector<index_t> index(dims.size());
				auto set_free = [&](size_t i, size_t e) {
					const auto& s = stages[i];
					for (size_t j = 0; j < s.free.size(); j++)
						index[s.dst[j]] = tensors[i]->index(e)[s.free[j]];
				};
				auto add = [&](size_t i, size_t row, const T& factor) {
					if (row == missing || factor == 0)
						return;
					const auto& s = stages[i];
					const auto& b = *tensors[i];
					for (size_t j = s.rowptr[row]; j < s.rowptr[row + 1]; j++) {
						const size_t e = s.perm[j], x = s.column[e];
						if (i + 1 < n && s.next[x] == missing)
							continue;
						auto v = scalar_mul(factor, b.val(e), F);
						if (active[i].test(x))
							sums[i][x] = scalar_add(sums[i][x], v, F);
						else {
							active[i].insert(x);
							sums[i][x] = std::move(v);
						}
					}
				};
				for (size_t block = worker; block < blocks; block += workers) {
					auto& result = parts[block];
					result = tensor(dims);
					// A column is (free tuple, outgoing tuple). Finish the sum over
					// incoming labels before passing a coefficient to the next layer.
					// When the free tuple changes, drain that layer before changing
					// the prefix. No intermediate tensor survives across prefixes.
					auto flush = [&](auto& self, size_t i) -> void {
						const auto& s = stages[i];
						const auto& b = *tensors[i];
						size_t last = missing;
						active[i].enumerate_and_clear([&](size_t, size_t x) {
							const auto& v = sums[i][x];
							if (v == 0)
								return;
							const size_t e = s.rep[x];
							if (i + 1 == n) {
								set_free(i, e);
								result.push_back(index, v);
							}
							else {
								if (last == missing || lexico_compare(b.index(last), b.index(e), s.free)) {
									if (last != missing)
										self(self, i + 1);
									set_free(i, e);
									last = e;
								}
								add(i + 1, s.next[x], v);
							}
						});
						if (last != missing)
							self(self, i + 1);
					};
					for (size_t r = bounds[block]; r < bounds[block + 1]; r++) {
						set_free(0, first.perm[first.rowptr[r]]);
						for (size_t p = first.rowptr[r]; p < first.rowptr[r + 1]; p++) {
							size_t e = first.perm[p];
							add(1, first.next[e], a.val(e));
						}
						flush(flush, 1);
					}
				}
			};
			if (workers > 1) {
				pool->detach_sequence(size_t(0), workers, run);
				pool->wait();
			}
			else
				run(0);
			return assemble_sum(parts, pool);
		}

		using label_map = std::map<size_t, std::vector<std::pair<size_t, size_t>>>;

		inline label_map locate_axes(const std::vector<std::vector<size_t>>& labels) {
			label_map locations;
			for (size_t i = 0; i < labels.size(); i++)
				for (size_t j = 0; j < labels[i].size(); j++)
					locations[labels[i][j]].emplace_back(i, j);
			return locations;
		}

		template <typename index_t, typename T>
		sparse_tensor<T, index_t, SPARSE_COO> join_sum(
			const std::vector<sparse_tensor<T, index_t, SPARSE_COO>*>& tensors,
			const label_map& locations, const field_t& F, thread_pool* pool) {
			using tensor = sparse_tensor<T, index_t, SPARSE_COO>;
			using indices = std::vector<size_t>;
			using axis = std::pair<size_t, size_t>;
			const size_t nt = tensors.size();
			const bool empty = std::any_of(tensors.begin(), tensors.end(), [](const auto* a) { return !a->nnz(); });

			// Keep one sorted permutation per input. A shared label narrows a
			// contiguous range in every participating input at the same time.
			struct factor {
				indices free, dst, shared, order, perm, column, rep;
				std::vector<axis> diagonal;
				size_t last = 0;
			};
			struct step {
				std::vector<axis> axes;
				indices finish, sums, boundary;
				size_t parent = 0, next = 0, depth = 0, extent = 0, slots = 0;
				size_t support = std::numeric_limits<size_t>::max();
				bool emits = false, reuse = false;
			};
			std::vector<factor> factors(nt);
			std::vector<step> plan(1); // virtual root
			std::vector<axis> free_axes;
			indices dims;
			size_t anchor = nt;
			for (const auto& [label, loc] : locations) {
				if (loc.size() == 1) {
					const auto [i, j] = loc.front();
					free_axes.push_back(loc.front());
					factors[i].free.push_back(j);
					factors[i].dst.push_back(dims.size());
					dims.push_back(tensors[i]->dim(j));
					if (anchor == nt || tensors[i]->nnz() > tensors[anchor]->nnz())
						anchor = i;
					continue;
				}
				std::vector<axis> axes;
				for (const auto& [i, j] : loc) {
					if (!axes.empty() && axes.back().first == i)
						factors[i].diagonal.emplace_back(axes.back().second, j);
					else
						axes.emplace_back(i, j);
				}
				if (axes.size() > 1) {
					for (auto [i, j] : axes)
						factors[i].shared.push_back(plan.size());
					auto [i, j] = axes.front();
					auto& node = plan.emplace_back();
					node.extent = tensors[i]->dim(j);
					node.axes = std::move(axes);
				}
			}
			if (empty)
				return tensor(dims);

			// Prefer labels with small observed support, especially when several
			// participating factors have already been restricted by an ancestor.
			// Sample coordinates only. Declared dimensions can be arbitrarily wide.
			if (plan.size() > 2) {
				std::vector<index_t> sample;
				for (auto& s : plan) {
					for (auto [i, j] : s.axes) {
						const auto& a = *tensors[i];
						const size_t n = std::min<size_t>(a.nnz(), 512);
						sample.clear();
						for (size_t k = 0; k < n; k++)
							sample.push_back(a.index(k * a.nnz() / n)[j]);
						if (!std::is_sorted(sample.begin(), sample.end()))
							std::sort(sample.begin(), sample.end());
						const size_t distinct = std::unique(sample.begin(), sample.end()) - sample.begin();
						s.support = std::min(s.support, distinct);
						if (s.support == 1)
							break;
					}
				}
			}
			auto score = [&](size_t u) {
				size_t bound = 0;
				for (auto [i, j] : plan[u].axes)
					bound += i == anchor || factors[i].last != 0;
				return std::tuple{ nt - bound, plan[u].support, nt - plan[u].axes.size(), plan[u].axes.front() };
			};

			// Keep the traversal depth first. All labels of a factor must lie
			// on one path so that closed subtrees can be summed independently.
			indices order;
			auto visit = [&](auto& self, size_t u, size_t parent) -> void {
				plan[u].parent = parent;
				plan[u].depth = plan[parent].depth + 1;
				order.push_back(u);
				for (auto [i, j] : plan[u].axes) {
					factors[i].order.push_back(j);
					factors[i].last = u;
				}
				for (;;) {
					size_t best = 0;
					for (auto [i, j] : plan[u].axes)
						for (size_t v : factors[i].shared)
							if (!plan[v].depth && (!best || score(v) < score(best)))
								best = v;
					if (!best)
						break;
					self(self, best, u);
				}
			};
			while (order.size() + 1 < plan.size()) {
				size_t best = 0;
				for (size_t u = 1; u < plan.size(); u++)
					if (!plan[u].depth && (!best || score(u) < score(best)))
						best = u;
				visit(visit, best, 0);
			}

			indices leaves;
			for (size_t i = 0; i < nt; i++) {
				auto& f = factors[i];
				if (i == anchor)
					f.order.insert(f.order.begin(), f.free.begin(), f.free.end());
				else
					f.order.insert(f.order.end(), f.free.begin(), f.free.end());
				if (i == anchor || f.free.empty())
					plan[f.last].finish.push_back(i);
				else {
					plan[f.last].emits = true;
					leaves.push_back(i);
				}
				const auto& a = *tensors[i];
				const bool full = f.order.size() == a.rank();
				f.perm = full ? a.gen_perm(f.order, pool) : perm_init(a.nnz());
				std::erase_if(f.perm, [&](size_t e) {
					if (a.val(e) == 0)
						return true;
					for (auto [j, k] : f.diagonal)
						if (a.index(e)[j] != a.index(e)[k])
							return true;
					return false;
				});
				if (f.perm.empty())
					return tensor(dims);
				auto less = [&](size_t x, size_t y) { return lexico_compare(a.index(x), a.index(y), f.order) < 0; };
				if (!full && !std::is_sorted(f.perm.begin(), f.perm.end(), less))
					parallel_sort(f.perm.begin(), f.perm.end(), less, pool);
			}

			// Link the steps that contribute coordinates. All other steps are
			// independent sums, evaluated at the point where their inputs are fixed.
			size_t next = 0;
			for (size_t j = order.size(); j-- > 0;) {
				const size_t u = order[j];
				auto& s = plan[u];
				auto& parent = plan[s.parent];
				if (s.emits) {
					parent.emits = true;
					s.next = next;
					next = u;
				}
				else {
					parent.sums.push_back(u);
					// A closed sum depends only on the ancestor labels occurring in
					// its factors. Cache it only if some outer loop can reuse it.
					for (size_t i : s.finish) {
						const auto& labels = factors[i].shared;
						s.boundary.insert(s.boundary.end(), labels.begin(), labels.end());
						if (i == anchor)
							s.boundary.push_back(0);
					}
					std::erase(s.boundary, u);
					std::sort(s.boundary.begin(), s.boundary.end());
					s.boundary.erase(std::unique(s.boundary.begin(), s.boundary.end()), s.boundary.end());
					s.reuse = s.boundary.size() < s.depth - 1 + (anchor != nt);
					parent.boundary.insert(parent.boundary.end(), s.boundary.begin(), s.boundary.end());
				}
			}
			plan[0].next = next;

			// Each output prefix belongs to one block. For a scalar, splitting a
			// single factor's entries is sufficient by linearity.
			indices rows{ 0 };
			if (anchor != nt) {
				const auto& f = factors[anchor];
				const auto& a = *tensors[anchor];
				for (size_t j = 1; j < f.perm.size(); j++)
					if (lexico_compare(a.index(f.perm[j - 1]), a.index(f.perm[j]), f.free))
						rows.push_back(j);
				rows.push_back(f.perm.size());
			}
			const size_t pivot = anchor != nt ? anchor : (order.empty() ? 0 : plan[order.front()].axes.front().first);
			const size_t count = anchor == nt ? factors[pivot].perm.size() : rows.size() - 1;
			// The first shared coordinate is known for every pivot entry.
			// Its matching slice lengths distinguish wide joins from cheap scans.
			indices bounds{ 0, count };
			if (order.empty()) {
				double product = 1;
				for (size_t i : leaves)
					product *= factors[i].perm.size();
				bounds = join_blocks(count, pool ? pool->get_thread_count() : 1, [&](size_t r) {
					return anchor == nt ? 1.0 : rows[r + 1] - rows[r] + product;
				});
			}
			else if (pool && count > 1) {
				const auto& axes = plan[order.front()].axes;
				size_t pivot_axis = 0, size = 1;
				for (auto [i, j] : axes) {
					if (i == pivot)
						pivot_axis = j;
					else
						size = std::max(size, factors[i].perm.size());
				}
				const size_t mask = std::bit_ceil(std::min(size, join_buckets)) - 1;
				auto bucket = [&](size_t i, size_t j, size_t e) {
					return static_cast<size_t>(tensors[i]->index(e)[j]) & mask;
				};
				// Free slices form a Cartesian product. Closed factors
				// contribute scan work but no additional output coordinates.
				std::vector<double> products(mask + 1, 1);
				indices scans(mask + 1), lengths(mask + 1);
				for (auto [i, j] : axes) {
					if (i == pivot)
						continue;
					std::fill(lengths.begin(), lengths.end(), 0);
					for (size_t e : factors[i].perm)
						++lengths[bucket(i, j, e)];
					for (size_t k = 0; k <= mask; k++) {
						if (factors[i].free.empty())
							scans[k] += lengths[k];
						else
							products[k] *= lengths[k];
					}
				}
				bounds = join_blocks(count, pool->get_thread_count(), [&](size_t r) {
					const size_t first = anchor == nt ? r : rows[r];
					const size_t last = anchor == nt ? r + 1 : rows[r + 1];
					double work = last - first;
					for (size_t p = first; p < last; p++) {
						const size_t k = bucket(pivot, pivot_axis, factors[pivot].perm[p]);
						work += scans[k] + products[k];
					}
					return work;
				});
			}
			const size_t blocks = bounds.size() - 1;

			// Only labels crossing the boundary of a closed sum can affect it.
			// Use direct slots for small boundaries and a bounded hash table otherwise.
			const size_t memo_budget = (8u << 20) / plan.size();
			plan[0].extent = count;
			for (auto& s : plan) {
				if (!s.reuse)
					continue;
				s.slots = 1;
				for (size_t u : s.boundary) {
					const size_t n = plan[u].extent;
					if (!n || n > memo_budget / sizeof(std::optional<T>) / s.slots) {
						s.slots = 0;
						break;
					}
					s.slots *= n;
				}
			}

			// If a prefix fixes every shared label leading to a free axis,
			// each output can be written immediately, even in very wide spaces.
			bool reduce = plan[0].next != 0;
			if (reduce && count == factors[anchor].perm.size()) {
				const auto& shared = factors[anchor].shared;
				reduce = false;
				for (size_t u = plan[0].next; u; u = plan[u].next)
					if (std::find(shared.begin(), shared.end(), u) == shared.end())
						reduce = true;
			}

			// Rank a leaf's free tuples once. Mixed-radix column numbers then
			// identify complete output suffixes, independent of the contracted axes.
			std::sort(leaves.begin(), leaves.end(), [&](size_t i, size_t j) {
				return factors[i].dst.front() < factors[j].dst.front();
			});
			// Rows are traversed in anchor order, then in compressed column order.
			indices traversal;
			if (anchor != nt)
				traversal = factors[anchor].dst;
			for (size_t i : leaves)
				traversal.insert(traversal.end(), factors[i].dst.begin(), factors[i].dst.end());
			const bool natural = is_identity_perm(traversal);

			const size_t workers = pool ? std::min(blocks, size_t(pool->get_thread_count())) : 1;
			const size_t max_width = (64u << 20) / workers / (sizeof(T) + 1);
			size_t width = (reduce || !natural) ? 1 : 0;
			for (size_t i : leaves) {
				if (!width)
					break;
				auto& f = factors[i];
				const auto& a = *tensors[i];
				// A single small axis is already a column number.
				if (f.free.size() == 1 && a.dim(f.free[0]) <= max_width / width &&
					a.dim(f.free[0]) <= 4 * f.perm.size()) {
					size_t j = f.free[0], dim = a.dim(j);
					f.rep.resize(dim);
					f.column.reserve(f.perm.size());
					for (size_t e : f.perm) {
						const auto x = static_cast<size_t>(a.index(e)[j]);
						if (x >= dim)
							break;
						f.column.push_back(x);
						f.rep[x] = e;
					}
					if (f.column.size() == f.perm.size()) {
						width *= dim;
						continue;
					}
					f.rep.clear();
				}
				auto cols = perm_init(f.perm.size());
				auto less = [&](size_t x, size_t y) {
					return lexico_compare(a.index(f.perm[x]), a.index(f.perm[y]), f.free) < 0;
				};
				if (!std::is_sorted(cols.begin(), cols.end(), less))
					parallel_sort(cols.begin(), cols.end(), less, pool);
				f.column.resize(cols.size());
				for (size_t j : cols) {
					size_t e = f.perm[j];
					if (f.rep.empty() || lexico_compare(a.index(f.rep.back()), a.index(e), f.free))
						f.rep.push_back(e);
					f.column[j] = f.rep.size() - 1;
				}
				width = f.rep.size() <= max_width / width ? width * f.rep.size() : 0;
			}
			const bool ordered = natural && (width || !reduce);
			// Stable placement by the shortest prefix that leaves an ordered suffix.
			// E.g. for (i,k,j,l) -> (i,j,k,l), only j needs counting within each i.
			indices groups, cursor;
			std::vector<uint32_t> row_base, column_key;
			size_t bins = 1;
			if (width && !ordered) {
				const auto pos = perm_inverse(traversal);
				size_t split = dims.size() - 1;
				while (split && pos[split - 1] < pos[split])
					--split;
				const auto& a = factors[anchor];
				size_t prefix = 0;
				while (prefix < a.dst.size() && a.dst[prefix] == prefix)
					++prefix;

				// A group spanning blocks gets a separate counter per block. No
				// workers share counters, even when the leading prefix is empty.
				const indices axes(a.free.begin(), a.free.begin() + prefix);
				auto row_index = [&](size_t r) { return tensors[anchor]->index(a.perm[rows[r]]); };
				groups.push_back(0);
				row_base.resize(count);
				size_t segment = 0, block = 0;
				for (size_t r = 1; r < count; r++) {
					const bool next_group = prefix && lexico_compare(row_index(r - 1), row_index(r), axes);
					const bool next_block = r == bounds[block + 1];
					if (next_block)
						++block;
					if (next_group || next_block)
						++segment;
					if (next_group)
						groups.push_back(segment);
					row_base[r] = static_cast<uint32_t>(segment);
				}
				groups.push_back(segment + 1);

				// Rank only observed coordinates. A large declared dimension does
				// not require a large table. Row and column contributions are additive.
				const size_t limit = (64u << 20) / sizeof(size_t) / groups.back();
				indices stride(nt, 1), row_key(count);
				for (size_t l = leaves.size(); l-- > 1;)
					stride[leaves[l - 1]] = stride[leaves[l]] * factors[leaves[l]].rep.size();
				column_key.resize(width);
				while (split > prefix) {
					// Consecutive axes of one factor form a single observed tuple.
					const size_t owner = free_axes[split - 1].first;
					indices tuple;
					do {
						tuple.push_back(free_axes[--split].second);
					} while (split > prefix && free_axes[split - 1].first == owner);
					std::reverse(tuple.begin(), tuple.end());
					const auto& f = factors[owner];
					auto index_at = [&](size_t k) {
						return owner == anchor ? row_index(k) : tensors[owner]->index(f.rep[k]);
					};
					const size_t n = owner == anchor ? count : f.rep.size();
					auto ids = perm_init(n);
					auto less = [&](size_t x, size_t y) {
						return lexico_compare(index_at(x), index_at(y), tuple) < 0;
					};
					if (!std::is_sorted(ids.begin(), ids.end(), less))
						parallel_sort(ids.begin(), ids.end(), less, pool);
					std::vector<uint32_t> digit(n);
					size_t radix = 1;
					for (size_t j = 1; j < n; j++) {
						if (less(ids[j - 1], ids[j]))
							++radix;
						digit[ids[j]] = static_cast<uint32_t>((radix - 1) * bins);
					}
					if (radix > limit / bins) {
						bins = 0;
						break;
					}
					if (owner == anchor) {
						for (size_t r = 0; r < count; r++)
							row_key[r] += digit[r];
					}
					else {
						for (size_t c = 0; c < width; c++)
							column_key[c] += digit[c / stride[owner] % n];
					}
					bins *= radix;
				}
				if (bins) {
					for (size_t r = 0; r < count; r++)
						row_base[r] = static_cast<uint32_t>(row_base[r] * bins + row_key[r]);
					cursor.resize(groups.back() * bins);
				}
				else {
					// Leave oversized layouts to the bounded group sort below.
					std::vector<uint32_t>().swap(row_base);
					std::vector<uint32_t>().swap(column_key);
					indices().swap(groups);
				}
			}

			// Store a prefix just once per row. At most 64 MiB of slots fit the
			// dense path, so even the widest column number fits in 32 bits.
			struct row_block {
				std::vector<uint32_t> columns;
				std::vector<T> values;
			};
			constexpr bool modular = std::is_same_v<T, ulong>;
			const bool packed = modular && width && width <= UINT16_MAX && F.get_prime() <= UINT16_MAX;
			std::vector<row_block> rows_out(width ? blocks : 0);
			indices row_end(width ? count : 0);
			std::vector<tensor> parts(width ? 0 : blocks);
			auto set_free = [&](index_t* dst, size_t i, size_t e) {
				const auto& f = factors[i];
				for (size_t j = 0; j < f.free.size(); j++)
					dst[f.dst[j]] = tensors[i]->index(e)[f.free[j]];
			};
			auto run = [&](size_t block) {
				if (!width)
					parts[block] = tensor(dims);
				struct range { size_t first, last; };
				std::vector<range> slice(nt);
				for (size_t i = 0; i < nt; i++)
					slice[i] = { 0, factors[i].perm.size() };
				std::vector<std::vector<range>> saved(plan.size());
				for (size_t u = 1; u < plan.size(); u++)
					saved[u].resize(plan[u].axes.size());

				std::vector<index_t> index(dims.size());
				// Only final coordinates of the current prefix need accumulation.
				// Delay outer products until every shared label has matched.
				auto hash = [](const auto& key) {
					size_t h = 0;
					for (auto x : key)
						h ^= static_cast<size_t>(x) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
					return h;
				};
				std::unordered_map<std::vector<index_t>, T, decltype(hash)> sums;
				dense_cache_t<T> values(width);
				nonzero_cols touched(width);
				std::vector<std::unordered_map<indices, T, decltype(hash)>> memo(plan.size());
				std::vector<std::vector<std::optional<T>>> cache(plan.size());
				std::vector<indices> keys(plan.size());
				indices bound(plan.size());
				auto emit = [&](auto& self, size_t l, size_t col, const T& v) -> void {
					if (l == leaves.size()) {
						if (width) {
							auto& sum = values.data()[col];
							if (touched.test(col))
								sum = scalar_add(sum, v, F);
							else {
								touched.insert(col);
								sum = v;
							}
							return;
						}
						if (!reduce) {
							parts[block].push_back(index, v);
							return;
						}
						auto [it, fresh] = sums.try_emplace(index, v);
						if (!fresh)
							it->second = scalar_add(it->second, v, F);
						return;
					}
					const size_t i = leaves[l];
					const auto& f = factors[i];
					const auto& a = *tensors[i];
					for (size_t j = slice[i].first; j < slice[i].last;) {
						const size_t start = j, e = f.perm[j++];
						T value = a.val(e);
						while (j < slice[i].last && (width ? f.column[j] == f.column[start]
							: !lexico_compare(a.index(e), a.index(f.perm[j]), f.free)))
							value = scalar_add(value, a.val(f.perm[j++]), F);
						if (value != 0) {
							if (!width)
								set_free(index.data(), i, e);
							self(self, l + 1, width ? col * f.rep.size() + f.column[start] : 0, scalar_mul(v, value, F));
						}
					}
				};

				auto join = [&](auto& self, size_t u, const T& coeff) -> T {
					const auto& s = plan[u];
					auto& key = keys[u];
					size_t slot = 0;
					if (s.slots) {
						if (cache[u].empty())
							cache[u].resize(s.slots);
						for (size_t v : s.boundary) {
							if (bound[v] >= plan[v].extent) {
								slot = s.slots;
								break;
							}
							slot = slot * plan[v].extent + bound[v];
						}
						if (slot < s.slots && cache[u][slot])
							return *cache[u][slot];
					}
					else if (s.reuse) {
						key.clear();
						for (size_t v : s.boundary)
							key.push_back(bound[v]);
						if (auto it = memo[u].find(key); it != memo[u].end())
							return it->second;
					}
					T total(0);
					auto match = [&] {
						T v = coeff;
						for (size_t i : s.finish) {
							const auto& perm = factors[i].perm;
							auto [first, last] = slice[i];
							T x = tensors[i]->val(perm[first++]);
							while (first < last)
								x = scalar_add(x, tensors[i]->val(perm[first++]), F);
							if (x == 0)
								return;
							v = scalar_mul(v, x, F);
						}
						for (auto child : s.sums) {
							auto x = self(self, child, T(1));
							if (x == 0)
								return;
							v = scalar_mul(v, x, F);
						}
						if (s.next)
							self(self, s.next, v);
						else if (s.emits)
							emit(emit, 0, 0, v);
						else
							total = scalar_add(total, v, F);
					};
					if (!u) {
						match();
						return total;
					}

					// Seek all participating slices to the same coordinate. A miss
					// skips directly to the largest value already seen by another input.
					const auto& axes = s.axes;
					auto& old = saved[u];
					for (size_t k = 0; k < axes.size(); k++)
						old[k] = slice[axes[k].first];
					auto intersect = [&] {
						auto [i0, j0] = axes.front();
						auto target = tensors[i0]->index(factors[i0].perm[slice[i0].first])[j0];
						for (;;) {
							bool found = true;
							for (size_t k = 0; k < axes.size(); k++) {
								const auto [i, j] = axes[k];
								auto& p = slice[i].first;
								const auto& perm = factors[i].perm;
								const size_t end = old[k].last;
								auto at = [&](size_t pos) { return tensors[i]->index(perm[pos])[j]; };
								if (at(p) < target) {
									++p;
									if (p < end && at(p) < target) {
										auto it = std::lower_bound(perm.begin() + p, perm.begin() + end, target,
											[&](size_t e, index_t x) { return tensors[i]->index(e)[j] < x; });
										p = it - perm.begin();
									}
									if (p == end)
										return;
								}
								if (at(p) > target) {
									target = at(p);
									found = k == 0;
								}
							}
							if (!found)
								continue;
							bound[u] = static_cast<size_t>(target);
							for (size_t k = 0; k < axes.size(); k++) {
								const auto [i, j] = axes[k];
								auto& r = slice[i];
								const auto& perm = factors[i].perm;
								r.last = r.first + 1;
								if (r.last < old[k].last && tensors[i]->index(perm[r.last])[j] == target) {
									auto it = std::upper_bound(perm.begin() + r.last, perm.begin() + old[k].last, target,
										[&](index_t x, size_t e) { return x < tensors[i]->index(e)[j]; });
									r.last = it - perm.begin();
								}
							}
							match();
							for (size_t k = 0; k < axes.size(); k++) {
								auto& r = slice[axes[k].first];
								r.first = r.last;
								if (r.first == old[k].last)
									return;
							}
						}
					};
					intersect();
					for (size_t k = 0; k < axes.size(); k++)
						slice[axes[k].first] = old[k];
					if (s.slots) {
						if (slot < s.slots)
							cache[u][slot] = total;
					}
					else if (s.reuse) {
						const size_t limit = memo_budget / (64 + sizeof(T) + key.size() * sizeof(size_t));
						if (memo[u].size() >= limit)
							memo[u].clear();
						memo[u].emplace(key, total);
					}
					return total;
				};

				const size_t begin = bounds[block], end = bounds[block + 1];
				if (anchor == nt) {
					slice[pivot] = { begin, end };
					T v = join(join, 0, T(1));
					if (v != 0)
						parts[block].push_back(index, v);
					return;
				}
				for (size_t r = begin; r < end; r++) {
					bound[0] = r;
					slice[anchor] = { rows[r], rows[r + 1] };
					if (!width)
						set_free(index.data(), anchor, factors[anchor].perm[rows[r]]);
					T v = join(join, 0, T(1));
					if (width) {
						auto& part = rows_out[block];
						const size_t first = part.columns.size();
						touched.enumerate_and_clear([&](size_t, size_t col) {
							auto& value = values.data()[col];
							if (value == 0)
								return;
							if constexpr (modular) {
								if (packed) {
									part.columns.push_back(uint32_t(col << 16) | uint32_t(value));
									return;
								}
							}
							part.columns.push_back(uint32_t(col));
							part.values.push_back(std::move(value));
						});
						row_end[r] = part.columns.size();
						if (!cursor.empty()) {
							auto* counts = cursor.data() + row_base[r];
							for (size_t j = first; j < row_end[r]; j++) {
								const auto col = packed ? part.columns[j] >> 16 : part.columns[j];
								++counts[column_key[col]];
							}
						}
						continue;
					}
					if (v != 0)
						parts[block].push_back(index, v);
					for (const auto& [key, x] : sums)
						if (x != 0)
							parts[block].push_back(key, x);
					sums.clear();
				}
			};

			if (blocks == 1)
				run(0);
			else {
				pool->detach_sequence(size_t(0), blocks, run);
				pool->wait();
			}
			if (anchor == nt) {
				T sum(0);
				for (const auto& part : parts)
					if (part.nnz())
						sum = scalar_add(sum, part.val(0), F);
				tensor result(dims, 1);
				if (sum != 0)
					result.push_back(std::vector<index_t>{}, sum);
				return result;
			}
			if (!width)
				return assemble_sum(parts, pool, ordered);

			// Expand the reduced rows directly into disjoint slices of the final COO.
			indices offsets(blocks + 1);
			for (size_t i = 0; i < blocks; i++)
				offsets[i + 1] = offsets[i] + rows_out[i].columns.size();
			// Within each bucket keep the original row order across block boundaries.
			size_t start = 0;
			if (!cursor.empty()) {
				for (size_t g = 1; g < groups.size(); g++)
					for (size_t b = 0; b < bins; b++)
						for (size_t i = groups[g - 1]; i < groups[g]; i++) {
							auto& next = cursor[i * bins + b];
							const size_t size = next;
							next = start;
							start += size;
						}
			}
			tensor result(dims, 0);
			result.data.reserve(offsets.back(), /*for_overwrite=*/true);
			result.resize(offsets.back());
			auto write = [&](size_t block) {
				auto part = std::move(rows_out[block]);
				auto expand = [&](auto position) {
					size_t j = 0;
					for (size_t r = bounds[block]; r < bounds[block + 1]; r++) {
						const size_t e = factors[anchor].perm[rows[r]];
						for (; j < row_end[r]; j++) {
							size_t col = part.columns[j];
							if (packed)
								col >>= 16;
							const size_t pos = position(r, j, col);
							if (packed)
								result.val(pos) = part.columns[j] & UINT16_MAX;
							else
								result.val(pos) = std::move(part.values[j]);
							auto dst = result.index(pos);
							set_free(dst, anchor, e);
							for (size_t l = leaves.size(); l-- > 1;) {
								const auto i = leaves[l];
								const auto& rep = factors[i].rep;
								set_free(dst, i, rep[col % rep.size()]);
								col /= rep.size();
							}
							set_free(dst, leaves[0], factors[leaves[0]].rep[col]);
						}
						row_end[r] += offsets[block];
					}
				};
				if (cursor.empty())
					expand([&](size_t, size_t j, size_t) { return offsets[block] + j; });
				else
					expand([&](size_t r, size_t, size_t col) { return cursor[row_base[r] + column_key[col]]++; });
			};
			if (blocks == 1)
				write(0);
			else {
				pool->detach_sequence(size_t(0), blocks, write);
				pool->wait();
			}
			if (ordered || !cursor.empty() || result.is_ordered_by())
				return result;
			// Interleaved axes can still share an ordered leading prefix. Sort
			// each group in place instead of copying the entire COO for a transpose.
			indices cuts{ 0 };
			if (factors[anchor].dst.front() == 0) {
				for (size_t end : row_end)
					if (end != cuts.back() && end < result.nnz() && result.index(end - 1)[0] != result.index(end)[0])
						cuts.push_back(end);
			}
			if (cuts.size() == 1) {
				result.sort_indices(pool);
				return result;
			}
			cuts.push_back(result.nnz());
			auto sort_group = [&](size_t i) {
				const size_t start = cuts[i];
				auto perm = perm_init(cuts[i + 1] - start);
				std::sort(perm.begin(), perm.end(), [&](size_t x, size_t y) {
					return lexico_compare(result.index(start + x), result.index(start + y), dims.size()) < 0;
				});
				permute(perm, result.index(start), dims.size());
				permute(perm, result.data.valptr + start);
			};
			if (pool) {
				pool->detach_loop(size_t(0), cuts.size() - 1, sort_group);
				pool->wait();
			}
			else
				for (size_t i = 0; i + 1 < cuts.size(); i++)
					sort_group(i);
			return result;
		}

		// A weight shared by several factors scales just one of them. The
		// label stays in the join, including any diagonal constraints on it.
		template <typename index_t, typename T>
		auto apply_weight(const sparse_tensor<T, index_t, SPARSE_COO>& a, size_t axis,
			const sparse_tensor<T, index_t, SPARSE_COO>& w, const field_t& F) {
			std::unordered_map<index_t, T> weights;
			for (size_t e = 0; e < w.nnz(); e++) {
				auto [it, inserted] = weights.try_emplace(w.index(e)[0], w.val(e));
				if (!inserted)
					it->second = scalar_add(it->second, w.val(e), F);
			}
			sparse_tensor<T, index_t, SPARSE_COO> result(a.dims(), a.nnz());
			for (size_t e = 0; e < a.nnz(); e++) {
				auto it = weights.find(a.index(e)[axis]);
				if (it != weights.end() && it->second != 0 && a.val(e) != 0)
					result.push_back(a.index(e), scalar_mul(a.val(e), it->second, F));
			}
			return result;
		}

		template <typename index_t, typename T>
		auto component_sum(std::vector<sparse_tensor<T, index_t, SPARSE_COO>*> args,
			std::vector<std::vector<size_t>> labels, label_map locations, const field_t& F, thread_pool* pool) {
			using tensor = sparse_tensor<T, index_t, SPARSE_COO>;
			std::vector<std::unique_ptr<tensor>> owned(args.size());
			auto replace = [&](size_t i, tensor value) {
				owned[i] = std::make_unique<tensor>(std::move(value));
				args[i] = owned[i].get();
			};

			// Each reduction removes a factor or a local diagonal. Rebuild
			// the small label map after axis numbers change.
			auto simplify = [&] {
				for (const auto& [label, loc] : locations) {
					if (loc.size() < 2)
						continue;
					const auto [i, j] = loc.front();
					if (i == loc.back().first) {
						if (loc.size() == 2)
							replace(i, tensor_contract(*args[i], j, loc.back().second, F, pool));
						else {
							// Sum a higher diagonal once, preserving every unrelated axis.
							label_map projection;
							for (size_t k = 0; k < labels[i].size(); k++)
								projection[labels[i][k] == label ? j : k].emplace_back(0, k);
							replace(i, join_sum<index_t, T>({ args[i] }, projection, F, pool));
						}
						std::erase(labels[i], label);
						return true;
					}

					size_t w = args.size();
					for (auto [a, k] : loc)
						if (args[a]->rank() == 1) {
							w = a;
							break;
						}
					if (w == args.size())
						continue;
					auto [target, axis] = loc.front().first == w ? loc.back() : loc.front();
					for (auto [a, k] : loc)
						if (a != w && args[a]->nnz() < args[target]->nnz()) {
							target = a;
							axis = k;
						}
					if (loc.size() > 2)
						replace(target, apply_weight(*args[target], axis, *args[w], F));
					else {
						if (args[target]->dim(axis) != args[w]->dim(0))
							continue;
						replace(target, tensor_contract(*args[target], *args[w], axis, 0, F, pool));
						labels[target].erase(labels[target].begin() + axis);
					}
					args.erase(args.begin() + w);
					labels.erase(labels.begin() + w);
					owned.erase(owned.begin() + w);
					return true;
				}
				return false;
			};
			while (args.size() > 1) {
				if (auto result = chain_sum(args, locations, F, pool))
					return std::move(*result);
				if (!simplify())
					break;
				locations = locate_axes(labels);
				if (std::any_of(args.begin(), args.end(), [](auto* a) { return !a->nnz(); }))
					break;
			}
			return join_sum(args, locations, F, pool);
		}
	} // namespace detail

	// A repeated label is summed once over all of its occurrences, including
	// diagonal axes in a single tensor. Free axes follow ascending label order.
	// For example, {{0,1,4}, {2,1}, {2,3}} produces D(i0,i3,i4).
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> einstein_sum(
		const std::vector<sparse_tensor<T, index_t, SPARSE_COO>*>& tensors,
		const std::vector<std::vector<size_t>>& index_sets,
		const field_t& F, thread_pool* pool = nullptr) {

		using tensor = sparse_tensor<T, index_t, SPARSE_COO>;
		using indices = std::vector<size_t>;
		const size_t nt = tensors.size();
		if (!nt || nt != index_sets.size()) {
			std::cerr << "Error: einstein_sum: The number of tensors does not match the number of index sets." << std::endl;
			return {};
		}
		for (size_t i = 0; i < nt; i++) {
			if (tensors[i]->rank() != index_sets[i].size()) {
				std::cerr << "Error: einstein_sum: The rank of the tensor does not match the index set." << std::endl;
				return {};
			}
		}

		auto locations = detail::locate_axes(index_sets);
		indices dims;
		auto parent = perm_init(nt);
		auto root = [&](size_t i) {
			while (parent[i] != i) {
				parent[i] = parent[parent[i]];
				i = parent[i];
			}
			return i;
		};
		for (const auto& [label, loc] : locations) {
			const auto [i, j] = loc.front();
			if (loc.size() == 1)
				dims.push_back(tensors[i]->dim(j));
			else
				for (auto [k, axis] : loc)
					parent[root(k)] = root(i);
		}
		if (std::any_of(tensors.begin(), tensors.end(), [](auto* a) { return !a->nnz(); }))
			return tensor(dims);

		std::vector<indices> groups(nt);
		for (size_t i = 0; i < nt; i++)
			groups[root(i)].push_back(i);
		if (groups[root(0)].size() == nt)
			return detail::component_sum(tensors, index_sets, std::move(locations), F, pool);

		// Evaluate closed components first, then follow the free labels.
		// This avoids both large products with zero and unnecessary transposes.
		std::vector<indices> outputs(nt);
		for (const auto& [label, loc] : locations)
			if (loc.size() == 1)
				outputs[root(loc.front().first)].push_back(label);
		indices components;
		for (size_t i = 0; i < nt; i++)
			if (!groups[i].empty())
				components.push_back(i);
		std::sort(components.begin(), components.end(), [&](size_t i, size_t j) { return outputs[i] < outputs[j]; });

		T scale(1);
		std::vector<tensor> parts;
		std::vector<indices> axes;
		for (size_t g : components) {
			const auto& group = groups[g];
			std::vector<tensor*> args;
			std::vector<indices> labels;
			for (size_t i : group) {
				args.push_back(tensors[i]);
				labels.push_back(index_sets[i]);
			}
			auto local = detail::locate_axes(labels);
			auto part = detail::component_sum(std::move(args), std::move(labels), std::move(local), F, pool);
			if (!part.nnz())
				return tensor(dims);
			if (!part.rank())
				scale = scalar_mul(scale, part.val(0), F);
			else {
				parts.push_back(std::move(part));
				axes.push_back(std::move(outputs[g]));
			}
		}
		if (parts.empty()) {
			tensor result(dims, 1);
			result.push_back(std::vector<index_t>{}, scale);
			return result;
		}
		if (scale != 1) {
			auto& a = *std::min_element(parts.begin(), parts.end(), [](const auto& x, const auto& y) {
				return x.nnz() < y.nnz();
			});
			for (size_t e = 0; e < a.nnz(); e++)
				a.val(e) = scalar_mul(a.val(e), scale, F);
		}
		// For interleaved components reuse the ordered output placement
		// of the general join instead of sorting the entire outer product.
		for (size_t i = 1; i < axes.size(); i++) {
			if (axes[i - 1].back() < axes[i].front())
				continue;
			std::vector<tensor*> args;
			for (auto& part : parts)
				args.push_back(&part);
			return detail::join_sum(args, detail::locate_axes(axes), F, pool);
		}
		auto result = std::move(parts.front());
		for (size_t i = 1; i < parts.size(); i++)
			result = tensor_product(result, parts[i], F, pool);
		return result;
	}

	// IO

	template <typename T, typename index_t, typename S>
	sparse_tensor<T, index_t, SPARSE_COO> sparse_tensor_read(S& st, const field_t& F, thread_pool* pool = nullptr, const bool sort_ind = true) {
		if (!st.is_open())
			return sparse_tensor<T, index_t, SPARSE_COO>();

		std::string line;
		std::vector<index_t> index;
		std::vector<size_t> dims;
		sparse_tensor<T, index_t> tensor;

		while (std::getline(st, line)) {
			if (line.empty() || line[0] == '%')
				continue;

			size_t start = 0;
			size_t end = line.find(' ');
			while (end != std::string::npos) {
				if (start != end) {
					uint64_t dim = 0;
					if (!string_to_ull(line.substr(start, end - start), dim)) {
						std::cerr << "Error: sparse_tensor_read: wrong format in the tensor file" << std::endl;
						return sparse_tensor<T, index_t, SPARSE_COO>();
					}
					dims.push_back(dim);
				}
				start = end + 1;
				end = line.find(' ', start);
			}
			if (start < line.size()) {
				uint64_t nnz = 0;
				if (!string_to_ull(line.substr(start), nnz)) {
					std::cerr << "Error: sparse_tensor_read: wrong format in the tensor file" << std::endl;
					return sparse_tensor<T, index_t, SPARSE_COO>();
				}
				tensor = sparse_tensor<T, index_t, SPARSE_COO>(dims, nnz);
				index.reserve(dims.size());
			}
			break;
		}

		while (std::getline(st, line)) {
			if (line.empty() || line[0] == '%')
				continue;

			index.clear();
			size_t start = 0;
			size_t end = line.find(' ');
			size_t count = 0;

			while (end != std::string::npos && count < dims.size()) {
				if (start != end) {
					uint64_t coord = 0;
					if (!string_to_ull(line.substr(start, end - start), coord)) {
						std::cerr << "Error: sparse_tensor_read: wrong format in the tensor file" << std::endl;
						return sparse_tensor<T, index_t, SPARSE_COO>();
					}
					// the file gives its coordinates in the 1-based form of the exchange formats: a 0
					// would wrap around below and reach the tensor as a negative index, and a coordinate
					// outside its level, or past what an index can hold, would be carried in as one that
					// no query can match
					if (coord == 0 || coord > dims[count]
						|| coord - 1 > static_cast<uint64_t>(std::numeric_limits<index_t>::max())) {
						std::cerr << "Error: sparse_tensor_read: an index is out of range" << std::endl;
						return sparse_tensor<T, index_t, SPARSE_COO>();
					}
					index.push_back(static_cast<index_t>(coord - 1));
					count++;
				}
				start = end + 1;
				end = line.find(' ', start);
			}

			if (count != dims.size()) {
				std::cerr << "Error: sparse_tensor_read: wrong format in the tensor file" << std::endl;
				return sparse_tensor<T, index_t, SPARSE_COO>();
			}

			// set_str returns a non-zero value for a literal that is not a number, which must be
			// reported instead of being stored as an unvalidated value; the value is normalized,
			// since the arithmetic below assumes the canonical form
			T val{};
			int val_ok = 0;
			if constexpr (std::is_same_v<T, ulong>) {
				rat_t raw_val;
				val_ok = raw_val.set_str(line.substr(start), 10, true);
				val = raw_val % F.mod;
			}
			else if constexpr (std::is_same_v<T, rat_t>) {
				val_ok = val.set_str(line.substr(start), 10, true);
			}

			if (val_ok != 0) {
				std::cerr << "Error: sparse_tensor_read: the value is not a number: "
					<< line.substr(start) << std::endl;
				return sparse_tensor<T, index_t, SPARSE_COO>();
			}

			// the value is the last field of its line: a field after it would be read as part of the
			// value by set_str, which stops at the first character it cannot use, and the rest would be
			// dropped without a word
			const size_t value_end = line.find(' ', start);
			if (value_end != std::string::npos
				&& line.find_first_not_of(" \t\r\n", value_end) != std::string::npos) {
				std::cerr << "Error: sparse_tensor_read: wrong format in the tensor file" << std::endl;
				return sparse_tensor<T, index_t, SPARSE_COO>();
			}

			tensor.push_back(index, val);
		}
		
		if (sort_ind && !tensor.check_sorted())
			tensor.sort_indices(pool);

		return tensor;
	}

	template<typename T, typename index_t, typename S>
	void sparse_tensor_write(S& st, const sparse_tensor<T, index_t, SPARSE_COO>& tensor) {
		const auto& dims = tensor.dims();
		const size_t rank = dims.size();
		char num_buf[32];

		for (size_t i = 0; i < rank; ++i) {
			auto [ptr, ec] = std::to_chars(num_buf, num_buf + sizeof(num_buf), dims[i]);
			st.write(num_buf, ptr - num_buf);
			st.put(' ');
		}
		auto [ptr, ec] = std::to_chars(num_buf, num_buf + sizeof(num_buf), tensor.nnz());
		st.write(num_buf, ptr - num_buf);
		st.put('\n');

		std::vector<char> index_buf;
		index_buf.reserve(rank * 20 + 64);

		for (size_t i = 0; i < tensor.nnz(); ++i) {
			index_buf.clear();
			const auto& index = tensor.index(i);
			for (size_t j = 0; j < rank; ++j) {
				auto conv = std::to_chars(num_buf, num_buf + sizeof(num_buf), index[j] + 1);
				index_buf.insert(index_buf.end(), num_buf, conv.ptr);
				index_buf.push_back(' ');
			}
			st.write(index_buf.data(), index_buf.size());
			st << tensor.val(i) << '\n';
		}
	}

} // namespace SparseRREF

#endif
