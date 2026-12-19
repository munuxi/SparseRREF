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
		std::vector<size_t> rowptrB;
		rowptrB.push_back(0);
		if (keyed_contract) {
			for (size_t k = 1; k < B.nnz(); k++) {
				if (key_contract_B[k] != key_contract_B[k - 1])
					rowptrB.push_back(k);
			}
		}
		else {
			for (size_t k = 1; k < B.nnz(); k++) {
				if (lexico_compare(index_B_cache.data() + (k - 1) * i1i2_size,
					index_B_cache.data() + k * i1i2_size, i1i2_size) != 0)
					rowptrB.push_back(k);
			}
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

				// a run holds ordered distinct free tuples, so a row that reaches one is written as is
				if (m == 1 && left_size_B > 0) {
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
				else if (m == 2) {
					size_t p0 = run_first[0], p1 = run_first[1];
					const bool keyed = keyed_leftB;
					auto advance = [&](const size_t j, const size_t ptrB) {
						emit(ptrB, scalar_mul(run_val[j], val_B_at(ptrB), F));
						};
					auto compare_free = [&](const size_t a, const size_t b) {
						if (keyed)
							return key_leftB_at(a) < key_leftB_at(b) ? -1 : key_leftB_at(a) > key_leftB_at(b) ? 1 : 0;
						return lexico_compare(index_leftB_cache.data() + a * left_size_B,
							index_leftB_cache.data() + b * left_size_B, left_size_B);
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

	// a hash map from a key of a fixed number of size_t to a value of type T, used by einstein_sum to
	// hold the partial products of the sum: the keys are stored in one flat array so that an entry is
	// visited without following a pointer and the table grows with a single reallocation. A bucket holds
	// the high bits of the hash of its entry next to the index of the entry, so that the keys are only
	// read for the buckets that agree with the hash of the key that is looked up. A key holds one
	// slot per label of the sum, the value of the label in the entry shifted by the smallest value of that
	// label plus one: a zero then marks a slot that is not part of the key, either because the label has
	// not been joined yet or because it has already been summed out, so the key is hashed and compared as
	// it is, without keeping a list of the labels that are still open.
	template <typename T>
	struct einstein_accumulator {
		size_t keylen = 0;
		size_t count = 0;
		std::vector<size_t> keys;
		std::vector<T> vals;
		std::vector<uint64_t> buckets;

		void init(const size_t keylen_, const size_t cap) {
			keylen = keylen_;
			count = 0;
			size_t size = 16;
			while (size < 2 * cap)
				size *= 2;
			keys.assign(size * keylen, 0);
			vals.assign(size, T(0));
			buckets.assign(size, 0);
		}

		static size_t mix(const size_t h, const size_t v) {
			return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
		}

		size_t hash_key(const size_t* key) const {
			size_t h = 0;
			for (size_t i = 0; i < keylen; i++)
				h = mix(h, key[i]);
			return h;
		}

		// the index of the entry with this key, which is appended with a zero value when it is new
		size_t find_or_insert(const size_t* key) {
			if (4 * (count + 1) > 3 * buckets.size())
				grow();
			const size_t mask = buckets.size() - 1;
			const size_t h = hash_key(key);
			const uint64_t tag = hash_tag(h);
			size_t b = h & mask;
			while (buckets[b] != 0) {
				if ((buckets[b] & tag_mask) == tag && std::equal(key, key + keylen, entry(bucket_index(buckets[b]))))
					return bucket_index(buckets[b]);
				b = (b + 1) & mask;
			}
			const size_t a = count++;
			buckets[b] = tag | index_field(a);
			std::copy(key, key + keylen, entry(a));
			vals[a] = T(0);
			return a;
		}

		// a free bucket is zero, which no entry can be: the index field of an entry is its index plus one
		static constexpr uint64_t tag_mask = 0xFFFFFFFFull << 32;

		// the number of entries of the table stays far below 2^32: an entry needs more than 32 bytes of
		// keys and the table keeps a bucket per entry
		static uint64_t index_field(const size_t a) { return static_cast<uint64_t>(static_cast<uint32_t>(a + 1)); }
		static size_t bucket_index(const uint64_t b) { return static_cast<size_t>(static_cast<uint32_t>(b - 1)); }

		// the high bits of the hash, used to skip the comparison of the keys of the buckets that hold the
		// entry of a different key
		static uint64_t hash_tag(const size_t h) { return static_cast<uint64_t>(h >> 32) << 32; }

		size_t* entry(const size_t i) { return keys.data() + i * keylen; }
		const size_t* entry(const size_t i) const { return keys.data() + i * keylen; }

		void grow() {
			const size_t size = 2 * buckets.size();
			keys.resize(size * keylen);
			vals.resize(size);
			buckets.assign(size, 0);
			const size_t mask = size - 1;
			for (size_t a = 0; a < count; a++) {
				const size_t h = hash_key(entry(a));
				size_t b = h & mask;
				while (buckets[b] != 0)
					b = (b + 1) & mask;
				buckets[b] = hash_tag(h) | index_field(a);
			}
		}
	};

	// tensors {A,B,...}
	// index_sets {{i1,j1,...}, {i2,j2,...}, ...}
	// |{i1,j1,...}| = A.rank(), |{i2,j2,...}| = B.rank(), ...
	// index with the same number will be contracted
	// and the other indices will be sorted
	// a label repeated inside a single index set is contracted as well, so A_{i,i} is the trace of A

	// e.g. D = einstein_sum({ A,B,C }, { {0,1,4}, {2,1}, {2,3} })
	// D_{i0,i3,i4} = sum_{i1,i2} A_{i0,i1,i4} B_{i2,i1} C_{i2,i3}

	// The tensors are joined one at a time with a hash join: the entries of the tensor that is being joined
	// are looked up by their values on the labels they have in common with the partial products, so the
	// work is proportional to the number of partial products that really match an entry, and not to the
	// product of the numbers of rows of the tensors as walking the whole cartesian product would be. A
	// label is summed out as soon as no tensor below can hold it anymore.
	template <typename index_t, typename T>
	sparse_tensor<T, index_t, SPARSE_COO> einstein_sum(
		const std::vector<sparse_tensor<T, index_t, SPARSE_COO>*> tensors,
		const std::vector<std::vector<size_t>> index_sets,
		const field_t& F, thread_pool* pool = nullptr) {

		using accumulator_t = einstein_accumulator<T>;

		auto nt = tensors.size();
		if (nt == 0 || nt != index_sets.size()) {
			std::cerr << "Error: einstein_sum: The number of tensors does not match the number of index sets." << std::endl;
			return sparse_tensor<T, index_t, SPARSE_COO>();
		}
		for (size_t i = 0; i < nt; i++) {
			if (tensors[i]->rank() != index_sets[i].size()) {
				std::cerr << "Error: einstein_sum: The rank of the tensor does not match the index set." << std::endl;
				return sparse_tensor<T, index_t, SPARSE_COO>();
			}
		}

		// now is the valid case

		// first case is zero
		for (size_t i = 0; i < nt; i++) {
			if (tensors[i]->nnz() == 0)
				return sparse_tensor<T, index_t, SPARSE_COO>();
		}

		// Number slots in label order so free axes appear in ascending label order.
		std::map<size_t, size_t> slot_of_label;
		for (const auto& labels : index_sets)
			for (auto label : labels)
				slot_of_label.try_emplace(label);
		size_t nlabels = 0;
		for (auto& [label, slot] : slot_of_label)
			slot = nlabels++;

		// the slot of every index of every tensor, the slots of a tensor in ascending order, and the
		// positions of the slots inside a tensor: a label that occurs more than once in the same tensor
		// is read at all of its positions, since only the diagonal of that tensor contributes
		std::vector<std::vector<size_t>> entry_slot(nt), each_slot(nt), slot_start(nt), slot_pos(nt);
		std::vector<size_t> occurrence(nlabels, 0), last_tensor(nlabels, 0), free_tensor(nlabels, 0), free_pos(nlabels, 0);
		for (size_t i = 0; i < nt; i++) {
			entry_slot[i].resize(index_sets[i].size());
			for (size_t j = 0; j < index_sets[i].size(); j++) {
				const size_t slot = slot_of_label[index_sets[i][j]];
				entry_slot[i][j] = slot;
				if (occurrence[slot] == 0) {
					free_tensor[slot] = i;
					free_pos[slot] = j;
				}
				occurrence[slot]++;
				last_tensor[slot] = i;
			}
			each_slot[i] = entry_slot[i];
			std::sort(each_slot[i].begin(), each_slot[i].end());
			each_slot[i].erase(std::unique(each_slot[i].begin(), each_slot[i].end()), each_slot[i].end());
			slot_start[i].push_back(0);
			for (auto slot : each_slot[i]) {
				for (size_t j = 0; j < entry_slot[i].size(); j++) {
					if (entry_slot[i][j] == slot)
						slot_pos[i].push_back(j);
				}
				slot_start[i].push_back(slot_pos[i].size());
			}
		}

		// an index is stored in a key shifted by the smallest value of its label plus one, so that a zero
		// can mark a slot that is not part of the key; distinct values of a label stay distinct, and the
		// range of the indices does not matter
		std::vector<index_t> lower(nlabels, 0);
		std::vector<bool> has_lower(nlabels, false);
		for (size_t i = 0; i < nt; i++) {
			for (size_t e = 0; e < tensors[i]->nnz(); e++) {
				const index_t* ptr = tensors[i]->index(e);
				for (size_t j = 0; j < entry_slot[i].size(); j++) {
					const size_t slot = entry_slot[i][j];
					if (!has_lower[slot]) {
						has_lower[slot] = true;
						lower[slot] = ptr[j];
					}
					else if (ptr[j] < lower[slot]) {
						lower[slot] = ptr[j];
					}
				}
			}
		}

		// the accumulator holds one entry per tuple of the labels that are open, and the value of an entry
		// is the sum of the products of the tensors joined so far that agree on that tuple; the empty tuple
		// with value one is the product of no tensor
		std::vector<bool> open(nlabels, false);
		accumulator_t acc;
		acc.init(nlabels, 1);
		std::vector<size_t> key(nlabels, 0);
		acc.find_or_insert(key.data());
		acc.vals[0] = 1;

		int nthread = 1;
		if (pool != nullptr)
			nthread = static_cast<int>(pool->get_thread_count());

		std::vector<std::vector<size_t>> entry_value(nthread, std::vector<size_t>(nlabels, 0));
		std::vector<std::vector<size_t>> new_key(nthread, std::vector<size_t>(nlabels, 0));
		std::vector<size_t> join_slot, new_slot, fuse_slot;

		for (size_t i = 0; i < nt; i++) {
			if (acc.count == 0)
				break;

			join_slot.clear();
			new_slot.clear();
			fuse_slot.clear();
			// Repeated labels local to this tensor only need the diagonal check below.
			for (auto slot : each_slot[i]) {
				const bool summed = last_tensor[slot] == i && occurrence[slot] > 1;
				if (open[slot]) {
					join_slot.push_back(slot);
					if (summed)
						fuse_slot.push_back(slot);
				}
				else if (!summed) {
					new_slot.push_back(slot);
					open[slot] = true;
				}
			}

			// an index of the accumulator over the tuple of the slots the tensor has in common with it:
			// one lookup reaches the whole chain of the partial products that an entry of the tensor
			// extends, and the entries that share a tuple are in the same chain
			size_t sub_size = 1;
			while (sub_size < 2 * acc.count)
				sub_size *= 2;
			std::vector<size_t> sub_head(sub_size, std::numeric_limits<size_t>::max()), sub_next(acc.count);
			for (size_t a = 0; a < acc.count; a++) {
				const size_t* akey = acc.keys.data() + a * nlabels;
				size_t h = 0;
				for (auto slot : join_slot)
					h = accumulator_t::mix(h, akey[slot]);
				const size_t b = h & (sub_size - 1);
				sub_next[a] = sub_head[b];
				sub_head[b] = a;
			}

			// one accumulator per thread, they are merged below
			std::vector<accumulator_t> next(nthread);
			const size_t nnz = tensors[i]->nnz();
			const size_t cap = std::min<size_t>(acc.count * nnz, 1u << 12);
			for (auto& a : next)
				a.init(nlabels, cap / nthread + 1);

			auto join_entry = [&](accumulator_t& out, std::vector<size_t>& value, std::vector<size_t>& newkey, const size_t e) {
				const T val = tensors[i]->val(e);
				if (val == 0)
					return;
				const index_t* ptr = tensors[i]->index(e);
				// only the diagonal of a tensor with a repeated label contributes
				for (size_t k = 0; k < each_slot[i].size(); k++) {
					const size_t* pos = slot_pos[i].data() + slot_start[i][k];
					const size_t np = slot_start[i][k + 1] - slot_start[i][k];
					const index_t num = ptr[pos[0]];
					for (size_t l = 1; l < np; l++) {
						if (ptr[pos[l]] != num)
							return;
					}
					value[each_slot[i][k]] = static_cast<size_t>(num - lower[each_slot[i][k]]) + 1;
				}

				size_t h = 0;
				for (auto slot : join_slot)
					h = accumulator_t::mix(h, value[slot]);
				for (size_t a = sub_head[h & (sub_size - 1)]; a != std::numeric_limits<size_t>::max(); a = sub_next[a]) {
					const size_t* akey = acc.keys.data() + a * nlabels;
					bool is_match = true;
					for (auto slot : join_slot) {
						if (akey[slot] != value[slot]) {
							is_match = false;
							break;
						}
					}
					if (!is_match)
						continue;
					const T prod = scalar_mul(acc.vals[a], val, F);
					if (prod == 0)
						continue;
					std::copy(akey, akey + nlabels, newkey.begin());
					for (auto slot : fuse_slot)
						newkey[slot] = 0;
					for (auto slot : new_slot)
						newkey[slot] = value[slot];
					const size_t pos = out.find_or_insert(newkey.data());
					out.vals[pos] = scalar_add(out.vals[pos], prod, F);
				}
				};

			if (pool != nullptr && nnz >= join_parallel_threshold) {
				auto fill = [&](const size_t ss, const size_t ee) {
					const size_t id = thread_id();
					for (size_t e = ss; e < ee; e++)
						join_entry(next[id], entry_value[id], new_key[id], e);
					};
				pool->detach_blocks(size_t(0), nnz, fill, static_cast<size_t>(nthread));
				pool->wait();
			}
			else {
				for (size_t e = 0; e < nnz; e++)
					join_entry(next[0], entry_value[0], new_key[0], e);
			}

			for (size_t t = 1; t < next.size(); t++) {
				for (size_t a = 0; a < next[t].count; a++) {
					const size_t pos = next[0].find_or_insert(next[t].keys.data() + a * nlabels);
					next[0].vals[pos] = scalar_add(next[0].vals[pos], next[t].vals[a], F);
				}
			}
			acc = std::move(next[0]);
		}

		// every label that occurs more than once has been summed out, so the slots left in a key are the
		// free indices of the result
		std::vector<size_t> free_slot;
		std::vector<size_t> dimsC;
		for (size_t slot = 0; slot < nlabels; slot++) {
			if (occurrence[slot] == 1) {
				free_slot.push_back(slot);
				dimsC.push_back(tensors[free_tensor[slot]]->dim(free_pos[slot]));
			}
		}

		sparse_tensor<T, index_t, SPARSE_COO> C(dimsC);

		// the entries of the accumulator are in the order of its table, so they are sorted by their index,
		// which is what the caller expects
		std::vector<size_t> order(acc.count);
		for (size_t a = 0; a < order.size(); a++)
			order[a] = a;
		std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
			return std::lexicographical_compare(acc.keys.data() + a * nlabels, acc.keys.data() + (a + 1) * nlabels,
				acc.keys.data() + b * nlabels, acc.keys.data() + (b + 1) * nlabels);
			});

		std::vector<index_t> index(free_slot.size());
		C.reserve(acc.count);
		for (auto a : order) {
			if (acc.vals[a] == 0)
				continue;
			const size_t* akey = acc.keys.data() + a * nlabels;
			for (size_t j = 0; j < free_slot.size(); j++) {
				index[j] = static_cast<index_t>(static_cast<size_t>(lower[free_slot[j]]) + akey[free_slot[j]] - 1);
			}
			C.push_back(index, acc.vals[a]);
		}

		// the accumulator was sized for every product of the join, and the entries that cancelled to
		// zero are skipped above, so the table is usually larger than the result
		C.shrink_to_fit();
		return C;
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
