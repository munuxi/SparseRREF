/*
	Copyright (C) 2025-2026 Zhenjie Li (Li, Zhenjie), Xiang Li (Li, Xiang)

	This file is part of SparseRREF. The SparseRREF is free software:
	you can redistribute it and/or modify it under the terms of the MIT
	License.
*/

#ifndef SPARSE_TENSOR_TYPE_H
#define SPARSE_TENSOR_TYPE_H

#include <algorithm>
#include <cassert>
#include <concepts>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "sparse_type.h"

namespace SparseRREF {
	// The bookkeeping that every row wise pass of the tensor shares: the entries of a row are counted
	// first, in a vector (one count per row) or in one counter per thread or per block of the row, and
	// the counts then become the rowptr and the total nnz of the result.

	// the total number of entries of a per row count
	inline size_t total_counts(const std::vector<size_t>& counts) {
		return std::accumulate(counts.begin(), counts.end(), (size_t)0);
	}

	// every row's count, summed from the counters it was split over. A counter vector may hold more
	// entries than there are rows (it is indexed by the value of a coordinate, not by the row), so
	// nrow says how many rows to look at
	inline void row_totals(const std::vector<std::vector<size_t>>& block_counts, std::vector<size_t>& counts, const size_t nrow) {
		counts.resize(nrow);
		for (size_t i = 0; i < nrow; i++)
			counts[i] = std::accumulate(block_counts[i].begin(), block_counts[i].end(), (size_t)0);
	}

	// rowptr from the count of every row; rowptr[0] has to be 0 already
	inline void rowptr_from_counts(const std::vector<size_t>& counts, std::vector<size_t>& rowptr) {
		for (size_t i = 0; i < counts.size(); i++)
			rowptr[i + 1] = rowptr[i] + counts[i];
	}

	// the same, with every row's count split over its counters (and the same caveat as row_totals:
	// there may be more counters than there are rows)
	inline void rowptr_from_block_counts(const std::vector<std::vector<size_t>>& block_counts, std::vector<size_t>& rowptr, const size_t nrow) {
		for (size_t i = 0; i < nrow; i++)
			rowptr[i + 1] = rowptr[i] + std::accumulate(block_counts[i].begin(), block_counts[i].end(), (size_t)0);
	}

	// prefix sums in place, when rowptr already holds the count of every row
	inline void rowptr_prefix_sum(std::vector<size_t>& rowptr, const size_t nrow) {
		for (size_t i = 0; i < nrow; i++)
			rowptr[i + 1] += rowptr[i];
	}

	// CSR format for sparse tensor
	template <typename T, typename index_t> struct sparse_tensor_struct {
		size_t rank = 0;
		size_t alloc = 0; // alloc == 0 should imply that colptr and valptr are nullptr
		index_t* colptr = nullptr;
		T* valptr = nullptr;
		std::vector<size_t> dims;
		std::vector<size_t> rowptr;

		using index_v = std::vector<index_t>;
		using index_p = index_t*;
		using const_index_p = const index_t*;
		using interval_t = std::pair<index_t, index_t>;

		// dims and rowptr must not be empty, so that nnz(), check_sorted() and row() are defined on
		// every instance: the empty state is dims {1} / rank 1 / rowptr {0,0}. dims[0] is the one row
		// of the COO layout, so the struct's nnz() (rowptr[dims[0]]) and the COO nnz() (rowptr[1])
		// agree, and a cleared tensor can be resized into a scalar.
		void init_empty() {
			dims.assign(1, 1);
			rank = 1;
			rowptr.assign(2, 0);
			alloc = 0;
			colptr = nullptr;
			valptr = nullptr;
		}

		// empty constructor
		sparse_tensor_struct() {
			init_empty();
		}

		// (Re)initialise with the given dimensions, releasing the old storage first.
		// we require that rank >= 2
		void init(const std::vector<size_t>& l, const size_t aoc = 8) {
			release();
			dims = l;
			rank = l.size();
			rowptr = std::vector<size_t>(l[0] + 1, 0);
			alloc = aoc;
			colptr = (alloc == 0) ? nullptr : s_malloc<index_t>((rank - 1) * alloc);
			valptr = (alloc == 0) ? nullptr : s_malloc<T>(alloc);
			for (size_t i = 0; i < alloc; i++)
				new (valptr + i) T();
		}

		sparse_tensor_struct(const std::vector<size_t>& l, const size_t aoc = 8) {
			init(l, aoc);
		}

		// Copy the row pointers as stored. A cleared or moved-from tensor keeps two
		// zero offsets even though dims[0] is zero, so COO can still read rowptr[1].
		void copy_from(const sparse_tensor_struct& l, const size_t min_capacity = 0) {
			const size_t old_rank = rank;
			dims = l.dims;
			rank = l.rank;
			rowptr = l.rowptr;
			const size_t nz = rowptr.back();
			const size_t capacity = std::max(nz, min_capacity);
			if (alloc < capacity)
				reserve(capacity);
			else if (alloc != 0 && rank != old_rank)
				colptr = s_realloc<index_t>(colptr, alloc * (rank - 1));

			// All capacity slots have live T objects, but only nnz entries hold data.
			if (nz) {
				if (rank > 1)
					std::copy_n(l.colptr, nz * (rank - 1), colptr);
				std::copy_n(l.valptr, nz, valptr);
			}
		}

		sparse_tensor_struct(const sparse_tensor_struct& l) {
			copy_from(l, l.alloc);
		}

		// Take over l's buffers (and its rowptr: no O(rank) copy on every move) and leave l empty
		void steal_from(sparse_tensor_struct& l) noexcept {
			dims = std::move(l.dims);
			rowptr = std::move(l.rowptr);
			rank = l.rank;
			alloc = l.alloc;
			colptr = l.colptr;
			valptr = l.valptr;
			l.init_empty();
		}

		// Move constructor
		sparse_tensor_struct(sparse_tensor_struct&& l) noexcept {
			steal_from(l);
		}

		// free the buffers; the capacity drops to 0, dims/rowptr are left alone
		void release() {
			if (alloc == 0)
				return;
			for (size_t i = 0; i < alloc; i++)
				valptr[i].~T();
			s_free(valptr);
			s_free(colptr);
			valptr = nullptr;
			colptr = nullptr;
			alloc = 0;
		}

		// become the canonical empty tensor (O(1): no O(nrow) fill, and dims[0] == 0 makes
		// check_sorted()/sort_indices() skip the rows, so they never touch the null colptr)
		void clear() {
			release();
			init_empty();
		}

		~sparse_tensor_struct() {
			release();
		}

		// IMPORTANT: it only affects the capacity of colptr and valptr and do nothing on
		// rowptr, dims (and of course nnz), so be careful when using it, it may leads to
		// alloc < nnz() and cause memory corruption
		void reserve(const size_t size, bool for_overwrite = false) {
			if (size == alloc)
				return;
			if (size == 0) {
				release(); // capacity only: the shape and the rowptr stay as they are
				return;
			}
			colptr = s_realloc<index_t>(colptr, size * (rank - 1));
			if (size > alloc) {
				valptr = s_realloc<T>(valptr, size);
				// Default construction skips scalar zeroing and still constructs rat_t.
				if (for_overwrite)
					std::uninitialized_default_construct_n(valptr + alloc, size - alloc);
				else
					std::uninitialized_value_construct_n(valptr + alloc, size - alloc);
			}
			else if (size < alloc) {
				for (size_t i = size; i < alloc; i++)
					valptr[i].~T();
				valptr = s_realloc<T>(valptr, size);
			}
			alloc = size;
		}

		void shrink_to_fit() { reserve(nnz()); }

		// change the dimensions of the tensor
		// it is dangerous, only for internal use
		void change_dims(const std::vector<size_t>& new_dims) {
			dims = new_dims;
			rank = new_dims.size();
			if (alloc != 0)
				colptr = s_realloc<index_t>(colptr, alloc * (rank - 1));
		}

		void zero() {
			if (rank != 0)
				std::fill(rowptr.begin(), rowptr.end(), 0);
		}

		inline size_t nnz() const {
			return rowptr[dims[0]];
		}

		// Assignment reuses any spare capacity in the destination.
		sparse_tensor_struct& operator=(const sparse_tensor_struct& l) {
			if (this != &l)
				copy_from(l);
			return *this;
		}

		// Move assignment
		sparse_tensor_struct& operator=(sparse_tensor_struct&& l) noexcept {
			if (this == &l)
				return *this;
			release(); // everything below is overwritten by steal_from
			steal_from(l);
			return *this;
		}

		std::vector<size_t> row_nums() const {
			return SparseRREF::difference(rowptr);
		}

		// nnz in the i-th row
		size_t row_nnz(const size_t i) const {
			return rowptr[i + 1] - rowptr[i];
		}

		// row index of the i-th entry
		size_t row_index(const size_t i) const {
			auto it = std::upper_bound(rowptr.begin(), rowptr.end(), i);
			return std::distance(rowptr.begin(), it) - 1;
		}

		// remove zero entries, double pointer
		void canonicalize() {
			size_t nnz_now = nnz();
			size_t index = 0;
			std::vector<size_t> newrowptr(dims[0] + 1);
			newrowptr[0] = 0;
			for (size_t i = 0; i < dims[0]; i++) {
				for (size_t j = rowptr[i]; j < rowptr[i + 1]; j++) {
					if (valptr[j] != 0) {
						s_copy(colptr + index * (rank - 1), colptr + j * (rank - 1), rank - 1);
						valptr[index] = valptr[j];
						index++;
					}
				}
				newrowptr[i + 1] = index;
			}
			rowptr = std::move(newrowptr);
		}

		std::pair<index_p, T*> row(const size_t i) {
			return { colptr + rowptr[i] * (rank - 1), valptr + rowptr[i] };
		}

		std::pair<const_index_p, const T*> row(const size_t i) const {
			return { colptr + rowptr[i] * (rank - 1), valptr + rowptr[i] };
		}

		const_index_p entry_lower_bound(const_index_p l) const {
			auto begin = row(l[0]).first;
			auto end = row(l[0] + 1).first;
			if (begin == end)
				return end;
			return SparseRREF::lower_bound(begin, end, l + 1, rank - 1);
		}

		const_index_p entry_lower_bound(const index_v& l) const {
			return entry_lower_bound(l.data());
		}

		index_p entry_lower_bound(const_index_p l) {
			return const_cast<index_p>(std::as_const(*this).entry_lower_bound(l));
		}

		index_p entry_lower_bound(const index_v& l) {
			return const_cast<index_p>(std::as_const(*this).entry_lower_bound(l));
		}

		const_index_p entry_ptr(const_index_p l) const {
			auto ptr = entry_lower_bound(l);
			auto end = row(l[0] + 1).first;
			if (ptr == end || std::equal(ptr, ptr + rank - 1, l + 1))
				return ptr;
			return end;
		}

		const_index_p entry_ptr(const index_v& l) const {
			return entry_ptr(l.data());
		}

		index_p entry_ptr(const_index_p l) {
			return const_cast<index_p>(std::as_const(*this).entry_ptr(l));
		}

		index_p entry_ptr(const index_v& l) {
			return const_cast<index_p>(std::as_const(*this).entry_ptr(l));
		}

		// The one place where an entry is put into the buffer: make room at `index` by moving the whole
		// tail of the buffer up by one entry, write the labels and the value there, and let every row
		// from l[0] on count the new entry. val must not refer into this tensor's own valptr: reserve()
		// may move it and the shift below rewrites the slot before val is read.
		void insert_at(const index_v& l, const T& val, const size_t index) {
			assert(!in_span(&val, valptr, alloc));
			const size_t nnz = this->nnz();
			if (nnz + 1 > alloc)
				reserve((alloc + 1) * 2);
			for (size_t i = nnz; i > index; i--) {
				auto tmpptr = colptr + (i - 1) * (rank - 1);
				std::copy_backward(tmpptr, tmpptr + (rank - 1), tmpptr + 2 * (rank - 1));
				valptr[i] = valptr[i - 1];
			}
			std::copy(l.begin() + 1, l.begin() + rank, colptr + index * (rank - 1));
			valptr[index] = val;
			for (size_t i = l[0] + 1; i <= dims[0]; i++)
				rowptr[i]++;
		}

		// where an ordered search puts l, and whether that position already holds it (the search never
		// leaves the row of l[0]; a caller that replaces an entry neither of them changes the nnz)
		size_t entry_pos(const index_v& l) const {
			if (rank == 1)
				return 0; // no coordinate to search: a scalar has one position
			return (entry_lower_bound(l) - colptr) / (rank - 1);
		}

		bool entry_is(const index_v& l, const size_t pos) const {
			if (pos == rowptr[l[0] + 1])
				return false;
			auto ptr = colptr + pos * (rank - 1);
			return std::equal(ptr, ptr + (rank - 1), l.data() + 1);
		}

		// unordered, push back on the end of the row
		void push_back(const index_v& l, const T& val) {
			insert_at(l, val, rowptr[l[0] + 1]);
		}

		// ordered insert: mode = true replaces an entry that is already there, mode = false inserts a
		// second copy of it; insert_add() adds to the entry instead of replacing it
		void insert(const index_v& l, const T& val, const bool mode = true) {
			const size_t pos = entry_pos(l);
			if (mode && entry_is(l, pos)) {
				valptr[pos] = val;
				return;
			}
			insert_at(l, val, pos);
		}

		// ordered add one value
		void insert_add(const index_v& l, const T& val) {
			const size_t pos = entry_pos(l);
			if (entry_is(l, pos)) {
				valptr[pos] += val;
				return;
			}
			insert_at(l, val, pos);
		}

		/**
		 * @brief Traverse tensor rows in the range `[row_start, row_end)` and apply function `func` to each entry. The function `row_init` is called before processing each row. Non-threaded version.
		 *
		 * @tparam F1 The type of the traversal function.
		 * @tparam F2 The type of the row initialization function.
		 * @param row_start The starting row index (inclusive).
		 * @param row_end The ending row index (exclusive).
		 * @param func The traversal function to apply to each entry. Takes at least two `size_t` arguments: row index and entry index. May also receive the return value of `row_init` (if not void) as an additional argument.
		 * @param row_init The row initialization function to be called before processing each row. Takes one `size_t` arguments: row index
		 */
		template <typename F1, typename F2>
		inline void traverse(const size_t row_start, const size_t row_end, F1&& func, F2&& row_init) const {
			using F2_return_type = std::invoke_result_t<F2, size_t>;
			for (size_t i = row_start; i < row_end; i++) {
				if constexpr (std::is_void_v<F2_return_type>) {
					static_assert(std::is_invocable_v<F1, size_t, size_t>, "sparse_tensor_struct.traverse: func must be invocable with (size_t, size_t) when row_init returns void.");
					row_init(i);
					for (size_t j = rowptr[i]; j < rowptr[i + 1]; j++) {
						func(i, j);
					}
				}
				else {
					using F2_lvalue_type = std::conditional_t<std::is_reference_v<F2_return_type>, F2_return_type,std::add_lvalue_reference_t<F2_return_type>>;
					static_assert(std::is_invocable_v<F1, size_t, size_t, F2_lvalue_type>, "sparse_tensor_struct.traverse: func must be invocable with (size_t, size_t, row_init return type) when row_init does not return void.");
					auto row_data = row_init(i);
					for (size_t j = rowptr[i]; j < rowptr[i + 1]; j++) {
						func(i, j, row_data);
					}
				}
			}
		}

		/**
		 * @brief Traverse tensor rows in the range `[row_start, row_end)` and apply function `func` to each entry using multi-threading. The function `row_init` is called before processing each row, and the function `block_init` is called before processing each block within a row. This will also setup a vector of `entry_blocks_t` for each row to facilitate further parallel operations.
		 *
		 * @tparam F1 The type of the traversal function.
		 * @tparam F2 The type of the row initialization function.
		 * @tparam F3 The type of the block initialization function.
		 * @param row_start The starting row index (inclusive).
		 * @param row_end The ending row index (exclusive).
		 * @param func The traversal function to apply to each entry. Takes at least two `size_t` arguments: row index and entry index. May also receive the return values of `row_init` and `block_init` (if not void) as additional arguments.
		 * @param row_init The row initialization function to be called before processing each row. Takes two arguments: row index and `entry_blocks_t` for that row.
		 * @param block_init The block initialization function to be called before processing each block within a row. Takes at least two arguments: row index and block index. May also receive the return value of `row_init` (if not void) as an additional argument.
		 * @param pool Pointer to a thread pool for parallel execution. Must not be `nullptr`.
		 * @return A vector of `entry_blocks_t` for each row in the specified range.
		 */
		template <typename F1, typename F2, typename F3>
		inline std::vector<entry_blocks_t> traverse_setup_blocks(const size_t row_start, const size_t row_end, F1&& func, F2&& row_init, F3&& block_init, thread_pool* pool) const {
			std::vector<entry_blocks_t> row_blocks;
			if (pool == nullptr) {
				report_error("sparse_tensor_struct.traverse_setup_blocks: thread pool is required for setting up blocks.");
				return {};
			}

			using F2_return_type = std::invoke_result_t<F2, size_t, entry_blocks_t>;

			auto nthread = pool->get_thread_count();
			for (size_t i = row_start; i < row_end; i++) {
				// separate row elements into blocks
				const entry_blocks_t blks(rowptr[i], rowptr[i + 1], nthread);
				row_blocks.push_back(blks);
				if constexpr (std::is_void_v<F2_return_type>) {
					using F3_return_type = std::invoke_result_t<F3, size_t, size_t>;
					row_init(i, blks);
					pool->detach_sequence(0, blks.nblk, [&](size_t blk) {
						if constexpr (std::is_void_v<F3_return_type>) {
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t>, "sparse_tensor_struct.traverse_setup_blocks: func must be invocable with (size_t, size_t, size_t) when both row_init and block_init return void.");
							block_init(i, blk);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk);
							}
						}
						else {
							using F3_lvalue_type = std::conditional_t<std::is_reference_v<F3_return_type>, F3_return_type,std::add_lvalue_reference_t<F3_return_type>>;
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t, F3_lvalue_type>, "sparse_tensor_struct.traverse_setup_blocks: func must be invocable with (size_t, size_t, size_t, block_init return type) when row_init returns void and block_init does not.");
							auto block_data = block_init(i, blk);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk, block_data);
							}
						}
						});
					pool->wait();
				}
				else {
					using F2_lvalue_type = std::conditional_t<std::is_reference_v<F2_return_type>, F2_return_type,std::add_lvalue_reference_t<F2_return_type>>;
					using F3_return_type = std::invoke_result_t<F3, size_t, size_t, F2_lvalue_type>;
					auto row_data = row_init(i, blks);
					pool->detach_sequence(0, blks.nblk, [&](size_t blk) {
						if constexpr (std::is_void_v<std::invoke_result_t<F3, size_t, size_t, F2_lvalue_type>>) {
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t, std::invoke_result_t<F2, size_t, entry_blocks_t>>, "sparse_tensor_struct.traverse_setup_blocks: func must be invocable with (size_t, size_t, size_t, row_init return type) when block_init returns void and row_init does not.");
							block_init(i, blk, row_data);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk, row_data);
							}
						}
						else {
							using F3_lvalue_type = std::conditional_t<std::is_reference_v<F3_return_type>, F3_return_type,std::add_lvalue_reference_t<F3_return_type>>;
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t, F2_lvalue_type, F3_lvalue_type>, "sparse_tensor_struct.traverse_setup_blocks: func must be invocable with (size_t, size_t, size_t, row_init return type, block_init return type) when both row_init and block_init do not return void.");
							auto block_data = block_init(i, blk, row_data);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk, row_data, block_data);
							}
						}
						});
					pool->wait();
				}
			}

			return row_blocks;
		}

		/**
		 * @brief Traverse tensor rows in the range `[row_start, row_end)` and apply function `func` to each entry using multi-threading. The function `row_init` is called before processing each row, and the function `block_init` is called before processing each block within a row. This will use the given `std::span<entry_blocks_t>` for multi-threading.
		 *
		 * @tparam F1 The type of the traversal function.
		 * @tparam F2 The type of the row initialization function.
		 * @tparam F3 The type of the block initialization function.
		 * @param row_start The starting row index (inclusive).
		 * @param row_end The ending row index (exclusive).
		 * @param func The traversal function to apply to each entry. Takes at least two `size_t` arguments: row index and entry index. May also receive the return values of `row_init` and `block_init` (if not void) as additional arguments.
		 * @param row_init The row initialization function to be called before processing each row. Takes two arguments: row index (`size_t`) and `entry_blocks_t` for that row.
		 * @param block_init The block initialization function to be called before processing each block within a row. Takes at least two `size_t` arguments: row index and block index. May also receive the return value of `row_init` (if not void) as an additional argument.
		 * @param row_blocks A `std::span<entry_blocks_t>` containing the blocks for each row to be used.
		 * @param pool Pointer to a thread pool for parallel execution.
		 */
		template <typename F1, typename F2, typename F3>
		inline void traverse_using_blocks(const size_t row_start, const size_t row_end, F1&& func, F2&& row_init, F3&& block_init, const std::span<entry_blocks_t>& row_blocks, thread_pool* pool) const {
			if (pool == nullptr) {
				report_error("sparse_tensor_struct.traverse_using_blocks: thread pool is required for using blocks.");
				return;
			}

			using F2_return_type = std::invoke_result_t<F2, size_t, entry_blocks_t>;

			for (size_t i = row_start; i < row_end; i++) {
				const entry_blocks_t& blks = row_blocks[i - row_start];
				if (blks.nblk == 0)
					continue;
				if constexpr (std::is_void_v<F2_return_type>) {
					using F3_return_type = std::invoke_result_t<F3, size_t, size_t>;
					row_init(i, blks);
					pool->detach_sequence(0, blks.nblk, [&](size_t blk) {
						if constexpr (std::is_void_v<F3_return_type>) {
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t>, "sparse_tensor_struct.traverse_using_blocks: func must be invocable with (size_t, size_t, size_t) when both row_init and block_init return void.");
							block_init(i, blk);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk);
							}
						}
						else {
							using F3_lvalue_type = std::conditional_t<std::is_reference_v<F3_return_type>, F3_return_type,std::add_lvalue_reference_t<F3_return_type>>;
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t, F3_lvalue_type>, "sparse_tensor_struct.traverse_using_blocks: func must be invocable with (size_t, size_t, size_t, block_init return type) when row_init returns void and block_init does not.");
							auto block_data = block_init(i, blk);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk, block_data);
							}
						}
						});
					pool->wait();
				}
				else {
					using F2_lvalue_type = std::conditional_t<std::is_reference_v<F2_return_type>, F2_return_type,std::add_lvalue_reference_t<F2_return_type>>;
					using F3_return_type = std::invoke_result_t<F3, size_t, size_t, F2_lvalue_type>;
					auto row_data = row_init(i, blks);
					pool->detach_sequence(0, blks.nblk, [&](size_t blk) {
						if constexpr (std::is_void_v<F3_return_type>) {
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t, F2_lvalue_type>, "sparse_tensor_struct.traverse_using_blocks: func must be invocable with (size_t, size_t, size_t, row_init return type) when block_init returns void and row_init does not.");
							block_init(i, blk, row_data);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk, row_data);
							}
						}
						else {
							using F3_lvalue_type = std::conditional_t<std::is_reference_v<F3_return_type>, F3_return_type,std::add_lvalue_reference_t<F3_return_type>>;
							static_assert(std::is_invocable_v<F1, size_t, size_t, size_t, F2_lvalue_type, F3_lvalue_type>, "sparse_tensor_struct.traverse_using_blocks: func must be invocable with (size_t, size_t, size_t, row_init return type, block_init return type) when both row_init and block_init do not return void.");
							auto block_data = block_init(i, blk, row_data);
							for (size_t j = blks.start(blk); j < blks.end(blk); j++) {
								func(i, j, blk, row_data, block_data);
							}
						}
						});
					pool->wait();
				}
			}
		}

		// Row wise map: the kept entries of the rows [row_start, row_end) are counted first and then
		// written into `B`, whose shape the caller has already set. `dest(i)` is the result row of every
		// kept entry of the row i, `keep(i, j)` tells whether the entry (i, j) is copied and
		// `fill(B, i, j, res)` copies it to the running index `res` of its result row: the driver owns the
		// counters (B.rowptr holds them first, so no count vector is allocated) and `fill` only writes and
		// increments.
		//
		// Split the entire entry range, so short rows share tasks and long rows can
		// span several tasks. Only the first row of a block can continue a previous row.
		template <typename DestFn, typename KeepFn, typename FillFn>
		void row_map(sparse_tensor_struct<T, index_t>& B, const size_t row_start, const size_t row_end,
			DestFn&& dest, KeepFn&& keep, FillFn&& fill, thread_pool* pool) const {
			const size_t n_out = B.dims[0];
			// the result rowptr holds the counts first; it is zeroed already
			std::vector<size_t>& res_rowptr = B.rowptr;

			if (pool == nullptr) {
				for (size_t i = row_start; i < row_end; i++)
					for (size_t j = rowptr[i]; j < rowptr[i + 1]; j++)
						if (keep(i, j))
							res_rowptr[dest(i) + 1]++;
				rowptr_prefix_sum(res_rowptr, n_out);
				B.reserve(res_rowptr[n_out]);
				// one cursor per result row: its first free index is its rowptr entry
				for (size_t i = row_start; i < row_end; i++) {
					size_t res = res_rowptr[dest(i)];
					for (size_t j = rowptr[i]; j < rowptr[i + 1]; j++)
						if (keep(i, j))
							fill(B, i, j, res);
				}
				return;
			}

			const entry_blocks_t blocks(rowptr[row_start], rowptr[row_end], pool->get_thread_count());
			struct head_t { size_t row, offset; };
			std::vector<head_t> heads(blocks.nblk);
			for (size_t b = 0; b < blocks.nblk; b++)
				heads[b].row = row_index(blocks.start(b));

			auto visit_blocks = [&](auto&& visit) {
				pool->detach_sequence(size_t(0), blocks.nblk, [&](size_t b) {
					size_t first = blocks.start(b);
					const size_t last = blocks.end(b);
					for (size_t i = heads[b].row; first < last; i++) {
						const size_t end = std::min(last, rowptr[i + 1]);
						if (first < end)
							visit(heads[b], i, first, end);
						first = end;
					}
					});
				pool->wait();
				};

			// Keep the first row's count local, so only one worker writes each rowptr slot.
			visit_blocks([&](head_t& head, size_t i, size_t first, size_t end) {
				size_t n = 0;
				for (size_t j = first; j < end; j++)
					if (keep(i, j))
						n++;
				if (i == head.row)
					head.offset = n;
				else
					res_rowptr[dest(i) + 1] = n;
				});
			for (auto& head : heads) {
				auto& count = res_rowptr[dest(head.row) + 1];
				const size_t kept = head.offset;
				head.offset = count;
				count += kept;
			}
			rowptr_prefix_sum(res_rowptr, n_out);
			B.reserve(res_rowptr[n_out]);

			visit_blocks([&](const head_t& head, size_t i, size_t first, size_t end) {
				size_t res = res_rowptr[dest(i)] + (i == head.row ? head.offset : 0);
				for (size_t j = first; j < end; j++)
					if (keep(i, j))
						fill(B, i, j, res);
				});
		}

		// A run of a row map: the `nnz` kept entries of a row that start at the visited entry `k` and
		// all go to the same result row `dest`, written from the index `offset` of that row
		struct run_t {
			size_t dest;
			size_t k;
			size_t nnz;
			size_t offset;
		};

		// Row wise map of a single row, whose entries are visited in the order `perm` gives (nullptr for
		// the natural order). `dest(i, j)` has to be non-decreasing along that order, which a sorted row
		// (and a perm sorted by the same index) gives: then the kept entries of one result row are
		// consecutive, so the serial path writes them in visit order without any counter beyond the
		// result rowptr, and the pool path only has to know where each run of equal result rows starts.
		template <typename DestFn, typename KeepFn, typename FillFn>
		void row_map_run(sparse_tensor_struct<T, index_t>& B, const size_t row, const std::vector<size_t>* perm,
			DestFn&& dest, KeepFn&& keep, FillFn&& fill, thread_pool* pool) const {
			const size_t n_out = B.dims[0];
			const size_t begin = rowptr[row];
			const size_t len = rowptr[row + 1] - begin;
			// the k-th visited entry of the row
			auto entry_at = [&](const size_t k) { return begin + (perm == nullptr ? k : (*perm)[k]); };
			std::vector<size_t>& res_rowptr = B.rowptr;

			if (pool == nullptr) {
				// count: res_rowptr[k + 1] counts the entries whose result row is k
				for (size_t k = 0; k < len; k++) {
					const size_t j = entry_at(k);
					if (keep(row, j))
						res_rowptr[dest(row, j) + 1]++;
				}
				rowptr_prefix_sum(res_rowptr, n_out);
				B.reserve(res_rowptr[n_out]);
				// write: a monotone map puts every kept entry behind the kept entries before it, so its
				// index in the result is the running count, and the result rows come out grouped
				size_t res = 0;
				for (size_t k = 0; k < len; k++) {
					const size_t j = entry_at(k);
					if (keep(row, j))
						fill(B, row, j, res);
				}
				return;
			}

			// pool: one run per group of kept entries with the same result row, so that the writing can be
			// shared out; the counts fall out as the runs are closed
			std::vector<run_t> runs;
			size_t cur_dest = 0;
			size_t cur_nnz = 0;
			bool open = false;
			for (size_t k = 0; k < len; k++) {
				const size_t j = entry_at(k);
				if (!keep(row, j))
					continue;
				const size_t d = dest(row, j);
				if (open && d == cur_dest) {
					cur_nnz++;
					continue;
				}
				if (open) {
					res_rowptr[cur_dest + 1] += cur_nnz;
					runs.back().nnz = cur_nnz;
				}
				runs.push_back(run_t{ d, k, 0, 0 });
				cur_dest = d;
				cur_nnz = 1;
				open = true;
			}
			if (open) {
				res_rowptr[cur_dest + 1] += cur_nnz;
				runs.back().nnz = cur_nnz;
			}
			rowptr_prefix_sum(res_rowptr, n_out);
			B.reserve(res_rowptr[n_out]);
			// the runs are in result row order, so a run starts where its own row is still free
			size_t cursor = 0;
			size_t last_dest = 0;
			bool first = true;
			for (run_t& r : runs) {
				if (first || r.dest != last_dest) {
					first = false;
					last_dest = r.dest;
					cursor = res_rowptr[r.dest];
				}
				r.offset = cursor;
				cursor += r.nnz;
			}
			// write the entries of a run: the run holds exactly `nnz` kept entries from `k` on
			auto write_run = [&](const run_t& r) {
				size_t res = r.offset;
				for (size_t k = r.k, done = 0; done < r.nnz; k++) {
					const size_t j = entry_at(k);
					if (!keep(row, j))
						continue;
					fill(B, row, j, res);
					done++;
				}
				};
			pool->detach_blocks(0, runs.size(), [&](size_t ss, size_t ee) {
				for (size_t r = ss; r < ee; r++)
					write_run(runs[r]);
				});
			pool->wait();
		}


		// take a span of rows
		// sparse_tensor_struct.take({start, end}) returns a sparse_tensor with rows indexed in [start, end)
		sparse_tensor_struct<T, index_t> take(const interval_t& span, thread_pool* pool = nullptr) const {
			if (span.second > dims[0]) {
				report_error("sparse_tensor_struct.take: [start, end) out of [0, dims[0]).");
				return {};
			}
			if (span.first > span.second) {
				report_error("sparse_tensor_struct.take: invalid span.");
				return {};
			}
			if (span.first < 0 || span.second < 0) {
				report_error("sparse_tensor_struct.take: expect non-negative indices.");
				return {};
			}

			std::vector<size_t> res_dims = dims;
			res_dims[0] = span.second - span.first;
			size_t res_nnz = rowptr[span.second] - rowptr[span.first];
			sparse_tensor_struct<T, index_t> B(res_dims, res_nnz);
			const size_t start = rowptr[span.first];
			const size_t end = rowptr[span.second];
			for (size_t i = span.first; i < span.second; i++) {
				B.rowptr[i - span.first + 1] = rowptr[i + 1] - start;
			}

			auto method = [&](size_t ss, size_t ee) {
				std::copy(colptr + ss * (rank - 1), colptr + ee * (rank - 1), B.colptr + (ss - start) * (rank - 1));
				std::copy(valptr + ss, valptr + ee, B.valptr + (ss - start));
				};

			if (pool == nullptr) {
				method(start, end);
			}
			else {
				pool->detach_blocks(start, end, method);
				pool->wait();
			}
			return B;
		}

		// take a span of elements
		// sparse_tensor_struct.take(levelspec, {start, end}) returns a sparse_tensor_struct whose elements have the levelspec-th index in range [start, end)
		// elements in the resulting sparse_tensor_struct have their levelspec-th indices reindexed in [0, end - start)
		sparse_tensor_struct<T, index_t> take(const size_t levelspec, const interval_t& span, thread_pool* pool = nullptr) const {
			if (levelspec == 0)
				return take(span, pool);

			else if (levelspec < rank) {
				if (span.second > dims[levelspec]) {
					report_error("sparse_tensor_struct.take: [start, end) out of [0, dims[levelspec]).");
					return {};
				}
				if (span.first > span.second) {
					report_error("sparse_tensor_struct.take: invalid span.");
					return {};
				}
				if (span.first < 0 || span.second < 0) {
					report_error("sparse_tensor_struct.take: expect non-negative indices.");
					return {};
				}

				std::vector<size_t> res_dims = dims;
				res_dims[levelspec] = span.second - span.first;
				sparse_tensor_struct<T, index_t> B(res_dims);
				// the entries that keep their coordinate at the levelspec-th level, reindexed to the span
				auto dest = [](size_t i) { return i; };
				auto keep = [&](size_t, size_t j) {
					const index_t coord = colptr[j * (rank - 1) + levelspec - 1];
					return coord >= span.first && coord < span.second;
					};
				auto fill = [&](sparse_tensor_struct<T, index_t>& R, size_t, size_t j, size_t& res) {
					auto tmpptr = colptr + j * (rank - 1);
					std::copy(tmpptr, tmpptr + rank - 1, R.colptr + res * (rank - 1));
					R.colptr[res * (rank - 1) + levelspec - 1] -= span.first;
					R.valptr[res] = valptr[j];
					res++;
					};
				row_map(B, 0, dims[0], dest, keep, fill, pool);
				return B;
			}
			else {
				report_error("sparse_tensor_struct.take: levelspec out of rank.");
				return {};
			}
		}

		// extract a (rank-1) tensor by fixing the first index
		sparse_tensor_struct<T, index_t> extract(const index_t index, thread_pool* pool = nullptr) const {
			// Note: require sorted/perm to ensure correctness
			if (rank <= 1) {
				report_error("sparse_tensor_struct.extract: a rank 1 tensor cannot be extracted");
				return {};
			}
			if (index < 0) {
				report_error("sparse_tensor_struct.extract: expect non-negative indices.");
				return {};
			}
			if (index >= static_cast<index_t>(dims[0])) {
				report_error("sparse_tensor_struct.extract: index out of range.");
				return {};
			}

			std::vector<size_t> res_dims(rank - 1);
			for (size_t i = 0; i < rank - 1; i++)
				res_dims[i] = dims[i + 1];
			sparse_tensor_struct<T, index_t> B(res_dims);
			const auto perm = row_order(index, pool);
			auto dest = [&](size_t, size_t j) { return static_cast<size_t>(colptr[j * (rank - 1)]); };
			auto keep = [](size_t, size_t) { return true; };
			auto fill = [&](sparse_tensor_struct<T, index_t>& R, size_t, size_t j, size_t& res) {
				auto tmpptr = colptr + j * (rank - 1);
				std::copy(tmpptr + 1, tmpptr + (rank - 1), R.colptr + res * (rank - 2));
				R.valptr[res] = valptr[j];
				res++;
				};
			row_map_run(B, index, perm.empty() ? nullptr : &perm, dest, keep, fill, pool);
			return B;
		}

		// extract a (rank-1) tensor by fixing the levelspec-th index
		sparse_tensor_struct<T, index_t> extract(const size_t levelspec, const index_t index, thread_pool* pool = nullptr) const {
			// Note: require sorted/perm to ensure correctness if levelspec == 0
			if (levelspec == 0)
				return extract(index, pool);
			if (levelspec >= rank) {
				report_error("sparse_tensor_struct.extract: levelspec out of rank.");
				return {};
			}
			if (index < 0) {
				report_error("sparse_tensor_struct.extract: expect non-negative indices.");
				return {};
			}
			if (index >= static_cast<index_t>(dims[levelspec])) {
				report_error("sparse_tensor_struct.extract: index out of range.");
				return {};
			}

			std::vector<size_t> res_dims(rank - 1);
			for (size_t i = 0; i < rank - 1; i++) {
				if (i < levelspec)
					res_dims[i] = dims[i];
				else
					res_dims[i] = dims[i + 1];
			}
			sparse_tensor_struct<T, index_t> B(res_dims);
			auto dest = [](size_t i) { return i; };
			auto keep = [&](size_t, size_t j) { return colptr[j * (rank - 1) + levelspec - 1] == index; };
			auto fill = [&](sparse_tensor_struct<T, index_t>& R, size_t, size_t j, size_t& res) {
				auto tmpptr = colptr + j * (rank - 1);
				std::copy(tmpptr, tmpptr + levelspec - 1, R.colptr + res * (rank - 2));
				std::copy(tmpptr + levelspec, tmpptr + (rank - 1), R.colptr + res * (rank - 2) + levelspec - 1);
				R.valptr[res] = valptr[j];
				res++;
				};
			row_map(B, 0, dims[0], dest, keep, fill, pool);
			return B;
		}

		/* extract certain part from tensor, similar to Part in Mathematica
		   part specification for each level:
		   - `index_t`: extract that index
		   - `std::pair<index_t, index_t>`: take the span `[first, second)`
		   Note: the result must be itself a sparse tensor_struct, i.e., has rank >= 2.
		*/
		sparse_tensor_struct<T, index_t> part(const std::vector<std::variant<index_t, interval_t>>& partspec, thread_pool* pool = nullptr) const {
			// Note: require sorted/perm to ensure correctness if partspec[0] is index_t
			if (partspec.size() != rank) {
				report_error("sparse_tensor_struct.part: partspec size not equal to rank.");
				return {};
			}

			// process partspec to get result dimensions
			std::vector<size_t> res_dims;
			std::vector<uint8_t> is_span(rank, 0); // record the partspec type at each level
			for (size_t i = 0; i < rank; i++) {
				if (std::holds_alternative<index_t>(partspec[i])) {
					index_t idx = std::get<index_t>(partspec[i]);
					if (idx < 0 || idx >= static_cast<index_t>(dims[i])) {
						report_error("sparse_tensor_struct.part: index out of range.");
						return {};
					}
					is_span[i] = 0;
				}
				else {
					auto& span = std::get<interval_t>(partspec[i]);
					if (span.first < 0 || span.second < 0) {
						report_error("sparse_tensor_struct.part: expect non-negative indices.");
						return {};
					}
					if (span.first > span.second) {
						report_error("sparse_tensor_struct.part: invalid span.");
						return {};
					}
					if (span.second > static_cast<index_t>(dims[i])) {
						report_error("sparse_tensor_struct.part: [start, end) out of [0, dims[i]).");
						return {};
					}
					if (span.first == 0 && span.second == dims[i])
						is_span[i] = 2; // full span
					else
						is_span[i] = 1; // partial span
					res_dims.push_back(span.second - span.first);
				}
			}
			// check result rank
			if (res_dims.size() < 2) {
				report_error("sparse_tensor_struct.part: result tensor rank < 2.");
				return {};
			}

			// Now introduce some helper variables and functions

			// levels which need to check (index or partial span), element: [level, type]
			std::vector<std::pair<size_t, uint8_t>> coord_check_levels;
			for (size_t i = 1; i < rank; i++) {
				if (is_span[i] != 2) {
					coord_check_levels.push_back(std::make_pair(i, is_span[i]));
				}
			}
			// check if an coordinate is in the partspec
			auto check_coordinate = [&](const_index_p coord) {
				for (const auto& [level, type] : coord_check_levels) {
					if (type == 0) {
						const index_t idx = std::get<index_t>(partspec[level]);
						if (coord[level - 1] != idx)
							return false;
					}
					else if (type == 1) {
						const auto& span = std::get<interval_t>(partspec[level]);
						if (coord[level - 1] < span.first || coord[level - 1] >= span.second)
							return false;
					}
				}
				return true;
			};

			// levels which need to copy (span), element: [[old level, new level - 1], reindex offset] (note that new level - 1 == its position in new_coord)
			std::vector<std::pair<std::pair<size_t, size_t>, index_t>> coord_copy_levels;
			for (size_t i = 1; i < rank; i++) {
				if (is_span[i] != 0) {
					coord_copy_levels.push_back(std::make_pair(std::make_pair(i, coord_copy_levels.size()), std::get<interval_t>(partspec[i]).first));
				}
			}
			// used when is_span[0] == 0, old colptr[new_row_level] becomes the row level (therefore chopped in new colptr)
			const size_t new_row_level = coord_copy_levels[0].first.first - 1;
			const index_t new_row_reindex = coord_copy_levels[0].second;
			// when is_span[0] == 0, old colptr[new_row_level] should not be copied to new colptr
			if (is_span[0] == 0) {
				coord_copy_levels.erase(coord_copy_levels.begin());
				// re-index new levels
				for (auto& [old_new_level, offset] : coord_copy_levels) {
					old_new_level.second -= 1;
				}
			}
			// copy colptr from old_coord to new_coord
			auto copy_colptr = [&](const_index_p old_coord, index_p new_coord) {
				for (const auto& [old_new_level, reindex] : coord_copy_levels) {
					auto& [old_level, new_pos] = old_new_level;
					new_coord[new_pos] = old_coord[old_level - 1] - reindex;
				}
			};

			// interval representation of rowspec
			interval_t row_span;
			if (is_span[0] == 0) {
				index_t idx = std::get<index_t>(partspec[0]);
				row_span = std::make_pair(idx, idx + 1);
			}
			else {
				row_span = std::get<interval_t>(partspec[0]);
			}
			// rowspec index, only used when is_span[0] == 0
			const size_t rowspec_idx = (is_span[0] == 0) ? std::get<index_t>(partspec[0]) : row_span.first;

			sparse_tensor_struct<T, index_t> B(res_dims);

			// the result row of an entry: the rowspec fixes it when it is a span, and the first copied
			// level gives it when the rowspec is an index (then every entry read comes from one row)
			auto dest_span = [&](size_t i) { return i - row_span.first; };
			auto dest_index = [&](size_t, size_t j) {
				return static_cast<size_t>(colptr[j * (rank - 1) + new_row_level] - new_row_reindex);
				};
			auto keep = [&](size_t, size_t j) { return check_coordinate(colptr + j * (rank - 1)); };
			auto fill = [&](sparse_tensor_struct<T, index_t>& R, size_t, size_t j, size_t& res) {
				auto oldptr = colptr + j * (rank - 1);
				auto newptr = R.colptr + res * (R.rank - 1);
				copy_colptr(oldptr, newptr);
				R.valptr[res] = valptr[j];
				res++;
				};

			if (is_span[0] != 0)
				row_map(B, row_span.first, row_span.second, dest_span, keep, fill, pool);
			else {
				const auto perm = row_order(rowspec_idx, pool);
				row_map_run(B, rowspec_idx, perm.empty() ? nullptr : &perm, dest_index, keep, fill, pool);
			}
			return B;
		}

		sparse_tensor_struct<T, index_t> transpose(const std::vector<size_t>& perm, thread_pool* pool = nullptr, const bool sort_ind = true) const {
			if (perm.size() != rank) {
				report_error("sparse_tensor_struct.transpose: perm must have one entry per rank");
				return {};
			}
			std::vector<bool> seen(rank, false);
			for (size_t i = 0; i < rank; i++) {
				if (perm[i] >= rank || seen[perm[i]]) {
					report_error("sparse_tensor_struct.transpose: perm must be a permutation");
					return {};
				}
				seen[perm[i]] = true;
			}
			if (rank == 1)
				return *this;
			std::vector<size_t> lperm(rank);
			for (size_t i = 0; i < rank; i++)
				lperm[i] = dims[perm[i]];
			sparse_tensor_struct<T, index_t> B(lperm, nnz());

			const size_t width = rank - 1;
			const size_t axis = perm[0];
			if (axis == 0)
				B.rowptr = rowptr;
			else {
				// Each row's end offset starts as a write cursor at the beginning
				// of the row and reaches its final value as entries are scattered.
				for (size_t j = 0; j < nnz(); j++)
					B.rowptr[static_cast<size_t>(colptr[j * width + axis - 1]) + 1]++;
				auto first = B.rowptr.begin() + 1;
				std::exclusive_scan(first, B.rowptr.end(), first, size_t(0));
			}
			for (size_t i = 0; i < dims[0]; i++) {
				for (size_t j = rowptr[i]; j < rowptr[i + 1]; j++) {
					const auto src = colptr + j * width;
					const size_t pos = axis == 0 ? j : B.rowptr[static_cast<size_t>(src[axis - 1]) + 1]++;
					auto dst = B.colptr + pos * width;
					for (size_t k = 1; k < rank; k++)
						dst[k - 1] = perm[k] == 0 ? static_cast<index_t>(i) : src[perm[k] - 1];
					B.valptr[pos] = valptr[j];
				}
			}
			if (sort_ind && !B.check_sorted())
				B.sort_indices(pool);
			return B;
		}

		bool row_sorted(const size_t i) const {
			for (size_t j = rowptr[i] + 1; j < rowptr[i + 1]; j++)
				if (lexico_compare(colptr + (j - 1) * (rank - 1), colptr + j * (rank - 1), rank - 1) > 0)
					return false;
			return true;
		}

		// Only a fixed first index needs its row ordered for row_map_run.
		std::vector<size_t> row_order(const size_t i, thread_pool* pool) const {
			if (row_sorted(i))
				return {};
			auto perm = perm_init(row_nnz(i));
			const auto first = colptr + rowptr[i] * (rank - 1);
			parallel_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
				return lexico_compare(first + a * (rank - 1), first + b * (rank - 1), rank - 1) < 0;
				}, pool);
			return perm;
		}

		bool check_sorted() const {
			for (size_t i = 0; i < dims[0]; i++)
				if (!row_sorted(i))
					return false;
			return true;
		}

		// multithread version use more memory and it will compress the tensor
		void sort_indices(thread_pool* pool = nullptr) {
			auto sort_row = [&](const size_t row, std::vector<size_t>& perm) {
				const size_t rownnz = rowptr[row + 1] - rowptr[row];
				perm.resize(rownnz);
				for (size_t j = 0; j < rownnz; j++)
					perm[j] = j;
				auto less = [&](size_t a, size_t b) {
					auto ptra = colptr + (rowptr[row] + a) * (rank - 1);
					auto ptrb = colptr + (rowptr[row] + b) * (rank - 1);
					return lexico_compare(ptra, ptrb, rank - 1) < 0;
					};
				parallel_sort(perm.begin(), perm.end(), less, pool);
				};

			if (pool == nullptr) {
				std::vector<size_t> perm;
				for (size_t i = 0; i < dims[0]; i++) {
					sort_row(i, perm);
					permute(perm, colptr + rowptr[i] * (rank - 1), rank - 1);
					permute(perm, valptr + rowptr[i]);
				}
				return;
			}

			auto nz = nnz();
			if (nz == 0) {
				release(); // nothing to sort: keep the shape, just drop the unused capacity
				return;
			}
			auto n_colptr = s_malloc<index_t>(nz * (rank - 1));
			auto n_valptr = s_malloc<T>(nz);
			for (size_t i = 0; i < nz; i++)
				new (n_valptr + i) T();

			auto loop_rows = [&](size_t ss, size_t ee) {
				std::vector<size_t> perm;
				for (size_t i = ss; i < ee; i++) {
					sort_row(i, perm);
					for (size_t j = 0; j < perm.size(); j++) {
						auto oldptr = colptr + (rowptr[i] + perm[j]) * (rank - 1);
						auto newptr = n_colptr + (rowptr[i] + j) * (rank - 1);
						std::copy(oldptr, oldptr + (rank - 1), newptr);
						n_valptr[rowptr[i] + j] = valptr[rowptr[i] + perm[j]];
					}
				}
				};

			if (dims[0] < pool->get_thread_count()) {
				// few rows: each row gets the pool (and a long one is sorted in parallel), instead of
				// the rows being shared out (which would leave a single row to one thread)
				loop_rows(0, dims[0]);
			}
			else {
				// one dispatch for all the rows, one perm vector per block instead of one per row
				pool->detach_blocks(0, dims[0], [&](size_t ss, size_t ee) { loop_rows(ss, ee); });
				pool->wait();
			}
			for (size_t i = 0; i < alloc; i++)
				valptr[i].~T();
			s_free(colptr);
			s_free(valptr);
			colptr = n_colptr;
			valptr = n_valptr;
			alloc = nz;
		}
	};

	// define the default sparse tensor
	template <typename T, typename index_t = int, SPARSE_TYPE Type = SPARSE_COO> struct sparse_tensor;

	template <typename T, typename index_t> struct sparse_tensor<T, index_t, SPARSE_CSR> {
		sparse_tensor_struct<T, index_t> data;

		using index_v = std::vector<index_t>;
		using index_p = index_t*;
		using const_index_p = const index_t*;

		void clear() { data.clear(); }

		// the empty state is a valid 0 x 0 matrix, so that nnz(), dim(), check_sorted() and the
		// rowptr bookkeeping stay well defined on a tensor returned by a rejected call
		sparse_tensor() {
			data.rank = 2;
			data.dims = { 0, 0 };
			data.rowptr = { 0 };
		}
		~sparse_tensor() {}
		sparse_tensor(const std::vector<size_t>& l, size_t aoc = 8) : data(l, aoc) {}
		// A pair of dimensions in braces can also construct a sparse_mat.
		sparse_tensor(std::initializer_list<size_t> dims, size_t aoc = 8)
			: sparse_tensor(std::vector<size_t>(dims), aoc) {}
		sparse_tensor(const sparse_tensor& l) : data(l.data) {}
		sparse_tensor(sparse_tensor&& l) noexcept : data(std::move(l.data)) {}
		sparse_tensor& operator=(const sparse_tensor& l) { data = l.data; return *this; }
		sparse_tensor& operator=(sparse_tensor&& l) noexcept { data = std::move(l.data); return *this; }

		size_t alloc() const { return data.alloc; }
		size_t rank() const { return data.rank; }
		size_t nnz() const { return data.rowptr[data.dims[0]]; }
		auto& rowptr() { return data.rowptr; }
		const auto& rowptr() const { return data.rowptr; }
		index_p colptr() { return data.colptr; }
		const_index_p colptr() const { return data.colptr; }
		T* valptr() { return data.valptr; }
		const T* valptr() const { return data.valptr; }
		auto& dims() { return data.dims; }
		const auto& dims() const { return data.dims; }
		size_t dim(const size_t i) const { return data.dims[i]; }
		index_p index(const size_t i) { return data.colptr + i * (rank() - 1); }
		const_index_p index(const size_t i) const { return data.colptr + i * (rank() - 1); }
		T& val(const size_t i) { return data.valptr[i]; }
		const T& val(const size_t i) const { return data.valptr[i]; }
		bool check_sorted() const { return data.check_sorted(); }
		void zero() { data.zero(); }
		// val must not refer into this tensor's own valptr (see insert_at)
		void insert(const index_v& l, const T& val, bool mode = true) { data.insert(l, val, mode); }
		// For bulk construction, append to COO and move it into CSR once.
		void push_back(const index_v& l, const T& val) { data.push_back(l, val); }
		void canonicalize() { data.canonicalize(); }
		void sort_indices(thread_pool* pool = nullptr) { data.sort_indices(pool); }
		void reserve(const size_t size) { data.reserve(size); }
		void shrink_to_fit() { data.shrink_to_fit(); }
		sparse_tensor transpose(const std::vector<size_t>& perm, thread_pool* pool = nullptr, const bool sort_ind = true) const {
			sparse_tensor B;
			B.data = data.transpose(perm, pool, sort_ind);
			return B;
		}

		void change_dims(const std::vector<size_t>& new_dims) { data.change_dims(new_dims); }

		// index vector (row index included at first) of the i-th entry
		index_v index_vector(const size_t i) const {
			index_v result(rank());
			result[0] = static_cast<index_t>(data.row_index(i));
			for (size_t j = 1; j < rank(); j++)
				result[j] = index(i)[j - 1];
			return result;
		}

		// take a span of elements
		// sparse_tensor.take(levelspec, {start, end}) returns a sparse_tensor whose elements have the levelspec-th index in range [start, end)
		// elements in the resulting sparse_tensor have their levelspec-th indices reindexed in [0, end - start)
		sparse_tensor take(const size_t levelspec, const std::pair<size_t, size_t>& span, thread_pool* pool = nullptr) const {
			sparse_tensor B;
			B.data = data.take(levelspec, span, pool);
			return B;
		}

		// extract a (rank-1) tensor by fixing the levelspec-th index
		sparse_tensor extract(const size_t levelspec, const size_t index, thread_pool* pool = nullptr) const {
			// Note: require sorted/perm to ensure correctness if levelspec == 0
			sparse_tensor B;
			B.data = data.extract(levelspec, index, pool);
			return B;
		}

		/* extract certain part from tensor, similar to Part in Mathematica
		   part specification for each level:
		   - `index_t`: extract that index
		   - `std::vector<std::pair<index_t, index_t>>`: take the union of spans `[first, second)`
		   Note: the result must be itself a sparse_tensor, i.e., has rank >= 2.
		*/
		sparse_tensor part(const std::vector<std::variant<index_t, std::pair<index_t, index_t>>>& partspec, thread_pool* pool = nullptr) const {
			// Note: require sorted/perm to ensure correctness if partspec[0] is index_t
			sparse_tensor B;
			B.data = data.part(partspec, pool);
			return B;
		}

		void convert_from_COO(const sparse_tensor<T, index_t, SPARSE_COO>& l, thread_pool* pool = nullptr) {
			// a rank 0 tensor has no CSR form: there is no row index to build the rowptr from, and the
			// data.dims[0] reads below would be out of bounds. The empty matrix is all that CSR can
			// express here, so report the lost entries and return it
			if (l.rank() == 0) {
				if (l.nnz() != 0)
					report_error("sparse_tensor: a rank 0 tensor cannot be converted to CSR");
				data.clear();
				data.init({ 0, 0 });
				return;
			}
			const auto old_rank = data.rank;
			const size_t nnz = l.nnz(), newrank = l.rank();
			data.dims.assign(l.data.dims.begin() + 1, l.data.dims.end());
			data.rank = newrank;
			if (alloc() < nnz)
				reserve(nnz);
			else if (old_rank != newrank && alloc() != 0)
				data.colptr = s_realloc<index_t>(data.colptr, alloc() * (newrank - 1));
			data.rowptr.assign(data.dims[0] + 1, 0);
			if (!nnz)
				return;

			std::vector<size_t> perm;
			if (!l.check_sorted()) {
				perm = perm_init(nnz);
				parallel_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
					return lexico_compare(l.index(a), l.index(b), newrank) < 0;
					}, pool);
			}
			const auto first = l.index(perm.empty() ? 0 : perm.front())[0];
			const auto last = l.index(perm.empty() ? nnz - 1 : perm.back())[0];
			if (first < 0 || size_t(last) >= data.dims[0]) {
				report_error("sparse_tensor: COO row index out of range");
				return;
			}
			if (perm.empty()) {
				std::copy_n(l.data.valptr, nnz, data.valptr);
				for (size_t i = 0; i < nnz; i++) {
					const auto src = l.index(i);
					data.rowptr[size_t(src[0]) + 1]++;
					if (newrank > 1)
						std::copy(src + 1, src + newrank, index(i));
				}
				rowptr_prefix_sum(data.rowptr, data.dims[0]);
				return;
			}

			// The first entry of each row owns its offset and those of any empty
			// rows just before it. Looking back one entry also handles split rows.
			auto gather = [&](size_t ss, size_t ee) {
				size_t next = ss == 0 ? 0 : size_t(l.index(perm[ss - 1])[0]) + 1;
				for (size_t j = ss; j < ee; j++) {
					const auto src = l.index(perm[j]);
					while (next <= size_t(src[0]))
						data.rowptr[next++] = j;
					if (newrank > 1)
						std::copy(src + 1, src + newrank, index(j));
					data.valptr[j] = l.val(perm[j]);
				}
				if (ee == nnz)
					std::fill(data.rowptr.begin() + next, data.rowptr.end(), nnz);
				};
			if (pool == nullptr)
				gather(0, nnz);
			else {
				pool->detach_blocks(0, nnz, gather);
				pool->wait();
			}
		}

		// With sort_ind=false, rows must already be grouped in increasing order.
		// Keep the input order within each row, including duplicates.
		void move_from_COO(sparse_tensor<T, index_t, SPARSE_COO>&& l, thread_pool* pool = nullptr, bool sort_ind = true) noexcept {
			// a rank 0 tensor has no CSR form: there is no row index to build the rowptr from, and the
			// data.dims[0] reads below would be out of bounds. The empty matrix is all that CSR can
			// express here, so report the lost entries and return it
			if (l.rank() == 0) {
				if (l.nnz() != 0)
					report_error("sparse_tensor: a rank 0 tensor cannot be converted to CSR");
				data.clear();
				data.init({ 0, 0 });
				return;
			}
			if (sort_ind && !l.check_sorted())
				l.sort_indices(pool);

			const size_t rows = l.dim(0), rank = l.rank(), nnz = l.nnz();
			std::vector<size_t> offsets(rows + 1);
			data = std::move(l.data);
			// Strip the leading coordinate in place. The write cursor always
			// trails the unread coordinates, so no second index buffer is needed.
			size_t last_row = 0;
			auto dst = data.colptr;
			for (size_t i = 0; i < nnz; ++i) {
				const auto src = data.colptr + i * rank;
				const size_t row = src[0];
				if (row < last_row || row >= rows) {
					report_error("sparse_tensor: COO rows must be in range and nondecreasing");
					data.init({ 0, 0 }, 0);
					return;
				}
				++offsets[row + 1];
				last_row = row;
				for (size_t j = 1; j < rank; ++j)
					*dst++ = src[j];
			}
			rowptr_prefix_sum(offsets, rows);
			data.rowptr = std::move(offsets);
			data.dims.erase(data.dims.begin());
			data.rank = rank;
			// Keep the coordinate buffer large enough for the advertised capacity.
			if (data.alloc == nnz && nnz != 0)
				data.colptr = s_realloc<index_t>(data.colptr, nnz * (data.rank - 1));
			else
				data.reserve(nnz);
		}

		// constructor from COO
		sparse_tensor(const sparse_tensor<T, index_t, SPARSE_COO>& l, thread_pool* pool = nullptr) { convert_from_COO(l, pool); }
		sparse_tensor& operator=(const sparse_tensor<T, index_t, SPARSE_COO>& l) {
			// Note: require sorted/perm to ensure correctness
			convert_from_COO(l);
			return *this;
		}

		sparse_tensor(sparse_tensor<T, index_t, SPARSE_COO>&& l, thread_pool* pool = nullptr, bool sort_ind = true) noexcept {
			move_from_COO(std::move(l), pool, sort_ind);
		}

		sparse_tensor& operator=(sparse_tensor<T, index_t, SPARSE_COO>&& l) noexcept {
			// Note: require sorted/perm to ensure correctness
			move_from_COO(std::move(l));
			return *this;
		}

		// convert a sparse matrix to a sparse tensor
		void convert_from_sparse_mat(const sparse_mat<T, index_t>& mat, thread_pool* pool = nullptr, const bool sort_ind = true) {
			const auto old_rank = data.rank;
			data.dims = { mat.nrow, mat.ncol };
			data.rank = 2;

			auto nnz = mat.nnz();
			if (alloc() < nnz)
				reserve(nnz);
			else if (alloc() != 0 && old_rank != 2)
				data.colptr = s_realloc<index_t>(data.colptr, alloc() * (data.rank - 1));

			// compute the rowptr
			data.rowptr.resize(mat.nrow + 1, 0);
			for (size_t i = 0; i < mat.nrow; i++) {
				data.rowptr[i + 1] = data.rowptr[i] + mat[i].nnz();
			}
			// copy the values and column indices
			// one row body, run by the pool or in a plain loop
			auto copy_row = [&](const size_t i) {
				std::copy(mat[i].indices, mat[i].indices + mat[i].nnz(), data.colptr + data.rowptr[i]);
				std::copy(mat[i].entries, mat[i].entries + mat[i].nnz(), data.valptr + data.rowptr[i]);
				};
			if (pool == nullptr) {
				for (size_t i = 0; i < mat.nrow; i++)
					copy_row(i);
			}
			else {
				pool->detach_loop(0, mat.nrow, copy_row);
				pool->wait();
			}
			if (sort_ind && !check_sorted())
				sort_indices(pool);
		}

		void move_from_sparse_mat(sparse_mat<T, index_t>&& mat, thread_pool* pool = nullptr, const bool sort_ind = true) {
			data.clear();
			data.init({ mat.nrow, mat.ncol }, mat.nnz());

			for (size_t i = 0; i < mat.nrow; i++)
				data.rowptr[i + 1] = data.rowptr[i] + mat[i].nnz();

			auto move_row = [&](size_t i) {
				if (mat[i].nnz() != 0) {
					if (sort_ind)
						mat[i].sort_indices(); // sort each source row in place
					std::copy(mat[i].indices, mat[i].indices + mat[i].nnz(), data.colptr + data.rowptr[i]);
					std::move(mat[i].entries, mat[i].entries + mat[i].nnz(), data.valptr + data.rowptr[i]);
				}
				mat[i].clear();
				};
			if (pool == nullptr) {
				for (size_t i = 0; i < mat.nrow; i++)
					move_row(i);
			}
			else {
				pool->detach_loop(0, mat.nrow, move_row);
				pool->wait();
			}
			mat.clear();
		}

		sparse_mat<T, index_t> to_sparse_mat(thread_pool* pool = nullptr) const & {
			if (rank() != 2) {
				report_error("sparse_tensor.to_sparse_mat: rank must be 2");
				return sparse_mat<T, index_t>();
			}

			sparse_mat<T, index_t> mat(data.dims[0], data.dims[1]);
			// one row body, run by the pool or in a plain loop
			auto copy_row = [&](const size_t i) {
				const size_t nz = data.rowptr[i + 1] - data.rowptr[i];
				mat[i].reserve(nz);
				mat[i].resize(nz);
				std::copy(data.colptr + data.rowptr[i], data.colptr + data.rowptr[i + 1], mat[i].indices);
				std::copy(data.valptr + data.rowptr[i], data.valptr + data.rowptr[i + 1], mat[i].entries);
				};
			if (pool == nullptr) {
				for (size_t i = 0; i < data.dims[0]; i++)
					copy_row(i);
			}
			else {
				pool->detach_loop(0, data.dims[0], copy_row);
				pool->wait();
			}
			return mat;
		}

		sparse_mat<T, index_t> to_sparse_mat(thread_pool* pool = nullptr) && {
			if (rank() != 2) {
				std::cerr << "sparse_tensor.to_sparse_mat: rank must be 2" << std::endl;
				return sparse_mat<T, index_t>();
			}

			sparse_mat<T, index_t> mat(data.dims[0], data.dims[1]);
			auto move_row = [&](size_t i) {
				auto nz = data.rowptr[i + 1] - data.rowptr[i];
				if (nz == 0)
					return;
				mat[i].reserve(nz);
				mat[i].resize(nz);
				std::copy(data.colptr + data.rowptr[i], data.colptr + data.rowptr[i + 1], mat[i].indices);
				std::move(data.valptr + data.rowptr[i], data.valptr + data.rowptr[i + 1], mat[i].entries);
				};
			if (pool == nullptr) {
				for (size_t i = 0; i < data.dims[0]; i++)
					move_row(i);
			}
			else {
				pool->detach_loop(0, data.dims[0], move_row);
				pool->wait();
			}
			clear();
			return mat;
		}

		sparse_tensor(const sparse_mat<T, index_t>& mat, thread_pool* pool = nullptr) {
			convert_from_sparse_mat(mat, pool);
		}

		sparse_tensor& operator=(const sparse_mat<T, index_t>& mat) {
			convert_from_sparse_mat(mat);
			return *this;
		}

		sparse_tensor(sparse_mat<T, index_t>&& mat, thread_pool* pool = nullptr) {
			move_from_sparse_mat(std::move(mat), pool);
		}

		sparse_tensor& operator=(sparse_mat<T, index_t>&& mat) {
			move_from_sparse_mat(std::move(mat));
			return *this;
		}

		// only for test
		void print_test() const {
			for (size_t i = 0; i < data.dims[0]; i++) {
				for (size_t j = data.rowptr[i]; j < data.rowptr[i + 1]; j++) {
					std::cout << i << " ";
					for (size_t k = 0; k < data.rank - 1; k++)
						std::cout << (size_t)data.colptr[j * (data.rank - 1) + k] << " ";
					std::cout << " : " << data.valptr[j] << std::endl;
				}
			}
		}
	};

	template <typename index_t, typename T> struct sparse_tensor<T, index_t, SPARSE_COO> {
		sparse_tensor_struct<T, index_t> data;

		using index_v = std::vector<index_t>;
		using index_p = index_t*;
		using const_index_p = const index_t*;

		template <typename S, typename U = S> requires std::convertible_to<U, S>
		std::vector<S> prepend_num(const std::vector<S>& l, U num = 0) const {
			std::vector<S> lp;
			lp.reserve(l.size() + 1);
			lp.push_back(static_cast<S>(num));
			lp.insert(lp.end(), l.begin(), l.end());
			return lp;
		}

		void clear() { data.clear(); }
		void init(const std::vector<size_t>& l, size_t aoc = 8) {
			data.init(prepend_num(l, (size_t)1), aoc);
		}

		// the empty state is a valid rank 0 tensor, so that nnz(), rank(), dims() and
		// check_sorted() stay well defined on a tensor returned by a failed call
		sparse_tensor() {
			data.rank = 1;
			data.dims = { 1 };
			data.rowptr = { 0, 0 };
		}
		~sparse_tensor() {}
		sparse_tensor(const std::vector<size_t>& l, size_t aoc = 8) : data(prepend_num(l, (size_t)1), aoc) {}
		sparse_tensor(std::initializer_list<size_t> dims, size_t aoc = 8)
			: sparse_tensor(std::vector<size_t>(dims), aoc) {}
		sparse_tensor(const sparse_tensor& l) : data(l.data) {}
		sparse_tensor(sparse_tensor&& l) noexcept : data(std::move(l.data)) {}
		sparse_tensor& operator=(const sparse_tensor& l) { data = l.data; return *this; }
		sparse_tensor& operator=(sparse_tensor&& l) noexcept { data = std::move(l.data); return *this; }

		// for the i-th column, return the indices
		index_p index(size_t i) { return data.colptr + i * rank(); }
		const_index_p index(size_t i) const { return data.colptr + i * rank(); }
		T& val(size_t i) { return data.valptr[i]; }
		const T& val(size_t i) const { return data.valptr[i]; }

		index_v index_vector(size_t i) const {
			index_v result(rank());
			for (size_t j = 0; j < rank(); j++)
				result[j] = index(i)[j];
			return result;
		}

		inline size_t alloc() const { return data.alloc; }
		inline size_t nnz() const { return data.rowptr[1]; }
		inline size_t rank() const { return data.rank - 1; }
		inline std::vector<size_t> dims() const {
			std::vector<size_t> result(data.dims.begin() + 1, data.dims.end());
			return result;
		}
		inline size_t dim(size_t i) const { return data.dims[i + 1]; }
		inline bool check_sorted() const { return data.check_sorted(); }
		inline void zero() { data.zero(); }
		inline void reserve(size_t size) { data.reserve(size); }
		inline void shrink_to_fit() { data.shrink_to_fit(); }
		inline void resize(size_t new_nnz) {
			if (new_nnz > alloc())
				reserve(new_nnz);
			data.rowptr[1] = new_nnz;
		}

		// we assume that the tensor is sorted
		inline std::vector<size_t> rowptr() const {
			std::vector<size_t> result(dim(0) + 1);
			result[0] = 0;
			for (size_t i = 0; i < nnz(); i++) {
				result[index(i)[0] + 1]++;
			}
			for (size_t i = 0; i < dim(0); i++)
				result[i + 1] += result[i];
			return result;
		}

		// change the dimensions of the tensor
		// it is dangerous, only for internal use
		inline void change_dims(const std::vector<size_t>& new_dims) {
			data.change_dims(prepend_num(new_dims, (size_t)1));
		}

		inline void flatten(const std::vector<std::vector<size_t>>& pos) {
			auto r = rank();
			auto nr = pos.size();
			std::vector<index_t> newindex(nr);
			std::vector<size_t> new_dims(nr);
			auto old_dim = dims();
			auto init_ptr = data.colptr;

			// first compute new dimensions
			for (size_t i = 0; i < nr; i++) {
				new_dims[i] = 1;
				for (auto j : pos[i])
					new_dims[i] *= old_dim[j];
			}
			new_dims = prepend_num(new_dims, (size_t)1);

			for (size_t i = 0; i < nnz(); i++) {
				auto ptr = index(i);
				for (size_t j = 0; j < nr; j++) {
					newindex[j] = 0;
					for (auto k : pos[j])
						newindex[j] = newindex[j] * old_dim[k] + ptr[k];
				}
				for (size_t j = 0; j < nr; j++)
					init_ptr[i * nr + j] = newindex[j];
			}
			// Keep room for the spare entries so push_back can still use the full capacity.
			if (data.alloc != 0)
				data.colptr = s_realloc(data.colptr, nr * data.alloc);

			// change the dimensions
			data.dims = new_dims;
			data.rank = nr + 1;
		}

		// The mixed radix conversion of reshape(): the flat index of an entry under old_dims, split
		// again by new_dims. Acc is uint64_t whenever the product of the dimensions fits in 64 bits
		// -- every shape that is not astronomically large -- and int_t (a big integer) otherwise,
		// so the arithmetic is only as wide as it has to be. One implementation, two widths.
		template <typename Acc>
		void reshape_impl(const std::vector<size_t>& old_dims, const std::vector<size_t>& new_dims, index_t* newcolptr) const {
			const auto r = rank();
			const auto m = new_dims.size();
			for (size_t i = 0; i < nnz(); i++) {
				auto ptr = index(i);
				Acc flat = 0;
				for (size_t j = 0; j < r; j++)
					flat = flat * old_dims[j] + ptr[j];
				for (size_t j = m; j > 0; j--) {
					const Acc tmp = flat % new_dims[j - 1];
					flat /= new_dims[j - 1];
					if constexpr (std::is_same_v<Acc, int_t>)
						newcolptr[i * m + j - 1] = (index_t)(tmp.to_si());
					else
						newcolptr[i * m + j - 1] = (index_t)(tmp);
				}
			}
		}

		// reshape, for example {2,100} to {2,5,20}
		inline void reshape(const std::vector<size_t>& new_dims) {
			auto old_dims = dims();
			if (new_dims == old_dims)
				return; // the identity: the coordinates already are the ones of new_dims

			// same invariant as in flatten: alloc * new_dims.size() entries, not nnz * ...
			index_t* newcolptr = (data.alloc == 0) ? nullptr : s_malloc<index_t>(data.alloc * new_dims.size());

			// the flat index is bounded by the product of the dimensions, so a shape whose product
			// leaves 64 bits is the only one that needs the big integer path
			uint64_t prod = 1;
			bool fits_u64 = true;
			for (const auto d : old_dims) {
				if (d != 0 && prod > std::numeric_limits<uint64_t>::max() / d) {
					fits_u64 = false;
					break;
				}
				prod *= d;
			}

			if (fits_u64)
				reshape_impl<uint64_t>(old_dims, new_dims, newcolptr);
			else
				reshape_impl<int_t>(old_dims, new_dims, newcolptr);

			s_free(data.colptr);
			data.colptr = newcolptr;
			data.dims = prepend_num(new_dims, (size_t)1);
			data.rank = new_dims.size() + 1;
		}

		// val must not refer into this tensor's own valptr (see insert_at)
		inline void insert(const index_v& l, const T& val, bool mode = true) { data.insert(prepend_num(l), val, mode); }
		inline void insert_add(const index_v& l, const T& val) { data.insert_add(prepend_num(l), val); }
		// l and new_val must not refer into this tensor's own buffers: they are read after reserve() may
		// have moved them (the same rule as inserting a vector's own element)
		void push_back(const_index_p l, const T& new_val) {
			assert(!in_span(l, data.colptr, data.alloc * (data.rank - 1)));
			assert(!in_span(&new_val, data.valptr, data.alloc));
			auto n_nnz = nnz();
			if (n_nnz + 1 > data.alloc)
				reserve((data.alloc + 1) * 2);
			s_copy(index(n_nnz), l, rank());
			val(n_nnz) = new_val;
			data.rowptr[1]++; // increase the nnz
		}
		void push_back(const index_v& l, const T& new_val) { push_back(l.data(), new_val); }
		// In particular, {0} denotes the first entry of a vector, not a null pointer.
		void push_back(std::initializer_list<index_t> l, const T& new_val) {
			if (l.size() != rank()) {
				report_error("sparse_tensor.push_back: expected one index per axis");
				return;
			}
			push_back(l.begin(), new_val);
		}
		void pop_back() { if (data.rowptr[1] != 0) data.rowptr[1]--; }
		inline void canonicalize() { data.canonicalize(); }
		inline void sort_indices(thread_pool* pool = nullptr) { data.sort_indices(pool); }
		inline sparse_tensor transpose(const std::vector<size_t>& perm, thread_pool* pool = nullptr, const bool sort_ind = true) const {
			std::vector<size_t> perm_new(perm);
			for (auto& a : perm_new) { a++; }
			perm_new = prepend_num(perm_new, (size_t)0);
			sparse_tensor B;
			B.data = data.transpose(perm_new, pool, sort_ind);
			return B;
		}

		// take a span of elements
		// sparse_tensor.take(levelspec, {start, end}) returns a sparse_tensor whose elements have the levelspec-th index in range [start, end)
		// elements in the resulting sparse_tensor have their levelspec-th indices reindexed in [0, end - start)
		sparse_tensor take(const size_t levelspec, const std::pair<size_t, size_t>& span, thread_pool* pool = nullptr) const {
			sparse_tensor B;
			B.data = data.take(levelspec + 1, span, pool);
			return B;
		}

		// extract a (rank-1) tensor by fixing the levelspec-th index
		sparse_tensor extract(const size_t levelspec, const size_t index, thread_pool* pool = nullptr) const {
			sparse_tensor B;
			B.data = data.extract(levelspec + 1, index, pool);
			return B;
		}

		/* extract certain part from tensor, similar to Part in Mathematica
		   part specification for each level:
		   - `index_t`: extract that index
		   - `std::vector<std::pair<index_t, index_t>>`: take the union of spans `[first, second)`
		   Note: the result must be itself a sparse_tensor, i.e., has rank >= 2.
		*/
		sparse_tensor part(const std::vector<std::variant<index_t, std::pair<index_t, index_t>>>& partspec, thread_pool* pool = nullptr) const {
			std::vector<std::variant<index_t, std::pair<index_t, index_t>>> newpartspec;
			newpartspec.push_back(std::pair{0, 1}); // for the first dimension
			newpartspec.insert(newpartspec.end(), partspec.begin(), partspec.end());
			sparse_tensor B;
			B.data = data.part(newpartspec, pool);
			return B;
		}

		sparse_mat<T, index_t> to_sparse_mat(thread_pool* pool = nullptr, const bool sort_ind = true) const & {
			if (rank() != 2) {
				report_error("sparse_tensor.to_sparse_mat: rank must be 2");
				return sparse_mat<T, index_t>();
			}
			// sorting cannot be done in place on a const tensor: sort a copy and convert that
			if (sort_ind && !check_sorted()) {
				sparse_tensor sorted(*this);
				sorted.sort_indices(pool);
				return sorted.to_sparse_mat(pool, false);
			}
			auto r = dim(0);
			auto c = dim(1);
			auto rptr = rowptr();

			sparse_mat<T, index_t> mat(r, c);
			// one row body, run by the pool or in a plain loop
			auto copy_row = [&](const size_t i) {
				const size_t nz = rptr[i + 1] - rptr[i];
				mat[i].reserve(nz);
				mat[i].resize(nz);
				if (nz == 0)
					return;
				std::copy(data.valptr + rptr[i], data.valptr + rptr[i + 1], mat[i].entries);
				// skip the first index, which is the row index
				auto ptr = index(rptr[i]) + 1;
				for (size_t j = 0; j < nz; j++)
					mat[i].indices[j] = ptr[2 * j];
				};
			if (pool == nullptr) {
				for (size_t i = 0; i < r; i++)
					copy_row(i);
			}
			else {
				pool->detach_loop(0, r, copy_row);
				pool->wait();
			}
			return mat;
		}

		// true when the entries already are in the order that gen_perm_by() would put them in, i.e.
		// when the permutation it returns is the identity: a caller that only walks the entries in that
		// order can ask this and skip building the permutation (one size_t per entry) altogether
		bool is_ordered_by(const std::vector<size_t>* order = nullptr) const {
			// a positions list of the wrong size is ignored by gen_perm, which orders by the natural
			// order instead, so it is ignored here as well
			if (order != nullptr && order->size() != rank())
				order = nullptr;
			const auto r = rank();
			const auto nz = nnz();
			if (order == nullptr) {
				for (size_t i = 1; i < nz; i++)
					if (!(lexico_compare(index(i - 1), index(i), r) <= 0))
						return false;
			}
			else {
				for (size_t i = 1; i < nz; i++)
					if (!(lexico_compare(index(i - 1), index(i), *order) <= 0))
						return false;
			}
			return true;
		}

		// the same conversion for a tensor that is about to be discarded: the values are moved out of
		// it, and it is left empty
		sparse_mat<T, index_t> to_sparse_mat(thread_pool* pool = nullptr, const bool sort_ind = true) && {
			if (rank() != 2) {
				report_error("sparse_tensor.to_sparse_mat: rank must be 2");
				return sparse_mat<T, index_t>();
			}

			sparse_mat<T, index_t> mat(dim(0), dim(1));
			std::vector<size_t> rownnz(dim(0) + 1, 0);
			bool rows_sorted = true;
			for (size_t i = 0; i < nnz(); i++) {
				rownnz[index(i)[0] + 1]++;
				if (i != 0 && index(i - 1)[0] > index(i)[0])
					rows_sorted = false;
			}

			if (pool != nullptr && rows_sorted) {
				// turn row nnz into offset
				for (size_t i = 0; i < mat.nrow; i++)
					rownnz[i + 1] += rownnz[i];
				pool->detach_loop(0, mat.nrow, [&](size_t i) {
					auto nz = rownnz[i + 1] - rownnz[i];
					if (nz == 0)
						return;
					mat[i].reserve(nz);
					mat[i].resize(nz);
					for (size_t j = 0; j < nz; j++)
						mat[i].indices[j] = index(rownnz[i] + j)[1];
					std::move(data.valptr + rownnz[i], data.valptr + rownnz[i + 1], mat[i].entries);
					});
				pool->wait();
			}
			else {
				for (size_t i = 0; i < mat.nrow; i++)
					mat[i].reserve(rownnz[i + 1]);
				for (size_t i = 0; i < nnz(); i++) {
					auto ptr = index(i);
					mat[ptr[0]].push_back(ptr[1], std::move(val(i)));
				}
			}
			clear();

			if (sort_ind) {
				if (pool == nullptr) {
					for (size_t i = 0; i < mat.nrow; i++)
						mat[i].sort_indices();
				}
				else {
					pool->detach_loop(0, mat.nrow, [&](size_t i) { mat[i].sort_indices(); });
					pool->wait();
				}
			}
			return mat;
		}

		// the permutation that orders the entries by the labels at the positions listed in order, or by
		// all the labels in the natural order when order is nullptr
		// the entries are usually already in that order, because the callers hand in tensors that were
		// built sorted or returned by an operation that sorts: verifying it costs one cheap pass, so
		// the identity permutation is returned as soon as the check succeeds
		std::vector<size_t> gen_perm_by(const std::vector<size_t>* order, thread_pool* pool) const {
			const auto r = rank();
			const auto nz = nnz();
			// the counting passes below keep one bucket per label, so only the orderings whose
			// dimensions add up to a manageable number of buckets are counted

			std::vector<size_t> perm = perm_init(nz);
			if (is_ordered_by(order))
				return perm;

			// the ordering can also be obtained by counting the labels one position at a time: a
			// label is smaller than the dimension of its position, so each counting pass only
			// needs a bucket per label, which is much cheaper than comparing tuples when the
			// dimensions are small; the positions are counted from the last to the first, so that
			// the first one decides the order, and one pass is stable, so the passes compose
			const size_t len = order == nullptr ? r : order->size();
			size_t buckets = 0;
			bool countable = len > 0 && len <= r;
			for (size_t l = 0; l < len && countable; l++) {
				const size_t d = dim(order == nullptr ? l : (*order)[l]);
				countable = d > 0 && d <= counting_max_buckets - buckets;
				buckets += d;
			}

			// the ordering by comparisons, which is what the counting passes fall back on when they
			// cannot be used or when they meet an entry that steps outside its dimensions
			auto by_comparison = [&]() {
				auto less = [&](size_t a, size_t b) {
					return order == nullptr ? lexico_compare(index(a), index(b), r) < 0
						: lexico_compare(index(a), index(b), *order) < 0;
					};
				parallel_sort(perm.begin(), perm.end(), less, pool);
				};

			if (countable) {
				std::vector<index_t> label(nz);
				std::vector<size_t> next(nz);
				std::vector<size_t> count;
				for (size_t l = len; l-- > 0;) {
					const size_t pos = order == nullptr ? l : (*order)[l];
					const size_t d = dim(pos);

					count.assign(d, 0);
					// the labels are read through the permutation, which walks the index array at
					// random; the pass stays serial: it is one read per entry, and the counting pass
					// below it is serial anyway, so a dispatch would cost more than the pass
					for (size_t i = 0; i < nz; i++)
						label[i] = index(perm[i])[pos];

					for (size_t i = 0; i < nz; i++) {
						const auto value = label[i];
						if (value < 0 || static_cast<size_t>(value) >= d) {
							by_comparison();
							return perm;
						}
						count[value]++;
					}

					size_t start = 0;
					for (size_t b = 0; b < d; b++) {
						const size_t c = count[b];
						count[b] = start;
						start += c;
					}
					for (size_t i = 0; i < nz; i++)
						next[count[label[i]]++] = perm[i];
					perm.swap(next);
				}
				return perm;
			}

			by_comparison();
			return perm;
		}

		std::vector<size_t> gen_perm(thread_pool* pool = nullptr) const { return gen_perm_by(nullptr, pool); }

		std::vector<size_t> gen_perm(const std::vector<size_t>& index_perm, thread_pool* pool = nullptr) const {
			// index_perm is a permutation of the positions of the index vector, so it must have
			// exactly rank() entries; the caller is expected to check this, we only degrade to the
			// natural order here instead of handing back a perm of the wrong size
			if (index_perm.size() != rank()) {
				report_error("gen_perm: index_perm size is not equal to rank");
				return gen_perm(pool);
			}

			return gen_perm_by(&index_perm, pool);
		}

		void transpose_replace(const std::vector<size_t>& perm, thread_pool* pool = nullptr, const bool sort_ind = true) {
			// perm[i] is the old position of the new i-th index, so perm has to be a permutation of
			// [0, rank()); anything else would read out of bounds below
			std::vector<bool> used(rank(), false);
			bool valid = perm.size() == rank();
			for (size_t i = 0; valid && i < perm.size(); i++) {
				if (perm[i] >= rank() || used[perm[i]])
					valid = false;
				else
					used[perm[i]] = true;
			}
			if (!valid) {
				report_error("transpose_replace: perm must be a permutation of the indices");
				return;
			}

			std::vector<size_t> new_dims(rank() + 1);
			new_dims[0] = data.dims[0];

			for (size_t i = 0; i < rank(); i++)
				new_dims[i + 1] = data.dims[perm[i] + 1];
			data.dims = new_dims;

			auto method = [&](size_t ss, size_t ee) {
				std::vector<size_t> index_new(rank());
				for (size_t i = ss; i < ee; i++) {
					auto ptr = index(i);
					for (size_t j = 0; j < rank(); j++)
						index_new[j] = ptr[perm[j]];
					std::copy(index_new.begin(), index_new.end(), ptr);
				}
				};

			if (pool == nullptr)
				method(0, nnz());
			else {
				pool->detach_blocks(0, nnz(), method);
				pool->wait();
			}
			if (sort_ind)
				sort_indices(pool);
		}

		sparse_tensor<T, index_t, SPARSE_COO> chop(size_t pos, size_t aa) const {
			std::vector<size_t> dims_new = dims();
			dims_new.erase(dims_new.begin() + pos);
			sparse_tensor<T, index_t, SPARSE_COO> result(dims_new);
			index_v index_new;
			index_new.reserve(rank() - 1);
			for (size_t i = 0; i < nnz(); i++) {
				if (index(i)[pos] != aa)
					continue;
				for (size_t j = 0; j < rank(); j++) {
					if (j != pos)
						index_new.push_back(index(i)[j]);
				}
				result.push_back(index_new, val(i));
				index_new.clear();
			}
			return result;
		}

		sparse_tensor& operator=(const sparse_tensor<T, index_t, SPARSE_CSR>& l) {
			if (alloc() == 0) {
				init(l.dims(), l.nnz());
			}
			else {
				change_dims(l.dims());
				reserve(l.nnz());
			}
			resize(l.nnz());

			auto r = rank();
			auto n_row = dim(0);

			// first copy the data
			s_copy(data.valptr, l.data.valptr, l.nnz());

			// then deal with the indices
			for (size_t i = 0; i < n_row; i++) {
				for (size_t j = l.data.rowptr[i]; j < l.data.rowptr[i + 1]; j++) {
					auto tmp_index = index(j);
					tmp_index[0] = i;
					for (size_t k = 0; k < r - 1; k++)
						tmp_index[k + 1] = l.data.colptr[j * (r - 1) + k];
				}
			}

			return *this;
		}

		sparse_tensor(const sparse_tensor<T, index_t, SPARSE_CSR>& l) { *this = l; }

		// The stolen data is in the CSR layout; turn it into the COO one: the row index goes in
		// front of every entry, rowptr becomes {0, nnz} (which frees the CSR row pointer array),
		// and dims gets the artificial leading 1. The stride is widened in place, backwards, so
		// that no second tensor-sized index buffer is needed (the source of an entry can only be
		// overlapped by that entry's own row slot, which is written last).
		void csr_to_coo_layout() noexcept {
			auto r = data.rank;
			auto n_row = data.dims[0];

			if (data.alloc == 0) {
				s_free(data.colptr); // no capacity: nothing to widen, only the buffer to drop
				data.colptr = nullptr;
			}
			else {
				data.colptr = s_realloc<index_t>(data.colptr, data.alloc * r);
			}
			auto colptr = data.colptr;
			for (size_t i = n_row; i-- > 0;) {
				for (size_t j = data.rowptr[i + 1]; j-- > data.rowptr[i];) {
					auto oldptr = colptr + j * (r - 1);
					auto newptr = colptr + j * r;
					for (size_t k = r - 1; k-- > 0;)
						newptr[k + 1] = oldptr[k];
					newptr[0] = i;
				}
			}

			data.rowptr = { 0, data.rowptr.back() };
			data.dims = prepend_num(data.dims, (size_t)1);
			data.rank++;
		}

		sparse_tensor& operator=(sparse_tensor<T, index_t, SPARSE_CSR>&& l) noexcept {
			data = std::move(l.data);
			csr_to_coo_layout();

			return *this;
		}

		sparse_tensor(sparse_tensor<T, index_t, SPARSE_CSR>&& l) noexcept {
			data = std::move(l.data);
			csr_to_coo_layout();
		}

		sparse_tensor(const sparse_mat<T, index_t>& mat, thread_pool* pool = nullptr) {
			*this = sparse_tensor<T, index_t, SPARSE_CSR>(mat, pool);
		}

		sparse_tensor& operator=(const sparse_mat<T, index_t>& mat) {
			*this = sparse_tensor<T, index_t, SPARSE_CSR>(mat);
			return *this;
		}

		sparse_tensor(sparse_mat<T, index_t>&& mat, thread_pool* pool = nullptr) {
			*this = sparse_tensor<T, index_t, SPARSE_CSR>(std::move(mat), pool);
		}

		sparse_tensor& operator=(sparse_mat<T, index_t>&& mat) {
			*this = sparse_tensor<T, index_t, SPARSE_CSR>(std::move(mat));
			return *this;
		}

		void print_test() const {
			for (size_t j = 0; j < data.rowptr[1]; j++) {
				for (size_t k = 0; k < data.rank - 1; k++)
					std::cout << (size_t)(data.colptr[j * (data.rank - 1) + k]) << " ";
				std::cout << " : " << data.valptr[j] << std::endl;
			}
		}
	};

}

#endif
