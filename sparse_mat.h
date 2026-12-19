/*
	Copyright (C) 2024-2026 Zhenjie Li (Li, Zhenjie)

	This file is part of SparseRREF. The SparseRREF is free software:
	you can redistribute it and/or modify it under the terms of the MIT
	License.
*/


#ifndef SPARSE_MAT_H
#define SPARSE_MAT_H

#include "sparse_vec.h"

namespace SparseRREF {

	// first look for rows with only one nonzero value and eliminate them
	// we assume that mat is canonical, i.e. each index is sorted
	// and the result is also canonical
	// donelist accumulates pivots across rounds. Previously eliminated columns
	// cannot reappear in collist, which only tracks this round's columns.
	template <typename T, typename index_t>
	size_t eliminate_row_with_one_nnz(sparse_mat_subview<T, index_t> mat, std::vector<index_t>& donelist,
		rref_option_t opt) {
		auto localcounter = 0;
		bit_array collist(mat.ncol());
		for (size_t a = 0; a < mat.nrow(); a++) {
			size_t i = mat(a);
			if (donelist[i] != index_sval<index_t>())
				continue;
			const auto& row = mat[a];
			if (row.nnz() == 1) {
				const auto col = row(0);
				// a column of negative weight is never a pivot column;
				// using it here and discarding the pivot afterwards left a row that the
				// rational reconstruction could not agree on across primes
				if (opt->col_weight(col) < 0)
					continue;
				if (!collist[col]) {
					localcounter++;
					donelist[i] = col;
					collist.insert(col);
				}
			}
		}

		if (localcounter == 0)
			return localcounter;

		opt->pool.detach_loop(0, mat.nrow(), [&](size_t i) {
			bool is_changed = false;
			auto row = mat(i);
			for (auto [col, val] : mat[i]) {
				if (collist[col]) {
					if (donelist[row] == col)
						val = 1;
					else {
						val = 0;
						is_changed = true;
					}
				}
			}
			if (is_changed) {
				mat[i].canonicalize();
			}
			});

		opt->pool.wait();

		return localcounter;
	}

	template <typename index_t>
	size_t eliminate_row_with_one_nnz(sparse_mat_subview<bool, index_t> mat, std::vector<index_t>& donelist,
		rref_option_t opt) {
		auto localcounter = 0;
		bit_array collist(mat.ncol());
		for (size_t a = 0; a < mat.nrow(); a++) {
			size_t i = mat(a);
			if (donelist[i] != index_sval<index_t>())
				continue;
			const auto& row = mat[a];
			if (row.nnz() == 1) {
				const auto col = row(0);
				// a column of negative weight is never a pivot column;
				// using it here and discarding the pivot afterwards left a row that the
				// rational reconstruction could not agree on across primes
				if (opt->col_weight(col) < 0)
					continue;
				if (!collist[col]) {
					localcounter++;
					donelist[i] = col;
					collist.insert(col);
				}
			}
		}

		if (localcounter == 0)
			return localcounter;

		constexpr index_t sv = index_sval<index_t>();

		opt->pool.detach_loop(0, mat.nrow(), [&](size_t i) {
			auto row = mat(i);
			bool is_changed = false;
			for (size_t j = 0; j < mat[i].nnz(); j++) {
				const auto col = mat[i](j);
				if (collist[col] && donelist[row] != col) {
					mat[i](j) = sv; // mark as deleted
					is_changed = true;
				}
			}
			if (is_changed) {
				size_t new_nnz = 0;
				for (size_t j = 0; j < mat[i].nnz(); j++) {
					if (mat[i](j) != sv) {
						if (new_nnz != j)
							mat[i](new_nnz) = mat[i](j);
						new_nnz++;
					}
				}
				mat[i].resize(new_nnz);
			}
			});

		opt->pool.wait();

		return localcounter;
	}

	template <typename T, typename index_t>
	size_t eliminate_row_with_one_nnz(sparse_mat<T, index_t>& mat, std::vector<index_t>& donelist,
		rref_option_t opt) {
		return eliminate_row_with_one_nnz(sparse_mat_subview<T, index_t>(mat), donelist, opt);
	}

	template <typename T, typename index_t>
	size_t eliminate_row_with_one_nnz_rec(sparse_mat_subview<T, index_t> mat, std::vector<index_t>& donelist,
		rref_option_t opt, int max_depth = 1024) {
		int depth = 0;
		size_t localcounter = 0;
		size_t count = 0;
		bool verbose = opt->verbose;

		size_t ndir = mat.ncol();

		int bitlen_nnz = verbose ? num_digits(mat.nnz()) + 1 : 0;
		int bitlen_ndir = num_digits(ndir);

		// if the number of newly eliminated rows is less than 
		// 0.1% of the total number of eliminated rows, we stop
		do {
			localcounter = eliminate_row_with_one_nnz(mat, donelist, opt);
			count += localcounter;
			if (verbose) {
				const auto oldnnz = mat.nnz();
				progress(opt, "Col")
					.add("%*zu/%zu", bitlen_ndir, count, ndir)
					.add("  rank: %*zu", bitlen_ndir, count)
					.add("  nnz: %*zu", bitlen_nnz, oldnnz)
					.add("  density: %10.5g%%", density_percent(oldnnz, mat.nrow(), mat.ncol()));
			}
			depth++;
			if (opt->abort)
				return count;

		} while (localcounter > 0 && depth < max_depth && localcounter * 1000 > count);
		return count;
	}

	template <typename T, typename index_t>
	size_t eliminate_row_with_one_nnz_rec(sparse_mat<T, index_t>& mat, std::vector<index_t>& donelist,
		rref_option_t opt, int max_depth = 1024) {
		return eliminate_row_with_one_nnz_rec(sparse_mat_subview<T, index_t>(mat), donelist, opt, max_depth);
	}

	// Right search (RW). Keep the greedy column set, then choose a representative
	// for each column by counting the work along paths through this batch.
	template <typename T, typename index_t>
	std::vector<pivot_t<index_t>> pivots_search_right(const sparse_mat<T, index_t>& mat,
		const std::vector<size_t>& leftrows,
		const std::function<int64_t(int64_t)>& col_weight = std::identity{}) {

		std::vector<pivot_t<index_t>> pivots;
		if (leftrows.empty())
			return pivots;

		// Group all candidates by their first eligible column, including rows
		// blocked during the greedy scan. Links are positions in leftrows.
		std::vector<uint64_t> head_or_work(mat.ncol, SIZE_MAX);
		std::vector<size_t> next(leftrows.size());
		{
			bit_array chosen(mat.ncol);
			const bool natural = col_weight.target<std::identity>() != nullptr;
			std::vector<int64_t> weight;
			if (!natural) {
				weight.resize(mat.ncol);
				for (size_t c = 0; c < mat.ncol; ++c)
					weight[c] = col_weight(c);
			}
			auto priority = [&](size_t c) { return std::pair{ weight[c], c }; };
			for (size_t i = 0; i < leftrows.size(); ++i) {
				const auto& row = mat[leftrows[i]];
				if (row.nnz() == 0)
					continue;
				size_t lead = SIZE_MAX;
				bool blocked = false;
				if (natural) {
					// Canonical rows are already in column order.
					lead = row(0);
					blocked = std::ranges::any_of(row.index_span(), [&](auto c) { return chosen.test(c); });
				}
				else {
					for (auto c : row.index_span()) {
						if (weight[c] < 0)
							continue;
						if (lead == SIZE_MAX || priority(c) < priority(lead))
							lead = c;
						blocked |= chosen.test(c);
					}
					if (lead == SIZE_MAX)
						continue;
				}
				next[i] = head_or_work[lead];
				head_or_work[lead] = i;
				if (!blocked)
					chosen.insert(lead);
			}

			pivots.reserve(chosen.nnz());
			for (size_t c = 0; c < mat.ncol; ++c) {
				if (chosen.test(c))
					pivots.push_back({ 0, index_t(c) });
				else
					head_or_work[c] = 0;
			}
			if (!natural)
				std::ranges::sort(pivots, std::less{}, [&](auto p) { return priority(p.c); });
		}

		// Each row can only depend on later pivots. In reverse order their
		// list heads have already been replaced by costs. Non-pivots cost zero.
		for (auto& [r, c] : std::views::reverse(pivots)) {
			const size_t first = head_or_work[c];
			head_or_work[c] = 0;
			auto best = std::tuple{ UINT64_MAX, SIZE_MAX, SIZE_MAX };
			for (size_t i = first; i != SIZE_MAX; i = next[i]) {
				const auto row = leftrows[i];
				uint64_t cost = mat[row].nnz();
				for (auto j : mat[row].index_span()) {
					cost += std::min(head_or_work[j], UINT64_MAX - cost);
					if (cost > std::get<0>(best))
						break;
				}
				best = std::min(best, std::tuple{ cost, mat[row].nnz(), row });
			}
			head_or_work[c] = std::get<0>(best);
			r = index_t(std::get<2>(best));
		}
		return pivots;
	}

	// Count earlier pivot rows too, since they will participate in back substitution.
	struct mutual_pivot_column {
		int64_t weight = 0;
		size_t frozen_nnz = 0;
		size_t nnz = 0;
		size_t owner = SIZE_MAX;
	};

	// A worker only needs a count and the minimum (row length, row index) per column.
	template <typename index_t>
	struct mutual_column_summary {
		using count_t = std::conditional_t<(sizeof(index_t) <= 4), uint32_t, size_t>;
		count_t nnz = 0;
		std::pair<count_t, index_t> best{ std::numeric_limits<count_t>::max(), std::numeric_limits<index_t>::max() };
	};

	template <typename T, typename index_t>
	std::vector<pivot_t<index_t>> pivots_search_mutual(
		const sparse_mat<T, index_t>& mat, const std::vector<size_t>& leftrows,
		const std::vector<index_t>& leftcols, std::vector<mutual_pivot_column>& columns,
		std::vector<std::vector<mutual_column_summary<index_t>>>& partial, thread_pool& pool) {

		if (leftrows.empty() || leftcols.empty())
			return {};

		using count_t = typename mutual_column_summary<index_t>::count_t;
		pool.detach_blocks<size_t>(0, leftrows.size(), [&](size_t start, size_t end) {
			auto& local = partial[thread_id()];
			for (size_t i = start; i < end; ++i) {
				const auto r = leftrows[i];
				const auto& row = mat[r];
				const std::pair candidate{ count_t(row.nnz()), index_t(r) };
				for (auto c : row.index_span()) {
					auto& entry = local[c];
					++entry.nnz;
					entry.best = std::min(entry.best, candidate);
				}
			}
			}, pool.get_thread_count() * 4);
		pool.wait();

		// Finish all column counts before comparing the columns of any candidate row.
		pool.detach_blocks<size_t>(0, leftcols.size(), [&](size_t start, size_t end) {
			for (size_t i = start; i < end; ++i) {
				const auto c = leftcols[i];
				mutual_column_summary<index_t> active;
				for (auto& local : partial) {
					auto& entry = local[c];
					active.nnz += entry.nnz;
					active.best = std::min(active.best, entry.best);
					entry = {};
				}
				auto& col = columns[c];
				col.nnz = col.frozen_nnz + active.nnz;
				col.owner = col.weight >= 0 && active.nnz ? size_t(active.best.second) : SIZE_MAX;
			}
			});
		pool.wait();

		auto priority = [&](index_t c) {
			return std::tuple{ columns[c].nnz, columns[c].weight, c };
		};

		// A column nominates its shortest active row. Keep the pair only if
		// that row also prefers this column among all eligible columns.
		pool.detach_blocks<size_t>(0, leftcols.size(), [&](size_t start, size_t end) {
			for (size_t i = start; i < end; ++i) {
				const auto c = leftcols[i];
				auto& col = columns[c];
				const auto row = col.owner;
				if (row == SIZE_MAX)
					continue;
				const auto key = priority(c);
				auto preferred = [&](index_t j) {
					return columns[j].weight >= 0 && priority(j) < key;
				};
				if (std::ranges::any_of(mat[row].index_span(), preferred))
					col.owner = SIZE_MAX;
			}
			}, 64);
		pool.wait();

		std::vector<pivot_t<index_t>> pivots;
		for (auto c : leftcols)
			if (columns[c].owner != SIZE_MAX)
				pivots.push_back({ index_t(columns[c].owner), c });

		// Each pivot row is zero in all earlier pivot columns in this order.
		std::ranges::sort(pivots, std::less{}, [&](auto p) { return priority(p.c); });
		for (auto p : pivots)
			for (auto j : mat[p.r].index_span())
				++columns[j].frozen_nnz;
		return pivots;
	}

	// For a pivot column, the rows holding a nonzero in it. Only the pivot columns are built:
	// the pivot rows are counted into them over one static split, then written in the same
	// split. The counters are indexed by block, not by thread -- the pool may schedule the two
	// passes differently.
	template <typename index_t>
	struct pivot_transpose_t {
		std::vector<index_t> cols; // the pivot columns, increasing
		std::vector<index_t> data; // the rows holding cols[o], in cols order
		std::vector<size_t> ptr;   // ptr[o] .. ptr[o + 1] is the range of cols[o]

		// the rows holding column c, empty when c is not a pivot column
		std::span<const index_t> rows_of(const index_t c) const {
			const auto it = std::lower_bound(cols.begin(), cols.end(), c);
			if (it == cols.end() || *it != c)
				return {};
			const size_t o = (size_t)(it - cols.begin());
			return std::span<const index_t>(data.data() + ptr[o], ptr[o + 1] - ptr[o]);
		}
	};

	template <typename T, typename index_t>
	pivot_transpose_t<index_t> build_pivot_transpose(const sparse_mat<T, index_t>& mat,
		const std::vector<pivot_t<index_t>>& pivots, thread_pool& pool) {

		const size_t rank = pivots.size();
		pivot_transpose_t<index_t> res;
		res.ptr.assign(rank + 1, 0);
		if (rank == 0)
			return res;

		res.cols.resize(rank);
		for (size_t i = 0; i < rank; i++)
			res.cols[i] = pivots[i].c;
		std::sort(res.cols.begin(), res.cols.end());

		// Every entry looks its column up once, so which map pays depends on how many columns are
		// pivot columns. A bitmap plus a search over the pivot columns rejects the other entries
		// with one test, but when most columns are pivots nothing is rejected and the search is
		// paid for nearly every entry; a dense column -> ordinal table is one access, at ncol
		// entries per call (measured over 12.3M entries with 83% pivot columns: 22 ms against
		// 168 ms). The table is only taken when it is bounded by the pivot count.
		const bool dense_ord = rank * 64 >= mat.ncol;
		std::vector<index_t> ord;
		std::vector<uint64_t> bits;
		if (dense_ord) {
			ord.assign(mat.ncol, index_sval<index_t>());
			for (size_t o = 0; o < rank; o++)
				ord[(size_t)res.cols[o]] = (index_t)o;
		}
		else {
			bits.assign((mat.ncol >> 6) + 1, 0);
			for (auto c : res.cols)
				bits[(size_t)c >> 6] |= mask_table[(size_t)c & 63];
		}

		const entry_blocks_t blks(0, rank, pool.get_thread_count());
		const size_t nblk = blks.nblk;
		// counters per (block, pivot column), turned into cursors by the scan below
		std::vector<size_t> cursor(nblk * rank, 0);

		// both passes are written once and handed a monomorphic lookup, so the inner loop carries
		// no test on which map is in use
		auto count_block = [&](const auto& lookup, const size_t blk) {
			auto* my = cursor.data() + blk * rank;
			for (size_t i = blks.start(blk); i < blks.end(blk); i++)
				for (auto c : mat[pivots[i].r].index_span()) {
					const size_t o = lookup(c);
					if (o < rank)
						my[o]++;
				}
			};
		auto write_block = [&](const auto& lookup, const size_t blk) {
			for (size_t i = blks.start(blk); i < blks.end(blk); i++) {
				const auto r = pivots[i].r;
				for (auto c : mat[r].index_span()) {
					const size_t o = lookup(c);
					if (o < rank)
						res.data[cursor[blk * rank + o]++] = r;
				}
			}
			};
		auto prefix = [&]() {
			size_t nnz = 0;
			for (size_t o = 0; o < rank; o++) {
				res.ptr[o] = nnz;
				for (size_t blk = 0; blk < nblk; blk++) {
					const size_t n = cursor[blk * rank + o];
					cursor[blk * rank + o] = nnz;
					nnz += n;
				}
			}
			res.ptr[rank] = nnz;
			res.data.resize(nnz);
			};

		if (dense_ord) {
			auto lookup = [&](const index_t c) -> size_t {
				const auto o = ord[(size_t)c];
				return (o == index_sval<index_t>()) ? rank : (size_t)o;
				};
			pool.detach_sequence(0, nblk, [&](const size_t blk) { count_block(lookup, blk); });
			pool.wait();
			prefix();
			pool.detach_sequence(0, nblk, [&](const size_t blk) { write_block(lookup, blk); });
			pool.wait();
		}
		else {
			auto lookup = [&](const index_t c) -> size_t {
				if (!((bits[(size_t)c >> 6] >> ((size_t)c & 63)) & 1ull))
					return rank; // not a pivot column, never queried
				return (size_t)(std::lower_bound(res.cols.begin(), res.cols.end(), c) - res.cols.begin());
				};
			pool.detach_sequence(0, nblk, [&](const size_t blk) { count_block(lookup, blk); });
			pool.wait();
			prefix();
			pool.detach_sequence(0, nblk, [&](const size_t blk) { write_block(lookup, blk); });
			pool.wait();
		}

		return res;
	}

	// upper solver : ordering = -1
	// lower solver : ordering = 1
	// tranmat in this version is precomputed
	template <typename T, typename index_t>
	void triangular_solver(sparse_mat<T, index_t>& mat,
		const pivot_transpose_t<index_t>& tranmat,
		const std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, rref_option_t opt, int ordering) {
		bool verbose = opt->verbose;
		// a non-positive print_step would be an undefined modulo below; take it as
		// "print every row", which is what the other progress sites do
		size_t printstep = opt->print_step > 0 ? (size_t)opt->print_step : 1;
		auto& pool = opt->pool;

		bit_array rowlist(mat.nrow);
		for (auto [r, c] : pivots)
			rowlist.insert(r);

		size_t count = 0;
		bool printed = false;
		size_t nthreads = pool.get_thread_count();
		std::vector<index_t> thecol;
		// the reference time is kept across the whole loop, so that the reported
		// speed is the average over the rows handled since the last report
		auto start = SparseRREF::clocknow();
		for (size_t i = 0; i < pivots.size(); i++) {
			size_t index = i;
			if (ordering < 0)
				index = pivots.size() - 1 - i;
			if (opt->abort) {
				pool.purge();
				pool.wait();
				return;
			}
			auto [row, col] = pivots[index];
			thecol.clear();
			for (auto r : tranmat.rows_of(col)) {
				if (rowlist[r] && r != row)
					thecol.push_back(r);
			}

			// every row of thecol is reduced by the same pivot row and only reads
			// mat[row], so the updates are independent and may run in any order
			auto eliminate = [&](auto j) {
				const auto r = thecol[j];
				if constexpr (std::is_same_v<T, bool>) {
					sparse_vec_add(mat[r], mat[row], F);
				}
				else {
					sparse_vec_sub_mul(mat[r], mat[row], *mat.find(r, col), F);
				}
			};

			// Keep the word-size-field crossover. For multiprecision values, estimate
			// work using both the column length and pivot-row length. Updates read the
			// same pivot row and write distinct rows, so they can run independently.
			bool run_inline;
			size_t nblocks;
			if constexpr (std::is_arithmetic_v<T>) {
				run_inline = thecol.size() < 20 * nthreads;
				nblocks = thecol.size() / 10;
			}
			else {
				run_inline = nthreads == 1 || thecol.size() < 2
					// ceil(cutoff / column_length) avoids overflowing the work product.
					|| mat[row].nnz() < bignum_inline_work / thecol.size()
						+ (bignum_inline_work % thecol.size() != 0);
				const size_t n = thecol.size();
				// At least 64 blocks per worker when possible, then roughly ten rows
				// per block for tall columns. This form cannot overflow 64 * nthreads.
				const size_t balanced = nthreads > n / 64 ? n : size_t(64) * nthreads;
				nblocks = std::min(n, std::max(n / 10, balanced));
			}
			if (run_inline) {
				for (size_t j = 0; j < thecol.size(); j++)
					eliminate(j);
			}
			else {
				pool.detach_loop<index_t>(0, thecol.size(), eliminate, nblocks);
			}
			pool.wait();

			count++;
			if (verbose && (i % printstep == 0 || i == pivots.size() - 1) && thecol.size() > 1) {
				auto end = SparseRREF::clocknow();
				auto now_nnz = mat.nnz();
				progress(opt, "Row")
					.add("%zu/%zu", i + 1, pivots.size())
					.add("  row to eliminate: %zu", thecol.size() - 1)
					.add("  nnz: %zu", now_nnz)
					.add("  density: %g%%", density_percent(now_nnz, mat.nrow, mat.ncol))
					.add("  speed: %g row/s", rate_per_second((double)count, SparseRREF::usedtime(start, end)));
				start = end;
				count = 0;
				printed = true;
			}
		}
		if (printed)
			progress_end(opt);
	}
	
	// in this version, we compute the transpose inside
	template <typename T, typename index_t>
	void triangular_solver(sparse_mat<T, index_t>& mat,
		const std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, rref_option_t opt, int ordering) {

		auto& pool = opt->pool;

		if (opt->abort)
			return;

		const auto tranmat = build_pivot_transpose(mat, pivots, pool);
		triangular_solver(mat, tranmat, pivots, F, opt, ordering);
	}

	template <typename T, typename index_t>
	void triangular_solver(sparse_mat<T, index_t>& mat,
		std::vector<std::vector<pivot_t<index_t>>>& pivots,
		const field_t& F, rref_option_t opt, int ordering) {
		std::vector<pivot_t<index_t>> n_pivots;
		for (const auto& p : pivots)
			n_pivots.insert(n_pivots.end(), p.begin(), p.end());
		triangular_solver(mat, n_pivots, F, opt, ordering);
	}

	// dot_product
	template <typename T, typename index_t>
	sparse_vec<T, index_t> sparse_mat_dot_sparse_vec(
		const sparse_mat<T, index_t>& mat,
		const sparse_vec<T, index_t>& vec, const field_t& F) {

		sparse_vec<T, index_t> result;

		if (vec.nnz() == 0 || mat.nnz() == 0)
			return result;

		T tmp;
		for (size_t i = 0; i < mat.nrow; i++) {
			tmp = sparse_vec_dot(mat[i], vec, F);
			if (tmp != 0)
				result.push_back(i, tmp);
		}
		return result;
	}

	template <typename T, typename index_t>
	sparse_vec<T, index_t> sparse_mat_dot_dense_vec(
		const sparse_mat<T, index_t>& mat, const T* vec, const field_t& F) {

		sparse_vec<T, index_t> result;

		if (mat.nnz() == 0)
			return result;

		T tmp = 0;
		for (size_t i = 0; i < mat.nrow; i++) {
			tmp = sparse_vec_dot_dense_vec(mat[i], vec, F);
			if (tmp != 0)
				result.push_back(i, tmp);
		}
		return result;
	}

	// A = B * C
	template <typename T, typename index_t>
	sparse_mat<T, index_t> sparse_mat_mul(
		const sparse_mat<T, index_t>& B, const sparse_mat<T, index_t>& C,
		const field_t& F, thread_pool* pool = nullptr) {

		sparse_mat<T, index_t> A(B.nrow, C.ncol);
		// Rational arithmetic pays for the pool at less work, but constructing every
		// worker's dense scratch must also be justified by the estimated product count.
		const size_t products = B.nnz() * (C.nrow ? C.nnz() / C.nrow : 0);
		if (pool != nullptr) {
			if constexpr (std::is_arithmetic_v<T>) {
				if (products < mul_parallel_threshold * pool->get_thread_count())
					pool = nullptr;
			}
			else {
				const size_t workers = pool->get_thread_count();
				const size_t scratch_work = A.ncol / mul_bignum_scratch_ratio
					+ (A.ncol % mul_bignum_scratch_ratio != 0);
				const size_t per_thread = std::max(mul_parallel_threshold_bignum, scratch_work);
				// Division avoids overflow in per_thread * workers. One row cannot be shared.
				if (B.nrow < 2 || workers < 2 || products / workers < per_thread)
					pool = nullptr;
			}
		}

		auto nthreads = 1;
		if (pool)
			nthreads = pool->get_thread_count();

		dense_cache_t<T> cache_densed_mat(A.ncol * nthreads);
		std::vector<nonzero_cols> nonzero_c(nthreads, nonzero_cols(A.ncol));

		auto pp = F.get_prime();

		auto method = [&](size_t id, size_t i) {
			auto& therow = B[i];
			if (therow.nnz() == 0)
				return;
			if (therow.nnz() == 1) {
				A[i] = C[therow(0)];
				sparse_vec_rescale(A[i], therow[0], F);
				return;
			}
			auto cache_dense_vec = cache_densed_mat.data() + id * A.ncol;
			// the set is empty here: nonzero_and_clear emptied it at the end of the row above
			auto& nonzero_c_vec = nonzero_c[id];

			T scalar = therow[0];
			ulong e_pr;
			if constexpr (std::is_same_v<T, ulong>) {
				e_pr = n_mulmod_precomp_shoup(scalar, pp);
			}
			for (auto [ind, val] : C[therow(0)]) {
				nonzero_c_vec.insert(ind);
				if constexpr (std::is_same_v<T, ulong>) {
					cache_dense_vec[ind] = n_mulmod_shoup(scalar, val, e_pr, pp);
				}
				else if constexpr (std::is_same_v<T, rat_t>) {
					cache_dense_vec[ind] = scalar * val;
				}
			}

			for (size_t j = 1; j < therow.nnz(); j++) {
				scalar = therow[j];
				if constexpr (std::is_same_v<T, ulong>) {
					e_pr = n_mulmod_precomp_shoup(scalar, pp);
				}
				for (auto [ind, val] : C[therow(j)]) {
					if (!nonzero_c_vec.test(ind)) {
						nonzero_c_vec.insert(ind);
						cache_dense_vec[ind] = 0;
					}
					if constexpr (std::is_same_v<T, ulong>) {
						cache_dense_vec[ind] = _nmod_add(cache_dense_vec[ind],
							n_mulmod_shoup(scalar, val, e_pr, pp), F.mod);
					}
					else if constexpr (std::is_same_v<T, rat_t>) {
						cache_dense_vec[ind] += scalar * val;
					}
					if (cache_dense_vec[ind] == 0)
						nonzero_c_vec.erase(ind);
				}
			}

			const size_t nz = nonzero_c_vec.nnz();
			A[i].reserve(nz);
			A[i].resize(nz);
			nonzero_c_vec.nonzero_and_clear(A[i].indices, cache_dense_vec, A[i].entries);
			};

		if (pool) {
			// Keep fine balance on small products without enqueuing one task per row
			// on huge matrices. Each task still writes only independent output rows.
			size_t nblocks = (B.nrow < 20 * nthreads) ? 0 : B.nrow / 10;
			if constexpr (!std::is_arithmetic_v<T>) {
				const size_t balanced = size_t(nthreads) > B.nrow / 64 ? B.nrow : size_t(64) * nthreads;
				nblocks = std::min<size_t>(B.nrow, std::max<size_t>(B.nrow / 10, balanced));
			}
			pool->detach_loop(0, B.nrow, [&](size_t i) {
				method(SparseRREF::thread_id(), i);
				}, nblocks);
			pool->wait();
		}
		else {
			for (size_t i = 0; i < B.nrow; i++)
				method(0, i);
		}

		return A;
	}

	// a helper class to store the buffer for schur_complete
	// it is used to avoid frequent memory allocation and deallocation
	template <typename T, typename index_t>
	struct schur_helper_buffer {
		size_t nthreads = 0;
		size_t ncol = 0;
		std::vector<T> cache_densed_mat;
		std::vector<nonzero_cols> nonzero_cs;
		std::vector<std::vector<index_t>> add_lists;
		std::vector<std::vector<index_t>> remove_lists;

		schur_helper_buffer(size_t nthreads_, size_t ncol_) : nthreads(nthreads_), ncol(ncol_) {
			cache_densed_mat = std::vector<T>(nthreads * ncol);
			nonzero_cs = std::vector<nonzero_cols>(nthreads, nonzero_cols(ncol));
			add_lists = std::vector<std::vector<index_t>>(nthreads);
			remove_lists = std::vector<std::vector<index_t>>(nthreads);
		}

		~schur_helper_buffer() = default;
		schur_helper_buffer(const schur_helper_buffer&) = delete;
		schur_helper_buffer& operator=(const schur_helper_buffer&) = delete;
		schur_helper_buffer(schur_helper_buffer&&) = default;
		schur_helper_buffer& operator=(schur_helper_buffer&&) = default;
	};

	// define a helper struct to store temporary variables for single-threaded schur_complete
	// pointers are used to avoid copying large data structures
	// but do not manage the memory of the pointers directly, the caller should manage the memory of the pointers
	template <typename T, typename index_t>
	struct schur_helper {
		T* cache_densed_vec = nullptr;
		nonzero_cols* nonzero_c = nullptr;
		std::vector<index_t>* add_list = nullptr;
		std::vector<index_t>* remove_list = nullptr;

		schur_helper(schur_helper_buffer<T, index_t>& buffer, size_t thread_id) {
			cache_densed_vec = buffer.cache_densed_mat.data() + thread_id * buffer.ncol;
			nonzero_c = &buffer.nonzero_cs[thread_id];
			add_list = &buffer.add_lists[thread_id];
			remove_list = &buffer.remove_lists[thread_id];
		}
	};

	// The strategy of the Schur update below. The dense one asks the set of the columns present in the
	// row about every pivot column; the buffered one keeps a histogram of that set, so that an absent
	// pivot column is rejected with one read of a small array before the set is consulted. The dense
	// case uses an empty filter, so its loop compiles to exactly what it was before.
	struct no_pivot_filter {
		bool absent(const size_t) const { return false; }
		void add(const size_t) {}
		void remove(const size_t) {}
	};

	template <size_t buffer_bit>
	struct pivot_histogram {
		static constexpr size_t buffer_size = (size_t)1 << buffer_bit;
		std::array<size_t, buffer_size> buffer = { 0 };

		bool absent(const size_t c) const { return buffer[c % buffer_size] == 0; }
		void add(const size_t ind) { buffer[ind % buffer_size]++; }
		void remove(const size_t ind) { buffer[ind % buffer_size]--; }
	};

	// make sure nonzero_c and tmpvec are cleared before calling this function
	// after this function, nonzero_c and tmpvec are also cleared
	// the pivots must have distinct rows and distinct columns, none of them row k: a column given twice
	// would be inserted into and erased from the set twice, which desynchronises its count
	template <typename T, typename index_t, typename Filter = no_pivot_filter>
		requires (!std::is_same_v<T, bool>)
	void schur_complete(sparse_mat<T, index_t>& mat, size_t k,
		const std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, schur_helper<T, index_t>& helper) {

		if (mat[k].nnz() == 0)
			return;

		T* tmpvec = helper.cache_densed_vec;
		auto& nonzero_c = *helper.nonzero_c;
		auto& add_list = *helper.add_list;
		auto& remove_list = *helper.remove_list;

		Filter filter;
		for (auto [ind, val] : mat[k]) {
			nonzero_c.insert(ind);
			tmpvec[ind] = val;
			filter.add(ind);
		}

		ulong e_pr;
		auto pp = F.get_prime();
		for (auto [r, c] : pivots) {
			if (filter.absent(c) || !nonzero_c.test(c))
				continue;

			T entry = tmpvec[c];
			add_list.clear();
			remove_list.clear();

			if constexpr (std::is_same_v<T, ulong>) {
				e_pr = n_mulmod_precomp_shoup(entry, pp);
			}
			for (auto [ind, val] : mat[r]) {
				bool old_c = tmpvec[ind] == 0;
				if constexpr (std::is_same_v<T, ulong>) {
					tmpvec[ind] = _nmod_sub(tmpvec[ind],
						n_mulmod_shoup(entry, val, e_pr, pp), F.mod);
				}
				else if constexpr (std::is_same_v<T, rat_t>) {
					tmpvec[ind] -= entry * val;
				}
				else {
					tmpvec[ind] = scalar_sub(tmpvec[ind], scalar_mul(entry, val, F), F);
				}
				if (tmpvec[ind] == 0) {
					remove_list.push_back(ind);
				}
				else {
					if (old_c)
						add_list.push_back(ind);
				}
			}
			for (auto ind : add_list) {
				nonzero_c.insert(ind);
				filter.add(ind);
			}
			for (auto ind : remove_list) {
				nonzero_c.erase(ind);
				filter.remove(ind);
			}
		}

		auto nnz = nonzero_c.nnz();
		if (mat[k].alloc() < nnz) {
			mat[k].reserve(nnz, false);
		}
		mat[k].resize(nnz);
		nonzero_c.nonzero_and_clear(mat[k].indices, tmpvec, mat[k].entries);
	}

	// tempvec is of useless, only nonzero_c is used
	template <typename index_t>
	void schur_complete(sparse_mat<bool, index_t>& mat, size_t k,
		const std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, schur_helper<bool, index_t>& helper) {

		auto& nonzero_c = *helper.nonzero_c;

		auto nk = mat[k].nnz();
		if (nk == 0)
			return;

		for (size_t i = 0; i < nk; i++)
			nonzero_c.insert(mat[k](i));

		for (auto [r, c] : pivots) {
			if (!nonzero_c.test(c))
				continue;

			auto nr = mat[r].nnz();
			for (size_t i = 0; i < nr; i++)
				nonzero_c.xor_insert(mat[r](i));
		}

		auto nnz = nonzero_c.nnz();
		if (mat[k].alloc() < nnz) {
			mat[k].reserve(nnz, false);
		}
		mat[k].resize(nnz);
		nonzero_c.nonzero_and_clear(mat[k].indices);
	}

	// the buffered strategy: a histogram of the row rejects an absent pivot column with one array read
	template <typename T, typename index_t, size_t buffer_bit>
	void schur_complete_buffer(sparse_mat<T, index_t>& mat, size_t k,
		const std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, schur_helper<T, index_t>& helper) {

		if constexpr (std::is_same_v<T, bool>) {
			schur_complete(mat, k, pivots, F, helper); // a bool row has no values to update
		}
		else {
			schur_complete<T, index_t, pivot_histogram<buffer_bit>>(mat, k, pivots, F, helper);
		}
	}

	// The strategy for a matrix of this density: once a fair share of the pivot columns is present in a
	// row the set test is answered by the cache anyway, and below that the histogram of the buffered
	// strategy rejects most pivot columns without touching the set.
	template <typename T, typename index_t>
	auto schur_strategy(const double density) {
		using func_t = void (*)(sparse_mat<T, index_t>&, size_t, const std::vector<pivot_t<index_t>>&,
			const field_t&, schur_helper<T, index_t>&);
		if (100 * density > 0.01)
			return func_t(&schur_complete<T, index_t>);
		return func_t(&schur_complete_buffer<T, index_t, 10>);
	}

	// In forward pivot order the normalized rows are [U | C] with U unit upper
	// triangular. Solve U X = C from the leaves up, writing each changed row once.
	// The pivot column need not be the first column in the stored row.
	template <typename T, typename index_t>
	void triangular_solver_2(sparse_mat<T, index_t>& mat, std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, rref_option_t opt) {

		const size_t rank = pivots.size();
		if (rank == 0 || opt->abort)
			return;

		auto start = SparseRREF::clocknow();
		std::vector<size_t> slot(mat.ncol, SIZE_MAX);

		// A reverse scan gives each row one plus the maximum level it reads.
		// Level zero is already reduced. Mark only free columns used by these rows.
		std::vector<std::vector<size_t>> levels(1);
		size_t done = 0;
		size_t widest = 0;
		{
			std::vector<size_t> depth(rank);
			for (size_t i = rank; i-- > 0;) {
				if (opt->abort)
					return;
				const auto [r, c] = pivots[i];
				// A pivot already seen in a later row would invalidate the parallel schedule.
				if (slot[c] != SIZE_MAX) {
					report_error("triangular_solver_2: pivot order must be upper triangular");
					opt->abort = true; // Stop reconstruction before it uses unreduced rows.
					return;
				}
				slot[c] = i;
				size_t d = 0;
				for (auto col : mat[r].index_span()) {
					auto& j = slot[col];
					if (j == SIZE_MAX)
						j = rank;
					else if (j < rank && j != i)
						d = std::max(d, depth[j] + 1);
				}
				if (d == 0) {
					++done;
					continue;
				}
				depth[i] = d;
				if (d == levels.size())
					levels.emplace_back();
				levels[d].push_back(i);
				widest = std::max(widest, levels[d].size());
			}
		}
		if (done == rank)
			return;

		// Slots [0, rank) identify pivots. The rest index the dense accumulator
		// in original column order, so the output needs no sorting.
		std::vector<index_t> free_cols;
		for (size_t c = 0; c < mat.ncol; ++c) {
			if (slot[c] == rank) {
				slot[c] = rank + free_cols.size();
				free_cols.push_back(index_t(c));
			}
		}

		auto& pool = opt->pool;
		const size_t threads = widest < pool.get_thread_count() ? 1 : pool.get_thread_count();
		schur_helper_buffer<T, index_t> buffer(threads, free_cols.size());
		const auto prime = F.get_prime();
		constexpr bool binary = std::is_same_v<T, bool>;
		auto solve_row = [&](size_t i, size_t id) {
			const auto [r, c] = pivots[i];
			auto& row = mat[r];
			auto& nz = buffer.nonzero_cs[id];
			auto& values = buffer.cache_densed_mat;
			const size_t base = id * buffer.ncol;

			// Copy C_i, retaining the original U_ij in the input row until writeback.
			for (size_t k = 0; k < row.nnz(); ++k) {
				const auto j = slot[row(k)];
				if (j < rank)
					continue;
				nz.insert(j - rank);
				if constexpr (!binary)
					values[base + j - rank] = row[k];
			}

			for (size_t k = 0; k < row.nnz(); ++k) {
				const auto j = slot[row(k)];
				if (j >= rank || j == i)
					continue;
				const auto [src_row, src_col] = pivots[j];
				const auto& src = mat[src_row];
				if (src.nnz() == 1)
					continue;
				ulong precomp;
				if constexpr (std::is_same_v<T, ulong>)
					precomp = n_mulmod_precomp_shoup(row[k], prime);
				for (size_t t = 0; t < src.nnz(); ++t) {
					if (src(t) == src_col)
						continue;
					const auto q = slot[src(t)] - rank;
					if constexpr (binary)
						nz.xor_insert(q);
					else {
						auto& x = values[base + q];
						const bool was_zero = x == 0;
						if constexpr (std::is_same_v<T, ulong>)
							x = _nmod_sub(x, n_mulmod_shoup(row[k], src[t], precomp, prime), F.mod);
						else
							x -= row[k] * src[t];
						if (was_zero)
							nz.insert(q);
						else if (x == 0)
							nz.erase(q);
					}
				}
			}

			const size_t count = nz.nnz() + 1;
			if (row.alloc() < count) {
				if constexpr (binary)
					row.reserve(count);
				else
					row.reserve(count, false);
			}
			row.resize(count);
			// Leave a gap for the unit pivot, even if some free columns precede it.
			size_t pivot_pos = 0;
			nz.enumerate_and_clear([&](size_t pos, size_t q) {
				if (free_cols[q] < c)
					++pivot_pos;
				else
					++pos;
				row(pos) = free_cols[q];
				if constexpr (!binary) {
					row[pos] = std::move(values[base + q]);
					values[base + q] = 0;
				}
				});
			row(pivot_pos) = c;
			if constexpr (!binary)
				row[pivot_pos] = 1;
		};

		const size_t printstep = opt->print_step > 0 ? size_t(opt->print_step) : 1;
		size_t last = 0;
		size_t nnz = opt->verbose ? mat.nnz() : 0;
		for (size_t d = 1; d < levels.size() && !opt->abort; ++d) {
			const auto& jobs = levels[d];
			if (opt->verbose)
				for (auto i : jobs)
					nnz -= mat[pivots[i].r].nnz();

			// A barrier makes all solved rows read-only for the next level.
			if (threads == 1 || jobs.size() < threads) {
				for (auto i : jobs) {
					if (opt->abort)
						break;
					solve_row(i, 0);
				}
			}
			else {
				pool.detach_blocks<size_t>(0, jobs.size(), [&](size_t begin, size_t end) {
					const auto id = SparseRREF::thread_id();
					for (size_t k = begin; k < end && !opt->abort; ++k)
						solve_row(jobs[k], id);
					}, threads * 8);
				pool.wait();
			}

			if (!opt->verbose || opt->abort)
				continue;
			for (auto i : jobs)
				nnz += mat[pivots[i].r].nnz();
			done += jobs.size();
			if (done - last >= printstep || done == rank) {
				const auto now = SparseRREF::clocknow();
				progress(opt, "Row")
					.add("%*zu/%zu", num_digits(rank), done, rank)
					.add("  nnz: %zu", nnz)
					.add("  density: %8.6g%%", density_percent(nnz, mat.nrow, mat.ncol))
					.add("  speed: %6.6g row/s", rate_per_second(done - last, SparseRREF::usedtime(start, now)))
					.add("    ");
				last = done;
				start = now;
			}
		}
		if (last)
			progress_end(opt);
	}

	template <typename T, typename index_t>
	void triangular_solver_2(sparse_mat<T, index_t>& mat,
		const std::vector<std::vector<pivot_t<index_t>>>& pivots,
		const field_t& F, rref_option_t opt) {

		// The singleton preprocessing already eliminated all columns of batch zero.
		if (pivots.size() < 2 || opt->abort)
			return;
		std::vector<pivot_t<index_t>> n_pivots;
		for (size_t i = 1; i < pivots.size(); i++)
			n_pivots.insert(n_pivots.end(), pivots[i].begin(), pivots[i].end());

		triangular_solver_2(mat, n_pivots, F, opt);
	}

	// The caller can remove pivot rows while normalization runs, then waits
	// before reading the normalized rows. The batch stays alive until then.
	template <typename T, typename index_t>
	void normalize_pivots(sparse_mat<T, index_t>& mat, const std::vector<pivot_t<index_t>>& pivots,
		const field_t& F, thread_pool& pool) {
		pool.detach_loop(0, pivots.size(), [&](size_t i) {
			const auto [r, c] = pivots[i];
			const auto scalar = scalar_inv(*mat.find(r, c), F);
			sparse_vec_rescale(mat[r], scalar, F);
			mat[r].reserve(mat[r].nnz());
			});
	}

	// Keep the same fields and widths throughout a solve, including mid-batch updates.
	struct rref_progress {
		size_t last, nnz, alloc;
		int width = num_digits(nnz) + 1;
		decltype(clocknow()) start = clocknow();
	};

	template <typename T, typename index_t>
	void wait_for_rref_rows(rref_option_t opt, const std::atomic<size_t>& done,
		size_t rows, size_t rank, size_t batch, const sparse_mat<T, index_t>& mat,
		rref_progress& info, size_t total_rank = 0) {
		auto& pool = opt->pool;
		if (!opt->verbose) {
			pool.wait();
			return;
		}
		const size_t step = opt->print_step > 0 ? size_t(opt->print_step) : 1;
		const bool direct = total_rank != 0;
		const size_t total = direct ? total_rank : mat.ncol;
		const int digits = num_digits(total);
		auto report = [&](size_t current, bool complete) {
			if (current - info.last < step && current != total)
				return;
			// Only sample the matrix after the workers have finished writing rows.
			if (complete) {
				info.nnz = mat.nnz();
				info.alloc = mat.alloc();
			}
			info.width = std::max(info.width, num_digits(info.alloc));
			const auto now = clocknow();
			const double speed = rate_per_second(current - info.last, usedtime(info.start, now));
			auto line = progress(opt, direct ? "Row" : "Col");
			line.add("%*zu/%zu", digits, current, total);
			if (!direct)
				line.add("  rank: %*zu", digits, rank);
			line.add("  nnz: %*zu  alloc: %*zu", info.width, info.nnz, info.width, info.alloc);
			if (!direct)
				line.add("  density: %10.5g%%", density_percent(info.nnz, mat.nrow, mat.ncol));
			line.add("  speed: %10.5g %s/s", speed, direct ? "row" : "col");
			info.last = current;
			info.start = now;
		};
		while (!pool.wait_for(progress_poll_interval)) {
			if (opt->abort) {
				pool.purge();
				pool.wait();
				return;
			}
			// Interpolate within this pivot batch instead of restarting a row counter.
			const size_t finished = done.load(std::memory_order_relaxed);
			if (finished && finished < rows)
				report(rank - batch + size_t(double(batch) * finished / rows), false);
		}
		if (!opt->abort)
			report(rank, true);
	}

	// Each batch, including a group of consecutive batches, is a contiguous
	// interval in this order. Nonpivot columns follow every interval.
	template <typename index_t>
	std::vector<size_t> direct_pivot_order(size_t ncol, const std::vector<std::vector<pivot_t<index_t>>>& pivots) {
		std::vector<size_t> order(ncol, SIZE_MAX);
		size_t pos = 0;
		for (const auto& group : pivots)
			for (auto p : group)
				order[p.c] = pos++;
		return order;
	}

	struct direct_rref_row {
		size_t r, next = 0;

		template <typename T, typename index_t>
		void update(sparse_mat<T, index_t>& mat, const std::vector<size_t>& order,
			const std::vector<pivot_t<index_t>>& pivots, const field_t& F, schur_helper<T, index_t>& helper) {
			const size_t first = order[pivots.front().c], end = first + pivots.size();
			if (next >= end)
				return;

			// A miss leaves the row unchanged until the next matching pivot.
			// Reuse this worker's scratch space for offsets within the batch.
			auto& row = mat[r];
			auto& pending = *helper.add_list;
			pending.clear();
			next = SIZE_MAX;
			for (auto c : row.index_span()) {
				const auto p = order[c];
				if (p >= end)
					next = std::min(next, p);
				else if (p >= first)
					pending.push_back(index_t(p - first));
			}
			if (pending.empty())
				return;
			next = 0; // The support may change. Recheck it if the row survives.

			// For many hits, one linear scan is cheaper than repeated heap pops.
			if (pending.size() * std::bit_width(pending.size()) > pivots.size()) {
				schur_complete(mat, r, pivots, F, helper);
				return;
			}
			std::make_heap(pending.begin(), pending.end(), std::greater<>());
			auto* values = helper.cache_densed_vec;
			auto& nz = *helper.nonzero_c;
			for (auto [c, v] : row) {
				nz.insert(c);
				values[c] = v;
			}
			const auto prime = F.get_prime();
			while (!pending.empty()) {
				const size_t p = pending.front();
				std::pop_heap(pending.begin(), pending.end(), std::greater<>());
				pending.pop_back();
				const auto [src, c] = pivots[p];
				if (!nz.test(c)) // An earlier pivot may have cancelled this entry.
					continue;
				const T a = values[c];
				ulong precomp;
				if constexpr (std::is_same_v<T, ulong>)
					precomp = n_mulmod_precomp_shoup(a, prime);
				for (auto [j, v] : mat[src]) {
					auto& x = values[j];
					const bool was_zero = x == 0;
					if constexpr (std::is_same_v<T, ulong>)
						x = _nmod_sub(x, n_mulmod_shoup(a, v, precomp, prime), F.mod);
					else if constexpr (std::is_same_v<T, rat_t>)
						x -= a * v;
					else
						x = scalar_sub(x, scalar_mul(a, v, F), F);
					if (x == 0)
						nz.erase(j);
					else if (was_zero) {
						nz.insert(j);
						// Fill-in can activate a later pivot in this same batch.
						const size_t q = order[j];
						if (first + p < q && q < end) {
							pending.push_back(index_t(q - first));
							std::push_heap(pending.begin(), pending.end(), std::greater<>());
						}
					}
				}
			}
			if (row.alloc() < nz.nnz())
				row.reserve(nz.nnz(), false);
			row.resize(nz.nnz());
			nz.nonzero_and_clear(row.indices, values, row.entries);
		}
	};

	template <typename T, typename index_t>
	std::vector<pivot_t<index_t>> sparse_mat_direct_rref_part_impl(sparse_mat<T, index_t>& mat,
		std::span<const std::vector<pivot_t<index_t>>> sub_pivots,
		const field_t& F, rref_option_t opt, schur_helper_buffer<T, index_t>& g_helper,
		const std::vector<size_t>& order) {

		if (sub_pivots.size() <= 1)
			return std::vector<pivot_t<index_t>>();

		auto& pool = opt->pool;
		auto nthreads = pool.get_thread_count();
		
		std::vector<pivot_t<index_t>> combined_pivots;
		for (const auto& p : sub_pivots)
			combined_pivots.insert(combined_pivots.end(), p.begin(), p.end());

		std::vector<direct_rref_row> leftrows;
		leftrows.reserve(combined_pivots.size());
		for (auto p = combined_pivots.rbegin(); p != combined_pivots.rend(); ++p)
			leftrows.push_back({ size_t(p->r) });

		for (const auto& pivs : sub_pivots) {
			if (pivs.size() == 0)
				continue;

			normalize_pivots(mat, pivs, F, pool);
			leftrows.resize(leftrows.size() - pivs.size());
			pool.wait();
			if (opt->abort)
				return {};

			// upper solver
			pool.detach_blocks<size_t>(0, leftrows.size(), [&](const size_t s, const size_t e) {
				auto id = SparseRREF::thread_id();
				schur_helper<T, index_t> helper(g_helper, id);
				for (size_t j = s; j < e; j++) {
					leftrows[j].update(mat, order, pivs, F, helper);
					if (opt->abort)
						return;
				}
				}, ((leftrows.size() < 20 * nthreads) ? 0 : leftrows.size() / 10));

			pool.wait();
			if (opt->abort)
				return {};
		}

		return combined_pivots;
	}

	template <typename T, typename index_t>
	std::vector<pivot_t<index_t>> sparse_mat_direct_rref_part(sparse_mat<T, index_t>& mat,
		const std::vector<std::vector<pivot_t<index_t>>>& sub_pivots,
		const field_t& F, rref_option_t opt, schur_helper_buffer<T, index_t>& g_helper) {
		if (sub_pivots.size() <= 1)
			return {};
		return sparse_mat_direct_rref_part_impl<T, index_t>(mat, sub_pivots, F, opt, g_helper,
			direct_pivot_order(mat.ncol, sub_pivots));
	}

	template <typename T, typename index_t>
	void clear_nonpivot_rows(sparse_mat<T, index_t>& mat,
		const std::vector<std::vector<pivot_t<index_t>>>& pivots) {
		bit_array used(mat.nrow);
		for (const auto& batch : pivots)
			for (auto p : batch)
				used.insert(p.r);
		for (size_t i = 0; i < mat.nrow; ++i)
			if (!used[i])
				mat[i].clear();
	}

	// Pass clear_zero_row = false to leave rows outside the pivot schedule intact.
	template <typename T, typename index_t>
	void sparse_mat_direct_rref(sparse_mat<T, index_t>& mat,
		const std::vector<std::vector<pivot_t<index_t>>>& pivots,
		const field_t& F, rref_option_t opt, const bool clear_zero_row = true) {
		if (pivots.empty() || opt->abort)
			return;
		auto& pool = opt->pool;
		size_t total_rank = 0;
		for (const auto& p : pivots)
			total_rank += p.size();
		if (clear_zero_row)
			clear_nonpivot_rows(mat, pivots);

		// Batch zero contains the unit rows from all singleton rounds.
		// Searching again could select a different row in the same column.
		size_t rank = pivots.front().size();
		for (auto [r, c] : pivots.front()) {
			auto& row = mat[r];
			row.reserve(1);
			row.resize(1);
			row(0) = c;
			row[0] = 1;
		}
		if (rank == total_rank)
			return;

		const auto order = direct_pivot_order(mat.ncol, pivots);
		std::vector<direct_rref_row> leftrows;
		leftrows.reserve(total_rank - rank);
		for (size_t i = pivots.size(); i-- > 1;)
			for (auto p : std::views::reverse(pivots[i]))
				leftrows.push_back({ size_t(p.r) });

		pool.detach_loop(0, leftrows.size(), [&](size_t i) {
			auto& row = mat[leftrows[i].r];
			if (rank)
				for (auto [c, v] : row)
					if (order[c] < rank)
						v = 0;
			row.compress();
			});
		pool.wait();
		if (opt->abort)
			return;

		const auto nthreads = pool.get_thread_count();
		schur_helper_buffer<T, index_t> g_helper(nthreads, mat.ncol);
		rref_progress info{ rank, opt->verbose ? mat.nnz() : 0, opt->verbose ? mat.alloc() : 0 };

		for (size_t i = 1; i < pivots.size(); i++) {
			if (pivots[i].size() == 0)
				continue;

			std::vector<pivot_t<index_t>> combined;
			const size_t first = i;
			if (pivots[i].size() < 512 && i + 1 < pivots.size()) {
				size_t trank = pivots[i].size();
				while (i + 1 < pivots.size() && trank <= 4096)
					trank += pivots[++i].size();
				auto group = std::span(pivots).subspan(first, i - first + 1);
				combined = sparse_mat_direct_rref_part_impl(mat, group, F, opt, g_helper, order);
				if (opt->abort)
					return;
			}
			else {
				normalize_pivots(mat, pivots[i], F, pool);
				pool.wait();
				if (opt->abort)
					return;
			}

			const auto& used_pivots = combined.empty() ? pivots[i] : combined;
			leftrows.resize(leftrows.size() - used_pivots.size());
			rank += used_pivots.size();
			std::atomic<size_t> done = 0;
			pool.detach_blocks<size_t>(0, leftrows.size(), [&](const size_t s, const size_t e) {
				auto id = SparseRREF::thread_id();
				schur_helper<T, index_t> helper(g_helper, id);
				for (size_t j = s; j < e; j++) {
					if (opt->abort)
						return;
					leftrows[j].update(mat, order, used_pivots, F, helper);
				}
				if (opt->verbose)
					done.fetch_add(e - s, std::memory_order_relaxed);
				}, ((leftrows.size() < 20 * nthreads) ? 0 : leftrows.size() / 10));

			wait_for_rref_rows(opt, done, leftrows.size(), rank, used_pivots.size(), mat, info, total_rank);
			if (opt->abort)
				return;
		}
		if (opt->verbose) {
			progress_end(opt);
		}

		if (opt->is_back_sub)
			triangular_solver_2(mat, pivots, F, opt);
	}

	template <typename T, typename index_t>
	std::vector<std::vector<pivot_t<index_t>>>
		sparse_mat_rref_forward(sparse_mat_subview<T, index_t> submat, const field_t& F, rref_option_t opt) {
		if (!valid_rref_method(opt->method)) {
			report_error("sparse_mat_rref_forward: method must be 0 or 1");
			opt->abort = true;
			return {};
		}
		const bool mutual = opt->method == 0;
		sparse_mat<T, index_t>& mat = submat.get_mat();
		constexpr index_t sv = index_sval<index_t>();

		auto& pool = opt->pool;
		auto nthreads = pool.get_thread_count();

		pool.detach_loop(0, mat.nrow, [&](auto i) { mat[i].compress(); });

		std::vector<index_t> rowpivs(mat.nrow, sv);
		std::vector<std::vector<pivot_t<index_t>>> pivots;

		pool.wait();

		const auto initial_nnz = mat.nnz();
		const double density = double(initial_nnz) / (mat.nrow * mat.ncol);
		const auto schur_complete_func = schur_strategy<T, index_t>(density);

		if (opt->abort)
			return pivots;

		// The first batch is reserved for singleton pivots.
		pivots.emplace_back();
		if (opt->eliminate_one_nnz) {
			eliminate_row_with_one_nnz_rec(submat, rowpivs, opt);

			for (size_t i = 0; i < mat.nrow; i++) {
				if (rowpivs[i] != sv)
					pivots.front().push_back({ index_t(i), rowpivs[i] });
			}
		}

		if (opt->abort)
			return pivots;

		std::vector<size_t> leftrows;
		leftrows.reserve(mat.nrow);
		submat.traverse([&rowpivs, &mat, &leftrows](size_t i) {
			if (rowpivs[i] == index_sval<index_t>() && mat[i].nnz() > 0)
				leftrows.push_back(i);
			}
		);

		// As in direct RREF, each batch occupies a contiguous interval. Earlier
		// columns keep their positions, so the map needs no per-batch reset.
		std::vector<size_t> order(mat.ncol, SIZE_MAX);
		schur_helper_buffer<T, index_t> g_helper(nthreads, mat.ncol);
		std::vector<index_t> leftcols;
		std::vector<mutual_pivot_column> columns;
		std::vector<std::vector<mutual_column_summary<index_t>>> partial;
		if (mutual && !leftrows.empty()) {
			leftcols = perm_init(index_t(mat.ncol));
			for (auto [r, c] : pivots.front())
				leftcols[c] = sv;
			std::erase(leftcols, sv);

			// Singleton pivots have no entries in the remaining columns.
			columns.resize(mat.ncol);
			for (auto c : leftcols)
				columns[c].weight = opt->col_weight(c);
			partial.resize(nthreads);
			for (auto& local : partial)
				local.resize(mat.ncol);
		}

		auto rank = pivots.front().size();
		rref_progress info{ rank, opt->verbose ? mat.nnz() : 0, opt->verbose ? mat.alloc() : 0 };
		info.width = num_digits(initial_nnz) + 1;
		while (rank < mat.ncol && !leftrows.empty()) {
			auto ps = mutual
				? pivots_search_mutual(mat, leftrows, leftcols, columns, partial, pool)
				: pivots_search_right(mat, leftrows, opt->col_weight);
			if (ps.empty())
				break;

			const auto& n_pivots = pivots.emplace_back(std::move(ps));
			for (auto [r, c] : n_pivots) {
				rowpivs[r] = c;
				order[c] = rank++;
			}

			normalize_pivots(mat, n_pivots, F, pool);

			size_t n_leftrows = 0;
			for (size_t i = 0; i < leftrows.size(); i++) {
				auto row = leftrows[i];
				if (rowpivs[row] != sv)
					continue;
				if (mat[row].nnz() == 0) {
					mat[row].clear();
					continue;
				}
				leftrows[n_leftrows] = row;
				n_leftrows++;
			}
			leftrows.resize(n_leftrows);
			pool.wait();

			if (opt->abort)
				return pivots;

			std::atomic<size_t> done = 0;
			pool.detach_blocks<size_t>(0, leftrows.size(), [&](const size_t s, const size_t e) {
				auto id = thread_id();
				schur_helper<T, index_t> helper(g_helper, id);
				for (size_t i = s; i < e; i++) {
					if (opt->abort)
						return;
					const auto r = leftrows[i];
					// Scan the shorter side. The heap follows new hits caused by fill-in.
					if (mat[r].nnz() < n_pivots.size())
						direct_rref_row{ r }.update(mat, order, n_pivots, F, helper);
					else
						schur_complete_func(mat, r, n_pivots, F, helper);
				}
				if (opt->verbose)
					done.fetch_add(e - s, std::memory_order_relaxed);
				}, (leftrows.size() < 20 * nthreads ? 0 : leftrows.size() / 10));

			if (mutual)
				std::erase_if(leftcols, [&](index_t c) { return columns[c].owner != SIZE_MAX; });

			wait_for_rref_rows(opt, done, leftrows.size(), rank, n_pivots.size(), mat, info);
			if (opt->abort)
				return pivots;
		}

		if (opt->verbose)
			progress_message(opt, "\n** Rank: %zu nnz: %zu\n", (size_t)rank, mat.nnz());

		return pivots;
	}

	template <typename T, typename index_t>
	auto sparse_mat_rref_forward(sparse_mat<T, index_t>& mat, const field_t& F, rref_option_t opt) {
		return sparse_mat_rref_forward<T, index_t>(sparse_mat_subview<T, index_t>(mat), F, opt);
	}

	template <typename T, typename index_t>
	std::vector<std::vector<pivot_t<index_t>>>
		sparse_mat_rref(sparse_mat<T, index_t>& mat, const field_t& F, rref_option_t opt) {

		auto pivots = sparse_mat_rref_forward(mat, F, opt);

		if (opt->shrink_memory) {
			opt->pool.detach_loop(0, mat.nrow, [&](auto i) {
				mat[i].reserve(mat[i].nnz());
				});
			opt->pool.wait();
		}

		if (opt->abort)
			return pivots;

		if (opt->is_back_sub) {
			if (opt->verbose)
				progress_message(opt, "\n>> Reverse solving: \n");
			triangular_solver_2(mat, pivots, F, opt);
		}

		return pivots;
	}

	template <typename index_t>
	int_t sparse_mat_denominator_lcm(const sparse_mat<rat_t, index_t>& mat) {
		int_t d = 1;
		for (size_t i = 0; i < mat.nrow; i++) {
			d = LCM(d, sparse_vec_denominator_lcm(mat[i]));
		}
		return d;
	}

	template <typename index_t>
	int_t sparse_mat_height(const sparse_mat<rat_t, index_t>& mat) {
		if (mat.nrow == 0)
			return 1;

		int_t h = sparse_vec_height(mat[0]);
		for (size_t i = 1; i < mat.nrow; i++) {
			int_t hi = sparse_vec_height(mat[i]);
			if (hi > h)
				h = hi;
		}
		return h;
	}

	// One state per reconstruction attempt. Every denominator obtained by
	// reconstruction is coprime to the modulus, hence so is their LCM.
	struct rational_reconstruction {
		rational_height height;
		int_t y;
		bool ok = true;

		void next(rat_t& q, const int_t& a, const int_t& mod, const int_t& bound) {
			if (!ok)
				return;
			const auto& d = height.den;
			centered_mul_mod(y, d, a, mod);

			// y/d is congruent to a. Cancellation can shrink |y| by at most d.
			if (y.bits() <= bound.bits() + d.bits()) {
				q.set_fraction(y, d);
				if (q.height_le(bound)) {
					height.include_scaled(y);
					return;
				}
			}
			ok = rational_reconstruct_modular(q, a, mod, bound, bound);
			if (ok) {
				height.include(q);
				// The peak cannot decrease as the LCM grows.
				ok = height.peak < mod;
			}
		}
	};

	// A nonempty row is represented by either its CRT residues or a candidate
	// in matq. A candidate must agree with every subsequent prime.
	struct rational_reconstruction_row {
		size_t index;
		std::vector<int_t> residues;
		rational_height height;

		void update(std::span<rat_t> q, std::span<const ulong> a, const int_t& mod,
			const int_t& bound, const crt_ui_stream_t* crt, bool attempt) {
			rational_reconstruction state;
			state.ok = attempt;
			if (!crt) {
				for (size_t j = 0; j < a.size() && state.ok; j++)
					state.next(q[j], a[j], mod, bound);
				if (!state.ok)
					residues.assign(a.begin(), a.end());
			}
			else {
				if (residues.empty()) {
					if (std::equal(q.begin(), q.end(), a.begin(), a.end(),
						[&](const rat_t& x, ulong r) { return crt->matches(x, r); }))
						return;
					// Recover the entire old modulus, including all verified primes,
					// before overwriting any of the candidate entries.
					residues.resize(q.size());
					for (size_t j = 0; j < q.size(); j++)
						crt->restore(residues[j], q[j]);
				}
				for (size_t j = 0; j < a.size(); j++) {
					crt->next(residues[j], a[j]);
					state.next(q[j], residues[j], mod, bound);
				}
			}
			if (state.ok) {
				height = std::move(state.height);
				residues.clear();
			}
		}
	};

	// In this function, we try to rref the rational matrix by first doing the rref 
	// of the modular matrix, and then reconstruct the rational matrix from the modular matrix.
	// 
	// The prime is first choosen as nextprime(2^60). If it's not enough, we will try the next prime
	// and combine it by using the Chinese Remainder Theorem. 
	// We will keep trying until the reconstruction is successful or the user aborts.
	// 
	// The condition to stop reconstruct: H(d*E)*H(mat)*ncol < product of primes
	// where H is the height of a matrix (the maximal height of each entry), 
	// E is the reconstracted rref matrix
	// d is an integer such that d*E is a integer matrix
	// 
	// IMPORTANT: In this function, we assume that the sharp of reduced matrix on the modular field
	// is the same as the one on the rational field. This is not always true in math, for example,
	// the matrix [[1, 1], [1, p + 1]] is full rank over Q, but rank 1 over F_p. 
	// And it reduces [[1, 1], [0, 0]] on F_p but [[1,0], [0, 1]] on Q. However, in practice, 
	// this is very very rare if the input matrix comes from a real application and
	// the prime is choosen as a large prime like nextprime(2^60). 
	// Therefore, we assume that here. If the user is dealing with a very special matrix,
	// it is better to do it manually because usually there would be other problems from math side.
	// 
	// checkrank is only used for sparse_mat_inverse
	template <typename index_t>
	std::vector<std::vector<pivot_t<index_t>>> sparse_mat_rref_reconstruct(
		sparse_mat<rat_t, index_t>& mat, rref_option_t opt, const bool checkrank = false) {

		auto& pool = opt->pool;

		pool.detach_loop(0, mat.nrow, [&](auto i) { mat[i].compress(); });
		pool.wait();

		ulong prime = next_prime(1ULL << 60);
		field_t F(FIELD_Fp, prime);

		sparse_mat<ulong, index_t> matul(mat.nrow, mat.ncol);
		pool.detach_loop(0, mat.nrow, [&](auto i) {
			matul[i] = mat[i] % F.mod;
			});
		pool.wait();

		int_t m_height = sparse_mat_height(mat);

		auto cs = clocknow();
		auto pivots = sparse_mat_rref_forward(matul, F, opt);

		if (opt->abort)
			return pivots;

		// the rows grew by doubling during the elimination and keep up to twice their final
		// size; trim them before the back substitution and the rational copy are allocated
		pool.detach_loop(0, matul.nrow, [&](auto i) { matul[i].reserve(matul[i].nnz()); });
		pool.wait();

		if (checkrank) {
			size_t rank = 0;
			for (auto& p : pivots)
				rank += p.size();
			if (rank != mat.nrow)
				return pivots;
		}

		if (opt->is_back_sub)
			triangular_solver_2(matul, pivots, F, opt);

		int_t mod = prime;

		const int_t height_factor = m_height * mat.ncol;
		sparse_mat<rat_t, index_t> matq(mat.nrow, mat.ncol);
		std::vector<rational_reconstruction_row> rows;
		for (size_t i = 0; i < mat.nrow; i++)
			if (matul[i].nnz())
				rows.push_back({ i, {}, {} });

		auto reconstruct = [&](const int_t& modulus, const crt_ui_stream_t* crt = nullptr) {
			const int_t bound = reconstruction_bound(modulus);
			// Split uneven row costs over several independent blocks per worker.
			const size_t blocks = 16 * pool.get_thread_count();
			pool.detach_blocks<size_t>(0, rows.size(), [&](size_t first, size_t last) {
				bool attempt = true;
				for (size_t i = first; i < last; i++) {
					if (opt->abort)
						return;
					auto& row = rows[i];
					auto& q = matq[row.index];
					const auto& a = matul[row.index];
					if (!crt) {
						q.reserve(a.nnz());
						q.resize(a.nnz());
						std::copy_n(a.indices, a.nnz(), q.indices);
					}
					row.update(q.entry_span(), a.entry_span(), modulus, bound, crt, attempt);
					// After the first failure, keep verifying candidates and updating
					// CRT in this block, but defer further attempts to the next prime.
					if (!row.residues.empty())
						attempt = false;
				}
				}, blocks);
			pool.wait();

			if (opt->abort || height_factor >= modulus)
				return false;
			for (const auto& row : rows)
				if (!row.residues.empty())
					return false;
			rational_height total;
			for (const auto& row : rows) {
				total.merge(row.height);
				if (total.peak >= modulus)
					return false;
			}
			return height_factor * total.peak < modulus;
		};

		bool isok = reconstruct(mod);

		auto verbose = opt->verbose;

		if (verbose) {
			progress_end(opt);
		}

		if (opt->abort)
			return pivots;

		// Clear once on the source. Each subsequent modular image has those rows empty.
		if (!isok)
			clear_nonpivot_rows(mat, pivots);

		while (!isok && !opt->abort) {
			prime = next_prime(prime);
			auto ce = clocknow();
			
			if (verbose) {
				progress_message(opt, ">> Reconstruct failed, now mod ~ 2^%llu, used time: %g s\n",
					(unsigned long long)mod.bits(), usedtime(cs, ce));
			}
			cs = ce;
			int_t mod1 = mod * prime;
			F = field_t(FIELD_Fp, prime);
			pool.detach_loop(0, mat.nrow, [&](auto i) {
				matul[i] = mat[i] % F.mod;
				});
			pool.wait();
			if (opt->abort)
				break;
			sparse_mat_direct_rref(matul, pivots, F, opt, false);
			// An aborted direct RREF may have incomplete rows.
			if (opt->abort)
				break;
			const crt_ui_stream_t crt(mod, prime);
			isok = reconstruct(mod1, &crt);
			mod = std::move(mod1);
		}
		opt->verbose = verbose;

		if (opt->abort)
			return pivots;

		if (opt->verbose) {
			progress_message(opt, "** Reconstruct success! Using mod ~ 2^%llu.                \n",
				(unsigned long long)mod.bits());
		}

		mat = std::move(matq);

		return pivots;
	}

	// The kernel is read off the RREF, not off the original matrix: the pivot
	// submatrix must be fully diagonal
	template <typename T, typename index_t>
	sparse_mat<T, index_t> sparse_mat_rref_kernel(const sparse_mat<T, index_t>& M,
		const std::vector<pivot_t<index_t>>& pivots, const field_t& F, rref_option_t opt) {

		auto rank = pivots.size();

		if (rank == M.ncol)
			return sparse_mat<T, index_t>();

		// just a warning, the kernel is not correct if the backward substitution was skipped
		if (!opt->is_back_sub) {
			std::cerr << "Warning: sparse_mat_rref_kernel: the backward substitution was skipped, so "
				<< "the pivot submatrix is only upper triangular and the result is not a kernel of "
				<< "the input" << std::endl;
		}

		constexpr index_t sv = index_sval<index_t>();
		T m1 = scalar_neg((T)1, F);

		sparse_mat<T, index_t> K(M.ncol, M.ncol - rank);

		auto nonpivs = perm_init((index_t)M.ncol);

		for (auto [r, c] : pivots) {
			K[c] = M[r];
			*K[c].find(c) = (T)0;
			K[c].canonicalize();
			nonpivs[c] = sv;
		}
		std::erase_if(nonpivs, [](index_t i) { return i == sv; });
		std::vector<index_t> nonpivs_ord(M.ncol, sv);
		for (size_t i = 0; i < nonpivs.size(); i++)
			nonpivs_ord[nonpivs[i]] = (index_t)i;

		for (size_t i = 0; i < nonpivs.size(); i++) {
			K[nonpivs[i]].push_back((index_t)i, m1);
		}

		for (auto [r, c] : pivots) {
			for (size_t j = 0; j < K[c].nnz(); j++)
				K[c](j) = nonpivs_ord[K[c](j)];
		}

		return K;
	}

	template <typename T, typename index_t>
	sparse_mat<T, index_t> sparse_mat_rref_kernel(const sparse_mat<T, index_t>& M,
		const std::vector<std::vector<pivot_t<index_t>>>& pivots,
		const field_t& F, rref_option_t opt) {
		std::vector<pivot_t<index_t>> n_pivots;
		for (auto& p : pivots)
			n_pivots.insert(n_pivots.end(), p.begin(), p.end());
		return sparse_mat_rref_kernel(M, n_pivots, F, opt);
	}

	// error code:
	// 0 - sucess
	// 1 - matrix is not square
	// 2 - matrix is not invertible
	// 3 - Field is not supported
	// 4 - aborted (opt->abort was set; the matrix is only partially reduced)
	template <typename T, typename index_t>
	int sparse_mat_inverse(sparse_mat<T, index_t>& M1, const sparse_mat<T, index_t>& M,
		const field_t& F, rref_option_t opt) noexcept {
		if (M.nrow != M.ncol) {
			std::cerr << "Error: sparse_mat_inverse: matrix is not square" << std::endl;
			return 1;
		}

		if (M.nnz() == 0) {
			std::cerr << "Error: sparse_mat_inverse: zero matrix" << std::endl;
			return 2;
		}

		// Keep the original width even if the input and output alias.
		const size_t n = M.ncol;
		M1 = M;
		M1.compress();
		for (size_t i = 0; i < M1.nrow; i++) {
			if (M1[i].nnz() == 0) {
				std::cerr << "Error: sparse_mat_inverse: matrix is not invertible" << std::endl;
				return 2;
			}
			M1[i].push_back(i + n, (T)1);
		}
		M1.ncol *= 2;

		// backup the option
		auto old_col_weight = opt->col_weight;
		opt->col_weight = [&](int64_t i) {
			return size_t(i) < n ? old_col_weight(i) : -1;
			};
		bool is_back_sub = opt->is_back_sub;
		opt->is_back_sub = true;

		std::vector<std::vector<pivot_t<index_t>>> pivots;
		if (F.ring == RING::FIELD_Fp)
			pivots = sparse_mat_rref(M1, F, opt);
		else if (F.ring == RING::FIELD_QQ)
			if constexpr (std::is_same_v<T, rat_t>) {
				pivots = sparse_mat_rref_reconstruct(M1, opt, true);
			}
			else {
				// type is not rat_t when field is QQ
				std::cerr << "Warning: sparse_mat_inverse: type is not rat_t when field is QQ" << std::endl;
				pivots = sparse_mat_rref(M1, F, opt);
			}
		else {
			std::cerr << "Error: sparse_mat_inverse: field not supported" << std::endl;
			// restore the option
			opt->col_weight = old_col_weight;
			opt->is_back_sub = is_back_sub;
			return 3;
		}

		opt->col_weight = old_col_weight;
		opt->is_back_sub = is_back_sub;
		if (opt->abort)
			return 4;

		// A full-rank left block has exactly one pivot row for every original column.
		std::vector<size_t> perm(n);
		size_t rank = 0;
		for (const auto& p : pivots) {
			rank += p.size();
			for (auto [r, c] : p)
				perm[c] = r;
		}

		if (rank != n) {
			std::cerr << "Error: sparse_mat_inverse: matrix is not invertible" << std::endl;
			return 2;
		}

		permute(perm, M1.rows);

		for (size_t i = 0; i < M1.nrow; i++) {
			// the first ncol columns is the identity matrix,
			// we need to remove it
			for (size_t j = 0; j < M1[i].nnz() - 1; j++) {
				M1[i][j] = M1[i][j + 1];
				M1[i](j) = M1[i](j + 1) - n;
			}
			M1[i].resize(M1[i].nnz() - 1);
		}
		M1.ncol = n;

		return 0;
	}

	template <typename T, typename index_t>
	sparse_mat<T, index_t> sparse_mat_inverse(const sparse_mat<T, index_t>& M,
		const field_t& F, rref_option_t opt) {
		sparse_mat<T, index_t> res;
		int error = sparse_mat_inverse(res, M, F, opt);
		if (error != 0) 
			return sparse_mat<T, index_t>();
		return res;
	}

	// IO
	template <typename T, typename index_t, typename S>
	sparse_mat<T, index_t> sparse_mat_read(S& st, const field_t& F) {
		if (!st.is_open()) {
			std::cerr << "Error: sparse_mat_read: file not open." << std::endl;
			return sparse_mat<T, index_t>();
		}

		std::string line;
		std::vector<size_t> dims;
		sparse_mat<T, index_t> mat;
		size_t declared_nnz = 0, entries_read = 0;
		bool has_declared_nnz = false;

		while (std::getline(st, line)) {
			if (line.empty() || line[0] == '%')
				continue;

			size_t start = 0;
			size_t end = line.find(' ');
			while (end != std::string::npos) {
				if (start != end) {
					uint64_t dim = 0;
					if (!string_to_ull(line.substr(start, end - start), dim)) {
						std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
						return sparse_mat<T, index_t>();
					}
					dims.push_back(dim);
				}
				start = end + 1;
				end = line.find(' ', start);
			}
			if (start < line.size()) {
				// the third number of a coordinate header is the entry count; an SMS header carries a
				// type letter there instead, and that one is not a number and is not checked
				uint64_t declared = 0;
				has_declared_nnz = string_to_ull(line.substr(start), declared);
				declared_nnz = static_cast<size_t>(declared);
				if (dims.size() != 2) {
					std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
					return sparse_mat<T, index_t>();
				}
				mat = sparse_mat<T, index_t>(dims[0], dims[1]);
			}
			break;
		}

		while (std::getline(st, line)) {
			if (line.empty() || line[0] == '%')
				continue;

			bool is_end = false;
			size_t rowcol[2];
			size_t* rowcolptr = rowcol;
			size_t start = 0;
			size_t end = line.find(' ');
			size_t count = 0;

			while (end != std::string::npos && count < 2) {
				if (start != end) {
					uint64_t val = 0;
					if (!string_to_ull(line.substr(start, end - start), val)) {
						std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
						return sparse_mat<T, index_t>();
					}
					if (val == 0) {
						is_end = true;
						break;
					}
					*rowcolptr = val - 1;
					rowcolptr++;
					count++;
				}
				start = end + 1;
				end = line.find(' ', start);
			}

			if (is_end)
				break;

			if (count != 2) {
				std::cerr << "Error: sparse_mat_read: wrong format in the matrix file" << std::endl;
				return sparse_mat<T, index_t>();
			}

			// set_str returns a non-zero value for a literal that is not a number in this field,
			// which must be reported instead of being stored as an unvalidated value; the value
			// is normalized, since the arithmetic below assumes the canonical form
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
			else if constexpr (std::is_same_v<T, int_t>) {
				val_ok = val.set_str(line.substr(start));
			}

			if (val_ok != 0) {
				std::cerr << "Error: sparse_mat_read: the value is not a number: "
					<< line.substr(start) << std::endl;
				return sparse_mat<T, index_t>();
			}

			// the indices come from the file: a malformed one must not index the rows of the matrix
			if (rowcol[0] >= mat.nrow || rowcol[1] >= mat.ncol) {
				report_error("sparse_mat_read: an index is out of range");
				return sparse_mat<T, index_t>();
			}

			entries_read++;
			mat[rowcol[0]].push_back(rowcol[1], val);
		}

		if (has_declared_nnz && entries_read != declared_nnz) {
			report_error("sparse_mat_read: the number of entries does not match the header");
			return sparse_mat<T, index_t>();
		}

		// a position listed more than once means one entry holding the sum of its values
		for (size_t i = 0; i < mat.nrow; i++)
			mat[i].merge_duplicates(F);

		return mat;
	}

	template <typename T, typename S, typename index_t>
	void sparse_mat_write(sparse_mat<T, index_t>& mat, S& st, enum SPARSE_FILE_TYPE type) {
		switch (type) {
		case SPARSE_FILE_TYPE_PLAIN:
			st << mat.nrow << ' ' << mat.ncol << ' ' << mat.nnz() << '\n';
			break;
		case SPARSE_FILE_TYPE_MTX: {
			// MatrixMarket has no field for rationals: such a matrix keeps the p/q values the library
			// reads back, and its header announces them as a "rational" field instead of claiming
			// integers; an integral matrix keeps the standard header
			if constexpr (std::is_same_v<T, rat_t>) {
				bool integral = true;
				for (size_t i = 0; i < mat.nrow && integral; i++)
					for (size_t j = 0; j < mat[i].nnz() && integral; j++)
						integral = mat[i].entries[j].is_integer();
				st << (integral ? "%%MatrixMarket matrix coordinate integer general\n"
					: "%%MatrixMarket matrix coordinate rational general\n");
			}
			else if constexpr (std::is_same_v<T, ulong> || std::is_same_v<T, int_t>) {
				st << "%%MatrixMarket matrix coordinate integer general\n";
			}
			st << mat.nrow << ' ' << mat.ncol << ' ' << mat.nnz() << '\n';
			break;
		}
		case SPARSE_FILE_TYPE_SMS: {
			char type_char =
				std::is_same_v<T, rat_t> ? 'Q' :
				(std::is_same_v<T, ulong> || std::is_same_v<T, int_t>) ? 'M' : '\0';
			if (type_char == '\0') {
				return;
			}
			st << mat.nrow << ' ' << mat.ncol << ' ' << type_char << '\n';
			break;
		}
		default:
			return;
		}

		char num_buf[32];
		std::string line_buf;
		line_buf.reserve(mat.nnz() * 32);

		for (size_t i = 0; i < mat.nrow; ++i) {
			for (auto [ind, val] : mat[i]) {
				if (val == 0) continue;

				auto [ptr1, ec1] = std::to_chars(num_buf, num_buf + sizeof(num_buf), i + 1);
				line_buf.append(num_buf, ptr1);
				line_buf.push_back(' ');

				auto [ptr2, ec2] = std::to_chars(num_buf, num_buf + sizeof(num_buf), ind + 1);
				line_buf.append(num_buf, ptr2);
				line_buf.push_back(' ');

				if constexpr (std::is_integral_v<T>) {
					auto [ptr3, ec3] = std::to_chars(num_buf, num_buf + sizeof(num_buf), val);
					line_buf.append(num_buf, ptr3);
				}
				else if constexpr (std::is_same_v<T, rat_t> || std::is_same_v<T, int_t>) {
					line_buf += val.get_str();
				}

				line_buf.push_back('\n');
			}
		}

		st.write(line_buf.data(), line_buf.size());

		if (type == SPARSE_FILE_TYPE_SMS) {
			st << "0 0 0\n";
		}
	}

} // namespace SparseRREF

#endif
