/*
	Copyright (C) 2024-2026 Zhenjie Li (Li, Zhenjie)

	This file is part of SparseRREF. The SparseRREF is free software:
	you can redistribute it and/or modify it under the terms of the MIT
	License.
*/

#ifndef SCALAR_H
#define SCALAR_H

#include <string>
#include <cstring>
#include <type_traits>
#include <utility>
#include "flint/nmod.h"
#include "flint/fmpz.h"
#include "flint/fmpq.h"

#ifdef USE_MIMALLOC
#include "gmp.h"
#include "mimalloc.h"
#endif

// a simple wrapper for flint's fmpz and fmpq
namespace Flint {
	// some concepts
	template<typename T, typename... Ts>
	concept IsOneOf = (std::same_as<T, Ts> || ...);

	template<typename T>
	concept flint_bare_type = IsOneOf<T, fmpz, fmpq>;

	template<typename T>
	concept flint_pointer_type = IsOneOf<T, fmpz_t, fmpq_t>;

	// builtin number types
	template <typename T>
	concept builtin_number = std::is_arithmetic_v<T>;

	template <typename T>
	concept builtin_integral = std::is_integral_v<T>;

	template <typename T>
	concept signed_builtin_integral = builtin_integral<T> && std::is_signed_v<T>;

	template <typename T>
	concept unsigned_builtin_integral = builtin_integral<T> && std::is_unsigned_v<T>;

	// our number types, defined below: the concept only needs them declared
	struct int_t;
	struct rat_t;

	template<typename T>
	concept Flint_type = IsOneOf<T, int_t, rat_t>;

	struct int_t {
		fmpz _data;

		// access to the underlying fmpz*
		fmpz* data() { return &_data; }
		const fmpz* data() const { return &_data; }

		// fmpz_init(&_data) is equivalent to _data = 0LL;
		inline void init() { fmpz_init(&_data); }
		int_t() { init(); }
		inline void clear() { fmpz_clear(&_data); }
		~int_t() { clear(); }
		int_t(const int_t& other) { init(); fmpz_set(&_data, &other._data); }
		int_t(int_t&& other) noexcept {
			_data = other._data;
			other.init(); // reset the other data to avoid double free
		}
		int_t(const fmpz_t a) { init(); fmpz_set(&_data, a); }

		template <signed_builtin_integral T> int_t(const T a) { init(); fmpz_set_si(&_data, a); }
		template <unsigned_builtin_integral T> int_t(const T a) { init(); fmpz_set_ui(&_data, a); }

		bool fits_si() const { return fmpz_fits_si(&_data); }
		bool abs_fits_ui() const { return fmpz_abs_fits_ui(&_data); }
		slong to_si() const { return fmpz_get_si(&_data); }
		ulong to_ui() const { return fmpz_get_ui(&_data); }
		ulong bits() const { return fmpz_bits(&_data); }
		size_t sizeinbase(int base) const { return fmpz_sizeinbase(&_data, base); }

		double to_double() const { return fmpz_get_d(&_data); }
		explicit operator double() const { return to_double(); }

		int set_str(const std::string& str, int base = 10) { return set_str(str.c_str(), base); }
		int set_str(const char* str, int base = 10) { return fmpz_set_str(&_data, str, base); }
		explicit int_t(const std::string& str) { init(); set_str(str); }
		explicit int_t(const char* str) { init(); set_str(str); }

		int_t& operator=(const int_t& other) { if (this != &other) fmpz_set(&_data, &other._data); return *this; }
		int_t& operator=(int_t&& other) noexcept {
			if (this != &other) {
				clear();
				_data = other._data;
				other.init(); // reset the other data to avoid double free
			}
			return *this;
		}
		template <signed_builtin_integral T> int_t& operator=(const T a) { fmpz_set_si(&_data, a); return *this; }
		template <unsigned_builtin_integral T> int_t& operator=(const T a) { fmpz_set_ui(&_data, a); return *this; }

		bool operator==(const int_t& other) const { return fmpz_equal(&_data, &other._data); }
		template <unsigned_builtin_integral T> bool operator==(const T other) const { return fmpz_equal_ui(&_data, other); }
		template <signed_builtin_integral T> bool operator==(const T other) const { return fmpz_equal_si(&_data, other); }
		bool operator!=(const int_t& other) const { return !operator==(other); }
		template <builtin_integral T> bool operator!=(const T other) const { return !operator==(other); }

		auto operator<=>(const int_t& other) const { return fmpz_cmp(&_data, &other._data) <=> 0; }
		template <unsigned_builtin_integral T> auto operator<=>(const T other) const { return fmpz_cmp_ui(&_data, other) <=> 0; }
		template <signed_builtin_integral T> auto operator<=>(const T other) const { return fmpz_cmp_si(&_data, other) <=> 0; }

		int_t operator+(const int_t& other) const { int_t result; fmpz_add(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> int_t operator+(const T other) const { int_t result; fmpz_add_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> int_t operator+(const T other) const { int_t result; fmpz_add_si(&result._data, &_data, other); return result; }

		int_t operator-(const int_t& other) const { int_t result; fmpz_sub(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> int_t operator-(const T other) const { int_t result; fmpz_sub_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> int_t operator-(const T other) const { int_t result; fmpz_sub_si(&result._data, &_data, other); return result; }

		int_t operator*(const int_t& other) const { int_t result; fmpz_mul(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> int_t operator*(const T other) const { int_t result; fmpz_mul_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> int_t operator*(const T other) const { int_t result; fmpz_mul_si(&result._data, &_data, other); return result; }

		int_t operator%(const int_t& other) const { int_t result; fmpz_mod(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> int_t operator%(const T other) const { int_t result; fmpz_mod_ui(&result._data, &_data, other); return result; }
		ulong operator%(const nmod_t& other) const { return fmpz_get_nmod(&_data, other); }

		// no operator/(const int_t&): the free rat_t operator/(const int_t&, const int_t&) below
		// is the exact division of two integers, and keeping both made every a / b ambiguous
		template <unsigned_builtin_integral T> int_t operator/(const T other) const { int_t result; fmpz_fdiv_q_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> int_t operator/(const T other) const { int_t result; fmpz_fdiv_q_si(&result._data, &_data, other); return result; }

		int_t operator<<(ulong n) const { int_t result; fmpz_mul_2exp(&result._data, &_data, n); return result; }
		int_t operator>>(ulong n) const { int_t result; fmpz_fdiv_q_2exp(&result._data, &_data, n); return result; }
		int_t operator&(const int_t& other) const { int_t result; fmpz_and(&result._data, &_data, &other._data); return result; }
		int_t operator|(const int_t& other) const { int_t result; fmpz_or(&result._data, &_data, &other._data); return result; }
		int_t operator^(const int_t& other) const { int_t result; fmpz_xor(&result._data, &_data, &other._data); return result; }
		int_t operator~() const { int_t result; fmpz_complement(&result._data, &_data); return result; }

		void operator+=(const int_t& other) { fmpz_add(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator+=(const T other) { fmpz_add_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator+=(const T other) { fmpz_add_si(&_data, &_data, other); }

		void operator-=(const int_t& other) { fmpz_sub(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator-=(const T other) { fmpz_sub_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator-=(const T other) { fmpz_sub_si(&_data, &_data, other); }

		void operator*=(const int_t& other) { fmpz_mul(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator*=(const T other) { fmpz_mul_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator*=(const T other) { fmpz_mul_si(&_data, &_data, other); }

		void operator%=(const int_t& other) { fmpz_mod(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator%=(const T other) { fmpz_mod_ui(&_data, &_data, other); }

		void operator/=(const int_t& other) { fmpz_fdiv_q(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator/=(const T other) { fmpz_fdiv_q_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator/=(const T other) { fmpz_fdiv_q_si(&_data, &_data, other); }

		void operator++() { fmpz_add_ui(&_data, &_data, 1); }
		void operator--() { fmpz_sub_ui(&_data, &_data, 1); }

		template <unsigned_builtin_integral T>
		int_t pow(const T n) const { int_t result; fmpz_pow_ui(&result._data, &_data, n); return result; }
		int_t pow(const int_t& n) const { int_t result; fmpz_pow_fmpz(&result._data, &_data, &n._data); return result; }
		int_t abs() const { int_t result; fmpz_abs(&result._data, &_data); return result; }
		int_t neg() const { int_t result; fmpz_neg(&result._data, &_data); return result; }
		int sign() const { return fmpz_sgn(&_data); }
		bool even() const { return fmpz_is_even(&_data); }
		bool odd() const { return fmpz_is_odd(&_data); }
		bool is_prime() const { return fmpz_is_prime(&_data); }
		int_t next_prime(int proved = 0) const { int_t result; fmpz_nextprime(&result._data, &_data, proved); return result; }
		bool is_square() const { return fmpz_is_square(&_data); }

		int_t operator-() const { return neg(); }

		// replace version of some functions
		void abs_r() { fmpz_abs(&_data, &_data); }
		void neg_r() { fmpz_neg(&_data, &_data); }
		void pow_r(const int_t& n) { fmpz_pow_fmpz(&_data, &_data, &n._data); }
		void pow_r(const ulong n) { fmpz_pow_ui(&_data, &_data, n); }

		std::string get_str(int base = 10) const {
			auto len = fmpz_sizeinbase(&_data, base) + 3;
			std::string result;
			result.resize(len + 5);
			fmpz_get_str(result.data(), base, &_data);
			result.resize(strlen(result.data()));
			return result;
		}
	};

	struct rat_t {
		fmpq _data;

		// access to the underlying fmpq*
		fmpq* data() { return &_data; }
		const fmpq* data() const { return &_data; }

		// fmpq_init(&_data) is equivalent to _data = { 0LL, 1LL };
		inline void init() { fmpq_init(&_data); }
		rat_t() { init(); }
		inline void clear() { fmpq_clear(&_data); }
		~rat_t() { clear(); }

		rat_t(const rat_t& other) { init(); fmpq_set(&_data, &other._data); }
		rat_t(rat_t&& other) noexcept { _data = other._data; other.init(); }
		rat_t(const fmpq_t a) { init(); fmpq_set(&_data, a); }

		void canonicalize() { fmpq_canonicalise(&_data); }

		template <signed_builtin_integral T, unsigned_builtin_integral U> rat_t(const T a, const U b) { init(); fmpq_set_si(&_data, a, b); }
		template <signed_builtin_integral T> rat_t(const T a) { init(); fmpq_set_si(&_data, a, 1); }
		template <unsigned_builtin_integral T> rat_t(const T a, const T b) { init(); fmpq_set_ui(&_data, a, b); }
		template <unsigned_builtin_integral T> rat_t(const T a) { init(); fmpq_set_ui(&_data, a, 1); }

		rat_t(const int_t& a) { init(); fmpq_set_fmpz(&_data, &a._data); }
		rat_t(int_t&& a) noexcept { _data = { a._data,1LL }; a.init(); }
		void set_fraction(const int_t& a, const int_t& b) { fmpq_set_fmpz_frac(&_data, a.data(), b.data()); }
		rat_t(const int_t& a, const int_t& b) { init(); set_fraction(a, b); }
		rat_t(int_t&& a, int_t&& b, const bool is_canonical = false) noexcept {
			_data = { a._data, b._data };
			a.init(); b.init(); // reset the other data to avoid double free
			if (!is_canonical)
				canonicalize();
		}

		// a non-zero return means the literal is invalid and must not be accepted silently;
		// fmpq_set_str does not reduce, so pass make_canonical = true to store lowest terms
		int set_str(const std::string& str, int base = 10, const bool make_canonical = false) {
			return set_str(str.c_str(), base, make_canonical);
		}
		int set_str(const char* str, int base = 10, const bool make_canonical = false) {
			int is_ok = fmpq_set_str(&_data, str, base);
			if (is_ok == 0 && make_canonical)
				canonicalize();
			return is_ok;
		}
		explicit rat_t(const std::string& str) { init(); set_str(str); }
		explicit rat_t(const char* str) { init(); set_str(str); }

		ulong height_bits() const { return fmpq_height_bits(&_data); }
		bool is_integer() const { return fmpz_is_one(fmpq_denref(&_data)); }
		bool same_denominator(const rat_t& other) const { return fmpz_equal(den_data(), other.den_data()); }
		void lcm_den_to(int_t& d) const { fmpz_lcm(d.data(), d.data(), den_data()); }
		bool height_le(const int_t& bound) const {
			return fmpz_cmpabs(num_data(), bound.data()) <= 0 && fmpz_cmp(den_data(), bound.data()) <= 0;
		}

		// num() and den() build a fresh int_t, so every call copies the whole integer: use
		// num_data()/den_data() to read in place, and num_to()/den_to() to fill a buffer that a
		// loop can reuse
		void num_to(int_t& out) const { fmpz_set(&out._data, fmpq_numref(&_data)); }
		void den_to(int_t& out) const { fmpz_set(&out._data, fmpq_denref(&_data)); }
		int_t num() const { int_t result; num_to(result); return result; }
		int_t den() const { int_t result; den_to(result); return result; }
		int sign() const { return fmpq_sgn(&_data); }

		fmpz* num_data() { return fmpq_numref(&_data); }
		const fmpz* num_data() const { return fmpq_numref(&_data); }
		fmpz* den_data() { return fmpq_denref(&_data); }
		const fmpz* den_data() const { return fmpq_denref(&_data); }

		rat_t& operator=(const rat_t& other) { if (this != &other) fmpq_set(&_data, &other._data); return *this; }
		rat_t& operator=(rat_t&& other) noexcept {
			if (this != &other) {
				clear();
				_data = other._data;
				other.init(); // reset the other data to avoid double free
			}
			return *this;
		}

		template <signed_builtin_integral T> rat_t& operator=(const T a) { fmpq_set_si(&_data, a, 1); return *this; }
		template <unsigned_builtin_integral T> rat_t& operator=(const T a) { fmpq_set_ui(&_data, a, 1); return *this; }

		auto operator<=>(const rat_t& other) const { return fmpq_cmp(&_data, &other._data) <=> 0; }
		template <unsigned_builtin_integral T> auto operator<=>(const T other) const { return fmpq_cmp_ui(&_data, other) <=> 0; }
		template <signed_builtin_integral T> auto operator<=>(const T other) const { return fmpq_cmp_si(&_data, other) <=> 0; }
		auto operator<=>(const int_t& other) const { return fmpq_cmp_fmpz(&_data, &other._data) <=> 0; }

		bool operator==(const rat_t& other) const { return fmpq_equal(&_data, &other._data); }
		bool operator==(const int_t& other) const { return fmpq_equal_fmpz((fmpq*)&_data, (fmpz*)&other._data); }
		// split by signedness: a slong parameter would turn an unsigned value above 2^63 negative
		template <signed_builtin_integral T> bool operator==(const T other) const {
			if (other == 0)
				return fmpq_is_zero(&_data);
			if (other == 1)
				return fmpq_is_one(&_data);
			return fmpq_equal_si((fmpq*)&_data, other);
		};
		template <unsigned_builtin_integral T> bool operator==(const T other) const {
			if (other == 0)
				return fmpq_is_zero(&_data);
			if (other == 1)
				return fmpq_is_one(&_data);
			return fmpq_equal_ui((fmpq*)&_data, other);
		};
		template<typename T> requires (IsOneOf<T, int_t, rat_t> || builtin_integral<T>)
		bool operator!=(const T& other) const { return !operator==(other); }

		rat_t operator+(const rat_t& other) const { rat_t result; fmpq_add(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> rat_t operator+(const T other) const { rat_t result; fmpq_add_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> rat_t operator+(const T other) const { rat_t result; fmpq_add_si(&result._data, &_data, other); return result; }
		rat_t operator+(const int_t& other) const { rat_t result; fmpq_add_fmpz(&result._data, &_data, &other._data); return result; }

		rat_t operator-(const rat_t& other) const { rat_t result; fmpq_sub(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> rat_t operator-(const T other) const { rat_t result; fmpq_sub_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> rat_t operator-(const T other) const { rat_t result; fmpq_sub_si(&result._data, &_data, other); return result; }
		rat_t operator-(const int_t& other) const { rat_t result; fmpq_sub_fmpz(&result._data, &_data, &other._data); return result; }

		rat_t operator*(const rat_t& other) const { rat_t result; fmpq_mul(&result._data, &_data, &other._data); return result; }
		template <unsigned_builtin_integral T> rat_t operator*(const T other) const { rat_t result; fmpq_mul_ui(&result._data, &_data, other); return result; }
		template <signed_builtin_integral T> rat_t operator*(const T other) const { rat_t result; fmpq_mul_si(&result._data, &_data, other); return result; }
		rat_t operator*(const int_t& other) const { rat_t result; fmpq_mul_fmpz(&result._data, &_data, &other._data); return result; }

		rat_t operator/(const rat_t& other) const { rat_t result; fmpq_div(&result._data, &_data, &other._data); return result; }
		rat_t operator/(const int_t& other) const { rat_t result; fmpq_div_fmpz(&result._data, &_data, &other._data); return result; }

		void operator+=(const rat_t& other) { fmpq_add(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator+=(const T other) { fmpq_add_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator+=(const T other) { fmpq_add_si(&_data, &_data, other); }
		void operator+=(const int_t& other) { fmpq_add_fmpz(&_data, &_data, &other._data); }

		void operator-=(const rat_t& other) { fmpq_sub(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator-=(const T other) { fmpq_sub_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator-=(const T other) { fmpq_sub_si(&_data, &_data, other); }
		void operator-=(const int_t& other) { fmpq_sub_fmpz(&_data, &_data, &other._data); }

		void operator*=(const rat_t& other) { fmpq_mul(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator*=(const T other) { fmpq_mul_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator*=(const T other) { fmpq_mul_si(&_data, &_data, other); }
		void operator*=(const int_t& other) { fmpq_mul_fmpz(&_data, &_data, &other._data); }

		void operator/=(const rat_t& other) { fmpq_div(&_data, &_data, &other._data); }
		template <unsigned_builtin_integral T> void operator/=(const T other) { fmpq_div_ui(&_data, &_data, other); }
		template <signed_builtin_integral T> void operator/=(const T other) { fmpq_div_si(&_data, &_data, other); }
		void operator/=(const int_t& other) { fmpq_div_fmpz(&_data, &_data, &other._data); }

		ulong operator%(const nmod_t& mod) const {
			return nmod_div(fmpz_get_nmod(num_data(), mod), fmpz_get_nmod(den_data(), mod), mod);
		}

		void operator++() { fmpq_add_ui(&_data, &_data, 1); }
		void operator--() { fmpq_sub_ui(&_data, &_data, 1); }

		int_t height() const {
			const fmpz* numref = num_data();
			const fmpz* denref = den_data();
			int_t result;
			fmpz_abs(&result._data, fmpz_cmpabs(numref, denref) >= 0 ? numref : denref);
			return result;
		}
		rat_t pow(const int_t& n) const { rat_t result; fmpq_pow_fmpz(&result._data, &_data, &n._data); return result; }
		template <signed_builtin_integral T>
		rat_t pow(const T n) const { rat_t result; fmpq_pow_si(&result._data, &_data, n); return result; }
		rat_t inv() const { rat_t result; fmpq_inv(&result._data, &_data); return result; }
		rat_t abs() const { rat_t result; fmpq_abs(&result._data, &_data); return result; }
		rat_t neg() const { rat_t result; fmpq_neg(&result._data, &_data); return result; }

		// replace version of some functions
		void pow_r(const int_t& n) { fmpq_pow_fmpz(&_data, &_data, &n._data); }
		template <signed_builtin_integral T>
		void pow_r(const T n) { fmpq_pow_si(&_data, &_data, n); }
		void inv_r() { fmpq_inv(&_data, &_data); }
		void abs_r() { fmpq_abs(&_data, &_data); }
		void neg_r() { fmpq_neg(&_data, &_data); }

		// explicit conversion to double
		// the following is copied from flint doc:
		// Returns as a double, rounding towards zero if f cannot be represented exactly.
		// The return is system dependent if f is too large or too small to fit in a double.
		double to_double() const { return fmpq_get_d(&_data); }
		explicit operator double() const { return to_double(); }
		explicit operator float() const { return static_cast<float>(to_double()); }

		rat_t operator-() const { return neg(); }

		std::string get_str(int base = 10) const {
			auto len = fmpz_sizeinbase(fmpq_numref(&_data), base) +
				fmpz_sizeinbase(fmpq_denref(&_data), base) + 3;

			std::string result;
			result.resize(len + 5);
			fmpq_get_str(result.data(), base, &_data);
			result.resize(strlen(result.data()));
			return result;
		}
	};

	// A FLINT C function has its output first and reads the rest, so it can be called directly on our
	// types: the output has to be one of them, the other arguments are read only (const is accepted,
	// and an argument that is not a Flint type, an exponent say, passes through). FLINT's aliasing
	// rules apply. Whatever the function returns comes back too: most of them return void, a few
	// return a status after writing their output (fmpz_divides, fmpq_reconstruct_fmpz).
	template <typename T> constexpr decltype(auto) flint_arg(T& x) {
		if constexpr (Flint_type<std::remove_cvref_t<T>>)
			return x.data();
		else
			return (x);
	}

	template <typename F, Flint_type Out, typename... A>
	auto call_flint(F&& f, Out& out, const A&... args) {
		return std::forward<F>(f)(out.data(), flint_arg(args)...);
	}

	// the same for a function that only reads (fmpz_fits_si, fmpz_get_si): nothing is written, the
	// result is whatever it returns. With an output first the overload above is the better match.
	template <typename F, typename... A>
	auto call_flint(F&& f, const A&... args) {
		return std::forward<F>(f)(flint_arg(args)...);
	}

	template <typename T>
	T& operator<< (T& os, const int_t& i) {
		os << i.get_str();
		return os;
	}

	template <typename T>
	T& operator<< (T& os, const rat_t& r) {
		os << r.get_str();
		return os;
	}

	template <builtin_integral T, Flint_type S> S operator+(const T r, const S& c) { return c + r; }
	template <builtin_integral T, Flint_type S> S operator-(const T r, const S& c) { return (-c) + r; }
	template <builtin_integral T, Flint_type S> S operator*(const T r, const S& c) { return c * r; }
	template <builtin_integral T> rat_t operator/(const T r, const rat_t& c) { return (r == 1 ? c.inv() : rat_t(r) / c); }
	template <builtin_integral T> rat_t operator/(const T r, const int_t& c) { return rat_t(r) / c; }
	template <typename T, Flint_type S> S pow(const S& c, const T& r) { return c.pow(r); }

	inline rat_t operator/(const int_t& r, const int_t& c) {
		rat_t result;
		fmpq_set_fmpz_frac(&result._data, &r._data, &c._data);
		return result;
	}

	inline std::pair<int_t, int_t> quotient_remainder(const int_t& a, const int_t& b) {
		int_t q, r;
		fmpz_fdiv_qr(&q._data, &r._data, &a._data, &b._data);
		return { q, r };
	}


	// other functions

	inline int_t factorial(const ulong n) {
		int_t result;
		fmpz_fac_ui(&result._data, n);
		return result;
	}

	inline int_t binomial(const ulong a, const ulong b) {
		int_t result;
		fmpz_bin_uiui(&result._data, a, b);
		return result;
	}

	inline ulong next_prime(ulong n) { return n_nextprime(n, 0); }

	// Store the centered residue of d*a, reusing the output buffer.
	inline void centered_mul_mod(int_t& out, const int_t& d, const int_t& a, const int_t& mod) {
		if (d == 1)
			fmpz_smod(out.data(), a.data(), mod.data());
		else {
			fmpz_mul(out.data(), d.data(), a.data());
			fmpz_smod(out.data(), out.data(), mod.data());
		}
	}

	// Largest B with 2*B^2 < mod.
	inline int_t reconstruction_bound(const int_t& mod) {
		int_t bound = (mod - 1) >> 1;
		fmpz_sqrt(bound.data(), bound.data());
		return bound;
	}

	// Reconstructs a rational number from its residue a modulo m
	// The function returns 1 if successful, and 0 to indicate that no solution exists.
	// N is the bound of the abs of the numerator, D is the bound of the abs of the denominator,
	// which satisfies 2*N*D < mod
	inline int rational_reconstruct_modular(rat_t& q, const int_t& a, const int_t& mod, const int_t& N, const int_t& D) {
		return fmpq_reconstruct_fmpz_2(&q._data, &a._data, &mod._data, &N._data, &D._data);
	}

	// using N = D = floor(sqrt((mod-1)/2))
	inline int rational_reconstruct(rat_t& q, const int_t& a, const int_t& mod) {
		return  fmpq_reconstruct_fmpz(&q._data, &a._data, &mod._data);
	}

	//  Jacobi symbol (a/n), n is positive
	inline int jacobi(const int_t& a, const int_t& n) {
		return fmpz_jacobi(&a._data, &n._data);
	}

	// GCD & LCM

	inline int_t GCD(const int_t& a, ulong b) {
		int_t result;
		fmpz_gcd_ui(&result._data, &a._data, b);
		return result;
	}

	inline int_t GCD(const int_t& a, const int_t& b) {
		int_t result;
		fmpz_gcd(&result._data, &a._data, &b._data);
		return result;
	}

	inline int_t LCM(const int_t& a, const int_t& b) {
		int_t result;
		fmpz_lcm(&result._data, &a._data, &b._data);
		return result;
	}

	// Running common denominator and peak = max |den * x|.
	struct rational_height {
		int_t den = 1, peak = 0;

		void include_scaled(const int_t& value) { include_scaled(value.data()); }
		void include(const rat_t& q) { include(q.num_data(), q.den_data()); }
		// Preserve the full denominator even when peak and den share factors.
		void merge(const rational_height& other) { include(other.peak.data(), other.den.data()); }

	private:
		// Borrow the numerator and denominator so large entries are never copied.
		void include_scaled(const fmpz* value) {
			if (fmpz_cmpabs(value, peak.data()) > 0)
				fmpz_abs(peak.data(), value);
		}

		void include(const fmpz* n, const fmpz* d) {
			if (fmpz_equal(den.data(), d)) {
				include_scaled(n);
				return;
			}
			int_t scale, scaled;
			if (!fmpz_divides(scale.data(), den.data(), d)) {
				// For g = gcd(den, d), rescale the old peak by d/g and n by den/g.
				fmpz_gcd(scale.data(), den.data(), d);
				fmpz_divexact(scaled.data(), d, scale.data());
				fmpz_divexact(scale.data(), den.data(), scale.data());
				den *= scaled;
				peak *= scaled;
			}
			if (fmpz_bits(n) + scale.bits() < peak.bits())
				return;
			fmpz_mul(scaled.data(), n, scale.data());
			include_scaled(scaled);
		}
	};

	// CRT
	inline int_t CRT(const int_t& r1, const int_t& m1, ulong r2, ulong m2) {
		int_t result;
		fmpz_CRT_ui(&result._data, &r1._data, &m1._data, r2, m2, 0);
		return result;
	}

	inline int_t CRT(const int_t& r1, const int_t& m1, const int_t& r2, const int_t& m2) {
		int_t result;
		fmpz_CRT(&result._data, &r1._data, &m1._data, (fmpz*)&r2._data, (fmpz*)&m2._data, 0);
		return result;
	}

	// CRT of one residue with a stream of small moduli: the constants of the pair (m1, m2) are
	// built once, and next() updates the residue in place to CRT(r1 mod m1, r2 mod m2) in
	// [0, m1 * m2). r1 has to be in [0, m1) already.
	struct crt_ui_stream_t {
		const int_t& m1;
		ulong m2 = 0, m2inv = 0, c = 0; // c = m1^{-1} mod m2
		nmod_t mod = {};

		crt_ui_stream_t(const int_t& m1_, const ulong m2_) : m1(m1_) {
			m2 = m2_;
			nmod_init(&mod, m2);
			m2inv = mod.ninv;
			c = n_invmod(fmpz_fdiv_ui(m1.data(), m2), m2);
		}

		// Cross multiplication also rejects a reduced fraction with m2 dividing its denominator.
		bool matches(const rat_t& q, ulong residue) const {
			const ulong num = fmpz_get_nmod(q.num_data(), mod);
			return q.is_integer() ? num == residue :
				num == nmod_mul(residue, fmpz_get_nmod(q.den_data(), mod), mod);
		}

		// q was reconstructed or verified at every prime dividing m1.
		void restore(int_t& residue, const rat_t& q) const {
			fmpq_mod_fmpz(residue.data(), q.data(), m1.data());
		}

		void next(int_t& r1, const ulong r2) const {
			const ulong r1mod = fmpz_get_nmod(r1.data(), mod);
			const ulong s = n_mulmod2_preinv(n_submod(r2, r1mod, m2), c, m2, m2inv);
			fmpz_addmul_ui(r1.data(), m1.data(), s);
		}
	};

#ifdef USE_MIMALLOC
	static void* mi_gmp_realloc(void* ptr, size_t old_size, size_t new_size) {
		void* new_ptr = mi_realloc(ptr, new_size);
		return new_ptr;
	}

	static void mi_gmp_free(void* ptr, size_t size) { mi_free(ptr); }
#endif

	// set memory functions for flint
	inline void set_memory_functions() {
#ifdef USE_MIMALLOC
		mp_set_memory_functions(&mi_malloc, &mi_gmp_realloc, &mi_gmp_free);
		__flint_set_memory_functions(&mi_malloc, &mi_calloc, &mi_realloc, &mi_free);
#endif
	}

	// clear flint's cache:
	// usually it's not necessary to call this function for one-time computation,
	// just returning the main function and leaving the memory cleanup to OS.
	// If one wants make some memory leak analyzer happy, 
	// just call this function at the end of main function.
	// Note: double calling this function may cause problems!
	inline void clear_cache() { flint_cleanup_master(); }
} // namespace Flint

namespace SparseRREF {

	// field
	enum RING {
		FIELD_QQ,    // fmpq
		FIELD_Fp,    // ulong
		OTHER_RING // not implemented now
	};

	struct field_t {
		RING ring = FIELD_QQ;
		nmod_t mod = { 0,0,0 };

		field_t() {}
		~field_t() {}
		field_t(RING r) { ring = r; }
		field_t(RING r, ulong p) { ring = r; nmod_init(&mod, p); }
		field_t(const field_t& other) { ring = other.ring; mod = other.mod; }

		field_t& operator=(const field_t& other) {
			if (this != &other) {
				ring = other.ring;
				mod = other.mod;
			}
			return *this;
		}

		ulong get_prime() const { return mod.n; }
	};

	// scalar
	using Flint::rat_t;
	using Flint::int_t;
	using Flint::rational_height;
	using Flint::crt_ui_stream_t;
	using Flint::next_prime;
	// so that a call with only raw fmpz/fmpq arguments (which cannot reach Flint by ADL) is found too
	using Flint::call_flint;

	// TODO: avoid copy
	static inline std::string scalar_to_str(const rat_t& a) { return a.get_str(10); }
	static inline std::string scalar_to_str(const int_t& a) { return a.get_str(10); }
	static inline std::string scalar_to_str(const ulong& a) { return std::to_string(a); }

	// arithmetic

	static inline ulong scalar_neg(const ulong b, const field_t& field) { return _nmod_sub(0, b, field.mod); }
	static inline int_t scalar_neg(const int_t& b, const field_t& field) { return -b; }
	static inline rat_t scalar_neg(const rat_t& b, const field_t& field) { return -b; }

	static inline ulong scalar_inv(const ulong b, const field_t& field) {
		return nmod_inv(b, field.mod);
	}
	static inline rat_t scalar_inv(const rat_t& b, const field_t& field) { return b.inv(); }

	static inline ulong scalar_add(const ulong b, const ulong c, const field_t& field) {
		return _nmod_add(b, c, field.mod);
	}
	static inline int_t scalar_add(const int_t& b, const int_t& c, const field_t& field) { return b + c; }
	static inline rat_t scalar_add(const rat_t& b, const rat_t& c, const field_t& field) { return b + c; }

	static inline ulong scalar_sub(const ulong b, const ulong c, const field_t& field) {
		return _nmod_sub(b, c, field.mod);
	}
	static inline int_t scalar_sub(const int_t& b, const int_t& c, const field_t& field) { return b - c; }
	static inline rat_t scalar_sub(const rat_t& b, const rat_t& c, const field_t& field) { return b - c; }

	static inline ulong scalar_mul(const ulong b, const ulong c, const field_t& field) {
		return nmod_mul(b, c, field.mod);
	}
	static inline int_t scalar_mul(const int_t& b, const int_t& c, const field_t& field) { return b * c; }
	static inline rat_t scalar_mul(const rat_t& b, const rat_t& c, const field_t& field) { return b * c; }

	static inline ulong scalar_div(const ulong b, const ulong c, const field_t& field) {
		return nmod_div(b, c, field.mod);
	}
	static inline rat_t scalar_div(const rat_t& b, const rat_t& c, const field_t& field) { return b / c; }

} // namespace SparseRREF

#endif
