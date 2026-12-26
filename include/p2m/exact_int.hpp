// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>

namespace p2m {

// GCC/Clang provide native 128-bit integers; wrap cleanly for exact arithmetic.
__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

// Exact fixed-width signed integer using N 64-bit limbs in two's complement.
// Zero heap allocation, zero exceptions, zero external dependencies (Apache-2.0).
template <std::size_t N>
struct FixedInt {
    static_assert(N >= 2, "FixedInt requires at least 2 limbs");
    std::array<uint64_t, N> limbs{};

    constexpr FixedInt() noexcept = default;

    constexpr FixedInt(int64_t v) noexcept {
        limbs[0] = static_cast<uint64_t>(v);
        const uint64_t fill = (v < 0) ? ~uint64_t{0} : uint64_t{0};
        for (std::size_t i = 1; i < N; ++i) limbs[i] = fill;
    }

    constexpr FixedInt(i128 v) noexcept {
        const u128 uv = static_cast<u128>(v);
        limbs[0] = static_cast<uint64_t>(uv);
        limbs[1] = static_cast<uint64_t>(uv >> 64);
        const uint64_t fill = (v < 0) ? ~uint64_t{0} : uint64_t{0};
        for (std::size_t i = 2; i < N; ++i) limbs[i] = fill;
    }

    constexpr bool is_zero() const noexcept {
        for (uint64_t x : limbs) {
            if (x != 0) return false;
        }
        return true;
    }

    constexpr bool is_neg() const noexcept {
        return (limbs[N - 1] >> 63) != 0;
    }

    constexpr int sign() const noexcept {
        if (is_neg()) return -1;
        return is_zero() ? 0 : 1;
    }

    constexpr FixedInt operator-() const noexcept {
        FixedInt r;
        uint64_t carry = 1;
        for (std::size_t i = 0; i < N; ++i) {
            u128 s = static_cast<u128>(~limbs[i]) + carry;
            r.limbs[i] = static_cast<uint64_t>(s);
            carry = static_cast<uint64_t>(s >> 64);
        }
        return r;
    }

    constexpr FixedInt operator+(const FixedInt& o) const noexcept {
        FixedInt r;
        u128 carry = 0;
        for (std::size_t i = 0; i < N; ++i) {
            u128 s = static_cast<u128>(limbs[i]) + o.limbs[i] + carry;
            r.limbs[i] = static_cast<uint64_t>(s);
            carry = s >> 64;
        }
        return r;
    }

    constexpr FixedInt operator-(const FixedInt& o) const noexcept {
        FixedInt r;
        u128 borrow = 0;
        for (std::size_t i = 0; i < N; ++i) {
            u128 a = limbs[i];
            u128 b = static_cast<u128>(o.limbs[i]) + borrow;
            r.limbs[i] = static_cast<uint64_t>(a - b);
            borrow = (a < b) ? 1 : 0;
        }
        return r;
    }

    constexpr bool operator==(const FixedInt& o) const noexcept {
        return limbs == o.limbs;
    }

    constexpr bool operator!=(const FixedInt& o) const noexcept {
        return limbs != o.limbs;
    }

    constexpr bool operator<(const FixedInt& o) const noexcept {
        const bool na = is_neg();
        const bool nb = o.is_neg();
        if (na != nb) return na;
        for (std::size_t i = N; i-- > 0;) {
            if (limbs[i] != o.limbs[i]) return limbs[i] < o.limbs[i];
        }
        return false;
    }

    template <std::size_t M>
    constexpr FixedInt<M> widen() const noexcept {
        static_assert(M >= N, "widen target must be >= N");
        FixedInt<M> r;
        for (std::size_t i = 0; i < N; ++i) r.limbs[i] = limbs[i];
        const uint64_t fill = is_neg() ? ~uint64_t{0} : uint64_t{0};
        for (std::size_t i = N; i < M; ++i) r.limbs[i] = fill;
        return r;
    }

    constexpr double to_double() const noexcept {
        if (is_zero()) return 0.0;
        const bool neg = is_neg();
        const FixedInt mag = neg ? -(*this) : *this;
        double acc = 0.0;
        for (std::size_t i = N; i-- > 0;) {
            acc = acc * 18446744073709551616.0 + static_cast<double>(mag.limbs[i]);
        }
        return neg ? -acc : acc;
    }
};

// Exact widening signed multiplication: FixedInt<N> * FixedInt<M> -> FixedInt<N + M>
template <std::size_t N, std::size_t M>
constexpr FixedInt<N + M> mul_exact(const FixedInt<N>& a, const FixedInt<M>& b) noexcept {
    const bool neg = a.is_neg() ^ b.is_neg();
    const FixedInt<N> ua = a.is_neg() ? -a : a;
    const FixedInt<M> ub = b.is_neg() ? -b : b;
    FixedInt<N + M> prod;
    for (std::size_t i = 0; i < N; ++i) {
        if (ua.limbs[i] == 0) continue;
        u128 carry = 0;
        for (std::size_t j = 0; j < M; ++j) {
            u128 cur = static_cast<u128>(ua.limbs[i]) * ub.limbs[j]
                     + prod.limbs[i + j] + carry;
            prod.limbs[i + j] = static_cast<uint64_t>(cur);
            carry = cur >> 64;
        }
        prod.limbs[i + M] += static_cast<uint64_t>(carry);
    }
    return neg ? -prod : prod;
}

// Multiply i128 * i128 -> FixedInt<4> (exact 256-bit)
constexpr FixedInt<4> mul128_exact(i128 a, i128 b) noexcept {
    return mul_exact(FixedInt<2>(a), FixedInt<2>(b));
}

// Exact binary Stein GCD for unsigned 128-bit integers
inline u128 gcd_u128(u128 a, u128 b) noexcept {
    if (a == 0) return b;
    if (b == 0) return a;
    auto ctz64 = [](uint64_t v) noexcept -> unsigned {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<unsigned>(__builtin_ctzll(v));
#else
        unsigned c = 0;
        while ((v & 1u) == 0u) { v >>= 1; ++c; }
        return c;
#endif
    };
    auto ctz128 = [&](u128 x) noexcept -> unsigned {
        uint64_t lo = static_cast<uint64_t>(x);
        if (lo != 0) return ctz64(lo);
        return 64u + ctz64(static_cast<uint64_t>(x >> 64));
    };
    const unsigned shift = std::min(ctz128(a), ctz128(b));
    a >>= ctz128(a);
    do {
        b >>= ctz128(b);
        if (a > b) std::swap(a, b);
        b -= a;
    } while (b != 0);
    return a << shift;
}

inline u128 abs_i128(i128 v) noexcept {
    return (v < 0) ? static_cast<u128>(-(v + 1)) + 1u : static_cast<u128>(v);
}

inline int sign_i128(i128 v) noexcept {
    return (v > 0) - (v < 0);
}

inline int64_t gcd_i64(int64_t a, int64_t b) noexcept {
    uint64_t ua = (a < 0) ? static_cast<uint64_t>(-(a + 1)) + 1u : static_cast<uint64_t>(a);
    uint64_t ub = (b < 0) ? static_cast<uint64_t>(-(b + 1)) + 1u : static_cast<uint64_t>(b);
    while (ub != 0) {
        uint64_t t = ua % ub;
        ua = ub;
        ub = t;
    }
    return static_cast<int64_t>(ua);
}

}  // namespace p2m
