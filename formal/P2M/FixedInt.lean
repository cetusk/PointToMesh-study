/-
Copyright 2026 PointToMesh-study contributors
Licensed under the Apache License, Version 2.0

Phase 44 Formal Verification — Exact FixedInt<N> Bit-Width & Overflow-Free Proofs
Matches `include/p2m/exact_int.hpp` and `include/p2m/exact_plane.hpp`.
Zero `sorry`, zero custom axioms, pure algebraic proofs (instant kernel check!).
-/

namespace P2M.FixedInt

/-- Maximum representable value of a two's-complement signed `bits`-bit integer. -/
def signedMax (bits : Nat) : Int := (2 : Int) ^ (bits - 1) - 1

/-- Minimum representable value of a two's-complement signed `bits`-bit integer. -/
def signedMin (bits : Nat) : Int := -((2 : Int) ^ (bits - 1))

/-- Predicate stating that mathematical integer `x` fits without overflow in signed `bits`-bit two's complement. -/
def FitsSigned (bits : Nat) (x : Int) : Prop :=
  signedMin bits ≤ x ∧ x ≤ signedMax bits

/-- Symmetric magnitude bound `|x| ≤ B`. -/
def Bounded (B : Int) (x : Int) : Prop :=
  -B ≤ x ∧ x ≤ B

theorem fitsSigned_of_bounded {bits : Nat} {B x : Int}
    (hx : Bounded B x) (hB : B ≤ signedMax bits) : FitsSigned bits x := by
  unfold FitsSigned signedMin signedMax at *
  unfold Bounded at hx
  omega

theorem bounded_add {B1 B2 x y : Int}
    (hx : Bounded B1 x) (hy : Bounded B2 y) : Bounded (B1 + B2) (x + y) := by
  unfold Bounded at *; omega

theorem bounded_sub {B1 B2 x y : Int}
    (hx : Bounded B1 x) (hy : Bounded B2 y) : Bounded (B1 + B2) (x - y) := by
  unfold Bounded at *; omega

theorem bounded_mul {B1 B2 x y : Int}
    (hx : Bounded B1 x) (hy : Bounded B2 y) : Bounded (B1 * B2) (x * y) := by
  unfold Bounded at *
  rcases hx with ⟨hx1, hx2⟩
  rcases hy with ⟨hy1, hy2⟩
  constructor
  · have h1 : 0 ≤ (B1 + x) * (B2 + y) := Int.mul_nonneg (by omega) (by omega)
    have h2 : 0 ≤ (B1 - x) * (B2 - y) := Int.mul_nonneg (by omega) (by omega)
    have e1 : (B1 + x) * (B2 + y) = B1 * B2 + B1 * y + x * B2 + x * y := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have e2 : (B1 - x) * (B2 - y) = B1 * B2 - B1 * y - x * B2 + x * y := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    omega
  · have h1 : 0 ≤ (B1 + x) * (B2 - y) := Int.mul_nonneg (by omega) (by omega)
    have h2 : 0 ≤ (B1 - x) * (B2 + y) := Int.mul_nonneg (by omega) (by omega)
    have e1 : (B1 + x) * (B2 - y) = B1 * B2 - B1 * y + x * B2 - x * y := by
      rw [Int.add_mul, Int.mul_sub, Int.mul_sub]; omega
    have e2 : (B1 - x) * (B2 + y) = B1 * B2 + B1 * y - x * B2 - x * y := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
    omega

theorem bounded_weaken {B1 B2 x : Int} (hx : Bounded B1 x) (h : B1 ≤ B2) : Bounded B2 x := by
  unfold Bounded at *; omega

private theorem pow2_pos (n : Nat) : (0 : Int) < (2 : Int) ^ n := by
  induction n with
  | zero => decide
  | succ k ih =>
    have h : (2 : Int) ^ (k + 1) = (2 : Int) ^ k * 2 := Int.pow_succ 2 k
    omega

private theorem pow2_mul (a b : Nat) : (2 : Int) ^ a * (2 : Int) ^ b = (2 : Int) ^ (a + b) := by
  rw [← Int.pow_add]

private theorem pow2_mono {a b : Nat} (h : a ≤ b) : (2 : Int) ^ a ≤ (2 : Int) ^ b := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [← pow2_mul]
  have hp1 : (0 : Int) ≤ (2 : Int) ^ a := Int.le_of_lt (pow2_pos a)
  have hp2 : (1 : Int) ≤ (2 : Int) ^ k := pow2_pos k
  have hm := Int.mul_le_mul_of_nonneg_left hp2 hp1
  simpa using hm

private theorem pow2_lt_of_lt {a b : Nat} (h : a < b) : (2 : Int) ^ a < (2 : Int) ^ b := by
  have h1 : a + 1 ≤ b := h
  have h2 := pow2_mono h1
  have h3 : (2 : Int) ^ (a + 1) = (2 : Int) ^ a * 2 := Int.pow_succ 2 a
  have hp := pow2_pos a
  omega

private theorem sub1_mul_sub1_le (n m : Nat) :
    ((2 : Int) ^ n - 1) * ((2 : Int) ^ m - 1) ≤ (2 : Int) ^ (n + m) - (2 : Int) ^ n - (2 : Int) ^ m + 1 := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, pow2_mul]
  simp only [Int.one_mul, Int.mul_one]
  omega

/-- Magnitude bound for standard signed 64-bit plane coefficients (`|c| ≤ 2^63 - 1`). -/
def B64 : Int := (2 : Int) ^ 63 - 1

/-- Magnitude bound for canonical 128-bit `HPointD` coordinates (`|c| ≤ 2^127 - 1`). -/
def B128 : Int := (2 : Int) ^ 127 - 1

/-- `intersect3` 2×2 minor `a*d - b*c` fits strictly inside 192-bit `FixedInt<3>`. -/
theorem intersect3_minor_no_overflow (a b c d : Int)
    (ha : Bounded B64 a) (hb : Bounded B64 b) (hc : Bounded B64 c) (hd : Bounded B64 d) :
    FitsSigned 192 (a * d - b * c) := by
  have h3 := bounded_sub (bounded_mul ha hd) (bounded_mul hb hc)
  refine fitsSigned_of_bounded h3 ?_
  unfold B64 signedMax
  have hmul := sub1_mul_sub1_le 63 63
  have hlt : (2 : Int) ^ 127 < (2 : Int) ^ 191 := pow2_lt_of_lt (by decide)
  have h127 : (2 : Int) ^ 127 = (2 : Int) ^ 126 * 2 := Int.pow_succ 2 126
  have hp63 : (2 : Int) ≤ (2 : Int) ^ 63 := pow2_mono (a := 1) (b := 63) (by decide)
  omega

/-- `intersect3` 3×3 Cramer determinant fits strictly inside 320-bit `FixedInt<5>` (Phase 44 fix). -/
theorem intersect3_det_no_overflow
    (p1a p1b p1c p2a p2b p2c p3a p3b p3c : Int)
    (h1a : Bounded B64 p1a) (h1b : Bounded B64 p1b) (h1c : Bounded B64 p1c)
    (h2a : Bounded B64 p2a) (h2b : Bounded B64 p2b) (h2c : Bounded B64 p2c)
    (h3a : Bounded B64 p3a) (h3b : Bounded B64 p3b) (h3c : Bounded B64 p3c) :
    FitsSigned 320
      (p1a * (p2b * p3c - p2c * p3b)
     + p1b * (p2c * p3a - p2a * p3c)
     + p1c * (p2a * p3b - p2b * p3a)) := by
  have h64 : Bounded ((2 : Int) ^ 63) p1a := bounded_weaken h1a (by unfold B64; omega)
  have h64b : Bounded ((2 : Int) ^ 63) p1b := bounded_weaken h1b (by unfold B64; omega)
  have h64c : Bounded ((2 : Int) ^ 63) p1c := bounded_weaken h1c (by unfold B64; omega)
  have m_bound : ∀ u v w z : Int, Bounded B64 u → Bounded B64 v → Bounded B64 w → Bounded B64 z →
      Bounded ((2 : Int) ^ 127) (u * z - v * w) := by
    intro u v w z hu hv hw hz
    have hsub := bounded_sub (bounded_mul (bounded_weaken (B2 := (2 : Int) ^ 63) hu (by unfold B64; omega))
                                          (bounded_weaken (B2 := (2 : Int) ^ 63) hz (by unfold B64; omega)))
                             (bounded_mul (bounded_weaken (B2 := (2 : Int) ^ 63) hv (by unfold B64; omega))
                                          (bounded_weaken (B2 := (2 : Int) ^ 63) hw (by unfold B64; omega)))
    refine bounded_weaken hsub ?_
    rw [pow2_mul]
    have h127 : (2 : Int) ^ 127 = (2 : Int) ^ 126 * 2 := Int.pow_succ 2 126
    omega
  have t1 := bounded_mul h64  (m_bound p2b p2c p3b p3c h2b h2c h3b h3c)
  have t2 := bounded_mul h64b (m_bound p2c p2a p3c p3a h2c h2a h3c h3a)
  have t3 := bounded_mul h64c (m_bound p2a p2b p3a p3b h2a h2b h3a h3b)
  have hsum := bounded_add (bounded_add t1 t2) t3
  refine fitsSigned_of_bounded hsum ?_
  unfold signedMax
  rw [pow2_mul]
  have h191 : (2 : Int) ^ 191 = (2 : Int) ^ 190 * 2 := Int.pow_succ 2 190
  have h192 : (2 : Int) ^ 192 = (2 : Int) ^ 191 * 2 := Int.pow_succ 2 191
  have hlt : (2 : Int) ^ 192 < (2 : Int) ^ 319 := pow2_lt_of_lt (by decide)
  omega

/-- `orient3d_exact` homogenized coordinate difference `px*qw - qx*pw` fits in 256-bit `FixedInt<4>`. -/
theorem orient3d_diff_no_overflow (px qw qx pw : Int)
    (hpx : Bounded B128 px) (hqw : Bounded B128 qw)
    (hqx : Bounded B128 qx) (hpw : Bounded B128 pw) :
    FitsSigned 256 (px * qw - qx * pw) := by
  have h3 := bounded_sub (bounded_mul hpx hqw) (bounded_mul hqx hpw)
  refine fitsSigned_of_bounded h3 ?_
  unfold B128 signedMax
  have hmul := sub1_mul_sub1_le 127 127
  have h255 : (2 : Int) ^ 255 = (2 : Int) ^ 254 * 2 := Int.pow_succ 2 254
  have hp127 : (2 : Int) ≤ (2 : Int) ^ 127 := pow2_mono (a := 1) (b := 127) (by decide)
  omega

/-- `orient3d_exact` cross-product component `u1*v2 - u2*v1` fits in 512-bit `FixedInt<8>`. -/
theorem orient3d_cross_no_overflow (u1 u2 v1 v2 : Int)
    (hu1 : Bounded (signedMax 256) u1) (hu2 : Bounded (signedMax 256) u2)
    (hv1 : Bounded (signedMax 256) v1) (hv2 : Bounded (signedMax 256) v2) :
    FitsSigned 512 (u1 * v2 - u2 * v1) := by
  have h3 := bounded_sub (bounded_mul hu1 hv2) (bounded_mul hu2 hv1)
  refine fitsSigned_of_bounded h3 ?_
  unfold signedMax
  have hmul := sub1_mul_sub1_le 255 255
  have h511 : (2 : Int) ^ 511 = (2 : Int) ^ 510 * 2 := Int.pow_succ 2 510
  have hp255 : (2 : Int) ≤ (2 : Int) ^ 255 := pow2_mono (a := 1) (b := 255) (by decide)
  omega

/-- `orient3d_exact` final dot product fits strictly inside 832-bit `FixedInt<13>` (Phase 44 fix!). -/
theorem orient3d_det_no_overflow (cx cy cz tx ty tz : Int)
    (hcx : Bounded (signedMax 512) cx) (hcy : Bounded (signedMax 512) cy) (hcz : Bounded (signedMax 512) cz)
    (htx : Bounded (signedMax 256) tx) (hty : Bounded (signedMax 256) ty) (htz : Bounded (signedMax 256) tz) :
    FitsSigned 832 (cx * tx + cy * ty + cz * tz) := by
  have w5 : ∀ x : Int, Bounded (signedMax 512) x → Bounded ((2 : Int) ^ 511) x :=
    fun _ hx => bounded_weaken hx (by unfold signedMax; omega)
  have w2 : ∀ x : Int, Bounded (signedMax 256) x → Bounded ((2 : Int) ^ 255) x :=
    fun _ hx => bounded_weaken hx (by unfold signedMax; omega)
  have p1 := bounded_mul (w5 cx hcx) (w2 tx htx)
  have p2 := bounded_mul (w5 cy hcy) (w2 ty hty)
  have p3 := bounded_mul (w5 cz hcz) (w2 tz htz)
  have hsum := bounded_add (bounded_add p1 p2) p3
  refine fitsSigned_of_bounded hsum ?_
  unfold signedMax
  rw [pow2_mul]
  have h767 : (2 : Int) ^ 767 = (2 : Int) ^ 766 * 2 := Int.pow_succ 2 766
  have h768 : (2 : Int) ^ 768 = (2 : Int) ^ 767 * 2 := Int.pow_succ 2 767
  have hlt : (2 : Int) ^ 768 < (2 : Int) ^ 831 := pow2_lt_of_lt (by decide)
  omega

/-- Constructive proof that the legacy 768-bit `FixedInt<12>` accumulator COULD overflow
    on maximal 512-bit × 256-bit terms (`3*(2^511-1)*(2^255-1) > 2^767-1`),
    formally justifying Phase 44 widening to `FixedInt<13>`. -/
theorem legacy_fixedint12_can_overflow :
    3 * (signedMax 512 * signedMax 256) > signedMax 768 := by
  unfold signedMax
  have hexp : ((2 : Int) ^ 511 - 1) * ((2 : Int) ^ 255 - 1)
      = (2 : Int) ^ 766 - (2 : Int) ^ 511 - (2 : Int) ^ 255 + 1 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, pow2_mul]
    simp only [Int.one_mul, Int.mul_one]
    omega
  rw [hexp]
  have h767 : (2 : Int) ^ 767 = (2 : Int) ^ 766 * 2 := Int.pow_succ 2 766
  have h511_lt : (2 : Int) ^ 511 < (2 : Int) ^ 760 := pow2_lt_of_lt (by decide)
  have h255_lt : (2 : Int) ^ 255 < (2 : Int) ^ 760 := pow2_lt_of_lt (by decide)
  have h766_ge : (2 : Int) ^ 760 * 64 = (2 : Int) ^ 766 := by
    have h6 : (64 : Int) = (2 : Int) ^ 6 := by decide
    rw [h6, pow2_mul]
  have hp760 := pow2_pos 760
  omega

/-- Phase 44 Dyadic Snapping Exactness Theorem:
    Any integer `k` produced by quantizing `|x| ≤ 4096` at `Q = 2^40` satisfies `|k| ≤ 2^52 < 2^53`,
    so `k * 2^(-40)` is represented with ZERO rounding error in IEEE-754 binary64 (53-bit significand). -/
theorem dyadic_q40_exact_ieee754 (k : Int)
    (hk : Bounded (4096 * (2 ^ 40 : Int)) k) :
    Bounded ((2 ^ 53 : Int) - 1) k := by
  exact bounded_weaken hk (by decide)

end P2M.FixedInt
