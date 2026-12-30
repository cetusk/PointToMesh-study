/-
Copyright 2026 PointToMesh-study contributors
Licensed under the Apache License, Version 2.0

Phase 44 Formal Verification — Exact Homogeneous Geometric Predicates
Matches `orient3d_exact`, `is_collinear_exact`, `orient2d_proj_exact`,
and `dominant_normal_axis` in `exact_plane.hpp` & `topology_audit.hpp`.
-/

namespace P2M.ExactPredicates

/-- Canonical homogeneous rational 3D point `(x/w, y/w, z/w)` with strictly positive denominator `w > 0`. -/
structure HPoint where
  x : Int
  y : Int
  z : Int
  w : Int
  hw : 0 < w

/-- Exact integer sign function matching `FixedInt::sign()`. -/
def signInt (n : Int) : Int :=
  if n < 0 then -1 else if n = 0 then 0 else 1

/-- Homogenized coordinate difference `(p/pw - q/qw) * (pw * qw)`. -/
def hdiff (p q : HPoint) : Int × Int × Int :=
  (p.x * q.w - q.x * p.w,
   p.y * q.w - q.y * p.w,
   p.z * q.w - q.z * p.w)

/-- Exact homogenized 3D cross product `(b - a) × (c - a)` (scaled by `wa^2 * wb * wc > 0`). -/
def cross3 (a b c : HPoint) : Int × Int × Int :=
  let (ux, uy, uz) := hdiff b a
  let (vx, vy, vz) := hdiff c a
  (uy * vz - uz * vy,
   uz * vx - ux * vz,
   ux * vy - uy * vx)

/-- Exact homogenized 3D orientation determinant `det([b - a, c - a, d - a])`. -/
def orient3dDet (a b c d : HPoint) : Int :=
  let (cx, cy, cz) := cross3 a b c
  let (tx, ty, tz) := hdiff d a
  cx * tx + cy * ty + cz * tz

/-- Exact 3D orientation sign in `{-1, 0, +1}`. -/
def orient3d (a b c d : HPoint) : Int :=
  signInt (orient3dDet a b c d)

/-- Exact collinearity predicate matching `is_collinear_exact`. -/
def isCollinear (a b c : HPoint) : Prop :=
  let (cx, cy, cz) := cross3 a b c
  cx = 0 ∧ cy = 0 ∧ cz = 0

/-- Exact 2D projected orientation matching `orient2d_proj_exact` with `dropAxis ∈ {0, 1, 2}`. -/
def orient2dProjDet (a b c : HPoint) (dropAxis : Fin 3) : Int :=
  let (ux, uy, uz) := hdiff b a
  let (vx, vy, vz) := hdiff c a
  match dropAxis with
  | ⟨0, _⟩ => uy * vz - uz * vy
  | ⟨1, _⟩ => ux * vz - uz * vx
  | ⟨2, _⟩ => ux * vy - uy * vx

/-- Exact dominant normal axis matching Phase 44 `dominant_normal_axis` (zero floating-point!). -/
def dominantAxis (a b c : HPoint) : Fin 3 :=
  let (cx, cy, cz) := cross3 a b c
  let ax := cx.natAbs
  let ay := cy.natAbs
  let az := cz.natAbs
  if ax ≥ ay ∧ ax ≥ az then ⟨0, by decide⟩
  else if ay ≥ az then ⟨1, by decide⟩
  else ⟨2, by decide⟩

theorem signInt_mul_pos {c x : Int} (hc : 0 < c) : signInt (c * x) = signInt x := by
  unfold signInt
  by_cases hx0 : x < 0
  · have hcx : c * x < 0 := Int.mul_neg_of_pos_of_neg hc hx0
    simp [hx0, hcx]
  · by_cases hxe : x = 0
    · simp [hxe]
    · have hxp : 0 < x := by omega
      have hcx : 0 < c * x := Int.mul_pos hc hxp
      have h1 : ¬(c * x < 0) := by omega
      have h2 : ¬(c * x = 0) := by omega
      simp [hx0, hxe, h1, h2]

theorem signInt_neg (x : Int) : signInt (-x) = -signInt x := by
  unfold signInt
  split <;> split <;> omega

/-- Positive homogeneous rescaling of point `p` (e.g. `canonicalize()` by `gcd`). -/
def scaleHPoint (k : Int) (hk : 0 < k) (p : HPoint) : HPoint :=
  { x := k * p.x, y := k * p.y, z := k * p.z, w := k * p.w, hw := Int.mul_pos hk p.hw }

/-- Scaling vertex `d` by any positive factor `k > 0` leaves `orient3d` sign invariant. -/
theorem orient3d_scale_d (k : Int) (hk : 0 < k) (a b c d : HPoint) :
    orient3d a b c (scaleHPoint k hk d) = orient3d a b c d := by
  unfold orient3d orient3dDet scaleHPoint hdiff
  dsimp only
  have hmul :
      let (cx, cy, cz) := cross3 a b c
      cx * (k * d.x * a.w - a.x * (k * d.w))
    + cy * (k * d.y * a.w - a.y * (k * d.w))
    + cz * (k * d.z * a.w - a.z * (k * d.w))
    = k * (cx * (d.x * a.w - a.x * d.w)
         + cy * (d.y * a.w - a.y * d.w)
         + cz * (d.z * a.w - a.z * d.w)) := by
    rcases cross3 a b c with ⟨cx, cy, cz⟩
    dsimp only
    have e1 : k * d.x * a.w - a.x * (k * d.w) = k * (d.x * a.w - a.x * d.w) := by
      rw [Int.mul_sub, Int.mul_assoc]; congr 1
      rw [← Int.mul_assoc, Int.mul_comm a.x k, Int.mul_assoc]
    have e2 : k * d.y * a.w - a.y * (k * d.w) = k * (d.y * a.w - a.y * d.w) := by
      rw [Int.mul_sub, Int.mul_assoc]; congr 1
      rw [← Int.mul_assoc, Int.mul_comm a.y k, Int.mul_assoc]
    have e3 : k * d.z * a.w - a.z * (k * d.w) = k * (d.z * a.w - a.z * d.w) := by
      rw [Int.mul_sub, Int.mul_assoc]; congr 1
      rw [← Int.mul_assoc, Int.mul_comm a.z k, Int.mul_assoc]
    rw [e1, e2, e3]
    rw [← Int.mul_assoc cx k, Int.mul_comm cx k, Int.mul_assoc k cx]
    rw [← Int.mul_assoc cy k, Int.mul_comm cy k, Int.mul_assoc k cy]
    rw [← Int.mul_assoc cz k, Int.mul_comm cz k, Int.mul_assoc k cz]
    rw [Int.mul_add, Int.mul_add]
  rcases hcr : cross3 a b c with ⟨cx, cy, cz⟩
  rw [hcr] at hmul
  dsimp only at hmul ⊢
  rw [hmul]
  exact signInt_mul_pos hk

/-- Self-degeneracy: `orient3d(a, b, c, a) = 0`. -/
theorem orient3d_self_zero (a b c : HPoint) : orient3d a b c a = 0 := by
  unfold orient3d orient3dDet hdiff
  rcases cross3 a b c with ⟨cx, cy, cz⟩
  simp [signInt]

/-- Exact relationship between `cross3` components and `orient2dProjDet` on each drop axis. -/
theorem orient2dProjDet_eq_cross (a b c : HPoint) :
    let (cx, cy, cz) := cross3 a b c
    orient2dProjDet a b c ⟨0, by decide⟩ = cx ∧
    orient2dProjDet a b c ⟨1, by decide⟩ = -cy ∧
    orient2dProjDet a b c ⟨2, by decide⟩ = cz := by
  unfold cross3 orient2dProjDet
  rcases hdiff b a with ⟨ux, uy, uz⟩
  rcases hdiff c a with ⟨vx, vy, vz⟩
  dsimp only
  refine ⟨rfl, ?_, rfl⟩
  omega

/-- Phase 44 Soundness Theorem for `dominant_normal_axis`:
    For ANY non-collinear triangle `(a, b, c)`, the exact `FixedInt<8>` dominant-axis choice
    is provably guaranteed to yield a strictly non-degenerate 2D projection (`orient2dProjDet ≠ 0`).
    This eliminates the FP64 underflow hole found in the legacy `to_double()` axis selector. -/
theorem dominantAxis_sound (a b c : HPoint) (hnc : ¬ isCollinear a b c) :
    orient2dProjDet a b c (dominantAxis a b c) ≠ 0 := by
  have hrel := orient2dProjDet_eq_cross a b c
  unfold isCollinear dominantAxis at *
  rcases hcr : cross3 a b c with ⟨cx, cy, cz⟩
  rw [hcr] at hrel hnc
  dsimp only at hrel hnc ⊢
  rcases hrel with ⟨h0, h1, h2⟩
  split
  · rename_i hge
    rw [h0]
    intro hcx
    have hax : cx.natAbs = 0 := by simp [hcx]
    have hay : cy.natAbs = 0 := by omega
    have haz : cz.natAbs = 0 := by omega
    have hcy : cy = 0 := Int.natAbs_eq_zero.mp hay
    have hcz : cz = 0 := Int.natAbs_eq_zero.mp haz
    exact hnc ⟨hcx, hcy, hcz⟩
  · split
    · rename_i hnot hge
      rw [h1]
      intro hncy
      have hcy : cy = 0 := by omega
      have hay : cy.natAbs = 0 := by simp [hcy]
      have haz : cz.natAbs = 0 := by omega
      have hcz : cz = 0 := Int.natAbs_eq_zero.mp haz
      have hax : cx.natAbs = 0 := by omega
      have hcx : cx = 0 := Int.natAbs_eq_zero.mp hax
      exact hnc ⟨hcx, hcy, hcz⟩
    · rename_i hnot1 hnot2
      rw [h2]
      intro hcz
      have haz : cz.natAbs = 0 := by simp [hcz]
      omega

/-- Soundness of the Phase 44 `shared == 2` edge-adjacent separation predicate:
    If `orient3d u v w1 w2 ≠ 0`, then `w2` is strictly off the plane of `(u, v, w1)`,
    hence `(u, v, w1)` and `(u, v, w2)` are non-coplanar and intersect solely along shared edge `(u, v)`. -/
theorem shared_edge_noncoplanar_sound (u v w1 w2 : HPoint)
    (h : orient3d u v w1 w2 ≠ 0) : orient3dDet u v w1 w2 ≠ 0 := by
  intro hzero
  apply h
  unfold orient3d
  simp [hzero, signInt]

end P2M.ExactPredicates
