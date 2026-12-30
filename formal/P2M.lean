/-
Copyright 2026 PointToMesh-study contributors
Licensed under the Apache License, Version 2.0

Root entry point for PointToMesh-study Phase 44 Lean 4 Formal Verification Kernel.
-/
import P2M.FixedInt
import P2M.ExactPredicates
import P2M.Kuhn6Topology
import P2M.CertifiedChecker

-- Zero-sorry & standard-axiom audit (printed during `lake build`!):
#print axioms P2M.FixedInt.intersect3_det_no_overflow
#print axioms P2M.FixedInt.orient3d_det_no_overflow
#print axioms P2M.FixedInt.legacy_fixedint12_can_overflow
#print axioms P2M.FixedInt.dyadic_q40_exact_ieee754
#print axioms P2M.ExactPredicates.orient3d_scale_d
#print axioms P2M.ExactPredicates.dominantAxis_sound
#print axioms P2M.ExactPredicates.shared_edge_noncoplanar_sound
#print axioms P2M.Kuhn6.kuhn6_all_unit_volume
#print axioms P2M.Kuhn6.kuhn6_face_incidence_conformal
#print axioms P2M.Kuhn6.kuhn6_opposite_faces_conformal
#print axioms P2M.Kuhn6.kuhn6_all_256_configs_nondegenerate
#print axioms P2M.Kuhn6.kuhn6_all_256_configs_exact_manifold_edges
#print axioms P2M.Kuhn6.kuhn6_exterior_face_no_boundary_edges
#print axioms P2M.Certified.fairOD_pipeline_preserves_safety
#print axioms P2M.Certified.barrier_midpoint_convex
#print axioms P2M.Certified.linearTerm_midpoint_convex
#print axioms P2M.Certified.unique_global_minimizer
