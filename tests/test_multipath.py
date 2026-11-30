"""AC-01 geometry regressions; all coordinates are invented SI fixtures."""
from __future__ import annotations

import importlib
import json
import math
import unittest
from dataclasses import replace

import numpy as np

try:
    mp = importlib.import_module("simo_radar.multipath")
except ModuleNotFoundError:
    mp = None


class AC01Tests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(mp, "AC-01 geometry implementation is absent")
        self.policy = mp.RayPolicy(max_rf_hz=4e9)
        self.slab = mp.FiniteSlab([0, 0, 0], np.eye(3), [.8, .8], .105, 1.8, slab_id="brick")
        self.a = np.array([0., 0., -.7])

    def assert_valid(self, result):
        self.assertTrue(result.valid, (result.status, result.reason))
        self.assertTrue(np.isfinite(result.points_m).all())
        self.assertTrue(all(np.isfinite(s.length_m) and s.length_m > 0 for s in result.segments))
        self.assertTrue(np.isfinite(result.optical_length_m))
        json.dumps(result.as_dict(), allow_nan=False)

    def assert_invalid(self, result, status=None):
        self.assertFalse(result.valid)
        if status is not None:
            self.assertEqual(result.status, status)
        self.assertIsNone(result.optical_length_m)
        self.assertIsNone(result.geometric_length_m)
        self.assertTrue(np.isfinite(result.points_m).all())
        json.dumps(result.as_dict(), allow_nan=False)

    def test_normal_crossing_has_finite_actual_path_and_exact_length(self):
        result = mp.internal_path(self.a, [0, 0, 1.105], self.slab, kind="crossing", order=1, policy=self.policy)
        self.assert_valid(result)
        np.testing.assert_allclose(result.points_m[:, 2], [-.7, 0, .105, 0, .105, 1.105], atol=1e-15)
        np.testing.assert_array_equal(result.points_m[:, :2], np.zeros((6, 2)))
        self.assertAlmostEqual(result.optical_length_m, 2.267, places=14)
        self.assertAlmostEqual(result.geometric_length_m, 2.015, places=14)
        self.assertAlmostEqual(result.diagnostics["wall_geometric_length_m"], .315, places=14)
        self.assertEqual([s.medium for s in result.segments], ["front", "wall:brick", "wall:brick", "wall:brick", "back"])

    def test_normal_return_is_finite_and_uses_front_index_at_both_ends(self):
        slab = replace(self.slab, front_index=1.2, back_index=2.3)
        result = mp.internal_path(self.a, [0, 0, -.8], slab, kind="wall_return", order=1, policy=self.policy)
        self.assert_valid(result)
        np.testing.assert_allclose(result.points_m[:, 2], [-.7, 0, .105, 0, -.8], atol=1e-15)
        self.assertAlmostEqual(result.optical_length_m, 2.178, places=14)
        self.assertEqual([s.refractive_index for s in result.segments], [1.2, 1.8, 1.8, 1.2])

    def test_near_normal_and_subnormal_offsets_never_divide_by_lateral_norm(self):
        for offset in (1e-3, 1e-9, 1e-15, 1e-200, 0.):
            with self.subTest(offset=offset), np.errstate(all="raise"):
                result = mp.internal_path(self.a, [offset, 0, 1.105], self.slab, order=1, policy=self.policy)
                self.assert_valid(result)
                self.assertLess(abs(result.optical_length_m - 2.267), max(1e-14, offset ** 2))
                self.assertLessEqual(result.diagnostics["lateral_residual_m"], self.policy.lateral_tolerance_m)

    def test_source_and_receiver_wrong_sides_are_rejected_before_root(self):
        cases = [([.1, 0, .2], [.5, 0, 1.105], "crossing", "wrong_source_side"),
                 ([.1, 0, -.7], [.5, 0, -.2], "crossing", "wrong_receiver_side"),
                 ([.1, 0, -.7], [.5, 0, .2], "wall_return", "wrong_receiver_side")]
        for a, b, kind, status in cases:
            with self.subTest(kind=kind, status=status):
                self.assert_invalid(mp.internal_path(a, b, self.slab, kind=kind, order=1), status)

    def test_interface_endpoints_and_nonfinite_inputs_are_not_ordinary_rays(self):
        self.assert_invalid(mp.internal_path([0, 0, 0], [0, 0, 1.105], self.slab), "endpoint_on_interface")
        self.assert_invalid(mp.internal_path(self.a, [0, 0, .105], self.slab), "endpoint_on_interface")
        for bad in (float("nan"), float("inf"), -float("inf")):
            self.assert_invalid(mp.internal_path([bad, 0, -.7], [0, 0, 1.105], self.slab), "nonfinite_input")

    def test_invalid_order_kind_and_material_geometry_are_explicit(self):
        for order in (-1, 1.5, True):
            self.assert_invalid(mp.internal_path(self.a, [0, 0, 1.105], self.slab, order=order), "invalid_order")
        self.assert_invalid(mp.internal_path(self.a, [0, 0, -.8], self.slab, order=0, kind="wall_return"), "invalid_order")
        self.assert_invalid(mp.internal_path(self.a, [0, 0, 1.105], self.slab, kind="side_entry"), "unsupported_topology")
        for kwargs in ({"thickness_m": -1.}, {"wall_index": 0.}, {"wall_index": float("nan")}, {"frame": 2*np.eye(3)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(self.slab, **kwargs)

    def test_internal_every_bounce_respects_finite_face(self):
        self.assert_invalid(mp.internal_path([2, 0, -.7], [2.1, 0, 1.105], self.slab, order=1), "outside_finite_face")
        self.assert_invalid(mp.internal_path([.8, 0, -.7], [.8, 0, 1.105], self.slab, order=1), "boundary_transition")

    def test_interior_bounce_tampering_is_rejected_even_when_entrance_and_exit_are_legal(self):
        result = mp.internal_path(self.a, [.2, 0, 1.105], self.slab, order=1)
        points = result.points_m.copy()
        points[2, 0] = .9
        self.assert_invalid(mp.validate_internal_path(points, self.slab, kind="crossing", order=1), "outside_finite_face")

    def test_event_order_and_zero_length_segments_are_rejected(self):
        result = mp.internal_path(self.a, [.2, 0, 1.105], self.slab, order=1)
        points = result.points_m.copy()
        points[2, 2] = 0
        self.assert_invalid(mp.validate_internal_path(points, self.slab, kind="crossing", order=1), "invalid_event_sequence")
        points[2] = points[1]
        self.assert_invalid(mp.validate_internal_path(points, self.slab, kind="crossing", order=1), "zero_length_segment")

    def test_stationarity_is_checked_for_user_supplied_path(self):
        result = mp.internal_path(self.a, [.2, 0, 1.105], self.slab, order=1)
        points = result.points_m.copy()
        points[2, 1] += .03
        self.assert_invalid(mp.validate_internal_path(points, self.slab, kind="crossing", order=1), "nonstationary_path")

    def test_all_orders_have_segmentwise_optical_length_and_legal_media(self):
        for kind, orders, b in (("crossing", range(4), [.4, -.2, 1.105]), ("wall_return", range(1, 5), [.4, -.2, -.8])):
            for order in orders:
                result = mp.internal_path(self.a, b, self.slab, order=order, kind=kind, policy=self.policy)
                self.assert_valid(result)
                self.assertAlmostEqual(result.optical_length_m, sum(s.length_m*s.refractive_index for s in result.segments), places=13)
                self.assertLess(result.diagnostics["snell_residual"], 1e-10)
                self.assertLess(result.diagnostics["optical_consistency_error_m"], 1e-11)
                self.assertLess(result.diagnostics["root_phase_error_bound_rad"], self.policy.phase_tolerance_rad)

    def test_unit_index_order_zero_reduces_to_a_straight_segment(self):
        slab = replace(self.slab, wall_index=1.)
        a, b = np.array([-.2, .1, -.7]), np.array([.4, -.2, 1.105])
        result = mp.internal_path(a, b, slab, order=0)
        self.assert_valid(result)
        self.assertAlmostEqual(result.optical_length_m, math.sqrt(.6**2 + .3**2 + 1.805**2), places=13)
        for point in result.points_m[1:-1]:
            self.assertLess(np.linalg.norm(np.cross(point-a, b-a)), 1e-12)

    def test_tilted_geometry_rotates_actual_paths_without_changing_lengths(self):
        angle = .43
        Q = np.array([[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]])
        c = np.array([.2, .6, .5])
        slab = replace(self.slab, front_center_m=c, frame=Q)
        a, b = np.array([-.3, .1, -.7]), np.array([.4, -.2, 1.105])
        reference = mp.internal_path(a, b, self.slab, order=2)
        tilted = mp.internal_path(c+Q@a, c+Q@b, slab, order=2)
        self.assert_valid(tilted)
        self.assertAlmostEqual(reference.optical_length_m, tilted.optical_length_m, places=12)
        np.testing.assert_allclose(tilted.points_m, reference.points_m@Q.T+c, atol=1e-12)

    def test_envelope_endpoint_and_wall_index_derivatives_include_normal_limit(self):
        for b in ([0, 0, 1.105], [.4, -.2, 1.105]):
            result = mp.internal_path(self.a, b, self.slab, order=2)
            step = 1e-6
            for j in range(3):
                delta = np.eye(3)[j]*step
                numerical = (mp.internal_path(self.a+delta, b, self.slab, order=2).optical_length_m-mp.internal_path(self.a-delta, b, self.slab, order=2).optical_length_m)/(2*step)
                self.assertLess(abs(numerical-result.diagnostics["optical_gradient_source"][j]), 1e-8)
            numerical = (mp.internal_path(self.a, b, replace(self.slab, wall_index=1.8+step), order=2).optical_length_m-mp.internal_path(self.a, b, replace(self.slab, wall_index=1.8-step), order=2).optical_length_m)/(2*step)
            self.assertLess(abs(numerical-result.diagnostics["wall_geometric_length_m"]), 1e-8)

    def test_obstacle_crossing_is_rejected_on_individual_internal_segment(self):
        blocker = mp.FiniteSlab([0, 0, .03], np.eye(3), [.1, .1], .02, 2., slab_id="opaque")
        result = mp.internal_path(self.a, [0, 0, 1.105], self.slab, order=1, solids=(blocker,))
        self.assert_invalid(result, "unmodelled_solid_crossing")
        self.assertEqual(result.diagnostics["blocking_solid_id"], "opaque")

    def test_direct_bypass_tests_finite_solid_and_edge_contact(self):
        self.assert_invalid(mp.direct_path(self.a, [0, 0, 1.105], solids=(self.slab,)), "unmodelled_solid_crossing")
        self.assert_valid(mp.direct_path([2, 0, -.7], [2, 0, 1.105], solids=(self.slab,)))
        self.assert_invalid(mp.direct_path([.8, 0, -.7], [.8, 0, 1.105], solids=(self.slab,)), "boundary_transition")
        self.assert_invalid(mp.direct_path([0, 0, 0], [0, 0, 0]), "zero_length_segment")

    def test_reflection_image_length_and_finite_face_margin(self):
        face = mp.FiniteFace([0, 0, 0], np.eye(3), [.11, 1], side=1)
        a, b = [-.4, 0, 1], [.6, 0, 1]
        result = mp.reflected_path(a, b, face)
        self.assert_valid(result)
        np.testing.assert_allclose(result.points_m[1], [.1, 0, 0], atol=1e-15)
        self.assertAlmostEqual(result.optical_length_m, math.sqrt(5), places=14)
        self.assert_invalid(mp.reflected_path(a, b, replace(face, halfwidth_m=[.1, 1])), "boundary_transition")
        self.assert_invalid(mp.reflected_path(a, b, replace(face, halfwidth_m=[.09, 1])), "outside_finite_face")

    def test_reflection_side_grazing_and_interface_endpoints_are_rejected(self):
        face = mp.FiniteFace([0, 0, 0], np.eye(3), [2, 2], side=1)
        self.assert_invalid(mp.reflected_path([0, 0, -1], [1, 0, 1], face), "wrong_reflection_side")
        self.assert_invalid(mp.reflected_path([0, 0, 1], [1, 0, 0], face), "endpoint_on_interface")
        self.assert_invalid(mp.reflected_path([0, 0, 1e-6], [1, 0, 1e-6], face, policy=replace(self.policy, min_cosine=1e-5)), "grazing_transition")

    def test_reflection_on_slab_face_does_not_misclassify_intended_contact(self):
        face = self.slab.face("front")
        self.assert_valid(mp.reflected_path([-.2, 0, -.7], [.2, 0, -.7], face, solids=(self.slab,)))

    def test_single_use_solid_iterable_still_blocks_actual_reflected_segments(self):
        blocker = replace(self.slab, front_center_m=[0, 0, -.4], thickness_m=.02, slab_id="blocker")
        result = mp.reflected_path([-.2, 0, -.7], [.2, 0, -.7], self.slab.face("front"), solids=iter((blocker,)))
        self.assert_invalid(result, "unmodelled_solid_crossing")

    def test_selected_slab_id_cannot_hide_a_different_scene_solid(self):
        stale = replace(self.slab, front_center_m=[0, 0, .03], thickness_m=.02)
        with self.assertRaises(ValueError):
            mp.internal_path(self.a, [0, 0, 1.105], self.slab, solids=(stale,))

    def test_both_leg_reflection_matches_fixed_virtual_point_for_labelled_pairs(self):
        face = mp.FiniteFace([0, 0, 0], np.eye(3), [3, 3], side=1)
        p, q = np.array([.25, .2, 1.]), np.array([.25, .2, -1.])
        for x in np.linspace(-.6, .6, 13):
            t, r = np.array([x, 0, .5]), np.array([x+.12, 0, .6])
            lt, lr = mp.reflected_path(t, p, face), mp.reflected_path(r, p, face)
            self.assert_valid(lt)
            self.assert_valid(lr)
            self.assertAlmostEqual(lt.optical_length_m+lr.optical_length_m, np.linalg.norm(t-q)+np.linalg.norm(r-q), places=13)

    def test_declared_root_budget_exhaustion_is_invalid(self):
        result = mp.internal_path(self.a, [.6, .1, 1.105], self.slab, policy=replace(self.policy, max_root_iterations=1))
        self.assert_invalid(result, "root_not_converged")

    def test_path_table_ties_coefficients_and_includes_h2_both_legs(self):
        face = mp.FiniteFace([0, 0, 0], np.eye(3), [3, 3], side=1, face_id="mirror")
        entities = [mp.Entity("target", [.25, .2, 1.])]
        observations = [mp.Observation("o0", [0, 0, .5], [.12, 0, .6])]
        requests = [mp.PathRequest("direct", "target", mp.LegSpec("D"), mp.LegSpec("D"))]
        requests += list(mp.reflection_requests("target", "mirror"))
        table = mp.build_path_table("H2", entities, observations, requests, baseline_entity_ids=("target",), faces={"mirror": face})
        self.assertEqual(table.coefficient_ids, ("target",))
        self.assertEqual(len(table.rows), 4)
        self.assertTrue(all(row.valid for row in table.rows))
        self.assertEqual({row.family for row in table.rows}, {"D/D", "R/D", "D/R", "R/R"})
        frequencies = np.array([2.3e9, 3.1e9])
        B = mp.assemble_tied_columns(table, frequencies, np.ones((4, 2), complex))
        self.assertEqual(B.shape, (1, 2, 1))
        independent_sum = sum(np.exp(2j*np.pi*frequencies*row.optical_length_m/299792458.) for row in table.rows)
        np.testing.assert_allclose(B[0, :, 0], independent_sum, atol=1e-14)
        a, z = np.array([.3+.7j]), np.array([.2-.1j, .8+.4j])
        self.assertLess(abs(np.vdot(B.reshape(2, 1)@a, z)-np.vdot(a, B.reshape(2, 1).conj().T@z)), 1e-14)
        json.dumps(table.as_dict(), allow_nan=False)

    def test_hypothesis_semantics_and_duplicate_paths_are_enforced(self):
        entities = [mp.Entity("base", [0, 0, 1]), mp.Entity("extra", [.2, 0, 1])]
        observations = [mp.Observation("o", [0, 0, -.7], [.1, 0, -.7])]
        request = mp.PathRequest("new", "extra", mp.LegSpec("D"), mp.LegSpec("D"), role="extra_entity")
        for h in ("H0", "H2", "H3"):
            with self.subTest(h=h), self.assertRaises(ValueError):
                mp.build_path_table(h, entities, observations, [request], baseline_entity_ids=("base",))
        table = mp.build_path_table("H1", entities, observations, [request], baseline_entity_ids=("base",))
        self.assertEqual(table.coefficient_ids, ("extra",))
        with self.assertRaises(ValueError):
            mp.build_path_table("H1", entities, observations, [request, replace(request, request_id="duplicate")], baseline_entity_ids=("base",))

    def test_h3_wall_returns_share_wall_entity_and_invalid_rows_contribute_zero(self):
        entities = [mp.Entity("brick", None, kind="wall")]
        observations = [mp.Observation("legal", [0, 0, -.7], [0, 0, -.8]), mp.Observation("wrong", [0, 0, .2], [0, 0, -.8])]
        request = mp.PathRequest("return1", "brick", mp.LegSpec("W", "brick", 1), None, role="medium_alternative")
        table = mp.build_path_table("H3", entities, observations, [request], baseline_entity_ids=("brick",), slabs={"brick": self.slab})
        self.assertTrue(table.rows[0].valid)
        self.assertFalse(table.rows[1].valid)
        self.assertEqual(table.rows[1].family, "W")
        self.assertEqual(table.rows[1].as_dict()["tx_leg"]["order"], 1)
        B = mp.assemble_tied_columns(table, [3e9], np.ones((2, 1), complex))
        self.assertEqual(B[1, 0, 0], 0j)
        self.assertTrue(np.isfinite(B).all())

    def test_h0_can_be_refracted_and_h4_keeps_existing_entities_tied(self):
        entities = [mp.Entity("base", [0, 0, 1.105]), mp.Entity("extra", [.2, 0, 1.105])]
        observations = [mp.Observation("o0", [0, 0, -.7], [.1, 0, -.8])]
        c0, c1 = mp.LegSpec("C", "brick", 0), mp.LegSpec("C", "brick", 1)
        baseline = mp.PathRequest("baseline", "base", c0, c0)
        h0 = mp.build_path_table("H0", entities, observations, [baseline], baseline_entity_ids=("base",), slabs={"brick": self.slab})
        self.assertTrue(h0.rows[0].valid)
        self.assertEqual(h0.rows[0].family, "C/C")
        requests = [baseline, mp.PathRequest("new", "extra", c0, c0, "extra_entity"), mp.PathRequest("internal", "base", c1, c0, "medium_alternative")]
        h4 = mp.build_path_table("H4", entities, observations, requests, baseline_entity_ids=("base",), slabs={"brick": self.slab})
        self.assertTrue(all(row.valid for row in h4.rows))
        self.assertEqual(h4.coefficient_ids, ("base", "extra"))
        self.assertEqual([row.entity_id for row in h4.rows], ["base", "extra", "base"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
