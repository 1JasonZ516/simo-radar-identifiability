"""Independent numerical checks for the range and response-error claims."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from simo_radar import parallel_plane_sensitivity, projected_gram, schur_response_errors, worst_response_ratio
from simo_radar.synthetic import quick_start


class SensitivityTests(unittest.TestCase):
    def test_bounds_and_far_range_coefficient(self):
        rng = np.random.default_rng(43)
        b = rng.uniform(0.08, 0.9, size=9)
        w = rng.uniform(0.2, 2.0, size=b.size)
        for d in np.geomspace(0.15, 12.0, 41):
            r = parallel_plane_sensitivity(d, b, w)
            self.assertLessEqual(r.lower_fraction, r.fraction)
            self.assertLessEqual(r.fraction, r.upper_fraction)
        d = 5000.0
        r = parallel_plane_sensitivity(d, b, w)
        assert_allclose(r.fraction * d**4, np.average((b**2 - np.average(b**2, weights=w))**2, weights=w) / 64,
                        rtol=1e-7)
        self.assertLess(parallel_plane_sensitivity(1, [0.2, 0.2], [1, 3]).fraction, 1e-28)

    def test_real_projection_matches_explicit_fit(self):
        j = np.array([[1j, 0.5], [1, 3j], [-0.1j, 2], [0.7j, 3]])
        n = np.array([[1j, 2j], [0, 0], [1, 2], [0.5j, 1j]])
        jr = np.r_[j.real, j.imag]
        nr = np.r_[n.real, n.imag]
        residual = jr - nr @ np.linalg.lstsq(nr, jr, rcond=None)[0]
        assert_allclose(projected_gram(j, n), residual.T @ residual, atol=2e-13)
        assert_allclose(projected_gram(j, np.empty((len(j), 0))), jr.T @ jr)


class FidelityTests(unittest.TestCase):
    def test_schur_maps_match_direct_joint_refits(self):
        rng = np.random.default_rng(14)

        def samples(m, n):
            return rng.normal(size=(m, n)) + 1j*rng.normal(size=(m, n))

        af, bf, ah, bh = samples(12, 4), samples(12, 3), samples(8, 4), samples(8, 3)
        lam, mu = 0.12, 0.65
        x = samples(4, 1)[:, 0]
        fit = np.column_stack((af, bf))
        held = np.column_stack((ah, bh))
        penalty = np.diag([lam]*af.shape[1] + [mu]*bf.shape[1])
        coeff = np.linalg.solve(fit.conj().T @ fit + penalty, fit.conj().T @ af @ x)
        base = np.linalg.solve(af.conj().T @ af + lam*np.eye(af.shape[1]), af.conj().T @ af @ x)
        model = schur_response_errors(af, bf, ah, bh, scatter_penalty=lam, background_penalty=mu)
        assert_allclose(model.total @ x, held @ coeff - ah @ x, atol=2e-13)
        assert_allclose(model.increment @ x, held @ coeff - ah @ base, atol=2e-13)
        summary = model.evaluate(x)
        self.assertAlmostEqual(summary["total_error"]**2,
                               summary["baseline_error"]**2 + summary["background_increment"]**2 + summary["cross_term"])

    def test_certificate_and_singular_statuses(self):
        obs, err = np.diag([2.0, 1.0]), np.diag([3.0, 0.25])
        info, x = worst_response_ratio(obs, err)
        self.assertAlmostEqual(info["ratio"], 1.5)
        self.assertAlmostEqual(np.linalg.norm(err @ x) / np.linalg.norm(obs @ x), 1.5)
        self.assertEqual(worst_response_ratio(np.zeros((2, 2)), err)[0]["status"], "unbounded_zero_denominator")
        self.assertEqual(worst_response_ratio(np.diag([1.0, 1e-16]), err)[0]["status"], "numerically_unresolved_rank")


class SyntheticQuickStartTests(unittest.TestCase):
    def test_end_to_end(self):
        result = quick_start()
        self.assertEqual(result["scope"], "independent_synthetic")
        self.assertLess(result["image"]["relative_adjoint_error"], 1e-12)
        self.assertLess(result["image"]["strongest_peak_error_m"], 0.05)
        self.assertEqual(result["range"]["status"], "interior_candidate")
        self.assertLess(result["range"]["absolute_error_m"], 1e-7)
        self.assertLess(abs(result["clock"]["far_range_log_log_slope"] + 4.0), 0.005)
        self.assertEqual(result["fidelity"]["certificate_status"], "certified_on_fixed_support")


if __name__ == "__main__":
    unittest.main()
