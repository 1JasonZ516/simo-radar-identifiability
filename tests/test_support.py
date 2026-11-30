"""FP64 support contracts; independent dense references, no radar inputs.

Every test names a numerical bug it detects. Run with stdlib unittest.
"""
from __future__ import annotations

import importlib
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import LinearOperator

try:
    support = importlib.import_module("simo_radar.support")
except ModuleNotFoundError as exc:
    if exc.name not in {"phase3_impl", "simo_radar.support"}:
        raise
    support = None


def dense_log_density(r, c):
    return float(-0.5 * (r @ np.linalg.solve(c, r) + np.linalg.slogdet(c)[1]
                         + len(r) * np.log(2 * np.pi)))


def complex_design(phi):
    return np.block([[phi.real, -phi.imag], [phi.imag, phi.real]])


class SupportContracts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026112702)

    def api(self, name):
        self.assertIsNotNone(support, "Production support module is not implemented yet")
        self.assertTrue(hasattr(support, name), f"Missing production API: {name}")
        return getattr(support, name)

    def test_augmented_nonzero_prior_and_full_jacobian(self):
        # Omitting dP*c0 + P*dc0 or the second residual term must fail.
        solve = self.api("augmented_varpro")
        build = self.api("make_augmented_system")
        rng = self.rng
        n, d = 17, 5
        b0, b1 = rng.normal(size=(2, n, d))
        y, m0, m1 = rng.normal(size=(3, n))
        p0 = np.diag(np.linspace(0.4, 1.1, d))
        p1 = rng.normal(size=(d, d)) * 0.1
        c0, c1 = rng.normal(size=(2, d))
        x = rng.normal(size=(n, n))
        cov = x @ x.T / n + 0.2 * np.eye(n)
        white = lambda x: solve_triangular(np.linalg.cholesky(cov), x, lower=True)

        def state(t):
            return build(b0 + t * b1, y, whitener=white,
                         prior_factor=p0 + t * p1, prior_center=c0 + t * c1,
                         mean=m0 + t * m1)

        t = 0.13
        a, b = state(t)
        da = np.vstack([white(b1), p1])
        db = np.r_[-white(m1), p1 @ (c0 + t * c1) + (p0 + t * p1) @ c1]
        result = solve(a, b, da[None], db[None])
        eps = 1e-6
        plus, minus = solve(*state(t + eps)), solve(*state(t - eps))
        fd = (plus.residual - minus.residual) / (2 * eps)
        assert_allclose(result.jacobian[:, 0], fd, rtol=2e-7, atol=2e-8)
        assert_allclose(result.coefficient_jacobian[:, 0],
                        (plus.coefficients - minus.coefficients) / (2 * eps),
                        rtol=2e-7, atol=2e-8)
        assert_allclose(result.gradient[0], (plus.objective - minus.objective) / (2 * eps),
                        rtol=2e-7, atol=2e-8)
        self.assertLess(result.stationarity, 1e-12)
        self.assertGreater(np.linalg.norm(result.residual[-d:]), 0.1)
        self.assertEqual(result.rank, d)

    def test_varpro_rejects_rank_transition_without_silent_pseudoinverse(self):
        solve = self.api("augmented_varpro")
        with self.assertRaises(ValueError):
            solve(np.ones((5, 2)), np.arange(5.0))

    def test_varpro_prior_transport_preserves_prediction(self):
        solve = self.api("augmented_varpro")
        build = self.api("make_augmented_system")
        b = self.rng.normal(size=(11, 4)); y = self.rng.normal(size=11)
        p = np.diag([0.2, 0.4, 0.7, 1.2]); centre = self.rng.normal(size=4)
        t = np.array([[2., .1, 0, 0], [0, .4, .2, 0], [0, 0, 1.3, .1], [0, 0, 0, .7]])
        first = solve(*build(b, y, prior_factor=p, prior_center=centre))
        second = solve(*build(b @ t, y, prior_factor=p @ t,
                              prior_center=np.linalg.solve(t, centre)))
        assert_allclose(b @ first.coefficients, b @ t @ second.coefficients, atol=2e-12)
        self.assertAlmostEqual(first.objective, second.objective, places=11)

    def test_profile_common_baseline_and_nonzero_prior_offset(self):
        profile = self.api("profile_add")
        rng = self.rng
        n, p, d = 19, 6, 2
        old = rng.normal(size=(n, p)); new = rng.normal(size=(n, d)); r = rng.normal(size=n)
        omega = np.diag(np.linspace(.3, .8, p)); lam = np.diag([.4, .6])
        shift = rng.normal(size=p); x = rng.normal(size=(n, n))
        c = x @ x.T / n + .5 * np.eye(n)
        w = np.linalg.solve(c, np.eye(n))
        white = lambda z: solve_triangular(np.linalg.cholesky(c), z, lower=True)
        got = profile(r, old, new, whitener=white, old_precision=omega,
                      displacement=shift, candidate_precision=lam)
        ku = old.T @ w @ old + omega; cross = old.T @ w @ new
        gg = new.T @ w @ new + lam
        h = old.T @ w @ r - omega @ shift; bb = new.T @ w @ r
        coeff = np.linalg.solve(np.block([[ku, cross], [cross.T, gg]]), np.r_[h, bb])
        baseline = np.linalg.solve(ku, h)
        objective = lambda u, a: float((r-old@u-new@a) @ w @ (r-old@u-new@a)
                                      + (shift+u) @ omega @ (shift+u) + a @ lam @ a)
        base = objective(baseline, np.zeros(d)); joint = objective(coeff[:p], coeff[p:])
        initial = objective(np.zeros(p), np.zeros(d))
        assert_allclose(got.old_increment, coeff[:p], atol=2e-12)
        assert_allclose(got.candidate_coefficients, coeff[p:], atol=2e-12)
        self.assertAlmostEqual(got.profile_improvement, base-joint, places=11)
        self.assertAlmostEqual(got.point_improvement, initial-joint, places=11)
        self.assertAlmostEqual(got.common_baseline_descent, initial-base, places=11)
        self.assertGreater(got.common_baseline_descent, .01)

    def test_candidate_comparison_keeps_one_profile_baseline(self):
        compare = self.api("compare_profile_candidates")
        rng = self.rng
        r = rng.normal(size=9); d = rng.normal(size=(9, 3))
        candidates = {"first": rng.normal(size=(9, 2)), "second": rng.normal(size=(9, 2))}
        results = compare(r, d, candidates, old_precision=np.eye(3),
                          displacement=np.array([.3, -.2, .7]), candidate_precision=np.eye(2))
        self.assertEqual(set(results), set(candidates))
        self.assertAlmostEqual(results["first"].baseline_objective,
                               results["second"].baseline_objective, places=12)

    def test_complex_group_prox_uses_canonical_real_stack(self):
        prox = self.api("group_prox"); groups = self.api("complex_groups")(2)
        # a=(3+4j, 0+2j), threshold=1 => (.8*a0, .5*a1).
        result = prox(np.array([3., 0., 4., 2.]), 1., groups)
        assert_allclose(result, [2.4, 0., 3.2, 1.], atol=1e-14)
        with self.assertRaises(ValueError):
            prox(np.ones(3), 1., [np.array([0, 1]), np.array([1, 2])])

    def test_group_solver_matches_independent_closed_form_with_prior_centre(self):
        solve = self.api("group_sparse_solve"); groups = self.api("complex_groups")(2)
        z = np.array([3., -.2, 4., .1]); centre = np.array([.5, .7, -.1, .2])
        mu, lam = .4, .8
        weights = np.array([1., 1.5])
        v = (z + mu * centre) / (1 + mu)
        expected = v.copy()
        for group, weight in zip(groups, weights):
            expected[group] *= max(0., 1-lam*weight/((1+mu)*np.linalg.norm(v[group])))
        result = solve(np.eye(4), z, groups=groups, regularization=lam, ridge=mu,
                       prior_center=centre, weights=weights, max_iterations=100, tolerance=1e-11)
        assert_allclose(result.coefficients, expected, atol=2e-10)
        self.assertTrue(result.status.criterion_met)
        self.assertLess(result.kkt_residual, 1e-10)

    def test_group_matrix_free_backtracking_and_kkt(self):
        solve = self.api("group_sparse_solve"); groups = self.api("complex_groups")(3)
        a = self.rng.normal(size=(14, 6)) * 4; z = self.rng.normal(size=14)
        op = LinearOperator(a.shape, matvec=lambda x: a @ x, rmatvec=lambda x: a.T @ x,
                            dtype=np.float64)
        result = solve(op, z, groups=groups, regularization=.5, ridge=.2,
                       initial_lipschitz=.01, max_iterations=3000, tolerance=1e-9)
        self.assertTrue(result.status.criterion_met)
        self.assertGreater(result.costs["backtracking_rejections"], 0)
        self.assertLess(result.kkt_residual, 1e-7)

    def test_group_last_iteration_can_converge_and_reach_budget(self):
        solve = self.api("group_sparse_solve")
        result = solve(np.eye(2), np.array([3., 4.]), regularization=0.,
                       initial_lipschitz=1., max_iterations=1, tolerance=1e-12)
        self.assertTrue(result.status.criterion_met)
        self.assertTrue(result.status.budget_exhausted)
        self.assertEqual(result.status.stop_reason, "criterion_met")

    def test_structured_covariance_and_woodbury_match_dense_solve_logdet(self):
        cls = self.api("DiagonalLowRankCovariance"); wood = self.api("WoodburyCovariance")
        rng = self.rng; n = 31
        d = np.linspace(.2, 1.8, n); u = rng.normal(size=(n, 3)) * .2
        v = rng.normal(size=(n, 5)); v[:, 1] = 0.
        rhs = rng.normal(size=(n, 4))
        base = cls(d, u); dense0 = np.diag(d) + u @ u.T
        cov = wood(base, v); dense = dense0 + v @ v.T
        assert_allclose(base.solve(rhs), np.linalg.solve(dense0, rhs), rtol=2e-12, atol=2e-12)
        assert_allclose(cov.solve(rhs), np.linalg.solve(dense, rhs), rtol=2e-12, atol=2e-12)
        self.assertAlmostEqual(cov.logdet(), np.linalg.slogdet(dense)[1], places=11)
        self.assertLess(np.linalg.norm(dense @ cov.solve(rhs)-rhs)/np.linalg.norm(rhs), 1e-12)

    def test_structured_solve_does_not_erase_signal_by_subtractive_cancellation(self):
        cls = self.api("DiagonalLowRankCovariance")
        covariance = cls(np.array([1e-16]), np.ones((1, 1)))
        # Actual covariance rounds to [[1]], whose solution is exactly 1.
        assert_allclose(covariance.solve(np.ones(1)), [1.], rtol=1e-13, atol=0.)

    def test_woodbury_solve_does_not_erase_signal_by_subtractive_cancellation(self):
        cls = self.api("DiagonalLowRankCovariance"); wood = self.api("WoodburyCovariance")
        covariance = wood(cls(np.array([1e-16])), np.ones((1, 1)))
        assert_allclose(covariance.solve(np.ones(1)), [1.], rtol=1e-13, atol=0.)

    def test_streaming_gram_does_not_erase_low_rank_covered_information(self):
        stream = self.api("streaming_gram")
        result = stream([(np.ones((1, 2)), np.array([1e-16]), np.ones((1, 1)), np.ones(1))])
        assert_allclose(result.gram, np.ones((2, 2)), rtol=1e-13, atol=0.)
        assert_allclose(result.rhs, np.ones(2), rtol=1e-13, atol=0.)
        self.assertAlmostEqual(result.quadratic, 1., places=13)

    def test_large_unreliable_structured_case_raises_instead_of_reporting_zero(self):
        cls = self.api("DiagonalLowRankCovariance"); stream = self.api("streaming_gram")
        # n=513 exceeds the documented 512-row bounded dense safety fallback.
        n = 513; diagonal = np.full(n, 1e-16); u = np.eye(n); r = np.ones(n)
        with self.assertRaises(ArithmeticError):
            cls(diagonal, u).solve(r)
        with self.assertRaises(ArithmeticError):
            stream([(np.ones((n, 2)), diagonal, u, r)])

    def test_streamed_structured_gram_preserves_cross_chunk_covariance(self):
        stream = self.api("streaming_gram")
        rng = self.rng; n, d = 37, 7
        b = rng.normal(size=(n, d)); diagonal = np.linspace(.3, 1.1, n)
        u = rng.normal(size=(n, 3)) * .3; r = rng.normal(size=n)
        c = np.diag(diagonal) + u @ u.T
        for chunk in [1, 5, 37]:
            chunks = ((b[i:i+chunk], diagonal[i:i+chunk], u[i:i+chunk], r[i:i+chunk])
                      for i in range(0, n, chunk))
            got = stream(chunks)
            assert_allclose(got.gram, b.T @ np.linalg.solve(c, b), rtol=2e-12, atol=2e-12)
            assert_allclose(got.rhs, b.T @ np.linalg.solve(c, r), rtol=2e-12, atol=2e-12)
            self.assertAlmostEqual(got.quadratic, r @ np.linalg.solve(c, r), places=11)
            self.assertAlmostEqual(got.base_logdet, np.linalg.slogdet(c)[1], places=11)
            self.assertEqual(got.n_rows, n)

    def test_sbl_gamma_over_two_and_canonical_groups_match_dense_posterior(self):
        posterior = self.api("sbl_posterior"); covariance = self.api("DiagonalLowRankCovariance")
        rng = self.rng; n, q = 13, 3
        phi = rng.normal(size=(n, q)) + 1j*rng.normal(size=(n, q))
        b = complex_design(phi); r = rng.normal(size=2*n)
        diagonal = np.linspace(.2, 1., 2*n); u = rng.normal(size=(2*n, 2))*.1
        gamma = np.array([.8, 0., 1.7]); variance = np.r_[gamma/2, gamma/2]
        g = np.diag(variance); c0 = np.diag(diagonal)+u@u.T; c = c0+b@g@b.T
        got = posterior(b, r, covariance(diagonal, u), gamma)
        assert_allclose(got.mean, g@b.T@np.linalg.solve(c, r), atol=2e-12)
        assert_allclose(got.covariance, g-g@b.T@np.linalg.solve(c, b)@g, atol=2e-12)
        self.assertAlmostEqual(got.log_evidence, dense_log_density(r, c), places=10)
        self.assertEqual(got.mean[1], 0.)
        self.assertEqual(got.mean[q+1], 0.)

    def test_covariance_fallback_cost_is_carried_into_posterior_report(self):
        posterior = self.api("sbl_posterior"); cls = self.api("DiagonalLowRankCovariance")
        base=cls(np.array([1e-16]),np.ones((1,1)))
        result=posterior(np.array([[1.,0.]]),np.ones(1),base,np.array([1.]))
        self.assertIn("covariance_cost_delta",result.costs)
        self.assertEqual(result.costs["covariance_cost_delta"]["dense_fallback_factorizations"],1)
        self.assertEqual(result.costs["covariance_cost_delta"]["dense_fallback_solve_calls"],1)

    def test_sbl_gram_likelihood_rejects_unresolved_quadratic_cancellation(self):
        posterior = self.api("sbl_posterior"); cls = self.api("DiagonalLowRankCovariance")
        # C=1, r=1 has quadratic 1; Gram subtraction 1e16-1e16 loses it.
        with self.assertRaises(ArithmeticError):
            posterior(np.array([[1.,0.]]),np.ones(1),cls(np.array([1e-16])),np.array([2.]))

    def test_sbl_coordinate_cancellation_keeps_last_valid_state(self):
        solve = self.api("sbl_coordinate_solve"); cls = self.api("DiagonalLowRankCovariance")
        b=np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])
        result=solve(b,np.zeros(2),cls(np.ones(2)),initial_gamma=1e12,max_sweeps=1)
        self.assertFalse(result.status.criterion_met)
        self.assertEqual(result.status.stop_reason,"numerical_failure_retained_last_valid_state")
        assert_allclose(result.gamma,[1e12,1e12],rtol=0.,atol=0.)

    def test_streamed_sbl_matches_direct_sbl(self):
        stream = self.api("streaming_gram"); post = self.api("sbl_posterior_from_gram")
        direct = self.api("sbl_posterior"); cls = self.api("DiagonalLowRankCovariance")
        rng = self.rng; n, d = 43, 8
        b = rng.normal(size=(n,d)); r = rng.normal(size=n); diag = np.linspace(.4,1.2,n)
        u = rng.normal(size=(n,2))*.1; gamma = np.array([.4,0.,1.,.2])
        stats = stream((b[i:i+7],diag[i:i+7],u[i:i+7],r[i:i+7]) for i in range(0,n,7))
        got, ref = post(stats, gamma), direct(b,r,cls(diag,u),gamma)
        assert_allclose(got.mean,ref.mean,atol=2e-12)
        assert_allclose(got.covariance,ref.covariance,atol=2e-12)
        self.assertAlmostEqual(got.log_evidence,ref.log_evidence,places=11)

    def test_non_circular_negative_initial_derivative_retains_positive_global_maximum(self):
        update = self.api("maximize_sbl_block")
        got = update(np.diag([100.,1.]),np.array([0.,10.]))
        self.assertTrue(got.verified)
        self.assertLess(got.derivative_at_zero,0.)
        self.assertAlmostEqual(got.u,48.49489689636808,places=8)
        self.assertAlmostEqual(got.score,42.79544258630239,places=10)
        self.assertEqual(len(got.stationary_points),2)
        self.assertLess(max(got.root_residuals),1e-8)

    def test_sbl_block_rank_one_zero_and_inconsistent_null(self):
        update = self.api("maximize_sbl_block")
        self.assertAlmostEqual(update(np.diag([2.,0.]),np.array([3.,0.])).u,1.75,places=13)
        self.assertEqual(update(np.zeros((2,2)),np.zeros(2),old_u=5.).u,0.)
        with self.assertRaises(ValueError):
            update(np.diag([2.,0.]),np.array([3.,1.]))
        with self.assertRaises(ValueError):
            update(np.diag([-1.,2.]),np.ones(2))

    def test_sbl_block_proper_complex_special_case(self):
        update = self.api("maximize_sbl_block")
        s, qc = 1.7, 2.3-1.1j
        got = update(2*s*np.eye(2),2*np.array([qc.real,qc.imag]))
        self.assertAlmostEqual(2*got.u,(abs(qc)**2-s)/s**2,places=12)

    def test_sbl_block_random_all_roots_against_independent_dense_covariance(self):
        update = self.api("maximize_sbl_block")
        rng = self.rng
        for _ in range(80):
            k = 10**rng.uniform(-3,3,size=2)
            h = np.sqrt(k)*rng.normal(size=2)*10**rng.uniform(-.4,1.2)
            rotation = np.linalg.qr(rng.normal(size=(2,2)))[0]
            got = update(rotation@np.diag(k)@rotation.T,rotation@h,old_u=.03)
            self.assertTrue(got.verified)
            upper = max(0.,float(np.max((h*h-k)/(k*k))))
            grid = np.r_[0., np.geomspace(max(upper*1e-13,1e-16),upper,1001)] if upper>0 else np.array([0.])
            # Dense 2D Gaussian law using C0=diag(1/k), B=I, r=C0*h.
            c0 = np.diag(1/k); r = h/k; base = dense_log_density(r,c0)
            ref = max(dense_log_density(r,c0+v*np.eye(2))-base for v in grid)
            self.assertGreaterEqual(got.score+1e-7,ref)
            self.assertGreaterEqual(got.increment,-1e-10)

    def test_duplicate_total_sbl_variance_has_identical_evidence(self):
        post = self.api("sbl_posterior"); cls = self.api("DiagonalLowRankCovariance")
        phi = self.rng.normal(size=(7,1))+1j*self.rng.normal(size=(7,1))
        b = complex_design(np.c_[phi,phi]); r=self.rng.normal(size=14)
        vals=[post(b,r,cls(np.ones(14)),np.array([g,1.7-g])).log_evidence
              for g in [0.,.1,.8,1.7]]
        self.assertLess(max(vals)-min(vals),1e-11)

    def test_sbl_last_sweep_criterion_and_budget_are_independent(self):
        solve = self.api("sbl_coordinate_solve"); cls = self.api("DiagonalLowRankCovariance")
        result = solve(np.eye(2),np.zeros(2),cls(np.ones(2)),initial_gamma=.2,
                       max_sweeps=1,score_tolerance=1.,coordinate_tolerance=1e-12)
        self.assertTrue(result.status.criterion_met)
        self.assertTrue(result.status.budget_exhausted)
        self.assertEqual(result.status.stop_reason,"criterion_met")
        self.assertEqual(result.status.iterations,1)
        assert_allclose(result.gamma,[0.],atol=1e-14)

    def test_sbl_budget_is_not_a_convergence_claim(self):
        solve = self.api("sbl_coordinate_solve"); cls = self.api("DiagonalLowRankCovariance")
        result = solve(np.eye(2),np.array([3.,4.]),cls(np.ones(2)),initial_gamma=.2,
                       max_sweeps=1,score_tolerance=0.,coordinate_tolerance=0.)
        self.assertFalse(result.status.criterion_met)
        self.assertTrue(result.status.budget_exhausted)
        self.assertEqual(result.status.stop_reason,"budget_exhausted")

    def test_sbl_fixed_model_coordinate_evidence_is_monotone(self):
        solve = self.api("sbl_coordinate_solve"); cls = self.api("DiagonalLowRankCovariance")
        rng=self.rng; b=rng.normal(size=(17,6)); r=rng.normal(size=17)*2
        got=solve(b,r,cls(np.linspace(.3,1.2,17)),initial_gamma=.3,max_sweeps=30,
                  score_tolerance=1e-9,coordinate_tolerance=1e-9)
        self.assertTrue(np.all(np.diff(got.history)>=-1e-9))
        self.assertEqual(got.costs["gram_assemblies"],1)
        variance=np.r_[got.gamma/2,got.gamma/2]
        dense=np.diag(np.linspace(.3,1.2,17))+(b*variance)@b.T
        self.assertAlmostEqual(got.log_evidence,dense_log_density(r,dense),places=10)
        self.assertIn(got.status.stop_reason,{"criterion_met","budget_exhausted"})

    def test_zero_budget_preserves_start_and_explicit_status(self):
        solve = self.api("sbl_coordinate_solve"); cls = self.api("DiagonalLowRankCovariance")
        got=solve(np.eye(2),np.zeros(2),cls(np.ones(2)),initial_gamma=.2,max_sweeps=0)
        assert_allclose(got.gamma,[.2])
        self.assertFalse(got.status.criterion_met)
        self.assertTrue(got.status.budget_exhausted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
