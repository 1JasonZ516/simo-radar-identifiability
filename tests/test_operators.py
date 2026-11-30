"""Independent physical and discrete-operator contracts (synthetic data only)."""
import unittest
import numpy as np
from scipy.linalg import solve_triangular

from simo_radar.operators import (
    PointKernel, RealProcessedOperator, SupportedWhitener,
    real_stack, complex_unstack, real_design, rf_from_bins,
)


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261127)
        self.tx = np.array([[0., 0., .545], [.1, 0., .545], [.2, 0., .545]])
        self.rx = self.tx + np.array([[.04, 0., .07], [-.03, 0., -.07], [.1, 0., 0.]])
        self.p = np.array([[.2, .8, .5], [.5, 1.2, .6], [.7, .9, .4]])
        self.f = np.array([2.3e9, 2.71e9, 3.7e9])
        self.h = np.exp(1j * self.rng.normal(size=(3, 3)))

    def test_physical_rf_fractional_delay_not_digital_delay(self):
        fs, n = 4e9, 4000
        bins = np.array([303, 888, 1607]); nu = rf_from_bins(bins, fs, n)
        t = np.arange(n) / fs; tau = .137e-9
        amp = np.array([.8, .6, 1.2]); phase = np.array([.2, -.7, 1.1])
        signal = np.sum(amp[:, None] * np.cos(2*np.pi*nu[:, None]*(t-tau) + phase[:, None]), axis=0)
        actual = np.fft.rfft(signal)[bins] / (n/2)
        expected = amp * np.exp(-1j*phase) * np.exp(2j*np.pi*nu*tau)
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
        wrong = amp*np.exp(-1j*phase)*np.exp(-2j*np.pi*(bins*fs/n)*tau)
        self.assertGreater(np.linalg.norm(actual-wrong)/np.linalg.norm(actual), .1)

    def test_chunked_forward_adjoint_against_independent_matrix(self):
        w = np.array([.2, .3, .5]); a = self.rng.normal(size=3)+1j*self.rng.normal(size=3)
        z = self.rng.normal(size=9)+1j*self.rng.normal(size=9)
        expected = np.empty((9, 3), complex)
        for m in range(3):
            for k in range(3):
                for q in range(3):
                    rt = np.linalg.norm(self.p[q]-self.tx[m]); rr = np.linalg.norm(self.p[q]-self.rx[m])
                    expected[m*3+k, q] = self.h[m,k]*w[q]/(rt*rr)*np.exp(2j*np.pi*self.f[k]*(rt+rr)/299792458.)
        op = PointKernel(self.tx, self.rx, self.f, self.p, weights=w, transfer=self.h, obs_chunk=2, node_chunk=2)
        np.testing.assert_allclose(op.forward(a), expected@a, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(op.adjoint(z), expected.conj().T@z, rtol=1e-13, atol=1e-13)
        self.assertLess(abs(np.vdot(op.forward(a),z)-np.vdot(a,op.adjoint(z))), 1e-12)
        self.assertLessEqual(op.stats['max_kernel_elements'], 4)

    def test_non_circular_real_whitening_transpose(self):
        op = PointKernel(self.tx, self.rx, self.f, self.p, transfer=self.h)
        T = self.rng.normal(size=(7,9))+1j*self.rng.normal(size=(7,9))
        raw = self.rng.normal(size=(14,14)); cov = raw@raw.T + np.diag(np.linspace(.7,2.,14))
        chol = np.linalg.cholesky(cov); E = solve_triangular(chol, np.eye(14), lower=True)
        p = RealProcessedOperator(op, processing=T, real_whitener=E)
        x = self.rng.normal(size=6); y = self.rng.normal(size=14)
        dense = E @ real_design(T @ op.dense_reference())
        np.testing.assert_allclose(p.forward(x), dense@x, atol=2e-12)
        np.testing.assert_allclose(p.adjoint(y), dense.T@y, atol=2e-12)
        self.assertLess(abs(np.dot(p.forward(x),y)-np.dot(x,p.adjoint(y))), 2e-12)

    def test_supported_covariance_checks_removed_directions(self):
        w = SupportedWhitener.from_covariance(np.diag([1.,2.,0.]))
        self.assertEqual(w.rank, 2)
        w.check_supported(np.array([1.,1.,0.]))
        with self.assertRaises(ValueError): w.check_supported(np.array([1.,1.,1.]))
        np.testing.assert_allclose(w.matrix@np.diag([1.,2.,0.])@w.matrix.T, np.eye(2), atol=1e-14)

    def test_real_whitener_cannot_silently_accept_complex_coordinates(self):
        op=PointKernel(self.tx,self.rx,self.f,self.p)
        with self.assertRaises(ValueError):
            RealProcessedOperator(op,real_whitener=np.eye(18,dtype=complex))
        with self.assertRaises(ValueError):
            SupportedWhitener.from_covariance(np.array([[1,1j],[-1j,2]]))

    def test_invalid_positions_and_original_bins(self):
        with self.assertRaises(ValueError): rf_from_bins(np.array([0,2000]))
        with self.assertRaises(ValueError): PointKernel(self.tx, self.rx, self.f, self.tx[:1]).forward(np.ones(1))
        with self.assertRaises(ValueError): complex_unstack(np.ones(3))
        x = np.array([1+2j, 3-4j]); np.testing.assert_array_equal(complex_unstack(real_stack(x)), x)

if __name__ == '__main__': unittest.main()
