"""AR-04 regressions for physical measure and independent forward amplitude."""
import unittest

import numpy as np

from simo_radar.operators import PointKernel
from simo_radar.prediction_adapter import IntegratedScene, cell_measure, coherent_adapters


class AdapterContracts(unittest.TestCase):
    def test_density_measure_is_applied_once(self):
        weights=cell_measure([[0,.05,.2],[0,.2],[.5,.6]])
        np.testing.assert_allclose(weights,[.001,.003])
        nodes=np.array([[0.,.6,.5],[.2,.65,.6]])
        tx=np.array([[-.3,0.,.54],[.7,0.,.54]])
        rx=tx+np.array([.1,0.,0.])
        rf=np.array([2.3e9,3.7e9])
        rho=np.array([1+2j,3-4j])
        scene=IntegratedScene.from_density(nodes,rho,weights)
        np.testing.assert_allclose(scene.predict(tx,rx,rf),
                                   PointKernel(tx,rx,rf,nodes,weights).forward(rho))
        self.assertFalse(scene.q.flags.writeable)

    def test_single_scatterer_complex_scale_and_cf(self):
        a=np.array([[2-3j],[-1+4j],[.5-2j],[1+1j]])
        source=np.array([.05-.04j])
        q,cf,diag=coherent_adapters(a,a@source,2)
        np.testing.assert_allclose(q,source)
        np.testing.assert_allclose(diag,np.sum(abs(a)**2,axis=0))
        self.assertTrue(np.all((0<=cf)&(cf<=1)))

    def test_unobservable_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"Unidentifiable"):
            coherent_adapters(np.c_[np.ones(2),np.zeros(2)],np.ones(2),2)


if __name__=="__main__":
    unittest.main()
