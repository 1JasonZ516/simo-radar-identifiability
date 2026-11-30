import unittest
import numpy as np
from simo_radar.continuous import Primitive,ContinuousOperator
from simo_radar.continuous_fit import fit_fixed_support

class ContinuousFitTests(unittest.TestCase):
    def test_recentered_full_varpro_refines_off_grid_point(self):
        tx=np.c_[np.linspace(-.1,.6,9),np.zeros(9),np.full(9,.545)]
        rx=tx+np.c_[np.linspace(.02,.12,9),np.zeros(9),np.tile([-.14,.0,.14],3)]
        rf=np.linspace(2.3e9,3.7e9,13);truth=Primitive('point',np.array([.24,1.1,.52]))
        reference=ContinuousOperator(tx,rx,rf,[truth]);y=reference.forward(np.array([.7+.2j]))
        initial=Primitive('point',truth.center+[.005,.005,-.003])
        out=fit_fixed_support(ContinuousOperator(tx,rx,rf,[initial]),y,
                             {'max_steps':100,'max_trials':250,'ridge':1e-10,'gradient_tolerance':1e-10})
        self.assertLess(np.linalg.norm(out['primitives'][0].center-truth.center),1e-5)
        self.assertLess(out['objective'],out['initial_objective']*1e-5)
        self.assertTrue(all(t['objective_after']<=t['objective_before'] for t in out['trace'] if t.get('accepted')))

if __name__=='__main__':unittest.main()
