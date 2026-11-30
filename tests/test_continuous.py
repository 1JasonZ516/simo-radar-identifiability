import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from simo_radar.continuous import Primitive, ContinuousOperator

class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.tx=np.array([[0.,0.,.545],[.2,0.,.545],[.4,0.,.545]])
        self.rx=self.tx+np.array([[.1,0.,.07],[-.05,0.,-.07],[.03,0.,.14]])
        self.rf=np.array([2.3e9,2.9e9,3.7e9])
        self.R=Rotation.from_rotvec([.1,-.04,.07]).as_matrix()@np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    def primitives(self):
        return [Primitive('point',np.array([.3,1.1,.55])),
                Primitive('segment',np.array([.2,1.,.55]),lengths=[.13],direction=[.1,.1,1.]),
                Primitive('panel',np.array([.3,1.2,.55]),frame=self.R,lengths=[.31,.22]),
                Primitive('curved_panel',np.array([.3,1.2,.55]),frame=self.R,lengths=[.31,.22],bend_m=.018)]
    def test_measure_and_geometry_derivatives(self):
        for p in self.primitives():
            for convention in ('integrated','density'):
                q=p.quadrature(10,convention)
                if convention=='integrated':self.assertAlmostEqual(float(np.sum(q['weights'])),1.,places=12)
                for k in range(p.nparams):
                    d=np.eye(p.nparams)[k];h=2e-6
                    plus=p.updated(h*d).quadrature(10,convention);minus=p.updated(-h*d).quadrature(10,convention)
                    np.testing.assert_allclose((plus['nodes']-minus['nodes'])/(2*h),q['node_jacobian'][k],rtol=2e-6,atol=1e-9)
                    np.testing.assert_allclose((plus['weights']-minus['weights'])/(2*h),q['weight_jacobian'][k],rtol=2e-6,atol=1e-9)
                    if q['normals'] is not None:
                        np.testing.assert_allclose((plus['normals']-minus['normals'])/(2*h),q['normal_jacobian'][k],rtol=2e-6,atol=1e-9)
    def test_complete_operator_gradient_with_nonzero_modes(self):
        rng=np.random.default_rng(29)
        for primitive in self.primitives():
            modes=('constant','frequency') if primitive.kind in ('point','segment') else ('constant','sum_angle','angle_product','frequency')
            op=ContinuousOperator(self.tx,self.rx,self.rf,[primitive],order=16,spatial_modes=1,angular_modes=modes,obs_chunk=2)
            a=rng.normal(size=op.shape[1])+1j*rng.normal(size=op.shape[1])
            d=rng.normal(size=primitive.nparams)*.1;h=1e-6
            plus=op.with_primitives([primitive.updated(h*d)]).forward(a)
            minus=op.with_primitives([primitive.updated(-h*d)]).forward(a)
            fd=(plus-minus)/(2*h);exact=op.jvp(d,a)
            self.assertLess(np.linalg.norm(fd-exact)/np.linalg.norm(fd),2e-6)
            z=rng.normal(size=9)+1j*rng.normal(size=9)
            self.assertLess(abs(np.vdot(op.forward(a),z)-np.vdot(a,op.adjoint(z))),2e-11)
            self.assertAlmostEqual(float(np.real(np.vdot(z,exact))),float(d@op.vjp(z,a)),places=8)
    def test_quadrature_refinement_prediction_and_geometry(self):
        p=self.primitives()[-1];a=np.array([1.+.2j]);d=np.linspace(-.1,.1,p.nparams)
        records=[]
        for order in (8,16,32):
            op=ContinuousOperator(self.tx,self.rx,self.rf,[p],order=order)
            records.append((op.forward(a),op.jvp(d,a)))
        for k in (0,1):
            self.assertLess(np.linalg.norm(records[1][k]-records[2][k])/np.linalg.norm(records[2][k]),1e-5)
    def test_no_angular_normal_is_invented_for_point(self):
        with self.assertRaises(ValueError):ContinuousOperator(self.tx,self.rx,self.rf,[self.primitives()[0]],angular_modes=('sum_angle',))

if __name__=='__main__':unittest.main()
