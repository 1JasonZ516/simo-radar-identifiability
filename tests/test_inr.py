import unittest
import numpy as np
from simo_radar.inr import ComplexMLP, INRLoss, train_inr
from simo_radar.operators import PointKernel, RealProcessedOperator, real_stack

class INRTests(unittest.TestCase):
    def test_real_training_cannot_use_synthetic_protocol_or_unknown_evidence_type(self):
        from types import SimpleNamespace

        protocol = SimpleNamespace(_frozen=lambda: None, contract={"evidence_type": "synthetic"})
        config={'evidence_type':'real_measurement','fit_group_ids':['t1'],
                'selection_group_ids':['s1'],'max_steps':1}
        # Must reject before either loss can be evaluated.
        with self.assertRaises(ValueError):
            train_inr(None,None,config,protocol=protocol,
                      quadrature_check=lambda theta:{'passed':True})
        with self.assertRaises(ValueError):
            train_inr(None, None, config)
        for kind in (None,'real','synthetic-ish'):
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                train_inr(None,None,{'evidence_type':kind},protocol=protocol)

    def test_architecture_counts_and_encoding_derivative(self):
        self.assertEqual(ComplexMLP(2,16,0,11).parameter_count,626)
        self.assertEqual(ComplexMLP(3,16,0,11).parameter_count,642)
        for encoding in (0,1):
            net=ComplexMLP(2,5,encoding,11);x=np.array([[-.4,.1],[.2,.6]])
            val,jac=net.evaluate(x,with_input_jacobian=True)
            for k in range(2):
                delta=np.zeros_like(x);delta[:,k]=1e-6
                fd=(net.evaluate(x+delta)-net.evaluate(x-delta))/(2e-6)
                np.testing.assert_allclose(fd,jac[:,:,k],rtol=2e-7,atol=1e-9)

    def test_loss_requires_real_processed_target_and_metric(self):
        from types import SimpleNamespace
        net=ComplexMLP(2,3,0,11);x=np.zeros((2,2));op=SimpleNamespace(shape=(4,4))
        with self.assertRaises(ValueError):
            INRLoss(net,x,np.array([.5,.5]),op,np.ones(4,dtype=complex))
        with self.assertRaises(ValueError):
            INRLoss(net,x,np.array([.5,.5]),op,np.ones(4),lambdaH=.1,metric=np.eye(2,dtype=complex))

    def test_full_loss_including_h1_mixed_parameter_gradient(self):
        rng=np.random.default_rng(87);x=rng.uniform(-1,1,size=(9,2))
        nodes=np.c_[.2+.05*x[:,0], np.full(9,1.1), .55+.04*x[:,1]]
        tx=np.array([[0.,0.,.545],[.2,0.,.545],[.4,0.,.545]])
        rx=tx+np.array([.04,0.,.07]);rf=np.linspace(2.3e9,3.7e9,5)
        kernel=PointKernel(tx,rx,rf,nodes,weights=np.ones(9)/9,obs_chunk=4,node_chunk=3)
        T=rng.normal(size=(11,15))+1j*rng.normal(size=(11,15))
        E=np.diag(np.linspace(.7,1.6,22));E[0,12]=.2
        op=RealProcessedOperator(kernel,T,E)
        target=rng.normal(size=22)
        net=ComplexMLP(2,6,1,29);theta=net.parameters.copy();theta[-2:]+=[.1,-.2];net.parameters=theta
        for l1,l2,lh in [(0,0,0),(.03,0,0),(0,.02,0),(0,0,.05),(.03,.02,.05)]:
            loss=INRLoss(net,x,np.ones(9)/9,op,target,lambda1=l1,lambda2=l2,lambdaH=lh,metric=np.diag([1.,1.5625]))
            value,g,parts=loss.value_gradient(theta)
            direction=rng.normal(size=len(theta));direction/=np.linalg.norm(direction)
            errors=[]
            for step in (1e-4,1e-5,1e-6):
                fd=(loss.value_gradient(theta+step*direction)[0]-loss.value_gradient(theta-step*direction)[0])/(2*step)
                errors.append(abs(fd-g@direction)/max(abs(fd),abs(g@direction),1e-8))
            self.assertLess(min(errors),1e-5)
            self.assertAlmostEqual(value,sum(parts.values()),places=12)

    def test_training_executes_full_loss_and_keeps_selected_checkpoint(self):
        rng=np.random.default_rng(11);x=rng.uniform(-1,1,(12,2));nodes=np.c_[.3+.03*x[:,0],np.ones(12),.5+.03*x[:,1]]
        tx=np.array([[0.,0.,.545],[.1,0.,.545],[.2,0.,.545]]);rx=tx+[.03,0.,.07]
        op=RealProcessedOperator(PointKernel(tx,rx,np.linspace(2.3e9,3.7e9,5),nodes,weights=np.ones(12)/12))
        target=op.forward(real_stack(np.full(12,.4+.2j)));net=ComplexMLP(2,5,0,11)
        loss=INRLoss(net,x,np.ones(12)/12,op,target,lambda1=1e-4,lambda2=1e-6,lambdaH=1e-3,metric=np.eye(2))
        initial=loss.value_gradient(net.parameters)[0]
        out=train_inr(loss,loss,{'max_steps':70,'learning_rate':.01,'selection_every':10,'min_steps':100,'evidence_type':'synthetic'})
        self.assertLess(out['selected_loss'],initial*.2)
        self.assertEqual(out['steps_executed'],70)
        self.assertTrue(out['budget_exhausted'])
        self.assertIn('checkpoint_parameters',out)

    def test_initial_quadrature_failure_is_a_recorded_zero_step_run(self):
        rng=np.random.default_rng(8);x=rng.uniform(-1,1,(5,2));nodes=np.c_[.2+.02*x[:,0],np.ones(5),.5+.02*x[:,1]]
        tx=np.array([[0.,0.,.545]]);rx=tx+[.03,0.,.07]
        op=RealProcessedOperator(PointKernel(tx,rx,[2.5e9,3.1e9],nodes,weights=np.ones(5)/5))
        net=ComplexMLP(2,4,0,11);loss=INRLoss(net,x,np.ones(5)/5,op,np.ones(4))
        out=train_inr(loss,loss,{'max_steps':10,'evidence_type':'synthetic'},quadrature_check=lambda theta:{'passed':False,'prediction_relative_error':.1})
        self.assertTrue(out['failed']);self.assertEqual(out['steps_executed'],0)
        self.assertFalse(out['training_performed']);self.assertEqual(out['stop_reason'],'initial_quadrature_failed')

if __name__=='__main__':unittest.main()
