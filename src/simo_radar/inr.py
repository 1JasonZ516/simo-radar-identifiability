"""V4-N03/N06 NumPy FP64 reference: a complex MLP and complete training loss.

Input-derivative regularization uses a mixed input/parameter reverse pass, not a
field-Jacobian-only test. No pretrained model or observation-domain network is used.
"""
import time
import numpy as np
from .operators import real_stack, complex_unstack

class ComplexMLP:
    def __init__(self,input_dim=2,width=16,encoding_levels=0,seed=11):
        self.input_dim=int(input_dim);self.width=int(width);self.encoding_levels=int(encoding_levels);self.seed=int(seed)
        if self.input_dim not in (2,3) or self.width<1 or self.encoding_levels<0:raise ValueError('Invalid architecture.')
        din=self.input_dim*(1+2*self.encoding_levels);dims=[din,width,width,width,2]
        rng=np.random.default_rng(seed);arrays=[];self.shapes=[]
        for i,(a,b) in enumerate(zip(dims[:-1],dims[1:])):
            W=rng.uniform(-np.sqrt(6/(a+b)),np.sqrt(6/(a+b)),size=(b,a))
            if i==3:W*=.01
            bias=np.zeros(b);arrays.extend([W,bias]);self.shapes.extend([W.shape,bias.shape])
        self.parameters=np.concatenate([a.ravel() for a in arrays]);self.parameter_count=len(self.parameters)

    def arrays(self,theta=None):
        t=self.parameters if theta is None else np.asarray(theta,dtype=float)
        if t.shape!=(self.parameter_count,) or not np.all(np.isfinite(t)):raise ValueError('Invalid network parameters.')
        out=[];off=0
        for s in self.shapes:
            size=int(np.prod(s));out.append(t[off:off+size].reshape(s));off+=size
        return out

    def encode(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.input_dim or not np.all(np.isfinite(x)):raise ValueError('Invalid object coordinates.')
        vals=[x];der=[np.broadcast_to(np.eye(self.input_dim),(len(x),self.input_dim,self.input_dim))]
        for level in range(self.encoding_levels):
            w=2*np.pi*2**level
            vals.extend((np.sin(w*x),np.cos(w*x)))
            der.extend((np.cos(w*x)[:,:,None]*w*np.eye(self.input_dim)[None,:,:],
                        -np.sin(w*x)[:,:,None]*w*np.eye(self.input_dim)[None,:,:]))
        return np.concatenate(vals,axis=1),np.concatenate(der,axis=1)

    def _forward(self,x,theta):
        h,jh=self.encode(x);arr=self.arrays(theta);cache=[]
        for layer in range(4):
            W,b=arr[2*layer:2*layer+2];z=h@W.T+b;jz=np.einsum('nid,oi->nod',jh,W)
            if layer<3:
                out=np.tanh(z);d1=1-out*out;jo=d1[:,:,None]*jz
            else:out=z;jo=jz;d1=None
            cache.append((h,jh,z,jz,out,d1,W));h,jh=out,jo
        return h,jh,cache

    def evaluate(self,x,theta=None,with_input_jacobian=False):
        out,jac,_=self._forward(x,theta)
        return (out,jac) if with_input_jacobian else out

    def vjp(self,x,value_cotangent,jacobian_cotangent=None,theta=None):
        out,jac,cache=self._forward(x,theta)
        gh=np.asarray(value_cotangent,dtype=float)
        gj=np.zeros_like(jac) if jacobian_cotangent is None else np.asarray(jacobian_cotangent,dtype=float)
        if gh.shape!=out.shape or gj.shape!=jac.shape:raise ValueError('Wrong cotangent shapes.')
        grads=[]
        for layer in reversed(range(4)):
            h,jh,z,jz,y,d1,W=cache[layer]
            if layer<3:
                d2=-2*y*d1
                gz=gh*d1+np.sum(gj*jz,axis=-1)*d2
                gjz=gj*d1[:,:,None]
            else:gz=gh;gjz=gj
            gW=gz.T@h+np.einsum('nod,nid->oi',gjz,jh);gb=gz.sum(axis=0)
            grads[0:0]=[gW,gb]
            gh=gz@W;gj=np.einsum('nod,oi->nid',gjz,W)
        return np.concatenate([g.ravel() for g in grads])

class INRLoss:
    def __init__(self,network,coordinates,measure_weights,real_operator,target,
                 lambda1=1e-4,lambda2=1e-6,lambdaH=0.,epsilon=1e-6,metric=None,amplitude_scale=1.):
        if any(np.iscomplexobj(x) for x in (coordinates,measure_weights,target)) or (metric is not None and np.iscomplexobj(metric)):
            raise ValueError('INRLoss expects explicitly real coordinates, weights, processed target and metric.')
        self.network=network;self.coordinates=np.asarray(coordinates,dtype=float)
        self.weights=np.asarray(measure_weights,dtype=float);self.operator=real_operator
        self.target=np.asarray(target,dtype=float);self.lambda1=float(lambda1);self.lambda2=float(lambda2);self.lambdaH=float(lambdaH)
        self.epsilon=float(epsilon);self.amplitude_scale=float(amplitude_scale)
        n=len(self.coordinates);d=network.input_dim
        if self.weights.shape!=(n,) or np.any(self.weights<0) or not np.all(np.isfinite(self.weights)) or not np.isclose(self.weights.sum(),1.):
            raise ValueError('Regularization uses normalized positive physical/reference measure weights.')
        if real_operator.shape!=(len(self.target),2*n) or self.target.ndim!=1 or not np.all(np.isfinite(self.target)):
            raise ValueError('Real observation/field dimensions do not match.')
        if min(self.lambda1,self.lambda2,self.lambdaH)<0 or self.epsilon<=0 or self.amplitude_scale<=0:raise ValueError('Invalid loss scales.')
        if metric is None:
            if self.lambdaH:raise ValueError('Physical tangent/volume metric must be explicit for H1 regularization.')
            metric=np.eye(d)
        self.metric=np.array(np.broadcast_to(metric,(n,d,d)),dtype=float,copy=True)
        if not np.allclose(self.metric,self.metric.transpose(0,2,1)) or np.min(np.linalg.eigvalsh(self.metric))<=0:
            raise ValueError('The physical gradient metric must be symmetric positive definite.')

    def value_gradient(self,theta):
        u,jac=self.network.evaluate(self.coordinates,theta,True)
        z=u[:,0]+1j*u[:,1]
        pred=self.operator.forward(real_stack(z*self.amplitude_scale));res=pred-self.target
        nobs=len(self.target);mag2=np.sum(u*u,axis=1);smooth=np.sqrt(mag2+self.epsilon**2)
        metric_j=np.einsum('njd,ndk->njk',jac,self.metric)
        parts={'data':float(res@res/(2*nobs)),
               'l1':float(self.lambda1*np.sum(self.weights*(smooth-self.epsilon))),
               'l2':float(self.lambda2/2*np.sum(self.weights*mag2)),
               'h1':float(self.lambdaH/2*np.einsum('n,njd,njd->',self.weights,jac,metric_j))}
        gfield=complex_unstack(self.operator.adjoint(res/nobs))*self.amplitude_scale
        gu=np.stack((gfield.real,gfield.imag),axis=1)
        gu+=(self.lambda1*self.weights/smooth+self.lambda2*self.weights)[:,None]*u
        gj=self.lambdaH*self.weights[:,None,None]*metric_j
        grad=self.network.vjp(self.coordinates,gu,gj,theta)
        total=sum(parts.values())
        if not np.isfinite(total) or not np.all(np.isfinite(grad)):raise FloatingPointError('Nonfinite full INR loss/gradient.')
        return total,grad,parts

def train_inr(fit_loss,selection_loss,config,*,protocol=None,quadrature_check=None,checkpoint_callback=None):
    """Full-batch Adam reference with selection checkpoints and honest stop states.

    No final-evaluation argument exists. Real use requires a bound FrozenProtocol
    plus a quadrature callback; this module does not authorize any data loading.
    """
    domain=config.get('evidence_type')
    if domain not in ('synthetic','real_measurement'):
        raise ValueError('Training requires an explicit synthetic or real_measurement evidence domain.')
    if protocol is not None:
        protocol._frozen()
        if protocol.contract['evidence_type']!=domain:
            raise ValueError('Training evidence domain differs from the frozen protocol.')
    if domain=='real_measurement':
        if protocol is None:raise ValueError('Real training requires frozen F0.')
        protocol._frozen()
        for group in config.get('fit_group_ids',[]):
            if protocol.access(group,'scene_fit')['evidence_type']!='real_measurement':
                raise ValueError('Real fit groups require a real measurement protocol.')
        for group in config.get('selection_group_ids',[]):
            if protocol.access(group,'model_selection')['evidence_type']!='real_measurement':
                raise ValueError('Real selection groups require a real measurement protocol.')
        if not config.get('fit_group_ids') or not config.get('selection_group_ids') or quadrature_check is None:
            raise ValueError('Real training requires explicit groups and deployed quadrature checks.')
    max_steps=int(config.get('max_steps',2000));lr=float(config.get('learning_rate',1e-3));every=int(config.get('selection_every',25))
    if max_steps<1 or every<1 or lr<=0:raise ValueError('Invalid optimization configuration.')
    beta1,beta2=config.get('betas',[.9,.999]);eps=float(config.get('adam_epsilon',1e-8))
    clip=float(config.get('gradient_clip',10));patience=int(config.get('patience',8));min_steps=int(config.get('min_steps',100))
    improve=float(config.get('selection_relative_improvement',1e-4));gtol=float(config.get('gradient_tolerance',1e-8))
    theta=fit_loss.network.parameters.copy();m=np.zeros_like(theta);v=np.zeros_like(theta)
    initial,_,_=fit_loss.value_gradient(theta);best,_,_=selection_loss.value_gradient(theta)
    best_theta=theta.copy();best_m=m.copy();best_v=v.copy();best_step=0;stale=0;trace=[];checks=[]
    t0=time.perf_counter();reason='budget_exhausted';criterion=False;steps=0;failed=False
    if quadrature_check is not None:
        ck=quadrature_check(theta);checks.append({'step':0,**ck})
        if not ck.get('passed'):
            failed=True;reason='initial_quadrature_failed'
    for step in (range(0) if failed else range(1,max_steps+1)):
        value,grad,parts=fit_loss.value_gradient(theta);norm=float(np.linalg.norm(grad))
        if norm<=gtol:
            criterion=True;reason='gradient_tolerance';break
        used=grad*min(1.,clip/max(norm,np.finfo(float).tiny))
        m=beta1*m+(1-beta1)*used;v=beta2*v+(1-beta2)*used*used
        theta=theta-lr*(m/(1-beta1**step))/(np.sqrt(v/(1-beta2**step))+eps);steps=step
        row={'step':step,'loss_before_update':value,'gradient_norm_before_clip':norm,**parts}
        if quadrature_check is not None and step%int(config.get('quadrature_every',100))==0:
            ck=quadrature_check(theta);checks.append({'step':step,**ck})
            if not ck.get('passed'):
                reason='quadrature_failed';failed=True;trace.append(row);break
        if step%every==0 or step==max_steps:
            score,_,_=selection_loss.value_gradient(theta);row['selection_loss']=score
            if score<best-improve*max(abs(best),np.finfo(float).tiny):
                best=score;best_theta=theta.copy();best_m=m.copy();best_v=v.copy();best_step=step;stale=0
                if checkpoint_callback:checkpoint_callback(step,theta,m,v,score)
            else:stale+=1
            if step>=min_steps and stale>=patience:
                reason='selection_patience';trace.append(row);break
        trace.append(row)
    if quadrature_check is not None:
        ck=quadrature_check(best_theta);checks.append({'step':best_step,'selected_checkpoint':True,**ck})
        if not ck.get('passed'):
            if not failed:reason='selected_quadrature_failed'
            failed=True
    final,grad,parts=fit_loss.value_gradient(theta)
    criterion=bool(criterion or np.linalg.norm(grad)<=gtol)
    if criterion and not failed:reason='gradient_tolerance'
    return {'training_performed':bool(steps>0),'initial_loss':initial,'last_loss':final,'selected_loss':best,
            'selected_step':best_step,'steps_executed':steps,'criterion_met':criterion,
            'budget_exhausted':bool(steps>=max_steps),'stop_reason':reason,'failed':failed,
            'elapsed_seconds':time.perf_counter()-t0,'trace':trace,'quadrature_checks':checks,
            'checkpoint_parameters':best_theta,'checkpoint_m':best_m,'checkpoint_v':best_v,
            'last_parameters':theta,'last_m':m,'last_v':v,'last_gradient_norm':float(np.linalg.norm(grad)),
            'parameter_count':len(theta),'evidence_type':config.get('evidence_type')}
