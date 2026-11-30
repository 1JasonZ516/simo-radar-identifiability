"""Re-centred local-chart fixed-support VarPro reference optimizer.

Full augmented residual derivatives are used. This is a bounded-memory small
support reference, not a global solution or a large-dictionary SBL replacement.
"""
import time
import numpy as np
from .operators import real_stack,real_design,complex_unstack
from .support import augmented_varpro

def _scales(primitives):
    values=[]
    for p in primitives:
        if p.kind=='point':values.extend([.01]*3)
        elif p.kind=='segment':values.extend([.01]*3+[np.pi/180]*2+[.1])
        else:values.extend([.01]*3+[np.pi/180]*3+[.1,.1]+([.01] if p.kind=='curved_panel' else []))
    return np.asarray(values)

def _updated(op,step,bounds):
    primitives=[];off=0
    for p in op.primitives:
        cur=p.updated(step[off:off+p.nparams]);off+=p.nparams
        if bounds is not None and (np.any(cur.center<bounds[0]) or np.any(cur.center>bounds[1])):
            raise ValueError('Candidate centre lies outside the declared domain.')
        primitives.append(cur)
    return op.with_primitives(primitives)

def _profile(op,target,E,ridge,prior_center,derivatives,max_elements):
    N,C=op.shape;P=op.nparams
    if (2*N+2*C)*(2*C)*(P if derivatives else 1)>max_elements:
        raise MemoryError('Reference augmented Jacobian cap reached; use streamed production adapter.')
    complex_A=np.column_stack([op.forward(e.astype(complex)) for e in np.eye(C)])
    B=real_design(complex_A);z=real_stack(target)
    if E is not None:B=E@B;z=E@z
    prior=np.sqrt(ridge)*np.eye(2*C)
    A=np.vstack([B,prior]);b=np.r_[z,prior@prior_center]
    if not derivatives:return augmented_varpro(A,b)
    dAs=[]
    for direction in np.eye(P):
        d_complex=np.column_stack([op.jvp(direction,e.astype(complex)) for e in np.eye(C)])
        dB=real_design(d_complex)
        if E is not None:dB=E@dB
        dAs.append(np.vstack([dB,np.zeros_like(prior)]))
    return augmented_varpro(A,b,np.stack(dAs),np.zeros((P,len(b))))

def fit_fixed_support(operator,target,config,*,real_whitener=None,prior_center=None):
    """No target labels enter; real execution belongs behind the protocol loader.

    Only smooth direct-path cells and fixed transfer/statistics are supported.
    Geometry trials re-centre the rotation/tangent chart after every accepted step.
    A small step without the scaled gradient criterion is explicitly stalled.
    """
    t=time.perf_counter();op=operator;y=np.asarray(target,dtype=complex)
    if y.shape!=(op.shape[0],):raise ValueError('Observation shape mismatch.')
    if real_whitener is not None and np.iscomplexobj(real_whitener):
        raise ValueError('The processed whitener must be explicitly real.')
    E=None if real_whitener is None else np.asarray(real_whitener,dtype=float)
    if E is not None and E.shape[1]!=2*len(y):raise ValueError('Real whitener shape mismatch.')
    c0=np.zeros(2*op.shape[1]) if prior_center is None else np.asarray(prior_center,float)
    ridge=float(config.get('ridge',1e-6))
    if ridge<0 or not np.isfinite(ridge):raise ValueError('Invalid physical ridge prior.')
    limit=int(config.get('max_reference_elements',20_000_000));steps=int(config.get('max_steps',100));trials=int(config.get('max_trials',200))
    tol=float(config.get('gradient_tolerance',1e-6));damping=float(config.get('initial_damping',1e-3))
    if steps<1 or trials<1 or tol<0 or damping<=0:raise ValueError('Invalid optimizer configuration.')
    bounds=config.get('center_bounds_m');bounds=None if bounds is None else np.asarray(bounds,dtype=float)
    if bounds is not None and (bounds.shape!=(2,3) or np.any(bounds[0]>=bounds[1])):raise ValueError('Invalid domain bounds.')
    scales=_scales(op.primitives);trace=[];accepted=0;trial=0;criterion=False;reason='budget_exhausted'
    counts={'forward_calls':0,'adjoint_calls':0,'jvp_calls':0,'vjp_calls':0,'kernel_evaluations':0,'max_kernel_elements':0}
    def account(cur):
        for key in counts:
            if key=='max_kernel_elements':counts[key]=max(counts[key],int(cur.stats[key]))
            else:counts[key]+=int(cur.stats[key])
            cur.stats[key]=0
    current=_profile(op,y,E,ridge,c0,True,limit);account(op);initial=current.objective
    while accepted<steps and trial<trials:
        J=current.jacobian*scales[None,:];g=J.T@current.residual
        norm=float(np.linalg.norm(g,np.inf))
        if norm<=tol:criterion=True;reason='scaled_gradient_tolerance';break
        system=np.vstack([J,np.sqrt(damping)*np.eye(op.nparams)])
        step=np.linalg.lstsq(system,np.r_[-current.residual,np.zeros(op.nparams)],rcond=None)[0]
        if np.linalg.norm(step)>2.:step*=2./np.linalg.norm(step)
        if np.linalg.norm(step*scales)<float(config.get('step_floor_mixed_units',1e-12)):
            reason='stalled_small_step';break
        trial+=1;event={'trial':trial,'accepted_steps_before':accepted,'objective_before':current.objective,
                        'scaled_gradient_inf':norm,'damping':damping,'inner_stationarity':current.stationarity}
        try:
            candidate=_updated(op,scales*step,bounds)
            value=_profile(candidate,y,E,ridge,c0,False,limit);account(candidate)
            accept=value.objective < current.objective and value.objective <= current.objective+1e-4*float(g@step)
            event.update(accepted=bool(accept),objective_after=value.objective)
            if accept:
                op=candidate;accepted+=1;damping=max(damping/2,1e-12)
                current=_profile(op,y,E,ridge,c0,True,limit);account(op)
            else:damping=min(damping*10,1e14)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:
            event.update(accepted=False,objective_after=None,rejection=type(e).__name__+': '+str(e));damping=min(damping*10,1e14)
        trace.append(event)
        if damping>=1e14:reason='stalled_damping';break
    finalgrad=float(np.linalg.norm((current.jacobian*scales).T@current.residual,np.inf))
    criterion=bool(criterion or finalgrad<=tol)
    if criterion:reason='scaled_gradient_tolerance'
    prediction=op.forward(complex_unstack(current.coefficients));account(op)
    return {'primitives':op.primitives,'coefficients':complex_unstack(current.coefficients),'prediction':prediction,
            'initial_objective':initial,'objective':current.objective,'criterion_met':criterion,
            'budget_exhausted':bool(accepted>=steps or trial>=trials),'stop_reason':reason,
            'accepted_steps':accepted,'trials':trial,'scaled_gradient_inf':finalgrad,'inner_stationarity':current.stationarity,
            'trace':trace,'operator_calls':counts,'elapsed_seconds':time.perf_counter()-t,
            'scope':'Fixed-support smooth free-space local VarPro reference; no global optimum claim.'}
