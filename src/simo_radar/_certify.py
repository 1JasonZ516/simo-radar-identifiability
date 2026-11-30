"""Perturbation certificates on predetermined finite supports, in original ratio coordinates."""
import numpy as np


def gram(a, b):
    return a.conj().T @ b


def hermitian(a):
    return (a + a.conj().T) / 2


def worst(numerator, denominator, *, exact_zero_denominator=False):
    """Stable positive-definite quotient; near-null directions require independent proof."""
    n, d = hermitian(numerator), hermitian(denominator)
    if exact_zero_denominator:
        if np.any(d):
            raise ValueError("structural zero certificate contradicted by supplied denominator")
        return {"status": "unbounded_zero_denominator" if np.any(n) else "no_nonzero_observations"}, None
    val, vectors = np.linalg.eigh(d)
    scale = max(float(val[-1]), np.finfo(float).tiny)
    cut = 128*np.finfo(float).eps*len(val)*scale
    if val[0] < -cut:
        return {"status": "indefinite_denominator", "denominator_spectrum":val.tolist()}, None
    if val[0] <= cut:
        return {"status": "numerically_unresolved_rank", "denominator_spectrum":val.tolist()}, None
    whitening = vectors/np.sqrt(val)
    ev, q = np.linalg.eigh(hermitian(whitening.conj().T@n@whitening))
    x = whitening@q[:,-1]
    nx, dx = n@x, d@x
    residual = float(np.linalg.norm(nx-ev[-1]*dx)/
                     max(np.linalg.norm(nx)+abs(ev[-1])*np.linalg.norm(dx),np.finfo(float).tiny))
    if residual > 1e-6 or ev[-1] < -1e-12:
        return {"status": "numerically_unresolved_residual", "residual":residual}, None
    return {"status": "certified_on_fixed_support", "ratio":float(np.sqrt(max(ev[-1],0))),
            "denominator_condition":float(val[-1]/val[0]), "generalized_residual":residual,
            "denominator_spectrum":val.tolist()},x


def same_vector(v, a, b, d):
    """Residual terms b, d refer to the same input v and denominator a."""
    norm = float(np.linalg.norm(a@v))
    if not norm > 0:
        return {"status":"zero_observation", "observed_norm":norm}
    bv, dv = b@v, d@v
    base = float(np.linalg.norm(bv)/norm)
    delta = float(np.linalg.norm(dv)/norm)
    total = float(np.linalg.norm(bv+dv)/norm)
    cross = float(2*np.vdot(bv,dv).real/norm**2)
    if abs(total**2-base**2-delta**2-cross) > 2e-12*max(1.,total**2,base**2,delta**2):
        raise ArithmeticError("same-vector interference identity")
    return {"status":"evaluated", "observed_norm":norm, "baseline_error":base,
            "background_increment":delta, "total_error":total, "cross_term":cross}


def structural_controls():
    # Equal columns produce an exact cancellation vector without a numerical rank choice.
    a=np.array([[1.,1.],[2.,2.]])
    d0=np.array([[1.,1.]])
    d1=np.array([[1.,2.]])
    z=np.array([1.,-1.])
    q=np.array([.5,.5])
    assert np.array_equal(a@z, np.zeros(2)) and np.array_equal(d0@z, np.zeros(1))
    assert np.array_equal(d1@z, np.array([-1.]))
    s0,_=worst(np.ones((1,1)), np.zeros((1,1)), exact_zero_denominator=True)
    s1,_=worst(np.zeros((1,1)), np.zeros((1,1)), exact_zero_denominator=True)
    near=np.diag([1.,1.e-30])
    s2,_=worst(np.eye(2),near)
    assert s2["status"]=="numerically_unresolved_rank"
    return {"common_null_exact":{"status":"finite_on_quotient", "ratio":float(np.linalg.norm(d0@q)/np.linalg.norm(a@q))},
            "violated_null_containment":{"status":"unbounded", "numerator_null_norm":float(np.linalg.norm(d1@z))},
            "whole_zero_nonzero_numerator":s0, "whole_zero_both":s1, "numerical_near_zero":s2}
