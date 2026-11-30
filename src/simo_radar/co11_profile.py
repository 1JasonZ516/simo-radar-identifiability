"""CO-07 to CO-13. Frozen real scoring, bounded clock/gain, separated audit."""
from dataclasses import dataclass
import heapq

import numpy as np
from scipy.optimize import brentq

from .operators import real_stack


def physical_mean(background, foreground):
    b,s=np.asarray(background,complex),np.asarray(foreground,complex)
    if b.shape!=s.shape or b.ndim!=3 or not all(np.isfinite(a).all() for a in (b,s)):
        raise ValueError("Frozen background and foreground must share a finite physical coordinate")
    return b+s


def stored_coordinate_mean(background, foreground, q, qhat):
    """Invertible CO-07 adapter for r=z/qhat-b. No projection is undone."""
    mu=physical_mean(background,foreground)
    q,qhat=np.asarray(q,complex),np.asarray(qhat,complex)
    if (q.shape!=(mu.shape[-1],) or qhat.shape!=q.shape or np.any(qhat==0)
            or not np.isfinite(q).all() or not np.isfinite(qhat).all()):
        raise ValueError("Invertible common packet factors required")
    return mu*(q/qhat)-background


class FrozenRealMetric:
    """One fixed real map. Blocks mix each complex sample's Re and Im."""
    def __init__(self, shape, *, blocks=None, matrix=None, diagonal=None):
        self.shape=tuple(shape)
        if sum(x is not None for x in (blocks,matrix,diagonal))!=1:
            raise ValueError("Supply exactly one fixed scoring transform")
        n=int(np.prod(shape))
        self.blocks=self.matrix=self.diagonal=None
        if blocks is not None:
            if np.iscomplexobj(blocks):
                raise ValueError("CO-09 needs a real scoring operator")
            self.blocks=np.array(np.broadcast_to(blocks,self.shape+(2,2)),float,copy=True)
            self.norm=float(np.linalg.svd(self.blocks,compute_uv=False).max())
            value=self.blocks
        elif diagonal is not None:
            if np.iscomplexobj(diagonal):
                raise ValueError("CO-09 needs a real scoring operator")
            self.diagonal=np.array(np.broadcast_to(diagonal,(2*n,)),float,copy=True)
            self.norm=float(np.max(abs(self.diagonal)))
            value=self.diagonal
        else:
            if np.iscomplexobj(matrix):
                raise ValueError("CO-09 needs a real scoring operator")
            self.matrix=np.array(matrix,float,copy=True)
            if self.matrix.ndim!=2 or self.matrix.shape[1]!=2*n:
                raise ValueError("Wrong real scoring matrix width")
            self.norm=float(np.linalg.norm(self.matrix,ord=2))
            value=self.matrix
        if not np.all(np.isfinite(value)) or not np.isfinite(self.norm) or self.norm<=0:
            raise ValueError("Uninformative or nonfinite transform")
        value.setflags(write=False)

    def apply(self,z):
        if z.shape!=self.shape:
            raise ValueError("Wrong packet axes for the frozen scoring transform")
        if self.diagonal is not None:
            return self.diagonal*real_stack(z.ravel())
        if self.matrix is not None:
            return self.matrix@real_stack(z.ravel())
        v=np.stack((z.real,z.imag),axis=-1)
        q=np.einsum("...ij,...j->...i",self.blocks,v)
        return np.r_[q[...,0].ravel(),q[...,1].ravel()]


@dataclass(frozen=True)
class ClockDiskPolicy:
    lag_bounds_s: tuple[float,float]
    radius_max: float
    null_gain_floor: float
    min_observation_energy: float
    rank_rtol: float
    normalized_sse_gap: float
    initial_cells: int
    max_objective_evaluations: int

    def __post_init__(self):
        lo,hi=self.lag_bounds_s
        numeric=[lo,hi,self.radius_max,self.null_gain_floor,self.min_observation_energy,
                 self.rank_rtol,self.normalized_sse_gap]
        if (not np.isfinite(numeric).all() or not lo<hi or hi-lo>=1e-6
                or not 0<=self.null_gain_floor<self.radius_max
                or self.min_observation_energy<0 or not 0<self.rank_rtol<1
                or not 0<self.normalized_sse_gap<1 or self.initial_cells<1
                or self.max_objective_evaluations<self.initial_cells+2):
            raise ValueError("CO11 requires finite frozen bounds, rank, search and energy rules")


def disk_lsq(B,u,radius,rank_rtol):
    U,s,V=np.linalg.svd(B,full_matrices=False)
    if len(s)!=2 or s[0]==0 or s[1]<=rank_rtol*s[0]:
        return None
    ut=U.T@u
    gram=s*s
    h=s*ut
    beta=ut/s
    lam=0.
    if np.linalg.norm(beta)>radius:
        hi=np.nextafter(np.linalg.norm(h)/radius,np.inf)
        # Solve in relative singular-value units so xtol does not imply a physical gain tolerance.
        scale=max(hi,s[0]**2,np.finfo(float).tiny)
        norm_error=lambda l:np.linalg.norm(h/(gram+l*scale))-radius
        lam=scale*brentq(norm_error,0.,hi/scale,xtol=np.finfo(float).tiny,
                         rtol=8*np.finfo(float).eps)
        beta=h/(gram+lam)
        beta*=min(1.,radius/np.linalg.norm(beta))
    beta=V.T@beta
    beta*=min(1.,radius/max(np.linalg.norm(beta),np.finfo(float).tiny))
    r=u-B@beta
    h_actual=B.T@u
    gram_actual=B.T@B+lam*np.eye(2)
    defect=h_actual-gram_actual@beta
    sse=float(r@r)
    u2=float(u@u)
    # Upper bound the dual quadratic using the actual stationarity defect.
    smallest=float(np.linalg.eigvalsh(gram_actual)[0])
    eps=np.finfo(float).eps
    m_lower=smallest-32*eps*np.linalg.norm(gram_actual,2)
    dual=0.
    if m_lower>0:
        upper=float(2*h_actual@beta-beta@gram_actual@beta+defect@defect/m_lower)
        roundoff=128*eps*max(len(u),1)*(u2+abs(upper)+lam*radius**2)
        dual=min(sse,max(0.,u2-upper-lam*radius**2-roundoff))
    scale=max(np.linalg.norm(h_actual),np.linalg.norm(gram_actual@beta),np.finfo(float).tiny)
    return beta,{"sse":sse,"dual_sse_lower":dual,"gain_condition":float(s[0]/s[-1]),
                 "gamma_disk_active":bool(lam>0),"lambda":float(lam),
                 "relative_stationarity":float(np.linalg.norm(defect)/scale),
                 "relative_complementarity":float(abs(lam*(beta@beta-radius**2))/max(u2,np.finfo(float).tiny))}


def _bounded_search(u,mu,bins,metric,policy,foreground=None):
    f=np.asarray(bins,float)*1e6
    f_ref=(f[0]+f[-1])*0.5
    w=2*np.pi*(f-f_ref)
    den=float(u@u)
    template_length=float(np.linalg.norm(mu.ravel()))
    if not np.isfinite(den) or den<=policy.min_observation_energy:
        return {"status":"C_NO_INFORMATION","absolute_sse":None,"denominator":den if np.isfinite(den) else None},{}
    if template_length==0:
        return {"status":"C_NULL_PREDICTION","absolute_sse":den,"denominator":den},{}
    lipschitz=float(policy.radius_max*metric.norm*np.linalg.norm((w*mu).ravel()))
    lipschitz*=1+64*np.finfo(float).eps
    points={}
    best=None
    lo,hi=policy.lag_bounds_s
    mat=lambda x:np.column_stack((metric.apply(x),metric.apply(1j*x)))

    def inspect(t):
        nonlocal best
        if t not in points:
            ph=np.exp(1j*w*t)
            v=ph*mu
            fit=disk_lsq(mat(v),u,policy.radius_max,policy.rank_rtol)
            row={"lag_s":t,"time_boundary_hit":bool(t in (lo,hi))}
            if fit is not None:
                beta,diag=fit
                g=complex(*beta)*np.exp(-2j*np.pi*f_ref*t)
                row.update(diag,gamma_real_imag=[g.real,g.imag])
                inner_ok=diag["relative_stationarity"]<=1e-9 and diag["relative_complementarity"]<=1e-9
                row["numerical_inner_gate_passed"]=inner_ok
                if inner_ok and (best is None or row["sse"]<best["sse"]):
                    best=row
            points[t]=row
        return points[t]

    def cell(a,b):
        t=(a+b)*.5
        d=inspect(t).get("dual_sse_lower",0.)
        return max(0.,np.sqrt(d)-lipschitz*max(t-a,b-t))**2,a,b

    inspect(lo)
    inspect(hi)
    bounds=np.linspace(lo,hi,policy.initial_cells+1)
    heap=[cell(float(a),float(b)) for a,b in zip(bounds[:-1],bounds[1:],strict=True)]
    heapq.heapify(heap)
    while best is not None and (best["sse"]-heap[0][0])>policy.normalized_sse_gap*den:
        if len(points)+2>policy.max_objective_evaluations:
            break
        lower,a,b=heapq.heappop(heap)
        mid=(a+b)*.5
        if mid in (a,b):
            heapq.heappush(heap,(lower,a,b))
            break
        heapq.heappush(heap,cell(a,mid))
        heapq.heappush(heap,cell(mid,b))
    audit={"evaluations":list(points.values()),"objective_budget":policy.max_objective_evaluations,
           "lipschitz_residual_norm_per_s":lipschitz,"gain_gauge":"original positive ADC digital frequency"}
    out={"status":"C_RANK_OR_INNER_KKT_UNRESOLVED","absolute_sse":None,"denominator":den,
         "C_NMSE":None,"C_NRMSE":None}
    if best is None:
        return out,audit
    gap=max(0.,best["sse"]-heap[0][0])/den
    t=best["lag_s"]
    gamma=complex(*best["gamma_real_imag"])
    phase=np.exp(2j*np.pi*f*t)
    v=phase*mu
    B=mat(v)
    # Lag column expressed per ns; record scaling to interpret weak rank.
    J=np.column_stack((B,metric.apply((2j*np.pi*1e-9*f)*v*gamma)))
    Us,s,_=np.linalg.svd(J,full_matrices=False)
    rank=int(np.count_nonzero(s>s[0]*policy.rank_rtol))
    target_rel=None
    if foreground is not None:
        tar=mat(phase*gamma*foreground)
        norm=np.linalg.norm(tar)
        if norm:
            target_rel=float(np.linalg.norm(tar-Us[:,:rank]@(Us[:,:rank].T@tar))/norm)
    competitive=sorted((a,b) for lb,a,b in heap if lb<=best["sse"]+policy.normalized_sse_gap*den)
    merged=[]
    for a,b in competitive:
        if merged and a<=merged[-1][1]:
            merged[-1][1]=b
        else:
            merged.append([a,b])
    audit|={"best_numeric_record":best,"competitive_lag_intervals_s":merged,
            "scaled_nuisance_singular_values":s.tolist(),"scaled_nuisance_rank":rank,
            "lag_column_units":"per ns","target_tangent_relative_after_nuisance_projection":target_rel}
    out|={"absolute_sse":best["sse"],"normalized_search_gap":gap,
          "bound_kind":"numeric lower bound incl. explicit FP64 allowance"}
    if gap>policy.normalized_sse_gap:
        return out | {"status":"C_SEARCH_UNRESOLVED"},audit
    if abs(gamma)<=policy.null_gain_floor or rank<3:
        return out | {"status":"C_NULL_LIKE_OR_WEAK_TIMING"},audit
    nmse=best["sse"]/den
    return out|{"status":"C_VALUE_IDENTIFIED_NUISANCE_AMBIGUOUS" if len(merged)>1 else "C_VALUE_IDENTIFIED",
                "C_NMSE":nmse,"C_NRMSE":float(np.sqrt(nmse))},audit


def profile_c(observation, frozen_background, frozen_scene, bins, metric, policy):
    """Compute C and the background control; return aggregate and audit separately."""
    mu=physical_mean(frozen_background,frozen_scene)
    z=np.asarray(observation,complex)
    bins=np.asarray(bins)
    if (z.shape!=mu.shape or not np.isfinite(z).all() or mu.shape[:2]!=(4,57)
            or bins.shape!=(z.shape[-1],) or len(bins)<2 or not np.issubdtype(bins.dtype,np.integer)
            or bins[0]<300 or bins[-1]>1700 or np.any(np.diff(bins)<=0)
            or metric.shape!=mu.shape):
        raise ValueError("C requires original bins, all four periods and fixed 57 Rx")
    u=metric.apply(z)
    result,case=_bounded_search(u,mu,bins,metric,policy,np.asarray(frozen_scene,complex))
    blank,control=_bounded_search(u,np.asarray(frozen_background,complex),bins,metric,policy)
    full_sse=result["absolute_sse"]
    bg_sse=blank["absolute_sse"]
    return (result|{"background_only_status":blank["status"],
                    "background_only_SSE":bg_sse,
                    "signed_delta_SSE":bg_sse-full_sse if full_sse is not None and bg_sse is not None else None,
                    "background_only_normalized_search_gap":blank.get("normalized_search_gap"),
                    "real_nuisance_dimension":3,
                    "endpoint":"C","may_activate_access":False},
            {"C_full":case,"C_background_only":control})
