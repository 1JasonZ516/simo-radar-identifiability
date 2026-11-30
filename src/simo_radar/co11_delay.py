"""CO-14 to CO-17. Candidate-independent circular features and one packet clock."""
from dataclasses import dataclass
from itertools import permutations
from math import factorial

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .b0_training import C0, DF, N, compressed


def matched_envelope(spectrum, response, original_bins, *, fft_length):
    """Fixed matched response statistic on the entire circular digital period."""
    z,h=np.asarray(spectrum,complex),np.asarray(response,complex)
    bins=np.asarray(original_bins)
    if (z.ndim!=3 or z.shape!=h.shape or z.shape[0]!=4 or z.shape[-1]!=len(bins)
            or bins.ndim!=1 or len(bins)<2 or not np.issubdtype(bins.dtype,np.integer)
            or bins[0]<300 or bins[-1]>1700 or np.any(np.diff(bins)<=0)
            or fft_length<N or not all(np.isfinite(v).all() for v in (z,h))):
        raise ValueError("Invalid CO-14 calibrated circular spectrum")
    e=np.linalg.norm(h,axis=-1)
    informative=e>0
    scale=np.where(informative,e,1.)
    amp=abs(compressed(z*h.conj(),bins,fft_length))/scale[...,None]
    amp=np.where(informative[...,None],amp,0.)
    return np.arange(fft_length)/(fft_length*DF),amp,informative


def circular_peaks(envelope, height=None):
    """Retain all extrema (diagnostic) or all peaks of a frozen threshold."""
    v=np.asarray(envelope,float)
    if v.ndim!=1 or len(v)<3 or not np.isfinite(v).all() or np.any(v<0):
        raise ValueError("Invalid delay envelope")
    if not np.ptp(v):
        return np.empty(0,dtype=int)
    n=len(v)
    inds=find_peaks(np.tile(v,3),height=height)[0]-n
    return inds[(0<=inds)&(inds<n)]


@dataclass(frozen=True)
class IsolatedPathPolicy:
    """Bounds must be frozen from feature/control evidence before endpoint use."""

    receiver_pair_error_s: float
    period_pair_error_s: float
    joint_span_s: float
    max_association_trials: int

    def __post_init__(self):
        a,b,c=self.receiver_pair_error_s,self.period_pair_error_s,self.joint_span_s
        if (not np.isfinite((a,b,c)).all() or min(a,b)<0 or not 0<c<.5/DF
                or self.max_association_trials<1):
            raise ValueError("D requires a physically supported span below half a period")


def associate_isolated_paths(circular_feature_grid, rx_positions, policy):
    """Enumerate complete observed-side hypotheses, keeping all clock lifts.

    Each element is an array of modulo-period times. Fixed full-cardinality
    isolated paths are the supported ontology. No reference candidate enters.
    """
    sensor=np.asarray(rx_positions,float)
    if sensor.ndim!=2 or sensor.shape[1]!=3 or not np.isfinite(sensor).all():
        raise ValueError("Missing immutable receiver geometry")
    nr=len(sensor)
    if len(circular_feature_grid)!=4 or any(len(row)!=nr for row in circular_feature_grid):
        raise ValueError("D requires all four periods and all declared receivers")
    cells=[np.asarray(cell,float) for row in circular_feature_grid for cell in row]
    if any(c.ndim!=1 or not np.isfinite(c).all() or np.any((c<0)|(c>=1./DF))
           or len(np.unique(c))!=len(c) for c in cells):
        raise ValueError("Expected distinct finite modulo-period peaks per trace")
    counts=np.array([len(c) for c in cells]).reshape(4,nr)
    stats={"counts_by_period_receiver":counts.tolist(),"hypotheses":[],"complete":False}
    largest=int(counts.max())
    if not largest:
        return stats | {"status":"NO_INFORMATION"}
    if (counts==0).any():
        return stats | {"status":"MISSING_FEATURE"}
    if (counts!=largest).any():
        return stats | {"status":"CARDINALITY_INCONSISTENT_ACROSS_TRACES"}
    if factorial(largest)>policy.max_association_trials:
        return stats | {"status":"D_ASSOCIATION_SEARCH_UNRESOLVED"}
    baseline=np.linalg.norm(sensor[:,None,:]-sensor[None,:,:],axis=-1)/C0
    pr,rx=np.indices(counts.shape)
    phase_bound=(baseline[rx.ravel()[:,None],rx.ravel()[None,:]]
                 +policy.receiver_pair_error_s+
                 policy.period_pair_error_s*(pr.ravel()[:,None]!=pr.ravel()[None,:]))
    if np.any(phase_bound>=.5/DF):
        return stats | {"status":"D_UNWRAP_OR_ASSOCIATION_AMBIGUOUS"}
    for k in range(nr):
        for a in range(4):
            for b in range(4):
                phase_bound[a*nr+k,b*nr+k]=policy.period_pair_error_s
    # A common circular lift is unique relative to a fixed sample if the
    # entire packet span of all tracks and periods is below half a cycle.
    ref=float(np.sort(cells[0])[0])
    lifted=[ref+((v-ref+.5/DF)%(1/DF))-.5/DF for v in cells]
    states=[np.sort(lifted[0])[None,:]]
    perms=np.array(list(permutations(range(largest))),dtype=int)
    trials=0
    for idx,next_cell in enumerate(lifted[1:],start=1):
        next_states=[]
        for s in states:
            for order in perms:
                trials+=1
                if trials>policy.max_association_trials:
                    return stats | {"status":"D_ASSOCIATION_SEARCH_UNRESOLVED","search_trials":trials-1}
                v=next_cell[order]
                if not np.all(abs(s-v[None,:])<=phase_bound[idx,:idx,None]):
                    continue
                new=np.vstack((s,v))
                if np.ptp(new)<=policy.joint_span_s:
                    next_states.append(new)
        states=next_states
        if not states:
            return stats | {"status":"D_UNWRAP_OR_ASSOCIATION_AMBIGUOUS","search_trials":trials}
    return stats | {"status":"COMPLETE_FEATURES","complete":True,"search_trials":trials,
                    "hypotheses":[s.reshape(4,nr,largest).transpose(0,2,1) for s in states]}


def extract_d(spectrum, response, original_bins, rx_positions, *, fft_length,
              frozen_height=None, association_policy=None):
    """Emit all unqualified peaks when detector/association is unbound."""
    time,v,good=matched_envelope(spectrum,response,original_bins,fft_length=fft_length)
    floors=None
    if frozen_height is not None:
        floors=np.asarray(frozen_height,float)
        if floors.shape!=good.shape or not np.isfinite(floors).all() or np.any(floors<=0):
            raise ValueError("Expected frozen positive peak floor for each trace")
    peaks=[[circular_peaks(trace,None if floors is None else floors[p,i])
            for i,trace in enumerate(row)] for p,row in enumerate(v)]
    y=[[time[a] for a in row] for row in peaks]
    record={"peak_indices":peaks,"informative_response_mask":good,
            "counts_by_period_receiver":[[len(a) for a in row] for row in peaks],
            "hypotheses":[],"complete":False,"status":"D_DETECTOR_OR_ASSOCIATION_UNBOUND",
            "delay_grid_s":time,"matched_envelope":v}
    if floors is None or association_policy is None:
        return record
    return record | associate_isolated_paths(y,rx_positions,association_policy)


def match_joint_clock(observed_s,predicted_s,allowed_tracks=None):
    """Uniform CO-16 score; one common mean and one full Hungarian match."""
    a,b=np.asarray(observed_s,float),np.asarray(predicted_s,float)
    if a.ndim!=3 or b.ndim!=3:
        raise ValueError("D expects (period,track,receiver)")
    na,nb=a.shape[1],b.shape[1]
    out={"observed_tracks":na,"predicted_tracks":nb,
         "unmatched_observed_min":max(0,na-nb),"unmatched_predicted_min":max(0,nb-na),
         "rmse_s":None,"delay_rmse_ns":None}
    if a.shape[0]!=4 or b.shape[0]!=4 or a.shape[2]!=b.shape[2]:
        return out | {"status":"OBSERVATION_SHAPE_MISMATCH"}
    if na!=nb:
        return out | {"status":"CARDINALITY_MISMATCH"}
    if na==0:
        return out | {"status":"NO_INFORMATION"}
    if not all(np.isfinite(v).all() for v in (a,b)) or a.shape[2]==0:
        return out | {"status":"MISSING_FEATURE"}
    ac,bc=a-a.mean(),b-b.mean()
    cost=np.array([[np.sum((ac[:,i,:]-bc[:,j,:])**2) for j in range(nb)] for i in range(na)])
    if allowed_tracks is not None:
        ok=np.asarray(allowed_tracks)
        if ok.shape!=cost.shape or ok.dtype!=np.bool_:
            raise ValueError("Expected frozen pairwise assignment admissibility")
        cost=np.where(ok,cost,np.inf)
    try:
        rows,cols=linear_sum_assignment(cost)
    except ValueError:
        return out | {"status":"NO_COMPLETE_ASSIGNMENT"}
    error=a-b[:,cols,:]
    centered=error-error.mean()
    rx_only=error-np.mean(error,axis=2,keepdims=True)
    rms=float(np.linalg.norm(centered)/np.sqrt(a.size))
    return out | {"status":"DESCRIPTIVE_COMPATIBILITY_ONLY","rmse_s":rms,"delay_rmse_ns":1e9*rms,
                  "global_track_permutation":cols.tolist(),"observation_count":int(a.size),
                  "receiver_only_diagnostic_rmse_ns":float(1e9*np.linalg.norm(rx_only)/np.sqrt(a.size))}


def score_d(observed_features,predicted_features,*,max_hypothesis_pairs,allowed_tracks=None):
    """Retain every declared hypothesis or return a null full score/range."""
    out={"endpoint":"D","removed_common_clock_count":1,"hypothesis_score_range_ns":None,
         "delay_rmse_ns":None,"hypothesis_scores":[],"may_activate_access":False,
         "observed_counts":observed_features.get("counts_by_period_receiver"),
         "predicted_counts":predicted_features.get("counts_by_period_receiver")}
    if not observed_features["complete"] or not predicted_features["complete"]:
        return out | {"status":"D_FEATURE_OR_HYPOTHESIS_UNRESOLVED",
                      "observed_status":observed_features["status"],"predicted_status":predicted_features["status"]}
    a,b=observed_features["hypotheses"],predicted_features["hypotheses"]
    n=len(a)*len(b)
    if n>max_hypothesis_pairs or n==0:
        return out | {"status":"D_MATCHING_SEARCH_UNRESOLVED","hypothesis_pair_count":n}
    rows=[{"observed_hypothesis":i,"predicted_hypothesis":j,**match_joint_clock(p,q,allowed_tracks)}
           for i,p in enumerate(a) for j,q in enumerate(b)]
    out|={"hypothesis_scores":rows,"hypothesis_pair_count":n}
    if any(r["delay_rmse_ns"] is None for r in rows):
        return out | {"status":"D_HYPOTHESIS_RANGE_UNRESOLVED"}
    errs=[r["delay_rmse_ns"] for r in rows]
    return out | {"status":"D_DESCRIPTIVE_SCORE" if n==1 else "D_DESCRIPTIVE_HYPOTHESIS_RANGE",
                  "delay_rmse_ns":errs[0] if n==1 else None,
                  "hypothesis_score_range_ns":[min(errs),max(errs)]}
