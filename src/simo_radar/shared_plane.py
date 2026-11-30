"""Bounded shared-plane diagnostics with per-Rx amplitudes across four periods."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from . import b0_training as b


def distance_from_delay(delay_s, baseline_m, interval_s, epsilon_sq_m=1e-14):
    """Convert only a physically legal, bounded total bistatic delay."""
    interval_s = np.asarray(interval_s)
    if (not np.isfinite(baseline_m) or baseline_m < 0 or interval_s.shape != (2,)
            or not np.all(np.isfinite(interval_s)) or interval_s[0] > interval_s[1]
            or not np.isfinite(epsilon_sq_m) or epsilon_sq_m < 0):
        return None, "invalid_bistatic_geometry_or_interval"
    if (not np.isfinite(delay_s) or delay_s<0 or not interval_s[0]<=delay_s<=interval_s[1]):
        return None,"outside_search_interval"
    path=b.C0*delay_s
    rad=(path-baseline_m)*(path+baseline_m)
    if rad < -epsilon_sq_m:
        return None,"outside_physical_delay_domain"
    if rad <= 0:
        return 0.,"physical_boundary_roundoff" if rad<0 else "physical_boundary"
    return .5*np.sqrt(rad),"valid"


def fit_shared_plane(y, response, baseline, bins, grid, *, min_resolved_m,
                     minimum_relative_peak, max_basins):
    """Exact AC03-20 phase-only atom, known folding coordinates, Euclidean metric.

    Gain is a reflection nuisance per receiver, jointly profiled over four periods.
    This diagnostic does not alter the synchronization or the prediction adapter.
    """
    y=np.asarray(y)
    h=np.asarray(response)
    baseline=np.asarray(baseline,float)
    grid=np.asarray(grid,float)
    bins=np.asarray(bins)
    if (grid.ndim!=1 or len(grid)<3 or not np.all(np.isfinite(grid)) or grid[0]<0
            or np.any(np.diff(grid)<=0) or not np.isfinite(min_resolved_m) or min_resolved_m<0
            or not np.isfinite(minimum_relative_peak) or not 0<=minimum_relative_peak<=1
            or max_basins<2):
        return {"status":"invalid_data","reason":"invalid_search_domain","range_m":None,"candidates":[]},None
    eligible=np.flatnonzero(grid>=min_resolved_m-1e-12)
    if len(eligible)<3:
        return {"status":"invalid_data","reason":"insufficient_resolved_grid","range_m":None,"candidates":[]},None
    if (bins.ndim!=1 or len(bins)<2 or not np.issubdtype(bins.dtype,np.integer)
            or bins[0]<300 or bins[-1]>1700 or np.any(np.diff(bins)<=0)):
        return {"status":"invalid_data","reason":"invalid_original_frequency_axis","range_m":None,"candidates":[]},None
    if (y.shape!=h.shape or y.ndim!=3 or not np.all(np.isfinite(y)) or
            not np.all(np.isfinite(h)) or np.linalg.norm(y)==0):
        return {"status":"invalid_data","reason":"zero_or_nonfinite_input","range_m":None,"candidates":[]},None
    if (baseline.shape!=(y.shape[0],) or not np.all(np.isfinite(baseline)) or np.any(baseline<0)
            or y.shape[1:]!=(4,len(bins))):
        return {"status":"invalid_data","reason":"invalid_geometry_or_period_layout","range_m":None,"candidates":[]},None
    den=np.sum(abs(h)**2,axis=(1,2))
    if np.any(den<=np.finfo(float).tiny):
        return {"status":"invalid_data","reason":"zero_or_uninformative_response","range_m":None,"candidates":[]},None
    weights=np.sum(h.conj()*y,axis=1)
    if np.linalg.norm(weights)<=np.finfo(float).tiny:
        return {"status":"no_return","reason":"zero_matched_coefficient","range_m":None,"candidates":[]},None
    band_energy=abs(weights)
    significant=band_energy > np.max(band_energy,axis=1,keepdims=True)*1e-12
    if not np.any(np.count_nonzero(significant,axis=1)>1):
        return {"status":"no_return","reason":"no_within_receiver_frequency_information",
                "range_m":None,"candidates":[]},None
    hfft=b.compressed(weights,bins,16*b.N)
    taus=b.plane_delays(grid,baseline).T
    coarse=np.sum(abs(b.sample_cubic(hfft,taus))**2/den[:,None],axis=0)
    if np.ptp(coarse)<=1e-10*max(coarse.max(),np.finfo(float).tiny):
        return {"status":"no_return","reason":"flat_matched_statistic","range_m":None,"candidates":[]},coarse
    first,last=eligible[0],eligible[-1]
    peaks=find_peaks(coarse)[0]
    threshold=minimum_relative_peak*np.max(coarse[eligible])
    pi=peaks[(peaks>first)&(peaks<last)&(coarse[peaks]>=threshold)]
    chosen=np.r_[first,pi,last]
    if len(chosen)>max_basins:
        return {"status":"ambiguous","reason":"candidate_budget_exhausted","range_m":None,"candidates":[]},coarse
    rf=b.FS-b.DF*bins
    total=np.linalg.norm(y)**2

    def objective(d, vectors=False):
        path=np.hypot(2*d,baseline)
        atom=np.exp(-2j*np.pi*path[:,None]*rf/b.C0)
        projected=np.sum(weights*atom,axis=-1)
        energy=abs(projected)**2/den
        if vectors:
            path_gradient=np.divide(4*d,path,out=np.full_like(path,2.),where=path>0)
            derivative=np.sum(weights*atom*(-2j*np.pi*rf/b.C0)*path_gradient[:,None],axis=-1)
            return energy,float(2*np.real(np.vdot(projected/den,derivative)))
        return -float(energy.sum())
    cand=[]
    for k in chosen:
        lo,hi=grid[max(first,k-1)],grid[min(last,k+1)]
        opt=minimize_scalar(objective,bounds=(lo,hi),method="bounded",options={"xatol":1e-8})
        points=[float(lo),float(hi),float(grid[k]),float(opt.x)]
        d=min(points,key=objective)
        rx_energy,grad=objective(d,True)
        cand.append({"range_m":d,"initial_grid_m":float(grid[k]),"fit_fraction":float(rx_energy.sum()/total),
                     "objective_gradient":grad,"bracket_m":[float(lo),float(hi)],
                     "search_endpoint":bool(k in (first,last) or d in (lo,hi)),
                     "receiver_profile_energy":rx_energy.tolist(),"optimizer_status":bool(opt.success)})
    candidates=sorted(cand,key=lambda c:c["fit_fraction"],reverse=True)
    eligible_int=[c for c in candidates if not c["search_endpoint"]]
    if not eligible_int:
        status="boundary" if candidates[0]["search_endpoint"] else "no_return"
    elif candidates[0]["search_endpoint"] or len(eligible_int)>1:
        status="ambiguous"
    else:
        status="interior_candidate"
    return {"status":status,"reason":"physical_front_interface_not_frozen","range_m":None,
            "strongest_interior_candidate_m":eligible_int[0]["range_m"] if eligible_int else None,
            "candidates":candidates},coarse
