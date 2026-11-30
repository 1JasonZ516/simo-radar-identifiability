"""FP64 support optimization for Phase 3 W1/W2 (candidate implementation).

Reference: Mathematical_Specification_v0.4 §§22.2--22.12, V4-S04--S34.
All public coefficient vectors use [all real; all imaginary] unless explicit
group indices are supplied. Covariances act in already-supported real data
coordinates. No raw data, geometry selection, or model ranking occurs here.

Dense/SVD reference VarPro, finite disjoint-group FISTA, structured covariance
algebra and fixed-model L=1 real-block SBL are implemented. Root calculations
are floating-point verified, not interval certified. A coordinatewise optimum
is not a global evidence optimum or an estimate of physical object count.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, svd
from scipy.optimize import brentq
from scipy.sparse.linalg import aslinearoperator

_EPS = np.finfo(np.float64).eps
_TINY = np.finfo(np.float64).tiny


def _real(value, name: str, ndim: int | None = None) -> np.ndarray:
    source = np.asarray(value)
    if np.iscomplexobj(source):
        raise ValueError(f"{name} must be a real-stack array, not complex")
    result = np.asarray(source, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains a nonfinite value")
    return result


def _nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _budget(value, name):
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _symmetric(value, name, size=None):
    result = _real(value, name, 2)
    if result.shape[0] != result.shape[1] or (size is not None and result.shape != (size, size)):
        raise ValueError(f"{name} has incompatible square shape")
    scale = max(1., float(np.linalg.norm(result, ord=np.inf))) if result.size else 1.
    if np.linalg.norm(result-result.T) > 1e-12*scale:
        raise ValueError(f"{name} must be symmetric")
    return (result+result.T)*.5


def _column_norms(value):
    return np.atleast_1d(np.linalg.norm(value, axis=0) if value.ndim == 2 else np.linalg.norm(value))


def _subtraction_risk(result, leading, cancellation_rtol=1e-8):
    """Flag loss of at least eight relative digits in a subtractive solve."""
    if not np.all(np.isfinite(result)):
        return True
    before, after = _column_norms(leading), _column_norms(result)
    return bool(np.any((before > 0) & (after <= cancellation_rtol*before)))


def _solve_residual(applied, rhs):
    errors = _column_norms(applied-rhs)/np.maximum(_column_norms(rhs), _TINY)
    return float(np.max(errors, initial=0.))


@dataclass(frozen=True)
class SolverStatus:
    criterion_met: bool
    budget_exhausted: bool
    stop_reason: str
    iterations: int
    max_iterations: int


def _status(met, iterations, budget, failure=None):
    # Exhaustion means the numeric budget was reached; it does not negate met.
    return SolverStatus(bool(met), bool(iterations >= budget),
                        failure or ("criterion_met" if met else "budget_exhausted"),
                        int(iterations), int(budget))


def complex_groups(n_complex: int, modes_per_support: int = 1) -> tuple[np.ndarray, ...]:
    """Disjoint groups in canonical [Re a; Im a] order; n_complex includes modes."""
    n_complex = _budget(n_complex, "n_complex")
    modes_per_support = _budget(modes_per_support, "modes_per_support")
    if not modes_per_support or n_complex % modes_per_support:
        raise ValueError("n_complex must be divisible by positive modes_per_support")
    return tuple(np.r_[np.arange(i, i+modes_per_support),
                       np.arange(i+n_complex, i+n_complex+modes_per_support)]
                 for i in range(0, n_complex, modes_per_support))


def _groups(groups, dimension, pair_only=False):
    if groups is None:
        if dimension % 2:
            raise ValueError("Default canonical complex groups require an even dimension")
        groups = complex_groups(dimension//2)
    result = []
    for group in groups:
        arr = np.asarray(group)
        if arr.ndim != 1 or not arr.size or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("Groups must contain nonempty one-dimensional integer indices")
        if pair_only and arr.size != 2:
            raise ValueError("Cubic SBL coordinate search supports exactly two real entries per group")
        result.append(arr.astype(np.intp, copy=True))
    flat = np.concatenate(result) if result else np.empty(0, dtype=np.intp)
    if flat.size != dimension or not np.array_equal(np.sort(flat), np.arange(dimension)):
        raise ValueError("Groups must be a disjoint partition of all coefficient coordinates")
    return tuple(result)


def _weights(weights, groups):
    result = np.ones(len(groups)) if weights is None else _real(weights, "weights", 1)
    if result.shape != (len(groups),) or np.any(result <= 0):
        raise ValueError("Every group needs a strictly positive finite physical weight")
    return result


def _whiten(whitener, value):
    if whitener is None:
        return value.copy()
    if callable(whitener):
        return _real(whitener(value), "whitened value", value.ndim)
    return _real(whitener, "whitener", 2) @ value


def make_augmented_system(design, observation, *, whitener=None, prior_factor=None,
                          prior_center=None, mean=None):
    """Return A=[R B; P], b=[R(y-m); P c0], retaining the original prior centre.

    A rectangular R is allowed only after the caller has checked deterministic
    complement constraints and frozen the supported data space. For derivatives,
    pass the derivatives of these full augmented arrays to augmented_varpro;
    moving R/P/c0/m must all be included by the caller.
    """
    bmat = _real(design, "design", 2); y = _real(observation, "observation", 1)
    n, d = bmat.shape
    if y.shape != (n,):
        raise ValueError("observation shape does not match design")
    centre = np.zeros(d) if prior_center is None else _real(prior_center, "prior_center", 1)
    m = np.zeros(n) if mean is None else _real(mean, "mean", 1)
    p = np.empty((0, d)) if prior_factor is None else _real(prior_factor, "prior_factor", 2)
    if centre.shape != (d,) or m.shape != (n,) or p.shape[1] != d:
        raise ValueError("prior/mean shapes are incompatible")
    return np.vstack([_whiten(whitener, bmat), p]), np.r_[_whiten(whitener, y-m), p@centre]


@dataclass
class VarProResult:
    coefficients: np.ndarray
    residual: np.ndarray
    objective: float
    rank: int
    condition_number: float
    column_scaled_condition_number: float
    stationarity: float
    jacobian: np.ndarray | None
    coefficient_jacobian: np.ndarray | None
    gradient: np.ndarray | None
    costs: dict = field(default_factory=dict)


def augmented_varpro(a, b, da=None, db=None, *, rank_rtol=None) -> VarProResult:
    """Full-rank SVD profile solve with both terms of the exact residual Jacobian.

    da has shape (parameters, augmented_rows, coefficients); db has shape
    (parameters, augmented_rows). General moving RHS is supported. Rank changes
    raise ValueError instead of silently changing the optimization model.
    The objective is half the augmented squared residual, without probability
    normalization or a geometry penalty; those terms belong to the caller.
    """
    start = time.perf_counter()
    a = _real(a, "a", 2); b = _real(b, "b", 1); n, d = a.shape
    if b.shape != (n,):
        raise ValueError("a and b shapes are incompatible")
    if (da is None) != (db is None):
        raise ValueError("Supply both da and db, including explicit zero derivatives")
    if da is not None:
        da = _real(da, "da", 3); db = _real(db, "db", 2)
        if da.shape[1:] != a.shape or db.shape != da.shape[:2]:
            raise ValueError("Derivative arrays use parameter-major dimensions")
    if d:
        u, s, vt = svd(a, full_matrices=False, check_finite=False)
        rtol = max(n, d)*_EPS if rank_rtol is None else _nonnegative(rank_rtol, "rank_rtol")
        rank = int(np.count_nonzero(s > (s[0]*rtol if s.size else 0.)))
        if rank != d:
            raise ValueError(f"Augmented design rank {rank} < {d}; remove gauges or supply a valid prior")
        coef = vt.T @ ((u.T @ b)/s)
        condition = float(s[0]/s[-1])
        norms = np.linalg.norm(a, axis=0)
        scaled = np.linalg.svd(a/norms, compute_uv=False)
        scaled_condition = float(scaled[0]/scaled[-1])
    else:
        u, s, vt = np.empty((n, 0)), np.empty(0), np.empty((0, 0))
        rank, coef, condition, scaled_condition = 0, np.empty(0), 1., 1.
    residual = b-a@coef
    norm_a = float(s[0]) if d else 0.
    stationarity = float(np.linalg.norm(a.T@residual)/max(1., norm_a*np.linalg.norm(b)))
    jac = dc = gradient = None
    if da is not None:
        delta = db-np.einsum("pnd,d->pn", da, coef)
        second_rhs = np.einsum("pnd,n->dp", da, residual)
        if d:
            # Products with SVD factors only; no dense projector or normal inverse.
            projected = delta.T-u@(u.T@delta.T)
            second = u@((vt@second_rhs)/s[:, None])
            jac = projected-second
            dc = vt.T@((u.T@delta.T)/s[:, None]
                        + (vt@second_rhs)/(s*s)[:, None])
        else:
            jac, dc = delta.T.copy(), np.empty((0, da.shape[0]))
        gradient = delta@residual
    return VarProResult(coef, residual, float(.5*(residual@residual)), rank,
                        condition, scaled_condition, stationarity, jac, dc, gradient,
                        {"svd_factorizations": 2 if d else 0,
                         "augmented_rows": n, "coefficient_dimension": d,
                         "elapsed_seconds": time.perf_counter()-start})


def _precision_factor(precision, size, name):
    if precision is None:
        return np.empty((0, size))
    p = _symmetric(precision, name, size)
    if not size:
        return p
    eigenvalues, eigenvectors = np.linalg.eigh(p)
    scale = max(1., float(np.max(np.abs(eigenvalues))))
    if eigenvalues[0] < -1e-12*scale:
        raise ValueError(f"{name} must be positive semidefinite")
    return np.sqrt(np.maximum(eigenvalues, 0.))[:, None]*eigenvectors.T


@dataclass
class ProfileResult:
    candidate_coefficients: np.ndarray
    old_increment: np.ndarray
    baseline_increment: np.ndarray
    profile_improvement: float
    point_improvement: float
    common_baseline_descent: float
    baseline_objective: float
    full_objective: float
    initial_objective: float
    schur_rank: int
    schur_condition_number: float
    joint_stationarity: float


def profile_add(residual, old_design, candidate_design, *, whitener=None,
                old_precision=None, displacement=None, candidate_precision=None) -> ProfileResult:
    """V4-S07--S10 insertion score, unhalved Q, common old-amplitude/nuisance fit.

    All columns in old_design are reoptimized. displacement is measured from
    the fixed old prior centre. Candidate prior is zero-centred and independent
    of the old prior; general cross-priors use a caller-built augmented system.
    This returns a local proposal score, not nonlinear acceptance or a p-value.
    """
    r = _real(residual, "residual", 1); dmat = _real(old_design, "old_design", 2)
    bmat = _real(candidate_design, "candidate_design", 2)
    n, p = dmat.shape; q = bmat.shape[1]
    if r.shape != (n,) or bmat.shape[0] != n:
        raise ValueError("Profile observation dimensions differ")
    shift = np.zeros(p) if displacement is None else _real(displacement, "displacement", 1)
    if shift.shape != (p,):
        raise ValueError("displacement shape differs from old variables")
    op = _precision_factor(old_precision, p, "old_precision")
    cp = _precision_factor(candidate_precision, q, "candidate_precision")
    ad = np.vstack([_whiten(whitener, dmat), op, np.zeros((len(cp), p))])
    aq = np.vstack([_whiten(whitener, bmat), np.zeros((len(op), q)), cp])
    rhs = np.r_[_whiten(whitener, r), -op@shift, np.zeros(len(cp))]
    baseline = augmented_varpro(ad, rhs)
    if p:
        u = svd(ad, full_matrices=False, check_finite=False)[0]
        projected = aq-u@(u.T@aq)
    else:
        projected = aq
    entry = augmented_varpro(projected, baseline.residual)
    old = augmented_varpro(ad, rhs-aq@entry.coefficients)
    full_residual = rhs-ad@old.coefficients-aq@entry.coefficients
    initial_objective = float(rhs@rhs)
    base_objective = float(baseline.residual@baseline.residual)
    full_objective = float(full_residual@full_residual)
    # Stable score avoids subtracting two almost identical large objectives.
    improvement = float(np.linalg.norm(projected@entry.coefficients)**2)
    descent = float(np.linalg.norm(ad@baseline.coefficients)**2)
    joint = np.c_[ad, aq]
    stationarity = float(np.linalg.norm(joint.T@full_residual)/max(1., np.linalg.norm(joint)*np.linalg.norm(rhs)))
    return ProfileResult(entry.coefficients, old.coefficients, baseline.coefficients,
                         improvement, descent+improvement, descent, base_objective,
                         full_objective, initial_objective, entry.rank,
                         entry.condition_number**2, stationarity)


def compare_profile_candidates(residual, old_design, candidates: Mapping, **kwargs):
    """Score every candidate against identical old variables/prior/data coordinates.

    The output keeps all candidate IDs in input order and does not select a model.
    Deletion/replacement and nonlinear refits require actual objective comparisons.
    """
    return {key: profile_add(residual, old_design, value, **kwargs)
            for key, value in candidates.items()}


def group_prox(vector, threshold, groups=None, weights=None):
    """Exact disjoint Euclidean-group prox; threshold is step*lambda."""
    vector = _real(vector, "vector", 1); threshold = _nonnegative(threshold, "threshold")
    groups = _groups(groups, vector.size); weights = _weights(weights, groups)
    result = vector.copy()
    for indices, weight in zip(groups, weights):
        norm = float(np.linalg.norm(vector[indices]))
        result[indices] = vector[indices]*max(0., 1-threshold*weight/norm) if norm else 0.
    return result


def group_kkt(coefficients, smooth_gradient, regularization, groups=None, weights=None):
    """Norm of the minimum-norm subgradient, including inactive-group inequalities."""
    c = _real(coefficients, "coefficients", 1); grad = _real(smooth_gradient, "smooth_gradient", 1)
    if grad.shape != c.shape:
        raise ValueError("gradient dimension mismatch")
    lam = _nonnegative(regularization, "regularization")
    groups = _groups(groups, c.size); weights = _weights(weights, groups)
    residuals = []
    for indices, weight in zip(groups, weights):
        norm = float(np.linalg.norm(c[indices]))
        if norm:
            residuals.append(float(np.linalg.norm(grad[indices]+lam*weight*c[indices]/norm)))
        else:
            residuals.append(max(0., float(np.linalg.norm(grad[indices]))-lam*weight))
    return float(np.linalg.norm(residuals))


@dataclass
class GroupSparseResult:
    coefficients: np.ndarray
    objective: float
    proximal_gradient_residual: float
    kkt_residual: float
    status: SolverStatus
    trace: list[dict]
    costs: dict


def group_sparse_solve(design, observation, *, groups=None, regularization=1., ridge=0.,
                       prior_center=None, weights=None, initial=None,
                       initial_lipschitz=1., max_iterations=2000, tolerance=1e-9,
                       max_backtracking=60) -> GroupSparseResult:
    """Fixed-model FISTA with verified majorization and scaled PG stopping.

    Dense arrays and real scipy LinearOperators are supported. No Gram is formed.
    A starting Lipschitz guess is accepted only after the majorizer check; power
    iterations are not mistaken for certified global upper bounds.
    """
    start = time.perf_counter(); op = aslinearoperator(design); n, d = op.shape
    z = _real(observation, "observation", 1)
    if z.shape != (n,) or (op.dtype is not None and np.issubdtype(op.dtype, np.complexfloating)):
        raise ValueError("Group solver requires compatible real-stack operator/data")
    groups = _groups(groups, d); weights = _weights(weights, groups)
    lam = _nonnegative(regularization, "regularization"); mu = _nonnegative(ridge, "ridge")
    tol = _nonnegative(tolerance, "tolerance")
    budget = _budget(max_iterations, "max_iterations"); max_bt = _budget(max_backtracking, "max_backtracking")
    lip = float(initial_lipschitz)
    if not np.isfinite(lip) or lip <= 0:
        raise ValueError("initial_lipschitz must be positive")
    centre = np.zeros(d) if prior_center is None else _real(prior_center, "prior_center", 1)
    x = np.zeros(d) if initial is None else _real(initial, "initial", 1).copy()
    if centre.shape != (d,) or x.shape != (d,):
        raise ValueError("Coefficient dimensions differ")
    costs = {"forward_calls": 0, "adjoint_calls": 0, "backtracking_rejections": 0,
             "gram_assemblies": 0}
    def forward(v):
        costs["forward_calls"] += 1
        result = _real(op.matvec(v), "operator output", 1)
        if result.shape != (n,):
            raise ValueError("Operator output dimension differs")
        return result
    def adjoint(v):
        costs["adjoint_calls"] += 1
        result = _real(op.rmatvec(v), "transpose output", 1)
        if result.shape != (d,):
            raise ValueError("Operator transpose dimension differs")
        return result
    def smooth(v, av):
        return .5*float((av-z)@(av-z))+.5*mu*float((v-centre)@(v-centre))
    def prox(v):
        return group_prox(v, lam/lip, groups, weights)
    def penalty(v):
        return lam*sum(weight*np.linalg.norm(v[group]) for group, weight in zip(groups, weights))
    scale = max(1., float(np.linalg.norm(adjoint(z)+mu*centre)))
    momentum = 1.; v = x.copy(); trace = []; met = False; iterations = 0; failure = None
    ax = forward(x)
    grad_x = adjoint(ax-z)+mu*(x-centre)
    pg = float(np.linalg.norm(lip*(x-prox(x-grad_x/lip)))/scale)
    for iterations in range(1, budget+1):
        av = forward(v); grad = adjoint(av-z)+mu*(v-centre); f_v = smooth(v, av)
        for backtracking in range(max_bt+1):
            new = prox(v-grad/lip); anew = forward(new); delta = new-v
            f_new = smooth(new, anew)
            majorizer = f_v+float(grad@delta)+.5*lip*float(delta@delta)
            rounding = 32*_EPS*max(1., abs(f_v), abs(f_new), abs(majorizer))
            if f_new <= majorizer+rounding:
                break
            lip *= 2.; costs["backtracking_rejections"] += 1
        else:
            failure = "backtracking_failed"
            break
        previous = x; x = new; ax = anew
        new_momentum = (1+np.sqrt(1+4*momentum*momentum))/2
        v = x+(momentum-1)/new_momentum*(x-previous); momentum = new_momentum
        grad_x = adjoint(ax-z)+mu*(x-centre)
        pg = float(np.linalg.norm(lip*(x-prox(x-grad_x/lip)))/scale)
        met = pg <= tol
        trace.append({"iteration": iterations, "objective": float(f_new+penalty(x)),
                      "lipschitz": lip, "backtracking_rejections": backtracking,
                      "relative_proximal_gradient_residual": pg, "criterion_met": bool(met)})
        if met:
            break
    costs.update(elapsed_seconds=time.perf_counter()-start, real_rows=n, coefficient_dimension=d)
    return GroupSparseResult(x, float(smooth(x, ax)+penalty(x)), pg,
                             group_kkt(x, grad_x, lam, groups, weights)/scale,
                             _status(met, iterations, budget, failure), trace, costs)


class DiagonalLowRankCovariance:
    """C0=diag(diagonal)+U U.T, exact solves/logdet with small Cholesky factors."""
    def __init__(self, diagonal, low_rank=None, *, max_dense_fallback_dimension=512,
                 solve_tolerance=1e-10):
        self.diagonal = _real(diagonal, "diagonal", 1).copy()
        if not self.diagonal.size or np.any(self.diagonal <= 0):
            raise ValueError("Base covariance diagonal must be strictly positive")
        self.dimension = self.diagonal.size
        self.max_dense_fallback_dimension = _budget(max_dense_fallback_dimension, "max_dense_fallback_dimension")
        self.solve_tolerance = _nonnegative(solve_tolerance, "solve_tolerance")
        self._dense_factor = None
        self.low_rank = (np.empty((self.dimension, 0)) if low_rank is None
                         else _real(low_rank, "low_rank", 2).copy())
        if self.low_rank.shape[0] != self.dimension:
            raise ValueError("Low-rank covariance row dimension differs")
        self._dinvu = self.low_rank/self.diagonal[:, None]
        self._small = np.eye(self.low_rank.shape[1])+self.low_rank.T@self._dinvu
        self._factor = cho_factor(self._small, lower=True, check_finite=False)
        self._logdet = float(np.log(self.diagonal).sum()+2*np.log(np.diag(self._factor[0])).sum())
        self.costs = {"base_solve_calls": 0, "base_solve_rhs_columns": 0,
                      "base_low_rank_factorizations": int(self.low_rank.shape[1] > 0),
                      "base_gram_rows": self.dimension,
                      "base_low_rank_dimension": self.low_rank.shape[1],
                      "residual_check_calls": 0, "dense_fallback_factorizations": 0,
                      "dense_fallback_solve_calls": 0, "maximum_solve_relative_residual": 0.}

    def apply(self, rhs):
        rhs = _real(rhs, "rhs")
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.dimension:
            raise ValueError("Covariance RHS dimension differs")
        diagonal = self.diagonal*rhs if rhs.ndim == 1 else self.diagonal[:, None]*rhs
        return diagonal+self.low_rank@(self.low_rank.T@rhs)

    def _stable_dense_solve(self, rhs):
        if self.dimension > self.max_dense_fallback_dimension:
            raise ArithmeticError("Structured covariance cancellation exceeds the bounded dense fallback; use a verified stable covariance representation")
        if self._dense_factor is None:
            dense = np.diag(self.diagonal)+self.low_rank@self.low_rank.T
            self._dense_factor = cho_factor((dense+dense.T)/2, lower=True, check_finite=False)
            self._logdet = float(2*np.log(np.diag(self._dense_factor[0])).sum())
            self.costs["dense_fallback_factorizations"] += 1
        self.costs["dense_fallback_solve_calls"] += 1
        return cho_solve(self._dense_factor, rhs, check_finite=False)

    def solve(self, rhs):
        rhs = _real(rhs, "rhs")
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.dimension:
            raise ValueError("Covariance RHS dimension differs")
        self.costs["base_solve_calls"] += 1
        self.costs["base_solve_rhs_columns"] += 1 if rhs.ndim == 1 else rhs.shape[1]
        scaled = rhs/self.diagonal if rhs.ndim == 1 else rhs/self.diagonal[:, None]
        result = (self._stable_dense_solve(rhs) if self._dense_factor is not None else
                  scaled-self._dinvu@cho_solve(self._factor, self.low_rank.T@scaled, check_finite=False))
        self.costs["residual_check_calls"] += 1
        error = _solve_residual(self.apply(result), rhs)
        if self._dense_factor is None and (_subtraction_risk(result, scaled) or error > self.solve_tolerance):
            result = self._stable_dense_solve(rhs)
            self.costs["residual_check_calls"] += 1
            error = _solve_residual(self.apply(result), rhs)
        if error > self.solve_tolerance or not np.isfinite(error):
            raise ArithmeticError("Structured covariance solve failed its explicit residual check")
        self.costs["maximum_solve_relative_residual"] = max(self.costs["maximum_solve_relative_residual"], error)
        return result

    def logdet(self):
        return self._logdet


class WoodburyCovariance:
    """C=C0+VV.T; zero columns are legal and never require Gamma inverse."""
    def __init__(self, base, factor, *, max_dense_fallback_dimension=512, solve_tolerance=1e-10):
        self.base = base; self.dimension = int(base.dimension)
        self.factor = _real(factor, "factor", 2).copy()
        self.max_dense_fallback_dimension = _budget(max_dense_fallback_dimension, "max_dense_fallback_dimension")
        self.solve_tolerance = _nonnegative(solve_tolerance, "solve_tolerance")
        self._dense_factor = None
        if self.factor.shape[0] != self.dimension:
            raise ValueError("Woodbury factor rows differ from covariance")
        self._base_factor = base.solve(self.factor)
        h = np.eye(self.factor.shape[1])+self.factor.T@self._base_factor
        self._chol = cho_factor((h+h.T)/2, lower=True, check_finite=False)
        self._logdet = float(base.logdet()+2*np.log(np.diag(self._chol[0])).sum())
        self.costs = {"small_cholesky_factorizations": int(self.factor.shape[1] > 0),
                      "gram_assemblies": 1, "solve_calls": 0, "solve_rhs_columns": 0,
                      "residual_check_calls": 0, "dense_fallback_factorizations": 0,
                      "dense_fallback_solve_calls": 0, "maximum_solve_relative_residual": 0.,
                      "forward_residual_available": callable(getattr(base, "apply", None))}

    def apply(self, rhs):
        if not callable(getattr(self.base, "apply", None)):
            raise ArithmeticError("Base covariance needs an apply action for an independent residual/fallback")
        return self.base.apply(rhs)+self.factor@(self.factor.T@rhs)

    def _stable_dense_solve(self, rhs):
        if self.dimension > self.max_dense_fallback_dimension:
            raise ArithmeticError("Woodbury cancellation exceeds the bounded dense fallback; use a verified stable covariance representation")
        if self._dense_factor is None:
            dense = self.apply(np.eye(self.dimension))
            self._dense_factor = cho_factor((dense+dense.T)/2, lower=True, check_finite=False)
            self._logdet = float(2*np.log(np.diag(self._dense_factor[0])).sum())
            self.costs["dense_fallback_factorizations"] += 1
        self.costs["dense_fallback_solve_calls"] += 1
        return cho_solve(self._dense_factor, rhs, check_finite=False)

    def solve(self, rhs):
        rhs = _real(rhs, "rhs")
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.dimension:
            raise ValueError("Covariance RHS dimension differs")
        self.costs["solve_calls"] += 1
        self.costs["solve_rhs_columns"] += 1 if rhs.ndim == 1 else rhs.shape[1]
        brhs = self.base.solve(rhs)
        result = (self._stable_dense_solve(rhs) if self._dense_factor is not None else
                  brhs-self._base_factor@cho_solve(self._chol, self.factor.T@brhs, check_finite=False))
        error = 0.
        if self.costs["forward_residual_available"]:
            self.costs["residual_check_calls"] += 1
            error = _solve_residual(self.apply(result), rhs)
        if self._dense_factor is None and (_subtraction_risk(result, brhs) or error > self.solve_tolerance):
            result = self._stable_dense_solve(rhs)
            self.costs["residual_check_calls"] += 1
            error = _solve_residual(self.apply(result), rhs)
        if error > self.solve_tolerance or not np.isfinite(error):
            raise ArithmeticError("Woodbury solve failed its explicit residual check")
        self.costs["maximum_solve_relative_residual"] = max(self.costs["maximum_solve_relative_residual"], error)
        return result

    def logdet(self):
        return self._logdet


@dataclass
class StreamedGram:
    gram: np.ndarray
    rhs: np.ndarray | None
    quadratic: float | None
    base_logdet: float
    n_rows: int
    n_columns: int
    low_rank_dimension: int
    blocks: int
    costs: dict


def streaming_gram(chunks: Iterable[tuple], *, max_dense_fallback_dimension=512) -> StreamedGram:
    """One-pass B.T C0^-1 B for C0=D+UU.T, preserving cross-chunk dependence.

    Each chunk is (B_rows, diagonal_rows, U_rows_or_None, residual_rows_or_None).
    Global low-rank columns have the same identity in every chunk. All chunks
    have the same coefficient/U column counts and residual availability. The
    common correction is applied after accumulating D^-1 sufficient statistics;
    treating chunks as independent covariance blocks would be incorrect.
    """
    start = time.perf_counter(); rows = blocks = 0
    dense_limit = _budget(max_dense_fallback_dimension, "max_dense_fallback_dimension")
    buffered = []
    gram = cross = low_gram = rhs = low_rhs = None
    quad = logdiag = 0.; ncols = rank = None; with_residual = None
    for chunk in chunks:
        if len(chunk) != 4:
            raise ValueError("Each Gram chunk must contain B, diagonal, U, residual")
        b = _real(chunk[0], "chunk design", 2); diagonal = _real(chunk[1], "chunk diagonal", 1)
        u = np.empty((len(b), 0)) if chunk[2] is None else _real(chunk[2], "chunk low_rank", 2)
        r = None if chunk[3] is None else _real(chunk[3], "chunk residual", 1)
        if diagonal.shape != (len(b),) or np.any(diagonal <= 0) or u.shape[0] != len(b):
            raise ValueError("Gram chunk row/diagonal dimensions are invalid")
        if r is not None and r.shape != (len(b),):
            raise ValueError("Gram residual rows differ")
        if ncols is None:
            ncols, rank, with_residual = b.shape[1], u.shape[1], r is not None
            gram = np.zeros((ncols, ncols)); cross = np.zeros((rank, ncols)); low_gram = np.eye(rank)
            rhs = np.zeros(ncols) if with_residual else None
            low_rhs = np.zeros(rank) if with_residual else None
        if b.shape[1] != ncols or u.shape[1] != rank or (r is not None) != with_residual:
            raise ValueError("Chunk coefficient/low-rank identities or residual availability changed")
        # Bounded replay buffer permits a stable dense reference only for small
        # problems. Larger streams discard it and fail explicitly if unstable.
        if buffered is not None:
            if rows+len(b) <= dense_limit:
                buffered.append((b.copy(), diagonal.copy(), u.copy(), None if r is None else r.copy()))
            else:
                buffered = None
        db = b/diagonal[:, None]; du = u/diagonal[:, None]
        gram += b.T@db; cross += u.T@db; low_gram += u.T@du
        logdiag += float(np.log(diagonal).sum())
        if r is not None:
            dr = r/diagonal; rhs += b.T@dr; low_rhs += u.T@dr; quad += float(r@dr)
        rows += len(b); blocks += 1
    if ncols is None or rows == 0:
        raise ValueError("At least one nonempty Gram chunk is required")
    factor = cho_factor((low_gram+low_gram.T)/2, lower=True, check_finite=False)
    original_gram = gram.copy(); original_rhs = None if rhs is None else rhs.copy(); original_quad = quad
    gram -= cross.T@cho_solve(factor, cross, check_finite=False)
    if with_residual:
        solved = cho_solve(factor, low_rhs, check_finite=False)
        rhs -= cross.T@solved; quad -= float(low_rhs@solved)
    logdet = logdiag+2*np.log(np.diag(factor[0])).sum()
    raw_diagonal = np.diag(original_gram)
    cancellation = bool(np.any((raw_diagonal > 0) & (np.diag(gram) <= 1e-8*raw_diagonal)))
    if with_residual:
        cancellation |= _subtraction_risk(rhs, original_rhs) or (original_quad > 0 and quad <= 1e-8*original_quad)
    dense_fallbacks = 0
    if cancellation:
        if buffered is None or rows > dense_limit:
            raise ArithmeticError("Streamed Gram cancellation exceeds the bounded dense fallback; retain/replay the stream using a verified stable factorization")
        full_b = np.vstack([item[0] for item in buffered]); full_diagonal = np.concatenate([item[1] for item in buffered])
        full_u = np.vstack([item[2] for item in buffered])
        dense_covariance = np.diag(full_diagonal)+full_u@full_u.T
        dense_factor = cho_factor((dense_covariance+dense_covariance.T)/2, lower=True, check_finite=False)
        full_r = np.concatenate([item[3] for item in buffered]) if with_residual else None
        rhs_matrix = np.c_[full_b, full_r] if with_residual else full_b
        solution = cho_solve(dense_factor, rhs_matrix, check_finite=False)
        if _solve_residual(dense_covariance@solution, rhs_matrix) > 1e-10:
            raise ArithmeticError("Dense streamed-Gram fallback failed its solve residual check")
        gram = full_b.T@solution[:, :ncols]
        if with_residual:
            rhs = full_b.T@solution[:, ncols]; quad = float(full_r@solution[:, ncols])
        logdet = float(2*np.log(np.diag(dense_factor[0])).sum()); dense_fallbacks = 1
    if with_residual:
        if quad < -1e-10*max(1., abs(original_quad)):
            raise ArithmeticError("Unreliable negative structured residual quadratic")
        quad = max(0., quad)
    return StreamedGram((gram+gram.T)/2, rhs, float(quad) if with_residual else None,
                        float(logdet), rows, ncols, rank, blocks,
                        {"gram_assemblies": 1, "streaming_blocks": blocks,
                         "streaming_rows": rows, "coefficient_dimension": ncols,
                         "base_low_rank_dimension": rank,
                         "base_low_rank_factorizations": int(rank > 0),
                         "dense_fallback_factorizations": dense_fallbacks,
                         "cancellation_detected": cancellation,
                         "dense_fallback_row_limit": dense_limit,
                         "elapsed_seconds": time.perf_counter()-start})


def _design_gram(design, residual, covariance):
    b = _real(design, "design", 2); r = _real(residual, "residual", 1)
    n, d = b.shape
    if r.shape != (n,) or covariance.dimension != n:
        raise ValueError("SBL design, residual and covariance dimension differ")
    cost_before = dict(getattr(covariance, "costs", {}))
    solved = covariance.solve(np.c_[b, r])
    cost_after = dict(getattr(covariance, "costs", {}))
    cost_delta = {key: int(value-cost_before.get(key, 0))
                  for key, value in cost_after.items()
                  if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
                  and ("calls" in key or "factorizations" in key or "rhs_columns" in key)}
    return StreamedGram((b.T@solved[:, :d]+solved[:, :d].T@b)/2,
                        b.T@solved[:, d], float(r@solved[:, d]),
                        float(covariance.logdet()), n, d,
                        getattr(covariance, "low_rank", np.empty((n, 0))).shape[1], 1,
                        {"gram_assemblies": 1, "base_solve_calls": 1,
                         "base_solve_rhs_columns": d+1, "gram_rows": n,
                         "coefficient_dimension": d, "covariance_cost_delta": cost_delta})


def _variances(gamma, groups, dimension):
    gamma = _real(gamma, "gamma", 1)
    if gamma.shape != (len(groups),) or np.any(gamma < 0):
        raise ValueError("gamma must be nonnegative with one entry per group")
    result = np.zeros(dimension)
    for value, indices in zip(gamma, groups):
        result[indices] = value/2  # Proper complex variance: E|a_q|^2=gamma_q.
    return result


def _gram_state(stats, variance):
    if stats.rhs is None or stats.quadratic is None:
        raise ValueError("SBL needs residual sufficient statistics")
    root = np.sqrt(variance)
    h = np.eye(stats.n_columns)+(root[:, None]*stats.gram)*root[None, :]
    factor = cho_factor((h+h.T)/2, lower=True, check_finite=False)
    t = root*stats.rhs; ht = cho_solve(factor, t, check_finite=False)
    correction = float(t@ht); quad = float(stats.quadratic-correction)
    tolerance = 128*_EPS*max(1., abs(stats.quadratic), abs(correction))
    if quad < -tolerance:
        raise ArithmeticError("Gram likelihood quadratic is numerically inconsistent; use dense FP64 review")
    if stats.quadratic > 0 and quad <= 1e-8*stats.quadratic:
        raise ArithmeticError("Gram likelihood quadratic suffers strong subtraction cancellation; use an independently verified observation-space solve")
    quad = max(0., quad)
    logdet = float(stats.base_logdet+2*np.log(np.diag(factor[0])).sum())
    logev = float(-.5*(quad+logdet+stats.n_rows*np.log(2*np.pi)))
    return root, factor, ht, logev, quad, logdet


@dataclass
class SBLPosterior:
    mean: np.ndarray
    covariance: np.ndarray | None
    log_evidence: float
    observation_logdet: float
    observation_quadratic: float
    costs: dict


def sbl_posterior_from_gram(stats: StreamedGram, gamma, *, groups=None,
                           return_covariance=True) -> SBLPosterior:
    groups = _groups(groups, stats.n_columns)
    variance = _variances(gamma, groups, stats.n_columns)
    root, factor, ht, logev, quad, logdet = _gram_state(stats, variance)
    mean = root*ht
    posterior = None
    if return_covariance:
        posterior = root[:, None]*cho_solve(factor, np.diag(root), check_finite=False)
        posterior = (posterior+posterior.T)/2
    return SBLPosterior(mean, posterior, logev, logdet, quad,
                        {"small_cholesky_factorizations": 1,
                         "posterior_covariance_rhs_columns": stats.n_columns if return_covariance else 0,
                         "quadratic_cancellation_ratio": float(quad/max(1., abs(stats.quadratic)))})


def sbl_posterior(design, residual, covariance, gamma, *, groups=None,
                  return_covariance=True) -> SBLPosterior:
    """Normalized fixed-model real Gaussian amplitude integral; no hyperparameter fit."""
    start = time.perf_counter(); stats = _design_gram(design, residual, covariance)
    result = sbl_posterior_from_gram(stats, gamma, groups=groups, return_covariance=return_covariance)
    result.costs.update(stats.costs); result.costs["elapsed_seconds"] = time.perf_counter()-start
    return result


@dataclass
class SBLBlockUpdate:
    u: float
    score: float
    old_score: float
    increment: float
    rank: int
    stationary_points: tuple[float, ...]
    candidate_values: tuple[float, ...]
    candidate_scores: tuple[float, ...]
    root_residuals: tuple[float, ...]
    upper_bound: float
    derivative_at_zero: float
    verified: bool
    reason: str
    truncated_positive_eigenvalues: tuple[float, ...] = ()


def maximize_sbl_block(k_matrix, h_vector, old_u=0., *, rank_rtol=1e-13,
                       range_rtol=1e-10, root_tolerance=1e-8) -> SBLBlockUpdate:
    """Global candidate enumeration for one two-real-coordinate variance u=gamma/2.

    Compare u=0, all verified nonnegative stationary roots and old_u. Cubic
    extrema split the finite admissible interval into monotone pieces; roots
    at extrema are checked explicitly so an even-multiplicity root is not lost
    by sign-change-only searches. Floating root diagnostics are retained.
    """
    k_matrix = _symmetric(k_matrix, "K", 2); h = _real(h_vector, "h", 1)
    if h.shape != (2,):
        raise ValueError("h must have two real entries")
    old_u = _nonnegative(old_u, "old_u")
    rank_rtol = _nonnegative(rank_rtol, "rank_rtol")
    range_rtol = _nonnegative(range_rtol, "range_rtol")
    root_tolerance = _nonnegative(root_tolerance, "root_tolerance")
    values, vectors = np.linalg.eigh(k_matrix)
    scale = max(float(np.max(np.abs(values))), _TINY)
    if values[0] < -rank_rtol*scale:
        raise ValueError("K is not positive semidefinite")
    z = vectors.T@h; active = values > rank_rtol*scale
    if np.linalg.norm(z[~active]) > range_rtol*max(1., np.linalg.norm(h)):
        raise ValueError("h has a nonzero component in numerical ker(K)")
    dropped = tuple(float(v) for v in values[(values > 0) & ~active])
    k = values[active]; a = z[active]**2; rank = len(k)
    derivative0 = float(.5*np.sum(a-k))
    if rank == 0:
        return SBLBlockUpdate(0., 0., 0., 0., 0, (), (0., old_u), (0., 0.), (),
                              0., 0., True, "rank_zero_no_sensitivity", dropped)
    upper = max(0., float(np.max((a-k)/(k*k))))
    def score(u):
        return float(.5*np.sum((u*a)/(1+u*k)-np.log1p(u*k)))
    old_score = score(old_u)
    roots = []; residuals = []; verified = True; reason = "all_stationary_points_and_boundary_compared"
    if rank == 1:
        if upper > 0:
            roots = [upper]; residuals = [0.]
    elif upper > 0:
        kscale = float(k.max()); alpha = k/kscale; beta = a/kscale
        k1, k2 = alpha; a1, a2 = beta
        coeff = np.array([a1+a2-k1-k2,
                          2*(k2*a1+k1*a2)-(k1*k1+k2*k2+4*k1*k2),
                          k2*k2*a1+k1*k1*a2-3*k1*k2*(k1+k2),
                          -2*k1*k1*k2*k2])
        coeff /= np.max(np.abs(coeff)); t_upper = upper*kscale
        def derivative(t):
            denominator = 1+t*alpha
            return float(np.sum(beta/(denominator*denominator)-alpha/denominator))
        def relative_residual(t):
            denominator = 1+t*alpha
            scale_der = float(np.sum(beta/(denominator*denominator)+alpha/denominator))
            return abs(derivative(t))/max(_TINY, scale_der)
        def add(t):
            if not np.isfinite(t) or t < -1e-12 or t > t_upper*(1+1e-10)+1e-12:
                return False
            t = min(t_upper, max(0., float(t)))
            res = relative_residual(t)
            if res > root_tolerance:
                return False
            u = t/kscale
            if all(abs(u-prev) > 2e-9*max(1e-12, abs(u), abs(prev)) for prev in roots):
                roots.append(u); residuals.append(res)
            return True
        # Critical points of the cubic catch tangencies/repeated roots.
        critical = np.polynomial.polynomial.polyroots(np.array([coeff[1], 2*coeff[2], 3*coeff[3]]))
        bounds = [0., t_upper]
        for value in critical:
            if abs(value.imag) <= 1e-9*max(1., abs(value.real)) and 0 < value.real < t_upper:
                bounds.append(float(value.real))
        bounds = sorted(set(bounds))
        for bound in bounds:
            if relative_residual(bound) <= root_tolerance:
                add(bound)
        for left, right in zip(bounds[:-1], bounds[1:]):
            dl, dr = derivative(left), derivative(right)
            if dl*dr < 0:
                try:
                    root = brentq(derivative, left, right, xtol=_TINY,
                                  rtol=8*_EPS, maxiter=250)
                    if not add(root):
                        verified = False
                except (RuntimeError, ValueError, FloatingPointError):
                    verified = False
        # Independent companion-root enumeration checks interval bookkeeping.
        polyroots = np.polynomial.polynomial.polyroots(coeff)
        for value in polyroots:
            if abs(value.imag) <= 2e-7*max(1., abs(value.real)) and 0 <= value.real <= t_upper*(1+1e-9):
                if not add(float(value.real)):
                    # A matching bracket-refined root takes precedence.
                    if not any(abs(value.real/kscale-r) <= 2e-6*max(1e-12, abs(r)) for r in roots):
                        verified = False
        if not roots and derivative(0.) > 0:
            verified = False
    candidates = sorted(set([0., old_u]+roots))
    scores = [score(u) for u in candidates]
    chosen = int(np.argmax(scores))
    if not verified:
        chosen = candidates.index(old_u); reason = "unverified_root_retained_old_variance"
    ordered = sorted(zip(roots, residuals))
    return SBLBlockUpdate(float(candidates[chosen]), float(scores[chosen]), old_score,
                          float(scores[chosen]-old_score), rank,
                          tuple(v[0] for v in ordered), tuple(candidates), tuple(scores),
                          tuple(v[1] for v in ordered), upper, derivative0, verified, reason, dropped)


@dataclass
class SBLResult:
    gamma: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray | None
    log_evidence: float
    history: np.ndarray
    status: SolverStatus
    trace: list[dict]
    costs: dict


def sbl_coordinate_solve(design, residual, covariance, *, groups=None, initial_gamma=.2,
                         max_sweeps=100, score_tolerance=1e-9, coordinate_tolerance=1e-9,
                         rank_rtol=1e-13, monotonic_tolerance=1e-10,
                         return_covariance=True) -> SBLResult:
    """Deterministic sequential L=1 empirical-Bayes coordinate sweeps.

    Cache one C0-weighted Gram, then use coefficient-space Woodbury factors.
    Every accepted update is checked against the normalized full fixed-model
    evidence. Stopping requires both the sweep score tolerance AND a fresh
    all-coordinate remaining-gain check at the end-of-sweep state. Inactive
    coordinates can re-enter. No local noise model/geometry is refitted here.
    """
    start = time.perf_counter(); stats = _design_gram(design, residual, covariance)
    groups = _groups(groups, stats.n_columns, pair_only=True)
    q = len(groups); budget = _budget(max_sweeps, "max_sweeps")
    score_tol = _nonnegative(score_tolerance, "score_tolerance")
    coordinate_tol = _nonnegative(coordinate_tolerance, "coordinate_tolerance")
    monotonic_tol = _nonnegative(monotonic_tolerance, "monotonic_tolerance")
    gamma = (np.full(q, _nonnegative(initial_gamma, "initial_gamma"))
             if np.ndim(initial_gamma) == 0 else _real(initial_gamma, "initial_gamma", 1).copy())
    variance = _variances(gamma, groups, stats.n_columns)
    costs = dict(stats.costs)
    costs.update(small_cholesky_factorizations=0, coordinate_updates=0,
                 coordinate_probes=0, accepted_coordinates=0, rejected_coordinates=0)
    def score(current_variance):
        costs["small_cholesky_factorizations"] += 1
        return _gram_state(stats, current_variance)[3]
    def block(current_variance, indices, old_u):
        minus = current_variance.copy(); minus[indices] = 0.
        root, factor, ht, _, _, _ = _gram_state(stats, minus)
        costs["small_cholesky_factorizations"] += 1
        cross = root[:, None]*stats.gram[:, indices]
        old_gram = stats.gram[np.ix_(indices, indices)]
        k = old_gram-cross.T@cho_solve(factor, cross, check_finite=False)
        h = stats.rhs[indices]-cross.T@ht
        raw_diagonal = np.diag(old_gram)
        if np.any((raw_diagonal > 0) & (np.diag(k) <= 1e-8*raw_diagonal)) or _subtraction_risk(h, stats.rhs[indices]):
            raise ArithmeticError("Coordinate Gram/rhs suffers strong subtraction cancellation; retained current variance")
        return maximize_sbl_block((k+k.T)/2, h, old_u, rank_rtol=rank_rtol)
    value = score(variance); history = [value]; trace = []; met = False; iterations = 0; failure = None
    for iterations in range(1, budget+1):
        previous = value; accepted_gains = []; failures = []
        for j, indices in enumerate(groups):
            old_u = float(gamma[j]/2); costs["coordinate_updates"] += 1
            try:
                result = block(variance, indices, old_u)
                if not result.verified:
                    failures.append({"coordinate": j, "reason": result.reason}); continue
                proposal = variance.copy(); proposal[indices] = result.u
                proposed_score = score(proposal)
                difference = proposed_score-value
                allowed_error = monotonic_tol*max(1., abs(value))
                if difference < -allowed_error:
                    costs["rejected_coordinates"] += 1
                    failures.append({"coordinate": j, "reason": "full_evidence_decrease",
                                     "increment": difference}); continue
                # Do not accept even a rounding-sized decrease; retaining the old
                # point is valid and makes the stored objective exactly monotone.
                if difference >= 0:
                    variance = proposal; gamma[j] = 2*result.u; value = proposed_score
                    costs["accepted_coordinates"] += 1; accepted_gains.append(float(difference))
                else:
                    costs["rejected_coordinates"] += 1
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failures.append({"coordinate": j, "reason": str(exc)})
        remaining_gains = []
        for j, indices in enumerate(groups):
            costs["coordinate_probes"] += 1
            try:
                result = block(variance, indices, float(gamma[j]/2))
                remaining_gains.append(max(0., result.increment))
                if not result.verified:
                    failures.append({"probe_coordinate": j, "reason": result.reason})
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failures.append({"probe_coordinate": j, "reason": str(exc)})
        increment = value-previous; scale = max(1., abs(previous))
        max_gain = max(remaining_gains, default=0.)
        score_met = increment <= score_tol*scale
        coordinate_met = max_gain <= coordinate_tol*max(1., abs(value))
        met = bool(score_met and coordinate_met and not failures)
        history.append(value)
        trace.append({"sweep": iterations, "log_evidence": value, "score_increment": increment,
                      "score_criterion_met": bool(score_met), "coordinate_criterion_met": bool(coordinate_met),
                      "maximum_remaining_coordinate_gain": max_gain,
                      "minimum_accepted_increment": min(accepted_gains, default=0.),
                      "criterion_met": met, "numerical_failures": failures})
        if failures:
            failure = "numerical_failure_retained_last_valid_state"; break
        if met:
            break
    posterior = sbl_posterior_from_gram(stats, gamma, groups=groups, return_covariance=return_covariance)
    costs["small_cholesky_factorizations"] += 1
    costs.update(elapsed_seconds=time.perf_counter()-start, real_rows=stats.n_rows,
                 coefficient_dimension=stats.n_columns,
                 posterior_covariance_rhs_columns=stats.n_columns if return_covariance else 0)
    return SBLResult(gamma, posterior.mean, posterior.covariance, posterior.log_evidence,
                     np.asarray(history), _status(met, iterations, budget, failure), trace, costs)
