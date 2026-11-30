"""Deterministic sensitivity after profiling real nuisance parameters."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .operators import C0


@dataclass(frozen=True)
class ClockSensitivity:
    """Sensitivity in squared seconds per square metre, before weight scaling."""

    known_clock: float
    profiled_clock: float
    fraction: float
    lower_fraction: float
    upper_fraction: float
    far_field_coefficient_m4: float


def parallel_plane_sensitivity(
    distance_m: float, baselines_m: ArrayLike, weights: ArrayLike
) -> ClockSensitivity:
    """Evaluate phase-only perpendicular-range sensitivity for a parallel plane.

    Weights are proportional to the within-channel RF frequency second moment
    after eliminating independent complex gains. Normalize them by their sum.
    The profiled result eliminates one common time offset. The bounds are
    finite-distance bounds on the retained fraction. The far-field coefficient
    multiplies distance_m**-4 under fixed baselines and weights.
    """
    d = float(distance_m)
    b = np.asarray(baselines_m, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (
        not np.isfinite(d) or d <= 0 or b.ndim != 1 or b.size == 0
        or w.shape != b.shape or not np.all(np.isfinite(b)) or np.any(b < 0)
        or not np.all(np.isfinite(w)) or np.any(w < 0) or np.max(w) == 0
    ):
        raise ValueError("Use positive distance, finite baselines and nonnegative informative weights.")
    w = w / np.max(w)
    informative = w > 0
    b = b[informative]
    w = w[informative] / w.sum()
    s = b**2
    q = (0.5 * b / d) ** 2
    root = np.sqrt(1.0 + q)
    g = 1.0 / root
    # g - 1 evaluated without subtraction, for far-range variance.
    offset = -q / (root * (1.0 + root))
    variance = float(w @ (offset - w @ offset) ** 2)
    mean_square = float(w @ g**2)
    var_s = float(w @ (s - w @ s) ** 2)
    coefficient = var_s / 64.0
    # Pairwise variance and the extrema of |dg/ds| give lower/upper bounds.
    base = coefficient / d**4 / mean_square
    unit_factor = (2.0 / C0) ** 2
    return ClockSensitivity(
        unit_factor * mean_square,
        unit_factor * variance,
        variance / mean_square,
        base / (1.0 + float(q.max())) ** 3,
        base / (1.0 + float(q.min())) ** 3,
        coefficient,
    )


def projected_gram(
    jacobian: ArrayLike, nuisance: ArrayLike, *, rtol: float | None = None
) -> NDArray[np.float64]:
    """Return the real Gram after orthogonal nuisance projection.

    Columns are tangents of real parameters. Both inputs must share the
    measurement rows and already incorporate the chosen metric's whitening.
    Complex arrays use the global real/imaginary stack. Rank is determined
    by a relative singular-value tolerance.
    """
    j, n = np.asarray(jacobian), np.asarray(nuisance)
    if (
        j.ndim != 2 or n.ndim != 2 or j.shape[0] != n.shape[0]
        or min(j.shape) == 0 or not np.all(np.isfinite(j)) or not np.all(np.isfinite(n))
    ):
        raise ValueError("Supply finite tangent matrices with matching measurement rows.")
    if rtol is not None and (not np.isfinite(rtol) or not 0 <= rtol < 1):
        raise ValueError("rtol must be in [0, 1).")
    if np.iscomplexobj(j) or np.iscomplexobj(n):
        j = np.concatenate((j.real, j.imag), axis=0)
        n = np.concatenate((n.real, n.imag), axis=0)
    j, n = np.asarray(j, dtype=np.float64), np.asarray(n, dtype=np.float64)
    if n.shape[1] > 0:
        u, singular, _ = np.linalg.svd(n, full_matrices=False)
        tolerance = rtol if rtol is not None else np.finfo(float).eps * max(n.shape)
        basis = u[:, singular > tolerance * singular[0]]
        j = j - basis @ (basis.T @ j)
    return j.T @ j
