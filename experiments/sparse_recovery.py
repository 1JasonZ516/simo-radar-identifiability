"""Run a data-independent group-sparse inverse problem on a fixed point support."""

import json
from dataclasses import asdict

import numpy as np
from simo_radar import PointKernel, rf_from_bins
from simo_radar.operators import complex_unstack, real_design, real_stack
from simo_radar.support import complex_groups, group_sparse_solve


def run() -> dict:
    """Fit one two-scatterer scene with 12 candidate points."""
    rng = np.random.default_rng(729)
    x = np.linspace(-0.61, 0.67, 12)
    tx = np.column_stack((x, np.zeros_like(x), np.full_like(x, 0.31)))
    rx = tx + np.array([0.16, 0.0, 0.035])
    points = np.column_stack((0.7 * x, np.linspace(0.8, 1.48, x.size), np.full_like(x, 0.32)))
    rf = rf_from_bins(np.arange(365, 1620, 31))
    design = PointKernel(tx, rx, rf, points).dense_reference()
    design /= np.linalg.norm(design, axis=0)
    truth = np.zeros(x.size, dtype=np.complex128)
    truth[[3, 9]] = [1.0 + 0.15j, 0.72 - 0.3j]
    observation = design @ truth
    observation += 0.001 * (rng.normal(size=len(observation)) + 1j * rng.normal(size=len(observation)))
    model = group_sparse_solve(
        real_design(design), real_stack(observation), groups=complex_groups(len(truth)),
        regularization=0.015, max_iterations=1500, tolerance=1e-9,
    )
    fitted = complex_unstack(model.coefficients)
    recovered = np.flatnonzero(abs(fitted) >= 0.1).tolist()
    return {
        "scope": "synthetic_fixed_dictionary", "seed": 729, "scenes": 1,
        "rows": len(observation), "candidate_points": len(points), "true_support": [3, 9],
        "recovered_support": recovered, "detection_threshold": 0.1,
        "complex_coefficient_error": float(np.linalg.norm(fitted - truth) / np.linalg.norm(truth)),
        "kkt_residual": model.kkt_residual,
        "solver_status": asdict(model.status),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
