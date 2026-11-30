"""Independent synthetic examples for the near-field and mathematical APIs."""

from dataclasses import asdict

import numpy as np
from numpy.typing import NDArray

from ._certify import structural_controls
from .b0_training import backproject, plane_delays
from .fidelity import schur_response_errors, worst_response_ratio
from .identifiability import parallel_plane_sensitivity
from .operators import PointKernel, rf_from_bins
from .shared_plane import fit_shared_plane


def synthetic_image(seed: int = 4127) -> tuple[dict, dict[str, NDArray]]:
    """Generate and image two scatterers on a horizontal plane using SI coordinates."""
    rng = np.random.default_rng(seed)
    scan_x = np.linspace(-0.55, 0.55, 9)
    tx = np.column_stack((scan_x, np.zeros_like(scan_x), np.full_like(scan_x, 0.30)))
    offsets = np.column_stack(([-0.17, -0.07, 0.09, 0.20], np.zeros(4), [0.0, 0.03, -0.02, 0.01]))
    tx_rows = np.repeat(tx, len(offsets), axis=0)
    rx_rows = (tx[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    bins = np.arange(323, 1690, 29)
    rf_hz = rf_from_bins(bins)
    truth = np.array([[-0.23, 1.04, 0.30], [0.29, 1.55, 0.30]])
    amplitude = np.array([1.0 + 0.05j, 0.68 - 0.22j])
    probe = PointKernel(tx_rows, rx_rows, rf_hz, truth)
    y = probe.forward(amplitude)
    noise = rng.normal(size=y.size) + 1j * rng.normal(size=y.size)
    y = y + 0.008 * np.linalg.norm(y) / np.linalg.norm(noise) * noise
    z = rng.normal(size=y.size) + 1j * rng.normal(size=y.size)
    lhs, rhs = np.vdot(probe.forward(amplitude), z), np.vdot(amplitude, probe.adjoint(z))
    adjoint_error = float(abs(lhs - rhs) / max(abs(lhs), abs(rhs)))

    x = np.linspace(-0.68, 0.68, 101)
    depth = np.linspace(0.72, 1.94, 110)
    xx, yy = np.meshgrid(x, depth)
    grid = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.30)))
    settings = {
        "bp_fft_oversampling": 12,
        "minimum_spreading_leg_m": 0.025,
        "gain_max": 1.0,
        "gain_regularizer_m": 0.08,
        "gain_reference_m": 1.0,
        "gain_power": 0.0,
    }
    response = np.ones((len(offsets), len(bins)), dtype=np.complex128)
    field, _, _, _ = backproject(
        y.reshape(len(tx), len(offsets), len(bins)),
        response, bins, tx, offsets, grid, settings, np.empty((0, 3)),
    )
    peak = grid[np.argmax(abs(field))]
    summary = {
        "relative_adjoint_error": adjoint_error,
        "synthetic_scatterers": len(truth),
        "measurement_pairs": len(tx_rows),
        "frequency_bins": len(bins),
        "strongest_peak_error_m": float(np.min(np.linalg.norm(truth - peak, axis=1))),
    }
    return summary, {"x": x, "depth": depth, "field": field.reshape(xx.shape), "truth": truth}


def synthetic_range() -> dict:
    """Profile a synchronized parallel-plane return with independent complex gains."""
    baselines = np.array([0.09, 0.21, 0.34, 0.48])
    bins = np.arange(341, 1651, 19)
    distance = 0.87
    tau = plane_delays(distance, baselines)
    rf = rf_from_bins(bins)
    response = np.ones((len(baselines), 4, len(bins)), dtype=np.complex128)
    gain = np.array([1.0, 0.6 + 0.2j, 0.9 - 0.2j, 0.7 + 0.1j])
    observation = gain[:, None, None] * response * np.exp(2j * np.pi * tau[:, None, None] * rf)
    fit, _ = fit_shared_plane(
        observation, response, baselines, bins, np.linspace(0.6, 1.13, 185),
        min_resolved_m=0.62, minimum_relative_peak=0.95, max_basins=10,
    )
    estimate = fit["strongest_interior_candidate_m"] if fit["status"] == "interior_candidate" else None
    return {
        "status": fit["status"], "truth_m": distance, "conditional_candidate_m": estimate,
        "absolute_error_m": abs(estimate - distance) if estimate is not None else None,
    }


def clock_experiment() -> tuple[dict, dict[str, NDArray]]:
    """Measure the clock-profiled sensitivity on a fixed synthetic aperture."""
    baselines = np.array([0.06, 0.19, 0.31, 0.50])
    weights = np.array([1.0, 0.8, 1.1, 0.9])
    distances = np.geomspace(0.22, 22.0, 96)
    rows = [parallel_plane_sensitivity(d, baselines, weights) for d in distances]
    values = np.array([r.fraction for r in rows])
    slope = np.polyfit(np.log(distances[-24:]), np.log(values[-24:]), 1)[0]
    return {
        "aperture_baselines": len(baselines), "distance_samples": len(distances),
        "far_range_log_log_slope": float(slope),
        "sensitivity_at_1m": asdict(parallel_plane_sensitivity(1.0, baselines, weights)),
    }, {
        "distance": distances, "retained": values,
        "lower": np.array([r.lower_fraction for r in rows]),
        "upper": np.array([r.upper_fraction for r in rows]),
        "asymptote": rows[0].far_field_coefficient_m4 / distances**4,
    }


def fidelity_experiment() -> tuple[dict, dict[str, NDArray]]:
    """Compare baseline error and background increment over an independent ridge path."""
    af = np.array([[0.14, 0.0], [0.0, 0.85], [0.07, 0.42], [0.0, 0.2j]])
    bf = np.array([[0.12], [0.03], [0.49], [0.88]])
    ah = np.array([[1., 0.1j], [0.05, 0.85], [0.0, 0.1]])
    bh = np.array([[0.08], [0.05j], [0.21]])
    x = np.array([1., 0.0])
    penalties = np.geomspace(1e-4, 3.0, 64)
    maps = [
        schur_response_errors(af, bf, ah, bh, scatter_penalty=lam, background_penalty=0.3)
        for lam in penalties
    ]
    errors = [m.evaluate(x) for m in maps]
    target = schur_response_errors(af, bf, ah, bh, scatter_penalty=0.2, background_penalty=0.3)
    certificate, _ = worst_response_ratio(target.observation, target.total)
    return {
        "support_size": len(x), "ridge_samples": len(penalties),
        "scatter_penalty": 0.2, "background_penalty": 0.3,
        "same_direction_errors": target.evaluate(x),
        "worst_total_ratio": certificate["ratio"], "certificate_status": certificate["status"],
        "structural_controls": structural_controls(),
    }, {
        "penalty": penalties,
        **{key: np.array([e[key] for e in errors])
           for key in ("baseline_error", "background_increment", "total_error")},
    }


def quick_start(seed: int = 4127) -> dict:
    """Return JSON-ready outcomes for four deterministic CPU examples."""
    image, _ = synthetic_image(seed)
    clock, _ = clock_experiment()
    fidelity, _ = fidelity_experiment()
    return {
        "scope": "independent_synthetic", "seed": seed, "image": image,
        "range": synthetic_range(), "clock": clock, "fidelity": fidelity,
    }
