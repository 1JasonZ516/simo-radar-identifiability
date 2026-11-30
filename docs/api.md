# API and units

The Python package exposes the physical kernels and the two small reference analyses. Arrays use SI units and zero-based DFT bin indices. Default physical arithmetic is float64/complex128.

## Minimal usage

### Range sensitivity with a common clock

The distance and baselines are in metres, and the weights specify relative frequency sensitivity. The retained fraction and its finite-distance bounds are dimensionless.

```python
from simo_radar import parallel_plane_sensitivity

result = parallel_plane_sensitivity(
    distance_m=2.0,
    baselines_m=[0.10, 0.25, 0.50],
    weights=[1.0, 1.0, 1.0],
)
assert result.lower_fraction <= result.fraction <= result.upper_fraction
print(f"Retained sensitivity: {result.fraction:.3e}")
```

### Schur held-response error and worst direction

These synthetic matrices have observation rows and scatterer or background columns. The two splits use compatible fit and held coordinates. Error ratios use the held scatterer-only response norm.

```python
import numpy as np

from simo_radar import schur_response_errors, worst_response_ratio

error = schur_response_errors(
    fit_scatter=[[1.0, 0.0], [0.0, 0.8], [0.2, 0.0]],
    fit_background=[[0.3], [0.0], [1.0]],
    held_scatter=[[0.8, 0.0], [0.0, 1.2]],
    held_background=[[0.5], [0.0]],
    scatter_penalty=0.1,
    background_penalty=0.2,
)
certificate, direction = worst_response_ratio(error.observation, error.total)
assert certificate["status"] == "certified_on_fixed_support"
assert direction is not None
terms = error.evaluate(direction)
np.testing.assert_allclose(certificate["ratio"], terms["total_error"])
print(f"Worst held-response ratio: {certificate['ratio']:.3f}")
```

## Module map

The source names identify the original research modules. `b0_training` contains calibration, synchronization, and imaging primitives. `co11_delay` handles delay and path association. `co11_profile` handles clock and gain profiling.

| Module | Entry point | Required inputs and outputs |
| --- | --- | --- |
| operators | PointKernel, rf_from_bins | Tx and Rx arrays of shape (M, 3), scatterer coordinates (Q, 3) in m, and K RF frequencies in Hz. Forward maps Q complex coefficients to M × K flattened samples. Adjoint reverses that map with conjugation. |
| operators | real_stack, real_design, RealProcessedOperator, SupportedWhitener | Global real/imaginary stacking, measurement processing and supported real covariance whitening. Supply the metric in the same output coordinates as the observation. |
| b0_training | fit_calibration, calibration_gauge | Supply phase-aligned group × receiver × frequency calibration spectra, group material indicators, and explicit fit settings. Fit returns relative complex response, regularized inverse, effective reference spectrum, and diagnostics. The gauge splits phase into a delay in s, a constant, and a residual in rad. |
| b0_training | DirectSync, make_sync, backproject | Sync takes a declared direct template and anchor indices. Alignment returns template-subtracted and aligned spectra, a relative clock in s, and gain diagnostics. Backprojection takes scan × receiver × frequency data and an m-coordinate grid. It returns complex normalized images, a normal-diagonal weight and point-spread responses. |
| shared_plane | fit_shared_plane, distance_from_delay | Provide native bins, baselines in m, a range grid in m, matched receiver × period × frequency spectra, and candidate bounds. The profile reports the strongest interior candidate separately from interface-qualified range. Delay inversion is conditional on the modeled and correctly associated total path. |
| co11_profile, co11_delay | profile_c, extract_d, match_joint_clock | Timing and path-association diagnostics. Declare the real metric, allowable clock region, response, and geometry. |
| identifiability | parallel_plane_sensitivity, projected_gram | Supply distance and baselines in m and frequency-sensitivity weights, or matched real-parameter tangents. Returns scaled absolute sensitivities, retained fractions and bounds, or the projected Gram. |
| fidelity | schur_response_errors, worst_response_ratio | Provide fit and held scatterer/background matrices in consistent coordinates and positive penalties. Returns held response-error maps, or a ratio and direction with a numerical status. |
| inverse-problem modules | continuous.Primitive, continuous.ContinuousOperator, continuous_fit.fit_fixed_support | Parametric points, line and surface primitives with explicit quadrature, derivatives and fixed-support variable projection. |
| inverse-problem modules | support.group_sparse_solve, support.sbl_coordinate_solve | Real-stack group-sparse optimization and SBL reference routines. Stopping criteria and KKT or conditioning information accompany fitted results. |
| extensions | inr.ComplexMLP, multipath.reflected_path, torch_backend.TorchPointKernel | Implicit complex fields, finite reflecting/transmitting geometry, and optional PyTorch block operators. |

The original access-controlled production orchestration belongs to the research archive. The package consumes caller-supplied arrays and includes synthetic examples. Data owners remain the source of permission for measured inputs. The CUDA path retains float64 geometry and supports explicit precision checks. The current verification suite exercises CPU paths.
