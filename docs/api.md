# API and units

The Python package exposes the physical kernels and the two small reference analyses. Arrays use SI units and zero-based DFT bin indices. Default physical arithmetic is float64/complex128.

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
