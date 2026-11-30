"""Near-field SIMO radar operators and finite-dimensional analysis."""

from .fidelity import ResponseErrors, schur_response_errors, worst_response_ratio
from .identifiability import ClockSensitivity, parallel_plane_sensitivity, projected_gram
from .operators import C0, PointKernel, rf_from_bins

__version__ = "1.0.0"
__all__ = [
    "C0", "ClockSensitivity", "PointKernel", "ResponseErrors",
    "parallel_plane_sensitivity", "projected_gram", "rf_from_bins",
    "schur_response_errors", "worst_response_ratio",
]
