"""Held-response error identities and finite-support sensitivity ratios."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve

from ._certify import gram, same_vector, worst


@dataclass(frozen=True)
class ResponseErrors:
    """Held maps from scatterer coefficients to clean response and errors."""

    observation: NDArray[np.complex128]
    baseline: NDArray[np.complex128]
    increment: NDArray[np.complex128]

    @property
    def total(self) -> NDArray[np.complex128]:
        """Total error operator for the joint estimator."""
        return self.baseline + self.increment

    def evaluate(self, coefficients: ArrayLike) -> dict:
        """Evaluate all terms on one direction using its clean held norm."""
        return same_vector(np.asarray(coefficients), self.observation, self.baseline, self.increment)


def schur_response_errors(
    fit_scatter: ArrayLike,
    fit_background: ArrayLike,
    held_scatter: ArrayLike,
    held_background: ArrayLike,
    *,
    scatter_penalty: float,
    background_penalty: float,
) -> ResponseErrors:
    """Build dense FP64/complex128 reference maps for a scatter-only input.

    Fit and held matrices have rows in their respective whitened response
    coordinates. Their columns represent fixed scatterer and background bases.
    Strictly positive ridge penalties make the fit normal blocks positive definite.
    The routine uses Cholesky solves for Q and its Schur complement. Intended
    for finite supports and independent small references.
    """
    af, bf, ah, bh = (
        np.asarray(x, dtype=np.complex128)
        for x in (fit_scatter, fit_background, held_scatter, held_background)
    )
    lam, mu = float(scatter_penalty), float(background_penalty)
    if not all(x.ndim == 2 and min(x.shape) > 0 and np.all(np.isfinite(x)) for x in (af, bf, ah, bh)):
        raise ValueError("Supply four nonempty finite matrices.")
    p, q = af.shape[1], bf.shape[1]
    if (af.shape[0] != bf.shape[0] or ah.shape[0] != bh.shape[0]
            or ah.shape[1] != p or bh.shape[1] != q):
        raise ValueError("Fit and held bases must have matching column counts and within-split rows.")
    if not np.isfinite(lam) or not np.isfinite(mu) or min(lam, mu) <= 0:
        raise ValueError("Both ridge penalties must be positive and finite.")

    cross = gram(af, bf)
    q_factor = cho_factor(gram(af, af) + lam * np.eye(p))
    k = cho_solve(q_factor, cross)
    schur = gram(bf, bf) + mu * np.eye(q) - cross.conj().T @ k
    s_factor = cho_factor((schur + schur.conj().T) / 2)
    baseline = -lam * cho_solve(q_factor, ah.conj().T).conj().T
    increment = lam * (bh - ah @ k) @ cho_solve(s_factor, k.conj().T)
    return ResponseErrors(ah, baseline, increment)


def worst_response_ratio(response: ArrayLike, error: ArrayLike) -> tuple[dict, NDArray | None]:
    """Compute sup ||error @ x|| / ||response @ x|| on a fixed support.

    A positive definite denominator Gram gives a whitened eigenproblem.
    Numerically unresolved ranks retain that status. An exactly zero
    response gives either an unbounded certificate or no informative response.
    """
    a, e = (np.asarray(x, dtype=np.complex128) for x in (response, error))
    if (a.ndim != 2 or e.ndim != 2 or min(a.shape) == 0 or min(e.shape) == 0
            or a.shape[1] != e.shape[1] or not np.all(np.isfinite(a)) or not np.all(np.isfinite(e))):
        raise ValueError("Response and error must be finite matrices with the same nonzero column count.")
    return worst(gram(e, e), gram(a, a), exact_zero_denominator=not np.any(a))
