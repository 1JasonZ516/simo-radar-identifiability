"""Physical inverse-to-prediction adapters in the shared point-kernel coordinates."""
from dataclasses import dataclass

import numpy as np

from .operators import PointKernel


def cell_measure(edges):
    """Cartesian cell measures with ij indexing. Coordinates must be edges, in m."""
    widths = [np.diff(np.asarray(edge, dtype=float)) for edge in edges]
    if not 1 <= len(widths) <= 3 or any(
            w.ndim != 1 or not w.size or not np.all(np.isfinite(w) & (w > 0)) for w in widths):
        raise ValueError("Provide one to three finite ascending physical edge vectors")
    return np.prod(np.stack(np.meshgrid(*widths, indexing="ij")), axis=0).ravel()


@dataclass(frozen=True)
class IntegratedScene:
    """Immutable support in global metre coordinates and integrated complex q."""
    nodes_m: np.ndarray
    q: np.ndarray

    def __post_init__(self):
        nodes = np.array(self.nodes_m, dtype=float, copy=True)
        q = np.array(self.q, dtype=np.complex128, copy=True)
        if (nodes.ndim != 2 or nodes.shape != (len(q), 3) or q.ndim != 1
                or not q.size or not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(q))):
            raise ValueError("Invalid integrated scene")
        nodes.setflags(write=False)
        q.setflags(write=False)
        object.__setattr__(self, "nodes_m", nodes)
        object.__setattr__(self, "q", q)

    @classmethod
    def from_density(cls, nodes_m, density, measure_m_d):
        density = np.asarray(density, complex)
        measure = np.asarray(measure_m_d, float)
        if density.shape != measure.shape or np.any(measure <= 0) or not np.all(np.isfinite(measure)):
            raise ValueError("Density requires one positive physical measure for each cell")
        return cls(nodes_m, density*measure)

    def predict(self, tx_m, rx_m, rf_hz, transfer=None):
        # Unit quadrature weight here because q already includes the measure.
        return PointKernel(tx_m, rx_m, rf_hz, self.nodes_m, transfer=transfer).forward(self.q)


def coherent_adapters(design, observation, frequencies, relative_floor=1e-12):
    """Normalized-adjoint fitted q and explicit CF-on-coefficients variant.

    Training-only complex Euclidean scoring. Non-circular noise models require
    their own declared real-stack metric and inverse fit. CF maps may also be
    displayed while retaining the unweighted BP scene as the prediction input.
    """
    design = np.asarray(design, complex)
    y = np.asarray(observation, complex)
    if (design.ndim != 2 or y.shape != (len(design),) or frequencies < 1
            or len(y) % frequencies or not np.isfinite(relative_floor) or relative_floor <= 0
            or not np.all(np.isfinite(design)) or not np.all(np.isfinite(y))):
        raise ValueError("Incomplete frequency/Rx layout or invalid adapter input")
    diag = np.sum(abs(design)**2,axis=0)
    supported = diag > max(np.max(diag,initial=0)*relative_floor,np.finfo(float).tiny)
    if not supported.all():
        raise ValueError(f"Unidentifiable BP atoms: {np.flatnonzero(~supported).tolist()}")
    by_rx = (design.conj()*y[:,None]).reshape(-1,frequencies,design.shape[1]).sum(axis=1)
    adj = np.sum(by_rx,axis=0)
    denom = len(by_rx)*np.sum(abs(by_rx)**2,axis=0)
    coherence = np.divide(abs(adj)**2,denom,out=np.zeros_like(diag),where=denom>0)
    np.clip(coherence,0,1,out=coherence)
    return adj/diag, coherence, diag
