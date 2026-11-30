"""Optional Torch/CUDA reference backend.

Import leaves Torch and CUDA unloaded. Geometry, distances and phase use
float64 for both complex accumulation modes.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import time

import numpy as np

C0 = 299792458.0
PHASE_ID = "positive_digital_second_zone_v04"


def require_torch():
    try:
        return importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise RuntimeError("PyTorch is not installed; CUDA backend was not executed") from exc
        raise


def configure_reference_precision(torch):
    """Disable TF32 using one API family only, selected by runtime capability.

    PyTorch CUDA semantics explicitly excludes mixing new fp32_precision and
    legacy allow_tf32 controls. This must be checked on the installed version.
    https://docs.pytorch.org/docs/2.15/notes/cuda.html
    """
    settings = {"amp_enabled": False, "tf32_requested": False,
                "geometry_dtype": "float64", "phase_dtype": "float64"}
    matmul = torch.backends.cuda.matmul
    if hasattr(torch.backends, "fp32_precision") and hasattr(matmul, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        matmul.fp32_precision = "ieee"
        settings["precision_api"] = "fp32_precision"
        settings["global_fp32_precision"] = str(torch.backends.fp32_precision)
        settings["cuda_matmul_fp32_precision"] = str(matmul.fp32_precision)
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "fp32_precision"):
            torch.backends.cudnn.fp32_precision = "ieee"
            settings["cudnn_fp32_precision"] = str(torch.backends.cudnn.fp32_precision)
            for operation in ("conv", "rnn"):
                backend = getattr(torch.backends.cudnn, operation, None)
                if backend is not None and hasattr(backend, "fp32_precision"):
                    backend.fp32_precision = "ieee"
                    settings[f"cudnn_{operation}_fp32_precision"] = str(backend.fp32_precision)
        if settings["cuda_matmul_fp32_precision"] != "ieee":
            raise RuntimeError("Unable to verify IEEE CUDA matmul precision")
    elif hasattr(matmul, "allow_tf32"):
        matmul.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        settings["precision_api"] = "legacy_allow_tf32"
        settings["cuda_matmul_allow_tf32"] = bool(matmul.allow_tf32)
        if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
            settings["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        if settings["cuda_matmul_allow_tf32"]:
            raise RuntimeError("Unable to disable CUDA TF32")
    else:
        raise RuntimeError("Installed Torch exposes no verified TF32 control")
    settings["torch_version"] = str(torch.__version__)
    return settings


@contextmanager
def no_autocast(torch):
    """Explicitly disable AMP for all reference and precision-candidate work."""
    if hasattr(torch, "autocast"):
        context = torch.autocast(device_type="cuda", enabled=False)
    elif hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
        context = torch.cuda.amp.autocast(enabled=False)
    else:
        raise RuntimeError("Installed Torch exposes no supported autocast-disable context")
    with context:
        yield


def _xyz(value, name):
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} coordinates must be real")
    arr = np.array(arr, dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape[1] != 3 or not len(arr) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a nonempty finite [N,3] array")
    return arr


class TorchPointKernel:
    """Chunked point-node map equivalent to simo_radar.operators.PointKernel.

    Kernel = H/(Rt*Rr) * weight * exp(+i 2*pi*rf*(Rt+Rr)/c).
    Output order is measurement*K+frequency. Host enqueue time is explicitly
    distinguished from synchronized CUDA timing, which the benchmark records.
    """
    def __init__(self, tx_m, rx_m, rf_hz, nodes_m, weights=None, transfer=None,
                 obs_chunk=512, node_chunk=128, dtype="complex128", device="cuda:0"):
        torch = require_torch(); self.torch = torch
        tx = _xyz(tx_m, "tx"); rx = _xyz(rx_m, "rx"); nodes = _xyz(nodes_m, "nodes")
        if tx.shape != rx.shape:
            raise ValueError("Tx/Rx measurement shapes differ")
        rf = np.asarray(rf_hz)
        if np.iscomplexobj(rf):
            raise ValueError("RF frequencies must be real")
        rf = np.array(rf, dtype=np.float64, copy=True)
        if rf.ndim != 1 or not rf.size or np.any(rf <= 0) or not np.all(np.isfinite(rf)):
            raise ValueError("Positive finite RF frequencies are required")
        self.M, self.K, self.Q = len(tx), len(rf), len(nodes)
        self.shape = (self.M*self.K, self.Q)
        dtype_name = np.dtype(dtype).name if not isinstance(dtype, str) else dtype
        if dtype_name not in {"complex64", "complex128"}:
            raise ValueError("Choose explicit complex64 or complex128")
        self.dtype_name = dtype_name
        self.dtype = torch.complex128 if dtype_name == "complex128" else torch.complex64
        self.device = torch.device(device)
        for value, name in [(obs_chunk, "obs_chunk"), (node_chunk, "node_chunk")]:
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.obs_chunk, self.node_chunk = int(obs_chunk), int(node_chunk)
        w = np.ones(self.Q) if weights is None else np.asarray(weights)
        if np.iscomplexobj(w):
            raise ValueError("Quadrature weights must be real")
        w = np.array(w, dtype=np.float64, copy=True)
        if w.shape != (self.Q,) or not np.all(np.isfinite(w)):
            raise ValueError("Finite node weights are required")
        h = np.broadcast_to(1.+0j if transfer is None else transfer, (self.M,self.K))
        h = np.array(h, dtype=np.complex128, copy=True).ravel()
        if not np.all(np.isfinite(h)):
            raise ValueError("Nonfinite transfer")
        self.tx = torch.as_tensor(tx, dtype=torch.float64, device=self.device)
        self.rx = torch.as_tensor(rx, dtype=torch.float64, device=self.device)
        self.nodes = torch.as_tensor(nodes, dtype=torch.float64, device=self.device)
        self.rf = torch.as_tensor(rf, dtype=torch.float64, device=self.device)
        self.weights = torch.as_tensor(w, dtype=torch.float64, device=self.device)
        self.transfer = torch.as_tensor(h, dtype=self.dtype, device=self.device)
        self.stats = {"forward_calls": 0, "adjoint_calls": 0, "kernel_evaluations": 0,
                      "max_kernel_elements": 0, "host_enqueue_seconds": 0.}

    def blocks(self):
        for i in range(0, self.shape[0], self.obs_chunk):
            for j in range(0, self.Q, self.node_chunk):
                yield slice(i,min(i+self.obs_chunk,self.shape[0])), slice(j,min(j+self.node_chunk,self.Q))

    def block(self, observations, nodes):
        torch = self.torch
        index = torch.arange(observations.start, observations.stop, device=self.device)
        measurement = torch.div(index, self.K, rounding_mode="floor")
        frequency = index % self.K
        rt = torch.linalg.vector_norm(self.nodes[nodes][None,:,:]-self.tx[measurement,None,:], dim=2)
        rr = torch.linalg.vector_norm(self.nodes[nodes][None,:,:]-self.rx[measurement,None,:], dim=2)
        if bool(torch.any(rt <= 0).item()) or bool(torch.any(rr <= 0).item()):
            raise ValueError("Scatterer coincides with a sensor; spreading model is undefined")
        phase = (2*np.pi/C0)*self.rf[frequency,None]*(rt+rr)
        # Compute complex exponential in complex128 and cast only the completed
        # kernel, matching the CPU complex64 candidate's float64 phase policy.
        kernel = (self.transfer[observations,None]/(rt*rr))*torch.exp(1j*phase)*self.weights[nodes][None,:]
        self.stats["kernel_evaluations"] += int(kernel.numel())
        self.stats["max_kernel_elements"] = max(self.stats["max_kernel_elements"], int(kernel.numel()))
        return kernel.to(dtype=self.dtype)

    def _vector(self, value, length, name):
        tensor = self.torch.as_tensor(value, dtype=self.dtype, device=self.device)
        if tensor.ndim != 1 or tensor.numel() != length or not bool(self.torch.isfinite(tensor).all().item()):
            raise ValueError(f"Invalid {name} vector")
        return tensor

    def forward(self, coefficients):
        start = time.perf_counter(); a = self._vector(coefficients, self.Q, "coefficient")
        out = self.torch.zeros(self.shape[0], dtype=self.dtype, device=self.device)
        for ob, nb in self.blocks():
            out[ob] += self.block(ob, nb)@a[nb]
        self.stats["forward_calls"] += 1
        self.stats["host_enqueue_seconds"] += time.perf_counter()-start
        return out

    def adjoint(self, observations):
        start = time.perf_counter(); z = self._vector(observations, self.shape[0], "observation")
        out = self.torch.zeros(self.Q, dtype=self.dtype, device=self.device)
        for ob, nb in self.blocks():
            out[nb] += self.block(ob, nb).conj().T@z[ob]
        self.stats["adjoint_calls"] += 1
        self.stats["host_enqueue_seconds"] += time.perf_counter()-start
        return out

    def dense_reference(self, max_elements=2_000_000):
        if self.shape[0]*self.shape[1] > max_elements:
            raise MemoryError("Dense Torch reference restricted to small numerical checks")
        result = self.torch.empty(self.shape, dtype=self.dtype, device=self.device)
        for ob, nb in self.blocks():
            result[ob, nb] = self.block(ob, nb)
        return result


def torch_dense_sbl_statistics(design, residual, diagonal, gamma, *, device="cuda:0",
                                max_real_rows=512):
    """Small FP64 SBL Gram/Woodbury solve/logdet check, no fitting or GPU speed claim.

    Inputs use canonical real-stack order and proper complex gamma/2 priors.
    The base is diagonal in this deployment smoke test. Runtime callers must
    measure and compare outputs with independent dense NumPy calculations.
    """
    torch = require_torch()
    b = np.asarray(design)
    r = np.asarray(residual); d0 = np.asarray(diagonal); g = np.asarray(gamma)
    if any(np.iscomplexobj(x) for x in (b,r,d0,g)):
        raise ValueError("SBL reference inputs must be real-stack arrays")
    b = np.asarray(b,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
    d0=np.asarray(d0,dtype=np.float64);g=np.asarray(g,dtype=np.float64)
    if g.ndim != 1 or b.ndim != 2 or b.shape[0] > max_real_rows or b.shape[1] != 2*len(g):
        raise ValueError("SBL reference shape exceeds its small canonical contract")
    if r.shape != (b.shape[0],) or d0.shape != r.shape or g.ndim != 1:
        raise ValueError("SBL reference input dimensions differ")
    if any(not np.all(np.isfinite(x)) for x in (b,r,d0,g)) or np.any(d0 <= 0) or np.any(g < 0):
        raise ValueError("SBL reference has invalid covariance or nonfinite values")
    bt=torch.as_tensor(b,dtype=torch.float64,device=device)
    rt=torch.as_tensor(r,dtype=torch.float64,device=device)
    dt=torch.as_tensor(d0,dtype=torch.float64,device=device)
    variance=torch.as_tensor(np.r_[g/2,g/2],dtype=torch.float64,device=device)
    gram=bt.T@(bt/dt[:,None]);base_rhs=rt/dt
    root=torch.sqrt(variance);v=bt*root[None,:]
    h=torch.eye(b.shape[1],dtype=torch.float64,device=device)+(root[:,None]*gram)*root[None,:]
    chol=torch.linalg.cholesky((h+h.T)/2)
    small_rhs=v.T@base_rhs
    solved_small=torch.cholesky_solve(small_rhs[:,None],chol)[:,0]
    solution=base_rhs-(v/dt[:,None])@solved_small
    logdet=torch.log(dt).sum()+2*torch.log(torch.diagonal(chol)).sum()
    posterior_mean=variance*(bt.T@solution)
    log_evidence=-.5*(rt@solution+logdet+b.shape[0]*np.log(2*np.pi))
    return {"gram":gram,"solve":solution,"logdet":logdet,
            "posterior_mean":posterior_mean,"log_evidence":log_evidence,
            "costs":{"gram_assemblies":1,"small_cholesky_factorizations":1,
                     "real_rows":b.shape[0],"coefficient_dimension":b.shape[1]}}
