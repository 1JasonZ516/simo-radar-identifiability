"""Calibration, synchronization and imaging in positive digital DFT coordinates."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar

C0 = 299792458.0
FS = 4e9
N = 4000
DF = FS / N


def compressed(z, bins, length):
    full = np.zeros(z.shape[:-1] + (length,), dtype=np.complex128)
    full[..., bins] = z
    return np.fft.ifft(full, axis=-1) * length


def gate_spectrum(z, bins, inverse_source, centers_s, half_width_ns, flat_fraction=0.0):
    h = compressed(z * inverse_source, bins, N)
    time_s = np.arange(N) / FS
    delta = ((time_s - centers_s[:, None] + 0.5 / DF) % (1 / DF) - 0.5 / DF)
    frac = abs(delta) / (half_width_ns * 1e-9)
    transition = np.clip((frac - flat_fraction)/(1-flat_fraction), 0, 1)
    taper = 0.5 + 0.5 * np.cos(np.pi * transition)
    return np.fft.fft(h * taper, axis=-1)[..., bins] / (N * inverse_source)


def sample_cubic(h, delay):
    n = h.shape[-1]
    x = delay * n * DF
    k = np.floor(x).astype(np.int64)
    a = x - k
    p0, p1, p2, p3 = (np.take_along_axis(h, (k + step) % n, axis=-1) for step in (-1, 0, 1, 2))
    return p1 + 0.5 * a * ((p2 - p0) + a * (
        2*p0 - 5*p1 + 4*p2 - p3 + a * (3*(p1-p2) + p3 - p0)))


@dataclass
class DirectSync:
    bins: np.ndarray
    source_inverse: np.ndarray
    centers_s: np.ndarray
    template: np.ndarray
    reference: np.ndarray
    anchor: np.ndarray
    gate_ns: float
    step_ns: float
    refine_ns: float

    def __post_init__(self):
        self.f = self.bins * DF
        self.centered = self.f - 1e9
        n = int(np.ceil(self.gate_ns / self.step_ns))
        relative = np.linspace(-self.gate_ns, self.gate_ns, 2*n+1)
        t = self.centers_s[self.anchor, None] + relative * 1e-9
        self.md = (np.exp(2j*np.pi*t[..., None]*self.f)
                   * self.source_inverse * np.cos(np.pi*relative/(2*self.gate_ns))[None, :, None])
        self.template_anchor = self.reference[self.anchor]

    def solve(self, z):
        obs = z[self.anchor]
        cross = np.sum(obs * self.template_anchor.conj() * abs(self.source_inverse)**2, axis=0)
        coarse_s = np.argmax(abs(np.fft.fft(np.bincount(self.bins, weights=cross.real, minlength=N)
                                           + 1j*np.bincount(self.bins, weights=cross.imag, minlength=N)))) / FS
        dephase = np.exp(-2j*np.pi*self.f*coarse_s)
        measured = np.einsum("rvk,rk->rv", self.md, obs * dephase)
        energy = np.vdot(measured, measured).real
        if energy <= 0 or not np.isfinite(energy):
            raise ValueError("Anchor gate has no finite observed energy")

        def objective(ns, details=False):
            shifted = self.template_anchor * np.exp(2j*np.pi*self.centered*ns*1e-9)
            design = np.einsum("rvk,rk->rv", self.md, shifted)
            denom = np.vdot(design, design).real
            gamma_centered = np.vdot(design, measured) / max(denom, np.finfo(float).tiny)
            residual = np.linalg.norm(measured - gamma_centered*design)**2 / energy
            if details:
                return residual, gamma_centered
            return residual

        grid = np.linspace(-self.refine_ns, self.refine_ns, 21)
        losses = np.array([objective(ns) for ns in grid])
        k = int(losses.argmin())
        section = (grid[max(0, k-1)], grid[min(len(grid)-1, k+1)])
        fit = minimize_scalar(objective, bounds=section, method="bounded",
                              options={"xatol": 1e-5, "maxiter": 80})
        refine = float(fit.x) if fit.fun < losses[k] else float(grid[k])
        loss, gamma_centered = objective(refine, details=True)
        lag = coarse_s + refine*1e-9
        gamma = gamma_centered * np.exp(-2j*np.pi*1e9*refine*1e-9)
        if abs(gamma) < 1e-8 or not np.isfinite(gamma):
            raise ValueError("Anchor common gain has zero or nonfinite magnitude")
        return lag, gamma, {"coarse_s": float(coarse_s), "tau_s": lag, "gamma": [gamma.real, gamma.imag],
                            "empirical_gate_nmse": float(loss), "coarse_peak_index": int(round(coarse_s*FS)),
                            "refinement_boundary": k in (0, len(grid)-1),
                            "optimizer_success": bool(fit.success), "nfev": int(fit.nfev + len(grid) + 1)}

    def process(self, z):
        lag, gain, info = self.solve(z)
        aligned = z * np.exp(-2j*np.pi*self.f*lag) / gain
        return aligned - self.template, aligned, info

    def gate_energy(self, z, rx):
        # Diagnostic samples on the same compressed-delay coordinate.
        t = self.centers_s[rx, None] + np.arange(-8, 9)*0.125e-9
        h = np.einsum("rvk,rk->rv", np.exp(2j*np.pi*t[..., None]*self.f),
                      z[rx]*self.source_inverse)
        return float(np.vdot(h, h).real)


def make_sync(empty, bins, source_inverse, baseline, anchor, cfg, gate_width=None):
    f = bins * DF
    gate_ns = cfg["direct_gate_half_width_ns"] if gate_width is None else gate_width
    base = baseline / C0
    seed = empty[0]
    h = compressed(seed[anchor] * source_inverse, bins, 4*N)
    peak = np.argmax(abs(h), axis=-1) / (4*FS) - base[anchor]
    circular_delta = (peak - peak[0] + 0.5/DF) % (1/DF) - 0.5/DF
    origin = (peak[0] + np.median(circular_delta)) % (1/DF)
    # The peak location is a digital delay. Physical record start has the opposite sign.
    raw = seed * np.exp(2j*np.pi*f*origin)
    h = compressed(raw * source_inverse, bins, 8*N)
    offsets = np.arange(-40, 41) / (8*FS)
    indices = np.rint((base[:, None] + offsets) * 8*FS).astype(int) % (8*N)
    centers = (base + offsets[np.argmax(abs(np.take_along_axis(h, indices, axis=-1)), axis=-1)])
    provisional = DirectSync(bins, source_inverse, centers, raw, raw, anchor, gate_ns,
                             cfg["sync_gate_sample_step_ns"], cfg["local_sync_refine_half_width_ns"])
    synced = [provisional.process(z)[1] for z in empty]
    aligned = np.stack(synced)
    reference = np.median(aligned.real, axis=0) + 1j*np.median(aligned.imag, axis=0)
    mean_direct = gate_spectrum(reference, bins, source_inverse, centers, gate_ns, flat_fraction=0.55)
    return DirectSync(bins, source_inverse, centers, mean_direct, reference, anchor, gate_ns,
                      cfg["sync_gate_sample_step_ns"], cfg["local_sync_refine_half_width_ns"])


def plane_delays(distance, baseline):
    return np.hypot(2 * np.asarray(distance)[..., None], baseline) / C0


def plane_tensor(y, distances, baseline, bins, s, source_inverse, cfg):
    delays = plane_delays(distances, baseline)
    rf = FS - bins * DF
    e = []
    for row, tau in zip(y, delays, strict=True):
        gated = gate_spectrum(row, bins, source_inverse, tau, cfg["plane_gate_half_width_ns"])
        e.append(gated * np.exp(-2j*np.pi*tau[:, None]*rf) * (tau[:, None]*C0) / s)
    return np.stack(e)


def fit_calibration(e, is_metal, cfg):
    # Relative gauge picked only from this fit pool. Each group keeps a latent spectrum.
    ref = int(np.argmax(np.median(np.mean(abs(e)**2, axis=2), axis=0)))
    ratios = e * e[:, ref:ref+1].conj()
    c = ratios.sum(axis=0) / np.sum(abs(e[:, ref:ref+1])**2, axis=0)
    trace = []
    criterion_met = False
    smooth = cfg["calibration_smooth_bins"]
    stop_reason = "budget_exhausted"
    for _ in range(cfg["calibration_max_updates"]):
        u = np.einsum("gik,ik->gk", e, c.conj()) / np.sum(abs(c)**2, axis=0)
        proposal = np.einsum("gik,gk->ik", e, u.conj()) / np.sum(abs(u)**2, axis=0)
        proposal /= proposal[ref].copy()
        log_amp = gaussian_filter1d(np.log(np.maximum(abs(proposal), 1e-12)), smooth, axis=-1)
        arg = gaussian_filter1d(np.unwrap(np.angle(proposal), axis=-1), smooth, axis=-1)
        proposal = np.exp(log_amp + 1j*arg)
        new_u = np.einsum("gik,ik->gk", e, proposal.conj()) / np.sum(abs(proposal)**2, axis=0)
        cost = float(np.linalg.norm(e - new_u[:, None]*proposal)**2 / np.linalg.norm(e)**2)
        trace.append(cost)
        if len(trace)>1 and cost > trace[-2]:
            stop_reason = "smoothed_update_increased_residual"
            break
        c = proposal
        if len(trace)>1 and abs(cost-trace[-2]) <= cfg["calibration_relative_objective_tolerance"]*trace[-2]:
            criterion_met = True
            stop_reason = "residual_change_tolerance"
            break
    u = np.einsum("gik,ik->gk", e, c.conj()) / np.sum(abs(c)**2, axis=0)
    per_group = np.sum(abs(e-u[:, None]*c)**2, axis=(1, 2)) / np.sum(abs(e)**2, axis=(1, 2))
    quality = np.where(is_metal, per_group, np.inf)
    anchor_index = int(quality.argmin())
    regularizer = (cfg["channel_inverse_ridge_fraction"] * np.median(abs(c), axis=-1, keepdims=True))**2
    correction = c.conj() / (abs(c)**2 + regularizer)
    return c, correction, u[anchor_index], {
        "ref_rx_index": ref, "effective_reference_index": anchor_index,
        "per_group_normalized_residual": per_group.tolist(), "objective_trials": trace,
        "criterion_met": criterion_met, "budget_exhausted": len(trace) >= cfg["calibration_max_updates"],
        "stop_reason": stop_reason,
    }


def calibration_gauge(c, bins, weight):
    f = bins*DF
    w = weight / np.sum(weight)
    delta = f - np.sum(w*f)
    phase = np.unwrap(np.angle(c), axis=-1)
    slope = (phase @ (w*delta)) / (w @ delta**2)
    delay = -slope / (2*np.pi)
    constant = (phase - slope[:, None]*f) @ w
    psi = phase - slope[:, None]*f - constant[:, None]
    return delay, constant, psi


def range_profiles(residual, c, correction, h0, s, bins, baseline, distances, length):
    # MS28 unweighted receiver blocks, explicitly empirical metric.
    response = s * h0 * c * correction
    z = residual * correction
    tau = plane_delays(distances, baseline).T
    h = compressed(z * response.conj(), bins, length)
    u = sample_cubic(h, tau) * np.exp(-2j*np.pi*FS*tau)
    norm = np.sum(abs(response)**2, axis=-1, keepdims=True)
    scores = abs(u)**2 / np.maximum(norm, np.finfo(float).tiny)
    return scores.sum(axis=0), u, scores


def direct_relative_profile(residual, sync, baseline, distances, length):
    """Evaluate MS26's exact excess delay with each receiver's measured direct peak."""
    delay = sync.centers_s[:, None] + plane_delays(distances, baseline).T - baseline[:, None]/C0
    h = compressed(residual * sync.source_inverse, sync.bins, length)
    direct = compressed(sync.reference * sync.source_inverse, sync.bins, length)
    scale = abs(sample_cubic(direct, sync.centers_s[:, None]))
    return np.median(abs(sample_cubic(h, delay))/np.maximum(scale, np.finfo(float).tiny), axis=0)


def check_fast_focus(bins, response, residual, factor, seed):
    rng = np.random.default_rng(seed)
    delay = rng.uniform(0, 24e-9, (len(response), 16))
    coeff = residual*response.conj()
    h = compressed(coeff, bins, N*factor)
    fast = sample_cubic(h, delay)*np.exp(-2j*np.pi*FS*delay)
    direct = np.einsum("rik,rk->ri", np.exp(-2j*np.pi*delay[..., None]*(FS-bins*DF)), coeff)
    relative = np.linalg.norm(fast-direct)/np.linalg.norm(direct)
    return float(relative), delay, direct, fast


def backproject(residual, response, bins, tx, offsets, points, cfg, psf_points):
    length = N*cfg["bp_fft_oversampling"]
    result = np.zeros(len(points), dtype=np.complex128)
    gained = np.zeros_like(result)
    psf = np.zeros((len(psf_points), len(points)), dtype=np.complex128)
    diag = np.zeros(len(points))
    rf = FS-bins*DF
    gain_model = lambda r: np.minimum(cfg["gain_max"], ((r + cfg["gain_regularizer_m"]) /
                                      (cfg["gain_reference_m"] + cfg["gain_regularizer_m"]))**cfg["gain_power"])
    floor = cfg["minimum_spreading_leg_m"]
    energy = np.sum(abs(response)**2, axis=-1)
    for data, t in zip(residual, tx, strict=True):
        rt = np.linalg.norm(points - t, axis=-1)
        rt_psf = np.linalg.norm(psf_points - t, axis=-1)
        r = t + offsets
        rr = np.linalg.norm(points[None] - r[:, None], axis=-1)
        tau = (rt+rr)/C0
        tau_psf = (rt_psf+np.linalg.norm(psf_points[None]-r[:, None], axis=-1))/C0
        spread = 1/(np.maximum(rt, floor)*np.maximum(rr, floor))
        coefficients = data * response.conj()
        h = compressed(coefficients, bins, length)
        carrier = np.exp(-2j*np.pi*FS*tau)
        focused = spread*carrier*sample_cubic(h, tau)
        result += focused.sum(axis=0)
        gained += (focused*gain_model(C0*tau/2)).sum(axis=0)
        diag += np.sum(spread**2*energy[:, None], axis=0)
        for k in range(len(psf_points)):
            model = (np.exp(2j*np.pi*tau_psf[:, k, None]*rf) * response
                     / (np.maximum(rt_psf[k], floor)
                        * np.maximum(np.linalg.norm(psf_points[k]-r, axis=1), floor))[:, None])
            h_psf = compressed(model*response.conj(), bins, length)
            psf[k] += (spread*carrier*sample_cubic(h_psf, tau)).sum(axis=0)
    return result/diag, gained/diag, diag, psf/diag
