"""Finite rectangular-ray geometry and tied entity path tables (AC-01).

Implements the existing v0.4 V4-P01--P08/P17--P23/P34 geometry contract.
Only nondispersive, real, positive refractive indices and planar rectangular
faces/slabs are supported.  No material fit, diffraction, Fresnel/Jones solve,
ray-tube focusing, arbitrary mixed chain, or measured-data result is implied.

Invalid physical branches return PathResult(valid=False) with absent lengths.
Invalid configuration objects raise ValueError.  Neither invalid geometry nor
nonfinite data is repaired by clipping, deleting negative widths, or changing
the topology.  Numerical margins are explicit validity tolerances, not an
amplitude cutoff or a claim about physical edge diffraction.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import wraps
import math
from typing import Mapping, Sequence

import numpy as np

C0_M_PER_S = 299792458.0


def _norm(x):
    # hypot avoids the squared-norm underflow responsible for some near-normal
    # failures; it also avoids overflow from squaring finite large coordinates.
    return math.hypot(*(float(v) for v in np.asarray(x).ravel()))


def _frozen_array(value, shape, name):
    out = np.array(value, dtype=np.float64, copy=True)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite array of shape {shape}")
    out.setflags(write=False)
    return out


def _validate_frame(value):
    out = _frozen_array(value, (3, 3), "frame")
    if not np.allclose(out.T @ out, np.eye(3), atol=1e-10, rtol=0) or abs(np.linalg.det(out)-1) > 1e-10:
        raise ValueError("frame must be in SO(3); normal and tangents are not normalized silently")
    return out


def _positive(value, name):
    if not isinstance(value, (float, int, np.floating, np.integer)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _identifier(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class RayPolicy:
    """Freeze these mathematical-check tolerances before production use.

    max_rf_hz is optional for pure geometry.  A deployment must supply its
    retained highest RF to audit the root-residual phase bound.  The bound
    concerns the root solve, not roundoff in every later forward operation.
    """
    side_margin_m: float = 1e-9
    edge_margin_m: float = 1e-9
    min_segment_m: float = 1e-9
    coordinate_tolerance_m: float = 1e-10
    min_cosine: float = 1e-8
    lateral_tolerance_m: float = 1e-12
    optical_tolerance_m: float = 1e-10
    stationarity_tolerance: float = 1e-9
    phase_tolerance_rad: float = 1e-6
    max_root_iterations: int = 128
    max_rf_hz: float | None = None

    def __post_init__(self):
        for name in ("side_margin_m", "edge_margin_m", "min_segment_m", "coordinate_tolerance_m", "min_cosine", "lateral_tolerance_m", "optical_tolerance_m", "stationarity_tolerance", "phase_tolerance_rad"):
            _positive(getattr(self, name), name)
        if self.min_cosine >= 1:
            raise ValueError("min_cosine must be below one")
        if isinstance(self.max_root_iterations, bool) or not isinstance(self.max_root_iterations, (int, np.integer)) or self.max_root_iterations < 1:
            raise ValueError("max_root_iterations must be a positive integer")
        if self.max_rf_hz is not None:
            _positive(self.max_rf_hz, "max_rf_hz")


DEFAULT_POLICY = RayPolicy()


@dataclass(frozen=True)
class FiniteFace:
    center_m: np.ndarray
    frame: np.ndarray
    halfwidth_m: np.ndarray
    side: int = -1
    face_id: str = "face"
    solid_id: str | None = None
    slab_face: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "center_m", _frozen_array(self.center_m, (3,), "center_m"))
        object.__setattr__(self, "frame", _validate_frame(self.frame))
        half = _frozen_array(self.halfwidth_m, (2,), "halfwidth_m")
        if np.any(half <= 0):
            raise ValueError("finite halfwidths must be positive")
        object.__setattr__(self, "halfwidth_m", half)
        if isinstance(self.side, bool) or self.side not in (-1, 1):
            raise ValueError("side must explicitly be -1 or +1")
        _identifier(self.face_id, "face_id")
        if self.solid_id is not None:
            _identifier(self.solid_id, "solid_id")
            if self.slab_face not in ("front", "back"):
                raise ValueError("a solid-bound face must identify front or back")
        elif self.slab_face is not None:
            raise ValueError("slab_face requires solid_id")


@dataclass(frozen=True)
class FiniteSlab:
    front_center_m: np.ndarray
    frame: np.ndarray
    halfwidth_m: np.ndarray
    thickness_m: float
    wall_index: float
    front_index: float = 1.0
    back_index: float = 1.0
    slab_id: str = "wall"

    def __post_init__(self):
        object.__setattr__(self, "front_center_m", _frozen_array(self.front_center_m, (3,), "front_center_m"))
        object.__setattr__(self, "frame", _validate_frame(self.frame))
        half = _frozen_array(self.halfwidth_m, (2,), "halfwidth_m")
        if np.any(half <= 0):
            raise ValueError("finite halfwidths must be positive")
        object.__setattr__(self, "halfwidth_m", half)
        for name in ("thickness_m", "wall_index", "front_index", "back_index"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        _identifier(self.slab_id, "slab_id")

    def face(self, which):
        if which not in ("front", "back"):
            raise ValueError("only front/back faces are supported")
        center = self.front_center_m + (self.thickness_m*self.frame[:, 2] if which == "back" else 0)
        return FiniteFace(center, self.frame, self.halfwidth_m, -1 if which == "front" else 1,
                          f"{self.slab_id}:{which}", self.slab_id, which)


@dataclass(frozen=True)
class Segment:
    start_m: tuple
    end_m: tuple
    direction: tuple
    length_m: float
    refractive_index: float
    medium: str

    @property
    def optical_length_m(self):
        return self.length_m*self.refractive_index


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class PathResult:
    status: str
    reason: str
    family: str
    points_m: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    segments: tuple[Segment, ...] = ()
    events: tuple[dict, ...] = ()
    optical_length_m: float | None = None
    geometric_length_m: float | None = None
    margins: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self):
        pts = np.array(self.points_m, dtype=np.float64, copy=True)
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
            raise ValueError("PathResult points must be finite, including invalid-branch traces")
        pts.setflags(write=False)
        object.__setattr__(self, "points_m", pts)
        if self.status == "valid":
            _positive(self.optical_length_m, "optical_length_m")
            _positive(self.geometric_length_m, "geometric_length_m")
            if len(self.segments) != len(pts)-1:
                raise ValueError("a valid path must describe every physical segment")
        elif self.optical_length_m is not None or self.geometric_length_m is not None:
            raise ValueError("invalid branches must not expose usable lengths")

    @property
    def valid(self):
        return self.status == "valid"

    def as_dict(self):
        return _jsonable({"valid": self.valid, "status": self.status, "reason": self.reason,
                         "family": self.family, "points_m": self.points_m,
                         "segments": [{**s.__dict__, "optical_length_m": s.optical_length_m} for s in self.segments],
                         "events": self.events, "optical_length_m": self.optical_length_m,
                         "geometric_length_m": self.geometric_length_m,
                         "margins": self.margins, "diagnostics": self.diagnostics,
                         "full_amplitude_jvp_vjp": "not_implemented"})


class _Invalid(Exception):
    def __init__(self, status, reason, *, points=None, diagnostics=None):
        super().__init__(reason)
        self.status, self.reason = status, reason
        self.points = np.empty((0, 3)) if points is None else np.asarray(points, float)
        if not np.isfinite(self.points).all():
            self.points = np.empty((0, 3))
        self.diagnostics = diagnostics or {}


def _path_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except _Invalid as exc:
            return PathResult(exc.status, exc.reason, function.__name__, exc.points, diagnostics=exc.diagnostics)
        except (FloatingPointError, OverflowError) as exc:
            return PathResult("nonfinite_geometry", str(exc), function.__name__, diagnostics={"nonfinite_detected": True})
    return wrapped


def _input_points(value, *, shape=None):
    try:
        x = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise _Invalid("invalid_input", str(exc)) from exc
    if shape is not None and x.shape != shape:
        raise _Invalid("invalid_input", f"expected shape {shape}, received {x.shape}")
    if not np.isfinite(x).all():
        raise _Invalid("nonfinite_input", "nonfinite coordinates are not valid path inputs")
    return x


def _segments(points, indices, media, policy):
    result = []
    for j, (a, b, index, medium) in enumerate(zip(points[:-1], points[1:], indices, media)):
        vector = b-a
        length = _norm(vector)
        if not math.isfinite(length):
            raise _Invalid("nonfinite_geometry", "nonfinite segment length", points=points)
        if length <= policy.min_segment_m:
            raise _Invalid("zero_length_segment", "segment is zero or below the declared length margin", points=points, diagnostics={"segment_index": j, "length_m": length})
        direction = vector/length
        if not np.isfinite(direction).all():
            raise _Invalid("nonfinite_geometry", "nonfinite segment direction", points=points)
        result.append(Segment(tuple(a), tuple(b), tuple(direction), length, float(index), medium))
    return tuple(result)


def _box_interval(a, b, lo, hi):
    """Closed-segment / closed-box interval, without deleting small widths."""
    enter, leave = 0., 1.
    for j in range(3):
        d = float(b[j]-a[j])
        if d == 0.:
            if a[j] < lo[j] or a[j] > hi[j]:
                return None
            continue
        first, last = (lo[j]-a[j])/d, (hi[j]-a[j])/d
        enter, leave = max(enter, min(first, last)), min(leave, max(first, last))
        if leave < enter:
            return None
    return enter, leave


def _solid_contact(a, b, slab, policy):
    aa = slab.frame.T @ (a-slab.front_center_m)
    bb = slab.frame.T @ (b-slab.front_center_m)
    lo = np.array([-slab.halfwidth_m[0], -slab.halfwidth_m[1], 0.])
    hi = np.array([slab.halfwidth_m[0], slab.halfwidth_m[1], slab.thickness_m])
    interval = _box_interval(aa, bb, lo, hi)
    if interval is not None:
        middle = aa + .5*sum(interval)*(bb-aa)
        if interval[1] > interval[0] and np.all(middle > lo) and np.all(middle < hi):
            return "interior", interval
        return "boundary", interval
    margin = max(policy.side_margin_m, policy.edge_margin_m, policy.coordinate_tolerance_m)
    close = _box_interval(aa, bb, lo-margin, hi+margin)
    return ("boundary", close) if close is not None else ("miss", None)


def _check_other_solids(points, solids, policy, *, permitted_solid_id=None):
    seen = set()
    for slab in solids:
        if slab.slab_id in seen:
            raise ValueError("duplicate slab IDs in scene solids")
        seen.add(slab.slab_id)
        if slab.slab_id == permitted_solid_id:
            continue
        for j, (a, b) in enumerate(zip(points[:-1], points[1:])):
            contact, interval = _solid_contact(a, b, slab, policy)
            if contact != "miss":
                status = "unmodelled_solid_crossing" if contact == "interior" else "boundary_transition"
                raise _Invalid(status, "a physical segment meets a solid without a declared event", points=points,
                               diagnostics={"segment_index": j, "blocking_solid_id": slab.slab_id, "segment_parameter_interval": interval})


def _edge_check(local_events, halfwidth, policy, points):
    edge = halfwidth-np.abs(local_events[:, :2])
    minimum = float(np.min(edge))
    if minimum < -policy.coordinate_tolerance_m:
        raise _Invalid("outside_finite_face", "one or more actual interface events lie outside a finite face", points=points,
                       diagnostics={"minimum_edge_margin_m": minimum, "event_edge_margins_m": edge})
    if minimum <= policy.edge_margin_m:
        raise _Invalid("boundary_transition", "an actual interface event meets the declared finite-edge margin", points=points,
                       diagnostics={"minimum_edge_margin_m": minimum, "event_edge_margins_m": edge})
    return edge


def _valid_result(family, points, segments, *, events=(), margins=None, diagnostics=None):
    optical = math.fsum(s.optical_length_m for s in segments)
    geometric = math.fsum(s.length_m for s in segments)
    if not math.isfinite(optical) or not math.isfinite(geometric):
        raise _Invalid("nonfinite_geometry", "nonfinite accumulated length", points=points)
    return PathResult("valid", "all declared physical path checks passed", family, points, segments, tuple(events),
                      optical, geometric, margins or {}, diagnostics or {})


def mirror_point(point_m, face: FiniteFace):
    p = _input_points(point_m, shape=(3,))
    n = face.frame[:, 2]
    return p-2*n*np.dot(n, p-face.center_m)


@_path_errors
def direct_path(source_m, receiver_m, *, solids=(), refractive_index=1., policy=DEFAULT_POLICY):
    """A free homogeneous segment is allowed only if it misses scene solids."""
    a, b = _input_points(source_m, shape=(3,)), _input_points(receiver_m, shape=(3,))
    index = _positive(refractive_index, "refractive_index")
    points = np.stack((a, b))
    segments = _segments(points, [index], ["homogeneous"], policy)
    _check_other_solids(points, solids, policy)
    return _valid_result("D", points, segments, margins={"minimum_segment_m": segments[0].length_m})


@_path_errors
def reflected_path(source_m, target_m, face: FiniteFace, *, solids=(), refractive_index=1., policy=DEFAULT_POLICY):
    """One actual finite-plane reflection, including the designated side."""
    solids = tuple(solids)
    a, p = _input_points(source_m, shape=(3,)), _input_points(target_m, shape=(3,))
    index = _positive(refractive_index, "refractive_index")
    n, U = face.frame[:, 2], face.frame[:, :2]
    da, dp = float(n@(a-face.center_m)), float(n@(p-face.center_m))
    if min(abs(da), abs(dp)) <= policy.side_margin_m:
        raise _Invalid("endpoint_on_interface", "ordinary reflection requires endpoints away from the interface")
    if face.side*da <= 0 or face.side*dp <= 0:
        raise _Invalid("wrong_reflection_side", "both endpoints must lie on the declared same side")
    q = mirror_point(p, face)
    vector = q-a
    den = float(n@vector)
    image_length = _norm(vector)
    if den == 0 or image_length == 0:
        raise _Invalid("nonisolated_intersection", "parallel/coplanar mirror segment has no isolated bounce")
    zeta = float(n@(face.center_m-a))/den
    if not 0 < zeta < 1:
        raise _Invalid("invalid_event_sequence", "reflection is not on the open mirror segment")
    bounce = a+zeta*vector
    points = np.stack((a, bounce, p))
    local = U.T@(bounce-face.center_m)
    edge = _edge_check(local[None, :], face.halfwidth_m, policy, points)
    cosine = abs(den)/image_length
    if cosine <= policy.min_cosine:
        raise _Invalid("grazing_transition", "reflection enters the declared grazing margin", points=points)
    segments = _segments(points, [index, index], ["homogeneous", "homogeneous"], policy)
    stationarity = _norm(U.T@(np.asarray(segments[0].direction)-np.asarray(segments[1].direction)))
    if stationarity > policy.stationarity_tolerance:
        raise _Invalid("nonstationary_path", "reflection does not satisfy tangential stationarity", points=points)
    for slab in solids:
        if slab.slab_id == face.solid_id:
            canonical = slab.face(face.slab_face)
            if (face.side != canonical.side or not np.allclose(face.center_m, canonical.center_m, atol=policy.coordinate_tolerance_m, rtol=0)
                    or not np.allclose(face.frame, canonical.frame, atol=1e-10, rtol=0)
                    or not np.allclose(face.halfwidth_m, canonical.halfwidth_m, atol=policy.coordinate_tolerance_m, rtol=0)):
                raise ValueError("declared reflecting face is not the selected face of its permitted solid")
    # The same-side proof excludes the supporting solid's interior.  All other
    # solids are checked for each of the two physical (not mirror) segments.
    _check_other_solids(points, solids, policy, permitted_solid_id=face.solid_id)
    actual = math.fsum(s.length_m for s in segments)
    if abs(actual-image_length) > policy.optical_tolerance_m:
        raise _Invalid("inconsistent_path", "broken reflected path differs from its image length", points=points)
    return _valid_result("R", points, segments,
                         events=({"kind": "reflection", "surface_id": face.face_id, "point_index": 1, "local_m": local},),
                         margins={"edge_m": edge, "side_m": min(abs(da), abs(dp)), "incidence_cosine": cosine,
                                  "open_segment_fraction": min(zeta, 1-zeta), "minimum_segment_m": min(s.length_m for s in segments)},
                         diagnostics={"image_length_m": image_length, "image_identity_error_m": abs(actual-image_length), "snell_residual": stationarity})


def _order_and_sides(a, b, slab, kind, order, policy):
    if kind not in ("crossing", "wall_return"):
        raise _Invalid("unsupported_topology", "only front-to-back crossing and front-to-front wall_return are implemented")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < (0 if kind == "crossing" else 1):
        raise _Invalid("invalid_order", "crossing order must be integer >=0; wall_return order must be integer >=1")
    aa = slab.frame.T@(a-slab.front_center_m)
    bb = slab.frame.T@(b-slab.front_center_m)
    if abs(aa[2]) <= policy.side_margin_m:
        raise _Invalid("endpoint_on_interface", "source lies on or too close to the front interface")
    if aa[2] >= 0:
        raise _Invalid("wrong_source_side", "source must be strictly on the front side; endpoint order is not swapped")
    gap = bb[2]-slab.thickness_m if kind == "crossing" else -bb[2]
    if abs(gap) <= policy.side_margin_m:
        raise _Invalid("endpoint_on_interface", "receiver lies on or too close to its declared exit interface")
    if gap < 0:
        raise _Invalid("wrong_receiver_side", "receiver is outside the declared branch's exterior side")
    count = 2*int(order)+(1 if kind == "crossing" else 0)
    return aa, bb, count, np.array([-aa[2], count*slab.thickness_m, gap]), np.array([slab.front_index, slab.wall_index, slab.back_index if kind == "crossing" else slab.front_index])


def _parallel_root(widths, indices, lateral, policy):
    """Safeguarded monotone scalar root; reconstruct vector k without v/|v|."""
    if np.any(widths <= 0) or np.any(indices <= 0) or not np.isfinite(widths).all():
        raise _Invalid("invalid_layer_width", "all declared widths must be positive; none are silently removed")
    s = _norm(lateral)
    if s == 0:
        return np.zeros(2), indices.copy(), {"kappa": 0., "lateral_residual_m": 0., "root_iterations": 0,
                                          "root_phase_error_bound_rad": 0. if policy.max_rf_hz is not None else None,
                                          "unfolded_optical_length_m": float(np.dot(widths, indices))}
    nmin = float(np.min(indices))
    lower, upper = 0., float(np.nextafter(nmin, 0.))

    def evaluate(q):
        w = np.sqrt((indices-q)*(indices+q))
        scale = float(np.sum(widths/w))
        residual = q*scale-s
        derivative = float(np.sum(widths*indices*indices/(w*w*w)))
        return residual, derivative, w, scale

    if evaluate(upper)[0] < 0:
        raise _Invalid("near_critical", "root lies outside representable propagating branch")
    q = min(s/float(np.sum(widths/indices)), .5*nmin)
    final = None
    for iteration in range(1, policy.max_root_iterations+1):
        residual, derivative, w, scale = evaluate(q)
        phase_bound = None if policy.max_rf_hz is None else 2*math.pi*policy.max_rf_hz/C0_M_PER_S*float(np.max(indices))*abs(residual)
        if abs(residual) <= policy.lateral_tolerance_m and (phase_bound is None or phase_bound <= policy.phase_tolerance_rad):
            final = residual, w, scale, phase_bound, iteration
            break
        if residual > 0:
            upper = q
        else:
            lower = q
        proposed = q-residual/derivative
        q = proposed if lower < proposed < upper else .5*(lower+upper)
    if final is None:
        raise _Invalid("root_not_converged", "root budget exhausted before residual/phase criteria were met",
                       diagnostics={"root_iterations": policy.max_root_iterations, "lateral_residual_m": abs(residual), "root_phase_error_bound_rad": phase_bound})
    residual, w, scale, phase_bound, iteration = final
    if float(np.min(w/indices)) <= policy.min_cosine:
        raise _Invalid("near_critical", "propagating branch enters the declared critical/grazing margin")
    # k=v/sum(H/w) has a regular, direction-independent normal limit.  No
    # component is divided by the possibly zero/underflowed lateral norm.
    k = lateral/scale
    optical = float(np.sum(widths*indices*indices/w))
    return k, w, {"kappa": q, "lateral_residual_m": abs(residual), "root_iterations": iteration,
                  "root_phase_error_bound_rad": phase_bound, "unfolded_optical_length_m": optical}


@_path_errors
def validate_internal_path(points_m, slab: FiniteSlab, *, kind="crossing", order=0, solids=(), policy=DEFAULT_POLICY):
    """Validate every event/segment of a supplied internal branch.

    This independent validator does not trust entrance/exit legality, an
    unfolded scalar length, or a caller's valid flag.  All internal traversals
    must remain in the convex wall solid and all outside segments in the
    declared exterior halfspaces; other solids require their own events.
    """
    solids = tuple(solids)
    for candidate in solids:
        if candidate.slab_id == slab.slab_id:
            arrays_match = all(np.array_equal(getattr(candidate, name), getattr(slab, name)) for name in ("front_center_m", "frame", "halfwidth_m"))
            scalars_match = all(getattr(candidate, name) == getattr(slab, name) for name in ("thickness_m", "wall_index", "front_index", "back_index"))
            if not arrays_match or not scalars_match:
                raise ValueError("selected slab and scene registry disagree under the same stable ID")
    points = _input_points(points_m)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise _Invalid("invalid_input", "path points must have shape [N>=2,3]")
    aa, bb, count, widths, indices = _order_and_sides(points[0], points[-1], slab, kind, order, policy)
    if len(points) != count+3:
        raise _Invalid("invalid_event_sequence", "point count does not match the declared internal order", points=points)
    segment_indices = [indices[0]]+[indices[1]]*count+[indices[2]]
    media = ["front"]+[f"wall:{slab.slab_id}"]*count+["back" if kind == "crossing" else "front"]
    segments = _segments(points, segment_indices, media, policy)
    local = (points-slab.front_center_m)@slab.frame
    event_local = local[1:-1]
    expected_z = np.array([slab.thickness_m*(j % 2) for j in range(count+1)])
    if np.any(np.abs(event_local[:, 2]-expected_z) > policy.coordinate_tolerance_m):
        raise _Invalid("invalid_event_sequence", "events do not alternate on the declared front/back faces", points=points,
                       diagnostics={"expected_event_normal_coordinates_m": expected_z, "actual_event_normal_coordinates_m": event_local[:, 2]})
    edge = _edge_check(event_local, slab.halfwidth_m, policy, points)
    # Rectangular extrusions are convex.  Interior endpoints in each finite
    # face plus the correct normal progression certify the entire segment,
    # including a midpoint check to catch an incorrectly labelled medium.
    middle = .5*(local[1:-2]+local[2:-1])
    if (np.any(middle[:, 2] <= 0) or np.any(middle[:, 2] >= slab.thickness_m)
            or np.any(np.abs(middle[:, :2]) >= slab.halfwidth_m)):
        raise _Invalid("invalid_segment_medium", "an internal segment leaves the finite wall solid", points=points)
    directions = np.array([segment.direction for segment in segments])
    cosines = np.abs(directions@slab.frame[:, 2])
    if float(np.min(cosines)) <= policy.min_cosine:
        raise _Invalid("grazing_transition", "a physical segment enters the declared grazing margin", points=points)
    tangent = np.asarray(segment_indices)[:, None]*(directions@slab.frame[:, :2])
    residual = float(np.max(np.abs(tangent-tangent[0])))
    if residual > policy.stationarity_tolerance:
        raise _Invalid("nonstationary_path", "physical segments violate tangential Snell/reflection continuity", points=points,
                       diagnostics={"snell_residual": residual})
    _check_other_solids(points, solids, policy, permitted_solid_id=slab.slab_id)
    events = []
    for j in range(count+1):
        face_name = "front" if j % 2 == 0 else "back"
        events.append({"kind": "transmission" if j in (0, count) else "internal_reflection",
                       "surface_id": f"{slab.slab_id}:{face_name}", "point_index": j+1,
                       "local_m": event_local[j, :2], "incoming_medium": media[j], "outgoing_medium": media[j+1]})
    return _valid_result("C" if kind == "crossing" else "W", points, segments, events=events,
                         margins={"edge_m": edge, "source_side_m": float(widths[0]), "receiver_side_m": float(widths[2]),
                                  "minimum_segment_m": min(s.length_m for s in segments), "minimum_incidence_cosine": float(np.min(cosines))},
                         diagnostics={"order": int(order), "kind": kind, "internal_traversals": count, "snell_residual": residual,
                                      "wall_geometric_length_m": math.fsum(s.length_m for s in segments[1:-1]),
                                      "optical_gradient_source": -indices[0]*directions[0],
                                      "optical_gradient_receiver": indices[2]*directions[-1],
                                      "outside_normal_widths_m": [float(widths[0]), float(widths[2])]})


@_path_errors
def internal_path(source_m, receiver_m, slab: FiniteSlab, *, kind="crossing", order=0, solids=(), policy=DEFAULT_POLICY):
    """Construct C_m (m>=0) or W_m (m>=1), then independently validate it."""
    a, b = _input_points(source_m, shape=(3,)), _input_points(receiver_m, shape=(3,))
    aa, bb, count, widths, indices = _order_and_sides(a, b, slab, kind, order, policy)
    lateral = bb[:2]-aa[:2]
    k, w, root_diagnostics = _parallel_root(widths, indices, lateral, policy)
    uv = aa[:2]+widths[0]*k/w[0]
    events_local = [np.r_[uv, 0.]]
    for j in range(1, count+1):
        uv = uv+slab.thickness_m*k/w[1]
        events_local.append(np.r_[uv, slab.thickness_m*(j % 2)])
    events_world = np.asarray(events_local)@slab.frame.T+slab.front_center_m
    points = np.vstack((a, events_world, b))
    result = validate_internal_path(points, slab, kind=kind, order=order, solids=solids, policy=policy)
    if not result.valid:
        return result
    error = abs(result.optical_length_m-root_diagnostics["unfolded_optical_length_m"])
    if error > policy.optical_tolerance_m:
        raise _Invalid("inconsistent_path", "unfolded optical length and actual segment sum disagree", points=points,
                       diagnostics={**root_diagnostics, "optical_consistency_error_m": error})
    return replace(result, diagnostics={**result.diagnostics, **root_diagnostics,
                                        "tangential_slowness": k, "optical_consistency_error_m": error})


@dataclass(frozen=True)
class Entity:
    entity_id: str
    point_m: np.ndarray | None
    kind: str = "point"

    def __post_init__(self):
        _identifier(self.entity_id, "entity_id")
        if self.kind == "point":
            object.__setattr__(self, "point_m", _frozen_array(self.point_m, (3,), "point_m"))
        elif self.kind != "wall" or self.point_m is not None:
            raise ValueError("entity is a finite point or an existing wall with no artificial internal target")


@dataclass(frozen=True)
class Observation:
    observation_id: str
    tx_m: np.ndarray
    rx_m: np.ndarray

    def __post_init__(self):
        _identifier(self.observation_id, "observation_id")
        object.__setattr__(self, "tx_m", _frozen_array(self.tx_m, (3,), "tx_m"))
        object.__setattr__(self, "rx_m", _frozen_array(self.rx_m, (3,), "rx_m"))


@dataclass(frozen=True)
class LegSpec:
    kind: str
    surface_id: str | None = None
    order: int = 0

    def __post_init__(self):
        if self.kind not in ("D", "R", "C", "W"):
            raise ValueError("only D/R/C/W leg families are implemented")
        if self.kind == "D" and (self.surface_id is not None or self.order != 0):
            raise ValueError("direct legs have no interface or internal order")
        if self.kind != "D":
            _identifier(self.surface_id, "surface_id")
        if isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer)) or self.order < (1 if self.kind == "W" else 0):
            raise ValueError("invalid internal order")
        if self.kind == "R" and self.order != 0:
            raise ValueError("R is a single reflection, not an arbitrary reflection chain")


@dataclass(frozen=True)
class PathRequest:
    request_id: str
    entity_id: str
    tx_leg: LegSpec
    rx_leg: LegSpec | None = None
    role: str = "baseline"

    def __post_init__(self):
        _identifier(self.request_id, "request_id")
        _identifier(self.entity_id, "entity_id")
        if self.role not in ("baseline", "extra_entity", "extra_path", "medium_alternative"):
            raise ValueError("unrecognized hypothesis role")
        if (self.tx_leg.kind == "W") != (self.rx_leg is None):
            raise ValueError("wall-only W is one Tx-to-Rx path; object paths require both legs")
        if self.rx_leg is not None and self.rx_leg.kind == "W":
            raise ValueError("wall-only returns cannot be an entity-to-sensor leg")


@dataclass(frozen=True)
class PathTableRow:
    hypothesis: str
    observation_id: str
    entity_id: str
    request_id: str
    role: str
    tx_path: PathResult
    rx_path: PathResult | None
    tx_spec: LegSpec
    rx_spec: LegSpec | None

    @property
    def valid(self):
        return self.tx_path.valid and (self.rx_path is None or self.rx_path.valid)

    @property
    def status(self):
        if not self.tx_path.valid:
            return f"tx:{self.tx_path.status}"
        if self.rx_path is not None and not self.rx_path.valid:
            return f"rx:{self.rx_path.status}"
        return "valid"

    @property
    def family(self):
        return self.tx_spec.kind if self.rx_spec is None else f"{self.tx_spec.kind}/{self.rx_spec.kind}"

    @property
    def optical_length_m(self):
        if not self.valid:
            return None
        return self.tx_path.optical_length_m+(0 if self.rx_path is None else self.rx_path.optical_length_m)

    def as_dict(self):
        return {"hypothesis": self.hypothesis, "observation_id": self.observation_id,
                "entity_id": self.entity_id, "coefficient_id": self.entity_id, "request_id": self.request_id,
                "role": self.role, "valid": self.valid, "status": self.status, "family": self.family,
                "tx_leg": self.tx_spec.__dict__, "rx_leg": None if self.rx_spec is None else self.rx_spec.__dict__,
                "optical_length_m": self.optical_length_m, "tx_path": self.tx_path.as_dict(),
                "rx_path": None if self.rx_path is None else self.rx_path.as_dict(),
                "rx_storage_direction": "sensor_to_entity; reverse for physical outgoing direction"}


@dataclass(frozen=True)
class PathTable:
    hypothesis: str
    coefficient_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    rows: tuple[PathTableRow, ...]

    def as_dict(self):
        return {"hypothesis": self.hypothesis, "coefficient_ids": self.coefficient_ids,
                "observation_ids": self.observation_ids, "rows": [row.as_dict() for row in self.rows],
                "scope": "fixed geometry, one shared scalar coefficient per entity; no fitted path-specific coefficients"}


def reflection_requests(entity_id, surface_id):
    """Canonical H2 additions include Tx, Rx and BOTH-leg reflection."""
    direct, reflected = LegSpec("D"), LegSpec("R", surface_id)
    return tuple(PathRequest(f"{entity_id}:{surface_id}:{label}", entity_id, t, r, "extra_path")
                 for label, t, r in (("RT", reflected, direct), ("RR", direct, reflected), ("RTRR", reflected, reflected)))


def build_path_table(hypothesis, entities: Sequence[Entity], observations: Sequence[Observation], requests: Sequence[PathRequest],
                     *, baseline_entity_ids, faces: Mapping[str, FiniteFace] | None = None,
                     slabs: Mapping[str, FiniteSlab] | None = None, policy=DEFAULT_POLICY):
    """One explicit entity/path API for H0--H4; no automatic model selection.

    Role labels distinguish propagation already in H0 from newly allowed
    explanations; H0 is not assumed to be free space.  All scene slabs are
    checked, including dielectric solids when a D/R leg has no transmission
    event.  Caller supplies the complete credible scene, not residual-fit walls.
    """
    allowed = {"H0": {"baseline"}, "H1": {"baseline", "extra_entity"},
               "H2": {"baseline", "extra_path"}, "H3": {"baseline", "medium_alternative"},
               "H4": {"baseline", "extra_entity", "extra_path", "medium_alternative"}}
    if hypothesis not in allowed:
        raise ValueError("hypothesis must retain its H0--H4 meaning")
    entity_map = {e.entity_id: e for e in entities}
    if len(entity_map) != len(entities) or len({o.observation_id for o in observations}) != len(observations):
        raise ValueError("entity and observation IDs must be unique")
    baseline = set(baseline_entity_ids)
    if not baseline <= entity_map.keys():
        raise ValueError("baseline entity IDs must be supplied explicitly in the shared entity registry")
    faces, slabs = dict(faces or {}), dict(slabs or {})
    if any(key != value.face_id for key, value in faces.items()) or any(key != value.slab_id for key, value in slabs.items()):
        raise ValueError("geometry registry keys must equal stable geometry IDs")
    seen_ids, seen_paths, added = set(), set(), set()
    for request in requests:
        if request.role not in allowed[hypothesis] or request.entity_id not in entity_map:
            raise ValueError("path role/entity violates declared hypothesis")
        is_new = request.entity_id not in baseline
        if is_new:
            added.add(request.entity_id)
        if (request.role == "extra_entity" and not is_new) or (is_new and hypothesis not in ("H1", "H4")) or (is_new and request.role == "baseline"):
            raise ValueError("new entity and baseline/path roles must remain distinct")
        if request.role == "extra_path" and not any(leg is not None and leg.kind == "R" for leg in (request.tx_leg, request.rx_leg)):
            raise ValueError("H2 extra paths in this module must include an actual reflection")
        if request.role == "medium_alternative" and not any(leg is not None and leg.kind in ("C", "W") for leg in (request.tx_leg, request.rx_leg)):
            raise ValueError("the implemented H3 branch requires C_m or W_m")
        signature = (request.entity_id, request.tx_leg, request.rx_leg)
        if request.request_id in seen_ids or signature in seen_paths:
            raise ValueError("duplicate requests would double-count a physical path")
        seen_ids.add(request.request_id)
        seen_paths.add(signature)
        entity = entity_map[request.entity_id]
        if (entity.kind == "wall") != (request.tx_leg.kind == "W"):
            raise ValueError("wall-only paths use the existing wall entity; point paths use its actual support")
        if entity.kind == "wall" and request.tx_leg.surface_id != entity.entity_id:
            raise ValueError("wall-only entity must share its material/geometry slab ID")
        for leg in (request.tx_leg, request.rx_leg):
            if leg is not None and ((leg.kind == "R" and leg.surface_id not in faces) or (leg.kind in ("C", "W") and leg.surface_id not in slabs)):
                raise ValueError("requested interface is absent from the geometry registry")
    if hypothesis == "H1" and len(added) != 1:
        raise ValueError("H1 must introduce exactly one independent entity")
    solids = tuple(slabs.values())

    def trace(leg, sensor, target):
        if leg.kind == "D":
            return direct_path(sensor, target, solids=solids, policy=policy)
        if leg.kind == "R":
            return reflected_path(sensor, target, faces[leg.surface_id], solids=solids, policy=policy)
        return internal_path(sensor, target, slabs[leg.surface_id], kind="wall_return" if leg.kind == "W" else "crossing",
                             order=leg.order, solids=solids, policy=policy)

    rows = []
    for observation in observations:
        for request in requests:
            entity = entity_map[request.entity_id]
            if request.tx_leg.kind == "W":
                tx, rx = trace(request.tx_leg, observation.tx_m, observation.rx_m), None
            else:
                tx, rx = trace(request.tx_leg, observation.tx_m, entity.point_m), trace(request.rx_leg, observation.rx_m, entity.point_m)
            rows.append(PathTableRow(hypothesis, observation.observation_id, entity.entity_id, request.request_id, request.role, tx, rx,
                                     request.tx_leg, request.rx_leg))
    used = {r.entity_id for r in requests}
    return PathTable(hypothesis, tuple(e.entity_id for e in entities if e.entity_id in used),
                     tuple(o.observation_id for o in observations), tuple(rows))


def assemble_tied_columns(table: PathTable, rf_hz, digital_path_factors):
    """Sum legal paths into one column per entity (V4-P34).

    digital_path_factors is an explicitly supplied, fixed physical-model
    coefficient array [table_rows,K], already in digital coordinates.  This
    routine neither fits it nor conjugates it a second time.  Unit factors
    define only a phase-compatibility diagnostic, not strict complex physics.
    Fresnel/Jones, spreading derivatives and processing remain caller-owned.
    """
    frequency = np.asarray(rf_hz, dtype=np.float64)
    factors = np.asarray(digital_path_factors, dtype=np.complex128)
    if frequency.ndim != 1 or not len(frequency) or not np.isfinite(frequency).all() or np.any(frequency <= 0):
        raise ValueError("RF frequencies must be a nonempty positive finite vector")
    if factors.shape != (len(table.rows), len(frequency)) or not np.isfinite(factors).all():
        raise ValueError("fixed digital factors must be finite with shape [path rows,K]")
    out = np.zeros((len(table.observation_ids), len(frequency), len(table.coefficient_ids)), dtype=np.complex128)
    observations = {name: j for j, name in enumerate(table.observation_ids)}
    coefficients = {name: j for j, name in enumerate(table.coefficient_ids)}
    for i, row in enumerate(table.rows):
        if row.valid:
            out[observations[row.observation_id], :, coefficients[row.entity_id]] += factors[i]*np.exp(2j*np.pi*frequency*row.optical_length_m/C0_M_PER_S)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite assembled columns; inspect physical factors and phase scale")
    return out
