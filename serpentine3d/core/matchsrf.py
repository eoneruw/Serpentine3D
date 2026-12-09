"""MatchSrf: change one surface so its edge meets another surface's edge.

Rhino's MatchSrf. The surface to change must be untrimmed along the edge
being matched, because the match is made by moving the rows of control
points nearest that edge: the first row puts the edge on the target
(position), the second sets the slope across it (tangent), the third the
curvature. Nothing else on the surface moves, so the far edge stays where
it was and a surface already matched on its other side stays matched.

The target can be an edge of any surface, trimmed or not, or a curve
(position only, since a curve has no slope across it).

The rows are solved as interpolation problems along the edge: at the
surface's Greville abscissae the edge must sit on the target, its cross
derivative must equal the target's (reversed, since across a seam the
two surfaces run away from each other) and its second cross derivative
must equal the target's. Between those points the B-spline does what it
does; `refine` adds knots along the edge until the measured match holds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from .geometry import (
    GeometryError,
    _face_bspline_surface,
    _pnt,
    edges_of,
    faces_of,
    pnt_tuple,
)
from .tolerance import tol

CONTINUITY = {"position": 0, "tangent": 1, "curvature": 2}
PRESERVE = {"none": 0, "position": 1, "tangent": 2}
MAX_POLES = 64
SIDES = ("u0", "u1", "v0", "v1")


@dataclass
class ContinuityReport:
    """How two surface edges meet, over `samples` points along the seam."""
    gap: np.ndarray                      # distance between the edges
    tangent_deg: np.ndarray              # angle between the normals
    curvature_a: np.ndarray              # normal curvature across the seam
    curvature_b: np.ndarray
    points: np.ndarray = field(repr=False)   # where each sample sits

    @property
    def max_gap(self) -> float:
        return float(self.gap.max())

    @property
    def max_tangent_deg(self) -> float:
        return float(self.tangent_deg.max())

    @property
    def curvature_diff(self) -> np.ndarray:
        return np.abs(self.curvature_a - self.curvature_b)

    @property
    def max_curvature_pct(self) -> float:
        """The curvature mismatch against the larger curvature, as a
        percentage; two flat edges mismatch by nothing."""
        scale = np.maximum(np.abs(self.curvature_a), np.abs(self.curvature_b))
        big = scale > 1e-9
        if not big.any():
            return 0.0
        return float((self.curvature_diff[big] / scale[big]).max() * 100.0)

    @property
    def worst(self) -> tuple[float, float, float]:
        """Where the seam is worst: the sample with the largest gap, or the
        largest tangent error if the gaps all agree."""
        score = self.gap / max(self.gap.max(), 1e-12) \
            + self.tangent_deg / max(self.tangent_deg.max(), 1e-12)
        return tuple(float(c) for c in self.points[int(score.argmax())])


# --- B-spline arithmetic (numpy) --------------------------------------------

def _flat_knots(knots, mults) -> np.ndarray:
    return np.repeat(np.asarray(knots, float), np.asarray(mults, int))


def _basis_matrix(flat: np.ndarray, p: int, params) -> np.ndarray:
    """N[k, i] = N_i,p(params[k]) for the clamped knot vector `flat`."""
    params = np.asarray(params, float)
    n = len(flat) - p - 1
    out = np.zeros((len(params), n))
    last = flat[-1]
    for k, t in enumerate(params):
        # the span: the last one at the end of the curve
        if t >= last:
            span = int(np.searchsorted(flat, last, side="left")) - 1
        else:
            span = int(np.searchsorted(flat, t, side="right")) - 1
        span = min(max(span, p), n - 1)
        N = np.zeros(p + 1)
        N[0] = 1.0
        left = np.zeros(p + 1)
        right = np.zeros(p + 1)
        for j in range(1, p + 1):
            left[j] = t - flat[span + 1 - j]
            right[j] = flat[span + j] - t
            saved = 0.0
            for r in range(j):
                den = right[r + 1] + left[j - r]
                temp = N[r] / den if den else 0.0
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved
        out[k, span - p:span + 1] = N
    return out


def _greville(flat: np.ndarray, p: int, n: int) -> np.ndarray:
    return np.array([flat[i + 1:i + p + 1].mean() for i in range(n)])


# --- the surface, oriented so the matched edge is the first cross row ------

class _Oriented:
    """A B-spline surface's poles as P[along, cross, 3] with the edge to
    match at cross index 0, whatever side of the surface it is on."""

    def __init__(self, bs, side: str):
        self.bs = bs
        self.side = side
        nu, nv = bs.NbUPoles(), bs.NbVPoles()
        P = np.array([[pnt_tuple(bs.Pole(i + 1, j + 1)) for j in range(nv)]
                      for i in range(nu)])
        uk = _flat_knots([bs.UKnot(i + 1) for i in range(bs.NbUKnots())],
                         [bs.UMultiplicity(i + 1) for i in range(bs.NbUKnots())])
        vk = _flat_knots([bs.VKnot(i + 1) for i in range(bs.NbVKnots())],
                         [bs.VMultiplicity(i + 1) for i in range(bs.NbVKnots())])
        if side in ("v0", "v1"):
            self.P, self.along, self.p_along = P, uk, bs.UDegree()
            cross, self.p_cross = vk, bs.VDegree()
        else:
            self.P = P.transpose(1, 0, 2)
            self.along, self.p_along = vk, bs.VDegree()
            cross, self.p_cross = uk, bs.UDegree()
        if side in ("u1", "v1"):
            self.P = self.P[:, ::-1]
            cross = cross[0] + cross[-1] - cross[::-1]
        self.cross = cross
        self.P = np.ascontiguousarray(self.P)

    @property
    def n_along(self) -> int:
        return self.P.shape[0]

    @property
    def n_cross(self) -> int:
        return self.P.shape[1]

    def write_back(self):
        P = self.P
        if self.side in ("u1", "v1"):
            P = P[:, ::-1]
        if self.side in ("u0", "u1"):
            P = P.transpose(1, 0, 2)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                self.bs.SetPole(i + 1, j + 1, _pnt(P[i, j]))

    # The derivative of the cross B-spline at its clamped start, in terms
    # of the first poles: a'(0) = p (P1 - P0) / da, and
    # a''(0) = (p-1) (q1 - q0) / db with q0 = a'(0), q1 = p (P2 - P1) / dc.
    @property
    def _spans(self):
        t, p = self.cross, self.p_cross
        return t[p + 1] - t[0], t[p + 1] - t[0], t[p + 2] - t[0]

    def set_rows(self, pos, der1=None, der2=None):
        """Rows 0..2 from the wanted edge points and cross derivatives,
        each an array over the along poles (already solved)."""
        p = self.p_cross
        da, _, dc = self._spans
        self.P[:, 0] = pos
        if der1 is not None:
            self.P[:, 1] = self.P[:, 0] + der1 * (da / p)
        if der2 is not None:
            q0 = der1
            q1 = q0 + der2 * (da / (p - 1))
            self.P[:, 2] = self.P[:, 1] + q1 * (dc / p)

    def edge_points(self, params) -> np.ndarray:
        return _basis_matrix(self.along, self.p_along, params) @ self.P[:, 0]

    def cross_derivative(self, params) -> np.ndarray:
        p = self.p_cross
        da = self._spans[0]
        q = (self.P[:, 1] - self.P[:, 0]) * (p / da)
        return _basis_matrix(self.along, self.p_along, params) @ q


# --- picking the side and the target ----------------------------------------

def _natural_side_samples(bs, side: str, count: int = 17) -> np.ndarray:
    u0, u1, v0, v1 = bs.Bounds()
    ts = np.linspace(0.0, 1.0, count)
    pts = []
    for t in ts:
        if side == "u0":
            u, v = u0, v0 + t * (v1 - v0)
        elif side == "u1":
            u, v = u1, v0 + t * (v1 - v0)
        elif side == "v0":
            u, v = u0 + t * (u1 - u0), v0
        else:
            u, v = u0 + t * (u1 - u0), v1
        pts.append(pnt_tuple(bs.Value(u, v)))
    return np.array(pts)


def _edge_curve(edge) -> tuple:
    """The edge's 3-D curve and its parameter range."""
    from OCP.BRep import BRep_Tool
    curve = BRep_Tool.Curve_s(edge, 0.0, 0.0)
    if curve is None:
        raise GeometryError("That edge has no curve")
    first, last = BRep_Tool.Range_s(edge)
    return curve, first, last


def _edge_samples(edge, count: int = 17) -> np.ndarray:
    curve, first, last = _edge_curve(edge)
    return np.array([pnt_tuple(curve.Value(first + t * (last - first)))
                     for t in np.linspace(0.0, 1.0, count)])


def _nearest_edge(face, point) -> tuple:
    """The face's edge nearest the point, and its index among the face's
    edges."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    vertex = BRepBuilderAPI_MakeVertex(_pnt(point)).Vertex()
    best, best_i, best_d = None, -1, None
    for i, e in enumerate(edges_of(face)):
        dist = BRepExtrema_DistShapeShape(vertex, e)
        if not dist.IsDone():
            continue
        d = dist.Value()
        if best_d is None or d < best_d:
            best, best_i, best_d = e, i, d
    if best is None:
        raise GeometryError("That surface has no edges to match")
    return best, best_i


def side_of_edge(shape, edge) -> str:
    """Which natural boundary of the single-face surface the edge is:
    'u0' | 'u1' | 'v0' | 'v1'. A trimmed edge is none of them."""
    bs, _ = _face_bspline_surface(shape)
    pts = _edge_samples(edge)
    scale = max(float(np.ptp(pts, axis=0).max()), 1.0)
    best, best_d = None, None
    for side in SIDES:
        ref = _natural_side_samples(bs, side, 65)
        d = np.sqrt(((pts[:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)
        worst = float(d.max())
        if best_d is None or worst < best_d:
            best, best_d = side, worst
    if best_d > max(tol() * 10, scale * 0.02):
        raise GeometryError(
            "That edge is trimmed; MatchSrf needs a natural surface edge. "
            "Use Untrim or ShrinkTrimmedSrf first.")
    return best


def side_near(shape, point) -> tuple:
    """The natural side of the surface nearest a click, and its edge."""
    face = faces_of(shape)
    if len(face) != 1:
        raise GeometryError("MatchSrf works on single-face surfaces "
                            "(explode polysurfaces first)")
    edge, _ = _nearest_edge(face[0], point)
    return side_of_edge(shape, edge), edge


class _Target:
    """The target edge: where it is, and how its surface leaves it."""

    def __init__(self, shape, edge):
        from OCP.BRep import BRep_Tool
        self.edge = edge
        self.curve, self.first, self.last = _edge_curve(edge)
        self.face = None
        for f in faces_of(shape):
            if any(e.IsSame(edge) for e in edges_of(f)):
                self.face = f
                break
        if self.face is not None:
            self.surface = BRep_Tool.Surface_s(self.face)
            self.pcurve = BRep_Tool.CurveOnSurface_s(edge, self.face,
                                                     0.0, 0.0)
            if self.pcurve is None:
                self.face = None
        if self.face is not None:
            from OCP.BRepTools import BRepTools
            from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
            u0, u1, v0, v1 = BRepTools.UVBounds_s(self.face)
            self._uv_span = max(u1 - u0, v1 - v0, 1e-9)
            self._classifier = BRepTopAdaptor_FClass2d(self.face, tol())

    @property
    def has_surface(self) -> bool:
        return self.face is not None

    def project(self, point) -> tuple[float, np.ndarray]:
        """The nearest point of the edge: the orthogonal projections and
        the two ends are all candidates, since a projection can land past
        an end or on the far side of a closed curve."""
        from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
        point = np.asarray(point, float)
        candidates = [self.first, self.last]
        proj = GeomAPI_ProjectPointOnCurve(_pnt(point), self.curve,
                                           self.first, self.last)
        for i in range(proj.NbPoints()):
            t = proj.Parameter(i + 1)
            if self.first - 1e-9 <= t <= self.last + 1e-9:
                candidates.append(min(max(t, self.first), self.last))
        best, best_q, best_d = None, None, None
        for t in candidates:
            q = np.array(pnt_tuple(self.curve.Value(t)))
            d = float(np.linalg.norm(q - point))
            if best_d is None or d < best_d:
                best, best_q, best_d = t, q, d
        return best, best_q

    def _inward(self, t) -> tuple[float, float, float, float]:
        """uv on the surface at t and the uv direction across the edge
        into the surface."""
        from OCP.gp import gp_Pnt2d, gp_Vec2d
        from OCP.TopAbs import TopAbs_State
        uv = gp_Pnt2d()
        d = gp_Vec2d()
        self.pcurve.D1(t, uv, d)
        du, dv = -d.Y(), d.X()
        norm = math.hypot(du, dv)
        if norm < 1e-15:
            raise GeometryError("The target edge stands still on its surface")
        du, dv = du / norm, dv / norm
        eps = 1e-4 * self._uv_span
        probe = gp_Pnt2d(uv.X() + du * eps, uv.Y() + dv * eps)
        if self._classifier.Perform(probe) == TopAbs_State.TopAbs_OUT:
            du, dv = -du, -dv
        return uv.X(), uv.Y(), du, dv

    def derivatives(self, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, first and second derivative of the surface along a
        straight uv line leaving the edge into the surface, at t."""
        from OCP.gp import gp_Pnt, gp_Vec
        u, v, du, dv = self._inward(t)
        P, Su, Sv, Suu, Svv, Suv = (gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(),
                                    gp_Vec(), gp_Vec())
        self.surface.D2(u, v, P, Su, Sv, Suu, Svv, Suv)
        Su, Sv = np.array(pnt_tuple(Su)), np.array(pnt_tuple(Sv))
        Suu, Svv, Suv = (np.array(pnt_tuple(Suu)), np.array(pnt_tuple(Svv)),
                         np.array(pnt_tuple(Suv)))
        g1 = Su * du + Sv * dv
        g2 = Suu * du * du + 2 * Suv * du * dv + Svv * dv * dv
        return np.array(pnt_tuple(P)), g1, g2

    def normal_and_curvature(self, t) -> tuple[np.ndarray, float]:
        """The unit normal and the normal curvature across the edge."""
        from OCP.gp import gp_Pnt, gp_Vec
        u, v, _, _ = self._inward(t)
        P, Su, Sv = gp_Pnt(), gp_Vec(), gp_Vec()
        self.surface.D1(u, v, P, Su, Sv)
        n = np.cross(np.array(pnt_tuple(Su)), np.array(pnt_tuple(Sv)))
        n /= max(np.linalg.norm(n), 1e-15)
        _, g1, g2 = self.derivatives(t)
        speed2 = max(float(g1 @ g1), 1e-15)
        return n, float(g2 @ n) / speed2


# --- the match ----------------------------------------------------------------

def _ensure_rows(bs, side: str, needed: int) -> bool:
    """Insert cross knots until the surface has `needed` rows across the
    matched edge. Knot insertion leaves the shape as it was. True when
    anything was inserted."""
    inserted = False
    while True:
        n = bs.NbVPoles() if side in ("v0", "v1") else bs.NbUPoles()
        if n >= needed:
            return inserted
        if side in ("v0", "v1"):
            knots = [bs.VKnot(i + 1) for i in range(bs.NbVKnots())]
            for a, b in pairwise(knots):
                bs.InsertVKnot((a + b) / 2.0, 1, 1e-12)
        else:
            knots = [bs.UKnot(i + 1) for i in range(bs.NbUKnots())]
            for a, b in pairwise(knots):
                bs.InsertUKnot((a + b) / 2.0, 1, 1e-12)
        inserted = True


def _refine_along(bs, side: str) -> bool:
    """Double the knots along the matched edge; False at the pole cap."""
    along_u = side in ("v0", "v1")
    n = bs.NbUPoles() if along_u else bs.NbVPoles()
    if n * 2 > MAX_POLES:
        return False
    if along_u:
        knots = [bs.UKnot(i + 1) for i in range(bs.NbUKnots())]
        for a, b in pairwise(knots):
            bs.InsertUKnot((a + b) / 2.0, 1, 1e-12)
    else:
        knots = [bs.VKnot(i + 1) for i in range(bs.NbVKnots())]
        for a, b in pairwise(knots):
            bs.InsertVKnot((a + b) / 2.0, 1, 1e-12)
    return True


def _match_once(bs, side: str, target: _Target, order: int):
    """Rewrite the rows nearest the edge. The wanted edge points and
    cross derivatives are read off the target at a dense set of places
    along the edge and fitted in the least-squares sense, which keeps
    the slope along the edge right between the fitting points too, where
    plain interpolation at the Greville points lets the ends wander."""
    o = _Oriented(bs, side)
    dense = max(8 * o.n_along + 1, 65)
    s = np.linspace(o.along[0], o.along[-1], dense)
    N = _basis_matrix(o.along, o.p_along, s)
    cross_now = o.cross_derivative(s)
    # The edge runs along the target's own parameter, end to end, so the
    # ends meet and nothing bunches up at a corner: a nearest-point
    # mapping would pin every sample past the target's end onto it.
    ends = o.edge_points([o.along[0], o.along[-1]])
    b0 = np.array(pnt_tuple(target.curve.Value(target.first)))
    b1 = np.array(pnt_tuple(target.curve.Value(target.last)))
    reversed_ = (np.linalg.norm(ends[0] - b0) + np.linalg.norm(ends[1] - b1)
                 > np.linalg.norm(ends[0] - b1) + np.linalg.norm(ends[1] - b0))
    frac = (s - s[0]) / (s[-1] - s[0])
    if reversed_:
        frac = 1.0 - frac
    ts = target.first + frac * (target.last - target.first)
    pos, d1, d2 = [], [], []
    for k, t in enumerate(ts):
        pos.append(np.array(pnt_tuple(target.curve.Value(t))))
        if order >= 1:
            _, g1, g2 = target.derivatives(t)
            lam = float(np.linalg.norm(cross_now[k])
                        / max(np.linalg.norm(g1), 1e-15))
            d1.append(-lam * g1)
            d2.append(lam * lam * g2)

    def fit(values):
        # The end poles are the end samples exactly (a clamped B-spline
        # starts and ends on them); the rest is least squares.
        values = np.array(values)
        n = N.shape[1]
        out = np.zeros((n, 3))
        out[0], out[-1] = values[0], values[-1]
        rhs = values - np.outer(N[:, 0], out[0]) - np.outer(N[:, -1], out[-1])
        out[1:-1] = np.linalg.lstsq(N[:, 1:-1], rhs, rcond=None)[0]
        return out

    o.set_rows(fit(pos), fit(d1) if order >= 1 else None,
               fit(d2) if order >= 2 else None)
    o.write_back()


def _polynomial(bs, tolerance: float):
    """A non-rational degree-3 surface within tolerance of a rational one.
    The rows are solved as plain B-spline interpolation, which weights
    would spoil; arcs and circles are rational."""
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.GeomConvert import GeomConvert_ApproxSurface
    ap = GeomConvert_ApproxSurface(bs, tolerance, GeomAbs_Shape.GeomAbs_C2,
                                   GeomAbs_Shape.GeomAbs_C2, 3, 3,
                                   MAX_POLES, 1)
    if not ap.HasResult():
        raise GeometryError("The surface is rational and could not be "
                            "refit as a plain NURBS")
    return ap.Surface(), ap.MaxError()


def _face_of(bs):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    mk = BRepBuilderAPI_MakeFace(bs, tol())
    if not mk.IsDone():
        raise GeometryError("The matched surface could not be rebuilt")
    return mk.Face()


def _side_edge(face, side: str):
    """The edge of a natural face that lies on the given side."""
    bs, _ = _face_bspline_surface(face)
    ref = _natural_side_samples(bs, side, 33)
    best, best_d = None, None
    for e in edges_of(face):
        pts = _edge_samples(e, 33)
        d = float(np.sqrt(((pts[:, None] - ref[None]) ** 2).sum(-1)).min(1).max())
        if best_d is None or d < best_d:
            best, best_d = e, d
    return best


def match_surface(shape, edge, target_shape, target_edge, *,
                  continuity: str = "tangent", preserve: str = "position",
                  refine: bool = False, tolerance: float | None = None,
                  angle_tolerance: float = 0.5):
    """The surface `shape`, its `edge` moved onto `target_edge` of
    `target_shape` with the asked continuity. Returns (face, report,
    notes): the new single face, the measured ContinuityReport along the
    seam, and a list of things worth saying (rows added, refinement).
    """
    order = CONTINUITY.get(continuity.lower())
    if order is None:
        raise GeometryError(f"Unknown continuity {continuity!r}")
    keep = PRESERVE.get(preserve.lower())
    if keep is None:
        raise GeometryError(f"Unknown preserve {preserve!r}")
    target = _Target(target_shape, target_edge)
    notes = []
    if order > 0 and not target.has_surface:
        notes.append("The target is a curve, so only position can be "
                     "matched.")
        order = 0
    bs, _ = _face_bspline_surface(shape)
    side = side_of_edge(shape, edge)
    tolerance = tol() if tolerance is None else tolerance
    if bs.IsURational() or bs.IsVRational():
        bs, err = _polynomial(bs, tolerance)
        notes.append("The surface was rational (made of arcs); it was "
                     f"refit as a plain NURBS within {err:.3g}.")
    cross_degree = bs.VDegree() if side in ("v0", "v1") else bs.UDegree()
    if cross_degree < order + 1:
        needed = order + 1
        if side in ("v0", "v1"):
            bs.IncreaseDegree(bs.UDegree(), needed)
        else:
            bs.IncreaseDegree(needed, bs.VDegree())
        notes.append(f"The surface was raised to degree {needed} across "
                     "the edge for that continuity.")
    along_degree = bs.UDegree() if side in ("v0", "v1") else bs.VDegree()
    if refine and along_degree < 3:
        # a straight-sided sheet cannot bend along its edge, however many
        # points it is given
        if side in ("v0", "v1"):
            bs.IncreaseDegree(3, bs.VDegree())
        else:
            bs.IncreaseDegree(bs.UDegree(), 3)
        notes.append("The surface was raised to degree 3 along the edge "
                     "so refining can bend it.")
    was = (bs.NbUPoles(), bs.NbVPoles())
    if _ensure_rows(bs, side, order + 1 + keep):
        notes.append("Rows of control points were added across the edge "
                     f"so the far side could stay put ({was[0]}×{was[1]} "
                     f"→ {bs.NbUPoles()}×{bs.NbVPoles()}).")
    _match_once(bs, side, target, order)
    face = _face_of(bs)
    report = edge_continuity(face, _side_edge(face, side), target_shape,
                             target_edge)
    rounds = 0
    while refine and _needs_refining(report, order, tolerance,
                                     angle_tolerance):
        if not _refine_along(bs, side):
            notes.append(f"Refining stopped at {MAX_POLES} points along "
                         "the edge.")
            break
        _match_once(bs, side, target, order)
        face = _face_of(bs)
        report = edge_continuity(face, _side_edge(face, side), target_shape,
                                 target_edge)
        rounds += 1
    if rounds:
        notes.append(f"Refined {rounds} time(s) along the edge: now "
                     f"{bs.NbUPoles()}×{bs.NbVPoles()} points.")
    return face, report, notes


def _needs_refining(report: ContinuityReport, order: int, tolerance: float,
                    angle_tolerance: float) -> bool:
    return (report.max_gap > tolerance
            or (order >= 1 and report.max_tangent_deg > angle_tolerance))


# --- measuring a seam ---------------------------------------------------------

def edge_continuity(shape_a, edge_a, shape_b, edge_b,
                    samples: int = 33) -> ContinuityReport:
    """How edge_a of shape_a meets edge_b of shape_b: the gap, the angle
    between the surface normals and the normal curvature across the seam
    on each side, at `samples` points along edge_a."""
    a = _Target(shape_a, edge_a)
    b = _Target(shape_b, edge_b)
    ts = np.linspace(a.first, a.last, samples)
    gap, ang, ka, kb, pts = [], [], [], [], []
    for t in ts:
        pa = np.array(pnt_tuple(a.curve.Value(t)))
        tb, pb = b.project(pa)
        gap.append(float(np.linalg.norm(pa - pb)))
        pts.append(pa)
        if a.has_surface and b.has_surface:
            na, cka = a.normal_and_curvature(t)
            nb, ckb = b.normal_and_curvature(tb)
            dot = float(na @ nb)
            ang.append(math.degrees(math.acos(min(1.0, abs(dot)))))
            ka.append(cka)
            kb.append(ckb if dot >= 0 else -ckb)
        else:
            ang.append(0.0)
            ka.append(0.0)
            kb.append(0.0)
    return ContinuityReport(np.array(gap), np.array(ang), np.array(ka),
                            np.array(kb), np.array(pts))
