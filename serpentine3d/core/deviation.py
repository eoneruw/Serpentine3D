"""PointDeviation: how far one thing sits from another, in numbers.

A surface drawn over a scan is only as good as its distance from the
scan, and a model (a person or an assistant) needs that as numbers:
the worst spot, the average, how much of it is within the tolerance
that matters. The test objects are sampled, every sample is measured to
the nearest point of the reference, and the samples come back with
their distances so they can be shown as a cloud coloured by how far
they are.

References: a mesh or a point cloud is measured as it is (the grids in
core/meshquery.py); a surface or a solid is meshed finely first, which
is exact to a chord's width.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import GeometryError, edges_of, faces_of, sample_curve, shape_kind
from .meshquery import CloudGrid, MeshGrid
from .tolerance import tol

SAMPLES = {"coarse": 16, "normal": 32, "fine": 64}
MAX_SAMPLES = 40_000


@dataclass
class DeviationReport:
    points: np.ndarray            # the samples (n, 3)
    distance: np.ndarray          # signed when the reference has a side
    signed: bool
    good: float
    bad: float
    ignored: float                # samples farther than this were not chased

    @property
    def measured(self) -> np.ndarray:
        return np.isfinite(self.distance)

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.distance[self.measured])

    @property
    def max(self) -> float:
        m = self.magnitude
        return float(m.max()) if len(m) else float("nan")

    @property
    def mean(self) -> float:
        m = self.magnitude
        return float(m.mean()) if len(m) else float("nan")

    @property
    def worst(self) -> tuple[float, float, float]:
        m = self.magnitude
        if not len(m):
            return (float("nan"),) * 3
        where = np.flatnonzero(self.measured)[int(m.argmax())]
        return tuple(float(c) for c in self.points[where])

    @property
    def within_good(self) -> float:
        """The fraction of the samples within `good`, as a percentage."""
        n = len(self.distance)
        return 100.0 * float((self.magnitude <= self.good).sum()) / n if n else 0.0

    @property
    def beyond_bad(self) -> float:
        n = len(self.distance)
        far = (self.magnitude >= self.bad).sum() + (~self.measured).sum()
        return 100.0 * float(far) / n if n else 0.0

    def colours(self) -> np.ndarray:
        """A colour per sample: green within good, red at bad and beyond,
        blending between, and grey for what was not measured."""
        rgb = np.zeros((len(self.distance), 3), np.uint8)
        m = np.abs(self.distance)
        span = max(self.bad - self.good, 1e-12)
        t = np.clip((m - self.good) / span, 0.0, 1.0)
        t = np.where(self.measured, t, 0.0)
        # green (60,180,75) → yellow → red (220,50,47)
        green = np.array([60, 180, 75], float)
        yellow = np.array([235, 200, 50], float)
        red = np.array([220, 50, 47], float)
        low = t < 0.5
        col = np.where(low[:, None],
                       green + (yellow - green) * (t * 2)[:, None],
                       yellow + (red - yellow) * ((t - 0.5) * 2)[:, None])
        col[~self.measured] = (130, 130, 130)
        rgb[:] = np.clip(col, 0, 255).astype(np.uint8)
        return rgb


# --- sampling the test objects ------------------------------------------------------

def samples_of(shape, density: str = "normal") -> np.ndarray:
    """Points on the shape to measure: a grid in UV on each face, kept
    where the face really is; arc-length samples along a curve; a
    mesh's vertices; a cloud's points; a point itself. Never more than
    MAX_SAMPLES, thinned evenly past that."""
    from .mesh import MeshShape
    from .pointcloud import PointCloudShape
    n = SAMPLES.get(density, SAMPLES["normal"])
    if isinstance(shape, MeshShape):
        pts = np.asarray(shape.vertices, float)
    elif isinstance(shape, PointCloudShape):
        pts = np.asarray(shape.xyz, float)
    else:
        kind = shape_kind(shape)
        if kind == "curve":
            pts = np.array([sample_curve(e, n * 4) for e in edges_of(shape)]
                           ).reshape(-1, 3)
        elif kind == "point":
            from .geometry import point_coords
            pts = np.array([point_coords(shape)], float)
        else:
            faces = faces_of(shape)
            if not faces:
                raise GeometryError("Nothing to sample on that object")
            pts = np.concatenate([_face_samples(f, n) for f in faces])
    if len(pts) > MAX_SAMPLES:
        pick = np.linspace(0, len(pts) - 1, MAX_SAMPLES).astype(int)
        pts = pts[pick]
    return pts


def _face_samples(face, n: int) -> np.ndarray:
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_State
    surf = BRep_Tool.Surface_s(face)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    classifier = BRepTopAdaptor_FClass2d(face, tol())
    us = u0 + (np.arange(n) + 0.5) / n * (u1 - u0)
    vs = v0 + (np.arange(n) + 0.5) / n * (v1 - v0)
    out = []
    for u in us:
        for v in vs:
            if classifier.Perform(gp_Pnt2d(u, v)) == TopAbs_State.TopAbs_OUT:
                continue
            p = surf.Value(u, v)
            out.append((p.X(), p.Y(), p.Z()))
    if not out:
        # a sliver thinner than the grid: its corners at least
        p = surf.Value((u0 + u1) / 2, (v0 + v1) / 2)
        out.append((p.X(), p.Y(), p.Z()))
    return np.array(out, float)


# --- the reference -----------------------------------------------------------------

class Reference:
    """Something to measure against: a mesh, a cloud, or a BRep meshed
    finely. Keeps the grid, so many objects can be measured against it."""

    def __init__(self, shapes):
        from .mesh import MeshShape
        from .pointcloud import PointCloudShape
        from .tessellate import tessellate
        verts, tris, clouds = [], [], []
        for shape in shapes:
            if isinstance(shape, MeshShape):
                verts.append(np.asarray(shape.vertices, float))
                tris.append(np.asarray(shape.triangles, np.int64))
            elif isinstance(shape, PointCloudShape):
                clouds.append(np.asarray(shape.xyz, float))
            else:
                kind = shape_kind(shape)
                if kind in ("surface", "solid", "compound"):
                    (mn, mx) = _bbox(shape)
                    size = float(np.linalg.norm(np.subtract(mx, mn)))
                    dm = tessellate(shape, deflection=max(tol(), size * 1e-4))
                    verts.append(np.asarray(dm.vertices, float))
                    tris.append(np.asarray(dm.triangles, np.int64))
                elif kind == "curve":
                    clouds.append(np.array(sample_curve(shape, 2000), float))
                else:
                    raise GeometryError(
                        "A reference is a mesh, a point cloud, a surface or "
                        "a solid")
        self.mesh = None
        self.cloud = None
        if verts:
            offsets = np.cumsum([0] + [len(v) for v in verts[:-1]])
            self.mesh = MeshGrid(np.concatenate(verts),
                                 np.concatenate([t + o for t, o in
                                                 zip(tris, offsets)]))
        if clouds:
            self.cloud = CloudGrid(np.concatenate(clouds))
        if self.mesh is None and self.cloud is None:
            raise GeometryError("Nothing to measure against")

    @property
    def has_side(self) -> bool:
        return self.mesh is not None and self.cloud is None

    def measure(self, points, signed: bool, ignore: float):
        """A distance per point, signed when asked and possible, inf past
        `ignore`."""
        best = np.full(len(points), np.inf)
        if self.mesh is not None:
            if signed and self.has_side:
                d, _, _ = self.mesh.signed(points, ignore)
            else:
                d, _, _ = self.mesh.nearest(points, ignore)
            best = d
        if self.cloud is not None:
            d, _ = self.cloud.nearest(points, ignore)
            best = np.where(np.abs(d) < np.abs(best), d, best)
        return best


def _bbox(shape):
    from .geometry import bbox
    return bbox(shape)


def deviation(test_shapes, reference: Reference, *, density: str = "normal",
              good: float, bad: float, signed: bool = True,
              ignore: float | None = None) -> DeviationReport:
    """Every test object sampled and measured against the reference."""
    ignore = bad * 10.0 if ignore is None else ignore
    pts = np.concatenate([samples_of(s, density) for s in test_shapes])
    if len(pts) > MAX_SAMPLES:
        pick = np.linspace(0, len(pts) - 1, MAX_SAMPLES).astype(int)
        pts = pts[pick]
    dist = reference.measure(pts, signed, ignore)
    return DeviationReport(pts, dist, signed and reference.has_side,
                           good, bad, ignore)
