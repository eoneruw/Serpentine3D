"""Drape: a light surface laid over a region of a scan.

Rhino's Drape. A grid of rays is dropped through a rectangle onto the
reference (a mesh, a cloud, or a surface meshed finely); the hits are
fitted, in the least-squares sense, with a degree-3 B-spline surface of
exactly the number of control points asked for. The result is a surface
light enough to pull on, and the fit says how far it strays from what
it was dropped onto.
"""

from __future__ import annotations

import numpy as np

from .geometry import GeometryError
from .tolerance import tol


def _flat_knots(n: int, degree: int) -> np.ndarray:
    """A clamped, uniform knot vector for n poles."""
    spans = n - degree
    inner = np.arange(1, spans) / spans
    return np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])


def _basis(flat: np.ndarray, p: int, params) -> np.ndarray:
    """N[k, i] = N_i,p(params[k]) for the clamped knot vector `flat`."""
    params = np.asarray(params, float)
    n = len(flat) - p - 1
    out = np.zeros((len(params), n))
    last = flat[-1]
    for k, t in enumerate(params):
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


def fit_grid(points: np.ndarray, count_u: int, count_v: int,
             degree: int = 3):
    """A degree-3 B-spline face through a (su, sv, 3) grid of points
    (nan where a ray missed, filled from the neighbours), with exactly
    count_u × count_v poles, and how far the fit strays from the points.
    The grid's own indices are its parameters, which is right for rays
    dropped on a regular rectangle."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    pts = np.array(points, float)
    su, sv, _ = pts.shape
    count_u = int(max(count_u, degree + 1))
    count_v = int(max(count_v, degree + 1))
    if su < count_u or sv < count_v:
        raise GeometryError("Too few samples for that many points")
    pts = fill_misses(pts)
    if not np.isfinite(pts).all():
        raise GeometryError("Nothing was hit under the drape")
    ku = _flat_knots(count_u, degree)
    kv = _flat_knots(count_v, degree)
    Nu = _basis(ku, degree, np.linspace(0, 1, su))
    Nv = _basis(kv, degree, np.linspace(0, 1, sv))
    # separable least squares: P = Nu⁺ · Z · Nvᵀ⁺ per coordinate
    pu = np.linalg.pinv(Nu)
    pv = np.linalg.pinv(Nv)
    poles = np.einsum("iu,uvc,jv->ijc", pu, pts, pv)
    fitted = np.einsum("ui,ijc,vj->uvc", Nu, poles, Nv)
    error = float(np.linalg.norm(fitted - pts, axis=-1).max())
    arr = TColgp_Array2OfPnt(1, count_u, 1, count_v)
    for i in range(count_u):
        for j in range(count_v):
            arr.SetValue(i + 1, j + 1, gp_Pnt(*[float(c) for c in poles[i, j]]))

    def occ_knots(flat, n):
        uniq = np.unique(flat)
        knots = TColStd_Array1OfReal(1, len(uniq))
        mults = TColStd_Array1OfInteger(1, len(uniq))
        for k, value in enumerate(uniq):
            knots.SetValue(k + 1, float(value))
            mults.SetValue(k + 1, int((flat == value).sum()))
        return knots, mults
    uk, um = occ_knots(ku, count_u)
    vk, vm = occ_knots(kv, count_v)
    surf = Geom_BSplineSurface(arr, uk, vk, um, vm, degree, degree)
    mk = BRepBuilderAPI_MakeFace(surf, tol())
    if not mk.IsDone():
        raise GeometryError("The draped surface could not be built")
    return mk.Face(), error


def fill_misses(pts: np.ndarray, rounds: int = 200) -> np.ndarray:
    """A grid with its nan holes filled by averaging the neighbours,
    repeated until the holes are gone: a ray that missed between two
    that hit is taken to have landed between them."""
    pts = np.array(pts, float)
    missing = ~np.isfinite(pts).all(-1)
    if not missing.any():
        return pts
    if missing.all():
        return pts
    pts[missing] = 0.0
    for _ in range(rounds):
        if not missing.any():
            break
        known = (~missing).astype(float)
        total = np.zeros_like(pts)
        count = np.zeros(pts.shape[:2])
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            total += np.roll(pts * known[..., None], (di, dj), axis=(0, 1))
            count += np.roll(known, (di, dj), axis=(0, 1))
        fillable = missing & (count > 0)
        pts[fillable] = total[fillable] / count[fillable][:, None]
        missing = missing & ~fillable
    return pts


def drop_on_mesh(mesh, origins: np.ndarray, direction) -> np.ndarray:
    """Where parallel rays from `origins` along `direction` first hit the
    mesh: (n, 3) with nan where one missed. The triangles are filed in a
    grid across the drop direction, so each ray is tested against the
    few under it rather than the whole scan."""
    v = np.asarray(mesh.vertices, float)
    t = np.asarray(mesh.triangles, np.int64)
    o = np.asarray(origins, float).reshape(-1, 3)
    out = np.full(o.shape, np.nan)
    if len(t) == 0 or len(o) == 0:
        return out
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-300)
    helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(d, helper)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    flat = np.stack([v @ x, v @ y], 1)             # across the drop
    depth = v @ d                                  # along it
    a, b, c = flat[t[:, 0]], flat[t[:, 1]], flat[t[:, 2]]
    lo = np.minimum(np.minimum(a, b), c)
    hi = np.maximum(np.maximum(a, b), c)
    glo, ghi = lo.min(0), hi.max(0)
    cells_per_axis = max(int(np.sqrt(len(t) / 4.0)), 1)
    cell = max(float((ghi - glo).max()) / cells_per_axis, 1e-9)
    dims = ((ghi - glo) / cell).astype(int) + 1
    clo = ((lo - glo) / cell).astype(int)
    chi = ((hi - glo) / cell).astype(int)
    spans = chi - clo + 1
    counts = spans.prod(1)
    tri_ids = np.repeat(np.arange(len(t)), counts)
    offsets = np.cumsum(counts) - counts
    local = np.arange(counts.sum()) - np.repeat(offsets, counts)
    sy = np.repeat(spans[:, 1], counts)
    cells = np.repeat(clo, counts, axis=0) + np.stack([local // sy, local % sy], 1)
    keys = cells[:, 0] * dims[1] + cells[:, 1]
    order = np.argsort(keys, kind="stable")
    keys, tri_ids = keys[order], tri_ids[order]
    uniq, start = np.unique(keys, return_index=True)
    end = np.append(start[1:], len(keys))
    ro = np.stack([o @ x, o @ y], 1)
    rd = o @ d
    rcell = ((ro - glo) / cell).astype(int)
    inside = ((rcell >= 0) & (rcell < dims)).all(1)
    rkeys = rcell[:, 0] * dims[1] + rcell[:, 1]
    for key in np.unique(rkeys[inside]):
        pos = np.searchsorted(uniq, key)
        if pos >= len(uniq) or uniq[pos] != key:
            continue
        cand = tri_ids[start[pos]:end[pos]]
        rays = np.flatnonzero(inside & (rkeys == key))
        P = ro[rays][:, None, :]
        A, B, C = a[cand][None], b[cand][None], c[cand][None]
        # barycentric, every ray against every candidate
        v0, v1, v2 = C - A, B - A, P - A
        d00 = (v0 * v0).sum(-1)
        d01 = (v0 * v1).sum(-1)
        d11 = (v1 * v1).sum(-1)
        d02 = (v0 * v2).sum(-1)
        d12 = (v1 * v2).sum(-1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-300, 1e-300, den)
        u = (d11 * d02 - d01 * d12) / den
        w = (d00 * d12 - d01 * d02) / den
        hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
        # the depth of the hit, interpolated, must lie past the ray's start
        za = depth[t[cand, 0]][None]
        zb = depth[t[cand, 1]][None]
        zc = depth[t[cand, 2]][None]
        z = za + u * (zc - za) + w * (zb - za)
        ahead = hit & (z >= rd[rays][:, None])
        z = np.where(ahead, z, np.inf)
        k = z.argmin(1)
        best = z[np.arange(len(rays)), k]
        landed = np.isfinite(best)
        out[rays[landed]] = o[rays[landed]] + (best[landed] - rd[rays[landed]])[:, None] * d
    return out


def drop_on_cloud(cloud, origins: np.ndarray, direction,
                  radius: float) -> np.ndarray:
    """Where parallel rays land on a point cloud: for each ray, the mean
    of the cloud's points within `radius` of it that sit at the front
    (within two radii of the nearest), which averages the scanner's
    noise out; nan where no point is under the ray."""
    xyz = np.asarray(cloud.xyz, float)
    o = np.asarray(origins, float).reshape(-1, 3)
    out = np.full(o.shape, np.nan)
    if len(xyz) == 0 or len(o) == 0:
        return out
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-300)
    helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(d, helper)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    flat = np.stack([xyz @ x, xyz @ y], 1)
    depth = xyz @ d
    cell = max(float(radius), 1e-9)
    glo = flat.min(0)
    dims = ((flat.max(0) - glo) / cell).astype(int) + 1
    pcell = ((flat - glo) / cell).astype(int)
    keys = pcell[:, 0] * dims[1] + pcell[:, 1]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    uniq, start = np.unique(keys, return_index=True)
    end = np.append(start[1:], len(keys))
    ro = np.stack([o @ x, o @ y], 1)
    rd = o @ d
    rcell = np.floor((ro - glo) / cell).astype(int)
    for k in range(len(o)):
        cand = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ci, cj = rcell[k, 0] + di, rcell[k, 1] + dj
                if not (0 <= ci < dims[0] and 0 <= cj < dims[1]):
                    continue
                key = ci * dims[1] + cj
                pos = np.searchsorted(uniq, key)
                if pos < len(uniq) and uniq[pos] == key:
                    cand.append(order[start[pos]:end[pos]])
        if not cand:
            continue
        cand = np.concatenate(cand)
        near = np.linalg.norm(flat[cand] - ro[k], axis=1) <= radius
        ahead = depth[cand] >= rd[k]
        cand = cand[near & ahead]
        if not len(cand):
            continue
        front = depth[cand] <= depth[cand].min() + 2.0 * radius
        out[k] = xyz[cand[front]].mean(0)
    return out


def drape_rays(reference, origins: np.ndarray, direction, radius: float):
    """Where each ray from `origins` along `direction` lands on the
    reference: (n, 3) with nan where it missed. A mesh is hit exactly;
    a cloud gives the average of its points under the ray within
    `radius`."""
    from .mesh import MeshShape
    from .pointcloud import PointCloudShape
    if isinstance(reference, MeshShape):
        return drop_on_mesh(reference, origins, direction)
    if isinstance(reference, PointCloudShape):
        return drop_on_cloud(reference, origins, direction, radius)
    raise GeometryError("Drape over a mesh or a point cloud")
