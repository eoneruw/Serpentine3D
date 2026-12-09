"""Questions asked of meshes and point clouds: where a plane cuts them.

A scan is a mesh or a cloud, and the first thing anyone wants from it is
a section: the car's outline at a station, a curve to trace over. OCCT
cannot section a mesh, so this is numpy: every triangle's edges against
the plane at once, the crossing points chained into polylines by the
edge they lie on, and the polylines fitted as degree-3 curves within a
tolerance. A cloud has no edges, so a slab of points is chained by
nearest neighbour instead.
"""

from __future__ import annotations

import numpy as np

from .geometry import GeometryError, make_interp_curve, make_polyline
from .tolerance import tol


def _frame(normal):
    """Two unit axes in the plane with the given normal, and the normal."""
    n = np.asarray(normal, float)
    length = np.linalg.norm(n)
    if length < 1e-15:
        raise GeometryError("A section plane needs a direction")
    n = n / length
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 \
        else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v, n


# --- meshes -------------------------------------------------------------------

def mesh_plane_polylines(mesh, origin, normal) -> list[tuple[np.ndarray, bool]]:
    """Where the plane through `origin` with `normal` cuts the mesh, as
    polylines: [(points, closed)]. Each crossing is found once, on the
    mesh edge it lies on, so neighbouring triangles' pieces join exactly
    and a closed mesh gives closed loops."""
    verts = np.asarray(mesh.vertices, float)
    tris = np.asarray(mesh.triangles, np.int64)
    if len(tris) == 0:
        return []
    _, _, n = _frame(normal)
    d = (verts - np.asarray(origin, float)) @ n
    # a vertex exactly on the plane is pushed a hair to one side, so every
    # crossing is a proper edge crossing and no triangle is ambiguous
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    side = d > 0
    s = side[tris]
    crossing = (s[:, 0] != s[:, 1]) | (s[:, 1] != s[:, 2])
    if not crossing.any():
        return []
    t = tris[crossing]
    st = s[crossing]
    # the two edges of each crossing triangle that the plane cuts
    pairs = np.array([[0, 1], [1, 2], [2, 0]])
    cut = np.stack([st[:, a] != st[:, b] for a, b in pairs], axis=1)
    # every crossing triangle cuts exactly two edges
    ab = t[:, pairs]                              # (m, 3, 2) vertex pairs
    cut_edges = ab[cut].reshape(-1, 2, 2)         # (m, 2, 2)
    lo = cut_edges.min(axis=2)
    hi = cut_edges.max(axis=2)
    keys = lo.astype(np.int64) * len(verts) + hi   # (m, 2) edge keys
    uniq, inverse = np.unique(keys.ravel(), return_inverse=True)
    inverse = inverse.reshape(-1, 2)
    # the crossing point on each unique edge
    ea, eb = uniq // len(verts), uniq % len(verts)
    da, db = d[ea], d[eb]
    w = da / (da - db)
    points = verts[ea] + (verts[eb] - verts[ea]) * w[:, None]
    return [(_without_collinear(pts, closed), closed)
            for pts, closed in _chain_by_index(points, inverse)]


def _without_collinear(pts: np.ndarray, closed: bool = False) -> np.ndarray:
    """The polyline without the points that lie on the straight line
    between their neighbours: a flat face's triangles cut as one edge."""
    if len(pts) < 3:
        return pts
    if closed:
        a, b, c = np.roll(pts, 1, axis=0), pts, np.roll(pts, -1, axis=0)
    else:
        a, b, c = pts[:-2], pts[1:-1], pts[2:]
    ab, bc = b - a, c - b
    cross = np.linalg.norm(np.cross(ab, bc), axis=1)
    scale = np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1)
    bent = cross > 1e-9 * np.where(scale > 0, scale, 1.0)
    keep = bent if closed else np.concatenate([[True], bent, [True]])
    if keep.sum() < 3:
        return pts
    return pts[keep]


def _chain_by_index(points: np.ndarray, segments: np.ndarray):
    """Polylines from segments given as pairs of point indices: each
    point joins at most two segments on a manifold mesh, so walking the
    links gives the pieces; a loop closes on itself."""
    npts = len(points)
    links = [[] for _ in range(npts)]
    for k, (a, b) in enumerate(segments):
        if a == b:
            continue
        links[a].append((b, k))
        links[b].append((a, k))
    used = np.zeros(len(segments), bool)
    out = []

    def walk(start):
        path = [start]
        cur = start
        while True:
            step = next(((nxt, k) for nxt, k in links[cur] if not used[k]),
                        None)
            if step is None:
                return path, False
            nxt, k = step
            used[k] = True
            if nxt == start:
                return path, True
            path.append(nxt)
            cur = nxt

    # open pieces first, from their ends, so a loop is only what is left
    for start in range(npts):
        if len(links[start]) == 1 and not all(used[k] for _, k in links[start]):
            path, closed = walk(start)
            if len(path) > 1:
                out.append((points[path], closed))
    for start in range(npts):
        if any(not used[k] for _, k in links[start]):
            path, closed = walk(start)
            if len(path) > 1:
                out.append((points[path], closed))
    return out


# --- point clouds ---------------------------------------------------------------

def cloud_plane_polylines(cloud, origin, normal, slab: float,
                          max_points: int = 4000) -> list[tuple[np.ndarray, bool]]:
    """The cloud's points within `slab` of the plane, flattened onto it
    and chained by nearest neighbour into polylines. A gap of more than
    a few times the typical spacing starts a new piece; a piece whose
    ends come back together is closed."""
    xyz = np.asarray(cloud.xyz, float)
    if len(xyz) == 0:
        return []
    u, v, n = _frame(normal)
    o = np.asarray(origin, float)
    d = (xyz - o) @ n
    keep = np.abs(d) <= slab
    if keep.sum() < 2:
        return []
    pts = xyz[keep]
    pts = pts - np.outer(d[keep], n)         # flattened onto the plane
    if len(pts) > max_points:
        pick = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts = pts[np.sort(pick)]
    flat = np.stack([(pts - o) @ u, (pts - o) @ v], axis=1)
    # Scan points are scattered across the slab, so chaining them one by
    # one zig-zags and strands points. First pass: average them in cells
    # a few spacings wide and chain those beads, which gives the order.
    # Second pass: put every point at its distance along that chain and
    # average the points again in bins along it, which gives beads that
    # sit on the section rather than on a grid, with the scanner's noise
    # averaged out.
    spacing = _typical_spacing(flat)
    cell = max(spacing * 3.0, slab, 1e-9)
    _, bead_flat = _beads(pts, flat, cell)
    chains = [(order, closed)
              for order, closed in _chain_greedy(bead_flat, gap=cell * 6.0)
              if len(order) >= 3]
    if not chains:
        return []
    # every point belongs to the chain it is nearest, so a stray bead's
    # short chain does not get a copy of the main one's points
    measured = []
    for order, closed in chains:
        # grid beads step like a staircase where the section runs across
        # the cells at an angle; smoothed, the chain runs down its middle
        path = _smoothed(bead_flat[order], closed)
        measured.append(_nearest_segment(flat, path, closed))
    nearness = np.stack([near for _, near in measured], axis=1)
    owner = nearness.argmin(1)
    out = []
    for i, (order, closed) in enumerate(chains):
        along, near = measured[i]
        mine = (owner == i) & (near <= cell * 3.0)
        if mine.sum() < 2:
            continue
        # a bin averages enough points to take the noise out: a dozen, or
        # a cell's worth where the cloud is thin, but never so wide that
        # the piece has fewer than sixteen beads to bend with (a wide bin
        # on a curve also pulls its bead inside the curve)
        length = float(along[mine].max() - along[mine].min())
        bin_ = max(cell, min(length * 12.0 / mine.sum(), length / 16.0))
        beads2 = _bin_along(pts[mine], along[mine], bin_)
        # once more along the beads themselves, which sit on the section
        # where the grid beads only ran near it
        again = _nearest_segment(flat[mine], _to_flat(beads2, o, u, v),
                                 closed)
        if again is not None:
            beads2 = _bin_along(pts[mine], again[0], bin_)
        if len(beads2) >= 2:
            out.append((beads2, closed))
    # a few stray beads at a ragged end make a piece a fraction of the
    # real ones: noise, not a section
    lengths = [float(np.linalg.norm(np.diff(b, axis=0), axis=1).sum())
               for b, _ in out]
    if lengths:
        floor = max(cell * 4.0, max(lengths) * 0.02)
        out = [piece for piece, length in zip(out, lengths)
               if length >= floor]
    return out


def _to_flat(pts, o, u, v):
    return np.stack([(pts - o) @ u, (pts - o) @ v], axis=1)


def _smoothed(path: np.ndarray, closed: bool, width: int = 5) -> np.ndarray:
    if len(path) < width:
        return path
    half = width // 2
    if closed:
        padded = np.concatenate([path[-half:], path, path[:half]])
    else:
        padded = np.concatenate([np.repeat(path[:1], half, 0), path,
                                 np.repeat(path[-1:], half, 0)])
    kernel = np.ones(width) / width
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid")
                     for k in range(path.shape[1])], axis=1)


def _typical_spacing(flat: np.ndarray) -> float:
    m = len(flat)
    sample = flat if m <= 2000 else flat[np.linspace(0, m - 1, 2000).astype(int)]
    diff = sample[:, None, :] - sample[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(1)
    # a thinned sample's spacing is wider by the thinning
    return float(np.median(nearest)) * np.sqrt(len(sample) / m)


def _beads(pts: np.ndarray, flat: np.ndarray, cell: float):
    cells = np.floor(flat / cell).astype(np.int64)
    keys = cells[:, 0] * 2_000_003 + cells[:, 1]
    uniq, inverse = np.unique(keys, return_inverse=True)
    count = np.bincount(inverse, minlength=len(uniq)).astype(float)
    beads = np.stack([np.bincount(inverse, pts[:, k], len(uniq)) / count
                      for k in range(3)], axis=1)
    bead_flat = np.stack([np.bincount(inverse, flat[:, k], len(uniq)) / count
                          for k in range(2)], axis=1)
    return beads, bead_flat


def _chain_greedy(flat: np.ndarray, gap: float) -> list[tuple[list, bool]]:
    """Chains through the points: the shortest links first, each point
    taking at most two, no link longer than `gap` and none closing a
    loop early. A chain whose ends are within `gap` is closed.
    Returns [(point indices in order, closed)]."""
    m = len(flat)
    if m < 2:
        return []
    diff = flat[:, None, :] - flat[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(m, 1)
    d = dist[iu]
    ok = d <= gap
    order = np.argsort(d[ok])
    pairs = np.stack([iu[0][ok], iu[1][ok]], axis=1)[order]
    degree = np.zeros(m, int)
    parent = np.arange(m)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = [[] for _ in range(m)]
    for a, b in pairs:
        if degree[a] >= 2 or degree[b] >= 2:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[ra] = rb
        degree[a] += 1
        degree[b] += 1
        links[a].append(b)
        links[b].append(a)
    seen = np.zeros(m, bool)
    out = []
    for start in range(m):
        if seen[start] or degree[start] == 2:
            continue
        # an end (degree 0 or 1): walk to the other end
        path = [start]
        seen[start] = True
        cur, prev = start, -1
        while True:
            nxt = next((n for n in links[cur] if n != prev), None)
            if nxt is None or seen[nxt]:
                break
            path.append(nxt)
            seen[nxt] = True
            prev, cur = cur, nxt
        if len(path) > 1:
            closed = len(path) > 3 and dist[path[0], path[-1]] <= gap
            out.append((path, closed))
    return out


def _nearest_segment(flat: np.ndarray, path: np.ndarray, closed: bool):
    """For every point, its distance along the polyline `path` (2-D) at
    the nearest segment, and how far it is from that segment."""
    seg_a = path
    seg_b = np.roll(path, -1, axis=0) if closed else path[1:]
    if not closed:
        seg_a = path[:-1]
    if len(seg_a) == 0:
        return None
    ab = seg_b - seg_a
    length = np.linalg.norm(ab, axis=1)
    length = np.where(length < 1e-15, 1e-15, length)
    ap = flat[:, None, :] - seg_a[None, :, :]
    t = np.clip((ap * ab[None]).sum(-1) / (length ** 2)[None], 0.0, 1.0)
    foot = seg_a[None] + t[..., None] * ab[None]
    dist = np.linalg.norm(flat[:, None, :] - foot, axis=-1)
    k = dist.argmin(1)
    start = np.concatenate([[0.0], np.cumsum(length)[:-1]])
    along = start[k] + t[np.arange(len(flat)), k] * length[k]
    return along, dist[np.arange(len(flat)), k]


def _bin_along(pts: np.ndarray, along: np.ndarray, cell: float) -> np.ndarray:
    """The points averaged in bins of `cell` along the chain, in order.
    The first and last bins are half ones, so the end beads sit at the
    ends of the piece rather than half a bin in."""
    bins = np.floor((along - along.min()) / cell + 0.5).astype(np.int64)
    uniq, inverse = np.unique(bins, return_inverse=True)
    count = np.bincount(inverse, minlength=len(uniq)).astype(float)
    return np.stack([np.bincount(inverse, pts[:, k], len(uniq)) / count
                     for k in range(3)], axis=1)


# --- curves from polylines ------------------------------------------------------

def fit_polyline(points: np.ndarray, closed: bool = False,
                 tolerance: float | None = None, degree: int = 3):
    """A degree-3 curve within `tolerance` of the polyline (an
    interpolation through a thinned set of its points), or the polyline
    itself as a curve when it is too short to fit."""
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.TColgp import TColgp_Array1OfPnt

    from .geometry import BRepBuilderAPI_MakeEdge, _pnt
    tolerance = tol() if tolerance is None else tolerance
    pts = np.asarray(points, float)
    pts = _dedupe(pts, tolerance * 0.1)
    if closed and len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < tolerance:
        pts = pts[:-1]
    if len(pts) < 2:
        raise GeometryError("Too few points for a curve")
    if len(pts) < 4:
        return make_polyline([tuple(p) for p in pts], closed=closed)
    if closed:
        # an interpolation through every point is exact and closed; thin
        # the points first so the curve is light
        thin = _thin(pts, tolerance, closed=True)
        return make_interp_curve([tuple(p) for p in thin], closed=True)
    arr = TColgp_Array1OfPnt(1, len(pts))
    for i, p in enumerate(pts, start=1):
        arr.SetValue(i, _pnt(tuple(p)))
    fit = GeomAPI_PointsToBSpline(arr, min(degree, 3), degree,
                                  GeomAbs_Shape.GeomAbs_C2, tolerance)
    if fit.IsDone():
        edge = BRepBuilderAPI_MakeEdge(fit.Curve()).Edge()
        from .geometry import curve_length
        polyline_length = float(np.linalg.norm(np.diff(pts, axis=0),
                                               axis=1).sum())
        # a fit that overshoots between noisy points is longer than the
        # polyline it was asked to follow; an interpolation through the
        # thinned points is tame
        if curve_length(edge) <= polyline_length * 1.2 + tolerance:
            return edge
    thin = _thin(pts, tolerance, closed=False)
    return make_interp_curve([tuple(p) for p in thin])


def _dedupe(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 2:
        return pts
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], step > eps])
    return pts[keep]


def _thin(pts: np.ndarray, tolerance: float, closed: bool) -> np.ndarray:
    """Douglas–Peucker: the fewest of the points whose polyline stays
    within tolerance of the original."""
    if closed:
        # split at the farthest point from the first, thin both halves
        far = int(np.argmax(((pts - pts[0]) ** 2).sum(1)))
        a = _thin(pts[:far + 1], tolerance, False)
        b = _thin(np.concatenate([pts[far:], pts[:1]]), tolerance, False)
        return np.concatenate([a, b[1:-1]])
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        length = np.linalg.norm(ab)
        seg = pts[i + 1:j]
        if length < 1e-15:
            dists = np.linalg.norm(seg - a, axis=1)
        else:
            dists = np.linalg.norm(np.cross(seg - a, ab), axis=1) / length
        k = int(np.argmax(dists))
        if dists[k] > tolerance:
            keep[i + 1 + k] = True
            stack.append((i, i + 1 + k))
            stack.append((i + 1 + k, j))
    return pts[keep]


# --- the one entry point ------------------------------------------------------------

def plane_section(shape, origin, normal, output: str = "curve",
                  tolerance: float | None = None,
                  slab: float | None = None) -> list:
    """The curves where a plane cuts a mesh or a point cloud. `output`
    is 'curve' (degree-3 fits within tolerance) or 'polyline'. For a
    cloud, `slab` is the half-thickness of the slice of points taken
    (default: the tolerance, or a hundredth of the cloud's size if that
    is bigger)."""
    from .mesh import MeshShape
    from .pointcloud import PointCloudShape
    tolerance = tol() if tolerance is None else tolerance
    if isinstance(shape, MeshShape):
        pieces = mesh_plane_polylines(shape, origin, normal)
    elif isinstance(shape, PointCloudShape):
        if slab is None:
            (mn, mx) = shape.bbox()
            size = float(max(b - a for a, b in zip(mn, mx)))
            slab = max(tolerance, size / 200.0)
        pieces = cloud_plane_polylines(shape, origin, normal, slab)
    else:
        raise GeometryError("Not a mesh or a point cloud")
    out = []
    for pts, closed in pieces:
        if len(pts) < 2:
            continue
        try:
            if output == "polyline":
                out.append(make_polyline([tuple(p) for p in pts],
                                         closed=closed))
            else:
                # a cloud's beads carry the scanner's noise: the curve is
                # only asked to stay within the slab of them
                fit_tol = (tolerance if slab is None
                           else max(tolerance, slab * 0.2))
                out.append(fit_polyline(pts, closed, fit_tol))
        except GeometryError:
            continue
    return out
