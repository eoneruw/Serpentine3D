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


# --- how far from a mesh or a cloud -----------------------------------------------

class _Grid:
    """Items filed in the cells of a uniform grid, and the machinery to
    gather, for many query points at once, the items in the cells around
    each: the pairs (query, item) come out as flat arrays, so a distance
    is computed once per pair and the nearest per query is a reduction.
    The search widens shell by shell until each query's nearest found
    is nearer than any cell not yet looked at."""

    def _file(self, lo, hi, cells_lo, cells_hi):
        self.lo, self.hi = lo, hi
        self.dims = np.maximum(((hi - lo) / self.cell).astype(int) + 1, 1)
        spans = cells_hi - cells_lo + 1
        counts = spans.prod(1)
        item_ids = np.repeat(np.arange(len(spans)), counts)
        offsets = np.cumsum(counts) - counts
        local = np.arange(counts.sum()) - np.repeat(offsets, counts)
        sx = np.repeat(spans[:, 1] * spans[:, 2], counts)
        sy = np.repeat(spans[:, 2], counts)
        cells = np.repeat(cells_lo, counts, axis=0) + np.stack(
            [local // sx, (local % sx) // sy, local % sy], 1)
        keys = self._key(cells)
        order = np.argsort(keys, kind="stable")
        self.item_of = item_ids[order]
        keys = keys[order]
        self.uniq, self.uniq_start = np.unique(keys, return_index=True)
        self.uniq_end = np.append(self.uniq_start[1:], len(keys))
        self.per_cell = len(keys) / max(len(self.uniq), 1)

    pair_budget = 4_000_000

    def _radius_for(self, max_distance) -> int | None:
        if max_distance is None:
            return None
        return int(np.ceil(max_distance / self.cell)) + 1

    def _key(self, cells):
        c = np.asarray(cells)
        return (c[..., 0] * self.dims[1] + c[..., 1]) * self.dims[2] + c[..., 2]

    _shells: dict = {}  # noqa: RUF012 — a cache shared by every grid

    @classmethod
    def _shell(cls, radius: int) -> np.ndarray:
        """The cell offsets at Chebyshev distance exactly `radius`."""
        if radius not in cls._shells:
            r = np.arange(-radius, radius + 1)
            cube = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
            cls._shells[radius] = cube[np.abs(cube).max(1) == radius]
        return cls._shells[radius]

    def _pairs(self, query_cells: np.ndarray, radius: int):
        """(query row, item) for every item filed in a cell at exactly
        `radius` from each query's cell."""
        shell = self._shell(radius)
        cells = query_cells[:, None, :] + shell[None, :, :]
        inside = ((cells >= 0) & (cells < self.dims)).all(-1)
        rows, which = np.nonzero(inside)
        if not len(rows):
            return rows, rows
        keys = self._key(cells[rows, which])
        pos = np.searchsorted(self.uniq, keys)
        pos = np.minimum(pos, len(self.uniq) - 1)
        hit = self.uniq[pos] == keys
        rows, pos = rows[hit], pos[hit]
        starts, ends = self.uniq_start[pos], self.uniq_end[pos]
        counts = ends - starts
        total = int(counts.sum())
        if not total:
            return rows[:0], rows[:0]
        rep_start = np.repeat(starts, counts)
        within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        return np.repeat(rows, counts), self.item_of[rep_start + within]

    def _search(self, pts: np.ndarray, measure, max_radius: int | None,
                dist=None, near=None, item=None):
        """`measure(rows, items)` gives the distance and nearest point of
        each (query row, item) pair. Returns dist, near, item per query
        and the rows still unresolved at `max_radius`: their best so far
        is in the arrays, but a nearer item may sit in a cell not looked
        at. Earlier answers can be passed in to be improved on."""
        n = len(pts)
        dist = np.full(n, np.inf) if dist is None else dist
        near = np.zeros((n, 3)) if near is None else near
        item = np.zeros(n, np.int64) if item is None else item
        where = (pts - self.lo) / self.cell
        cells = np.floor(where).astype(int)
        # a cell at Chebyshev distance r + 1 is at least r cells plus the
        # point's own distance to the walls of its cell away
        frac = where - cells
        margin = np.minimum(frac, 1.0 - frac).min(1) * self.cell
        # a point outside the box is at least its distance to the box away
        outside = np.maximum(np.maximum(self.lo - pts, pts - self.hi), 0.0)
        radius = np.floor(np.linalg.norm(outside, axis=1) / self.cell).astype(int)
        if max_radius is None:
            # far enough for the farthest query to have swept the grid
            max_radius = int(radius.max()) + int(self.dims.max()) + 2
        # every query searches from its first shell: an answer brought in
        # is a bound to beat, not proof that nothing nearer is filed here
        open_ = np.arange(n)
        while len(open_):
            for r in np.unique(radius[open_]):
                if r > max_radius:
                    continue
                sel_all = open_[radius[open_] == r]
                # so many pairs at once and no more: a wide shell of
                # well-filled cells pairs every query with thousands
                chunk = max(1, int(self.pair_budget // max(
                    self.per_cell * len(self._shell(int(r))), 1)))
                for start in range(0, len(sel_all), chunk):
                    sel = sel_all[start:start + chunk]
                    rows, items = self._pairs(cells[sel], int(r))
                    if not len(rows):
                        continue
                    # an item whose bounding sphere is farther than the
                    # query's best so far cannot beat it: most of a wide
                    # shell goes here, unmeasured
                    lower = (np.linalg.norm(pts[sel[rows]] - self.centre[items],
                                            axis=1) - self.reach[items])
                    keep = lower < dist[sel[rows]]
                    rows, items = rows[keep], items[keep]
                    if not len(rows):
                        continue
                    d, p = measure(sel[rows], items)
                    order = np.lexsort((d, rows))
                    rows_o, d_o = rows[order], d[order]
                    first = np.concatenate([[True], rows_o[1:] != rows_o[:-1]])
                    q = sel[rows_o[first]]
                    better = d_o[first] < dist[q]
                    dist[q[better]] = d_o[first][better]
                    near[q[better]] = p[order][first][better]
                    item[q[better]] = items[order][first][better]
            reach = radius[open_] * self.cell + margin[open_]
            done = dist[open_] <= reach
            radius[open_[~done]] += 1
            open_ = open_[~done]
            open_ = open_[radius[open_] <= max_radius] if len(open_) else open_
            if len(open_) == 0:
                break
        unresolved = np.flatnonzero(
            dist > np.minimum(radius, max_radius) * self.cell + margin)
        return dist, near, item, unresolved


class MeshGrid(_Grid):
    """A mesh ready to answer "where is the nearest point of you" for
    many points at once, exactly, by point-to-triangle distance."""

    def __init__(self, vertices, triangles, cell: float | None = None):
        self.v = np.asarray(vertices, float)
        self.t = np.asarray(triangles, np.int64)
        if len(self.t) == 0:
            raise GeometryError("The mesh has no triangles")
        self.a, self.b, self.c = (self.v[self.t[:, k]] for k in range(3))
        lo = np.minimum(np.minimum(self.a, self.b), self.c)
        hi = np.maximum(np.maximum(self.a, self.b), self.c)
        glo, ghi = lo.min(0), hi.max(0)
        if cell is None:
            # about a triangle's size, so a cell holds a handful
            extent = float(np.linalg.norm(ghi - glo))
            cell = max(extent / max(np.cbrt(len(self.t)) * 2.0, 1.0), 1e-9)
        self.cell = float(cell)
        self._file(glo, ghi, ((lo - glo) / cell).astype(int),
                   ((hi - glo) / cell).astype(int))
        n = np.cross(self.b - self.a, self.c - self.a)
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        self.centre = (self.a + self.b + self.c) / 3.0
        self.reach = np.maximum.reduce([np.linalg.norm(x - self.centre, axis=1)
                                        for x in (self.a, self.b, self.c)])

    def nearest(self, points, max_distance: float | None = None):
        """For each point: the distance to the mesh, the nearest point on
        it, and the triangle it is on. With `max_distance`, a point
        farther than that from the mesh is not chased: its distance comes
        back as inf (the search widens cell by cell, and a point far from
        everything would pair with most of the mesh on the way)."""
        pts = np.asarray(points, float).reshape(-1, 3)

        def measure(rows, items):
            return point_triangle_distance(pts[rows], self.a[items],
                                           self.b[items], self.c[items])
        dist, near, tri, left = self._search(
            pts, measure, max_radius=self._radius_for(max_distance))
        if len(left):
            dist[left] = np.inf
        return dist, near, tri

    def signed(self, points, max_distance: float | None = None):
        """Distances with a sign: positive on the side the triangle's
        normal points to."""
        pts = np.asarray(points, float).reshape(-1, 3)
        dist, near, tri = self.nearest(pts, max_distance)
        side = ((pts - near) * self.normals[tri]).sum(1)
        return np.where(side < 0, -dist, dist), near, tri


class CloudGrid(_Grid):
    """A point cloud ready to answer nearest-point queries."""

    def __init__(self, points, cell: float | None = None):
        self.p = np.asarray(points, float).reshape(-1, 3)
        if len(self.p) == 0:
            raise GeometryError("The cloud has no points")
        glo, ghi = self.p.min(0), self.p.max(0)
        if cell is None:
            extent = float(np.linalg.norm(ghi - glo))
            cell = max(extent / max(np.cbrt(len(self.p)) * 2.0, 1.0), 1e-9)
        self.cell = float(cell)
        c = ((self.p - glo) / cell).astype(int)
        self._file(glo, ghi, c, c)
        self.centre = self.p
        self.reach = np.zeros(len(self.p))

    def nearest(self, points, max_distance: float | None = None):
        pts = np.asarray(points, float).reshape(-1, 3)

        def measure(rows, items):
            p = self.p[items]
            return np.linalg.norm(pts[rows] - p, axis=1), p
        dist, near, _, left = self._search(
            pts, measure, max_radius=self._radius_for(max_distance))
        if len(left):
            dist[left] = np.inf
        return dist, near


def point_triangle_distance(p, a, b, c):
    """Distance from each point p[i] to the triangle (a[i], b[i], c[i]),
    and the closest point on it. Ericson's region test, every pair at
    once."""
    ab, ac, bc = b - a, c - a, c - b
    ap, bp, cp = p - a, p - b, p - c
    d1 = (ab * ap).sum(1)
    d2 = (ac * ap).sum(1)
    d3 = (ab * bp).sum(1)
    d4 = (ac * bp).sum(1)
    d5 = (ab * cp).sum(1)
    d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
    v = (vb / denom)[:, None]
    w = (vc / denom)[:, None]
    closest = a + v * ab + w * ac                      # inside
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)[:, None]
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)[:, None]
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)[:, None]
    e_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    closest = np.where(e_bc[:, None], b + t_bc * bc, closest)
    closest = np.where(e_ac[:, None], a + t_ac * ac, closest)
    closest = np.where(e_ab[:, None], a + t_ab * ab, closest)
    reg_c = (d6 >= 0) & (d5 <= d6)
    reg_b = (d3 >= 0) & (d4 <= d3)
    reg_a = (d1 <= 0) & (d2 <= 0)
    closest = np.where(reg_c[:, None], c, closest)
    closest = np.where(reg_b[:, None], b, closest)
    closest = np.where(reg_a[:, None], a, closest)
    # a triangle with no area (a seam's pole) has no inside: its nearest
    # point is one of its corners
    flat = ~np.isfinite(closest).all(1)
    if flat.any():
        closest[flat] = a[flat]
    return np.linalg.norm(p - closest, axis=1), closest


# --- rays and outlines ---------------------------------------------------------------

def ray_hits(mesh, origin, direction):
    """Where a ray leaves the mesh's triangles: the distances along it,
    nearest first, and the points. Möller–Trumbore over every triangle at
    once; a scan of a million triangles answers a click in a moment."""
    v = np.asarray(mesh.vertices, float)
    t = np.asarray(mesh.triangles, np.int64)
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-300)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    w = (d * q).sum(1) * inv
    dist = (e2 * q).sum(1) * inv
    hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (dist > 1e-9)
    dist = np.unique(np.round(dist[hit], 9))     # a fan's shared apex once
    return dist, o + d * dist[:, None]


def nearest_to_ray(points, origin, direction, radius: float):
    """The point of a cloud nearest a ray, among those within `radius` of
    it: the index and the point, or (None, None) when none is."""
    pts = np.asarray(points, float)
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-300)
    rel = pts - o
    along = rel @ d
    off = np.linalg.norm(rel - along[:, None] * d[None], axis=1)
    ok = (off <= radius) & (along > 0)
    if not ok.any():
        return None, None
    # the nearest to the eye among those under the cursor
    score = np.where(ok, along, np.inf)
    i = int(score.argmin())
    return i, pts[i]


def mesh_silhouette(mesh, direction) -> list[tuple[np.ndarray, bool]]:
    """The mesh's outline seen along `direction` (parallel view): the
    edges between a facing and a facing-away triangle, and the edges on
    the mesh's boundary, chained into polylines [(points, closed)]."""
    v = np.asarray(mesh.vertices, float)
    t = np.asarray(mesh.triangles, np.int64)
    if len(t) == 0:
        return []
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-300)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    area = np.linalg.norm(n, axis=1)
    real = area > area.max() * 1e-9          # a pole's fan has no face
    facing = (n @ d) < 0
    # every edge as (lo, hi) with its triangle
    pairs = np.array([[0, 1], [1, 2], [2, 0]])
    e = t[:, pairs].reshape(-1, 2)
    e = np.sort(e, axis=1)
    tri_of = np.repeat(np.arange(len(t)), 3)
    keys = e[:, 0] * len(v) + e[:, 1]
    order = np.argsort(keys, kind="stable")
    keys, tri_of = keys[order], tri_of[order]
    uniq, start, count = np.unique(keys, return_index=True, return_counts=True)
    boundary = uniq[count == 1]
    two = count == 2
    first = tri_of[start[two]]
    second = tri_of[start[two] + 1]
    crease = uniq[two][(facing[first] != facing[second])
                       & real[first] & real[second]]
    chosen = np.concatenate([boundary, crease])
    if not len(chosen):
        return []
    segs = np.stack([chosen // len(v), chosen % len(v)], 1)
    scale = float(np.linalg.norm(v.max(0) - v.min(0)))
    # a fan of zero-area triangles at a pole gives a loop of no length
    return [(pts, closed) for pts, closed in _chain_by_index(v, segs)
            if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() > scale * 1e-9]


def brep_silhouette(shape, direction) -> list:
    """A surface's or solid's outline seen along `direction`, as 3-D
    curves on the surface (OCCT's hidden-line outline)."""
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

    from . import occ
    from .geometry import bbox, edges_of
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-300)
    helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(d, helper)
    x /= np.linalg.norm(x)
    (mn, mx) = bbox(shape)
    centre = (np.asarray(mn) + np.asarray(mx)) / 2
    # the projector looks towards the scene: its direction is the view's
    # reverse, from the scene to the viewer
    ax2 = gp_Ax2(gp_Pnt(*centre), gp_Dir(*(-d)), gp_Dir(*x))
    algo = HLRBRep_Algo()
    algo.Add(shape)
    algo.Projector(HLRAlgo_Projector(ax2))
    algo.Update()
    algo.Hide()
    conv = HLRBRep_HLRToShape(algo)
    out = conv.OutLineVCompound3d()
    if out is None or out.IsNull():
        return []
    occ.ensure_curves3d(out)
    return edges_of(out)
