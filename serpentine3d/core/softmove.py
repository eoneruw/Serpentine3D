"""SoftMove: move control points and let their neighbours follow.

Rhino's SoftMove, with MoveUVN's directions. The held control points
move by the whole drag; every other control point of the same object
moves by a share of it that falls off with its distance from the
nearest held point, to nothing at the radius. Pull one point of a dense
surface and the surface bulges instead of spiking.

`along` says what the drag means: `free` moves points by the drag
vector; `normal`, `u` and `v` move each point along the surface's own
normal or isoparametric direction where that point sits, by the drag's
length in that direction at the first held point, so the shape bulges
out of itself rather than sideways.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import (
    GeometryError,
    _control_point_map,
    _curve_from_splines,
    _face_bspline_surface,
    _pnt,
    pnt_tuple,
    shape_kind,
)
from .tolerance import tol

SHAPES = ("smooth", "linear", "dome")
ALONG = ("free", "normal", "u", "v")


def weight(t: np.ndarray, shape: str = "smooth") -> np.ndarray:
    """How much of the move a point at `t` (0 at the held point, 1 at
    the radius) gets."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    if shape == "linear":
        return 1.0 - t
    if shape == "dome":
        return np.sqrt(np.maximum(1.0 - t * t, 0.0))
    return 0.5 * (1.0 + np.cos(math.pi * t))


def _greville(bs_knots, bs_mults, degree: int, n: int) -> np.ndarray:
    flat = np.repeat(np.asarray(bs_knots, float), np.asarray(bs_mults, int))
    return np.array([flat[i + 1:i + degree + 1].mean() for i in range(n)])


def _surface_frames(bs, nu: int, nv: int):
    """Normal, U and V unit directions of the surface where each control
    point sits (its Greville point), u-major like the flat index."""
    from OCP.gp import gp_Pnt, gp_Vec
    us = _greville([bs.UKnot(i + 1) for i in range(bs.NbUKnots())],
                   [bs.UMultiplicity(i + 1) for i in range(bs.NbUKnots())],
                   bs.UDegree(), nu)
    vs = _greville([bs.VKnot(i + 1) for i in range(bs.NbVKnots())],
                   [bs.VMultiplicity(i + 1) for i in range(bs.NbVKnots())],
                   bs.VDegree(), nv)
    normal = np.zeros((nu * nv, 3))
    du = np.zeros((nu * nv, 3))
    dv = np.zeros((nu * nv, 3))
    P, Su, Sv = gp_Pnt(), gp_Vec(), gp_Vec()
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            bs.D1(float(u), float(v), P, Su, Sv)
            a = np.array(pnt_tuple(Su))
            b = np.array(pnt_tuple(Sv))
            n = np.cross(a, b)
            k = i * nv + j
            du[k] = a / max(np.linalg.norm(a), 1e-300)
            dv[k] = b / max(np.linalg.norm(b), 1e-300)
            normal[k] = n / max(np.linalg.norm(n), 1e-300)
    return normal, du, dv


def soft_move(shape, indices, delta, radius: float, falloff: str = "smooth",
              along: str = "free"):
    """A new curve or surface with control points `indices` moved by
    `delta` and the rest following. Returns (shape, followed): how many
    points moved that were not held."""
    if falloff not in SHAPES:
        raise GeometryError(f"Unknown falloff {falloff!r}")
    if along not in ALONG:
        raise GeometryError(f"Unknown direction {along!r}")
    held = sorted({int(i) for i in indices})
    if not held:
        raise GeometryError("No control points are held")
    delta = np.asarray(delta, float)
    kind = shape_kind(shape)
    if kind == "surface":
        return _soft_move_surface(shape, held, delta, radius, falloff, along)
    if kind == "curve":
        return _soft_move_curve(shape, held, delta, radius, falloff)
    raise GeometryError("SoftMove works on curves and surfaces")


def _weights(points: np.ndarray, held: list[int], radius: float,
             falloff: str) -> np.ndarray:
    anchors = points[held]
    d = np.sqrt(((points[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)).min(1)
    if radius <= 0:
        w = np.zeros(len(points))
    else:
        w = weight(d / radius, falloff)
    w[held] = 1.0
    return w


def _soft_move_curve(shape, held, delta, radius, falloff):
    splines, pts, owners = _control_point_map(shape)
    points = np.array(pts, float)
    bad = [i for i in held if not (0 <= i < len(points))]
    if bad:
        raise GeometryError(f"Control point index {bad[0]} out of range")
    w = _weights(points, held, radius, falloff)
    moved = points + w[:, None] * delta[None, :]
    for k, (p, ws) in enumerate(zip(moved, w)):
        if ws <= 0:
            continue
        for s, i in owners[k]:
            splines[s].SetPole(i, _pnt(tuple(p)))
    followed = int(((w > 0) & (w < 1.0)).sum())
    return _curve_from_splines(splines), followed


def _soft_move_surface(shape, held, delta, radius, falloff, along):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    bs, _ = _face_bspline_surface(shape)
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    points = np.array([[pnt_tuple(bs.Pole(i + 1, j + 1)) for j in range(nv)]
                       for i in range(nu)]).reshape(-1, 3)
    bad = [i for i in held if not (0 <= i < len(points))]
    if bad:
        raise GeometryError(f"Control point index {bad[0]} out of range")
    w = _weights(points, held, radius, falloff)
    if along == "free":
        step = w[:, None] * delta[None, :]
    else:
        normal, du, dv = _surface_frames(bs, nu, nv)
        axes = {"normal": normal, "u": du, "v": dv}[along]
        # the drag's reach along that direction, read at the first held
        # point, and every point gets its share along its own direction
        amount = float(delta @ axes[held[0]])
        step = (w * amount)[:, None] * axes
    moved = points + step
    for k in range(len(points)):
        if w[k] <= 0:
            continue
        i, j = divmod(k, nv)
        bs.SetPole(i + 1, j + 1, _pnt(tuple(moved[k])))
    mk = BRepBuilderAPI_MakeFace(bs, tol())
    if not mk.IsDone():
        raise GeometryError("The surface could not be rebuilt")
    followed = int(((w > 0) & (w < 1.0)).sum())
    return mk.Face(), followed
