"""SoftMove moves held control points and lets their neighbours follow.

Pull one point of a dense surface and it spikes; pull it with a falloff
and the surface bulges, which is how a stylist nudges a shoulder line
up without re-lofting. The held points move by the whole drag, the rest
by a share that falls off with distance from the nearest held point, to
nothing at the radius. Along=Normal moves each point out of the surface
where it sits rather than sideways.
"""

import numpy as np
import pytest

from serpentine3d.core import geometry as g
from serpentine3d.core import softmove as sm


def grid_surface(n=6, step=10.0, z=0.0):
    """A flat degree-3 surface with an n×n net of control points."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    poles = TColgp_Array2OfPnt(1, n, 1, n)
    for i in range(n):
        for j in range(n):
            poles.SetValue(i + 1, j + 1, gp_Pnt(i * step, j * step, z))
    spans = n - 3
    knots = TColStd_Array1OfReal(1, spans + 1)
    mults = TColStd_Array1OfInteger(1, spans + 1)
    for k in range(spans + 1):
        knots.SetValue(k + 1, float(k))
        mults.SetValue(k + 1, 4 if k in (0, spans) else 1)
    surf = Geom_BSplineSurface(poles, knots, knots, mults, mults, 3, 3)
    return BRepBuilderAPI_MakeFace(surf, 1e-6).Face()


def _net(face):
    pts, (nu, nv) = g.surface_control_points(face)
    return np.array(pts), nu, nv


def test_the_held_point_moves_whole_and_the_corners_stay():
    face = grid_surface()
    pts, nu, nv = _net(face)
    assert (nu, nv) == (6, 6)
    centre = 2 * nv + 2                       # (2, 2) of the net
    new, followed = sm.soft_move(face, [centre], (0, 0, 10), radius=25.0)
    moved, _, _ = _net(new)
    dz = moved[:, 2] - pts[:, 2]
    assert dz[centre] == pytest.approx(10.0)
    assert dz[0] == pytest.approx(0.0)
    assert dz[-1] == pytest.approx(0.0)
    # the four nearest neighbours get the bell's value at 10 of 25
    for k in (centre - 1, centre + 1, centre - nv, centre + nv):
        assert dz[k] == pytest.approx(10 * sm.weight(10 / 25)[()], abs=1e-9)
    assert followed == int(((dz > 1e-9) & (dz < 10 - 1e-9)).sum())
    assert followed > 4


@pytest.mark.parametrize("shape, at_half", [("smooth", 0.5), ("linear", 0.5),
                                            ("dome", np.sqrt(0.75))])
def test_the_falloff_shapes(shape, at_half):
    assert sm.weight(0.0, shape) == pytest.approx(1.0)
    assert sm.weight(1.0, shape) == pytest.approx(0.0)
    assert sm.weight(0.5, shape) == pytest.approx(at_half)
    assert sm.weight(2.0, shape) == pytest.approx(0.0)       # past the radius


def test_a_zero_radius_moves_only_the_held_points():
    face = grid_surface()
    new, followed = sm.soft_move(face, [7], (0, 0, 10), radius=0.0)
    dz = _net(new)[0][:, 2]
    assert followed == 0
    assert (dz > 1e-9).sum() == 1


def test_along_normal_u_and_v_take_the_drags_reach_in_that_direction():
    face = grid_surface()
    pts, _, nv = _net(face)
    centre = 2 * nv + 2
    for along, axis in (("normal", 2), ("u", 0), ("v", 1)):
        new, _ = sm.soft_move(face, [centre], (3, 7, 1), radius=0.0,
                              along=along)
        step = _net(new)[0][centre] - pts[centre]
        expect = np.zeros(3)
        expect[axis] = (3, 7, 1)[axis]
        assert step == pytest.approx(expect, abs=1e-9), along


def test_a_curve_follows_too():
    crv = g.make_control_curve([(0, 0, 0), (10, 0, 0), (20, 0, 0),
                                (30, 0, 0), (40, 0, 0)], 3)
    new, followed = sm.soft_move(crv, [2], (0, 5, 0), radius=15.0,
                                 falloff="linear")
    ys = np.array(g.get_control_points(new))[:, 1]
    assert ys.tolist() == pytest.approx([0, 5 / 3, 5, 5 / 3, 0])
    assert followed == 2


def test_a_bad_index_or_direction_is_refused():
    face = grid_surface()
    with pytest.raises(g.GeometryError, match="out of range"):
        sm.soft_move(face, [99], (0, 0, 1), 5.0)
    with pytest.raises(g.GeometryError, match="direction"):
        sm.soft_move(face, [0], (0, 0, 1), 5.0, along="sideways")


# --- the command -----------------------------------------------------------------

def test_softmove_needs_held_points(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    scene.add(grid_surface())
    proc.run("softmove")
    assert not proc.busy
    assert any("No control points are held" in m for m in said)


def test_softmove_drags_the_held_point_and_undoes_in_one_step(env):
    scene, sel, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    sheet = scene.add(grid_surface(), name="Hood")
    nv = _net(sheet.shape)[2]
    centre = 2 * nv + 2
    sel.subobjects.append((sheet.id, "cv", centre))
    proc.run("softmove")
    proc.set_option("Shape", "Linear")
    proc.provide_text("25")                   # the falloff radius
    proc.provide_text("20,20,0")
    proc.provide_text("20,20,10")
    assert not proc.busy
    moved = _net(scene.get(sheet.id).shape)[0]
    assert moved[centre][2] == pytest.approx(10.0)
    assert moved[0][2] == pytest.approx(0.0)
    assert moved[centre + 1][2] == pytest.approx(10 * (1 - 10 / 25))
    assert any(m.startswith("Moved 1 point(s), ") and "within 25 mm" in m
               for m in said)
    proc.run("undo")
    assert _net(scene.get(sheet.id).shape)[0][centre][2] == pytest.approx(0.0)


def test_softmove_remembers_the_radius(env):
    scene, sel, _, _, proc = env
    sheet = scene.add(grid_surface())
    sel.subobjects.append((sheet.id, "cv", 14))
    proc.run("softmove")
    proc.provide_text("7")
    proc.provide_text("0,0,0")
    proc.provide_text("0,0,1")
    sel.subobjects.append((sheet.id, "cv", 14))
    proc.run("softmove")
<<<<<<< HEAD
    assert proc.request.default == pytest.approx(7.0)
    proc.cancel() if hasattr(proc, "cancel") else proc.provide_text("")
=======
    assert "Enter for 7 mm" in proc.request.prompt
    # the radius can be dragged out from the held point, or typed
    assert proc.request.number_from is not None
    proc.provide_text("")                     # Enter keeps it
    proc.provide_text("0,0,0")
    proc.provide_text("0,0,1")
    assert not proc.busy
>>>>>>> feat/softmove
