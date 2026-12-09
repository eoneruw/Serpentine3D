"""MatchSrf moves one surface's edge onto another's, with the continuity
asked for, and nothing else about the surface moves.

The surface to change is matched along its natural edge by rewriting the
rows of control points nearest it: the first row for position, the
second for the slope across the seam, the third for the curvature. The
far edge stays put, a trimmed edge is refused with a message that says
what to do, and a curve target gives position only. EdgeContinuity reads
the same seam back.
"""

import numpy as np
import pytest

from serpentine3d.core import geometry as g
from serpentine3d.core import matchsrf as ms


def _arc(x, r, z):
    """A half circle in the plane x = x, radius r, centred at (x, 0, z)."""
    return g.make_arc_3pt((x, -r, z), (x, 0, z + r), (x, r, z))


def _flat_pair():
    """Two flat sheets a unit apart in z, meeting at x = 10."""
    a = g.extrude(g.make_line((0, 0, 0), (10, 0, 0)), (0, 1, 0), 8.0)
    b = g.extrude(g.make_line((10, 0, 1), (20, 0, 1)), (0, 1, 0), 8.0)
    return a, b


def _edge_near(shape, point):
    return ms._nearest_edge(g.faces_of(shape)[0], point)[0]


def _cylinder_pair():
    """Two half cylinders of different radius, a step and a tilt apart."""
    a = g.extrude(_arc(0, 6, 0), (1, 0, 0), 10.0)
    b = g.extrude(_arc(10.5, 5, 0.5), (1, 0, 0), 10.0)
    return a, b


def _far_edge_distance(before, after, point):
    """How far the edge of `after` nearest `point` strays from the
    same edge of `before`, by nearest sample (so within 0.005 of an
    8-long edge is the sampling, not a move)."""
    e0 = _edge_near(before, point)
    e1 = _edge_near(after, point)
    old = ms._edge_samples(e0, 2001)
    new = ms._edge_samples(e1, 65)
    return float(np.sqrt(((new[:, None] - old[None]) ** 2).sum(-1))
                 .min(1).max())


# --- the geometry -----------------------------------------------------------

def test_position_closes_the_gap_between_two_flat_sheets():
    a, b = _flat_pair()
    ea, eb = _edge_near(a, (10, 4, 0)), _edge_near(b, (10, 4, 1))
    assert ms.edge_continuity(a, ea, b, eb).max_gap == pytest.approx(1.0, abs=1e-6)

    face, report, notes = ms.match_surface(a, ea, b, eb,
                                           continuity="position")
    assert report.max_gap < 1e-6
    assert notes == []
    # the far edge is where it was
    assert _far_edge_distance(a, face, (0, 4, 0)) < 0.005


@pytest.mark.parametrize("continuity", ["tangent", "curvature"])
def test_the_cylinders_meet_with_the_continuity_asked(continuity):
    a, b = _cylinder_pair()
    ea, eb = _edge_near(a, (10, 0, 6)), _edge_near(b, (10.5, 0, 5.5))
    before = ms.edge_continuity(a, ea, b, eb)
    assert before.max_gap > 1.0 and before.max_tangent_deg > 4.0

    face, report, notes = ms.match_surface(a, ea, b, eb,
                                           continuity=continuity)
    assert report.max_gap < 1e-5
    assert report.max_tangent_deg < 0.01
    if continuity == "curvature":
        assert report.max_curvature_pct < 0.1
    # arcs are rational: the surface was refit, and it says so
    assert any("rational" in n for n in notes)
    # the far edge stays within the refit's own tolerance
    assert _far_edge_distance(a, face, (0, 0, 6)) < 0.01


def test_curvature_match_takes_on_the_targets_curvature():
    """A cylinder has no curvature along its rulings; a loft of arcs of
    shrinking radius does. Matching for curvature gives the cylinder's
    edge the loft's curvature across the seam."""
    b = g.loft([_arc(10, 5, 0), _arc(12, 4.5, 0), _arc(14, 3.5, 0),
                _arc(16, 2, 0)])
    a = g.extrude(_arc(0, 5.5, 0.3), (1, 0, 0), 10.0)
    ea, eb = _edge_near(a, (10, 0, 5.8)), _edge_near(b, (10, 0, 5))

    _, tangent, _ = ms.match_surface(a, ea, b, eb, continuity="tangent")
    _, curvature, _ = ms.match_surface(a, ea, b, eb, continuity="curvature")
    mid = len(curvature.curvature_b) // 2
    assert abs(curvature.curvature_b[mid]) > 0.05
    assert tangent.max_curvature_pct > 50
    assert curvature.max_curvature_pct < 0.1
    assert curvature.curvature_a[mid] == pytest.approx(
        curvature.curvature_b[mid], abs=1e-6)


def test_preserve_keeps_the_far_edge_and_adds_rows_to_do_it():
    a, b = _flat_pair()
    ea, eb = _edge_near(a, (10, 4, 0)), _edge_near(b, (10, 4, 1))
    face, report, notes = ms.match_surface(a, ea, b, eb,
                                           continuity="curvature",
                                           preserve="tangent")
    assert report.max_gap < 1e-6 and report.max_tangent_deg < 1e-6
    assert _far_edge_distance(a, face, (0, 4, 0)) < 0.005
    _, (nu, nv) = g.surface_control_points(face)
    assert nu * nv >= 5 * 2
    assert any("degree" in n for n in notes)


def test_a_curve_target_gives_position_only():
    a, _ = _flat_pair()
    ea = _edge_near(a, (10, 4, 0))
    curve = g.make_line((10, 0, 2), (10, 8, 2))
    face, report, notes = ms.match_surface(a, ea, curve,
                                           g.edges_of(curve)[0],
                                           continuity="tangent")
    assert report.max_gap < 1e-6
    assert notes[0].startswith("The target is a curve")
    assert g.bbox(face)[1][2] == pytest.approx(2.0, abs=1e-6)


def test_a_trimmed_edge_is_refused_with_the_way_out():
    a = g.extrude(g.make_line((0, 0, 0), (10, 0, 0)), (0, 1, 0), 8.0)
    cutter = g.extrude(g.make_line((5, -1, -1), (15, 9, -1)), (0, 0, 1), 3.0)
    pieces = g.split_shape(a, [cutter])
    trimmed = next(p for p in pieces if g.bbox(p)[0][0] < 1e-6)
    edge = _edge_near(trimmed, (7.5, 4, 0))        # the diagonal cut
    with pytest.raises(g.GeometryError, match="trimmed.*Untrim"):
        ms.side_of_edge(trimmed, edge)


def test_refine_adds_points_until_the_match_holds():
    """A coarse flat sheet matched to a wavy edge cannot follow it with
    two points across; Refine adds knots along the edge until it does."""
    a = g.extrude(g.make_line((0, 0, 0), (10, 0, 0)), (0, 1, 0), 8.0)
    wave = g.make_interp_curve([(10, y, 0.3 * np.sin(y)) for y in
                                np.linspace(0, 8, 17)])
    ea = _edge_near(a, (10, 4, 0))
    coarse, report, _ = ms.match_surface(a, ea, wave, g.edges_of(wave)[0],
                                         continuity="position")
    fine, refined, notes = ms.match_surface(a, ea, wave,
                                            g.edges_of(wave)[0],
                                            continuity="position",
                                            refine=True)
    assert report.max_gap > refined.max_gap
    assert refined.max_gap < 1e-3
    assert any("Refined" in n for n in notes)
    n0 = np.prod(g.surface_control_points(coarse)[1])
    n1 = np.prod(g.surface_control_points(fine)[1])
    assert n1 > n0


# --- the commands -------------------------------------------------------------

def test_matchsrf_by_clicks_near_the_edges(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    a, b = _flat_pair()
    hood = scene.add(a, name="Hood")
    cowl = scene.add(b, name="Cowl")
    proc.run("matchsrf")
    proc.set_option("Continuity", "Curvature")
    proc.click_object(hood.id, at=(9.5, 4, 0))
    proc.click_object(cowl.id, at=(10.5, 4, 1))
    assert not proc.busy
    assert any(m.startswith("Matched Hood to Cowl: position within")
               for m in said)
    face = scene.get(hood.id).shape
    (mn, mx) = g.bbox(face)
    assert mx[2] == pytest.approx(1.0, abs=1e-6)
    assert mn[0] == pytest.approx(0.0, abs=1e-6)        # the far edge
    # the cowl is untouched
    assert g.bbox(scene.get(cowl.id).shape)[0][2] == pytest.approx(1.0, abs=1e-6)


def test_matchsrf_takes_held_edge_picks(env):
    scene, sel, _, _, proc = env
    a, b = _flat_pair()
    hood = scene.add(a, name="Hood")
    cowl = scene.add(b, name="Cowl")

    def edge_index(obj, x):
        for i, e in enumerate(g.edges_of(obj.shape)):
            (mn, mx) = g.bbox(e)
            if abs(mn[0] - x) < 1e-6 and abs(mx[0] - x) < 1e-6:
                return i
    sel.subobjects.append((hood.id, "edge", edge_index(hood, 10.0)))
    sel.subobjects.append((cowl.id, "edge", edge_index(cowl, 10.0)))
    proc.run("matchsrf")
    assert not proc.busy
    assert g.bbox(scene.get(hood.id).shape)[1][2] == pytest.approx(1.0,
                                                                   abs=1e-6)


def test_matchsrf_undoes_in_one_step(env):
    scene, _, hist, _, proc = env
    a, b = _flat_pair()
    hood = scene.add(a)
    cowl = scene.add(b)
    hist.mark_saved() if hasattr(hist, "mark_saved") else None
    proc.run("matchsrf")
    proc.click_object(hood.id, at=(9.5, 4, 0))
    proc.click_object(cowl.id, at=(10.5, 4, 1))
    assert g.bbox(scene.get(hood.id).shape)[1][2] == pytest.approx(1.0, abs=1e-6)
    proc.run("undo")
    assert g.bbox(scene.get(hood.id).shape)[1][2] == pytest.approx(0.0, abs=1e-6)


def test_edgecontinuity_reads_the_seam(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    a, b = _flat_pair()
    hood = scene.add(a, name="Hood")
    cowl = scene.add(b, name="Cowl")
    proc.run("edgecontinuity")
    proc.click_object(hood.id, at=(9.5, 4, 0))
    proc.click_object(cowl.id, at=(10.5, 4, 1))
    assert not proc.busy
    [line] = [m for m in said if m.startswith("Hood meets Cowl")]
    assert "position within 1 mm" in line
    assert "tangent within 0°" in line
    # nothing changed
    assert g.bbox(scene.get(hood.id).shape)[1][2] == pytest.approx(0.0, abs=1e-6)
