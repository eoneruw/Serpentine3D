"""Drape lays a light surface over a region of a scan.

The lazy way to a panel: drag a rectangle over the scan, and a grid of
rays dropped through it is fitted with a degree-3 surface of exactly
the number of control points asked for. The surface is light enough to
pull on, and the command says how far it strays from the scan.
"""

import numpy as np
import pytest

from serpentine3d.core import drape as dr
from serpentine3d.core import geometry as g
from tests.test_a_scan_can_be_sectioned import box_mesh, cylinder_cloud, sphere_mesh


def _grid(lo, hi, n, z):
    xs = np.linspace(lo, hi, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return X, Y, np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)


# --- dropping rays ------------------------------------------------------------------

def test_rays_land_on_the_sphere_exactly_where_a_single_ray_does():
    m = sphere_mesh(1.0, 100)
    X, Y, origins = _grid(-0.5, 0.5, 20, 5.0)
    hits = dr.drop_on_mesh(m, origins, (0, 0, -1))
    assert np.isfinite(hits).all()
    chord = np.sqrt(1 - X.ravel() ** 2 - Y.ravel() ** 2)
    assert np.abs(hits[:, 2] - chord).max() < 1e-3      # the facets' chord
    from serpentine3d.core import meshquery as mq
    for i in (0, 57, 399):
        _, p = mq.ray_hits(m, origins[i], (0, 0, -1))
        assert hits[i] == pytest.approx(p[0], abs=1e-9)


def test_rays_that_miss_are_nan_and_a_ray_behind_the_mesh_misses_too():
    m = box_mesh()
    hits = dr.drop_on_mesh(m, np.array([[5, 3, 20], [50, 50, 20], [5, 3, 2]]),
                           (0, 0, -1))
    assert hits[0] == pytest.approx([5, 3, 4])
    assert np.isnan(hits[1]).all()
    assert hits[2] == pytest.approx([5, 3, 0])        # from inside: the floor


def test_a_big_scan_takes_a_grid_of_rays_in_a_moment():
    import time
    big = sphere_mesh(1.0, 700)
    _, _, origins = _grid(-0.5, 0.5, 48, 5.0)
    t = time.perf_counter()
    hits = dr.drop_on_mesh(big, origins, (0, 0, -1))
    assert time.perf_counter() - t < 6.0
    assert np.isfinite(hits).all()


def test_rays_land_on_a_cloud_with_the_noise_averaged_out():
    cloud = cylinder_cloud()
    xs = np.linspace(-1.5, 1.5, 24)
    zs = np.linspace(0.5, 4.5, 24)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    origins = np.stack([X.ravel(), np.full(X.size, -10.0), Z.ravel()], 1)
    hits = dr.drop_on_cloud(cloud, origins, (0, 1, 0), 0.08)
    assert np.isfinite(hits).all()
    assert np.abs(hits[:, 1] + np.sqrt(4 - X.ravel() ** 2)).max() < 0.03


# --- the fit --------------------------------------------------------------------------

def test_the_fit_has_the_points_asked_and_lies_on_the_hits():
    m = sphere_mesh(1.0, 100)
    _, _, origins = _grid(-0.5, 0.5, 48, 5.0)
    hits = dr.drop_on_mesh(m, origins, (0, 0, -1)).reshape(48, 48, 3)
    face, err = dr.fit_grid(hits, 12, 10)
    assert g.surface_control_points(face)[1] == (12, 10)
    assert err < 1e-3
    from OCP.BRep import BRep_Tool
    centre = BRep_Tool.Surface_s(face).Value(0.5, 0.5)
    assert centre.Z() == pytest.approx(1.0, abs=1e-3)


def test_missed_rays_are_filled_in_from_their_neighbours():
    grid = np.zeros((8, 8, 3))
    grid[..., 0], grid[..., 1] = np.meshgrid(np.arange(8), np.arange(8),
                                             indexing="ij")
    grid[3:5, 3:5] = np.nan
    filled = dr.fill_misses(grid)
    assert np.isfinite(filled).all()
    assert filled[3, 3, 0] == pytest.approx(3.0, abs=0.5)
    assert filled[3, 3, 2] == pytest.approx(0.0)


def test_too_few_hits_or_too_few_samples_are_refused():
    with pytest.raises(g.GeometryError, match="Nothing was hit"):
        dr.fit_grid(np.full((16, 16, 3), np.nan), 4, 4)
    with pytest.raises(g.GeometryError, match="Too few samples"):
        dr.fit_grid(np.zeros((4, 4, 3)), 12, 12)


# --- the command ----------------------------------------------------------------------

def test_drape_over_a_mesh_from_two_corners(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    scan = scene.add(sphere_mesh(1.0, 100), name="Scan")
    proc.run("drape")
    proc.set_option("PointsU", "8")
    proc.set_option("PointsV", "6")
    proc.click_object(scan.id)
    proc.finish_selection()
    proc.provide_text("-0.5,-0.5,0")
    proc.provide_text("0.5,0.5,0")
    assert not proc.busy
    [srf] = [o for o in scene.all() if o.kind == "surface"]
    assert srf.name.startswith("Drape")
    assert g.surface_control_points(srf.shape)[1] == (8, 6)
    (mn, mx) = g.bbox(srf.shape)
    assert mn[0] == pytest.approx(-0.5, abs=1e-6)
    assert mx[0] == pytest.approx(0.5, abs=1e-6)
    assert mx[2] == pytest.approx(1.0, abs=2e-3)         # on top of the sphere
    assert mn[2] == pytest.approx(np.sqrt(0.5), abs=5e-3)  # down to the corners
    assert any(m.startswith("Draped Drape, 8×6 points, over Scan within")
               for m in said)
    assert scene.get(scan.id).kind == "mesh"


def test_drape_over_a_solid_meshes_it_first(env):
    scene, _, _, _, proc = env
    ball = scene.add(g.make_sphere((0, 0, 0), 10.0), name="Ball")
    proc.run("drape")
    proc.click_object(ball.id)
    proc.finish_selection()
    proc.provide_text("-3,-3,0")
    proc.provide_text("3,3,0")
    srfs = [o for o in scene.all() if o.kind == "surface"]
    assert len(srfs) == 1
    assert g.bbox(srfs[0].shape)[1][2] == pytest.approx(10.0, abs=0.02)


def test_drape_says_when_rays_miss(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    scan = scene.add(sphere_mesh(1.0, 100), name="Scan")
    proc.run("drape")
    proc.click_object(scan.id)
    proc.finish_selection()
    proc.provide_text("-0.9,-0.9,0")
    proc.provide_text("0.9,0.9,0")
    assert any("rays missed and were filled in" in m for m in said)
    assert len([o for o in scene.all() if o.kind == "surface"]) == 1
