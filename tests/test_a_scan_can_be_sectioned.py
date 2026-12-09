"""Contour and Section cut meshes and point clouds, and give back curves.

A scan is a mesh or a cloud, and the first thing anyone wants from it is
its outline at a station: a curve to trace over, measure, or loft from.
OCCT cannot section a mesh, so the cut is made in numpy: each crossing
is found on the mesh edge it lies on, so the pieces join exactly and a
closed mesh gives closed loops; a cloud's slab of points is averaged
into beads along the section, which takes the scanner's noise out. Each
piece comes back as a degree-3 curve within the file's tolerance, or
as the raw polyline on request.
"""

import numpy as np
import pytest

from serpentine3d.core import geometry as g
from serpentine3d.core import meshquery as mq
from serpentine3d.core.mesh import MeshShape
from serpentine3d.core.pointcloud import PointCloudShape


def sphere_mesh(radius=1.0, rings=48):
    th = np.linspace(0, np.pi, rings)
    ph = np.linspace(0, 2 * np.pi, 2 * rings, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    verts = np.stack([radius * np.sin(T) * np.cos(P),
                      radius * np.sin(T) * np.sin(P),
                      radius * np.cos(T)], -1).reshape(-1, 3)
    w = 2 * rings
    tris = []
    for i in range(rings - 1):
        for j in range(w):
            a, b = i * w + j, i * w + (j + 1) % w
            tris.append([a, b, a + w])
            tris.append([b, b + w, a + w])
    return MeshShape(verts, np.array(tris))


def box_mesh(size=(10.0, 6.0, 4.0)):
    sx, sy, sz = size
    verts = np.array([[x, y, z] for x in (0, sx) for y in (0, sy)
                      for z in (0, sz)], float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
             (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in faces:
        tris += [[a, b, c], [a, c, d]]
    return MeshShape(verts, np.array(tris))


def cylinder_cloud(radius=2.0, height=5.0, count=60000, noise=0.01,
                   sweep=2 * np.pi, seed=0):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, sweep, count)
    z = rng.uniform(0, height, count)
    xyz = np.stack([radius * np.cos(ang), radius * np.sin(ang), z], 1)
    return PointCloudShape(xyz + rng.normal(0, noise, (count, 3)))


def _radii(curve, samples=400):
    pts = np.array(g.sample_curve(curve, samples))
    return np.sqrt((pts[:, :2] ** 2).sum(1)), pts[:, 2]


# --- meshes --------------------------------------------------------------------

def test_a_sphere_mesh_sections_to_one_closed_loop_of_the_right_radius():
    curves = g.section_curves(sphere_mesh(), (0, 0, 0.3), (0, 0, 1))
    [loop] = curves
    assert g.is_closed_curve(loop)
    r, z = _radii(loop)
    expect = np.sqrt(1 - 0.3 ** 2)
    assert r.min() == pytest.approx(expect, abs=0.002)
    assert r.max() == pytest.approx(expect, abs=0.002)
    assert np.allclose(z, 0.3, atol=1e-9)
    # one smooth curve, not a chain of hundreds of lines
    assert len(g.edges_of(loop)) == 1


def test_a_plane_that_misses_the_mesh_gives_nothing():
    assert g.section_curves(sphere_mesh(), (0, 0, 2), (0, 0, 1)) == []


def test_the_pieces_join_exactly_so_a_box_gives_a_rectangle():
    curves = g.section_curves(box_mesh(), (0, 0, 2), (0, 0, 1),
                              mesh_output="polyline")
    [rect] = curves
    assert g.is_closed_curve(rect)
    assert g.curve_length(rect) == pytest.approx(2 * (10 + 6), abs=1e-9)


def test_a_tilted_plane_cuts_the_box_into_a_closed_loop_too():
    [loop] = g.section_curves(box_mesh(), (5, 3, 2), (1, 0.3, 0.2))
    assert g.is_closed_curve(loop)


def test_an_open_mesh_gives_an_open_curve():
    # the top half of the sphere only
    m = sphere_mesh()
    keep = (m.vertices[m.triangles] [:, :, 2] > -1e-9).all(1)
    half = MeshShape(m.vertices, m.triangles[keep])
    [arc] = g.section_curves(half, (0, 0, 0), (1, 0, 0))
    assert not g.is_closed_curve(arc)
    # the mesh ends a ring above the equator, so a little under pi
    assert 2.9 < g.curve_length(arc) < np.pi + 0.01


def test_mesh_contours_come_at_every_level():
    levels = g.contour(sphere_mesh(), (0, 0, 1), 0.25)
    assert len(levels) == 7
    assert all(len(curves) == 1 for _, curves in levels)


def test_a_big_scan_sections_in_a_moment():
    import time
    big = sphere_mesh(1.0, 700)                  # ~2 million triangles
    t = time.perf_counter()
    [loop] = g.section_curves(big, (0, 0, 0.1), (0, 0, 1))
    assert time.perf_counter() - t < 3.0
    assert g.is_closed_curve(loop)


# --- point clouds ------------------------------------------------------------------

def test_a_cylinder_cloud_sections_to_one_closed_loop_within_the_noise():
    cloud = cylinder_cloud()
    [loop] = g.section_curves(cloud, (0, 0, 2.5), (0, 0, 1))
    assert g.is_closed_curve(loop)
    r, z = _radii(loop)
    assert abs(r - 2.0).max() < 0.01                 # the noise averaged out
    assert g.curve_length(loop) == pytest.approx(2 * np.pi * 2, rel=0.01)
    assert np.allclose(z, 2.5, atol=1e-9)


def test_a_half_cylinder_cloud_gives_one_open_arc():
    cloud = cylinder_cloud(sweep=np.pi)
    [arc] = g.section_curves(cloud, (0, 0, 2.5), (0, 0, 1))
    assert not g.is_closed_curve(arc)
    assert g.curve_length(arc) == pytest.approx(np.pi * 2, rel=0.05)


def test_two_separate_clouds_give_two_pieces():
    a = cylinder_cloud(radius=1.0, count=20000)
    b = cylinder_cloud(radius=1.0, count=20000, seed=1)
    xyz = np.concatenate([a.xyz, b.xyz + np.array([10.0, 0, 0])])
    curves = g.section_curves(PointCloudShape(xyz), (0, 0, 2.5), (0, 0, 1))
    assert len(curves) == 2
    assert all(g.is_closed_curve(c) for c in curves)


def test_a_sparse_cloud_still_gives_a_curve():
    [c] = g.section_curves(cylinder_cloud(count=20000), (0, 0, 2.5),
                           (0, 0, 1))
    r, _ = _radii(c)
    assert abs(r - 2.0).max() < 0.05


# --- the fit --------------------------------------------------------------------------

def test_the_fit_stays_within_tolerance_and_is_light():
    th = np.linspace(0, np.pi, 400)
    wave = np.stack([th * 10, np.sin(th * 3) * 2, np.zeros_like(th)], 1)
    curve = mq.fit_polyline(wave, closed=False, tolerance=0.01)
    pts = np.array(g.sample_curve(curve, 2000))
    # every sample lies within tolerance of the polyline
    seg_a, seg_b = wave[:-1], wave[1:]
    ab = seg_b - seg_a
    ap = pts[:, None, :] - seg_a[None]
    t = np.clip((ap * ab[None]).sum(-1) / (ab ** 2).sum(-1)[None], 0, 1)
    foot = seg_a[None] + t[..., None] * ab[None]
    assert np.linalg.norm(pts[:, None] - foot, axis=-1).min(1).max() < 0.011
    assert len(g.get_control_points(curve)) < 100


# --- the commands -----------------------------------------------------------------------

def test_contour_takes_a_mesh_and_lays_the_curves_on_the_contours_layer(env):
    scene, _, _, _, proc = env
    scan = scene.add(sphere_mesh(), name="Scan")
    proc.run("contour")
    proc.click_object(scan.id)
    proc.finish_selection()
    proc.provide_text("Z")
    proc.provide_text("0.25")
    assert not proc.busy
    curves = [o for o in scene.all() if o.kind == "curve"]
    assert len(curves) == 7
    layer = scene.layers.find_by_name("Contours")
    assert all(c.layer_id == layer.id for c in curves)
    # the scan is still a mesh, untouched
    assert scene.get(scan.id).kind == "mesh"


def test_contour_output_polyline_gives_the_crossing_points_themselves(env):
    scene, _, _, _, proc = env
    scan = scene.add(box_mesh(), name="Scan")
    proc.run("contour")
    proc.set_option("Output", "Polyline")
    proc.click_object(scan.id)
    proc.finish_selection()
    proc.provide_text("Z")
    proc.provide_text("1")
    curves = [o for o in scene.all() if o.kind == "curve"]
    assert len(curves) == 3
    assert all(len(g.edges_of(c.shape)) == 4 for c in curves)


def test_section_cuts_a_point_cloud_where_the_line_is_drawn(env):
    scene, _, _, _, proc = env
    scan = scene.add(cylinder_cloud(), name="Scan")
    proc.run("section")
    proc.click_object(scan.id)
    proc.finish_selection()
    proc.provide_text("-5,0,2.5")
    proc.provide_text("5,0,2.5")
    assert not proc.busy
    curves = [o for o in scene.all() if o.kind == "curve"]
    # the plane stands on the line and leans with the CPlane: it is the
    # XZ plane, and the cylinder's outline in it is two verticals
    assert len(curves) == 2
    xs = sorted(g.bbox(c.shape)[0][0] for c in curves)
    assert xs[0] == pytest.approx(-2.0, abs=0.05)
    assert xs[1] == pytest.approx(2.0, abs=0.05)
    assert all(g.bbox(c.shape)[1][2] - g.bbox(c.shape)[0][2] > 4.5
               for c in curves)
