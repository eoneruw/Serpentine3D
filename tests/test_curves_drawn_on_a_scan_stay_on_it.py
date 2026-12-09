"""CurveOnMesh draws on a scan by clicking on it; Silhouette gives its
outline from the view.

A character line is sketched by eye on the scanned car, and it has to
land on the scan, not on the construction plane under the cursor. Each
click is dropped along the line of sight onto the mesh (or onto the
nearest cloud point under the cursor), and the curve between the clicks
is pulled onto the mesh as well, so it hugs the scan.

Silhouette gives the outline of a mesh, a surface or a solid from the
current view or a standard one: what a person traces to check the
sketch against the car's stance.
"""

import numpy as np
import pytest

from serpentine3d.core import geometry as g
from serpentine3d.core import meshquery as mq
from tests.test_a_scan_can_be_sectioned import box_mesh, cylinder_cloud, sphere_mesh

# --- rays --------------------------------------------------------------------------

def test_a_ray_hits_the_sphere_front_and_back_once_each():
    dist, pts = mq.ray_hits(sphere_mesh(1.0, 100), (0, 0, 5), (0, 0, -1))
    assert dist.tolist() == pytest.approx([4.0, 6.0], abs=1e-9)
    assert pts[0].tolist() == pytest.approx([0, 0, 1], abs=1e-9)


def test_a_ray_that_misses_hits_nothing():
    dist, _ = mq.ray_hits(sphere_mesh(), (3, 3, 5), (0, 0, -1))
    assert len(dist) == 0


def test_a_ray_behind_the_mesh_does_not_hit_it():
    dist, _ = mq.ray_hits(sphere_mesh(), (0, 0, 5), (0, 0, 1))
    assert len(dist) == 0


def test_the_nearest_cloud_point_under_the_cursor():
    cloud = cylinder_cloud()
    i, p = mq.nearest_to_ray(cloud.xyz, (0, -10, 2.5), (0, 1, 0), 0.05)
    assert p[1] == pytest.approx(-2.0, abs=0.05)         # the near side
    assert abs(p[0]) < 0.06 and abs(p[2] - 2.5) < 0.06
    i, p = mq.nearest_to_ray(cloud.xyz, (0, -10, 20), (0, 1, 0), 0.05)
    assert i is None


# --- silhouettes ------------------------------------------------------------------------

def test_a_sphere_mesh_seen_from_above_outlines_as_its_equator():
    [(pts, closed)] = mq.mesh_silhouette(sphere_mesh(1.0, 100), (0, 0, 1))
    assert closed
    assert np.abs(pts[:, 2]).max() < 0.02
    assert np.linalg.norm(pts, axis=1) == pytest.approx(1.0, abs=1e-9)


def test_a_box_mesh_outlines_as_a_rectangle_or_a_hexagon():
    [(pts, closed)] = mq.mesh_silhouette(box_mesh(), (0, 0, 1))
    assert closed and len(pts) == 4
    [(pts, closed)] = mq.mesh_silhouette(box_mesh(), (1, 1, 1))
    assert closed and len(pts) == 6


def test_an_open_mesh_outline_includes_its_border():
    m = sphere_mesh()
    keep = (m.vertices[m.triangles][:, :, 2] > -1e-9).all(1)
    from serpentine3d.core.mesh import MeshShape
    half = MeshShape(m.vertices, m.triangles[keep])
    pieces = mq.mesh_silhouette(half, (0, 0, -1))
    # the rim, seen from above a dome, is the only outline
    assert len(pieces) == 1
    pts, closed = pieces[0]
    assert closed and np.abs(pts[:, 2]).max() < 0.07


def test_a_sphere_surface_outlines_as_a_circle():
    [edge] = mq.brep_silhouette(g.make_sphere((0, 0, 0), 1.0), (0, 0, 1))
    assert g.curve_length(edge) == pytest.approx(2 * np.pi, abs=1e-6)


def test_a_cylinder_seen_from_the_side_outlines_as_two_rulings():
    edges = mq.brep_silhouette(g.make_cylinder((0, 0, 0), 2.0, 5.0),
                               (0, 1, 0))
    assert sorted(round(g.curve_length(e), 6) for e in edges) == [5.0, 5.0]


# --- the commands ---------------------------------------------------------------------------

def test_curveonmesh_drops_the_clicks_onto_the_scan_and_hugs_it(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    scan = scene.add(sphere_mesh(1.0, 100), name="Scan")
    proc.run("curveonmesh")
    proc.click_object(scan.id)
    proc.finish_selection()
    # headless the view looks down the CPlane normal: a click at z = 3
    # drops onto the top of the sphere
    for p in ("-0.5,0,3", "0,0.3,3", "0.5,0,3", "2,2,3"):
        proc.provide_text(p)
    proc.provide_text("")
    assert not proc.busy
    assert any("missed the scan" in m for m in said)
    [curve] = [o for o in scene.all() if o.kind == "curve"]
    pts = np.array(g.sample_curve(curve.shape, 200))
    r = np.linalg.norm(pts, axis=1)
    assert r.min() > 0.999 and r.max() < 1.001           # on the sphere
    assert pts[:, 2].min() > 0.8                          # the top of it
    assert any("through 3 points on Scan, hugging it" in m for m in said)


def test_curveonmesh_without_hug_only_drops_the_clicks(env):
    scene, _, _, _, proc = env
    scan = scene.add(sphere_mesh(1.0, 100), name="Scan")
    proc.run("curveonmesh")
    proc.set_option("Hug", "No")
    proc.click_object(scan.id)
    proc.finish_selection()
    for p in ("-0.5,0,3", "0.5,0,3"):
        proc.provide_text(p)
    proc.provide_text("")
    [curve] = [o for o in scene.all() if o.kind == "curve"]
    a, b = g.curve_endpoints(curve.shape)
    assert a[2] == pytest.approx(np.sqrt(1 - 0.25), abs=0.01)
    assert b[2] == pytest.approx(np.sqrt(1 - 0.25), abs=0.01)
    # a chord, not an arc: the middle cuts through the sphere
    mid = np.array(g.sample_curve(curve.shape, 3))[1]
    assert np.linalg.norm(mid) < 0.95


def test_curveonmesh_closes_on_a_cloud(env):
    scene, _, _, _, proc = env
    scan = scene.add(cylinder_cloud(), name="Scan")
    proc.run("curveonmesh")
    proc.click_object(scan.id)
    proc.finish_selection()
    # looking down from above, clicks around the rim land on the top
    for p in ("2,0,9", "0,2,9", "-2,0,9", "0,-2,9"):
        proc.provide_text(p)
    proc.provide_text("Close")
    [curve] = [o for o in scene.all() if o.kind == "curve"]
    assert g.is_closed_curve(curve.shape)
    pts = np.array(g.sample_curve(curve.shape, 100))
    # four points round a circle: a closed interpolation bulges a little
    assert 1.9 < np.sqrt((pts[:, :2] ** 2).sum(1)).max() < 2.4
    assert pts[:, 2].max() < 5.05


def test_silhouette_of_a_mesh_from_a_standard_view(env):
    scene, _, _, _, proc = env
    scan = scene.add(sphere_mesh(1.0, 100), name="Scan")
    proc.run("silhouette")
    proc.set_option("View", "Front")
    proc.click_object(scan.id)
    proc.finish_selection()
    assert not proc.busy
    curves = [o for o in scene.all() if o.kind == "curve"]
    assert 1 <= len(curves) <= 2
    for c in curves:
        pts = np.array(g.sample_curve(c.shape, 100))
        assert np.abs(pts[:, 1]).max() < 0.03              # in the y = 0 plane
        assert np.linalg.norm(pts, axis=1) == pytest.approx(1.0, abs=0.01)


def test_silhouette_of_a_solid_lands_on_it(env):
    scene, _, _, _, proc = env
    ball = scene.add(g.make_sphere((0, 0, 0), 1.0), name="Ball")
    proc.run("silhouette")
    proc.click_object(ball.id)
    proc.finish_selection()
    [c] = [o for o in scene.all() if o.kind == "curve"]
    assert g.curve_length(c.shape) == pytest.approx(2 * np.pi, abs=1e-6)
    assert scene.get(ball.id).kind == "solid"
