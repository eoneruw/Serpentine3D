"""PointDeviation says how far objects sit from a reference.

A surface drawn over a scan is only as good as its distance from the
scan, and that has to be numbers: the worst spot and where it is, the
average, how much lies within the tolerance that matters. The samples
come back as a point cloud coloured by distance, on the Analysis layer,
and nothing picked is changed.

The nearest-point machinery (core/meshquery.py) is exact: every query
is measured to the triangles in the cells around it, widening until
nothing nearer can be filed in a cell not yet looked at.
"""

import numpy as np
import pytest

from serpentine3d.core import deviation as dv
from serpentine3d.core import geometry as g
from serpentine3d.core import meshquery as mq
from serpentine3d.core.mesh import MeshShape
from tests.test_a_scan_can_be_sectioned import box_mesh, cylinder_cloud, sphere_mesh


def flat_mesh(size=10.0):
    return MeshShape(np.array([[0, 0, 0], [size, 0, 0], [size, size, 0],
                               [0, size, 0]], float),
                     np.array([[0, 1, 2], [0, 2, 3]]))


# --- nearest points ---------------------------------------------------------------

def test_nearest_point_on_a_mesh_is_exact():
    """Against every triangle, one by one, the grid gives the same."""
    m = sphere_mesh(1.0, 40)
    grid = mq.MeshGrid(m.vertices, m.triangles)
    rng = np.random.default_rng(0)
    q = rng.normal(size=(200, 3))
    q = q / np.linalg.norm(q, axis=1)[:, None] * rng.uniform(0.5, 1.5, (200, 1))
    brute = np.array([
        mq.point_triangle_distance(np.repeat(p[None], len(grid.t), 0),
                                   grid.a, grid.b, grid.c)[0].min()
        for p in q])
    d, near, _ = grid.nearest(q)
    assert np.abs(d - brute).max() < 1e-12
    # the nearest point really is on the mesh, at the distance given
    assert np.allclose(np.linalg.norm(q - near, axis=1), d)


def test_the_box_corners_edges_and_faces_are_all_nearest_somewhere():
    grid = mq.MeshGrid(box_mesh().vertices, box_mesh().triangles)
    d, near, _ = grid.nearest(np.array([[5, 3, 9], [-1, -1, -1], [5, -2, 2],
                                        [5, 3, 2]]))
    assert d == pytest.approx([5.0, np.sqrt(3), 2.0, 2.0])
    assert near.tolist() == [[5, 3, 4], [0, 0, 0], [5, 0, 2], [5, 3, 0]]


def test_signed_distance_follows_the_triangles_normals():
    grid = mq.MeshGrid(flat_mesh().vertices, flat_mesh().triangles)
    d, _, _ = grid.signed(np.array([[5, 5, 1], [5, 5, -2]]))
    assert d == pytest.approx([1.0, -2.0])


def test_a_far_point_is_left_alone_when_asked():
    grid = mq.MeshGrid(flat_mesh().vertices, flat_mesh().triangles)
    d, _, _ = grid.nearest(np.array([[5, 5, 1], [5, 5, 50]]), max_distance=10)
    assert d[0] == pytest.approx(1.0)
    assert np.isinf(d[1])
    d, _, _ = grid.nearest(np.array([[5, 5, 50]]))
    assert d[0] == pytest.approx(50.0)


def test_a_two_million_triangle_scan_answers_in_a_moment():
    import time
    big = sphere_mesh(1.0, 700)
    rng = np.random.default_rng(0)
    q = rng.normal(size=(20000, 3))
    q = q / np.linalg.norm(q, axis=1)[:, None] * rng.uniform(0.99, 1.01, (20000, 1))
    t = time.perf_counter()
    grid = mq.MeshGrid(big.vertices, big.triangles)
    d, _, _ = grid.nearest(q, max_distance=0.05)
    assert time.perf_counter() - t < 8.0
    assert np.abs(d - np.abs(np.linalg.norm(q, axis=1) - 1)).max() < 1e-4


def test_nearest_point_of_a_cloud():
    grid = mq.CloudGrid(np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0]], float))
    d, near = grid.nearest(np.array([[1, 0, 0], [9, 9, 3]]))
    assert d == pytest.approx([1.0, np.sqrt(1 + 1 + 9)])
    assert near.tolist() == [[0, 0, 0], [10, 10, 0]]


# --- the report ------------------------------------------------------------------------

def test_a_sheet_a_unit_above_a_flat_mesh_deviates_by_one():
    sheet = g.extrude(g.make_line((1, 1, 1), (9, 1, 1)), (0, 1, 0), 8.0)
    report = dv.deviation([sheet], dv.Reference([flat_mesh()]),
                          good=0.5, bad=2.0)
    assert report.max == pytest.approx(1.0, abs=1e-9)
    assert report.mean == pytest.approx(1.0, abs=1e-9)
    assert report.signed
    assert report.within_good == 0.0
    assert report.beyond_bad == 0.0
    assert len(report.points) == 32 * 32
    # every sample lies on the sheet
    assert np.allclose(report.points[:, 2], 1.0)


def test_the_sign_flips_with_the_side():
    above = g.extrude(g.make_line((1, 1, 1), (9, 1, 1)), (0, 1, 0), 8.0)
    below = g.extrude(g.make_line((1, 1, -1), (9, 1, -1)), (0, 1, 0), 8.0)
    ref = dv.Reference([flat_mesh()])
    a = dv.deviation([above], ref, good=0.5, bad=2.0).distance
    b = dv.deviation([below], ref, good=0.5, bad=2.0).distance
    assert np.sign(a).min() == np.sign(a).max()
    assert np.sign(b).min() == np.sign(b).max()
    assert np.sign(a[0]) == -np.sign(b[0])


def test_a_sphere_face_against_its_mesh_deviates_by_the_chord():
    report = dv.deviation([g.make_sphere((0, 0, 0), 1.0)],
                          dv.Reference([sphere_mesh(1.0, 100)]),
                          good=0.001, bad=0.01, density="fine")
    assert report.max < 0.001
    assert report.within_good == 100.0


def test_a_mesh_can_be_tested_against_a_surface():
    report = dv.deviation([sphere_mesh(1.0, 60)],
                          dv.Reference([g.make_sphere((0, 0, 0), 1.0)]),
                          good=0.005, bad=0.05)
    assert report.max < 0.003
    assert len(report.points) == len(sphere_mesh(1.0, 60).vertices)


def test_a_cloud_reference_is_unsigned_and_far_samples_are_beyond():
    cloud = cylinder_cloud()
    cyl = g.make_cylinder((0, 0, 0), 2.0, 5.0)          # with its caps
    report = dv.deviation([cyl], dv.Reference([cloud]), good=0.02, bad=0.1)
    assert not report.signed
    assert report.beyond_bad > 30.0                      # the caps
    assert report.within_good > 20.0                     # the side
    # the cap's centre is farther than ten times Bad, so not chased
    assert (~report.measured).any()


def test_colours_run_green_to_red():
    report = dv.DeviationReport(np.zeros((4, 3)),
                                np.array([0.1, 0.5, 1.25, np.inf]),
                                True, 0.5, 2.0, 20.0)
    rgb = report.colours()
    assert rgb[0].tolist() == [60, 180, 75]
    assert rgb[1].tolist() == [60, 180, 75]
    assert rgb[2][0] > rgb[0][0] and rgb[2][1] > 100          # yellowish
    assert rgb[3].tolist() == [130, 130, 130]


def test_the_worst_point_is_where_the_largest_deviation_is():
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float)
    report = dv.DeviationReport(pts, np.array([0.1, -3.0, 0.2]), True,
                                0.5, 2.0, 20.0)
    assert report.worst == (1.0, 0.0, 0.0)
    assert report.max == 3.0


# --- the command ----------------------------------------------------------------------------

def test_pointdeviation_reports_and_leaves_coloured_points(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    scan = scene.add(flat_mesh(), name="Scan")
    hood = scene.add(g.extrude(g.make_line((1, 1, 1), (9, 1, 1)),
                               (0, 1, 0), 8.0), name="Hood")
    proc.run("pointdeviation")
    proc.set_option("Good", "0.25")
    proc.click_object(hood.id)
    proc.finish_selection()
    proc.set_option("Bad", "1.5")
    proc.click_object(scan.id)
    proc.finish_selection()
    assert not proc.busy
    [line] = [m for m in said if m.startswith("Hood vs Scan")]
    assert "max 1 mm" in line
    assert "0% within 0.25 mm" in line
    assert "0% beyond 1.5 mm" in line
    assert "1024 samples, signed" in line
    clouds = [o for o in scene.all() if o.kind == "pointcloud"]
    assert len(clouds) == 1
    assert clouds[0].name == "Deviation of Hood vs Scan"
    assert clouds[0].layer_id == scene.layers.find_by_name("Analysis").id
    assert clouds[0].shape.rgb is not None
    # the hood and the scan are untouched
    assert scene.get(hood.id).kind == "surface"
    assert scene.get(scan.id).kind == "mesh"


def test_a_second_run_replaces_the_points(env):
    scene, _, _, _, proc = env
    scan = scene.add(flat_mesh(), name="Scan")
    hood = scene.add(g.extrude(g.make_line((1, 1, 1), (9, 1, 1)),
                               (0, 1, 0), 8.0), name="Hood")
    for _ in range(2):
        proc.run("pointdeviation")
        proc.click_object(hood.id)
        proc.finish_selection()
        proc.click_object(scan.id)
        proc.finish_selection()
    assert len([o for o in scene.all() if o.kind == "pointcloud"]) == 1


def test_points_no_leaves_nothing_behind(env):
    scene, _, _, _, proc = env
    scan = scene.add(flat_mesh(), name="Scan")
    hood = scene.add(g.extrude(g.make_line((1, 1, 1), (9, 1, 1)),
                               (0, 1, 0), 8.0), name="Hood")
    proc.run("pointdeviation")
    proc.set_option("Points", "No")
    proc.click_object(hood.id)
    proc.finish_selection()
    proc.click_object(scan.id)
    proc.finish_selection()
    assert len(scene.all()) == 2


def test_the_reference_cannot_be_the_test_object(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    hood = scene.add(g.extrude(g.make_line((1, 1, 1), (9, 1, 1)),
                               (0, 1, 0), 8.0), name="Hood")
    proc.run("pointdeviation")
    proc.click_object(hood.id)
    proc.finish_selection()
    proc.click_object(hood.id)
    proc.finish_selection()
    assert not proc.busy
    assert any("other than what is being tested" in m for m in said)
