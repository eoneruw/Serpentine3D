"""The gumball's scale handles work on a mesh and a point cloud.

Dragging a scale handle on a scan handed the mesh to the kernel's
non-uniform transform, which only takes B-reps, and the viewport raised
on every mouse move. A mesh and a cloud carry their own matrix
transform, as they do for move, rotate and mirror.
"""

import numpy as np
import pytest

from serpentine3d.core import geometry as g
from serpentine3d.core.mesh import MeshShape
from serpentine3d.core.pointcloud import PointCloudShape


def _box_mesh():
    verts = np.array([[x, y, z] for x in (0, 10) for y in (0, 6)
                      for z in (0, 4)], float)
    return MeshShape(verts, np.array([[0, 1, 2], [4, 5, 6]]))


def test_a_mesh_scales_along_an_axis():
    out = g.scale_along_axis(_box_mesh(), (0, 0, 0), (1, 0, 0), 2.0)
    assert isinstance(out, MeshShape)
    (mn, mx) = out.bbox()
    assert mx[0] == pytest.approx(20.0)
    assert mx[1] == pytest.approx(6.0) and mx[2] == pytest.approx(4.0)


def test_a_cloud_scales_along_an_axis_about_a_centre():
    cloud = PointCloudShape(np.array([[0, 0, 0], [10, 0, 0], [5, 3, 0]], float))
    out = g.scale_along_axis(cloud, (5, 0, 0), (1, 0, 0), 0.5)
    assert isinstance(out, PointCloudShape)
    xs = sorted(float(p[0]) for p in out.xyz)
    assert xs == pytest.approx([2.5, 5.0, 7.5])


def test_a_brep_still_goes_through_the_kernel():
    out = g.scale_along_axis(g.make_box((0, 0, 0), 10, 6, 4), (0, 0, 0),
                             (0, 0, 1), 3.0)
    assert g.bbox(out)[1][2] == pytest.approx(12.0, abs=1e-6)
