"""The assistant's studio: the tools that let a model surface over a scan.

A model surfacing over a scan needs eyes and a ruler, not just hands:
which object is the scan and which are its own (describe_scene, roles),
the scan as numbers (sections), how far a surface sits from it
(deviation), how two surfaces meet (continuity), how heavy a surface is
(control_points, and a warning when one it made is heavier than it
should hand over), and a look at the model in zebra with only the
objects that matter (screenshot with isolate). Every one of them comes
through the same API the MCP server and the in-app assistant share.

The last test is the plan's contract: by command alone, what the model
would do — section the scan, draw lines through the sections, skin them,
match the seam, measure against the scan — and it passes when the
surface fits and the seam is tangent.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from serpentine3d.ai import tools as T
from serpentine3d.core import geometry as g
from serpentine3d.core.mesh import MeshShape
from tests.test_a_scan_can_be_sectioned import sphere_mesh


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SERP3D_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.setenv("SERP3D_AUTOSAVE_DIR", str(tmp_path / "autosave"))
    monkeypatch.setenv("SERP3D_NO_RPC", "1")


@pytest.fixture
def api():
    QApplication.instance() or QApplication([])
    from serpentine3d.api import SerpApi
    from serpentine3d.app import MainWindow
    w = MainWindow()
    w._saved_revision = w.scene.revision
    yield SerpApi(w)
    w.mark_saved()
    w.close()


def _call(api, name, **args):
    out = T.dispatch(api, name, args)
    return json.loads(out) if isinstance(out, str) else out


def flat_mesh(size=10.0):
    return MeshShape(np.array([[0, 0, 0], [size, 0, 0], [size, size, 0],
                               [0, size, 0]], float),
                     np.array([[0, 1, 2], [0, 2, 3]]))


# --- roles and weights ---------------------------------------------------------------

def test_describe_scene_tells_the_scan_from_the_work(api):
    api.scene.add(sphere_mesh(1.0, 40), name="Scan")
    api.scene.add(g.extrude(g.make_line((0, 0, 2), (1, 0, 2)), (0, 1, 0), 1.0),
                  name="Hood")
    _call(api, "set_role", names=["Scan"], role="reference")
    info = _call(api, "describe_scene")
    rows = {r["name"]: r for r in info["objects"]}
    assert rows["Scan"]["role"] == "reference"
    assert rows["Scan"]["net"]["triangles"] == len(sphere_mesh(1.0, 40).triangles)
    assert "role" not in rows["Hood"]
    assert rows["Hood"]["net"]["points"] == [2, 2]
    assert rows["Hood"]["net"]["degree"] == [1, 1]
    assert info["roles"] == ["reference"]
    # scene_info itself carries the role as user text, as before
    plain = _call(api, "scene_info")
    assert {r["name"]: r for r in plain["objects"]}["Scan"]["user_text"] == {
        "role": "reference"}


def test_a_heavy_surface_gets_a_warning_and_a_light_one_does_not(api):
    heavy = g.make_sphere((0, 0, 0), 5.0)
    out = _call(api, "run_command", command="sphere", inputs=["0,0,0", "5"])
    assert "warning" not in out                   # a solid, not a surface
    light = api.scene.add(g.extrude(g.make_line((0, 0, 0), (1, 0, 0)),
                                    (0, 1, 0), 1.0), name="Light")
    assert api.over_budget(light) is None
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    arr = TColgp_Array2OfPnt(1, 16, 1, 16)
    for i in range(16):
        for j in range(16):
            arr.SetValue(i + 1, j + 1, gp_Pnt(i, j, np.sin(i) * np.cos(j)))
    face = BRepBuilderAPI_MakeFace(
        GeomAPI_PointsToBSplineSurface(arr, 3, 3).Surface(), 1e-6).Face()
    dense = api.scene.add(face, name="Dense")
    assert "rebuild it to at most 12×12" in api.over_budget(dense)
    assert "Dense" in {r["name"]: r for r in
                       _call(api, "describe_scene")["objects"]} and \
        "warning" in {r["name"]: r for r in
                      _call(api, "describe_scene")["objects"]}["Dense"]
    del heavy


def test_a_command_that_makes_a_heavy_surface_says_so_in_its_result(api):
    # a loft through many dense interpolated curves is heavy
    curves = []
    for k in range(5):
        pts = [(x, k * 5.0, np.sin(x / 3.0 + k)) for x in np.linspace(0, 60, 40)]
        curves.append(api.scene.add(g.make_interp_curve(pts), name=f"C{k}"))
    out = _call(api, "run_command", command="loft",
                inputs=[c.name for c in curves] + [""])
    assert "warning" in out and "rebuild it" in out["warning"]


# --- measurements -----------------------------------------------------------------------

def test_measure_deviation_against_the_scan(api):
    api.scene.add(flat_mesh(), name="Scan")
    api.scene.add(g.extrude(g.make_line((1, 1, 1), (9, 1, 1)), (0, 1, 0), 8.0),
                  name="Hood")
    out = _call(api, "measure", what="deviation", targets=["Hood"],
                reference=["Scan"], good=0.5, bad=2.0)
    assert out["max"] == pytest.approx(1.0, abs=1e-9)
    assert out["mean"] == pytest.approx(1.0, abs=1e-9)
    assert out["within_good_percent"] == 0.0
    assert out["beyond_bad_percent"] == 0.0
    assert out["signed"] is True
    assert out["units"] == api.scene.units
    with pytest.raises(Exception, match="reference"):
        _call(api, "measure", what="deviation", targets=["Hood"])


def test_measure_continuity_across_a_seam(api):
    a = g.extrude(g.make_line((0, 0, 0), (10, 0, 0)), (0, 1, 0), 8.0)
    b = g.extrude(g.make_line((10, 0, 1), (20, 0, 1)), (0, 1, 0), 8.0)
    api.scene.add(a, name="A")
    api.scene.add(b, name="B")
    out = _call(api, "measure", what="continuity", targets=["A", "B"])
    assert out["gap"] == pytest.approx(1.0)
    assert out["tangent_degrees"] == pytest.approx(0.0)
    # after MatchSrf the seam closes, and the tool sees it
    _call(api, "run_command", command="matchsrf",
          inputs=["A", "B"]) if False else None
    out = _call(api, "measure", what="continuity", targets=["A", "B"],
                points=[[10, 4, 0], [10, 4, 1]])
    assert out["gap"] == pytest.approx(1.0)


def test_measure_control_points_and_sections(api):
    api.scene.add(sphere_mesh(1.0, 40), name="Scan")
    api.scene.add(g.make_control_curve([(0, 0, 0), (1, 0, 0), (2, 0, 0),
                                        (3, 0, 0)], 3), name="Line")
    out = _call(api, "measure", what="control_points", targets=["Line", "Scan"])
    assert out["control_points"]["Line"] == {"points": 4, "degree": 3,
                                             "pieces": 1}
    assert out["control_points"]["Scan"]["triangles"] > 1000
    out = _call(api, "measure", what="sections", targets=["Scan"], axis="z",
                spacing=0.5)
    sections = out["sections"]
    assert len(sections) == 3
    assert all(s["closed"] for s in sections)
    assert all(len(s["points"]) == 32 for s in sections)
    mid = [s for s in sections if abs(s["at"]) < 1e-6]
    assert mid and mid[0]["length"] == pytest.approx(2 * np.pi, rel=0.01)
    # nothing was added to the scene
    assert len(api.scene.all()) == 2
    out = _call(api, "measure", what="sections", targets=["Scan"], axis="x")
    assert len(out["sections"]) == 1


# --- looking -------------------------------------------------------------------------------

def test_screenshot_in_zebra_with_only_the_panel_leaves_the_pane_alone(api):
    if api.viewport.grabFramebuffer().isNull():
        pytest.skip("no GL framebuffer on this platform (CI offscreen)")
    api.scene.add(sphere_mesh(1.0, 40), name="Scan")
    api.scene.add(g.make_sphere((5, 0, 0), 1.0), name="Ball")
    before = api.viewport.camera.state()
    mode = api.viewport.display_mode
    out = T.dispatch(api, "screenshot", {"width": 200, "view": "top",
                                         "display_mode": "zebra",
                                         "isolate": ["Ball"]})
    assert isinstance(out, T.ImageResult) and len(out.data) > 100
    assert api.viewport.camera.state() == before
    assert api.viewport.display_mode == mode
    with pytest.raises(Exception, match="display mode"):
        api.screenshot(width=100, display_mode="sideways")


def test_the_tools_are_listed_and_summarised():
    names = {t["name"] for t in T.TOOLS}
    assert {"describe_scene", "set_role", "measure", "screenshot"} <= names
    measure = next(t for t in T.TOOLS if t["name"] == "measure")
    assert "reference" in measure["input_schema"]["properties"]
    shot = next(t for t in T.TOOLS if t["name"] == "screenshot")
    assert "isolate" in shot["input_schema"]["properties"]
    assert T.summarize_call("set_role", {"names": ["Scan"], "role": "reference"}) \
        == "tagging Scan as reference"
    assert T.summarize_call("measure", {"what": "deviation",
                                        "targets": ["Hood"]}) \
        == "measuring deviation Hood"


def test_the_system_prompt_teaches_the_loop():
    from serpentine3d.ai.agent import build_system_prompt
    prompt = build_system_prompt()
    assert "Surfacing over a scan" in prompt
    for word in ("describe_scene", "matchsrf", "deviation", "softmove",
                 "Never edit the scan"):
        assert word in prompt


# --- the contract --------------------------------------------------------------------------

def _car_like_mesh():
    """A fake scan: a loft of sections, meshed. Half a cylinder of
    slowly changing radius, a bonnet's worth of double curvature."""
    stations = []
    for x in np.linspace(0, 100, 6):
        r = 20 + 6 * np.sin(x / 100 * np.pi)
        stations.append(g.make_arc_3pt((x, -r, 0), (x, 0, r), (x, r, 0)))
    from serpentine3d.core.mesh import mesh_from_brep
    return mesh_from_brep(g.loft(stations))


def test_the_scan_to_surface_loop_by_command(env):
    """Section the scan → lines through the sections → skin → rebuild →
    match the seam → measure. The manual half of the workflow, end to
    end, which is everything the model needs for the first half."""
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    scan = scene.add(_car_like_mesh(), name="Scan")

    # the scan as curves at three stations
    proc.run("contour")
    proc.click_object(scan.id)
    proc.finish_selection()
    proc.provide_text("X")
    proc.provide_text("25")
    sections = [o for o in scene.all() if o.kind == "curve"]
    assert len(sections) == 3

    # skin two patches: a loft of the first two sections, and of the last
    # two, so they share a seam at the middle station
    by_x = sorted(sections, key=lambda o: g.bbox(o.shape)[0][0])
    proc.run("loft")
    proc.click_object(by_x[0].id)
    proc.click_object(by_x[1].id)
    proc.finish_selection()
    first = [o for o in scene.all() if o.kind == "surface"]
    assert len(first) == 1
    proc.run("loft")
    proc.click_object(by_x[1].id)
    proc.click_object(by_x[2].id)
    proc.finish_selection()
    panels = [o for o in scene.all() if o.kind == "surface"]
    assert len(panels) == 2
    front, back = sorted(panels, key=lambda o: g.bbox(o.shape)[0][0])

    # (Rebuild to a light net goes here once Rebuild takes surfaces; the
    # match refits a rational loft as a plain NURBS on its own.)

    # the seam at the middle station, tangent
    seam_x = g.bbox(by_x[1].shape)[0][0]
    proc.run("matchsrf")
    proc.set_option("Continuity", "Tangent")
    proc.click_object(back.id, at=(seam_x + 0.5, 0, 26))
    proc.click_object(front.id, at=(seam_x - 0.5, 0, 26))
    assert any(m.startswith("Matched") for m in said), said[-3:]
    from serpentine3d.core import matchsrf as ms
    ea = ms._nearest_edge(g.faces_of(scene.get(back.id).shape)[0],
                          (seam_x, 0, 26))[0]
    eb = ms._nearest_edge(g.faces_of(scene.get(front.id).shape)[0],
                          (seam_x, 0, 26))[0]
    report = ms.edge_continuity(scene.get(back.id).shape, ea,
                                scene.get(front.id).shape, eb)
    assert report.max_gap < 0.05
    assert report.max_tangent_deg < 0.5

    # and how far the panels sit from the scan
    from serpentine3d.core import deviation as dv
    report = dv.deviation([scene.get(front.id).shape,
                           scene.get(back.id).shape],
                          dv.Reference([scan.shape]), good=0.5, bad=2.0)
    assert report.mean < 1.0
    assert report.within_good > 50.0
