"""A picture frame's opacity can be set, from the Properties panel or by
command.

A sketch traced over is a reference, and a reference you cannot see the
model through is in the way. The picture carried an alpha all along
(the viewport drew with it) but nothing let you change it.
"""

import pytest

from serpentine3d.core.picture import PictureShape


@pytest.fixture
def window(_qapp):
    from serpentine3d.app import MainWindow
    w = MainWindow()
    w.resize(1200, 800)
    yield w
    w.mark_saved()
    w.close()


def _picture():
    return PictureShape({"path": "", "origin": [0, 0, 0], "u": [10, 0, 0],
                         "v": [0, 8, 0], "alpha": 1.0, "image_data": None})


def test_a_picture_keeps_its_opacity_and_gives_a_new_one():
    p = _picture()
    assert p.opacity == 1.0
    q = p.with_opacity(0.4)
    assert q.opacity == pytest.approx(0.4)
    assert p.opacity == 1.0                       # the old one is untouched
    assert q.plane["u"] == [10, 0, 0]
    assert p.with_opacity(7).opacity == 1.0       # clamped
    assert p.with_opacity(-1).opacity == 0.0


def test_the_command_sets_it_and_undo_puts_it_back(env):
    scene, _, _, ctx, proc = env
    said = []
    ctx.echo = said.append
    pic = scene.add(_picture(), name="Sketch")
    assert pic.kind == "picture"
    proc.run("pictureopacity")
    proc.click_object(pic.id)
    proc.finish_selection()
    assert proc.request.default == 100
    proc.provide_text("35")
    assert not proc.busy
    assert scene.get(pic.id).shape.opacity == pytest.approx(0.35)
    assert any("35% opacity" in m for m in said)
    proc.run("undo")
    assert scene.get(pic.id).shape.opacity == 1.0


def test_the_properties_panel_shows_the_row_for_a_picture_only(window):
    from PySide6.QtWidgets import QApplication

    from serpentine3d.core import geometry as g
    w = window
    panel = w.properties
    pic = w.scene.add(_picture(), name="Sketch")
    box = w.scene.add(g.make_box((0, 0, 0), 1, 1, 1), name="Box")
    w.selection.set([pic.id])
    QApplication.processEvents()
    assert panel.form.isRowVisible(panel.picture_opacity)
    assert panel.picture_opacity.value() == 100
    panel.picture_opacity.setValue(40)
    assert w.scene.get(pic.id).shape.opacity == pytest.approx(0.4)
    w.selection.set([box.id])
    QApplication.processEvents()
    assert not panel.form.isRowVisible(panel.picture_opacity)
