"""Second surface/curve wave: patch, blends, projection, helix, text,
unroll."""

from ..core import geometry as g
from .base import (
    NumberReq, OptionReq, PointReq, Scrub, SelectReq, TextReq, TextEditorReq,
    command, has_text_editor,
)
from .typed_measure import pick_radius


@command("patch", aliases=("networksrf",))
def cmd_patch(ctx):
    curves = yield SelectReq("Select boundary curves", kinds=("curve",), edges_as_curves=True,
                             min_count=2)
    srf = g.patch_surface([c.shape for c in curves])
    obj = ctx.scene.add(srf)
    ctx.echo(f"Created {obj.name} through {len(curves)} boundary curves.")


@command("blendcrv", aliases=("blend",))
def cmd_blendcrv(ctx):
    a = yield SelectReq("Select first curve", kinds=("curve",), max_count=1)
    b = yield SelectReq("Select second curve", kinds=("curve",),
                        max_count=1, allow_preselected=False)
    cont = yield OptionReq("Continuity", options=["Tangent", "Position"],
                           default="Tangent")
    blend = g.blend_curves(a[0].shape, b[0].shape,
                           continuity=cont.lower())
    obj = ctx.scene.add(blend)
    ctx.echo(f"Created blend {obj.name} ({cont.lower()}).")


@command("project")
def cmd_project(ctx):
    curves = yield SelectReq("Select curves to project", kinds=("curve",))
    targets = yield SelectReq("Select target surface",
                              kinds=("surface", "solid"), max_count=1,
                              allow_preselected=False)
    direction = tuple(-c for c in ctx.cplane.normal)
    n = 0
    for c in curves:
        try:
            for piece in g.project_curve(c.shape, targets[0].shape,
                                         direction):
                ctx.scene.add(piece, layer_id=c.layer_id)
                n += 1
        except g.GeometryError as exc:
            ctx.echo(f"{c.name}: {exc}")
    ctx.echo(f"Projected {n} curve(s) onto {targets[0].name}.")


@command("pull")
def cmd_pull(ctx):
    curves = yield SelectReq("Select curves to pull", kinds=("curve",))
    targets = yield SelectReq("Select target surface",
                              kinds=("surface", "solid"), max_count=1,
                              allow_preselected=False)
    n = 0
    for c in curves:
        try:
            for piece in g.pull_curve(c.shape, targets[0].shape):
                ctx.scene.add(piece, layer_id=c.layer_id)
                n += 1
        except g.GeometryError as exc:
            ctx.echo(f"{c.name}: {exc}")
    ctx.echo(f"Pulled {n} curve(s) onto {targets[0].name}.")


@command("helix")
def cmd_helix(ctx):
    import math
    DEFAULT_TURNS = 5.0
    center = yield PointReq("Center of helix base")
    cp = ctx.cplane
    # it winds up out of the plane you drew the base circle on
    up = tuple(float(a) for a in cp.normal)
    w0 = cp.from_world(center)[2]

    def _base_to(p):
        # a helix needs a pitch as well, so the first drag shows the circle
        # it will wind around
        r = math.dist(center, p)
        return g.make_circle(center, r, up) if r > 1e-9 else None

    rp = yield from pick_radius(ctx, center, tuple(cp.xdir), _base_to)
    radius = math.dist(center, rp)
    if radius < 1e-9:
        ctx.echo("Zero radius — no helix created.")
        return

    def _helix(pitch, turns):
        if pitch < 1e-9 or turns < 0.01:
            return None
        try:
            return g.make_helix(center, radius, pitch, turns, axis=up)
        except g.GeometryError:
            return None

    pp = yield PointReq("Pitch, the rise per turn (click, or type a number)",
                        number_from=(center, up), axis_lock=(center, up),
                        rubber_from=center,
                        preview_fn=lambda p: _helix(
                            abs(cp.from_world(p)[2] - w0), DEFAULT_TURNS))
    pitch = abs(cp.from_world(pp)[2] - w0)
    if pitch < 1e-9:
        ctx.echo("Zero pitch — no helix created.")
        return

    turns = yield NumberReq("Number of turns", default=DEFAULT_TURNS,
                            minimum=0.01,
                            preview_fn=lambda n: _helix(pitch, float(n)))
    shape = _helix(pitch, turns)
    if shape is None:
        ctx.echo("No helix created.")
        return
    obj = ctx.scene.add(shape)
    ctx.echo(f"Created {obj.name} ({turns:g} turns).")


def place_model_text(ctx):
    """The `text` command in the model: editable lettering, or its letter
    outlines as curves, surfaces or solids."""
    from ..core.text import TextShape, text_curves
    from ..core.text_object import output_shapes
    from . import dragging
    if has_text_editor(ctx) or getattr(ctx, "replay_text_inline", False):
        import numpy as np
        import uuid
        position = yield PointReq("Text position (baseline anchor)")
        if ctx.window is not None and hasattr(ctx.window, "model_text_frame"):
            frame = ctx.window.model_text_frame(position)
        else:
            plane = ctx.cplane
            frame = np.eye(4)
            frame[:3, 0] = plane.xdir
            frame[:3, 1] = plane.ydir
            frame[:3, 2] = plane.normal
            frame[:3, 3] = position

        def lettering(values):
            return g.apply_matrix(TextShape(**values), frame)

        req = TextEditorReq("Text", curve_output=True,
                            units=ctx.scene.units, shape_fn=lettering,
                            anchor=position)
        content = yield req
        values = dict(content)
        output = values.pop("output", "editable")
        grouped = values.pop("group_output", True)
        solid_depth = values.pop("solid_depth", 1.)
        obj = ctx.scene.get(req.target_id) if req.target_id else None
        if obj is None:
            obj = ctx.scene.add(lettering(values), name="Text")
        if output != "editable":
            ctx.scene.remove(obj.id)
            group_id = (uuid.uuid4().hex if grouped
                        and output in ("curves", "surface") else None)
            made = []
            for shape in output_shapes(obj.shape, output, solid_depth):
                curve_obj = ctx.scene.add_from(shape, obj)
                if group_id:
                    curve_obj = ctx.scene.update(
                        curve_obj.id, group_id=group_id)
                made.append(curve_obj)
            ctx.select_result(made)
            ctx.echo(f"Text {output} created.")
        else:
            ctx.select_result([obj])
            ctx.echo("Text placed. Double-click it or edit Content in Properties to change it.")
        return
    content = yield TextReq("Text")
    # Resolved editor answers also arrive during headless session recovery.
    if isinstance(content, dict):
        import numpy as np
        import uuid
        values = dict(content)
        output = values.pop("output", "editable")
        grouped = values.pop("group_output", True)
        solid_depth = values.pop("solid_depth", 1.)
        lettering = TextShape(**values)
        plane = ctx.cplane
        frame = np.eye(4)
        frame[:3, 0] = plane.xdir
        frame[:3, 1] = plane.ydir
        frame[:3, 2] = plane.normal

        def placed(position):
            frame[:3, 3] = position
            return g.apply_matrix(lettering, frame)

        position = yield PointReq("Text position (baseline anchor)",
                                  preview_fn=placed)
        shape = placed(position)
        if output != "editable":
            group_id = (uuid.uuid4().hex if grouped
                        and output in ("curves", "surface") else None)
            for result in output_shapes(shape, output, solid_depth):
                obj = ctx.scene.add(result)
                if group_id:
                    ctx.scene.update(obj.id, group_id=group_id)
            ctx.echo(f"Text {output} created.")
        else:
            ctx.scene.add(shape, name="Text")
            ctx.echo("Text placed. Double-click it or edit Content in Properties to change it.")
        return
    # where before how big: the height is a size in the model, and there is
    # nothing to measure it against until the text has somewhere to sit
    position = yield PointReq("Position (baseline start)")
    up = tuple(ctx.cplane.ydir)
    read = dragging.distance_from(position)

    def _text_to(p):
        h = read(p)
        if h < 1e-6:
            return None
        try:
            return g.make_compound(
                [g.translate(c, position) for c in text_curves(content, h)])
        except (g.GeometryError, ValueError):
            return None

    hp = yield PointReq("Text height (click, or type a number)",
                        number_from=(position, up), rubber_from=position,
                        preview_fn=_text_to)
    height = read(hp)
    if height < 1e-6:
        ctx.echo("Zero height — no text created.")
        return
    curves = text_curves(content, height)
    made = []
    for c in curves:
        made.append(ctx.scene.add(g.translate(c, position)))
    ctx.echo(f"Created {len(made)} text outline curve(s) — extrude or "
             "planarsrf them for solid lettering.")


@command("unrollsrf", aliases=("unroll",))
def cmd_unrollsrf(ctx):
    objs = yield SelectReq("Select surfaces to unroll (planar, cylindrical "
                           "or conical faces)", kinds=("surface", "solid"))
    layer = ctx.scene.layers.find_by_name("Unrolled")
    layer_id = layer.id if layer else ctx.scene.layers.create(
        "Unrolled", (0.55, 0.85, 0.65)).id
    offset_x = 0.0
    total = 0
    for o in objs:
        for face in g.faces_of(o.shape):
            try:
                curves = g.unroll_face(face)
            except g.GeometryError as exc:
                ctx.echo(f"{o.name}: {exc}")
                continue
            import numpy as np
            mins = np.full(3, np.inf)
            maxs = np.full(3, -np.inf)
            for c in curves:
                mn, mx = g.bbox(c)
                mins = np.minimum(mins, mn)
                maxs = np.maximum(maxs, mx)
            shift = (offset_x - mins[0], -mins[1], 0)
            for c in curves:
                ctx.scene.add(g.translate(c, shift), layer_id=layer_id)
                total += 1
            offset_x += (maxs[0] - mins[0]) + max(
                (maxs[0] - mins[0]) * 0.1, 1.0)
    ctx.scene.notify()
    if total:
        ctx.echo(f"Unrolled {total} boundary curve(s) onto layer "
                 "'Unrolled' (laid out along +X from the origin).")


@command("pipe")
def cmd_pipe(ctx):
    rails = yield SelectReq("Select rail curves", kinds=("curve",))

    from . import dragging
    # a pipe radius is measured out from the rail it wraps, not from anywhere
    # else in the scene
    base = dragging.curve_middle(rails[0].shape)
    side = tuple(ctx.cplane.xdir)
    read = dragging.distance_from(base)

    def _preview(p):
        r = read(p)
        if r < 1e-9:
            return None
        try:
            return g.make_compound(
                [g.pipe(o.shape, r, cap=False) for o in rails])
        except g.GeometryError:
            return None

    rp = yield from pick_radius(
        ctx, base, side, _preview,
        radius_prompt="Pipe radius (click, or type a number)",
        diameter_prompt="Pipe diameter (click, or type a number)",
        choices={"Cap": ["Yes", "No"]})
    radius = read(rp)
    if radius < 1e-9:
        ctx.echo("Zero radius — no pipe created.")
        return
    cap = ctx.opt("Cap", "Yes") == "Yes"
    made = []
    for o in rails:
        try:
            made.append(ctx.scene.add(g.pipe(o.shape, radius, cap=cap),
                                      layer_id=o.layer_id))
        except g.GeometryError as exc:
            ctx.echo(f"{o.name}: {exc}")
    ctx.echo(f"Piped {len(made)} curve(s).")


@command("edgesrf", aliases=("srfedges",))
def cmd_edgesrf(ctx):
    curves = yield SelectReq("Select 2, 3 or 4 connected curves",
                             kinds=("curve",), edges_as_curves=True, min_count=2, max_count=4)
    srf = g.edge_surface([c.shape for c in curves])
    obj = ctx.scene.add(srf)
    ctx.echo(f"Created {obj.name} from {len(curves)} edge curves.")


@command("dupborder")
def cmd_dupborder(ctx):
    objs = yield SelectReq("Select surfaces, polysurfaces or hatches",
                           kinds=("surface", "solid", "hatch"))
    made = []
    for o in objs:
        # A hatch is bounded by the region it fills, and knows that
        # boundary already; its compound also holds the pattern's lines,
        # which are not a border and must not come back as one (#45).
        borders = (o.shape.to_curves() if o.kind == "hatch"
                   else g.free_boundaries(o.shape))
        for w in borders:
            made.append(ctx.scene.add(w, layer_id=o.layer_id))
    if made:
        ctx.echo(f"Duplicated {len(made)} border curve(s).")
    else:
        ctx.echo("No naked borders found (solids have none).")


@command("dupedge")
def cmd_dupedge(ctx):
    """Duplicate Ctrl+Shift-picked edges as curves."""
    from .solids_edit import _subobject_edge_map
    picked = _subobject_edge_map(ctx)
    if not picked:
        ctx.echo("Ctrl+Shift-click edges first, then run DupEdge.")
        yield from ()
        return
    made = []
    for obj_id, edges in picked.items():
        obj = ctx.scene.get(obj_id)
        for e in edges:
            made.append(ctx.scene.add(g.copy_shape(e),
                                      layer_id=obj.layer_id))
    ctx.echo(f"Duplicated {len(made)} edge(s) as curves.")
    yield from ()


@command("untrim")
def cmd_untrim(ctx):
    objs = yield SelectReq(
        "Select trimmed surfaces",
        kinds=("surface",),
        choices={"Mode": ["Holes", "All"]})
    holes_only = ctx.opt("Mode", "Holes") == "Holes"
    n = 0
    for o in objs:
        try:
            ctx.scene.replace_shape(o.id,
                                    g.untrim(o.shape, holes_only=holes_only))
            n += 1
        except g.GeometryError as exc:
            ctx.echo(f"{o.name}: {exc}")
    ctx.echo(f"Untrimmed {n} surface(s)"
             + (" (holes removed)." if holes_only else " (all trims)."))


@command("extractisocurve", aliases=("isocurve",))
def cmd_extractisocurve(ctx):
    srfs = yield SelectReq("Select surface", kinds=("surface",), max_count=1)
    o = srfs[0]
    made = 0
    while True:
        p = yield PointReq("Point on surface (Enter to finish)",
                           allow_empty=True,
                           choices={"Direction": ["U", "V", "Both"]})
        if p is None:
            break
        d = ctx.opt("Direction", "U").lower()
        for along in (("u", "v") if d == "both" else (d,)):
            try:
                ctx.scene.add(g.iso_curve(o.shape, p, along),
                              layer_id=o.layer_id)
                made += 1
            except g.GeometryError as exc:
                ctx.echo(str(exc))
    ctx.echo(f"Extracted {made} isocurve(s).")


@command("dupfaceborder")
def cmd_dupfaceborder(ctx):
    """Duplicate the border wires of Ctrl+Shift-picked faces as curves."""
    from ..core import occ
    from OCP.TopExp import TopExp_Explorer
    picked = []
    for (obj_id, kind, idx) in ctx.selection.subobjects:
        if kind != "face":
            continue
        obj = ctx.scene.get(obj_id)
        if obj is None:
            continue
        faces = g.faces_of(obj.shape)
        if 0 <= idx < len(faces):
            picked.append((obj, faces[idx]))
    if not picked:
        ctx.echo("Ctrl+Shift-click faces first, then run DupFaceBorder.")
        yield from ()
        return
    made = 0
    for obj, face in picked:
        exp = TopExp_Explorer(face, occ.WIRE)
        while exp.More():
            ctx.scene.add(g.copy_shape(exp.Current()),
                          layer_id=obj.layer_id)
            made += 1
            exp.Next()
    ctx.echo(f"Duplicated {made} border wire(s) as curves.")
    yield from ()


@command("extractsrf", aliases=("extractsurface", "extractface"))
def cmd_extractsrf(ctx):
    """Pull Ctrl+Shift-picked faces out of the polysurfaces holding them.

    Copy=No is Rhino's default and ours: the usual reason to reach for
    this is to rebuild a face, and leaving the original in place would
    put a duplicate surface exactly where the new one has to go.
    """
    picked: dict = {}
    for (obj_id, kind, idx) in ctx.selection.subobjects:
        if kind != "face":
            continue
        obj = ctx.scene.get(obj_id)
        if obj is None or not (0 <= idx < len(g.faces_of(obj.shape))):
            continue
        picked.setdefault(obj_id, []).append(idx)
    if not picked:
        ctx.echo("Ctrl+Shift-click one or more faces first, "
                 "then run ExtractSrf.")
        yield from ()
        return
    copy = yield OptionReq("Copy the faces", options=["No", "Yes"],
                           default="No")
    made = []
    for obj_id, indices in picked.items():
        obj = ctx.scene.get(obj_id)
        faces = g.faces_of(obj.shape)
        for i in sorted(set(indices)):
            made.append(ctx.scene.add_from(g.copy_shape(faces[i]), obj))
        if copy == "Yes":
            continue
        rest = g.remove_faces(obj.shape, indices)
        if rest is None:
            ctx.scene.remove(obj_id)     # every face taken, nothing behind
        else:
            ctx.scene.replace_shape(obj_id, rest)
    # what you extracted is what you want to work on next
    ctx.select_result(made)
    ctx.echo(f"Extracted {len(made)} surface(s)"
             + (" as copies." if copy == "Yes" else "."))


def _picked_face_edges(ctx, why: list | None = None):
    """[(obj, face_shape, edge_shape, edge_index)] from Ctrl+Shift picks.

    A pick that cannot be used is dropped, and if `why` is given a line
    saying what was wrong with it goes there — an edge of a mesh, a
    face where an edge was wanted — so the command can say why it saw
    fewer edges than were picked.
    """
    out = []
    for (obj_id, kind, idx) in ctx.selection.subobjects:
        obj = ctx.scene.get(obj_id)
        if obj is None:
            continue
        if kind != "edge":
            if why is not None:
                why.append(f"{obj.name}: a {kind} is picked, not an edge")
            continue
        if obj.kind in ("mesh", "pointcloud", "picture"):
            if why is not None:
                why.append(f"{obj.name} is a {obj.kind}, not a surface"
                           + (" — MeshToBrep it first"
                              if obj.kind == "mesh" else ""))
            continue
        edges = g.edges_of(obj.shape)
        faces = g.faces_of(obj.shape)
        if not (0 <= idx < len(edges)) or not faces:
            if why is not None:
                why.append(f"{obj.name}: edge {idx} is not one of its "
                           f"{len(edges)} edges" if faces else
                           f"{obj.name} has no faces to blend from")
            continue
        edge = edges[idx]
        support = next(
            (f for f in faces
             if any(e.IsSame(edge) for e in g.edges_of(f))), faces[0])
        out.append((obj, support, edge, idx))
    return out


@command("extendsrf")
def cmd_extendsrf(ctx):
    """Extend a surface past a Ctrl+Shift-picked boundary edge."""
    picked = _picked_face_edges(ctx)
    if not picked:
        # no edge held: ask for one, the way BlendSrf does
        yield SelectReq("Ctrl+Shift-click the surface edge to extend "
                        "past, then Enter", min_count=0,
                        allow_preselected=False)
        picked = _picked_face_edges(ctx)
    if not picked:
        ctx.echo("ExtendSrf needs a surface edge picked (Ctrl+Shift-click "
                 "one). Nothing extended.")
        return
    obj, _, _, idx = picked[0]

    from . import dragging

    def _extend(d):
        return g.extend_surface(obj.shape, idx, d)

    # only the picked edge knows which way the surface grows, and it cannot
    # say — so extend it a hair and watch which way it went
    side = tuple(ctx.cplane.xdir)
    direction = dragging.grow_direction(obj.shape, _extend, fallback=side)
    base = dragging.edge_point([obj], direction)
    read = dragging.distance_from(base)

    def _preview(p):
        d = read(p)
        if d < 1e-9:
            return None
        try:
            return _extend(d)
        except g.GeometryError:
            return None

    lp = yield PointReq("Extension length (click, or type a number)",
                        axis_lock=(base, direction),
                        number_from=(base, direction),
                        rubber_from=base, preview_fn=_preview)
    length = read(lp)
    if length < 1e-9:
        ctx.echo("Zero length — nothing extended.")
        return
    ctx.scene.replace_shape(obj.id, g.extend_surface(obj.shape, idx, length))
    ctx.echo(f"Extended {obj.name} by {length:g}.")


@command("blendsrf")
def cmd_blendsrf(ctx):
    """Blend surface across the gap between two surface edges.

    Ctrl+Shift-click an edge on each surface first, or run it and pick
    them at the prompt. The blend leaves each surface tangent to it
    and appears at once; then Bulge says how far the sections reach
    before turning for the far edge (1 is the even S-curve, type a
    number to see another), Continuity Position drops the tangency
    for a surface that only meets the edges, and Enter keeps what is
    on screen.
    """
    why: list = []
    picked = _picked_face_edges(ctx, why)
    for line in why:
        ctx.echo(line)
    if len(picked) != 2:
        yield SelectReq("Ctrl+Shift-click one edge on each of the two "
                        "surfaces, then Enter",
                        min_count=0, allow_preselected=False)
        why = []
        picked = _picked_face_edges(ctx, why)
        for line in why:
            ctx.echo(line)
    if len(picked) != 2:
        held = len(ctx.selection.subobjects)
        ctx.echo(f"BlendSrf needs one edge picked on each of two surfaces "
                 f"— {len(picked)} usable of {held} picked. Nothing made.")
        return
    (oa, fa, ea, _), (ob, fb, eb, _) = picked
    bulge = 1.0
    continuity = "Tangent"

    def build(b, cont, sections=g.BLEND_SECTIONS):
        return g.blend_between_edges(
            fa, ea, fb, eb, bulge=b,
            continuity="G0" if cont == "Position" else "G1",
            sections=int(sections))

    try:
        shape = build(bulge, continuity)
        how = ""
    except g.GeometryError:
        # the sections would not loft: the filling-based fallbacks, which
        # take no bulge but still put a surface across the gap
        shape, how = g.blend_surfaces_somehow(fa, ea, fb, eb)
        if how == "G1":
            how = ""
    obj = ctx.scene.add_from(shape, oa)
    ctx.select_result([obj])
    if how:
        ctx.echo(f"Created blend {obj.name} between {oa.name} and "
                 f"{ob.name} — {how}.")
        return

    try:
        yield from _shape_the_blend(ctx, obj, build, bulge, continuity)
    except GeneratorExit:
        # Escape: the blend goes with the command, the way Rhino's does
        ctx.scene.remove(obj.id)
        raise


def _shape_the_blend(ctx, obj, build, bulge, continuity):
    """The bulge prompt: drag the chip, click the other, Enter keeps.

    Bulge is a chip you drag sideways and the blend follows as you go;
    Continuity is a chip a click flips between Tangent and Position.
    A typed number is a bulge too, and Bulge=2 the long way round.
    """
    state = {"bulge": bulge, "continuity": continuity,
             "sections": g.BLEND_SECTIONS}

    def rebuild(name, value):
        want = dict(state)
        if name == "Bulge":
            want["bulge"] = float(value)
        elif name == "Sections":
            want["sections"] = int(float(value))
        else:
            want["continuity"] = value
        # raises GeometryError for set_option to report; the last good
        # blend stays on screen and the state stays with it
        shape = build(want["bulge"], want["continuity"], want["sections"])
        state.update(want)
        ctx.scene.replace_shape(obj.id, shape)

    def ghost(v):
        if isinstance(v, (int, float)) and v > 0:
            try:
                return build(float(v), state["continuity"],
                             state["sections"])
            except g.GeometryError:
                return None
        return None

    while True:
        p = yield PointReq("Blend: drag Bulge or Sections, click "
                           "Continuity, Enter to keep it",
                           allow_empty=True, allow_number=True,
                           choices={"Bulge": Scrub(state["bulge"], 0.05,
                                                   5.0, step=0.01),
                                    "Continuity": ["Tangent", "Position"],
                                    "Sections": Scrub(state["sections"],
                                                      3, 60, step=0.1,
                                                      integer=True)},
                           on_option=rebuild, preview_fn=ghost)
        if p is None or isinstance(p, (tuple, list)):
            break
        if isinstance(p, (int, float)):
            if p <= 0:
                ctx.echo("Bulge must be positive.")
                continue
            try:
                rebuild("Bulge", p)
            except g.GeometryError as exc:
                ctx.echo(f"Bulge {p:g}: {exc}")
    ctx.echo(f"Created blend {obj.name} (bulge {state['bulge']:g}, "
             f"{state['continuity'].lower()}, {state['sections']} "
             "sections).")


@command("mergesrf", aliases=("mergesurfaces",))
def cmd_mergesrf(ctx):
    """Merge two surfaces that share an edge into one, with one net of points.

    Rhino's MergeSrf. Pick two untrimmed surfaces with an edge in common
    — a panel and the blend against it, a surface and an extension sewn
    on in an older build — or one two-face polysurface. Where the two are
    really one surface cut in two they go back together exactly; where
    their edges run alike in space but not in parameter, one surface is
    fitted through both and how far it strays is reported. Smooth=No
    keeps a crease at the seam.
    """
    objs = yield SelectReq("Select two surfaces that share an edge (or a "
                           "two-face polysurface)", min_count=1,
                           max_count=2, kinds=("surface",))
    faces = []
    for o in objs:
        for f in g.faces_of(o.shape):
            faces.append((o, f))
    if len(faces) != 2:
        ctx.echo(f"MergeSrf needs exactly two surfaces — {len(faces)} "
                 "picked. Nothing merged.")
        return
    smooth = yield OptionReq("Smooth across the seam", options=["Yes", "No"],
                             default="Yes")
    (oa, fa), (ob, fb) = faces
    try:
        face, exact, dev = g.merge_surfaces(fa, fb, smooth=(smooth == "Yes"))
    except g.GeometryError as exc:
        ctx.echo(f"MergeSrf: {exc}")
        return
    if ob.id != oa.id:
        ctx.scene.remove(ob.id)
    new = ctx.scene.replace_shape(oa.id, face)
    ctx.select_result([new.id])
    grid = g.surface_control_points(face)[1]
    how = ("exactly" if exact
           else f"fitted, within {dev:.3g} {ctx.scene.units}")
    dense = grid[0] * grid[1] > 80
    ctx.echo(f"Merged into one surface ({how}), {grid[0]}×{grid[1]} "
             "control points." + (" Rebuild it to fewer for a net you "
                                  "can pull on." if dense else ""))

# --- matchsrf / edgecontinuity ---------------------------------------------

_MATCH_CHOICES = {"Continuity": ["Tangent", "Position", "Curvature"],
                  "Preserve": ["Position", "None", "Tangent"],
                  "Refine": ["No", "Yes"]}


def _two_edges(ctx, change_prompt, target_prompt, target_kinds):
    """Two surface edges: the Ctrl+Shift picks held when the command
    started, in the order they were made, or else a click near an edge
    of each surface. Yields the prompts and returns
    [(obj, edge), (obj, edge)] or None when nothing was picked."""
    from ..core import matchsrf as ms
    picked = _picked_face_edges(ctx)
    if len(picked) >= 2:
        (oa, _, ea, _), (ob, _, eb, _) = picked[:2]
        return [(oa, ea), (ob, eb)]
    a = yield SelectReq(change_prompt, kinds=("surface",), max_count=1,
                        want_point=True, allow_preselected=False,
                        choices=_MATCH_CHOICES)
    at = ctx.pick_points.get(a[0].id)
    if at is None:
        ctx.echo("Click near the edge to change, or Ctrl+Shift-click the "
                 "two edges first.")
        return None
    _, ea = ms.side_near(a[0].shape, at)
    b = yield SelectReq(target_prompt, kinds=target_kinds, max_count=1,
                        want_point=True, allow_preselected=False,
                        choices=_MATCH_CHOICES)
    at = ctx.pick_points.get(b[0].id)
    if b[0].kind == "curve":
        eb = g.edges_of(b[0].shape)[0]
    else:
        if at is None:
            ctx.echo("Click near the target edge.")
            return None
        faces = g.faces_of(b[0].shape)
        if len(faces) != 1:
            ctx.echo("The target must be a single surface (explode "
                     "polysurfaces first).")
            return None
        eb, _ = ms._nearest_edge(faces[0], at)
    return [(a[0], ea), (b[0], eb)]


def _seam_words(report, order: int, units: str) -> str:
    words = [f"position within {report.max_gap:.3g} {units}"]
    if order >= 1:
        words.append(f"tangent within {report.max_tangent_deg:.3g}°")
    if order >= 2:
        words.append(f"curvature within {report.max_curvature_pct:.3g}%")
    return ", ".join(words)


@command("matchsrf")
def cmd_matchsrf(ctx):
    """Change a surface so its edge meets another surface's edge.

    Rhino's MatchSrf. Click near the untrimmed edge of the surface to
    change, then near the edge to meet (or Ctrl+Shift-click both edges
    first). Continuity is Position, Tangent or Curvature; Preserve keeps
    the opposite edge where it is (its position, or its tangent too);
    Refine adds control points along the edge until the match holds to
    the file's tolerance. Only the rows of control points nearest the
    edge move, so nothing else about the surface changes.
    """
    from ..core import matchsrf as ms
    picks = yield from _two_edges(
        ctx, "Select the untrimmed surface edge to change",
        "Select the target surface edge", ("surface", "curve"))
    if picks is None:
        return
    (oa, ea), (ob, eb) = picks
    if oa.id == ob.id:
        ctx.echo("A surface cannot be matched to itself.")
        return
    continuity = ctx.opt("Continuity", "Tangent")
    preserve = ctx.opt("Preserve", "Position")
    refine = ctx.opt("Refine", "No") == "Yes"
    try:
        face, report, notes = ms.match_surface(
            oa.shape, ea, ob.shape, eb, continuity=continuity.lower(),
            preserve=preserve.lower(), refine=refine)
    except g.GeometryError as exc:
        ctx.echo(str(exc))
        return
    ctx.scene.replace_shape(oa.id, face)
    order = ms.CONTINUITY[continuity.lower()]
    if notes and notes[0].startswith("The target is a curve"):
        order = 0
    ctx.echo(f"Matched {oa.name} to {ob.name}: "
             f"{_seam_words(report, order, ctx.scene.units)}.")
    for note in notes:
        ctx.echo(note)
    ctx.select_result([ctx.scene.get(oa.id)])


@command("edgecontinuity", aliases=("seam",), mutates=False)
def cmd_edgecontinuity(ctx):
    """Measure how two surface edges meet.

    The gap, the angle between the surfaces and the curvature across the
    seam, at the worst point along it. Click near an edge of each
    surface, or Ctrl+Shift-click both edges first.
    """
    from ..core import matchsrf as ms
    picks = yield from _two_edges(
        ctx, "Select the first surface edge",
        "Select the second surface edge", ("surface",))
    if picks is None:
        return
    (oa, ea), (ob, eb) = picks
    try:
        report = ms.edge_continuity(oa.shape, ea, ob.shape, eb)
    except g.GeometryError as exc:
        ctx.echo(str(exc))
        return
    x, y, z = report.worst
    ctx.echo(f"{oa.name} meets {ob.name}: "
             f"{_seam_words(report, 2, ctx.scene.units)} "
             f"(worst at {x:.4g}, {y:.4g}, {z:.4g}).")


# --- curveonmesh / silhouette ------------------------------------------------

_VIEW_DIRECTIONS = {"Top": (0, 0, -1), "Bottom": (0, 0, 1),
                    "Front": (0, 1, 0), "Back": (0, -1, 0),
                    "Right": (-1, 0, 0), "Left": (1, 0, 0)}


def _view_direction(ctx):
    """The way the user is looking, as a unit vector into the screen:
    the camera's, or down onto the construction plane headless."""
    import numpy as np
    camera = getattr(ctx.viewport, "camera", None)
    if camera is not None:
        d = np.asarray(camera.target, float) - np.asarray(camera.position, float)
        if np.linalg.norm(d) > 1e-12:
            return d / np.linalg.norm(d)
    return -np.asarray(ctx.cplane.normal, float)


def _view_ray(ctx, point):
    """The ray from the viewer through a picked point: origin and unit
    direction. In perspective it leaves the eye; in a parallel view, and
    headless, it runs along the view direction from well behind."""
    import numpy as np
    p = np.asarray(point, float)
    camera = getattr(ctx.viewport, "camera", None)
    if camera is not None and getattr(camera, "projection", "") == "perspective":
        eye = np.asarray(camera.position, float)
        d = p - eye
        if np.linalg.norm(d) > 1e-12:
            return eye, d / np.linalg.norm(d)
    d = _view_direction(ctx)
    return p - d * 1e6, d


def _drop_on(ctx, obj, point):
    """The point under the pick on the mesh or cloud, or None."""
    import numpy as np

    from ..core import meshquery as mq
    origin, direction = _view_ray(ctx, point)
    if obj.kind == "mesh":
        dist, hits = mq.ray_hits(obj.shape, origin, direction)
        return tuple(hits[0]) if len(dist) else None
    (mn, mx) = g.bbox(obj.shape)
    radius = max(float(np.linalg.norm(np.subtract(mx, mn))) * 0.01, 1e-6)
    _, hit = mq.nearest_to_ray(obj.shape.xyz, origin, direction, radius)
    return None if hit is None else tuple(hit)


def _hugged(obj, points, closed: bool, grid):
    """The interpolation through `points` pulled onto the mesh: sampled
    along each span, every sample moved to the nearest point of the mesh,
    and interpolated again."""
    import numpy as np
    curve = g.make_interp_curve(points, closed=closed)
    spans = len(points) if closed else len(points) - 1
    samples = np.array(g.sample_curve(curve, spans * 32 + 1))
    if closed:
        samples = samples[:-1]
    _, near, _ = grid.nearest(samples)
    thin = [tuple(p) for i, p in enumerate(near)
            if i == 0 or np.linalg.norm(p - near[i - 1]) > 1e-9]
    if len(thin) < 2:
        return curve
    return g.make_interp_curve(thin, closed=closed)


@command("curveonmesh", aliases=("interpcrvonmesh", "crvonmesh"))
def cmd_curveonmesh(ctx):
    """Draw a curve on a mesh or a point cloud by clicking on it.

    Rhino's InterpCrvOnSrf, for scans. Each click is dropped onto the
    scan along the line of sight, and the curve is interpolated through
    the dropped points; with `Hug=Yes` (the default, meshes only) it is
    then pulled onto the mesh between the clicks as well, so it follows
    the scan rather than cutting through it. Enter finishes, `Close`
    closes the curve. A click that misses the scan is ignored.
    """
    from ..core import meshquery as mq
    from .curves import _back_at_the_start, _curve_ghost
    picked = yield SelectReq("Select the mesh or point cloud to draw on",
                             kinds=("mesh", "pointcloud"), max_count=1,
                             choices={"Hug": ["Yes", "No"]})
    obj = picked[0]
    pts = []
    while True:
        prompt = ("First point on the scan" if not pts
                  else "Next point on the scan (Enter to finish)")
        p = yield PointReq(
            prompt, rubber_pts=list(pts), allow_empty=len(pts) >= 2,
            extra_options=("Close",) if len(pts) >= 3 else (),
            rubber_band=False, choices={"Hug": ["Yes", "No"]},
            preview_fn=_curve_ghost(g.make_interp_curve, pts))
        if p is None:
            break
        closed = p == "Close" or _back_at_the_start(p, pts)
        if closed:
            break
        dropped = _drop_on(ctx, obj, p)
        if dropped is None:
            ctx.echo("That click missed the scan; click on it.")
            continue
        pts.append(dropped)
    if len(pts) < 2:
        ctx.echo("A curve needs two points on the scan.")
        return
    closed = closed and len(pts) >= 3
    hug = ctx.opt("Hug", "Yes") == "Yes" and obj.kind == "mesh"
    if hug:
        grid = mq.MeshGrid(obj.shape.vertices, obj.shape.triangles)
        curve = _hugged(obj, pts, closed, grid)
    else:
        curve = g.make_interp_curve(pts, closed=closed)
    made = ctx.add(curve)
    ctx.echo(f"Created {'closed ' if closed else ''}{made.name} through "
             f"{len(pts)} points on {obj.name}"
             + (", hugging it" if hug else "") + ".")


@command("silhouette", aliases=("sil",))
def cmd_silhouette(ctx):
    """The outline of surfaces, solids, meshes or point clouds from the
    view you are in, as curves.

    Rhino's Silhouette. `View=Top|Front|Right|...` takes a standard view
    instead of the one on screen. A mesh's outline is the run of edges
    where its faces turn away from you, plus its open borders, fitted as
    curves within the file's tolerance; a surface's comes from the
    hidden-line engine and lies exactly on it.
    """
    import numpy as np

    from ..core import meshquery as mq
    objs = yield SelectReq("Select objects for the silhouette",
                           kinds=("surface", "solid", "mesh"),
                           choices={"View": ["Current"] + list(_VIEW_DIRECTIONS)})
    view = ctx.opt("View", "Current")
    direction = (np.asarray(_VIEW_DIRECTIONS[view], float)
                 if view in _VIEW_DIRECTIONS else _view_direction(ctx))
    made = []
    for o in objs:
        try:
            if o.kind == "mesh":
                for pts, closed in mq.mesh_silhouette(o.shape, direction):
                    made.append(mq.fit_polyline(pts, closed))
            else:
                made.extend(mq.brep_silhouette(o.shape, direction))
        except g.GeometryError as exc:
            ctx.echo(f"{o.name}: {exc}")
    if not made:
        ctx.echo("No outline from this direction.")
        return
    objs_made = [ctx.add(c) for c in made]
    ctx.select_result(objs_made)
    ctx.echo(f"Created {len(made)} silhouette curve(s) from the "
             f"{view.lower() if view != 'Current' else 'current'} view.")


# --- drape ------------------------------------------------------------------

_DRAPE_CHOICES = {"Direction": ["View", "CPlane", "Z"],
                  "PointsU": ["12"], "PointsV": ["12"],
                  "Spacing": ["Auto", "Tight"]}


def _drape_frame(ctx):
    """The drop direction and the two axes across it that the rectangle
    is measured along, from the chips."""
    import numpy as np
    which = ctx.opt("Direction", "View")
    if which == "Z":
        return (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]))
    camera = getattr(ctx.viewport, "camera", None)
    if which == "View" and camera is not None:
        right, up = camera.right_up()
        return _view_direction(ctx), np.asarray(right, float), np.asarray(up, float)
    cp = ctx.cplane
    return (-np.asarray(cp.normal, float), np.asarray(cp.xdir, float),
            np.asarray(cp.ydir, float))


def _drape_reference(obj):
    """The scan as something rays can land on: a mesh or a cloud, with a
    surface or solid meshed finely first."""
    if obj.kind in ("mesh", "pointcloud"):
        return obj.shape
    import math

    from ..core.mesh import MeshShape
    from ..core.tessellate import tessellate
    (mn, mx) = g.bbox(obj.shape)
    dm = tessellate(obj.shape, deflection=max(1e-3, math.dist(mn, mx) * 1e-4))
    return MeshShape(dm.vertices.astype(float), dm.triangles)


def _drape_origins(corner_a, corner_b, direction, x, y, su: int, sv: int):
    """A su × sv grid of ray starts across the rectangle the two corners
    span in the (x, y) frame, standing well back along the direction."""
    import numpy as np
    a = np.asarray(corner_a, float)
    b = np.asarray(corner_b, float)
    ua, va = float(a @ x), float(a @ y)
    ub, vb = float(b @ x), float(b @ y)
    base = a - (a @ x) * x - (a @ y) * y            # the frame's origin part
    us = np.linspace(ua, ub, su)
    vs = np.linspace(va, vb, sv)
    U, V = np.meshgrid(us, vs, indexing="ij")
    pts = base[None] + U.reshape(-1, 1) * x[None] + V.reshape(-1, 1) * y[None]
    reach = max(abs(ub - ua), abs(vb - va), 1.0) * 1000.0
    return pts - direction[None] * reach


@command("drape")
def cmd_drape(ctx):
    """Lay a light surface over a region of a scan.

    Rhino's Drape. Pick the scan (a mesh or a point cloud; a surface or
    solid is meshed first), then drag a rectangle across it in the view.
    A grid of rays is dropped through the rectangle along the view
    (`Direction=View|CPlane|Z`), and the hits are fitted with a degree-3
    surface of `PointsU` × `PointsV` control points: light enough to pull
    on, and the command line says how far it strays from the scan.
    `Spacing=Tight` drops four times as many rays before the fit. A ray
    that misses is filled in from its neighbours.
    """
    import numpy as np

    from ..core import drape as dr
    from .base import frame_sides
    picked = yield SelectReq("Select the mesh or point cloud to drape over",
                             kinds=("mesh", "pointcloud", "surface", "solid"),
                             max_count=1, choices=_DRAPE_CHOICES)
    obj = picked[0]
    reference = _drape_reference(obj)
    c1 = yield PointReq("First corner of the drape", choices=_DRAPE_CHOICES)

    def counts():
        nu = max(int(ctx.opt("PointsU", "12")), 4)
        nv = max(int(ctx.opt("PointsV", "12")), 4)
        return nu, nv

    def build(c2, fine: bool):
        direction, x, y = _drape_frame(ctx)
        nu, nv = counts()
        per = (8 if ctx.opt("Spacing", "Auto") == "Tight" else 4) if fine else 2
        su, sv = nu * per, nv * per
        origins = _drape_origins(c1, c2, direction, x, y, su, sv)
        (mn, mx) = g.bbox(obj.shape)
        radius = max(abs(float((np.asarray(c2) - c1) @ x)) / su,
                     abs(float((np.asarray(c2) - c1) @ y)) / sv,
                     np.linalg.norm(np.subtract(mx, mn)) * 1e-4)
        hits = dr.drape_rays(reference, origins, direction, radius)
        missed = int((~np.isfinite(hits).all(1)).sum())
        face, err = dr.fit_grid(hits.reshape(su, sv, 3), nu, nv)
        return face, err, missed, su * sv

    def _preview(p):
        if not isinstance(p, (tuple, list)):
            return None
        try:
            return build(p, fine=False)[0]
        except g.GeometryError:
            return None

    c2 = yield PointReq("Opposite corner of the drape", rubber_from=c1,
                        rubber_sides=frame_sides(c1, ctx.cplane),
                        choices=_DRAPE_CHOICES, preview_fn=_preview)
    try:
        face, err, missed, rays = build(c2, fine=True)
    except g.GeometryError as exc:
        ctx.echo(str(exc))
        return
    nu, nv = counts()
    made = ctx.add(face, name="Drape")
    ctx.select_result([made])
    words = (f" ({missed} of {rays} rays missed and were filled in from "
             "their neighbours)" if missed else "")
    ctx.echo(f"Draped {made.name}, {nu}×{nv} points, over {obj.name} within "
             f"{ctx.scene.format_length(err)}{words}.")
