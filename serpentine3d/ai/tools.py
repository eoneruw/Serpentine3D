"""Tool definitions the assistant can call, dispatched onto SerpApi.

The same surface the MCP server exposes, expressed as Anthropic
Messages-API tool schemas. `dispatch` runs one call and returns either a
JSON string or an ImageResult (screenshots go back to the model as an
actual image so it can see the viewport).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from ..api import ApiError


@dataclass
class ImageResult:
    data: bytes                     # PNG
    note: str = ""


def _s(**props):
    """Shorthand for an object schema."""
    required = props.pop("_required", [])
    return {"type": "object", "properties": props, "required": required}


_VEC = {"type": "array", "items": {"type": "number"},
        "minItems": 3, "maxItems": 3}
_PTS = {"type": "array", "items": _VEC}
_NAMES = {"type": "array", "items": {"type": "string"}}

TOOLS: list[dict] = [
    {
        "name": "prepare_script",
        "description": (
            "Open Python source as a new editable Script draft without executing it. "
            "Use for scripts the user wants to inspect, edit, or reuse. Run supplies "
            "doc (working copy of the current Document), geo (geometry functions), "
            "selected (selected scene objects). Use doc.get(name_or_id), doc.add(shape, "
            "name=, layer=), doc.remove(name_or_id), doc.run(command, inputs), doc.scene.units. "
            "For example doc.add(geo.make_box((0,0,0),10,20,30), name='Block'). "
            "No live window or GUI api is supplied. User chooses Run, then Keep or Discard."),
        "input_schema": _s(source={"type": "string"}, title={"type": "string"},
                           _required=["source"]),
    },
    {
        "name": "scene_info",
        "description": (
            "Get the current scene: objects (name/kind/layer/bbox), layers, "
            "selection, bounds, and display mode. Call this first when you "
            "need to know what exists or what the user is referring to."),
        "input_schema": _s(),
    },
    {
        "name": "describe_scene",
        "description": (
            "scene_info plus, per object, how heavy it is (control points and "
            "degree of curves and surfaces, triangles of meshes, points of "
            "clouds) and its role (reference, sketch, line, panel) when one "
            "was set, and a warning on any surface heavier than you should "
            "hand over. Use this when surfacing over a scan, to tell the "
            "reference from your own work."),
        "input_schema": _s(),
    },
    {
        "name": "set_role",
        "description": (
            "Tag objects with a role so describe_scene can tell them apart: "
            "'reference' for the scan or the model you fit to, 'sketch' for "
            "picture frames, 'line' for character lines you drew, 'panel' "
            "for surfaces you made. An empty role clears it."),
        "input_schema": _s(names=_NAMES, role={"type": "string"},
                           _required=["names", "role"]),
    },
    {
        "name": "screenshot",
        "description": (
            "Look at the model. Use after building or changing geometry to "
            "visually verify the result before declaring it done. Pass "
            "view (top/front/right/left/back/bottom/isometric/perspective), "
            "display_mode (wireframe/shaded/ghosted/rendered, or zebra, "
            "curvature and draft to judge a surface's quality), "
            "zoom_extents and/or isolate=[names] (show only those) to choose "
            "the look: those render through a camera of your own and leave "
            "the user's viewport exactly as it is. With none of them you get "
            "what the user is looking at. Prefer this over the viewport tool "
            "for looking."),
        "input_schema": _s(width={"type": "integer", "default": 1024},
                           view={"type": "string"},
                           display_mode={"type": "string"},
                           zoom_extents={"type": "boolean"},
                           isolate=_NAMES),
    },
    {
        "name": "create_curve",
        "description": (
            "Create a NURBS curve from 3D points [[x,y,z], ...]. kind: "
            "'interp' (passes through points), 'control' (points are CVs), "
            "'polyline' (straight segments), 'line' (two points)."),
        "input_schema": _s(points=_PTS,
                           kind={"type": "string", "enum": [
                               "interp", "control", "polyline", "line"]},
                           degree={"type": "integer", "default": 3},
                           closed={"type": "boolean", "default": False},
                           name={"type": "string"},
                           _required=["points"]),
    },
    {
        "name": "create_surface",
        "description": (
            "Create a surface/solid from existing curves (by name).\n"
            "operation:\n"
            "  'extrude'  params: direction [x,y,z] (default [0,0,1]), "
            "distance (default 10), cap (bool, default true — closed "
            "profiles become solids)\n"
            "  'revolve'  params: axis_point, axis_dir, angle (deg, 360)\n"
            "  'loft'     curves: 2+ profiles in order; params: ruled\n"
            "  'planar'   flat surface from one closed planar curve\n"
            "  'sweep'    curves: [profile, rail]"),
        "input_schema": _s(operation={"type": "string", "enum": [
                               "extrude", "revolve", "loft", "planar",
                               "sweep"]},
                           curves=_NAMES,
                           params={"type": "object"},
                           name={"type": "string"},
                           _required=["operation", "curves"]),
    },
    {
        "name": "boolean",
        "description": (
            "Boolean between solids: 'union', 'difference' (targets minus "
            "tools) or 'intersection'. Tool objects are consumed."),
        "input_schema": _s(operation={"type": "string", "enum": [
                               "union", "difference", "intersection"]},
                           targets=_NAMES, tools=_NAMES,
                           _required=["operation", "targets", "tools"]),
    },
    {
        "name": "transform",
        "description": (
            "Transform objects (by name). operation/params:\n"
            "  'move'   offset [dx,dy,dz]\n"
            "  'copy'   offset [dx,dy,dz]\n"
            "  'rotate' center, axis (default Z), angle degrees\n"
            "  'scale'  center, factor (uniform) or factors [sx,sy,sz]\n"
            "  'mirror' plane_point, plane_normal, keep_original"),
        "input_schema": _s(operation={"type": "string", "enum": [
                               "move", "copy", "rotate", "scale", "mirror"]},
                           targets=_NAMES, params={"type": "object"},
                           _required=["operation", "targets"]),
    },
    {
        "name": "run_command",
        "description": (
            "Run any Serpentine3D command exactly as if typed on its command "
            "line, supplying interactive inputs in order. Use for anything "
            "the structured tools don't cover — the full command list is in "
            "your instructions.\n"
            "Examples:\n"
            "  command='circle', inputs=['0,0,0', '5']\n"
            "  command='filletedge', inputs=['Box', '', '2']\n"
            "    (selection, '' ends selection, then radius)\n"
            "  command='zoomextents'\n"
            "Selection prompts accept object names, 'all', or '' to finish. "
            "Points are 'x,y,z'. Option prompts accept the option word."),
        "input_schema": _s(command={"type": "string"},
                           inputs={"type": "array",
                                   "items": {"type": "string"}},
                           _required=["command"]),
    },
    {
        "name": "select",
        "description": (
            "Select objects by names, kind (curve/surface/solid) or layer. "
            "mode: 'replace', 'add', or 'clear'."),
        "input_schema": _s(names=_NAMES, kind={"type": "string"},
                           layer={"type": "string"},
                           mode={"type": "string", "default": "replace"}),
    },
    {
        "name": "layers",
        "description": (
            "Manage layers. action: 'list', 'create', 'rename', 'visible', "
            "'current', 'color' ([r,g,b] 0-1), 'assign' (move objects to a "
            "layer), 'delete', 'style' (how a layer draws: style={linetype, "
            "print_width mm (0 = printer default), screen_width px or "
            "'from print', hatch none/lines/cross/solid or a pattern "
            "loaded with the hatchpatterns command, hatch_angle "
            "degrees, hatch_spacing mm on paper, hatch_color "
            "ink/layer/#rrggbb, hatch_background none/layer/#rrggbb "
            "(what a cut shows under its hatch), cut_line_width mm on "
            "paper round a cut "
            "(0 = none), cut_line_color ink/layer/#rrggbb}). "
            "A layer can live under another: pass parent "
            "to 'create', and name a layer by its path ('Walls::Interior') "
            "where two layers share a name."),
        "input_schema": _s(action={"type": "string"},
                           name={"type": "string"},
                           new_name={"type": "string"},
                           color={"type": "array",
                                  "items": {"type": "number"}},
                           visible={"type": "boolean"},
                           objects=_NAMES,
                           parent={"type": "string"},
                           style={"type": "object"},
                           _required=["action"]),
    },
    {
        "name": "measure",
        "description": (
            "Measure geometry. what: 'distance' (points=[[..],[..]]), "
            "'length', 'area', 'volume', 'bbox', 'centroid' (targets); "
            "'control_points' (how heavy each target is); 'continuity' "
            "(targets=[a, b], two surfaces: the gap, the angle and the "
            "curvature mismatch across their shared seam, optionally "
            "points=[near_a, near_b] to say which edges); 'deviation' "
            "(targets against reference=[names]: max and where, mean, "
            "the share within good and beyond bad, in model units; "
            "samples=coarse|normal|fine); 'sections' (targets cut by "
            "planes along axis=x|y|z every spacing, or once through the "
            "middle: the curves as point lists, nothing added to the "
            "scene). Numbers over pictures: judge a surface by these."),
        "input_schema": _s(what={"type": "string"},
                           targets=_NAMES, points=_PTS,
                           reference=_NAMES,
                           good={"type": "number"}, bad={"type": "number"},
                           samples={"type": "string"},
                           signed={"type": "boolean"},
                           axis={"type": "string"},
                           spacing={"type": "number"},
                           _required=["what"]),
    },
    {
        "name": "viewport",
        "description": (
            "Change the user's viewport. view: top/front/right/left/back/"
            "bottom/isometric/perspective. "
            "display_mode: wireframe/shaded/ghosted/rendered. "
            "zoom_extents fits everything in view. This moves the view the "
            "user is working in, so use it only when they ask for a view "
            "change; to look at the model yourself, use screenshot with a "
            "view instead."),
        "input_schema": _s(view={"type": "string"},
                           display_mode={"type": "string"},
                           zoom_extents={"type": "boolean"}),
    },
    {
        "name": "undo",
        "description": "Undo the last operation (redo=true to redo).",
        "input_schema": _s(redo={"type": "boolean", "default": False}),
    },
]


def dispatch(api, name: str, args: dict) -> str | ImageResult:
    """Execute one tool call against a SerpApi. Raises ApiError on failure."""
    args = dict(args or {})
    if name == "prepare_script":
        return _j(api.prepare_script(args["source"], args.get("title", "Assistant.py")))
    if name == "scene_info":
        return _j(api.scene_info())
    if name == "describe_scene":
        return _j(api.describe_scene())
    if name == "set_role":
        return _j(api.set_role(names=args["names"], role=args.get("role", "")))
    if name == "screenshot":
        result = api.screenshot(width=int(args.get("width", 1024)),
                                view=args.get("view") or None,
                                display_mode=args.get("display_mode") or None,
                                zoom_extents=bool(args.get("zoom_extents",
                                                           False)),
                                isolate=args.get("isolate") or None)
        with open(result["path"], "rb") as f:
            data = f.read()
        os.unlink(result["path"])
        return ImageResult(data, f"{result['width']}x{result['height']}")
    if name == "create_curve":
        return _j(api.create_curve(
            points=args["points"], kind=args.get("kind", "interp"),
            degree=int(args.get("degree", 3)),
            closed=bool(args.get("closed", False)),
            name=args.get("name") or None))
    if name == "create_surface":
        return _with_budget(api, lambda: api.create_surface(
            operation=args["operation"], curves=args["curves"],
            params=args.get("params") or {},
            name=args.get("name") or None))
    if name == "boolean":
        return _j(api.boolean(operation=args["operation"],
                              targets=args["targets"],
                              tools=args["tools"]))
    if name == "transform":
        return _j(api.transform(operation=args["operation"],
                                targets=args["targets"],
                                params=args.get("params") or {}))
    if name == "run_command":
        return _with_budget(api, lambda: api.command(
            command=args["command"], inputs=args.get("inputs") or []))
    if name == "select":
        return _j(api.select(names=args.get("names"),
                             kind=args.get("kind") or None,
                             layer=args.get("layer") or None,
                             mode=args.get("mode", "replace")))
    if name == "layers":
        return _j(api.layers(action=args.get("action", "list"),
                             name=args.get("name"),
                             new_name=args.get("new_name"),
                             color=args.get("color"),
                             visible=args.get("visible"),
                             objects=args.get("objects"),
                             parent=args.get("parent"),
                             style=args.get("style")))
    if name == "measure":
        extra = {k: args[k] for k in ("reference", "good", "bad", "samples",
                                      "signed", "axis", "spacing")
                 if k in args}
        return _j(api.measure(what=args["what"],
                              targets=args.get("targets"),
                              points=args.get("points"), **extra))
    if name == "viewport":
        return _j(api.set_viewport(
            view=args.get("view") or None,
            display_mode=args.get("display_mode") or None,
            zoom_extents=bool(args.get("zoom_extents", False))))
    if name == "undo":
        return _j(api.redo() if args.get("redo") else api.undo())
    raise ApiError(f"Unknown tool '{name}'")


def _j(result) -> str:
    return json.dumps(result, indent=1, default=str)


def _with_budget(api, make) -> str:
    """Run a call that can make surfaces, and say in the result when one
    it made is heavier than the assistant should hand over: a warning,
    not a refusal, so the next call can rebuild it."""
    scene = getattr(api, "scene", None)
    over = getattr(api, "over_budget", None)
    if scene is None or over is None:
        return _j(make())
    before = {o.id for o in scene.all()}
    result = make()
    warnings = [why for why in (over(o) for o in scene.all()
                                if o.id not in before) if why]
    if warnings:
        if isinstance(result, dict):
            result = dict(result)
            result["warning"] = " ".join(warnings)
        else:
            result = {"result": result, "warning": " ".join(warnings)}
    return _j(result)


def summarize_call(name: str, args: dict) -> str:
    """One-line human description of a tool call, for the chat panel."""
    args = args or {}
    if name == "prepare_script":
        return "preparing script: " + str(args.get("title", "Assistant.py"))
    if name == "run_command":
        inp = args.get("inputs") or []
        joined = " ".join(str(i) for i in inp if str(i))
        return f"{args.get('command', '?')} {joined}".strip()
    if name == "create_curve":
        return f"curve ({args.get('kind', 'interp')}, " \
               f"{len(args.get('points', []))} pts)"
    if name == "create_surface":
        return f"{args.get('operation', '?')} {', '.join(args.get('curves', []))}"
    if name in ("boolean", "transform"):
        return f"{args.get('operation', '?')} " \
               f"{', '.join(args.get('targets', []))}"
    if name == "screenshot":
        parts = [args.get("view"), args.get("display_mode")]
        parts = [p for p in parts if p]
        return "looking (" + ", ".join(parts) + ")" if parts \
            else "looking at the viewport"
    if name == "scene_info":
        return "reading the scene"
    if name == "describe_scene":
        return "reading the scene, roles and weights"
    if name == "set_role":
        return f"tagging {', '.join(args.get('names', []))} as " \
               f"{args.get('role') or 'nothing'}"
    if name == "measure":
        return f"measuring {args.get('what', '?')} " \
               f"{', '.join(args.get('targets') or [])}".strip()
    if name == "viewport":
        parts = [args.get("view"), args.get("display_mode"),
                 "zoom extents" if args.get("zoom_extents") else None]
        return "view: " + ", ".join(p for p in parts if p)
    return name
