# Scan-to-surface: the plan

The goal: hand Serpentine3D a scanned vehicle (mesh or point cloud) and a
few design sketches, let a model (Claude or another LLM, through the
in-app assistant or MCP) surface new panels — hood, nose, quarter panels —
as close as it can get, then finish by hand. The model's output is a
*good blank*: right proportions, the character lines where the sketch
puts them, a handful of light, clean patches that a person can pull on.

Everything below is one feature per branch, one future PR each, in the
order listed. Each lands with tests, a changelog bullet under Unreleased,
a `docs/reference/commands.md` entry (generated), and a note for Eddie to
read before anything goes upstream.

## Principles

- Geometry lives in `serpentine3d/core` (numpy + OCP), never in Qt code.
  Commands are generators using `SelectReq` / `PointReq` / `OptionReq` /
  `IntReq` / `NumberReq`, as every other command is.
- No new hard dependencies. Mesh queries are numpy only (no scipy, no
  trimesh). Anything heavier goes behind an optional extra.
- Every command reports numbers in the command line in model units,
  because the model reads the echo and so does the user.
- Surfaces the model makes stay light: degree 3, and the MCP layer
  refuses to hand over a surface past a point budget without saying why.
- Nothing here touches the scan. The reference is read, sectioned,
  measured; never edited.
- Rhino's names and prompts where Rhino has the command, so aliases and
  habits carry over.

## The loop the model runs

1. **Look**: `scene_info` + `screenshot` (zebra / curvature modes now
   allowed) + `meshsection` curves to read the scan's shape in numbers.
2. **Draw**: character lines as `interpcrv` in a view, dropped onto the
   scan with `curveonmesh` (new) or `project` / `pull` (existing).
3. **Skin**: `networksrf`, `sweep2`, `blendsrf`, `loft` (existing), kept
   light with `rebuild` (existing, U/V counts and deviation already
   reported).
4. **Join**: `matchsrf` (new) for G1/G2 across seams.
5. **Judge**: `pointdeviation` (new) against the scan, `edgecontinuity`
   (new) across seams, `screenshot` in zebra.
6. **Nudge**: `softmove` (new) on control points with falloff, then back
   to 5.

Steps 3 and 6 are the hand-finishing steps too, which is why the order of
building starts with the surfacing tools and not the AI tools.

## Build order

| # | Branch | Command(s) | Why this position |
|---|---|---|---|
| 1 | `feat/matchsrf` | `matchsrf`, `edgecontinuity` | Fixes seam quality for every workflow, human or AI. The one thing you cannot do today. |
| 2 | `feat/meshsection` | `contour` and `section` take meshes and clouds | The model's eyes: the scan as curves with numbers. Also what a person traces over. (Built as Rhino's own commands widened, not a new `meshsection`.) |
| 3 | `feat/pointdeviation` | `pointdeviation` | The model's ruler: surface vs scan in mm, coloured. |
| 4 | `feat/curveonmesh` | `curveonmesh`, `silhouette` | Character lines land on the reference in one call. |
| 5 | `feat/softmove` | `softmove` | Edit a surface without re-lofting. |
| 6 | `feat/drape` | `drape` | The lazy path: fit a light surface to a region of the scan. |
| 7 | `feat/studio-tools` (on top of 1–6 and `feat/ai-screenshot-leaves-the-view-alone`) | MCP: `screenshot` modes, `measure` extensions, `compare_to_reference`, `describe_scene` | Expose 1–6 to the model with budgets and numbers. |

Branches 2 and 3 share mesh query helpers (`core/meshquery.py`); branch 2
creates the module, 3 and 4 and 6 extend it.

---

## 1. `matchsrf` and `edgecontinuity` (done)

### `matchsrf`

Rhino's MatchSrf. Change one surface so its edge meets another surface's
edge with position, tangent or curvature continuity.

**Prompts**

1. `Select the untrimmed surface edge to change` — an edge pick on a
   surface (the picked-edges machinery from `feat/picked-edges-count-as-curves`).
   The edge must be a natural (untrimmed) boundary of a single face; a
   trimmed edge is refused with `That edge is trimmed; MatchSrf needs a
   natural surface edge. Use Untrim or ShrinkTrimmedSrf first.`
2. `Select the target surface edge` — an edge of another surface (or a
   curve: then only Position is possible and the command says so).
3. Options (chips, sticky for the session): `Continuity=Position|Tangent|Curvature`
   (default Tangent), `Preserve=None|Position|Tangent` (the opposite edge
   of the changed surface: keep it put, default Position),
   `Refine=No|Yes` (add knots along the edge until the match holds to
   tolerance, default No). *Later, not in the first cut:* `Average=No|Yes`
   (change both surfaces half-way) and `Isocurve=Auto|Match`.

**Behaviour**

- Both surfaces are converted to clamped B-spline surfaces (existing
  `_to_bspline_surface` path used by `rebuild_surface`).
- The changed surface's pole rows nearest the edge are rewritten:
  row 0 so the edge curve interpolates the target edge at the Greville
  abscissae (Position); row 1 so the cross-boundary derivative matches
  the target's cross-boundary derivative, sign-corrected (Tangent);
  row 2 so the second cross derivative matches (Curvature). Rows are
  solved as 1-D B-spline interpolation problems along the edge with the
  surface's own knot vector, so nothing else moves.
- With fewer than `continuity + 1 + preserve rows` poles across, the
  surface is first elevated in point count (same `rebuild_surface`
  machinery) and the echo says so.
- `Refine=Yes` inserts knots mid-span along the edge until the measured
  continuity (see `edgecontinuity`) is within `scene.tolerance` for
  position and 0.5° for tangent, up to 64 poles.
- The result replaces the changed surface in place (`replace_shape`),
  keeps layer, colour, name, user text. Undo is one step.
- Echo: `Matched Hood to Cowl: position within 0.004 mm, tangent within
  0.12°, curvature within 3%.`

**Core API** (`core/geometry.py`)

```python
def match_surface(shape, edge, target_shape, target_edge, *,
                  continuity="tangent", preserve="position",
                  average=False, refine=False, tolerance=1e-3,
                  match_isocurves=False) -> TopoDS_Face | tuple[TopoDS_Face, TopoDS_Face]
def edge_continuity(shape_a, edge_a, shape_b, edge_b, samples=33) -> ContinuityReport
    # ContinuityReport: max_gap, max_tangent_deg, max_curvature_pct, per-sample arrays
```

**Tests** (`tests/test_matchsrf.py`)

- Two planar patches offset 1 mm: Position match closes the gap to < 1e-6.
- Two cylindrical patches meeting at an angle: Tangent match → tangent
  error < 0.01°, far edge unchanged to 1e-9 with Preserve=Position.
- Curvature match of a flat patch to a sphere patch: curvature error < 1%.
- Trimmed edge refused with the exact message.
- Average=Yes moves both; the seam is at the midpoint.
- The command through `CommandProcessor` with picked edges (same harness
  as the blendsrf tests).

### `edgecontinuity`

Reads the seam between two surface edges and reports it. Same two edge
picks as `matchsrf`, no options. Echo as above plus the worst location
marked with a temporary point on layer `Analysis` (removed on next run).
`mutates=False`. This is also what the MCP `measure` tool calls.

---

## 2. `contour` and `section` on meshes and clouds (done)

Built as the existing Rhino-named commands accepting meshes and point
clouds, rather than a new `meshsection`: the prompts below are what
`contour` already asked, plus `Output=Curve|Polyline`. The core lives
in `core/meshquery.py` as planned.

**Prompts**

1. `Select meshes or point clouds to section` (`kinds=("mesh","pointcloud")`).
2. `Base point of the first plane`.
3. `Direction of the stack` (point; rubber line from the base).
   Options: `Axis=X|Y|Z` chips skip the two picks and use world axes.
4. `Spacing` (NumberReq, default 50 in mm-equivalent of the scene units,
   sticky), `Range=All|Count` with `Count` asking for an integer.
5. Options: `Output=Polyline|Curve` (default Curve: degree-3 fit through
   the section points, tolerance = `Tolerance` option, default 0.5 mm
   equivalent), `Join=Yes|No` (chain segments into closed loops where the
   mesh is closed).

**Behaviour**

- For a mesh: signed distance of every vertex to the plane; each
  triangle crossing it yields one segment (numpy, vectorised across all
  triangles, all planes in one pass per plane). Segments are chained by
  shared end points into polylines; loops close when ends meet within
  tolerance.
- For a point cloud: points within `Tolerance` of the plane, projected
  onto it, ordered by angle around the slab's centroid (closed) or along
  the principal axis (open), then fitted.
- `Output=Curve`: each polyline is fitted with `GeomAPI_PointsToBSpline`
  at degree 3 with the tolerance, then `rebuild_curve` to the fewest
  points within tolerance (binary search 4..64). Echo reports the
  average point count.
- Curves land on layer `Sections` (existing convention from `section`)
  named `Section X=120` etc. Selection ends on the new curves.
- Nothing is read from the GPU; a 2 M-triangle scan sections in under a
  second per plane in numpy.

**Core API** (`core/meshquery.py`, new)

```python
def plane_sections(mesh, origin, normal, offsets: Sequence[float], tol) -> list[list[np.ndarray]]
def cloud_sections(cloud, origin, normal, offsets, slab) -> list[list[np.ndarray]]
def chain_segments(segments, tol) -> list[np.ndarray]           # polylines
def fit_polyline(points, degree=3, tol=0.5, closed=False) -> TopoDS_Edge
```

**Tests** (`tests/test_meshsection.py`): a unit sphere mesh sectioned at
Z = 0 gives one closed loop of radius 1 ± tol; a box gives rectangles;
a 20×20 cloud of a cylinder gives circles; the command through the
processor with `Axis=Z`, `Spacing=0.25`, `Count=3` makes three curves on
`Sections`; the fit never exceeds the stated tolerance.

---

## 3. `pointdeviation` (done)

Built as planned, with one change: the samples are left as a point
cloud coloured by distance on the Analysis layer (as Rhino shows them)
rather than painting the test surface, so it works in every display
mode and needs no shader work. `Ignore` is fixed at ten times `Bad`.

Rhino's PointDeviation: how far a surface (or curve, or point set) sits
from a reference mesh / cloud / surface, as numbers and as colour.

**Prompts**

1. `Select the objects to test` (curves, surfaces, solids, points).
2. `Select the reference` (mesh, point cloud, surface, solid; one or many).
3. Options: `Samples=Fine|Normal|Coarse` (grid density on the test
   surface: 64×64, 32×32, 16×16 per face), `Good=` and `Bad=` thresholds
   (NumberReq, sticky, defaults 0.5 and 2.0 mm-equivalent), `Signed=Yes|No`
   (positive outside the reference's normal, default Yes),
   `Colour=Yes|No` (paint the test surface by deviation, default Yes).

**Behaviour**

- Sample points on each test face (uniform in UV, trimmed by the face).
- Distance to the reference: for a mesh, exact point-to-triangle via a
  uniform grid over the triangle bounding boxes (numpy; no scipy); for a
  cloud, nearest point via the same grid; for a surface/solid,
  `BRepExtrema_DistShapeShape` per sample batch.
- Echo: `Hood vs Scan: max 3.4 mm at (412, −118, 905), mean 0.6 mm,
  93% within 0.5 mm, 2% beyond 2.0 mm.` The worst point is marked on
  layer `Analysis`.
- `Colour=Yes` paints the surface through the existing analysis display
  path (as `curvatureanalysis` does), green ≤ Good, blue between, red ≥
  Bad, until the next `pointdeviation` run or `pointdeviation` with
  `Clear`. Analysis colours never save with the file.
- `mutates=False`: the test objects are untouched.

**Core API** (`core/meshquery.py`)

```python
class MeshGrid:          # built once per reference, cached on the object id
    def __init__(self, vertices, triangles, cell=None)
    def nearest(self, points) -> tuple[np.ndarray, np.ndarray]   # distances, closest points
    def signed(self, points) -> np.ndarray
def surface_samples(face, n_u, n_v) -> tuple[np.ndarray, np.ndarray]   # points, uv
def deviation(test_shape, reference, samples="normal", signed=True) -> DeviationReport
```

**Tests**: a plane 1 unit above a flat mesh reports max = mean = 1;
a sphere mesh vs the exact sphere face reports < mesh chord error;
signed sign flips with the plane side; the command's echo has the four
numbers; the colouring sets the viewport's analysis buffer and `Clear`
removes it.

---

## 4. `curveonmesh` and `silhouette` (done)

### `curveonmesh` (alias `interpcrvonmesh`)

Rhino's InterpCrvOnSrf, for meshes and point clouds. Draw a curve by
clicking on the scan; each pick is dropped onto the reference along the
view direction, and the curve is a degree-3 interpolation through the
dropped points, re-dropped at 32 samples so it hugs the surface.

**Prompts**: `Select the mesh or point cloud to draw on`, then
`Point on the mesh` repeated (Enter finishes, Backspace drops the last,
`Close` option, `Undo` option), with the rubber-band preview drawn on
the mesh. Ctrl-click works as elsewhere.

**Behaviour**: ray–triangle in numpy for the view ray (`MeshGrid.raycast`),
nearest cloud point within a screen-space radius for clouds. The final
curve is `interpolate_curve` through the dropped points; `Hug=Yes` (default)
re-projects 32 samples per span along the mesh normal and re-fits.

### `silhouette`

Rhino's Silhouette for meshes and surfaces: the outline from the current
view (or `View=Top|Front|Right|...` chips) as curves on layer `Sections`.
For a mesh: edges whose two faces' normals face opposite ways against the
view direction, chained and fitted as in `meshsection`. For surfaces:
`HLRBRep` outline edges (OCP has it). This is what a person traces to
check the sketch against the car's stance.

**Tests**: ray drop onto a box hits the near face; a curve drawn on a
sphere mesh stays within chord error of the sphere; silhouette of a
sphere mesh from +Z is one closed loop of radius 1 ± tol; `View=` chips.

---

## 5. `softmove` (done)

Built as planned; the falloff radius is asked as a number first (sticky
for the session) rather than as a chip, because a chip can only hold a
whole number.

Rhino's SoftMove / MoveUVN combined: drag control points with a falloff
so neighbours follow. Works on surfaces and curves.

**Prompts**

1. `Select control points to move` (points-on must be on; the existing
   control-point pick path from `feat/control-point-drag-snaps`).
2. Options: `Falloff=` radius (NumberReq, sticky, default 10% of the
   object's bbox diagonal), `Shape=Smooth|Linear|Dome` (default Smooth:
   a cosine bell), `Along=Free|Normal|U|V` (Normal moves along the
   surface normal at each point, default Free).
3. `Point to move from` / `Point to move to`, with a live preview, or a
   typed distance when `Along=Normal` (`Distance` NumberReq).

**Behaviour**: for every control point of the picked objects, weight =
falloff(distance in 3-D from the nearest picked point); it moves by
weight × the drag vector (or weight × distance × normal). Points past
the radius stay. One undo step. Echo: `Moved 4 points, 23 followed within
120 mm.`

**Core API**: `soft_move_control_points(shape, indices, delta, radius,
shape="smooth", along="free")`.

**Tests**: a flat 6×6 surface, centre point pulled up 10: the centre rises
10, the corners 0, the midpoints by the bell value; `Along=Normal` on a
sphere patch moves radially; curves too; undo restores.

---

## 6. `drape` (done)

Rhino's Drape: lay a light surface over a region of the scan.

**Prompts**: `Select the mesh or point cloud to drape over` (or none: the
whole scene), `First corner of the drape` / `Second corner` in the
current view (the view direction is the drop direction; `Direction=View|Z|CPlane`
chips), `Points in U` / `Points in V` (IntReq, default 12 × 12, sticky),
`Spacing=Auto|Tight` (Tight samples 4× denser before the fit).

**Behaviour**: a grid of rays through the rectangle drops onto the
reference (`MeshGrid.raycast`); misses are filled from neighbours;
`GeomAPI_PointsToBSplineSurface` fits the grid at degree 3; the result is
`rebuild_surface`'d to the asked counts and the echo reports the
deviation from the samples the way `rebuild` does. Lands as a surface on
the current layer named `Drape`.

**Tests**: draping a 12×12 over a sphere mesh gives a surface within
chord error at the centre, the right size, the right counts, degree 3;
a region with no hits is refused with a message.

---

## 7. Studio tools (MCP / in-app assistant) (done)

Changes to `serpentine3d/ai/tools.py` and the handlers behind them.

- `screenshot`: `display_mode` accepts `zebra`, `curvature`, `draft`,
  `pbr`, `raytraced`; `isolate: [names]` hides everything else for the
  shot; returns the image plus a one-line caption with the view and mode.
- `measure`: new `what` values `deviation` (targets, reference, samples →
  the `DeviationReport` numbers), `continuity` (two surfaces, edges by
  index or nearest to a point), `control_points` (counts and degree per
  surface), `sections` (targets, axis, spacing → curves as point lists,
  without adding them to the scene).
- `describe_scene`: `scene_info` plus, per object: kind, bbox, point
  counts for surfaces, triangle count for meshes, the layer, and the
  `role` user-text key if set (`reference`, `sketch`, `line`, `panel`),
  so the model can tell the scan from its own work.
- `set_role` (or `layers` extension): tag objects with `role` user text;
  `meshsection`, `curveonmesh`, `pointdeviation` default their reference
  pick to objects tagged `reference` when called from the assistant.
- Budgets: `create_surface` and `run_command` that end with a surface
  over 12 × 12 points, or degree over 3, return the result with a
  warning line (`Hood is 23×11 points; rebuild it to ≤ 12×12 before
  handing over`), not a refusal, so the model can fix it in one more
  call.
- The system prompt for the in-app assistant gains a short "surfacing
  loop" paragraph (look → draw lines → skin → match → judge → nudge) and
  the rule that the scan is never edited.

**Tests** (`tests/test_ai_tools.py` additions): each new `what`
through the tool dispatcher on a small scene; `screenshot` in zebra
renders offscreen; the budget warning fires at 13×12 and not at 12×12;
`describe_scene` carries roles.

---

## Acceptance for the whole plan

A scripted run (`tests/test_scan_to_surface_loop.py`, marked slow) builds
a fake "scan" (a lofted car-ish mesh from a few sections), then does, by
command, what the model would do: `meshsection` at three X stations →
`interpcrv` through their quadrants → `networksrf` → `rebuild` to 8×8 →
`matchsrf` to a neighbouring patch at Tangent → `pointdeviation` against
the scan. It passes when the deviation's mean is under 1 mm-equivalent,
the seam's tangent error under 0.5°, and the surface has ≤ 64 points.

That test is the contract: when it passes, the manual half of the
workflow works end to end and the model has everything it needs to do
the first half.
