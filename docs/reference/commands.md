# Command reference

Every command is typed on the command line (Tab completes,
F1 opens this list inside the app). Aliases in parentheses.
Commands that need a file open a filtered chooser by default. Append
`--headless` to keep the typed path prompt for scripts and automation.

## Booleans

| Command | Does |
|---|---|
| `booleandifference` (`difference`, `bd`) | Booleandifference |
| `booleanintersection` (`intersection`, `bi`) | Booleanintersection |
| `booleanunion` (`union`, `bu`) | Booleanunion |
| `curveboolean` (`curvebool`) | Closed curves around the regions of overlapping planar curves. |

## Camera

| Command | Does |
|---|---|
| `camera` (`cam`) | Camera |

## Capture

| Command | Does |
|---|---|
| `turntable` | Orbit the camera once around the work and write a video clip; orbits the selection if there is one, at the pane's own elevation. |
| `turntableui` | Record a portrait turntable of the current shot and application UI. |

## Curves

| Command | Does |
|---|---|
| `arc` (`a`) | Arc through three points; or Center and a sweep, or StartEnd. |
| `circle` (`c`, `ci`) | Circle from center and radius; or 2Point across, or 3Point through. |
| `closecrv` (`cc`, `closecurve`) | Close open curves with a straight segment between their ends. |
| `curve` (`cv`) | NURBS curve by control points, as Rhino's Curve does. |
| `divide` | Divide |
| `ellipse` (`el`) | Ellipse from center and two radii; Diameter takes an axis whole. |
| `interpcrv` (`interpcurve`) | NURBS curve through picked points; Close joins it back smoothly. |
| `line` (`l`) | Straight line; BothSides grows it evenly out of its middle. |
| `point` (`pt`) | Point |
| `polygon` (`pg`) | Regular closed N-sided polygon; Inscribed, Circumscribed, Edge, or Star. |
| `polyline` (`pl`, `pline`) | Polyline |
| `rectangle` (`rect`, `rec`) | Rectangle corner to corner; or Center out, 3Point to lean it, and Rounded for filleted corners. |
| `tweencurves` (`tween`) | Tweencurves |

## Deformation

| Command | Does |
|---|---|
| `bend` | Bend |
| `curvaturegraph` (`combs`) | Toggle curvature combs on selected curves. |
| `draftanalysis` (`draft`) | Colour faces by draft angle relative to the pull direction (+Z): green = enough draft, blue = vertical-side risk, red = undercut. |
| `extend` | Extend |
| `flow` (`flowalongcrv`) | Flow |
| `matchcrv` (`match`) | Matchcrv |
| `taper` | Taper |
| `twist` | Twist |

## Display & views

| Command | Does |
|---|---|
| `1view` (`oneview`, `singleview`) | 1view |
| `4view` (`fourview`, `quadview`) | Split the model area into Top / Front / Right / Perspective. |
| `ai` (`assistant`) | Open the AI assistant panel — model by describing what you want. |
| `angle` | Angle at a vertex point between two directions. |
| `area` | Area |
| `back` | Back |
| `bottom` | Bottom |
| `clippingplane` (`clip`) | Place a rectangular clipping plane parallel to the CPlane through the first corner. |
| `cplane` | Reposition the construction plane (drawing plane + grid). |
| `curvature` | Curvature |
| `curvatureanalysis` (`curvmap`) | Curvatureanalysis |
| `disableclippinginview` (`dcv`) | Switch clipping planes off in the view you are in (the pane, or the detail you are inside) and leave them cutting every other view. |
| `disableclippingplane` (`dcc`) | Pause clipping planes (they stay in the scene, the cut stops). |
| `distance` (`dist`) | Distance |
| `enableclippinginview` (`ecv`) | Switch clipping planes back on in the view you are in (the pane, or the detail you are inside). |
| `enableclippingplane` (`ecc`) | Re-enable paused clipping planes. |
| `environment` (`env`, `skybox`) | The environment the PBR mode lights and reflects: Studio, Well-lit studio, Sunny day, Sunset, Overcast, Warehouse, or an equirectangular image of your own. |
| `floatviewport` (`floatvp`) | Open a floating viewport window (drag it to another monitor). |
| `front` | Front |
| `ghosted` (`gh`) | Ghosted |
| `grid` | Grid |
| `gridsnap` | Gridsnap |
| `gumball` | Gumball |
| `gumballalignment` | Choose what the gumball's axes follow: the CPlane, the object, the world or the view. |
| `isocurves` (`showisocurves`) | Show or hide the wires across surfaces in this viewport. |
| `isometric` (`iso`) | Isometric, from the corner the pane was last given; a word after it picks the corner (`isometric backleft`, `iso fl`) without asking. |
| `left` | Left |
| `length` (`len`) | Length |
| `maxviewport` (`max`, `maximizeviewport`) | Give the pane you are in the whole window; again puts it back. |
| `namedview` (`nv`) | Namedview |
| `newviewport` (`newvp`, `splitview`) | Open an extra live viewport in a dockable panel — drag its title bar to rearrange or tear it off to float; a pane's own title menu picks what it shows, so a paper sheet can sit beside the model. |
| `ortho` | Toggle ortho: picked points lock to CPlane axes from the last point (hold Shift for the momentary opposite). |
| `osnap` | Toggle one object-snap type (or All = the master switch) — scriptable, e.g. |
| `pbr` (`pbrrender`, `advancedrender`) | Physically based display: materials lit by an environment, with reflections. |
| `perspective` (`persp`) | Perspective |
| `pictureopacity` (`opacity`) | Set how solid picture frames draw, 0 clear to 100 opaque; the Properties panel has the same. |
| `pictureframe` (`picture`) | Choose and place an embedded reference image for tracing. |
| `pointsoff` (`pf`) | Pointsoff |
| `pointson` (`po`) | Show control points for selected curves and surfaces (F10). |
| `printcheck` (`printinfo`) | Check selected objects for 3D-print readiness: watertight, manifold, degenerate facets, thin walls, overhangs and print size. |
| `radius` | Radius of curvature of a curve at a picked point. |
| `raytraced` (`raytrace`) | A live path-traced view of the model, rendered by Cycles. |
| `redoview` | Go forward again through the views `undoview` stepped back through. |
| `render` | Render the active view with Cycles and save it as a PNG. |
| `rendered` | Environment-lit display with materials and a ground shadow. |
| `right` | Right |
| `selclippingplane` | Select every clipping plane object. |
| `shaded` (`sh`) | Shaded |
| `snap` | Snap |
| `spacemouse` (`3dmouse`) | SpaceMouse status, on/off toggle, and a live axis readout for checking the motion mapping. |
| `stereo` (`anaglyph`) | Red/cyan anaglyph stereo in this pane, for 3D glasses (#132). |
| `surfaceedges` (`showedges`) | Show or hide the outlines of faces. |
| `technical` (`tech`) | Hidden-line technical display (parallel projection linework). |
| `tolerance` | Show or set the document's absolute modelling tolerance. |
| `top` | Top |
| `undoview` | Put the view back where it was before the last view change. |
| `units` | Set document units; optionally rescale the model to keep real size. |
| `viewcapturetoclipboard` (`vcc`) | Copy the active viewport image to the clipboard. |
| `viewcapturetofile` (`vcf`, `viewcapture`) | Save the active viewport as a PNG image. |
| `viewstats` (`fps`, `framestats`) | Toggle the frame statistics readout (ms, fps, objects, triangles) in every viewport. |
| `volume` (`vol`) | Volume |
| `wireframe` (`wf`) | Wireframe |
| `zebra` | Zebra |
| `zoom` (`z`) | Zoom the active view: Selected, Extents, a picked Window, In, Out. |
| `zoomextents` (`ze`, `zea`) | Zoomextents |
| `zoomselected` (`zs`) | Frame the current selection in the active view. |
| `zoomwindow` (`zw`) | Zoom into a window picked with two corner points. |

## Drafting & layouts

| Command | Does |
|---|---|
| `annotedit` (`editnote`, `edittext`) | Edit the annotation nearest a picked point (text, style). |
| `detail` | Detail |
| `detailborder` | Detailborder |
| `detaildelete` | Detaildelete |
| `detaillock` | Lock or unlock a detail's view and scale; its frame still moves. |
| `detailmode` | Detailmode |
| `detailscale` | Detailscale |
| `detailsection` | Detailsection |
| `dim` (`dimension`, `dimlinear`, `dimaligned`) | Dim |
| `dimangle` (`dimangular`) | Dimangle |
| `dimdiameter` (`dimdia`) | Dimdiameter |
| `dimradius` (`dimr`) | Dimradius |
| `dimstyle` (`textstyle`) | Create or edit a named annotation style (text height, arrows). |
| `dot` (`annotationdot`) | Model-space annotation dots: a label bubble anchored to a 3D point. |
| `exportdxf` | Export the active layout sheet (or the model) to DXF. |
| `exportpdf` (`pdf`) | Exportpdf |
| `exportsvg` | Exportsvg |
| `hatch` | Fill a region with a pattern: on a sheet, as it always was, and in the model as an object of its own (#33). |
| `hatchpatterns` (`loadpat`, `loadhatchpatterns`) | Hatch patterns from .pat files (#92): Load installs the patterns in one, Delete takes one off again. |
| `layout` | Layout |
| `leader` | Leader |
| `make2d` | Make2d |
| `printsheets` (`print`, `plot`) | Print sheets, or save them as one PDF, choosing them from the set. |
| `revision` | Add a row to this sheet's revision table (drawn by the title block). |
| `scalebar` | Scalebar |
| `sheetindex` | Place an index of all sheets as a note on the current layout. |
| `text` (`note`, `textobject`, `textcurves`) | Place text: a note on a sheet, editable lettering in the model. |
| `titleblock` | Titleblock |

## Editing

| Command | Does |
|---|---|
| `boundingbox` (`bb`) | Create the world-aligned bounding box of the selection. |
| `chamfer` | Bevel the corner between two curves (or within a polyline) with straight cut-offs. |
| `chamfercorners` | Bevel every sharp corner of a polyline at once with one distance. |
| `changedegree` | Raise the degree of a curve or surface without moving it. |
| `delete` (`del`, `erase`) | Delete |
| `dir` | Show which way curves run and which way surfaces face. |
| `explode` (`x`) | Explode |
| `fillet` | Round the corner between two curves, or fillet a solid's edges. |
| `filletcorners` | Round every corner of a polyline at once, straight and arc pieces alike. |
| `flip` | Turn curves round and surfaces inside out, as Rhino's Flip does. |
| `hide` | Hide |
| `hideindetail` | Hide the objects you pick in the detail you are inside, and nowhere else: the model and every other detail still show them. |
| `insertknot` (`insertcontrolpoint`) | Add a control point to a curve or a row of them to a surface. |
| `join` (`j`) | Join |
| `layer` | Layer |
| `material` (`mat`) | Give objects a look: a preset such as Gold or Diamond, or your own. |
| `offset` | Offset a planar curve; BothSides offsets both ways, Cap closes open ends. |
| `plugins` | List loaded plugins and where they came from. |
| `rebuild` | Rebuild curves or surfaces with a chosen number of control points. |
| `recordhistory` (`history`) | Toggle record history: loft/extrude/revolve outputs rebuild when their input curves are edited. |
| `redo` | Redo |
| `removecontrolpoint` | Delete the control points you are holding, as Delete does. |
| `removeknot` | Take a knot out of a curve, or a row out of a surface, and say how far it moved. |
| `rename` | Rename |
| `selall` (`sa`) | Selall |
| `selnone` (`sn`) | Selnone |
| `show` (`unhide`) | Show every hidden object. |
| `showindetail` | Show everything the detail you are inside has hidden. |
| `showselected` (`unhideselected`) | Show the hidden objects you pick and leave the rest hidden. |
| `showselectedindetail` | Show the objects you pick of those the detail you are inside has hidden, and leave the rest hidden there. |
| `smooth` | Relax a curve's control points toward their neighbours. |
| `softmove` | Move the held control points and let their neighbours follow, with a falloff; Along=Normal bulges the surface out of itself. |
| `split` | Split |
| `trim` (`tr`) | Cut objects with the cutters and take away the part clicked. |
| `undo` | Undo |
| `weight` | Pull a curve or surface toward its held control points, by weight. |

## Files

| Command | Does |
|---|---|
| `export` (`exp`) | Export |
| `import` (`imp`) | Import |
| `new` | New |
| `open` | Open |
| `save` | Save |
| `setdefaultapp` | Make Serpentine3D the default application for .serp files. |

## Help

| Command | Does |
|---|---|
| `help` (`?`) | Describe a command, or list every command by category. |

## Organisation

| Command | Does |
|---|---|
| `audit` | Check every object's geometry for validity. |
| `block` | Turn a selection into a reusable block definition + one instance. |
| `blocklist` (`blockmanager`) | Blocklist |
| `breptomesh` (`meshify`) | Convert BREP objects into lightweight native meshes. |
| `bringforward` (`bringforwards`) | Nudge the selected objects one step towards the front. |
| `bringtofront` (`bf`) | Draw the selected objects on top of overlapping ones. |
| `changelayer` (`tolayer`) | Move objects to a layer by name (created if missing). |
| `copytolayer` | Copy objects to a layer by name (created if missing). |
| `count` | Count objects: totals by block, kind and layer (for takeoffs). |
| `getusertext` | Report the user text on the selected objects, as Rhino's GetUserText does: one key's value, or with Enter every key. |
| `group` | Group |
| `insert` | Insert |
| `linetype` (`lt`, `setlinetype`) | Set the dash style of selected objects (Continuous/Dashed/…/ByLayer). |
| `lock` | Lock what is picked: still drawn and snapped to, but not pickable. |
| `lockother` | Lock everything except what you picked, as Rhino's LockOther does. |
| `matchprops` (`matchproperties`) | Copy an object's layer, colour, material, print width and hatch. |
| `pointdeviation` (`deviation`) | How far objects sit from a reference scan, surface or solid: worst, mean, within Good and beyond Bad, and the samples left as a cloud coloured by distance. |
| `meshtobrep` | Convert mesh objects into exact BREP shells — a face per triangle. |
| `pointcloud` (`pc`) | Point clouds: `info` says what a scan holds; `subsample` keeps an even fraction of its points, which is the cheap way to make a scan the laptop can orbit. |
| `printwidth` (`plotweight`, `printweight`) | Set the pen width selected objects plot with, or ByLayer. |
| `purge` | Remove empty layers and unused block definitions. |
| `sectionhatch` (`sectionstyle`) | Set how a section cut through selected objects is filled. |
| `sendbackward` (`sendbackwards`) | Nudge the selected objects one step towards the back. |
| `sendtoback` (`sb`) | Draw the selected objects behind overlapping ones. |
| `setusertext` (`setattributeusertext`) | Set a key of user text on the selected objects, as Rhino's SetUserText does. |
| `ungroup` | Ungroup |
| `unlockall` (`unlock`) | Unlock every locked object, and every locked item on every sheet, whichever space it is run from. |
| `what` | Report details of the selected objects. |

## Selection

| Command | Does |
|---|---|
| `invert` (`selinv`) | Invert |
| `isolate` | Isolate |
| `selclosedcrv` (`selclosedcurves`) | Select every closed curve. |
| `selcolor` | Select objects with the same display colour as the picked object(s). |
| `selcrv` (`selcurves`) | Selcrv |
| `seldup` | Select later duplicates of identical, identically-placed objects. |
| `selfilter` (`selectionfilter`) | Restrict viewport picking to one kind of object (Off = anything). |
| `selfiltertoggle` (`sft`) | Pause/resume the selection filter without changing its kind. |
| `selhatch` (`selhatches`) | Selhatch |
| `sellast` | Sellast |
| `sellayer` | Sellayer |
| `selmesh` (`selmeshes`) | Selmesh |
| `selname` | Select objects whose name contains the given text. |
| `selopencrv` (`selopencurves`) | Select every open curve. |
| `selpointcloud` (`selpc`, `selpointclouds`) | Selpointcloud |
| `selprev` | Restore the previous selection. |
| `selpt` (`selpoints`) | Selpt |
| `selsolid` (`selsolids`) | Selsolid |
| `selsrf` (`selsurfaces`) | Selsrf |
| `unisolate` | Unisolate |

## Solid editing

| Command | Does |
|---|---|
| `booleansplit` (`bsplit`) | Split solids with cutters, keeping every piece. |
| `cap` | Cap |
| `chamferedge` (`che`) | Chamferedge |
| `contour` | Section curves at regular steps along an axis, from surfaces, solids, meshes and point clouds. |
| `filletedge` (`fe`) | Fillet edges. |
| `intersect` (`int`) | Intersect |
| `mergeallcoplanarfaces` (`mergeallfaces`) | Fuse coplanar neighbouring faces of each selected polysurface. |
| `pushpull` (`pp`, `moveface`) | SketchUp-style push/pull on a planar face. |
| `section` (`sec`) | Cut the selection with a plane drawn as a line across it; a mesh or a point cloud gives fitted curves. |

## Solids

| Command | Does |
|---|---|
| `box` | Box from a base and height; Center spreads the base evenly. |
| `cone` | Cone |
| `cylinder` (`cyl`) | Cylinder |
| `pyramid` | N-sided regular pyramid; Inscribed, Circumscribed, or Edge. |
| `sphere` (`sph`) | Sphere from center and radius; 2Point spans a diameter instead. |
| `torus` | Torus |

## Surfaces

| Command | Does |
|---|---|
| `blendcrv` (`blend`) | Blendcrv |
| `drape` | Lay a light surface over a region of a scan: a rectangle of rays dropped onto it, fitted with the control points asked for. |
| `curveonmesh` (`interpcrvonmesh`, `crvonmesh`) | Draw a curve on a mesh or a point cloud by clicking on it; the curve hugs the scan. |
| `blendsrf` | Blend surface across the gap between two surface edges. |
| `dupborder` | Dupborder |
| `dupedge` | Duplicate Ctrl+Shift-picked edges as curves. |
| `dupfaceborder` | Duplicate the border wires of Ctrl+Shift-picked faces as curves. |
| `edgecontinuity` (`seam`) | Measure how two surface edges meet: the gap, the angle between the surfaces and the curvature across the seam, and where it is worst. |
| `edgesrf` (`srfedges`) | Edgesrf |
| `extendsrf` | Extend a surface past a Ctrl+Shift-picked boundary edge. |
| `extractisocurve` (`isocurve`) | Extractisocurve |
| `extractsrf` (`extractsurface`, `extractface`) | Pull Ctrl+Shift-picked faces out of the polysurfaces holding them. |
| `extrude` (`ext`, `extrudecrv`) | Extrude |
| `helix` | Helix |
| `loft` | Loft |
| `matchsrf` | Change a surface so its edge meets another surface's edge with position, tangent or curvature continuity. |
| `mergesrf` (`mergesurfaces`) | Merge two surfaces that share an edge into one, with one net of points. |
| `offsetsrf` | Offsetsrf |
| `patch` (`networksrf`) | Patch |
| `pipe` | Pipe |
| `planarsrf` (`planar`, `planesrf`) | Planar surfaces from curves that close into loops. |
| `project` | Project |
| `pull` | Pull |
| `revolve` (`rev`) | Revolve |
| `silhouette` (`sil`) | The outline of surfaces, solids or meshes from the view you are in, or a standard view, as curves. |
| `shell` | Hollow a solid, leaving it open at the face(s) you pick. |
| `sweep1` (`sweep`) | Sweep1 |
| `sweep2` | Sweep a profile along two rails. |
| `unrollsrf` (`unroll`) | Unrollsrf |
| `untrim` | Untrim |

## Transforms

| Command | Does |
|---|---|
| `align` | Align objects' bounding boxes in the active CPlane. |
| `array` | Array |
| `arraypath` (`arraycrv`) | Arraypath |
| `arraypolar` | Arraypolar |
| `copy` (`co`, `cp`) | Copy |
| `distribute` | Space 3+ objects evenly along a CPlane axis or picked direction. |
| `mirror` (`mi`) | Mirror |
| `move` (`m`) | Move |
| `orient` (`o2`) | Remap objects from two reference points to two target points (rotation + translation, Scale=Yes matches the point spacing). |
| `orient3pt` (`o3`) | Remap objects from three reference points to three target points (full 3D reorientation). |
| `projecttocplane` (`flatten`) | Flatten curves/surfaces/points onto the construction plane. |
| `rotate` (`ro`) | Rotate around the CPlane normal: type an angle, or pick a reference direction and drag it to its new heading (live preview). |
| `rotate3d` (`ro3`) | Rotate around an arbitrary axis picked as two points: type an angle, or point at a reference direction and swing it round to where it should end up (live preview). |
| `scale` (`sc`) | Scale about a base point: type a factor, or grab a reference point and drag it to its new position (live preview). |
| `scale1d` | Stretch along one direction only: type a factor and it stretches the way the cursor is pointing, or set the axis with a reference point and drag that to where it should end up. |
| `scale2d` | Scale in the CPlane only (thickness along the CPlane normal is kept). |
| `scalenu` | Scale by a different amount along each axis: type the three factors, or grab a reference point and drag it to where it should end up (live preview either way). |
| `setpt` (`setpoints`) | Force chosen coordinates of every control point to one value — the classic way to flatten walls onto a level (Z) or line things up on an axis. |

