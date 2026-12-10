# Hero instrument: Blender pipeline

The 3D centrepiece is a machined bench instrument: five stacked, engraved layers that come apart
vertically, one per backend layer. Everything is generated from an empty scene by Python with `bpy`
5.3 used as a module: geometry, lettering, UVs, the baked mask and the tiling detail map. There are no
external, downloaded or stock assets, and no `.blend` file.

| Layer (bottom to top) | Engraved | What it is |
|---|---|---|
| `base` | PLATFORM 1/5 | Petrol anodised plate (foot line, rounded top edge, milled vent slots on the front, handling slots on both short sides, a recessed gland plate with two cable glands at the rear, four turned feet on rubber pads) with an inlaid porcelain routing bed held by countersunk screws. **Satin-brass event paths** (4 lanes) stand a quarter millimetre proud of the bed in petrol-lined grooves, from four numbered brass screw terminals on the left ledge, round the corner, to under the 4 ingest ports. |
| `ingress` | INGEST 2/5, ports 1 to 4 | Porcelain module: parting line and lid seam, four numbered intake ports as machined silver bulkhead fittings (flange, raised lip, sleeve, dark insert with brass contacts), brass risers from the bed into each port, vent slots through both short sides, a blanking plate at the rear. Top: a milled relief pocket with a bus header, four M4 socket cap screws in counterbores, two ground dowels. |
| `queue` | PERSIST 3/5, OUTBOX | Teal durable outbox. Eight retained-event pucks `msg_0`..`msg_7` (one shared mesh, material `msg`) queue in a channel between a sprung follower and a gate, behind a frosted cover (node `cover`) held by a silver retaining frame with six countersunk screws; 20 graduations are printed along the cover's lower edge. Blanking plates with seams and screws on both short sides and the rear. Top as the ingest module. |
| `worker` | DISPATCH 4/5, CLOSED / OPEN | Brushed-silver open frame (windows front and sides, relief slots in the corner posts, a blanking plate at the rear) round a teal bore with a pressed-in bell-mouth ring. The dispatcher `rotor` (back plate with a balance drilling, 12 backward-curved twisted blades, shroud ring with a bell mouth, hub, brass cap with three screws) spins on its local Y in glTF. A `breaker` lever sits in a guarded cut-out on the front rail between its two engraved positions. |
| `store` | OBSERVE 5/5 | Petrol cap (parting line, lid seam, vent slots front and rear, finger grips on both short sides). On top: a gauge (porcelain dial printed 0 to 15 `events/s` with 31 graduations, the `needle` node, a knurled brass bezel with three screws, a domed `crystal`), the faceted `status_lamp` in a knurled brass bezel over a dark o-ring, a carry handle folded into a milled pocket, four M4 cap screws. |

Engraved and printed text only says what is true on the page: the five layer names and their place in
the stack, `OUTBOX`, the port numbers, the breaker's two positions, and the gauge's scale and unit (the
site drives the needle with the delivered rate in events per second). No serials, no brands.

## Files

| File | Role |
|---|---|
| `build_instrument.py` | Builds the model (lofts and lathes with analytic UVs, exact booleans, weighted normals, lettering from the site's IBM Plex Mono), sets origins, parenting and extras, unwraps and packs one unique UV set, exports and compresses `public/models/instrument.glb`, bakes the mask textures into `public/models/instrument/`, then runs `verify_glb.py`. `--preview-dir` renders quick Cycles looks of the model instead. |
| `verify_glb.py` | Parses the GLB container (size, extensions, materials, node tree, extras), decodes the vertex buffers the way the site does (meshopt + quantization) for triangle counts, bounding boxes and UV range, checks the textures and the download budget, then re-imports a decoded copy in a fresh `bpy` session and checks hierarchy, names, extras and materials. Exits non-zero on any contract failure. |
| `render_posters.py` | The no-WebGL fallback posters: solves the poster camera, rebuilds the scene at render tessellation, lights the dark-bench studio, renders beauty and shadow passes with Cycles, composites straight-alpha RGBA posters. Not part of the default build any more (it takes about 20 minutes): run it by hand. |
| `build_terminal.py` | The hero's operator console (`public/models/terminal.glb`, mask in `public/models/terminal/`), built with the instrument's builders, UV layout, mask bake and compression. Surfaced in the site by `src/world/objects/surface.ts`. |
| `build_oncall.py` | The contact station's split-flap clock and pager (`public/models/oncall.glb`, mask in `public/models/oncall/`): housing, the mechanism behind each window (waiting leaves, axle, spool flanges, brass bushes, a stop), a handle on posts, the lamp under a wire guard. Its own builders; the UV layout for everything but the cards and the pager's display, the mask bake (R occlusion, G curvature) and the compression are the instrument's. About 5 min on 4 shared cores at 2048 px, 32 spp; `--preview out.png` renders a Cycles still instead of baking. |
| `build_speed.py` | The speed station's two lanes (`public/models/speed.glb`, mask in `public/models/speed/`), at world scale: the new lane as a linear-motor track (petrol plinth, extruded bed with T-slots, brass deck plates one to the second with countersunk screws, a brass wear strip each side, stator coils under a clear cover, rubber buffers) ending in the finish gate (chamfered portal frame, brass liner and bezel, the light curtain's rails, a sill); the old lane as prototypes the site instances (`old_near`: ten metres of rails on pressed sleepers with clips and fishplates; `rib`: the hoop every ten seconds; `gate`: the portal every minute; `record` / `record_lo`: the chamfered tile with its index notch) and `far`, the bed and rails past them. No lettering: the lit numerals are the site's. Nodes are turned a quarter so their local x runs down the lane (the brushed finish follows it). The instrument's builders, mask bake (R occlusion, G curvature; baked with the prototypes standing where they stand in the hall) and compression; its UV layout, then one more pack that straightens the islands and gives the far-off parts' texels to the near lane (7.7 mm to the texel at 2k); the 2k mask is written to a target size where it would pass its 160 kB budget. 4 min on 4 idle cores at 2048 px, 32 spp (9 min at 24 spp while other jobs held them); `--preview out.png [--view rest|gate|bed|rail|tile]` renders a Cycles still instead. |
| `build_chains.py` | The registry station's towers and bridge (`public/models/chains.glb`, mask in `public/models/chains/`), built ten times bench size with the instrument's builders, UV layout, mask bake and compression. One tower is in the file and the site draws it twice: `tower` (plinth with a brass band, spindle, crown, the finial's turned base, the registered tier's brass rim), `names` (the four tier names bent round the rims: the page's own labels), `tier_0..3` (one mesh: turned ring with a rounded lip and drip groove, porcelain scale with 60 ink-filled graduations, token track, bearing housing, three cast brackets with two socket screws each), `column_0..2` (one mesh: a turned post with a stop collar under each bracket); `span` (two brass rails with an expansion sleeve, lower chords, turned stanchions, a riveted flat-bar lattice, saddles, both finials) and `token` (the bobbin the site instances). The second tower stands in the scene only for the bake and the preview; the names are hidden from the bake, since one tier's occlusion serves all four. Materials ending `_turned` are only on parts turned about the tower's own axis or a column's. About 4 to 6 min on 4 shared cores at 2048 px, 32 spp (the 2k mask is re-encoded to its 160 kB budget); `--preview out.png [--view az,el,dist,x,y,z]` renders a Cycles still instead. |
| `build_timeline.py` | The experience station's timeline drum (`public/models/timeline.glb`, mask in `public/models/timeline/`), at world scale, as a kit the site assembles by date (`src/world/objects/timeline.ts`): a year gate (a machined T-section ring, 60 engraved, ink-filled graduations: twelve months, four quarters), the clamp that holds a gate on a bed bar (split block, pinch bolt, two jaws), a cast end frame (an I-section casting with a filleted, ribbed web, bosses round the bars, shaft collars, tie-rod nuts, levelling feet), a ground bed bar, a tie rod, the scale under the gates, one metre of rail (an extrusion with a seat for its porcelain strip), of the strip, the turned end fitting with its set screw, and the brass cursor ring of the present. No lettering. 14,690 triangles, GLB 181,184 bytes, 2k mask 132,972 bytes, 1k 57,146. The instrument's builders, UV layout, mask bake and compression; the layout is packed into 96 % of the square to keep the mask in its budget. About 7 min on 4 shared cores at 2048 px, 24 spp (occlusion 336 s, curvature 62 s); `--preview out.png [--view rest|clamp|saddle|rail]` renders a Cycles still instead. |
| `build_gate_stand.py` | One of the two cast uprights that carry the gate's pivots (`public/models/gate-stand.glb`, mask in `public/models/gate-stand/`), in the gate's own units, in three nodes so its height can follow the floor (`src/world/objects/portal.ts`, `setGround`): `head` (a neck of the column's I-section flaring into a table, a split bearing block with two cap bolts and an oiler, a brass bush, the pivot pin, an end cover), `shaft` (the tapered I-section with ribs in the web's recess: the only part that is stretched) and `foot` (the root fillet into a cast base plate, six studs with hex nuts on washers). Nothing of it is nearer the ring's centre than 4.70 units (asserted). 5,928 triangles, GLB 77,000 bytes, 2k mask 103,024 bytes, 1k 44,562. The small builders are the timeline's; about 6.5 min at 2048 px, 24 spp (occlusion 308 s, curvature 48 s); `--preview out.png [--view rest|head|foot]`. |

## Regenerate

Run from the portfolio root, with `bpy` 5.3 in a Python 3.13 venv at `.blender-venv` (git-ignored):
`python3.13 -m venv .blender-venv && .blender-venv/bin/pip install "bpy>=5.3,<5.4"` (numpy comes with
it). ImageMagick's `convert` (with WebP) writes the textures; the lettering is read from
`node_modules/@fontsource/ibm-plex-mono` (run `npm install` first).

```bash
.blender-venv/bin/python blender/build_instrument.py --no-posters            # model, UVs, bakes (2048, 48 spp), verify: 8 to 15 min on 4 shared cores
.blender-venv/bin/python blender/build_instrument.py --no-posters --bake-size 1024 --bake-spp 16   # quick look, about 1 min
.blender-venv/bin/python blender/build_instrument.py --no-posters --no-bake  # model only; valid only while the UV layout is unchanged
.blender-venv/bin/python blender/build_instrument.py --preview-dir /tmp/p [--views assembled,exploded,close-front,close-top,close-open,side]
.blender-venv/bin/python blender/verify_glb.py                               # re-check what is shipped
.blender-venv/bin/python blender/render_posters.py [--preview]              # fallback posters only
```

Any change to the geometry moves the UV layout, so the mask must be rebaked with it (`--no-bake` is for
changes that leave every mesh untouched, such as extras).

## Outputs

| File | Size | Notes |
|---|---|---|
| `public/models/instrument.glb` | 411,728 bytes (402.1 KiB) | glTF 2.0 binary, `EXT_meshopt_compression` + `KHR_mesh_quantization` (both required). 39,001 unique triangles (43,481 drawn: the pucks share a mesh), 41,455 vertices, 12 meshes, 19 nodes, 15 materials, no embedded images. One UV set (`TEXCOORD_0`, the unique mask layout). All modifiers applied, weighted normals with split sharp edges. |
| `public/models/instrument/mask-2k.webp` | 183,328 bytes | 2048x2048 baked mask, linear data (high tier). |
| `public/models/instrument/mask-1k.webp` | 80,386 bytes | The same at 1024x1024 (low tier). |
| `public/models/instrument/detail.webp` | 19,712 bytes | 256x256 tiling micro-surface (high tier only). |

High-tier download: GLB + 2k mask + detail = **614,768 bytes**; low tier: GLB + 1k mask = **492,114 bytes**.
`poster.webp` (221,528 bytes), `poster-exploded.webp` (255,420 bytes) and their PNG twins (1,458,003 and
1,884,871 bytes) in `public/models/` are the no-WebGL fallbacks from `render_posters.py`: 1600x2000
RGBA, straight alpha, rendered from this model with `--samples 96` (adaptive, OpenImageDenoise;
assembled 202 s + 70 s shadow pass, exploded 190 s + 64 s, on 4 shared CPU cores). Without `--samples`
the script uses 256.

### Compression

Blender's exporter writes a plain GLB; `pack_glb()` then quantises and compresses it with the
meshoptimizer library that ships inside the `bpy` module (the exporter's own meshopt bridge is not in
the pip build): triangles reordered for the vertex cache and vertices for fetch order, positions as
normalised int16 read directly as metres (the asset is under 1 m, so node transforms, origins and
extras are untouched; one step is 0.03 mm), normals octahedral in int16 (12 bits), UVs normalised
uint16, indices uint16. three.js decodes it with its bundled `MeshoptDecoder`
(`three/examples/jsm/libs/meshopt_decoder.module.js`); no KTX2, no new npm packages. 1,598,332 bytes before,
411,728 bytes (402.1 KiB) after.

## Surfacing

The GLB's materials are plain factors; the surface comes from two textures that `src/scene.ts` reads
in a patched standard/physical shader.

**The mask** (`mask-2k.webp` / `mask-1k.webp`, the asset's only UV set):

| Channel | Baked as | Used for |
|---|---|---|
| R | Cycles `AO` bake, assembled, on a bench plane, distance 50 mm | Occlusion while the stack is closed: layers seat on each other, recesses go dark. |
| G | Cycles `EMIT` bake of two Ambient Occlusion nodes with the layers apart: rays cast *into* the solid over 1.6 mm (thin = convex edge) and short rays out over 3 mm (crease). Stored as 0.5 flat, toward 1 on convex edges, toward 0 in concave corners | Edge wear (anodise thins to bright aluminium, silver and brass polish, glaze thins pale) and cavity (dust, pooled glaze, rougher). |
| B | Cycles `AO` bake with every layer at its `explode` offset | Occlusion while the stack is open. The shader blends R to B per layer by how far the gap under and over that layer has opened, so the stack visibly seats as it closes. |

Bake settings: CPU, 2048x2048, 48 samples for the two occlusion passes and 6 for the curvature pass,
no bake margin (the script dilates 8 texels itself across all objects at once), a 3x3 blur, lossy
WebP (quality 86, sharp YUV). The frosted cover and the crystal are hidden for the bakes, so the
outbox channel and the dial are lit through them. Printed marks, the lamp, the cover and the crystal
read one neutral texel. Measured on this machine (4 shared cores): occlusion passes 269 s and 513 s (the second while other jobs held the cores; at 16 samples each took 87 to 109 s), curvature 82 s, the whole command 882 s.

**UV layout.** Lofts and lathes lay out their own UVs as they are built, in metres: a module's whole
skin (seat chamfer, wall with its parting lines, rounded edge, top face, pocket wall) is one straight
strip with its seam at the rear, a lathe's walls unroll to a strip, flat caps keep their outline, a
brass lane's top is straightened along its path. Exact booleans carry those UVs into every cut, so a
cutter's wall becomes the UVs of the hole it makes. The faces left (prints, flat contacts) are
smart-projected. Islands are brought to one texel density, undersides shrink to 40 %, and everything
is packed once (838 islands, 51 % of the square).

**The detail tile** (`detail.webp`, generated in Fourier space so it tiles): R,G = slope of an
isotropic grain, B = slope across a brushed streak field. It is projected in each mesh's own space
(no UVs): grain on the anodised parts and, magnified, as the orange peel of the glaze; streaks along
each face's horizontal run on silver and brass; and round an axis only on parts whose material name
ends `_turned...` (the rotor, the bell ring, the hub cap, the gauge bezel; the axis is the material's
`turn` extra). Its mips fade it out with distance, so it never shimmers. Porcelain is never "turned".

**Finishes** (`FINISH` in `src/scene.ts`, by the material name before `_`): `petrol` and `teal` dyed
anodised aluminium (mostly metal, slightly rough, a thin sealed-oxide coat, tinted highlight, edges
wearing to bare metal); `porcelain` and `msg` glazed ceramic (clear coat that follows a faint orange
peel); `silver` brushed; `brass` satin under lacquer; `rubber` matt; `frost` a blended sheet (no
transmission pass); `glass` drawn as reflections only (additive); `ink` and `mark` flat prints with a
polygon offset. The low tier keeps the standard material, the 1k mask and no detail tile.

## Node hierarchy (glTF, metres, Y-up)

```
base         t=(0, 0, 0)          extras: explode 0.0,    event_paths (4 lanes)
ingress      t=(0, 0.019, 0)      extras: explode 0.028,  event_paths (4 risers)
queue        t=(0, 0.061, 0)      extras: explode 0.0525
  cover      t=(0, 0.0155, 0.0756)                    frosted inspection cover, material frost
  msg_0..7   t=(-0.0472 + 0.0152 i, 0.0149, 0.0703)   one shared mesh, material msg
worker       t=(0, 0.097, 0)      extras: explode 0.083
  rotor      t=(0, 0.0075, 0)     no rotation: spin about local +Y
  breaker    t=(0.052, 0.0068, 0.0744)   extras: throw 0.42 (radians about local Y: -closed, 0 half-open, +open)
store        t=(0, 0.143, 0)      extras: explode 0.103
  status_lamp t=(-0.068, 0.028, 0.02)   one primitive, material lamp
  needle     t=(0.018, 0.0284, 0)       extras: sweep 4.712 (radians, clockwise from above), full_scale 15 (events/s); modelled at 0
  crystal    t=(0.018, 0.0304, 0)       gauge crystal, material glass
```

- Every layer's origin is its seat (bottom face) on the axis, so its translation is its stacking height.
- `explode` (custom property, exported as glTF `extras`): the layer's cumulative lift in metres when
  fully open, i.e. `position.y = rest_y + explode * openness`. Gaps: 0.028, 0.0245, 0.0305, 0.020.
- `event_paths` (extras): centre-lines of the brass lanes (on `base`, along the lane tops) and of the
  risers into the ports (on `ingress`), as flat `[x, y, z, x, y, z, ...]` arrays in the node's local
  glTF frame.
- `msg_0`..`msg_7` share the mesh `msg_geo` and the material `msg`; `status_lamp` is the only user of
  `lamp`, so the site can restyle both freely.

## Bounding boxes (glTF, metres, Y-up)

| | min | max | size |
|---|---|---|---|
| assembled | (-0.124, 0.0, -0.104) | (0.124, 0.1752, 0.1041) | 0.248 x 0.1752 x 0.2081 |
| exploded (all `explode` applied) | (-0.124, 0.0, -0.104) | (0.124, 0.2782, 0.1041) | 0.248 x 0.2782 x 0.2081 |

The same footprint, height and origin as the model it replaces (the 0.1 mm in depth is the engraving
on the bed's front face).

## Materials (glTF factors)

| Material | Base colour | Metallic | Roughness | Where |
|---|---|---|---|---|
| `petrol` | #102B2C | 0.35 | 0.38 | bed plate, top cap |
| `porcelain` | #EDF1E8 | 0.0 | 0.30 | routing bed, ingest module, dial face |
| `teal` | #2F5856 | 0.30 | 0.40 | persist module, bores, recesses |
| `silver` | #BFC9C2 | 1.0 | 0.30 | dispatch frame, blades, fittings, screws, dowels |
| `silver_turned` | #BFC9C2 | 1.0 | 0.30 | rotor plate, shroud, hub, bell ring; extra `turn` (0, 0) |
| `brass` | #C8AD71 | 1.0 | 0.42 | event paths, risers, terminals, contacts, lamp bezel, needle hub |
| `brass_turned` | #C8AD71 | 1.0 | 0.42 | rotor hub cap; extra `turn` (0, 0) |
| `brass_turned-dial` | #C8AD71 | 1.0 | 0.42 | gauge bezel; extra `turn` (0.018, 0) |
| `msg` | #9CC2BA | 0.0 | 0.30 | retained-event pucks |
| `frost` | #E8EEE8 | 0.0 | 0.35 | frosted cover, alpha 0.45, `BLEND` (the site sets its own opacity) |
| `glass` | #FFFFFF | 0.0 | 0.03 | gauge crystal, alpha 0.12, `BLEND` |
| `lamp` | #AF6358 | 0.0 | 0.26 | emissive #AF6358 x 0.6 in the GLB (the site restyles it) |
| `ink` | #16292A | 0.0 | 0.55 | print and ink-filled engraving on light parts, needle |
| `mark` | #B9C4BE | 0.2 | 0.60 | laser marks on anodised parts |
| `rubber` | #101A1A | 0.0 | 0.85 | foot pads, o-ring, connector inserts |

The site re-surfaces these by name (see Surfacing); red is never in a base colour the site shows, only
in the lamp's emission.

## Poster camera

The poster sections below describe `render_posters.py`, which builds the same model at render
tessellation with its own render-only materials (real glass for the cover and the crystal).

Constants (do not change; `src/scene.ts` reproduces them in `POSTER`): yaw **-31.5°** (the camera
looks from the front left; three.js convention, yaw 0 = straight at the front), pitch **21°**, vertical
FOV **28°**, aspect **4:5**, assembled width filling 1 - 2 x **0.12** of the frame, centre biased
**-0.04** (4 % low) so the exploded stack keeps headroom.

The camera is solved on the export-LOD build, i.e. on the very mesh in `instrument.glb` that
`scene.ts` `solvePoster()` solves on (its every-second-vertex sampling lands within 0.21 px at
1600x2000). Result, in the GLB's own (unrotated) frame:

| | value |
|---|---|
| target | (0.00152, 0.08905, 0.00034) |
| position | (-0.45349, 0.42333, 0.74284) |
| distance | 0.93278 m |
| lens | 72.194 mm on a 36 mm vertical sensor (= 28° vertical FOV) |

In the hero's frame (model turned by +31.5° about Y, camera on +Z) the target is
(0.00147, 0.08905, -0.00050) and the camera sits at (0.00147, 0.42333, 0.87033).

Framing at 1600x2000: assembled margins left/right 0.12, bottom 0.19, top 0.27; exploded top 0.062
(nothing is clipped).

## Poster lights: an instrument on a dark petrol bench under one lamp

All directions are in the model frame (glTF, yaw as for the camera) from the aim point (0, 0.085, 0);
"live azimuth" is the same direction in `src/three-studio.ts` terms (world frame, model turned by the
hero yaw).

| Light | Type | Direction | Distance | Power | Colour (linear) | Live azimuth / elevation |
|---|---|---|---|---|---|---|
| key: the bench lamp, upper left | area disc Ø0.18 m | yaw -61.5° (30° left of the camera), elevation 48° | 0.55 m | 5.5 W | (1.0, 0.888, 0.768) = #FFF2E3 | -30° / 48° (-0.524 / 0.838 rad) |
| rim: cool, behind right | area strip 0.05 x 0.45 m | yaw 126.5°, elevation 18° | 0.85 m | 3.0 W | (0.72, 0.86, 0.95) | 158° / 18° |

The lamp at 0.55 m gives a natural inverse-square pool: the cap's upper left catches the most light and
the bed's front right falls off. Nothing else lights the instrument except a dim petrol room
(diffuse ambient, linear (0.0012, 0.0035, 0.0038) below the horizon to (0.006, 0.015, 0.0165) above).

Metal and glaze also mirror an authored room that only glossy rays see, so it shapes reflections
without adding light. It is the live environment's design (floor #0A1D1E x 0.5, horizon #16393A x 0.9
with a faint line at elevation ~6°, sky #102B2C x 0.7) with three soft lobes, `colour x strength x
max(dot(d, c), 0)^k`:

| Lobe | Direction (model yaw / elevation) | k | Colour x strength | Mirrored by |
|---|---|---|---|---|
| fill card, low front right | 26.5° / -12° | 3 | #D9D2C2 x 0.80 | front faces |
| lamp pool on the bench, back left | -140° / -8° | 3 | #D2CCBE x 0.55 | left faces |
| lamp spill on the ceiling behind | 143.5° / 50° | 4 | #E6EEE8 x 1.10 | top faces |

View transform: Khronos PBR Neutral, exposure 0 (the same curve as three.js `NeutralToneMapping`).

### Status lamp per poster (matches `scene.ts`)

| Poster | Lamp |
|---|---|
| `poster.*` (assembled, the healthy resting state) | dark glass lens #1B2E2E, emission #C8AD71 x 2.3 (`LAMP_OK`) |
| `poster-exploded.*` (the opening pose, before power-on) | dark glass lens #1B2E2E, no emission (`LAMP_OFF`) |

Red stays reserved for an interrupted service. The GLB's own `lamp` material is unchanged.

### Contact shadow (baked into alpha)

Each poster is two Cycles renders. The beauty pass renders the instrument over transparent film; the
bench is there for bounce light but invisible to the camera and to glossy rays. The shadow pass sees
only the bench, as a **shadow catcher**: the instrument is invisible to the camera but still casts
shadows, the rim is off, and a high, broad overhead source (1.2 m square at 2 m, irradiance 3 x the
lamp's on the bench) turns the lamp's offset cast shadow into a footprint-centred contact shadow. The
catcher's shadow amount becomes alpha (`min(0.82, 1.15 x (1 - s)^0.85)`), tinted **#040D0E** (dark
petrol, the live contact shadow's colour, never grey), and faded to exactly 0 over the outer 5 % of the
frame. RGB is straight (unpremultiplied) and empty pixels are fully transparent.

## Matching the live scene

The hero crossfades from `poster-exploded.webp` into the live three.js frame, so these are the
numbers that keep the two in step (`src/scene.ts`, `src/three-studio.ts`):

- Camera: `POSTER` in `scene.ts` already matches; `solvePoster()` lands within 0.21 px of the poster.
  The solved target and distance above can be used directly instead.
- Key: the posters' lamp is at live azimuth -0.524 rad, elevation 0.838 rad (`LAMP` is currently
  -0.92 / 0.78, i.e. further round to the side, which leaves the front faces and the pucks dark).
- Rim: same azimuth as the live rim (158°); the posters keep it lower (18°) so it rims edges.
- Reflections: the live environment has the fill and top lobes; the posters add a back-left lobe
  (live azimuth -108.5°, elevation -8°, `#D2CCBE` x 0.55, k 3) so the dispatch frame's left face reads
  as silver, and warm the fill to `#D9D2C2` x 0.8 so brass front faces mirror brass, not olive.
- Status lamp and pucks: posters show `LAMP_OK` (assembled) and `LAMP_OFF` (exploded), pucks unlit.
- The top cap is petrol anodised, not brass: copy that names a "brass cover" is out of date.

## Verify

```bash
.blender-venv/bin/python blender/verify_glb.py
```

Last run: `VERIFY OK: names, hierarchy, explode extras, materials (msg, lamp), meshopt + quantized glTF
decodes, mask UVs, textures present, triangle and download budgets.` (budgets: GLB 760 kB, high-tier
download 1.2 MB, 66 k unique triangles.)
