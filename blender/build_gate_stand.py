#!/usr/bin/env python3
"""
The gate's stand: one of the two cast uprights that carry the big ring's pivots (the site stands
the same upright on both sides). Generated from an empty scene with bpy + bmesh: no external
assets, no lettering.

  head    the top of the column and the bearing it ends in: a neck of the column's I-section
          flaring into a table, a split bearing block on it (the lower half cast on, the cap
          held down by two hex bolts on washers, an oiler on its crown), a brass bush and the
          pivot pin toward the ring, a brass end cover with three screws on the outside.
  shaft   the column between: a cast I-section (flanges toward the ring and away from it, the
          web recessed between them, rounded edges, filleted roots) that tapers from the neck to
          the foot, with three stiffening ribs a side in the web's recess. It is the only part
          that is stretched: the site scales it along its height to reach the floor.
  foot    the column's root: the I-section flares through a fillet into a cast base plate
          (foot line, rounded edge) held down by six studs with hex nuts on washers.

The UV layout, the mask bake (R occlusion, G curvature) and the GLB compression are the
instrument's (blender/build_instrument.py); the small builders are the timeline's
(blender/build_timeline.py). The site surfaces the model by material name
(src/world/objects/surface.ts) and stands it under the gate (src/world/objects/portal.ts).

Usage (from the repo root):
    .blender-venv/bin/python blender/build_gate_stand.py                # model, UVs, mask bake (2048, 24 spp)
    .blender-venv/bin/python blender/build_gate_stand.py --bake-size 1024 --bake-spp 8   # quick look
    .blender-venv/bin/python blender/build_gate_stand.py --no-bake      # model only (same UV layout)
    .blender-venv/bin/python blender/build_gate_stand.py --preview /abs.png [--view rest|head|foot]

Outputs: public/models/gate-stand.glb (meshopt-compressed), public/models/gate-stand/mask-2k.webp,
mask-1k.webp. The gate's own units. glTF frame: Y up, +X away from the ring, the pivot's axis is
the x axis; the upright is the same front and back, so the other side is this one turned half
round the vertical.

Nodes (every one a root at the origin)
--------------------------------------
head    origin on the pivot's axis, 4.86 units from the ring's centre; it ends `neck` below it.
shaft   origin at its top (the head's lower end); `length` tall as modelled. Scale its y.
foot    origin on the floor under the pivot; `height` tall, where the shaft's lower end sits.
Extras: head.neck, shaft.length, foot.height. Nothing of the upright is nearer the ring's centre
than 4.70 units.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import build_instrument as B  # noqa: E402
import build_timeline as T  # noqa: E402

GLB_PATH = ROOT / "public" / "models" / "gate-stand.glb"
MASK_DIR = ROOT / "public" / "models" / "gate-stand"
GLB_BUDGET = 90_000      # bytes, meshopt-compressed
MASK_BUDGET = 110_000    # the 2k mask
TRI_BUDGET = 8_500
SCALE = 24.0             # model units per real metre: the bake's probe distances and the site's detail tile
USED = ("petrol", "brass")

# ============================================================================ dimensions (gate units)
# Blender frame while building: X = away from the ring (0 on the pivot, 4.86 from the ring's
# centre), Y = depth (the upright is symmetric in it), Z = height (0 on the pivot's axis).
PIVOT = 4.86
X_IN = -0.10                        # the column's face toward the ring: plumb, 4.76 from the centre
NECK = 0.90                         # the head ends this far below the pivot
LENGTH = 8.0                        # the shaft as modelled (the site stretches it by 0.8 to 1.3)
HEIGHT = 0.60                       # the foot, floor to the shaft
# The I-section where the shaft begins (A) and where it ends (B): width, half depth, flange, web, radii.
SEC_A = dict(w=0.46, d=0.24, tf=0.10, tw=0.09, r=0.028, root=0.075)
SEC_B = dict(w=0.92, d=0.42, tf=0.16, tw=0.14, r=0.045, root=0.150)
BLOCK_X0, BLOCK_X1, BLOCK_D = -0.13, 0.36, 0.42
BLOCK_Z0 = -0.34
PLATE_W, PLATE_D, PLATE_T = 1.90, 1.70, 0.20
PLATE_X = X_IN + SEC_B["w"] / 2


def lerp(a, b, t):
    return a + (b - a) * t


def section(t):
    """The I-section (x, y), counter-clockwise, t of the way from A to B: every corner rounded,
    the four roots filleted. The same point count at every t."""
    s = {k: lerp(SEC_A[k], SEC_B[k], t) for k in SEC_A}
    x0, x1, d, tf, hw = X_IN, X_IN + s["w"], s["d"], s["tf"], s["tw"] / 2
    corners = [(x0, -d, s["r"]), (x0 + tf, -d, s["r"]), (x0 + tf, -hw, s["root"]), (x1 - tf, -hw, s["root"]),
               (x1 - tf, -d, s["r"]), (x1, -d, s["r"]), (x1, d, s["r"]), (x1 - tf, d, s["r"]),
               (x1 - tf, hw, s["root"]), (x0 + tf, hw, s["root"]), (x0 + tf, d, s["r"]), (x0, d, s["r"])]
    out, n = [], len(corners)
    for i, (px, py, r) in enumerate(corners):
        p = Vector((px, py))
        u = (Vector(corners[i - 1][:2]) - p).normalized()
        w = (Vector(corners[(i + 1) % n][:2]) - p).normalized()
        half = math.acos(max(-1.0, min(1.0, u.dot(w)))) / 2
        c = p + (u + w).normalized() * (r / math.sin(half))
        a0 = math.atan2((p + u * (r / math.tan(half)) - c).y, (p + u * (r / math.tan(half)) - c).x)
        a1 = math.atan2((p + w * (r / math.tan(half)) - c).y, (p + w * (r / math.tan(half)) - c).x)
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi          # the short way round
        seg = 3
        out += [(c.x + r * math.cos(a0 + da * k / seg), c.y + r * math.sin(a0 + da * k / seg)) for k in range(seg + 1)]
    return out


def grown(pts, d):
    return T.offset_poly(pts, -d)


def finish(name, parts):
    ob = B.join(parts[0], parts[1:])
    ob.name = name
    ob.data.name = name + "_geo"
    B.tidy_materials(ob)
    T.chop(ob, 2.2)
    return B.weighted(ob)


# ============================================================================ parts
def build_head(M):
    c = 0.014
    parts = []
    # the neck: the column's section, flaring through a fillet into the table
    zt = BLOCK_Z0 - 0.06
    # (it meets the table square, on a short collar: no feather edge for the bake to read as wear)
    rings = [(zt + 0.004, grown(section(0.0), 0.06)), (zt - 0.045, grown(section(0.0), 0.06)),
             (zt - 0.061, grown(section(0.0), 0.03)), (zt - 0.085, grown(section(0.0), 0.008)),
             (zt - 0.110, section(0.0)), (-NECK, section(0.0))]
    parts.append(B.crisp(B.loft("neck", rings, "Z", mat=M["petrol"], cap0=False, cap1=False), 35.0))
    parts.append(T.cbox("table", BLOCK_X0 - 0.02, BLOCK_X1 + 0.03, -BLOCK_D - 0.04, BLOCK_D + 0.04, zt, BLOCK_Z0, 0.014, M["petrol"]))

    def slab(name, outline):                # a block's profile (y, z) run along the pivot's axis
        rr = [(BLOCK_X0, T.offset_poly(outline, c)), (BLOCK_X0 + c, outline), (BLOCK_X1 - c, outline),
              (BLOCK_X1, T.offset_poly(outline, c))]
        return B.crisp(B.loft(name, rr, "X", mat=M["petrol"]), 35.0)

    k = 0.03
    lower = [(-BLOCK_D + k, BLOCK_Z0 - 0.002), (BLOCK_D - k, BLOCK_Z0 - 0.002), (BLOCK_D, BLOCK_Z0 + k), (BLOCK_D, -0.022),
             (BLOCK_D - 0.016, -0.006), (-BLOCK_D + 0.016, -0.006), (-BLOCK_D, -0.022), (-BLOCK_D, BLOCK_Z0 + k)]
    parts.append(slab("block", lower))
    # the cap: two ears for the bolts, a crown over the journal; a parting gap under it
    ear, rc = 0.15, 0.315
    a0 = math.asin(ear / rc)
    crown = [(rc * math.cos(a0 + (math.pi - 2 * a0) * i / 12), rc * math.sin(a0 + (math.pi - 2 * a0) * i / 12)) for i in range(13)]
    upper = [(-BLOCK_D + 0.016, 0.006), (BLOCK_D - 0.016, 0.006), (BLOCK_D, 0.022), (BLOCK_D, ear - 0.02), (BLOCK_D - 0.02, ear)] + \
        crown + [(-BLOCK_D + 0.02, ear), (-BLOCK_D, ear - 0.02), (-BLOCK_D, 0.022)]
    parts.append(slab("cap", upper))
    xm = (BLOCK_X0 + BLOCK_X1) / 2
    for s in (-1, 1):                       # the cap bolts: a hex head on a washer on each ear
        at = Matrix.Translation((xm, s * (BLOCK_D - 0.045), ear))
        parts.append(T.move(T.washer("washer", 0.062, 0.012, M["brass"]), at))
        parts.append(T.move(T.hex_nut("bolt", 0.078, 0.046, M["brass"]), at @ Matrix.Translation((0.0, 0.0, 0.012))))
    oiler = B.lathe("oiler", [(0.034, rc - 0.006), (0.034, rc + 0.014), (0.022, rc + 0.022), (0.022, rc + 0.050),
                              (0.030, rc + 0.056), (0.030, rc + 0.070), (0.024, rc + 0.076), (0.0, rc + 0.076)], 12,
                    M["brass"], center=(xm, 0.0, 0.0), cap0=False)
    parts.append(B.crisp(oiler, 35.0))
    # toward the ring: the bush's flange and the pivot pin; outside: the end cover and its screws
    bush = B.lathe("bush", [(0.150, BLOCK_X0 + 0.004), (0.150, BLOCK_X0 - 0.016), (0.140, BLOCK_X0 - 0.025),
                            (0.078, BLOCK_X0 - 0.025)], 28, M["brass"], "X", cap0=False, cap1=False)
    pin = B.lathe("pin", [(0.070, BLOCK_X0 - 0.020), (0.070, BLOCK_X0 - 0.215), (0.060, BLOCK_X0 - 0.225),
                          (0.0, BLOCK_X0 - 0.225)], 20, M["brass"], "X", cap0=False)
    cover = B.lathe("cover", [(0.215, BLOCK_X1 - 0.004), (0.215, BLOCK_X1 + 0.022), (0.200, BLOCK_X1 + 0.036),
                              (0.110, BLOCK_X1 + 0.036), (0.102, BLOCK_X1 + 0.028), (0.054, BLOCK_X1 + 0.028),
                              (0.046, BLOCK_X1 + 0.036), (0.0, BLOCK_X1 + 0.036)], 28, M["brass"], "X", cap0=False)
    parts += [B.crisp(bush, 35.0), B.crisp(pin, 35.0), B.crisp(cover, 35.0)]
    for i in range(3):
        a = math.radians(90.0 + 120.0 * i)
        parts.append(T.cap_screw(M, 0.019, Matrix.Translation((BLOCK_X1 + 0.036, 0.158 * math.cos(a), 0.158 * math.sin(a)))
                                 @ T.FACE_X[1], M["brass"]))
    ob = finish("head", parts)
    ob["neck"] = NECK
    return ob


def build_shaft(M):
    n = 8
    rings = [(-LENGTH * i / n, section(i / n)) for i in range(n + 1)]
    parts = [B.crisp(B.loft("shaft", rings, "Z", mat=M["petrol"], cap0=False, cap1=False), 35.0)]
    for z in (-2.0, -4.0, -6.0):            # ribs across the web's recess, front and back
        s = {k: lerp(SEC_A[k], SEC_B[k], -z / LENGTH) for k in SEC_A}
        x0, x1 = X_IN + s["tf"] - 0.02, X_IN + s["w"] - s["tf"] + 0.02
        for sy in (-1, 1):
            parts.append(T.cbox("rib", x0, x1, sy * (s["tw"] / 2 - 0.02), sy * (s["d"] - 0.06), z - 0.04, z + 0.04, 0.016,
                                M["petrol"]))
    ob = finish("shaft", parts)
    ob["length"] = LENGTH
    return ob


def build_foot(M):
    top = PLATE_T
    fil = 0.13
    pad = 0.05      # the fillet ends on a short pad, square to the plate: no feather edge for the bake to read as wear
    rings = [(HEIGHT, section(1.0)), (top + pad + fil, section(1.0))]
    rings += [(top + pad + fil * (1 - math.sin(a)), grown(section(1.0), fil * (1 - math.cos(a))))
              for a in (math.pi / 6, math.pi / 3, math.pi / 2)]
    rings.append((top - 0.01, grown(section(1.0), fil)))
    parts = [B.crisp(B.loft("root", rings, "Z", mat=M["petrol"], cap0=False, cap1=False), 35.0)]
    prof = [(0.0, 0.014), (0.016, 0.0), (0.040, 0.0), (0.046, 0.007), (0.052, 0.0), (top - 0.034, 0.0), (top - 0.016, 0.005),
            (top - 0.004, 0.018), (top, 0.036)]
    plate = B.ring_slab("plate", PLATE_W, PLATE_D, 0.22, prof, 5, M["petrol"], cx=PLATE_X, cap0=False)
    parts.append(B.crisp(plate, 35.0))
    spots = [(sx * 0.77, 0.0) for sx in (-1, 1)] + [(sx * 0.72, sy * 0.64) for sx in (-1, 1) for sy in (-1, 1)]
    for x, y in spots:                      # six studs: a washer, a hex nut, the stud's chamfered end
        at = Matrix.Translation((PLATE_X + x, y, top))
        parts.append(T.move(T.washer("washer", 0.112, 0.020, M["brass"]), at))
        parts.append(T.move(T.hex_nut("nut", 0.150, 0.084, M["brass"], hole=0.040), at @ Matrix.Translation((0.0, 0.0, 0.020))))
        stud = B.lathe("stud", [(0.042, 0.100), (0.042, 0.140), (0.032, 0.152), (0.0, 0.152)], 12, M["brass"], cap0=False)
        parts.append(T.move(B.crisp(stud, 35.0), at))
    ob = finish("foot", parts)
    ob["height"] = HEIGHT
    return ob


# ============================================================================ scene
ORDER = ("head", "shaft", "foot")
TEXELS = {"shaft": 0.8}     # long and plain: it gives texels to the head and the foot


def build_scene():
    B.reset_scene()
    M = T.make_materials()
    nodes = dict(head=build_head(M), shaft=build_shaft(M), foot=build_foot(M))
    bpy.context.view_layer.update()
    # nothing nearer the ring's centre than 4.70 units (the gimbal's ring and its beads sweep 4.67)
    near = min(math.hypot(PIVOT + v.co.x, v.co.z) for v in nodes["head"].data.vertices
               if math.hypot(v.co.y, v.co.z) > 0.08)       # the pin, on the pivot's axis, is the pivot itself
    assert near >= 4.70, f"the head comes within {near:.3f} of the ring's centre"
    return dict(nodes=nodes, M=M, tris={k: B.tri_count(o) for k, o in nodes.items()}, near=near)


def export_glb(sd, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)
    for ob in bpy.context.scene.objects:
        ob.select_set(ob in sd["nodes"].values())
    plain = Path(tempfile.mkdtemp(prefix="gate-stand-glb-")) / "plain.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(plain), export_format="GLB", use_selection=True, export_extras=True,
        export_yup=True, export_apply=True, export_texcoords=True, export_normals=True,
        export_tangents=False, export_vertex_color="NONE", export_attributes=False,
        export_materials="EXPORT", export_image_format="NONE", export_cameras=False,
        export_lights=False, export_animations=False, export_skins=False, export_morph=False,
        export_draco_mesh_compression_enable=False, export_meshopt_compression_enable=False,
        export_use_gltfpack=False,
    )
    logging.disable(logging.NOTSET)
    return B.pack_glb(plain, path), plain.stat().st_size


def check(path: Path, sd):
    gj, size = B.read_glb_json(path)
    names = [n.get("name") for n in gj.get("nodes", [])]
    mats = [m["name"] for m in gj.get("materials", [])]
    prims = {m["name"]: len(m["primitives"]) for m in gj.get("meshes", [])}
    acc = gj["accessors"]
    tris = sum(acc[p["indices"]]["count"] // 3 for m in gj["meshes"] for p in m["primitives"])
    problems = []
    if size > GLB_BUDGET:
        problems.append(f"size {size} > {GLB_BUDGET}")
    if tris > TRI_BUDGET:
        problems.append(f"{tris} triangles > {TRI_BUDGET}")
    problems += [f"missing node {n}" for n in ORDER if n not in names]
    problems += [f"missing material {m}" for m in USED if m not in mats]
    problems += [f"unexpected material {m}" for m in mats if m not in USED]
    if gj.get("images") or gj.get("textures"):
        problems.append("textures present")
    if not all("TEXCOORD_0" in p["attributes"] for m in gj.get("meshes", []) for p in m["primitives"]):
        problems.append("a primitive without UVs")
    print(f"[glb] {path}  {size} bytes ({size / 1024:.1f} KiB)  primitives={prims} ext={gj.get('extensionsUsed', [])}")
    print(f"[tris] {tris}: {sd['tris']}; nearest the ring's centre {sd['near']:.3f}")
    if problems:
        print("[check] FAILED: " + "; ".join(problems))
        return False
    print("[check] OK: nodes, materials, UVs everywhere, no embedded textures, size and triangle budgets.")
    return True


def stage(sd):
    """Stand the upright on the floor at its modelled height (for the bake and the preview)."""
    n = sd["nodes"]
    n["foot"].location = (0.0, 0.0, 0.0)
    n["shaft"].location = (0.0, 0.0, HEIGHT + LENGTH)
    n["head"].location = (0.0, 0.0, HEIGHT + LENGTH + NECK)
    bpy.context.view_layer.update()


TOP = HEIGHT + LENGTH + NECK
VIEWS = {  # camera, aim, vertical field of view
    "rest": ((-7.0, -21.0, 6.0), (0.3, 0.0, 4.8), 28.0),
    "head": ((-1.5, -3.4, TOP + 0.9), (0.1, 0.0, TOP - 0.25), 30.0),
    "foot": ((-2.2, -4.6, 1.9), (0.35, 0.0, 0.35), 30.0),
}


def render_preview(sd, out: Path, view: str, samples=32):
    stage(sd)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 800, 600
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.07, 0.075, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sc.world = world
    T.cbox("floor", -60, 60, -60, 60, -0.02, 0.0, 0.0, sd["M"]["petrol"])
    pos, aim, fov = VIEWS[view]
    target = Vector(aim)
    cam_d = bpy.data.cameras.new("cam")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.angle_y = math.radians(fov)
    cam_d.clip_start, cam_d.clip_end = 0.05, 500.0
    cam = B.link(bpy.data.objects.new("cam", cam_d))
    cam.location = pos
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    def area(name, loc, power, size, col):
        d = bpy.data.lights.new(name, "AREA")
        d.energy, d.size, d.color = power, size, col
        ob = B.link(bpy.data.objects.new(name, d))
        ob.location = loc
        ob.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    area("key", (-9.0, -10.0, 18.0), 26000.0, 6.0, (1.0, 0.888, 0.768))
    area("rim", (10.0, 12.0, 8.0), 12000.0, 8.0, (0.72, 0.86, 0.95))
    area("fill", (9.0, -10.0, 3.0), 3000.0, 9.0, (0.85, 0.82, 0.76))
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="PNG", help="render an 800 px Cycles still (32 samples, 2 threads) instead of exporting")
    ap.add_argument("--view", default="rest", choices=sorted(VIEWS))
    ap.add_argument("--no-bake", action="store_true", help="keep the mask on disk (only valid while the UV layout is unchanged)")
    ap.add_argument("--bake-size", type=int, default=2048)
    ap.add_argument("--bake-spp", type=int, default=24)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scratch", type=Path, default=None, help="where to keep the bake's PNG source")
    args = ap.parse_args(argv)
    t0 = time.time()
    sd = build_scene()
    n = sd["nodes"]
    print(f"[build] {time.time() - t0:.1f}s  triangles {sd['tris']}")
    if args.preview:
        render_preview(sd, Path(args.preview), args.view)
        return 0
    targets = [n[k] for k in ORDER]
    B.unwrap(targets, args.bake_size)
    T.reweigh(targets, args.bake_size, TEXELS, "foot", fit=0.85)
    size, raw = export_glb(sd, GLB_PATH)
    print(f"[export] {size} bytes ({raw} before compression)")
    ok = check(GLB_PATH, sd)
    if not args.no_bake:
        stage(sd)
        B.bake_mask_set(targets, args.bake_size, args.bake_spp, MASK_DIR, threads=args.threads,
                        scratch=args.scratch, scale=SCALE)
    mask = (MASK_DIR / "mask-2k.webp").stat().st_size if (MASK_DIR / "mask-2k.webp").exists() else 0
    print(f"[done] {time.time() - t0:.1f}s  GLB {size} bytes (budget {GLB_BUDGET}), 2k mask {mask} bytes (budget {MASK_BUDGET})")
    if mask > MASK_BUDGET:
        print("[bake] the 2k mask is over its budget")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
