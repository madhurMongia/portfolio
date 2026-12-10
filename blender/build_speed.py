#!/usr/bin/env python3
"""
The speed station ("Twenty minutes, then seven seconds"): two lanes on one time axis, one metre
to the second, machined in the hero instrument's family. Generated from an empty scene with
bpy + bmesh: no external assets.

  new lane   a linear-motor track seven metres long: a petrol plinth, an extruded aluminium bed
             with T-slots on top and along both sides, satin brass deck plates (one to the
             second, countersunk screws), a brass wear strip each side, stator coils in the
             centre channel under a clear cover, rubber buffers at both ends, and the finish
             gate: a chamfered portal frame with a brass liner and bezel, the two rails of a
             light curtain, a sill, and the rail its lit "7 s" stands on.
  old lane   real rails (foot, web, head) on pressed sleepers, a tie to the second, with clips
             and bolts, fishplates at the rail joints, a slide rail down the middle for the
             records, on a jointed bed; a hoop on a wider sleeper every ten seconds, a slim
             portal every minute; an apron with a deck plate, a stop and the slot a record
             leaves the stack through.
  records    a chamfered tile with an index notch.

The model carries no lettering: the lit numerals are the site's (src/world/objects/speedTunnel.ts).

The UV layout, the mask bake (R occlusion, G curvature) and the GLB compression are the
instrument's (blender/build_instrument.py); the site surfaces the model by material name
(src/world/objects/surface.ts) and instances the prototypes.

Usage (from the repo root):
    .blender-venv/bin/python blender/build_speed.py                     # model, UVs, mask bake (2048, 32 spp)
    .blender-venv/bin/python blender/build_speed.py --bake-size 1024 --bake-spp 8    # quick look
    .blender-venv/bin/python blender/build_speed.py --no-bake           # model only (same UV layout)
    .blender-venv/bin/python blender/build_speed.py --preview /abs.png [--view rest|gate|bed|rail|tile]

Outputs: public/models/speed.glb (meshopt-compressed), public/models/speed/mask-2k.webp,
mask-1k.webp. World scale, metres. glTF frame: Y up, front toward +Z, origin on the shared start
line between the lanes, y = 0 the running surface, the hall floor at y = -0.35. The old lane runs
down x = -3.2, the new one down x = +2.5, both toward -Z.

Nodes (every one a root)
------------------------
lane        everything that stands once: the new lane, its gate, the start line, the old lane's
            apron. Materials petrol, silver, brass, rubber.
cover       the clear cover over the stator coils (material glass).
far         the old lane past sixty metres: bed, rails, the rail along the hoops' crowns. Its
            local x is scaled by 32 (so its far end keeps millimetres); it reads one neutral
            texel of the mask. Materials petrol, silver.
old_near    ten metres of the old lane (prototype: origin on the lane's axis at the segment's
            near end): bed, rails, slide rail, nine sleepers with clips, fishplates.
            Materials petrol, silver.
rib         the hoop every ten seconds on its wide sleeper (prototype; silver).
gate        the portal every minute (prototype; petrol).
record      the record tile, 0.14 m (prototype); record_lo the same without its notch.

`lane`, `cover`, `far`, `old_near`, `rib` and `gate` are turned a quarter about the vertical:
their local +x runs down the lane (glTF -z) and local +z is the world's +x, so the site's
brushed finish, which runs along a mesh's own x, runs along the lanes. An instance of a
prototype is placed with the node's own rotation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy  # noqa: E402  (must precede bmesh/mathutils when bpy is used as a module)
import bmesh  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import build_instrument as B  # noqa: E402  (builders with UVs, unwrap, mask bake, meshopt packing)

GLB_PATH = ROOT / "public" / "models" / "speed.glb"
MASK_DIR = ROOT / "public" / "models" / "speed"
GLB_BUDGET = 260_000     # bytes, meshopt-compressed
MASK_BUDGET = 160_000    # the 2k mask
TRI_BUDGET = 31_000      # the near lanes and the gate as drawn (prototypes times their near instances)
SCALE = 12.0             # model units per real metre: the bake's probe distances and the site's detail tile

PALETTE = {"petrol": "#102B2C", "silver": "#BFC9C2", "brass": "#C8AD71", "ink": "#16292A"}

# The same factors as blender/build_instrument.py; the site swaps them by name anyway.
MATERIALS = {
    "petrol": dict(hex=PALETTE["petrol"], metallic=0.35, roughness=0.38),
    "silver": dict(hex=PALETTE["silver"], metallic=1.0, roughness=0.30),
    "brass":  dict(hex=PALETTE["brass"], metallic=1.0, roughness=0.40),
    "rubber": dict(hex="#101A1A", metallic=0.0, roughness=0.85),
    "glass":  dict(hex="#FFFFFF", metallic=0.0, roughness=0.03),
}

# ============================================================================ dimensions (m)
# Blender frame while building: X = across (the world's x), Y = s, the distance down the lane
# (glTF -z: one metre is one second), Z = height over the running surface.
X0, X1 = -3.2, 2.5          # old lane, new lane
BASE = -0.35                # the hall floor
AFTER, BEFORE = 7.0, 1200.0
SEG = 10.0                  # one old_near prototype
NEAR = 100.0                # the old lane is built from prototypes this far, then `far`
FAR_K = 32.0                # far's local x scale
QUARTER = math.pi / 2

# --- new lane (x relative to X1)
PLINTH_W, PLINTH_Z1 = 1.62, -0.20       # half width, top
REAR, APRON = -2.34, -2.16              # the plinth's rear edge, the bed's rear end
EXT_W = 1.38                            # the extrusion's half width
DECK_A, DECK_B, DECK_T = 0.27, 1.01, 0.02   # a deck plate: inner edge, outer edge, thickness
STRIP_A, STRIP_B, STRIP_H = 1.04, 1.16, 0.09  # a wear strip: inner face, outer face, top
CHAN_W, CHAN_Z = 0.24, -0.16            # the coil channel's half width and floor
COILS = 26
GATE_S0, GATE_S1 = 7.0, 7.44            # the gate's front and back faces
GATE_W, GATE_H = 1.42, 3.0              # half the opening, its height
POST = 0.36
GATE_FOOT = -0.185                      # top of the gate's base block

# --- old lane (x relative to X0)
BED_W, BED_Z1 = 0.9, -0.05              # the bed's half width, its top
RAIL_X, RAIL_Z0, RAIL_Z1 = 0.62, -0.01, 0.11
RIB_W, RIB_H = 1.05, 4.2                # a hoop: its posts' centres, its crown
MIN_W, MIN_H = 1.3, 4.6                 # a minute portal: its posts' centres, the underside of its lintel

TOK = 0.14                              # one record


# ============================================================================ small builders
def cbox(name, x0, x1, y0, y1, z0, z1, c, mat, drop=(), seg=1):
    """A box from its extents with every edge chamfered by c. `drop` names faces that are never
    seen ("-z", "+y" ...): they are removed and their edges left square."""
    lo = (min(x0, x1), min(y0, y1), min(z0, z1))
    hi = (max(x0, x1), max(y0, y1), max(z0, z1))
    bm = bmesh.new()
    B._uv(bm)       # the mask's layers, unset: a cut then keeps "laid out by the builder" to the cutter's faces
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector([lo[i] + (v.co[i] + 0.5) * (hi[i] - lo[i]) for i in range(3)])
    planes = [("xyz".index(d[1]), lo["xyz".index(d[1])] if d[0] == "-" else hi["xyz".index(d[1])]) for d in drop]

    def on(verts, p):
        return all(abs(v.co[p[0]] - p[1]) < 1e-6 for v in verts)

    if c > 0:
        edges = [e for e in bm.edges if not any(on(e.verts, p) for p in planes)]
        bmesh.ops.bevel(bm, geom=edges, offset=c, offset_type="OFFSET", segments=seg, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    dead = [f for f in bm.faces if any(on(f.verts, p) for p in planes)]
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="FACES")
    for f in bm.faces:
        f.smooth = True
    if c <= 0:                      # square edges stay hard
        for e in bm.edges:
            e.smooth = False
    return B.bm_to_obj(name, bm, mat)


def prune(ob, fn):
    """Remove the faces fn(centre, normal) picks (what nothing ever sees)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    dead = [f for f in bm.faces if fn(f.calc_center_median(), f.normal)]
    if dead:
        bmesh.ops.delete(bm, geom=dead, context="FACES")
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def under(z, tol=1e-4):
    """The faces that lie on the plane z and look down."""
    return lambda c, n: n.z < -0.9 and abs(c.z - z) < tol


def mirrored(half):
    """A closed section from its right half (listed from the bottom, up the side, in over the top)."""
    return half + [(-x, h) for (x, h) in reversed(half)]


def section(name, pts, s0, s1, mat, cx=0.0, angle=35.0, caps=(True, True)):
    """A 2D section (x, h) run down the lane from s0 to s1."""
    ring = [(cx + x, h) for x, h in pts]
    # a long run gets a middle ring, so its UV strip can be laid out in two pieces
    stops = [s0, (s0 + s1) / 2, s1] if 6.0 < s1 - s0 < 20.0 else [s0, s1]
    ob = B.loft(name, [(t, ring) for t in stops], "Y", mat=mat, cap0=caps[0], cap1=caps[1])
    return B.crisp(ob, angle)


def portal(W, H, R, w, hh, r, foot, seg=3, cx=0.0):
    """The outline (x, h) of a portal, counter-clockwise: outer half width W, top H, corner
    radius R; opening half width w, top hh, corner radius r; both feet at `foot`."""
    pts = [(W, foot)]
    for i in range(seg + 1):
        a = QUARTER * i / seg
        pts.append((W - R + R * math.cos(a), H - R + R * math.sin(a)))
    for i in range(seg + 1):
        a = QUARTER + QUARTER * i / seg
        pts.append((-(W - R) + R * math.cos(a), H - R + R * math.sin(a)))
    pts += [(-W, foot), (-w, foot)]
    for i in range(seg + 1):
        a = math.pi - QUARTER * i / seg
        pts.append((-(w - r) + r * math.cos(a), hh - r + r * math.sin(a)))
    for i in range(seg + 1):
        a = QUARTER - QUARTER * i / seg
        pts.append(((w - r) + r * math.cos(a), hh - r + r * math.sin(a)))
    pts.append((w, foot))
    return [(cx + x, h) for x, h in pts]


def portal_frame(name, W, H, R, w, hh, r, foot, s0, s1, c, mat, cx=0.0, seg=3, split=()):
    """A portal cut from plate s1 - s0 thick, every edge chamfered by c; nothing under its feet.
    `split` adds rings at those distances (so a hidden stretch can be removed)."""
    def at(o):
        return portal(W - o, H - o, max(R - o, 1e-4), w + o, hh + o, r + o, foot, seg, cx)
    rings = [(s0, at(c)), (s0 + c, at(0.0)), (s1 - c, at(0.0)), (s1, at(c))] if c > 0 else [(s0, at(0.0)), (s1, at(0.0))]
    rings = sorted(rings + [(t, at(0.0)) for t in split], key=lambda ring: ring[0])
    ob = B.loft(name, rings, "Y", mat=mat)
    prune(ob, under(foot))
    return B.crisp(ob, 30.0)


def buffer(parts, M, x, s, h, out, r=0.075):
    """A rubber buffer on a short stem, mounted on a face at s and pointing along `out` (+1 / -1)."""
    stem = B.lathe("stem", [(0.036, 0.0), (0.036, out * 0.07)], 10, M["silver"], "Y", center=(x, s, h),
                   cap0=False, cap1=False)
    pad = B.lathe("pad", [(r, out * 0.07), (r, out * 0.105), (r - 0.02, out * 0.12), (0.0, out * 0.12)], 12,
                  M["rubber"], "Y", center=(x, s, h))
    parts += [B.crisp(stem, 40.0), B.crisp(pad, 40.0)]


def hex_head(name, x, s, h, r, t, axis, out, mat, sides=6):
    """A bolt head (hexagon, or a square nut) standing t proud of a face, along `axis` toward `out`."""
    ob = B.lathe(name, [(r, 0.0), (r, out * t), (0.0, out * t)], sides, mat, axis, center=(x, s, h), cap0=False,
                 phase=math.pi / sides)
    return B.crisp(ob, 25.0)


def countersink(target, spots, z, M, parts):
    """Countersunk screws in a top face at height z: one exact cut for all of them, then the heads."""
    cones = [B.lathe("cone", [(0.034, 0.004), (0.012, -0.014)], 8, target.data.materials[0], "Z",
                     center=(x, s, z)) for x, s in spots]
    B.cut(target, [B.join(cones[0], cones[1:])])
    for x, s in spots:
        bm = bmesh.new()
        vs = [bm.verts.new((x + px, s + py, z - 0.003)) for px, py in B.circle(0.022, 8)]
        bm.faces.new(vs)
        parts.append(B.bm_to_obj("csk", bm, M["silver"]))


def chop(ob, limit=5.0):
    """Break the long UV strips the builders lay out (a plinth's wall is one strip round its whole
    perimeter) into pieces the packer can place: faces move apart by the cell their centre is in."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    uvl = bm.loops.layers.uv.get(B.UV_NAME)
    flag = bm.faces.layers.int.get(B.UV_FLAG)
    if uvl is not None and flag is not None:
        for f in bm.faces:
            if not f[flag]:
                continue
            n = len(f.loops)
            cu = math.floor(sum(l[uvl].uv.x for l in f.loops) / n / limit)
            cv = math.floor(sum(l[uvl].uv.y for l in f.loops) / n / limit)
            if cu or cv:
                for l in f.loops:
                    l[uvl].uv += Vector((cu * 64.0, cv * 64.0))
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def plinth(name, w, d, r, z0, z1, land, mat, cx, cy, grooves=(), seg=4):
    """A rounded block with a foot chamfer, a parting line and a rounded top edge, open underneath;
    its top runs `land` inward and stops there (what stands on it hides the rest)."""
    rings = [(z, B.rrect(w - 2 * i, d - 2 * i, r - i, seg, cx, cy)) for z, i in B.rings_module(z0, z1, 0.02, 0.012, grooves, 2)]
    rings.append((z1, B.rrect(w - 2 * land, d - 2 * land, 0.01, seg, cx, cy)))
    ob = B.loft(name, rings, "Z", mat=mat, cap0=False, cap1=False, seam=2 * (seg + 1))
    return B.crisp(ob, 35.0)


def _uv_area(bm, uvl):
    area = 0.0
    for f in bm.faces:
        q = [l[uvl].uv for l in f.loops]
        area += abs(0.5 * sum(q[i].x * q[(i + 1) % len(q)].y - q[(i + 1) % len(q)].x * q[i].y for i in range(len(q))))
    return area


def repack(objs, size, weight):
    """A second pass over the instrument's layout. Every island is turned square to the texel
    grid (its longest edge upright); what is only ever seen from far off (the old lane's bed,
    the hoops, the minute portal) or from behind (faces that look down the lane, away from every
    camera) gives its texels to what the camera stops beside: weight(node, material) scales that
    node's islands of that material. Then the layout is packed again, with whichever of
    Blender's packers fills the square best."""
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    for o in objs:
        bm = bmesh.from_edit_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        bm.verts.index_update()
        uvl = bm.loops.layers.uv.verify()
        names = [m.name for m in o.data.materials]
        turned = abs(o.rotation_euler.z) > 1e-3
        for isl in B._uv_islands(bm, uvl):
            k = weight(o.name, names[isl[0].material_index])
            if turned and all(f.normal.x > 0.7 for f in isl):      # local +x is down the lane
                k *= 0.4
            loops = [l for f in isl for l in f.loops]
            c = sum((l[uvl].uv for l in loops), Vector((0.0, 0.0))) / len(loops)
            edge = max(((l.link_loop_next[uvl].uv - l[uvl].uv) for l in loops), key=lambda d: d.length_squared)
            turn = Matrix.Rotation(QUARTER - math.atan2(edge.y, edge.x), 2)
            for l in loops:
                l[uvl].uv = c + (turn @ (l[uvl].uv - c)) * k
        bmesh.update_edit_mesh(o.data)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")

    def pack(shape):
        bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", margin_method="FRACTION", margin=6.0 / size,
                                shape_method=shape)
        return sum(_uv_area(bmesh.from_edit_mesh(o.data), bmesh.from_edit_mesh(o.data).loops.layers.uv.verify()) for o in objs)

    fills = {shape: pack(shape) for shape in ("AABB", "CONVEX", "CONCAVE")}
    best = max(fills, key=fills.get)
    if best != "CONCAVE":
        pack(best)
    bpy.ops.object.mode_set(mode="OBJECT")
    lost = 0
    for o in objs:              # every face of any size must have room in the mask
        bm = bmesh.new()
        bm.from_mesh(o.data)
        uvl = bm.loops.layers.uv.verify()
        for f in bm.faces:
            q = [l[uvl].uv for l in f.loops]
            a = abs(0.5 * sum(q[i].x * q[(i + 1) % len(q)].y - q[(i + 1) % len(q)].x * q[i].y for i in range(len(q))))
            lost += f.calc_area() > 1e-3 and a < 1e-9
            if o.name == "lane" and f.normal.z > 0.9 and f.calc_area() > 2.0 and a > 0:
                texel = 1000.0 / (math.sqrt(a / f.calc_area()) * size)
        bm.free()
    if lost:
        raise SystemExit(f"[uv] {lost} faces have no room in the mask")
    print(f"[uv] repacked ({', '.join(f'{k} {v * 100:.0f} %' for k, v in fills.items())}): {best}, "
          f"{texel:.1f} mm to the texel on the lane at {size} px")


# How much of the common texel density each node's finishes keep (see repack).
TEXELS = {("gate", "petrol"): 0.3, ("rib", "silver"): 0.5, ("old_near", "petrol"): 0.5, ("old_near", "silver"): 0.8,
          ("lane", "petrol"): 0.8, ("lane", "rubber"): 0.6}


def make_materials():
    mats = {}
    for name, s in MATERIALS.items():
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        col = B.hex_lin(s["hex"])
        bsdf.inputs["Base Color"].default_value = (*col, 1.0)
        bsdf.inputs["Metallic"].default_value = s["metallic"]
        bsdf.inputs["Roughness"].default_value = s["roughness"]
        m.use_backface_culling = True
        m.diffuse_color = (*col, 1.0)
        m.metallic = s["metallic"]
        m.roughness = s["roughness"]
        mats[name] = m
    return mats


def finish(name, parts, turn=True, k=1.0):
    """Join the parts into one node, one primitive per material, weighted normals. `turn` gives
    the node the quarter turn (its local x down the lane); k scales that local x."""
    ob = B.join(parts[0], parts[1:])
    ob.name = name
    ob.data.name = name + "_geo"
    B.tidy_materials(ob)
    chop(ob)
    if turn:
        ob.data.transform(Matrix.Diagonal((1.0 / k, 1.0, 1.0, 1.0)) @ Matrix.Rotation(-QUARTER, 4, "Z"))
        ob.rotation_euler = (0.0, 0.0, QUARTER)
        ob.scale = (k, 1.0, 1.0)
    return B.weighted(ob)


# ============================================================================ the new lane
def extrusion_half():
    """Right half of the aluminium bed's section, from the bottom up the side and in over the top."""
    w = EXT_W
    return [
        (w - 0.01, PLINTH_Z1), (w, PLINTH_Z1 + 0.01),
        # the side T-slot
        (w, -0.135), (w - 0.012, -0.135), (w - 0.012, -0.15), (w - 0.05, -0.15),
        (w - 0.05, -0.08), (w - 0.012, -0.08), (w - 0.012, -0.095), (w, -0.095),
        (w, -0.024), (w - 0.02, -0.004),
        # the top T-slot
        (1.27, -0.004), (1.27, -0.016), (1.285, -0.016), (1.285, -0.06),
        (1.215, -0.06), (1.215, -0.016), (1.23, -0.016), (1.23, -0.004),
        # the rebate the wear strip and the deck plates sit in, and the coil channel
        (1.17, -0.004), (1.17, -DECK_T), (DECK_B - 0.01, -DECK_T), (DECK_A + 0.01, -DECK_T),
        (CHAN_W, -DECK_T), (CHAN_W, CHAN_Z),
    ]


def deck(M, side):
    """One row of deck plates: a plate to the second, a milled joint between two, countersunk screws."""
    a, b = (DECK_A, DECK_B) if side > 0 else (-DECK_B, -DECK_A)

    def sec(top):
        return [(X1 + a, -DECK_T), (X1 + b, -DECK_T), (X1 + b, top - 0.005), (X1 + b - 0.005, top),
                (X1 + a + 0.005, top), (X1 + a, top - 0.005)]
    s0, s1 = APRON + 0.01, AFTER - 0.01
    rings = [(s0, sec(-0.005)), (s0 + 0.005, sec(0.0))]
    for k in range(1, int(AFTER)):
        rings += [(k - 0.016, sec(0.0)), (k - 0.007, sec(-0.009)), (k + 0.007, sec(-0.009)), (k + 0.016, sec(0.0))]
    rings += [(s1 - 0.005, sec(0.0)), (s1, sec(-0.005))]
    ob = B.loft("deck", rings, "Y", mat=M["brass"])
    prune(ob, under(-DECK_T))
    spots = []
    for k in range(int(AFTER)):
        for s in (k + (0.16 if k == 0 else 0.09), k + 0.91):
            spots += [(X1 + a + 0.07, s), (X1 + b - 0.07, s)]
    for s in (APRON + 0.1, (APRON - 0.07) / 2, -0.16):
        spots += [(X1 + a + 0.07, s), (X1 + b - 0.07, s)]
    screws = []
    countersink(ob, spots, 0.0, M, screws)
    return [B.crisp(ob, 30.0)] + screws


def build_lane(M):
    parts = []
    # --- the new lane: plinth, extruded bed, deck, wear strips, coils
    mid = (REAR + 7.2) / 2
    parts.append(plinth("plinth", PLINTH_W * 2, 7.2 - REAR, 0.10, BASE, PLINTH_Z1, PLINTH_W - EXT_W + 0.03, M["petrol"],
                        X1, mid, [(-0.275, 0.014, 0.006)]))
    ext = section("extrusion", mirrored(extrusion_half()), APRON, AFTER, M["silver"], cx=X1, caps=(False, True))
    # hidden: its underside, and the top under the deck plates
    prune(ext, lambda c, n: (n.z < -0.9 and abs(c.z - PLINTH_Z1) < 1e-4) or
          (n.z > 0.9 and abs(c.z + DECK_T) < 1e-4 and DECK_A + 0.02 < abs(c.x - X1) < DECK_B - 0.02))
    parts.append(ext)
    for side in (-1, 1):
        parts += deck(M, side)
        a, b = sorted((side * STRIP_A, side * STRIP_B))
        strip = section("strip", [(a, -DECK_T), (b, -DECK_T), (b, STRIP_H - 0.01), (b - 0.01, STRIP_H),
                                  (a + 0.01, STRIP_H), (a, STRIP_H - 0.01)], APRON + 0.01, AFTER - 0.01, M["brass"], cx=X1)
        parts.append(prune(strip, under(-DECK_T)))
        # a cap screw through the strip to every second
        for k in range(-2, int(AFTER)):
            parts.append(hex_head("strip_bolt", X1 + side * STRIP_B, k + 0.5, 0.035, 0.016, 0.012, "X", side, M["silver"]))
    # the stator: flat racetrack coils wound across the channel round dark cores, under the cover
    pitch = (AFTER - 0.24 - (APRON + 0.24)) / (COILS - 1)
    top = -0.07
    for i in range(COILS):
        s = APRON + 0.24 + pitch * i

        def track(w, d, r):
            return B.rrect(w, d, r, 3, X1, s)
        wind = B.loft("coil", [(CHAN_Z, track(0.40, 0.25, 0.09)), (top - 0.012, track(0.40, 0.25, 0.09)),
                               (top, track(0.376, 0.226, 0.078)), (top, track(0.22, 0.066, 0.03)),
                               (top - 0.012, track(0.21, 0.056, 0.025))], "Z", mat=M["brass"], cap0=False, cap1=False)
        core = B.loft("core", [(top - 0.02, track(0.21, 0.056, 0.025)), (top - 0.012, track(0.21, 0.056, 0.025))], "Z",
                      mat=M["rubber"], cap0=False)
        parts += [B.crisp(wind, 35.0), B.crisp(prune(core, lambda c, n: n.z < 0.5), 35.0)]
    # a clamp across the cover at every joint
    for k in range(1, int(AFTER)):
        parts.append(cbox("clamp", X1 - DECK_A - 0.05, X1 + DECK_A + 0.05, k - 0.022, k + 0.022, -0.006, 0.003, 0.002,
                          M["silver"], drop=("-z",)))

    # --- its two ends: a stop with buffers behind the stack, the same in the gate
    parts.append(cbox("stop", X1 - 1.45, X1 + 1.45, REAR + 0.02, APRON, PLINTH_Z1, 0.19, 0.02, M["petrol"], drop=("-z",)))
    for side in (-1, 1):
        buffer(parts, M, X1 + side * 0.55, APRON, 0.10, 1.0)
        buffer(parts, M, X1 + side * 0.55, GATE_S0 + 0.14, 0.10, -1.0)
    parts.append(cbox("dock", X1 - 1.3, X1 + 1.3, GATE_S0 + 0.14, GATE_S0 + 0.30, 0.0, 0.20, 0.012, M["petrol"], drop=("-z",)))

    # --- the finish gate
    gmid = (GATE_S0 + GATE_S1) / 2
    parts.append(B.crisp(B.ring_slab("gate_base", (GATE_W + POST + 0.17) * 2, 0.64, 0.06,
                                     B.rings_module(BASE, GATE_FOOT, 0.02, 0.012, (), 2), 3, M["petrol"],
                                     cx=X1, cy=gmid, cap0=False), 35.0))
    parts.append(cbox("sill", X1 - GATE_W + 0.06, X1 + GATE_W - 0.06, GATE_S0, GATE_S1, GATE_FOOT, 0.0, 0.008,
                      M["silver"], drop=("-z", "-x", "+x")))
    def within(c, s0, s1):
        return s0 + 1e-3 < c.y < s1 - 1e-3

    def lining(c):          # nearer the opening's wall in the frame than the liner's own inside
        return abs(c.x - X1) > GATE_W - 0.03 or c.z > GATE_H - 0.03
    frame = portal_frame("frame", GATE_W + POST, GATE_H + 0.4, 0.14, GATE_W, GATE_H, 0.05, GATE_FOOT,
                         GATE_S0, GATE_S1, 0.02, M["petrol"], cx=X1)
    # hidden: the opening's wall behind the liner, and the liner's back against it
    parts.append(prune(frame, lambda c, n: within(c, GATE_S0 + 0.02, GATE_S1 - 0.02) and
                       abs(c.x - X1) < GATE_W + 0.03 and c.z < GATE_H + 0.03))
    liner = portal_frame("liner", GATE_W, GATE_H, 0.05, GATE_W - 0.06, GATE_H - 0.06, 0.03, GATE_FOOT,
                         GATE_S0 - 0.03, GATE_S1 + 0.03, 0.008, M["brass"], cx=X1, split=(GATE_S0, GATE_S1))
    parts.append(prune(liner, lambda c, n: within(c, GATE_S0, GATE_S1) and lining(c)))
    bezel = portal_frame("bezel", GATE_W + 0.24, GATE_H + 0.24, 0.10, GATE_W + 0.03, GATE_H + 0.03, 0.05, GATE_FOOT,
                         GATE_S0 - 0.025, GATE_S0, 0.006, M["brass"], cx=X1)
    parts.append(prune(bezel, lambda c, n: n.y > 0.9))
    # a foot under each post, bolted down outside it
    for side in (-1, 1):
        x0, x1 = sorted((X1 + side * (GATE_W + 0.01), X1 + side * (GATE_W + POST + 0.11)))
        parts.append(cbox("gate_foot", x0, x1, GATE_S0 - 0.04, GATE_S1 + 0.04, GATE_FOOT, GATE_FOOT + 0.035, 0.008,
                          M["silver"], drop=("-z",)))
        for s in (GATE_S0 + 0.08, GATE_S1 - 0.08):
            parts.append(hex_head("foot_bolt", X1 + side * (GATE_W + POST + 0.055), s, GATE_FOOT + 0.035, 0.03, 0.022, "Z", 1.0,
                                  M["silver"]))
    # cap screws through the bezel
    for h in (0.45, 1.5, 2.55):
        for side in (-1, 1):
            parts.append(hex_head("bezel_bolt", X1 + side * (GATE_W + 0.135), GATE_S0 - 0.025, h, 0.03, 0.02, "Y", -1.0, M["silver"]))
    for x in (-0.9, 0.0, 0.9):
        parts.append(hex_head("bezel_bolt", X1 + x, GATE_S0 - 0.025, GATE_H + 0.135, 0.03, 0.02, "Y", -1.0, M["silver"]))
    # the light curtain's two rails, inside the opening
    for side in (-1, 1):
        x0, x1 = sorted((X1 + side * (GATE_W - 0.06), X1 + side * (GATE_W - 0.13)))
        parts.append(cbox("curtain", x0, x1, gmid - 0.06, gmid + 0.06, 0.24, GATE_H - 0.2, 0.012, M["silver"],
                          drop=("+x" if side > 0 else "-x",)))
    # the rail the lit "7 s" stands on
    for side in (-1, 1):
        post = B.lathe("sign_post", [(0.04, GATE_H + 0.4), (0.04, GATE_H + 0.565)], 10, M["silver"], "Z",
                       center=(X1 + side * 0.8, gmid, 0.0), cap0=False, cap1=False)
        parts.append(B.crisp(post, 40.0))
    parts.append(cbox("sign_rail", X1 - 1.3, X1 + 1.3, gmid - 0.07, gmid + 0.07, GATE_H + 0.56, GATE_H + 0.62, 0.012, M["silver"]))

    # --- the shared start line: one bar across both lanes and the floor between them
    parts.append(cbox("start", X0 - 0.98, X1 + EXT_W - 0.02, -0.06, 0.06, BASE, 0.003, 0.003, M["silver"], drop=("-z",)))

    # --- the old lane's apron: plinth, deck plate, stop, the slot a record leaves through
    parts.append(plinth("apron", 2.5, -REAR, 0.10, BASE, BED_Z1, 0.2, M["petrol"], X0, REAR / 2, [(-0.275, 0.014, 0.006)]))
    # (a loft, so its top keeps the builder's UVs through the cut: a face with holes does not smart-project)
    def rect(o):
        return [(X0 - 1.1 + o, APRON + o), (X0 + 1.1 - o, APRON + o), (X0 + 1.1 - o, -0.07 - o), (X0 - 1.1 + o, -0.07 - o)]
    plate = B.crisp(B.loft("apron_deck", [(BED_Z1, rect(0.0)), (-0.006, rect(0.0)), (0.0, rect(0.006))], "Z",
                           mat=M["silver"], cap0=False), 30.0)
    screws = []
    countersink(plate, [(X0 + sx * 1.0, s) for sx in (-1, 1) for s in (APRON + 0.1, (APRON - 0.07) / 2, -0.17)], 0.0, M, screws)
    parts += [plate] + screws
    parts.append(cbox("old_stop", X0 - 1.12, X0 + 1.12, REAR + 0.02, APRON, BED_Z1, 0.20, 0.015, M["petrol"], drop=("-z",)))
    for side in (-1, 1):
        buffer(parts, M, X0 + side * 0.55, APRON, 0.10, 1.0)
    parts.append(portal_frame("slot", 0.34, 0.30, 0.05, 0.10, 0.19, 0.02, 0.0, -0.06, 0.12, 0.008, M["silver"], cx=X0))
    return finish("lane", parts)


def build_cover(M):
    bm = bmesh.new()
    w = CHAN_W + 0.015
    vs = [bm.verts.new(p) for p in ((X1 - w, APRON + 0.02, -0.002), (X1 + w, APRON + 0.02, -0.002),
                                    (X1 + w, AFTER - 0.02, -0.002), (X1 - w, AFTER - 0.02, -0.002))]
    bm.faces.new(vs)
    return finish("cover", [B.bm_to_obj("cover", bm, M["glass"])])


# ============================================================================ the old lane
def bed_half():
    return [(BED_W, BASE), (BED_W, BED_Z1 - 0.04), (BED_W - 0.04, BED_Z1)]


def rail_half():
    """A flat-bottomed rail: foot, web, head (right half, from the foot's edge up)."""
    z = RAIL_Z0
    return [(0.055, z), (0.055, z + 0.01), (0.02, z + 0.022), (0.012, z + 0.032), (0.012, z + 0.075),
            (0.035, z + 0.085), (0.035, RAIL_Z1 - 0.007), (0.028, RAIL_Z1)]


def sleeper(name, s, half_len, w_top, w_bot, z0, z1, mat):
    """A pressed-steel sleeper: an inverted trough across the bed with its ends pressed down."""
    def sec(k):
        top = z0 + (z1 - z0) * k
        return [(s - w_bot, z0), (s + w_bot, z0), (s + w_bot - 0.004, z0 + (top - z0) * 0.5),
                (s + w_top + 0.012, top - 0.004), (s + w_top, top), (s - w_top, top),
                (s - w_top - 0.012, top - 0.004), (s - w_bot + 0.004, z0 + (top - z0) * 0.5)]
    rings = [(-half_len, sec(0.35)), (-half_len + 0.07, sec(1.0)), (half_len - 0.07, sec(1.0)), (half_len, sec(0.35))]
    ob = B.loft(name, rings, "X", mat=mat)
    return B.crisp(prune(ob, under(z0)), 40.0)


def build_old_near(M):
    """Ten metres of the old lane, x round the lane's axis, s from 0."""
    parts = []
    half = bed_half()

    def bed_sec(inset):
        return [(x - (inset if x > 0 else -inset) * (1 if h > BASE else 0), h - (inset if abs(h - BED_Z1) < 1e-6 else 0.0))
                for x, h in mirrored(half)]
    rings = [(0.0, bed_sec(0.0))]
    for j in (2.5, 7.5):            # the bed is cast in five-metre slabs
        rings += [(j - 0.02, bed_sec(0.0)), (j - 0.008, bed_sec(0.01)), (j + 0.008, bed_sec(0.01)), (j + 0.02, bed_sec(0.0))]
    rings.append((SEG, bed_sec(0.0)))
    bed = B.loft("bed", rings, "Y", mat=M["petrol"], cap0=False, cap1=False)
    parts.append(B.crisp(prune(bed, under(BASE)), 30.0))
    for side in (-1, 1):
        rail = section("rail", mirrored(rail_half()), 0.0, SEG, M["silver"], cx=side * RAIL_X, angle=50.0, caps=(False, False))
        parts.append(prune(rail, under(RAIL_Z0)))
    slide = section("slide", [(-0.085, RAIL_Z0), (0.085, RAIL_Z0), (0.085, -0.004), (0.081, 0.0), (-0.081, 0.0), (-0.085, -0.004)],
                    0.0, SEG, M["silver"], caps=(False, False))
    parts.append(prune(slide, under(RAIL_Z0)))
    for k in range(1, int(SEG)):
        parts.append(sleeper("sleeper", float(k), 0.84, 0.09, 0.125, BED_Z1, RAIL_Z0, M["silver"]))
        for side in (-1, 1):
            for io in (-1, 1):
                x = side * RAIL_X + io * 0.062
                parts.append(cbox("clip", x - 0.022, x + 0.022, k - 0.04, k + 0.04, RAIL_Z0, RAIL_Z0 + 0.02, 0.0,
                                  M["silver"], drop=("-z",)))
                parts.append(hex_head("clip_bolt", x + io * 0.004, float(k), RAIL_Z0 + 0.02, 0.017, 0.012, "Z", 1.0, M["silver"], 4))
    # fishplates over the rail joint, four bolts each
    for side in (-1, 1):
        for io in (-1, 1):
            x = side * RAIL_X + io * 0.012
            x0, x1 = sorted((x, x + io * 0.012))
            parts.append(cbox("fishplate", x0, x1, 5.5 - 0.27, 5.5 + 0.27, RAIL_Z0 + 0.03, RAIL_Z0 + 0.078, 0.003,
                              M["silver"], drop=("+x" if io < 0 else "-x",)))
            for ds in (-0.2, -0.07, 0.07, 0.2):
                parts.append(hex_head("fish_bolt", x + io * 0.012, 5.5 + ds, RAIL_Z0 + 0.054, 0.016, 0.011, "X", float(io), M["silver"], 4))
    return finish("old_near", parts)


def build_rib(M):
    """The hoop every ten seconds on its wide sleeper: front and back faces at s = +-0.05."""
    parts = [sleeper("rib_sleeper", 0.0, RIB_W + 0.13, 0.13, 0.17, BED_Z1, RAIL_Z0, M["silver"])]
    parts.append(portal_frame("hoop", RIB_W + 0.05, RIB_H, 0.16, RIB_W - 0.05, RIB_H - 0.1, 0.08, RAIL_Z0,
                              -0.05, 0.05, 0.0, M["silver"]))
    for side in (-1, 1):
        parts.append(cbox("rib_foot", side * RIB_W - 0.085, side * RIB_W + 0.085, -0.1, 0.1, RAIL_Z0, RAIL_Z0 + 0.022,
                          0.0, M["silver"], drop=("-z",)))
    return finish("rib", parts)


def build_gate(M):
    """The portal every minute: its posts' front faces at s = -0.16, a base across the bed, the
    rail a lit numeral stands on."""
    parts = [portal_frame("minute", MIN_W + 0.12, MIN_H + 0.3, 0.10, MIN_W - 0.12, MIN_H, 0.06, BED_Z1,
                          -0.16, 0.16, 0.02, M["petrol"])]
    parts.append(cbox("minute_base", -MIN_W - 0.24, MIN_W + 0.24, -0.26, 0.26, BASE, BED_Z1, 0.02, M["petrol"], drop=("-z",)))
    for side in (-1, 1):
        parts.append(cbox("minute_post", side * 0.7 - 0.05, side * 0.7 + 0.05, -0.05, 0.05, MIN_H + 0.3, MIN_H + 0.47,
                          0.0, M["petrol"], drop=("-z", "+z")))
    parts.append(cbox("minute_rail", -1.3, 1.3, -0.07, 0.07, MIN_H + 0.46, MIN_H + 0.52, 0.012, M["petrol"]))
    return finish("gate", parts)


def build_far(M):
    """Past the prototypes: bed and rails to twenty minutes, and the rail along the hoops' crowns."""
    parts = []
    bed = section("far_bed", mirrored(bed_half()), NEAR, BEFORE, M["petrol"], cx=X0, angle=30.0, caps=(False, True))
    parts.append(prune(bed, under(BASE)))
    for side in (-1, 1):
        rail = section("far_rail", mirrored(rail_half()), NEAR, BEFORE, M["silver"], cx=X0 + side * RAIL_X, angle=50.0,
                       caps=(False, True))
        parts.append(prune(rail, under(RAIL_Z0)))
    parts.append(section("crown", [(-0.03, RIB_H), (0.03, RIB_H), (0.03, RIB_H + 0.07), (-0.03, RIB_H + 0.07)],
                         10.0, BEFORE, M["silver"], cx=X0))
    return finish("far", parts, k=FAR_K)


# ============================================================================ the record
def build_record(M, notch):
    h = TOK / 2
    ob = cbox("record" if notch else "record_lo", -h, h, -h, h, -h, h, 0.009, M["brass"])
    if notch:
        # the index notch: punched through the top edge that faces the viewer
        B.cut(ob, [cbox("notch", -0.024, 0.024, -h - 0.01, -h + 0.03, h - 0.026, h + 0.01, 0.0, M["brass"])])
        B.crisp(ob, 50.0)
    return finish(ob.name, [ob], turn=False)


# ============================================================================ scene
def build_scene():
    B.reset_scene()
    M = make_materials()
    nodes = dict(lane=build_lane(M), cover=build_cover(M), far=build_far(M), old_near=build_old_near(M),
                 rib=build_rib(M), gate=build_gate(M), record=build_record(M, True), record_lo=build_record(M, False))
    bpy.context.view_layer.update()
    tris = {k: B.tri_count(o) for k, o in nodes.items()}
    # as drawn near the camera: ten segments, nine hoops, one portal
    near = tris["lane"] + tris["cover"] + tris["far"] + tris["old_near"] * 10 + tris["rib"] * 9 + tris["gate"]
    return dict(nodes=nodes, M=M, tris=tris, near=near)


def neutral_uvs(ob):
    """A node that takes no room in the mask: every corner reads the neutral texel."""
    me = ob.data
    for l in list(me.uv_layers):
        me.uv_layers.remove(l)
    uv = me.uv_layers.new(name=B.UV_NAME)
    for d in uv.data:
        d.uv = B.NEUTRAL_UV


def export_glb(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)           # the exporter logs every primitive
    for ob in bpy.context.scene.objects:
        ob.select_set(ob.type == "MESH")
    plain = Path(tempfile.mkdtemp(prefix="speed-glb-")) / "plain.glb"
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


REQUIRED_NODES = ("lane", "cover", "far", "old_near", "rib", "gate", "record", "record_lo")
REQUIRED_MATERIALS = ("petrol", "silver", "brass", "rubber", "glass")


def check(path: Path, sd):
    gj, size = B.read_glb_json(path)
    nodes = gj.get("nodes", [])
    names = [n.get("name") for n in nodes]
    mats = [m["name"] for m in gj.get("materials", [])]
    prims = {m["name"]: len(m["primitives"]) for m in gj.get("meshes", [])}
    problems = []
    if size > GLB_BUDGET:
        problems.append(f"size {size} > {GLB_BUDGET}")
    if sd["near"] > TRI_BUDGET:
        problems.append(f"{sd['near']} triangles near the camera > {TRI_BUDGET}")
    problems += [f"missing node {n}" for n in REQUIRED_NODES if n not in names]
    problems += [f"missing material {m}" for m in REQUIRED_MATERIALS if m not in mats]
    problems += [f"unexpected material {m}" for m in mats if m not in REQUIRED_MATERIALS]
    if gj.get("images") or gj.get("textures"):
        problems.append("textures present")
    if not all("TEXCOORD_0" in p["attributes"] for m in gj.get("meshes", []) for p in m["primitives"]):
        problems.append("a primitive without UVs")
    print(f"[glb] {path}  {size} bytes ({size / 1024:.1f} KiB)  primitives={prims} ext={gj.get('extensionsUsed', [])}")
    print(f"[tris] {sd['tris']}  near the camera (lane + cover + far + 10 old_near + 9 rib + gate) = {sd['near']}")
    for n in nodes:
        r = " rot=" + str([round(v, 4) for v in n["rotation"]]) if "rotation" in n else ""
        s = " scale=" + str([round(v, 4) for v in n["scale"]]) if "scale" in n else ""
        print(f"  {n['name']:<10}{r}{s}")
    if problems:
        print("[check] FAILED: " + "; ".join(problems))
        return False
    print("[check] OK: nodes, materials, UVs everywhere, no embedded textures, size and triangle budgets.")
    return True


def stage(sd, lift=0.0):
    """Stand the prototypes where they stand in the hall (for the bake and the preview): the
    segment at the old lane's start, a hoop at ten seconds, the portal and the record apart."""
    n = sd["nodes"]
    n["old_near"].location = (X0, 0.0, lift)
    n["rib"].location = (X0, SEG, lift)
    n["gate"].location = (X0 - 4.5, -7.0, lift)        # on open floor
    n["record"].location = (-0.4, -8.0, lift + 3.0)    # in open air: its own occlusion only
    n["record_lo"].location = (0.4, -8.0, lift + 3.0)
    for k in ("lane", "cover", "far"):
        n[k].location = (0.0, 0.0, lift)
    bpy.context.view_layer.update()


VIEWS = {  # camera (x, s, h), aim (x, s, h), vertical field of view
    "rest": ((0.5, -10.0, 3.5), (0.6, 12.0, 0.6), 34.0),
    "gate": ((0.4, 1.5, 2.4), (2.6, 7.2, 1.5), 40.0),
    "bed": ((1.0, -3.6, 1.5), (2.4, 2.0, 0.0), 34.0),
    "rail": ((-1.6, -1.2, 1.1), (-3.3, 5.0, 0.0), 36.0),
    "tile": ((0.5, -9.4, 3.6), (0.0, -8.0, 3.0), 30.0),
}


def render_preview(sd, out: Path, view: str, samples=32):
    """A quick Cycles still of the model's own factors (no bakes), staged as in the hall."""
    stage(sd)
    n = sd["nodes"]
    for k in range(1, 6):                       # the rest of the near stretch
        for proto, at in ((n["old_near"], k * SEG), (n["rib"], (k + 1) * SEG)):
            if proto is n["rib"] and at >= NEAR:
                continue
            dup = B.link(bpy.data.objects.new(proto.name + str(k), proto.data))
            dup.rotation_euler, dup.location = proto.rotation_euler, (X0, at, 0.0)
    n["gate"].location = (X0, NEAR, 0.0)
    if view == "tile":
        n["gate"].location = (X0 - 4.5, -7.0, 0.0)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 800, 500
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.07, 0.075, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sc.world = world
    cbox("floor", -60, 60, -60, 140, BASE - 0.02, BASE, 0.0, sd["M"]["petrol"])
    sd["M"]["glass"].node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0
    if view != "tile":
        n["record"].location = n["record_lo"].location = (0.0, -40.0, 0.0)
    pos, aim, fov = VIEWS[view]
    target = Vector(aim)
    cam_d = bpy.data.cameras.new("cam")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.angle_y = math.radians(fov)
    cam_d.clip_start, cam_d.clip_end = 0.05, 2000.0
    cam = B.link(bpy.data.objects.new("cam", cam_d))
    cam.location = pos
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    def area(name, loc, power, size, col):
        d = bpy.data.lights.new(name, "AREA")
        d.energy, d.size, d.color = power, size, col
        ob = B.link(bpy.data.objects.new(name, d))
        ob.location = loc
        ob.rotation_euler = (Vector((1.0, 3.0, 0.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    area("key", (-7.0, -6.0, 12.0), 14000.0, 5.0, (1.0, 0.888, 0.768))
    area("rim", (9.0, 16.0, 6.0), 7000.0, 7.0, (0.72, 0.86, 0.95))
    area("fill", (8.0, -8.0, 2.0), 1500.0, 8.0, (0.85, 0.82, 0.76))
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="PNG", help="render an 800 px Cycles still (32 samples, 2 threads) instead of exporting")
    ap.add_argument("--view", default="rest", choices=sorted(VIEWS))
    ap.add_argument("--no-bake", action="store_true", help="keep the mask on disk (only valid while the UV layout is unchanged)")
    ap.add_argument("--bake-size", type=int, default=2048)
    ap.add_argument("--bake-spp", type=int, default=32)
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
    # The cover and the far lane read the mask's neutral texel; everything else is laid out.
    targets = [n[k] for k in ("lane", "old_near", "rib", "gate", "record", "record_lo")]
    B.unwrap(targets, args.bake_size)
    repack(targets, args.bake_size, lambda node, mat: TEXELS.get((node, mat), 1.0))
    neutral_uvs(n["far"])
    neutral_uvs(n["cover"])
    size, raw = export_glb(GLB_PATH)
    print(f"[export] {size} bytes ({raw} before compression)")
    ok = check(GLB_PATH, sd)
    if not args.no_bake:
        # The bake's bench is the hall floor: everything is lifted so the floor is at zero.
        stage(sd, lift=-BASE)
        scratch = args.scratch or Path(tempfile.mkdtemp(prefix="speed-bake-"))
        B.bake_mask_set(targets, args.bake_size, args.bake_spp, MASK_DIR, threads=args.threads,
                        scratch=scratch, hide=("cover",), scale=SCALE)
        # Long brushed strips hold more detail than the instrument's mask. Where the 2k file is
        # over its budget it is written again to a target size (this ImageMagick's WebP writer
        # takes no notice of -quality).
        if (MASK_DIR / "mask-2k.webp").stat().st_size > MASK_BUDGET and args.bake_size >= 2048:
            cmd = [shutil.which("convert") or "magick", str(scratch / f"mask-{args.bake_size}.png")]
            if args.bake_size > 2048:
                cmd += ["-filter", "Box", "-resize", "2048x2048"]
            cmd += ["-define", f"webp:target-size={MASK_BUDGET - 8000}", "-define", "webp:method=6",
                    "-define", "webp:use-sharp-yuv=true", str(MASK_DIR / "mask-2k.webp")]
            subprocess.run(cmd, check=True)
            print(f"[bake] 2k mask written to its budget: {(MASK_DIR / 'mask-2k.webp').stat().st_size} bytes")
    mask = (MASK_DIR / "mask-2k.webp").stat().st_size if (MASK_DIR / "mask-2k.webp").exists() else 0
    print(f"[done] {time.time() - t0:.1f}s  GLB {size} bytes (budget {GLB_BUDGET}), 2k mask {mask} bytes (budget {MASK_BUDGET})")
    if mask > MASK_BUDGET:
        print("[bake] the 2k mask is over its budget")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
