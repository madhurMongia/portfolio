#!/usr/bin/env python3
"""
The on-call station ("Got a system that only fails at 3 a.m.?"): a split-flap clock, its alarm
lamp and a pager, machined in the hero instrument's family (anodised petrol housings, glazed
porcelain flaps, brushed silver, satin brass). Generated from an empty scene with bpy + bmesh:
no external assets. Behind each window the mechanism shows: the waiting leaves fanned back from
the axle, the spool's flanges and axle, brass bushes in the window sides, a stop over the top
leaf. The cap carries a handle on two posts and the alarm lamp under a wire guard.

The UV layout, the mask bake (occlusion, curvature) and the GLB compression are the instrument's
(blender/build_instrument.py); the site surfaces the model by material name
(src/world/objects/surface.ts).

Usage (from the repo root):
    .blender-venv/bin/python blender/build_oncall.py                    # model, UVs, mask bake (2048, 32 spp)
    .blender-venv/bin/python blender/build_oncall.py --bake-size 1024 --bake-spp 8   # quick look
    .blender-venv/bin/python blender/build_oncall.py --no-bake          # model only (same UV layout)
    .blender-venv/bin/python blender/build_oncall.py --preview /abs.png # also a 640 px Cycles still

Outputs: public/models/oncall.glb (meshopt-compressed), public/models/oncall/mask-2k.webp,
mask-1k.webp. World scale: metres, oversized (the clock is 7.0 x 3.6 x 2.4 m, twenty times a
350 mm desk clock). glTF frame: Y up, front toward +Z, origin at the centre of the footprint,
y = 0 is the surface everything stands on.

Nodes
-----
clock                  plinth, housing, window sleeves, cap, snooze bar, lamp bezel, wheel, screws
  d{i}_top             i = 0..3 (H H : M M, left to right). Static upper card.
  d{i}_bottom          static lower card.
  d{i}_flap            the falling leaf.
  colon                the two brass dots (one mesh), restyled by the site so they can blink.
  lamp                 domed lens, the only user of material `lamp`; origin at its seat on the cap.
pager                  origin at the centre of its footprint on the surface, yawed 17 degrees.
  pager_screen         one quad in the display window, the only user of material `pager_screen`.

Axle convention (glTF / three.js, Y up, +Z toward the viewer)
-------------------------------------------------------------
All three parts of a digit have their origin on that digit's horizontal axle (the split line),
at the centre of the window, with no rotation. The flap stands upright above the axle at rest
(local y in [0.012, 0.90], 12 mm thick, centred on z = 0). `flap.rotation.x` from 0 to +PI makes
it fall forward (its top edge swings toward +Z, then down) until it hangs below the axle in
front of the bottom card. The static cards sit 20 mm behind the flap's plane.

UV convention (the cards and the pager screen; every other mesh carries the mask's layout)
-----------------------------------------------------------------------------------------
Blender's v-up convention; the glTF file stores v' = 1 - v, so in three.js use `1 - uv.y`.
Each half-card maps the unit square across "its half" of a digit cell, as the viewer sees it:
u = 0 at the viewer's left edge of the card, 1 at the right; v = 0 at the bottom of that half,
1 at its top. The axle is v = 0 of a top half and v = 1 of a bottom half.
  d{i}_top     front face: top half.
  d{i}_bottom  front face: bottom half.
  d{i}_flap    front face (normal +Z at rest): top half, as seen while upright;
               back face (normal -Z at rest): bottom half *as displayed once the flap has fallen*
               (so at rest its v runs 1 at the axle to 0 at the free edge, and u is not mirrored).
  The top card and the flap share one mesh; the 12 mm rim reuses the front-face mapping.
  pager_screen u left to right, v bottom to top, seen from the pager's display edge.

Extras (glTF `extras`, read as `userData` in three.js), all in the node's local glTF frame
-----------------------------------------------------------------------------------------
clock.spill = [x0, z0, x1, z1, y]   flat part of the cap top (for the lamp's light spill)
clock.card  = [width, half_height]  size of one half-card
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import struct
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

import build_instrument as B  # noqa: E402  (unwrap, mask bake, meshopt packing)

GLB_PATH = ROOT / "public" / "models" / "oncall.glb"
MASK_DIR = ROOT / "public" / "models" / "oncall"    # the baked mask lives beside the model
GLB_BUDGET = 300_000    # bytes, meshopt-compressed
TOTAL_BUDGET = 700_000  # GLB + 2k mask (the detail tile is the instrument's, shared)
SCALE = 20.0            # model units per real metre: a 350 mm desk clock, 7 m in the hall

# ============================================================================ palette / materials
PALETTE = {
    "petrol": "#102B2C",
    "porcelain": "#EDF1E8",
    "teal": "#2F5856",
    "silver": "#BFC9C2",
    "brass": "#C8AD71",
    "red": "#AF6358",
    "ink": "#16292A",
}


def srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(srgb_to_lin(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


# The same factors as blender/build_instrument.py; the site swaps them by name anyway.
MATERIALS = {
    "petrol":       dict(hex=PALETTE["petrol"], metallic=0.35, roughness=0.38),
    "porcelain":    dict(hex=PALETTE["porcelain"], metallic=0.0, roughness=0.30),
    "teal":         dict(hex=PALETTE["teal"], metallic=0.30, roughness=0.40),
    "silver":       dict(hex=PALETTE["silver"], metallic=1.0, roughness=0.30),
    "brass":        dict(hex=PALETTE["brass"], metallic=1.0, roughness=0.42),
    "ink":          dict(hex=PALETTE["ink"], metallic=0.0, roughness=0.55),
    "lamp":         dict(hex=PALETTE["red"], metallic=0.0, roughness=0.26,
                         emission=PALETTE["red"], emission_strength=0.6),
    "pager_screen": dict(hex=PALETTE["ink"], metallic=0.0, roughness=0.2),
    # The lens over the pager's display: the site draws it as reflections only.
    "glass":        dict(hex="#FFFFFF", metallic=0.0, roughness=0.03),
}

# ============================================================================ dimensions (m)
# Blender frame while building: X right, Y back (the front is -Y), Z up. The clock is built
# round its own footprint centre, the pager round its own, then both are placed (see LAYOUT).

# --- clock
PW, PD, PR = 7.00, 2.40, 0.30           # plinth footprint and corner radius
FOOT_H = 0.05
PZ1 = 0.30                              # plinth top
RIM = 0.085                             # petrol rim round the porcelain bed
HW, HD, HR = 6.40, 1.90, 0.26           # housing footprint
HZ0, HZ1 = 0.28, 3.00                   # housing (seated 20 mm into the bed)
BAND_Z1 = 3.07                          # silver seam band between housing and cap
CAP_Z1 = 3.33                           # cap top
FY = -HD / 2                            # housing front face

WW, WH, WR = 1.16, 1.90, 0.07           # window opening
ZC = (HZ0 + 0.02 + HZ1) / 2             # window centre height == axle height
CW, CH = 1.06, 0.90                     # card width, half height (axle to free edge)
CG = 0.012                              # half the split gap
CT = 0.012                              # card thickness
PAIR_GAP, COLON_GAP = 0.18, 0.60        # between windows
DIGIT_X = (-(COLON_GAP / 2 + WW * 1.5 + PAIR_GAP), -(COLON_GAP / 2 + WW / 2),
           (COLON_GAP / 2 + WW / 2), (COLON_GAP / 2 + WW * 1.5 + PAIR_GAP))
AXLE_IN = 0.14                          # axle plane behind the front face
CARD_BACK = 0.020                       # static cards behind the flap plane
RECESS = 0.36                           # window depth

SNOOZE = dict(x=-0.75, y=-0.05, w=2.70, d=0.60, r=0.14, h=0.115)
LAMP_XY = (2.30, -0.20)
LAMP_R = 0.265
KNOB = dict(y=0.16, z=1.22, r=0.30)

# --- pager (local frame: long axis X, the display edge is -Y)
BL, BD, BH, BR = 2.00, 1.20, 0.46, 0.18
SCR = dict(x=-0.28, z=0.245, w=1.00, h=0.22, r=0.045)
CLIP_X = 0.42

# --- placement (Blender XY of each footprint centre, before the whole set is re-centred)
LAYOUT = dict(clock=(0.0, 0.0), pager=(2.62, -2.52), pager_yaw=math.radians(17.0))


class LOD:
    corner = 8        # segments per 90 deg on the large rounded corners
    corner_s = 5      # pager corners
    win = 5           # window corners
    bevel = 2
    c_l = 28          # lamp
    c_m = 32          # colon dots
    c_s = 18          # screws, buttons
    c_xs = 8          # pins


# ============================================================================ scene utils
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def bm_to_obj(name, bm, mat=None):
    me = bpy.data.meshes.new(name + "_geo")
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    if mat is not None:
        me.materials.append(mat)
    return link(bpy.data.objects.new(name, me))


def bake(ob):
    """Apply all modifiers through the evaluated depsgraph (works headless)."""
    if not ob.modifiers:
        return ob
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data
    name = old.name
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)
    me.name = name
    return ob


def delete(ob):
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def cut(target, cutters):
    """Exact booleans, one cutter at a time; faces made by a cutter keep the cutter's material."""
    for c in cutters:
        m = target.modifiers.new("cut", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.solver = "EXACT"
        m.object = c
        m.material_mode = "TRANSFER"
        bake(target)
        delete(c)
    return target


def rrect_sdf(x, y, w, d, r):
    qx = abs(x) - (w * 0.5 - r)
    qy = abs(y) - (d * 0.5 - r)
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def perimeter(w, d, r, z0, z1, top=1.0, bot=0.5):
    """Edge-weight function selecting the outer top/bottom perimeter of a rounded slab (built
    round the origin)."""
    def fn(e):
        a, b = e.verts[0].co, e.verts[1].co
        if abs(rrect_sdf(a.x, a.y, w, d, r)) > 2e-5 or abs(rrect_sdf(b.x, b.y, w, d, r)) > 2e-5:
            return 0.0
        if abs(a.z - z1) < 1e-5 and abs(b.z - z1) < 1e-5:
            return top
        if abs(a.z - z0) < 1e-5 and abs(b.z - z0) < 1e-5:
            return bot
        return 0.0
    return fn


def bevel(ob, width, segments, weight_fn, angle=30.0):
    """Bevel modifier (applied), limited by bevel weight; every other edge sharper than `angle`
    is marked sharp. Harden-normals keeps flat faces flat."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.edges.layers.float.get("bevel_weight_edge") or bm.edges.layers.float.new("bevel_weight_edge")
    thr = math.radians(angle)
    for e in bm.edges:
        steep = (not e.is_manifold) or e.calc_face_angle(0.0) > thr
        w = weight_fn(e) if steep else 0.0
        e[lay] = w
        e.smooth = not (steep and w == 0.0)
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    m = ob.modifiers.new("bevel", "BEVEL")
    m.width = width
    m.segments = segments
    m.limit_method = "WEIGHT"
    m.profile = 0.5
    m.use_clamp_overlap = True
    m.harden_normals = True
    m.miter_outer = "MITER_ARC"
    m.loop_slide = True
    return bake(ob)


def crisp(ob, angle=35.0):
    """Smooth shading with sharp edges split above `angle`."""
    me = ob.data
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))
    return ob


def move(ob, dx=0.0, dy=0.0, dz=0.0):
    ob.data.transform(Matrix.Translation((dx, dy, dz)))
    return ob


def join(main, others):
    others = [o for o in others if o is not None and o != main]
    if not others:
        return main
    sel = [main] + others
    with bpy.context.temp_override(active_object=main, object=main,
                                   selected_objects=sel, selected_editable_objects=sel):
        bpy.ops.object.join()
    return main


def tidy_materials(ob):
    """Merge duplicate material slots, drop unused ones (one glTF primitive per material)."""
    me = ob.data
    idx = [0] * len(me.polygons)
    me.polygons.foreach_get("material_index", idx)
    mats = list(me.materials)
    used = set(idx)
    order, remap = [], {}
    for i, m in enumerate(mats):
        if i not in used:
            continue
        if m not in order:
            order.append(m)
        remap[i] = order.index(m)
    me.materials.clear()
    for m in order:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", [remap.get(i, 0) for i in idx])
    me.update()


def set_origin(ob, origin):
    o = Vector(origin)
    ob.data.transform(Matrix.Translation(-o))
    ob.location = o


def child_of(child, parent):
    """Parent without a parent-inverse so the glTF local transform is a clean translation."""
    bpy.context.view_layer.update()
    world = child.matrix_world.copy()
    child.parent = parent
    child.matrix_parent_inverse = Matrix.Identity(4)
    child.matrix_world = world


def tri_count(ob):
    me = ob.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


# ============================================================================ 2D outlines
def rrect(w, d, r, seg, cx=0.0, cy=0.0):
    """Rounded rectangle, CCW."""
    r = max(1e-5, min(r, w * 0.5 - 1e-5, d * 0.5 - 1e-5))
    hw, hd = w * 0.5 - r, d * 0.5 - r
    pts = []
    for sx, sy, a0 in ((1, -1, -90.0), (1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0)):
        for i in range(seg + 1):
            a = math.radians(a0 + 90.0 * i / seg)
            pts.append((cx + sx * hw + r * math.cos(a), cy + sy * hd + r * math.sin(a)))
    return pts


def circle(r, seg, cx=0.0, cy=0.0, phase=0.0):
    return [(cx + r * math.cos(phase + 2 * math.pi * i / seg),
             cy + r * math.sin(phase + 2 * math.pi * i / seg)) for i in range(seg)]


def stadium(w, h, seg, cx=0.0, cy=0.0):
    """Horizontal stadium (w > h), CCW."""
    r = h * 0.5
    hw = w * 0.5 - r
    pts = []
    for i in range(seg + 1):
        a = math.radians(-90.0 + 180.0 * i / seg)
        pts.append((cx + hw + r * math.cos(a), cy + r * math.sin(a)))
    for i in range(seg + 1):
        a = math.radians(90.0 + 180.0 * i / seg)
        pts.append((cx - hw + r * math.cos(a), cy + r * math.sin(a)))
    return pts


# ============================================================================ 3D builders
def _co(u, v, t, axis):
    if axis == "Z":
        return (u, v, t)
    if axis == "Y":
        return (u, t, v)
    return (t, u, v)


def loft(name, rings, axis="Z", mat=None, closed=False, cap0=True, cap1=True, drop_bands=()):
    """Connect rings of equal point count: rings = [(t, [(u, v), ...]), ...]. Built closed so
    normals recalculate robustly; hidden caps/bands are deleted afterwards."""
    bm = bmesh.new()
    vr = [[bm.verts.new(_co(u, v, t, axis)) for (u, v) in pts] for t, pts in rings]
    n = len(vr[0])
    pairs = list(zip(vr[:-1], vr[1:]))
    if closed:
        pairs.append((vr[-1], vr[0]))
    drop = []
    for bi, (a, b) in enumerate(pairs):
        for i in range(n):
            j = (i + 1) % n
            f = bm.faces.new((a[i], a[j], b[j], b[i]))
            if bi in drop_bands:
                drop.append(f)
    if not closed:
        f0 = bm.faces.new(vr[0][::-1])
        f1 = bm.faces.new(vr[-1])
        if not cap0:
            drop.append(f0)
        if not cap1:
            drop.append(f1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="FACES_ONLY")
    return bm_to_obj(name, bm, mat)


def lathe(name, profile, seg, mat=None, axis="Z", center=(0.0, 0.0, 0.0), closed=False, phase=0.0,
          cap0=True, cap1=True, drop_bands=()):
    """Revolve [(radius, height), ...] around an axis through `center`. Built closed, normals
    recalculated, then hidden caps / bands (band i joins profile point i and i+1) deleted."""
    cx, cy, cz = center

    def co(u, v, h):
        if axis == "Z":
            return (cx + u, cy + v, cz + h)
        if axis == "Y":
            return (cx + u, cy + h, cz + v)
        return (cx + h, cy + u, cz + v)

    bm = bmesh.new()
    rings = []
    for r, h in profile:
        if r < 1e-9:
            rings.append([bm.verts.new(co(0.0, 0.0, h))])
        else:
            rings.append([bm.verts.new(co(r * math.cos(phase + 2 * math.pi * i / seg),
                                           r * math.sin(phase + 2 * math.pi * i / seg), h))
                          for i in range(seg)])
    drop = []

    def connect(a, b, bi):
        fs = []
        if len(a) == 1 and len(b) == 1:
            return
        if len(a) == 1:
            fs = [bm.faces.new((a[0], b[i], b[(i + 1) % seg])) for i in range(seg)]
        elif len(b) == 1:
            fs = [bm.faces.new((a[i], a[(i + 1) % seg], b[0])) for i in range(seg)]
        else:
            fs = [bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i])) for i in range(seg)]
        if bi in drop_bands:
            drop.extend(fs)

    for bi, (a, b) in enumerate(zip(rings[:-1], rings[1:])):
        connect(a, b, bi)
    if closed:
        connect(rings[-1], rings[0], len(rings) - 1)
    else:
        if len(rings[0]) > 1:
            f = bm.faces.new(rings[0][::-1])
            if not cap0:
                drop.append(f)
        if len(rings[-1]) > 1:
            f = bm.faces.new(rings[-1])
            if not cap1:
                drop.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="FACES_ONLY")
    return bm_to_obj(name, bm, mat)


def slab(name, w, d, r, z0, z1, seg, mat=None):
    return loft(name, [(z0, rrect(w, d, r, seg)), (z1, rrect(w, d, r, seg))], "Z", mat=mat)


def prism(name, pts, t0, t1, axis="Z", mat=None):
    return loft(name, [(t0, pts), (t1, pts)], axis, mat=mat)


def face(name, pts3, mat, toward):
    """One flat polygon (a printed marking / a card face) whose normal points along `toward`."""
    bm = bmesh.new()
    f = bm.faces.new([bm.verts.new(p) for p in pts3])
    bm.normal_update()
    if f.normal.dot(Vector(toward)) < 0:
        f.normal_flip()
    return bm_to_obj(name, bm, mat)


def flat_ring(name, outer, inner, t, axis, mat, toward):
    """Flat band between two outlines of equal point count (a printed line, an inlaid bed)."""
    bm = bmesh.new()
    a = [bm.verts.new(_co(u, v, t, axis)) for (u, v) in outer]
    b = [bm.verts.new(_co(u, v, t, axis)) for (u, v) in inner]
    n = len(a)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.normal_update()
    tw = Vector(toward)
    for f in bm.faces:
        if f.normal.dot(tw) < 0:
            f.normal_flip()
    return bm_to_obj(name, bm, mat)


def sleeve(name, outline, t_face, out, lip, proud, depth, axis, mat):
    """A machined bezel lining an opening: `outline(offset)` is the opening grown by offset.
    `out` is the unit direction (+1 / -1 along the axis) pointing out of the face."""
    c = min(0.008, lip * 0.25)
    # chamfered outside, square inside: an inner chamfer would face the lamp along the whole sill
    prof = [(lip, t_face - out * 0.004), (lip, t_face + out * (proud - c)), (lip - c, t_face + out * proud),
            (0.0, t_face + out * proud), (0.0, t_face - out * depth)]
    rings = [(t, outline(o)) for (o, t) in prof]
    ob = loft(name, rings, axis, mat=mat, closed=True, drop_bands=(4,))
    return crisp(ob, 40.0)


def cap_screw(name, x, y, z, r, mat, ink, axis="Z", out=1.0, seg=18):
    """Socket-head cap screw with a printed hex socket; seated on a face, head along `axis`."""
    h = r * 0.55
    c = r * 0.18
    prof = [(r, -0.004 * out), (r, (h - c) * out), (r - c, h * out), (0.0, h * out)]
    if axis == "Z":
        ob = lathe(name, [(pr, z + ph) for pr, ph in prof], seg, mat, "Z", center=(x, y, 0.0), cap0=False)
        hexp = [(px, py, z + (h + 0.003) * out) for px, py in circle(r * 0.5, 6, x, y, math.radians(30))]
        hx = face(name + "hex", hexp, ink, (0, 0, out))
    else:  # axis Y: the face plane is y, the screw sits at (x, z)
        ob = lathe(name, [(pr, y + ph) for pr, ph in prof], seg, mat, "Y", center=(x, 0.0, z), cap0=False)
        hexp = [(px, y + (h + 0.003) * out, pz) for px, pz in circle(r * 0.5, 6, x, z, math.radians(30))]
        hx = face(name + "hex", hexp, ink, (0, out, 0))
    crisp(ob, 50.0)
    return [ob, hx]


def make_materials():
    mats = {}
    for name, s in MATERIALS.items():
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        col = hex_lin(s["hex"])
        bsdf.inputs["Base Color"].default_value = (*col, 1.0)
        bsdf.inputs["Metallic"].default_value = s["metallic"]
        bsdf.inputs["Roughness"].default_value = s["roughness"]
        if "emission" in s:
            bsdf.inputs["Emission Color"].default_value = (*hex_lin(s["emission"]), 1.0)
            bsdf.inputs["Emission Strength"].default_value = s.get("emission_strength", 1.0)
        m.use_backface_culling = True
        m.diffuse_color = (*col, 1.0)
        m.metallic = s["metallic"]
        m.roughness = s["roughness"]
        mats[name] = m
    return mats


# ============================================================================ clock
def window_outline(x, o=0.0):
    return rrect(WW + 2 * o, WH + 2 * o, WR + o, LOD.win, x, ZC)


def build_clock(M):
    parts = []

    # --- plinth: petrol plate with an inlaid porcelain bed (the instrument's routing bed)
    plinth = slab("plinth", PW, PD, PR, FOOT_H, PZ1, LOD.corner, mat=M["petrol"])
    bevel(plinth, 0.04, LOD.bevel, perimeter(PW, PD, PR, FOOT_H, PZ1, top=1.0, bot=0.6))
    parts.append(flat_ring("bed", rrect(PW - 2 * RIM, PD - 2 * RIM, PR - RIM, LOD.corner),
                           rrect(HW + 0.03, HD + 0.03, HR + 0.015, LOD.corner), PZ1 + 0.004, "Z",
                           M["porcelain"], (0, 0, 1)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            f = lathe("foot", [(0.0, 0.0), (0.21, 0.0), (0.22, 0.012), (0.22, FOOT_H + 0.01)],
                      LOD.c_s, M["ink"], center=(sx * 2.9, sy * 0.78, 0.0), cap1=False)
            parts.append(crisp(f, 50.0))
    # the instrument's row of milled slots, on the plinth's front face right of centre
    for i in range(8):
        x = 2.28 + i * 0.078
        z0, z1 = 0.115, 0.235
        parts.append(face("slot", [(x - 0.017, -PD / 2 - 0.003, z0), (x + 0.017, -PD / 2 - 0.003, z0),
                                   (x + 0.017, -PD / 2 - 0.003, z1), (x - 0.017, -PD / 2 - 0.003, z1)],
                          M["ink"], (0, -1, 0)))

    # --- housing: four digit windows cut into the front face, lined teal
    housing = slab("housing", HW, HD, HR, HZ0, HZ1, LOD.corner, mat=M["petrol"])
    cut(housing, [prism("win", window_outline(x, 0.012), FY - 0.05, FY + RECESS, "Y", mat=M["teal"])
                  for x in DIGIT_X])
    crisp(housing, 30.0)
    parts.append(housing)
    for x in DIGIT_X:
        parts.append(sleeve("sleeve", lambda o, x=x: window_outline(x, o), FY, -1.0, 0.055, 0.024, 0.006,
                            "Y", M["silver"]))
        # axle journals: the flap's hinge pins, between the card edge and the window wall
        for s in (-1, 1):
            j = lathe("journal", [(0.034, CW / 2 + 0.004), (0.034, WW / 2 + 0.02)], LOD.c_xs, M["silver"],
                      "X", center=(0.0, FY + AXLE_IN, ZC))
            j.data.transform(Matrix.Scale(s, 4, (1, 0, 0)))
            if s < 0:
                j.data.flip_normals()
            move(j, dx=x)
            parts.append(crisp(j, 50.0))
    for sx in (-1, 1):
        for z in (0.475, 2.815):
            parts += cap_screw("fscrew", sx * 2.78, FY, z, 0.062, M["brass"], M["ink"], axis="Y", out=-1.0)

    # --- the mechanism behind each window: what a split-flap display shows round its cards
    ay = FY + AXLE_IN
    for x in DIGIT_X:
        # the leaves waiting their turn, fanned back from the axle above and below (seen as a
        # stepped stack through the gaps over, under and beside the front cards)
        for k in range(1, 5):
            th = math.radians(2.2 * k)
            ln = CH - 0.012 * k
            y0 = ay + 0.035 + 0.008 * k
            dy, dz = math.sin(th), math.cos(th)
            ny, nz = dz * 0.004, -dy * 0.004
            for sgn in (1, -1):
                pts = [(y0 + dy * 0.03 - ny, ZC + sgn * (dz * 0.03 - nz)),
                       (y0 + dy * ln - ny, ZC + sgn * (dz * ln - nz)),
                       (y0 + dy * ln + ny, ZC + sgn * (dz * ln + nz)),
                       (y0 + dy * 0.03 + ny, ZC + sgn * (dz * 0.03 + nz))]
                if sgn < 0:
                    pts.reverse()
                parts.append(crisp(prism("fan", pts, x - CW / 2 + 0.006, x + CW / 2 - 0.006, "X", mat=M["porcelain"]), 50.0))
        # the axle through the split, and the spool's flanges in the gaps beside the cards
        rod = lathe("axle", [(0.009, -CW / 2 - 0.004), (0.009, CW / 2 + 0.004)], LOD.c_xs, M["silver"], "X",
                    center=(x, ay, ZC), cap0=False, cap1=False)
        parts.append(crisp(rod, 50.0))
        for s in (-1, 1):
            fl = lathe("flange", [(0.0, 0.0), (0.15, 0.0), (0.15, 0.012), (0.0, 0.012)], LOD.c_s, M["silver"], "X",
                       center=(x + s * (CW / 2 + 0.014) - 0.006, ay + 0.03, ZC))
            parts.append(crisp(fl, 50.0))
            # a brass bush where the axle enters the window's side
            bush = lathe("bush", [(0.036, 0.0), (0.072, 0.0), (0.072, 0.010), (0.058, 0.016), (0.036, 0.016)],
                         LOD.c_s, M["brass"], "X", center=(0.0, ay, ZC), cap0=False)
            bush.data.transform(Matrix.Scale(-s, 4, (1, 0, 0)))
            if s > 0:
                bush.data.flip_normals()
            move(bush, dx=x + s * (WW / 2 + 0.012))
            parts.append(crisp(bush, 50.0))
        # the stop that holds the top leaf upright: a sprung tab from the window's head
        zt = ZC + WH / 2 + 0.012
        tab = prism("stop", [(ay - 0.03, zt - 0.052), (ay - 0.018, zt - 0.052), (ay - 0.018, zt), (ay - 0.03, zt)],
                    x - 0.06, x + 0.06, "X", mat=M["silver"])
        parts.append(crisp(tab, 50.0))

    # --- service panel on the back: a printed outline, four screws, a row of vents
    by = HD / 2
    parts.append(flat_ring("svc", rrect(3.2, 1.6, 0.12, 4, 0.0, ZC), rrect(3.15, 1.55, 0.095, 4, 0.0, ZC),
                           by + 0.003, "Y", M["ink"], (0, 1, 0)))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts += cap_screw("bscrew", sx * 1.42, by, ZC + sz * 0.62, 0.05, M["brass"], M["ink"], axis="Y", out=1.0)
    for i in range(10):
        x = -0.54 + i * 0.12
        parts.append(face("vent", [(x - 0.025, by + 0.003, ZC - 0.3), (x + 0.025, by + 0.003, ZC - 0.3),
                                   (x + 0.025, by + 0.003, ZC + 0.3), (x - 0.025, by + 0.003, ZC + 0.3)],
                          M["ink"], (0, 1, 0)))

    # --- time-set wheel on the right side: finely fluted anodised rim, silver face, brass index
    kx, ky, kz, kr = HW / 2, KNOB["y"], KNOB["z"], KNOB["r"]
    seg = 64
    wheel = lathe("wheel", [(kr, -0.01), (kr, 0.13), (kr - 0.018, 0.148), (kr - 0.05, 0.148)], seg, M["petrol"],
                  "X", center=(kx, ky, kz), cap0=False, cap1=False)
    for v in wheel.data.vertices:
        ry, rz = v.co.y - ky, v.co.z - kz
        rad = math.hypot(ry, rz)
        if rad > kr - 0.03 and round(math.atan2(rz, ry) / (2 * math.pi / seg)) % 2:
            k = (rad - 0.011) / rad
            v.co.y, v.co.z = ky + ry * k, kz + rz * k
    parts.append(crisp(wheel, 14.0))
    hub = lathe("hub", [(kr - 0.045, 0.12), (kr - 0.045, 0.158), (kr - 0.07, 0.172), (0.0, 0.172)], 32,
                M["silver"], "X", center=(kx, ky, kz), cap0=False)
    parts.append(crisp(hub, 40.0))
    idx = lathe("index", [(0.034, 0.168), (0.034, 0.182), (0.024, 0.19), (0.0, 0.19)], LOD.c_s, M["brass"], "X",
                center=(kx, ky, kz + 0.15), cap0=False)
    parts.append(crisp(idx, 50.0))

    # --- seam band and cap
    band = slab("band", HW - 0.07, HD - 0.07, HR - 0.035, HZ1 - 0.01, BAND_Z1 + 0.01, LOD.corner,
                mat=M["silver"])
    parts.append(crisp(band, 40.0))
    cap = slab("cap", HW, HD, HR, BAND_Z1, CAP_Z1, LOD.corner, mat=M["petrol"])
    bevel(cap, 0.055, LOD.bevel, perimeter(HW, HD, HR, BAND_Z1, CAP_Z1, top=1.0, bot=0.4))
    parts.append(cap)
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts += cap_screw("cscrew", sx * 2.93, sy * 0.68, CAP_Z1, 0.058, M["brass"], M["ink"])

    # --- carry handle: a brushed bar standing on two turned posts, air under it
    s = SNOOZE
    hz0 = CAP_Z1 + 0.19
    hz1 = hz0 + s["h"]
    hd, hr = 0.30, 0.13
    bar = slab("handle", s["w"], hd, hr, hz0, hz1, 6, mat=M["silver"])
    bevel(bar, 0.035, LOD.bevel, perimeter(s["w"], hd, hr, hz0, hz1, top=1.0, bot=1.0))
    move(bar, s["x"], s["y"])
    parts.append(bar)
    for sx in (-1, 1):
        px = s["x"] + sx * (s["w"] / 2 - 0.24)
        post = lathe("post", [(0.10, CAP_Z1 - 0.004), (0.10, CAP_Z1 + 0.03), (0.072, CAP_Z1 + 0.05),
                              (0.062, hz0 - 0.02), (0.085, hz0 + 0.012)], LOD.c_s, M["silver"],
                     center=(px, s["y"], 0.0), cap0=False, cap1=False)
        parts.append(crisp(post, 40.0))
        seat = lathe("seat", [(0.10, CAP_Z1 - 0.004), (0.145, CAP_Z1 - 0.004), (0.145, CAP_Z1 + 0.010),
                              (0.132, CAP_Z1 + 0.018), (0.10, CAP_Z1 + 0.018)], LOD.c_s, M["brass"],
                     center=(px, s["y"], 0.0), cap0=False)
        parts.append(crisp(seat, 40.0))

    # --- lamp bezel (the lens is its own node)
    lx, ly = LAMP_XY
    r0, r1, h = LAMP_R + 0.004, LAMP_R + 0.115, 0.095
    bez = lathe("bezel", [(r0, CAP_Z1 - 0.004), (r0, CAP_Z1 + h - 0.012), (r0 + 0.012, CAP_Z1 + h),
                          (r1 - 0.03, CAP_Z1 + h), (r1, CAP_Z1 + h - 0.03), (r1, CAP_Z1 - 0.004)],
                LOD.c_l, M["brass"], center=(lx, ly, 0.0), closed=True, drop_bands=(5,))
    parts.append(crisp(bez, 40.0))
    # wire guard: two brass hoops crossing over the dome, let into the bezel
    hoop_r, wire = LAMP_R + 0.05, 0.011
    ring = [(hoop_r + wire * math.cos(math.radians(a)), wire * math.sin(math.radians(a))) for a in range(0, 360, 60)]
    for axis in ("X", "Y"):
        hoop = lathe("guard", ring, LOD.c_l + 8, M["brass"], axis, center=(lx, ly, CAP_Z1 + 0.02), closed=True)
        parts.append(crisp(hoop, 60.0))
    # rear: the mains gland (a turned collar and the stub of the cable's sleeve)
    gx, gz = 2.35, 0.78
    gland = lathe("gland", [(0.15, by - 0.004), (0.15, by + 0.035), (0.12, by + 0.05), (0.12, by + 0.11),
                            (0.085, by + 0.125), (0.085, by + 0.2), (0.0, by + 0.2)], LOD.c_s, M["silver"], "Y",
                  center=(gx, 0.0, gz), cap0=False)
    parts.append(crisp(gland, 40.0))

    clock = join(plinth, parts)
    clock.name, clock.data.name = "clock", "clock_geo"
    tidy_materials(clock)

    lamp = lathe("lamp", [(0.0, CAP_Z1), (LAMP_R, CAP_Z1), (LAMP_R, CAP_Z1 + 0.07)] +
                 [(LAMP_R * math.cos(math.radians(a)), CAP_Z1 + 0.07 + 0.2 * math.sin(math.radians(a)))
                  for a in (18, 36, 54, 70, 82)] + [(0.0, CAP_Z1 + 0.27)],
                 LOD.c_l, M["lamp"], center=(lx, ly, 0.0), cap0=False)
    crisp(lamp, 60.0)
    lamp.data.name = "lamp_geo"
    set_origin(lamp, (lx, ly, CAP_Z1))

    colon_parts = []
    for z in (ZC - 0.33, ZC + 0.33):
        d = lathe("dot", [(0.098, FY + 0.004), (0.098, FY - 0.03), (0.082, FY - 0.05), (0.045, FY - 0.058),
                          (0.0, FY - 0.06)], LOD.c_m, M["brass"], "Y", center=(0.0, 0.0, z), cap0=False)
        colon_parts.append(crisp(d, 50.0))
    colon = join(colon_parts[0], colon_parts[1:])
    colon.name, colon.data.name = "colon", "colon_geo"
    set_origin(colon, (0.0, FY, ZC))

    inset = 0.11
    clock["spill"] = [round(v, 4) for v in (-HW / 2 + inset, -(HD / 2 - inset), HW / 2 - inset, HD / 2 - inset,
                                            CAP_Z1)]
    clock["card"] = [CW, CH]
    return clock, lamp, colon


def leaf_mesh(name, M, lower):
    """One half-card: a 12 mm leaf with rounded free corners, UVs per the header."""
    r, seg = 0.045, 3
    hw = CW / 2
    z0, z1 = CG, CH
    out = [(-hw, z0), (hw, z0)]
    out += [(hw - r + r * math.cos(math.radians(90.0 * i / seg)), z1 - r + r * math.sin(math.radians(90.0 * i / seg)))
            for i in range(seg + 1)]
    out += [(-hw + r + r * math.cos(math.radians(90.0 + 90.0 * i / seg)),
             z1 - r + r * math.sin(math.radians(90.0 + 90.0 * i / seg))) for i in range(seg + 1)]
    if lower:
        out = [(x, -z) for (x, z) in out][::-1]
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    front = [bm.verts.new((x, -CT / 2, z)) for (x, z) in out]
    back = [bm.verts.new((x, CT / 2, z)) for (x, z) in out]
    n = len(out)
    ff = bm.faces.new(front)
    fb = bm.faces.new(back[::-1])
    rim = [bm.faces.new((front[(i + 1) % n], front[i], back[i], back[(i + 1) % n])) for i in range(n)]
    bm.normal_update()
    if ff.normal.y > 0:
        for f in bm.faces:
            f.normal_flip()

    def top_uv(co):
        return ((co.x + hw) / CW, (co.z + CH) / CH if lower else co.z / CH)

    for f in [ff] + rim:
        for lp in f.loops:
            lp[uv].uv = top_uv(lp.vert.co)
    for lp in fb.loops:
        u, v = top_uv(lp.vert.co)
        lp[uv].uv = (u, 1.0 - v)          # the leaf's back shows a bottom half once it has fallen
    for f in bm.faces:
        f.smooth = False
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M["porcelain"])
    return me


def build_digits(M, clock):
    upper = leaf_mesh("leaf_geo", M, False)
    lower = leaf_mesh("leaf_lower_geo", M, True)
    out = []
    for i, x in enumerate(DIGIT_X):
        y = FY + AXLE_IN
        for suffix, me, dy in (("top", upper, CARD_BACK), ("bottom", lower, CARD_BACK), ("flap", upper, 0.0)):
            ob = link(bpy.data.objects.new(f"d{i}_{suffix}", me))
            ob.location = (x, y + dy, ZC)
            child_of(ob, clock)
            out.append(ob)
    return out


# ============================================================================ pager
def build_pager(M):
    parts = []
    body = slab("pager", BL, BD, BR, 0.0, BH, LOD.corner_s, mat=M["petrol"])
    bevel(body, 0.05, LOD.bevel, perimeter(BL, BD, BR, 0.0, BH, top=1.0, bot=0.75))
    fy = -BD / 2

    def scr(o):
        return rrect(SCR["w"] + 2 * o, SCR["h"] + 2 * o, SCR["r"] + o, LOD.win, SCR["x"], SCR["z"])

    cut(body, [prism("scrcut", scr(0.01), fy - 0.03, fy + 0.07, "Y", mat=M["teal"])])
    crisp(body, 30.0)
    parts.append(sleeve("scrsleeve", scr, fy, -1.0, 0.04, 0.022, 0.035, "Y", M["silver"]))
    # two round keys beside the display, each in a printed ring
    for x in (0.50, 0.76):
        k = lathe("key", [(0.066, fy + 0.004), (0.066, fy - 0.022), (0.052, fy - 0.034), (0.0, fy - 0.036)],
                  LOD.c_s, M["silver"], "Y", center=(x, 0.0, SCR["z"]), cap0=False)
        parts.append(crisp(k, 50.0))
        parts.append(flat_ring("keyring", circle(0.092, LOD.c_s, x, SCR["z"]), circle(0.066, LOD.c_s, x, SCR["z"]),
                               fy - 0.003, "Y", M["ink"], (0, -1, 0)))
    # side button on the right end: a long stadium key
    sb = loft("sidekey", [(BL / 2 - 0.004, stadium(0.44, 0.13, 4, -0.08, 0.25)),
                          (BL / 2 + 0.026, stadium(0.44, 0.13, 4, -0.08, 0.25)),
                          (BL / 2 + 0.04, stadium(0.41, 0.10, 4, -0.08, 0.25))], "X", mat=M["silver"], cap0=False)
    parts.append(crisp(sb, 40.0))

    # --- the back of the pager faces up: serial label and the belt clip
    lw, ld, lcx = 0.74, 0.62, -0.50
    parts.append(face("label", [(x, y, BH + 0.004) for (x, y) in rrect(lw, ld, 0.04, 2, lcx, 0.0)],
                      M["porcelain"], (0, 0, 1)))
    bars = (0.012, 0.024, 0.012, 0.012, 0.03, 0.012, 0.018, 0.012, 0.03, 0.012, 0.012, 0.024, 0.018, 0.012)
    x = lcx - lw / 2 + 0.07
    for i, w in enumerate(bars):
        parts.append(face("bar", [(x, -0.2, BH + 0.007), (x + w, -0.2, BH + 0.007), (x + w, 0.06, BH + 0.007),
                                  (x, 0.06, BH + 0.007)], M["ink"], (0, 0, 1)))
        x += w + (0.014 if i % 3 else 0.022)
    for y, w in ((0.15, 0.6), (0.21, 0.38)):
        x0 = lcx - lw / 2 + 0.07
        parts.append(face("rule", [(x0, y, BH + 0.007), (x0 + w, y, BH + 0.007), (x0 + w, y + 0.022, BH + 0.007),
                                   (x0, y + 0.022, BH + 0.007)], M["ink"], (0, 0, 1)))
    parts += cap_screw("pscrew", -0.74, 0.44, BH, 0.04, M["brass"], M["ink"])
    parts += cap_screw("pscrew", -0.26, 0.44, BH, 0.04, M["brass"], M["ink"])

    # belt clip: a sprung silver strip from a hinge barrel at the rear, a stiffening rib pressed
    # along it, the lip turned up at the tip
    cx = CLIP_X
    line = [(0.45, 0.130, 0.215), (0.32, 0.128, 0.215), (0.05, 0.108, 0.21), (-0.22, 0.076, 0.20),
            (-0.38, 0.046, 0.195), (-0.445, 0.036, 0.19), (-0.485, 0.042, 0.188), (-0.52, 0.066, 0.186),
            (-0.548, 0.104, 0.184)]
    t = 0.014

    def strip(name, hw_scale, z_off, tt):
        rings = [(y, [(cx - hw * hw_scale, BH + z + z_off - tt), (cx + hw * hw_scale, BH + z + z_off - tt),
                      (cx + hw * hw_scale, BH + z + z_off + tt), (cx - hw * hw_scale, BH + z + z_off + tt)])
                 for (y, z, hw) in line]
        return crisp(loft(name, rings, "Y", mat=M["silver"]), 50.0)

    parts.append(strip("clip", 1.0, 0.0, t))
    rib = strip("rib", 0.3, t + 0.004, 0.008)
    rib.data.transform(Matrix.Translation((0, 0.03, 0)) @ Matrix.Scale(0.78, 4, (0, 1, 0)))
    parts.append(rib)
    barrel = lathe("barrel", [(0.064, -0.235), (0.064, 0.235)], 14, M["silver"], "X", center=(cx, 0.45, BH + 0.076))
    parts.append(crisp(barrel, 50.0))
    for s in (-1, 1):
        lug = prism("lug", rrect(0.08, 0.2, 0.02, 2, cx + s * 0.275, 0.45), BH - 0.01, BH + 0.15, "Z", mat=M["petrol"])
        parts.append(crisp(lug, 40.0))
        pinh = lathe("pin", [(0.036, 0.0), (0.036, 0.016), (0.026, 0.024), (0.0, 0.024)], LOD.c_xs, M["brass"], "X",
                     center=(0.0, 0.45, BH + 0.076), cap0=False)
        pinh.data.transform(Matrix.Scale(s, 4, (1, 0, 0)))
        if s < 0:
            pinh.data.flip_normals()
        move(pinh, dx=cx + s * 0.315)
        parts.append(crisp(pinh, 50.0))

    pager = join(body, parts)
    pager.name, pager.data.name = "pager", "pager_geo"
    tidy_materials(pager)

    # display: one quad, recessed in the sleeve
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    x0, x1 = SCR["x"] - SCR["w"] / 2 - 0.008, SCR["x"] + SCR["w"] / 2 + 0.008
    z0, z1 = SCR["z"] - SCR["h"] / 2 - 0.008, SCR["z"] + SCR["h"] / 2 + 0.008
    vs = [bm.verts.new(p) for p in ((x0, fy + 0.026, z0), (x1, fy + 0.026, z0), (x1, fy + 0.026, z1),
                                    (x0, fy + 0.026, z1))]
    f = bm.faces.new(vs)
    bm.normal_update()
    if f.normal.y > 0:
        f.normal_flip()
    for lp in f.loops:
        lp[uv].uv = ((lp.vert.co.x - x0) / (x1 - x0), (lp.vert.co.z - z0) / (z1 - z0))
    screen = bm_to_obj("pager_screen", bm, M["pager_screen"])
    screen.data.name = "pager_screen_geo"
    set_origin(screen, (SCR["x"], fy + 0.026, SCR["z"]))
    child_of(screen, pager)

    # the lens over the display, flush in the sleeve: its own node, material `glass`
    bm = bmesh.new()
    gy = fy + 0.004
    vs = [bm.verts.new(q) for q in ((x0, gy, z0), (x1, gy, z0), (x1, gy, z1), (x0, gy, z1))]
    f = bm.faces.new(vs)
    bm.normal_update()
    if f.normal.y > 0:
        f.normal_flip()
    lens = bm_to_obj("pager_glass", bm, M["glass"])
    lens.data.name = "pager_glass_geo"
    set_origin(lens, (SCR["x"], gy, SCR["z"]))
    child_of(lens, pager)
    return pager, screen


# ============================================================================ assembly / export
def world_bbox(objs):
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for ob in objs:
        mw = ob.matrix_world
        for v in ob.data.vertices:
            w = mw @ v.co
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


def build_scene():
    reset_scene()
    M = make_materials()
    clock, lamp, colon = build_clock(M)
    child_of(lamp, clock)
    child_of(colon, clock)
    digits = build_digits(M, clock)
    pager, screen = build_pager(M)

    clock.location = (*LAYOUT["clock"], 0.0)
    pager.location = (*LAYOUT["pager"], 0.0)
    pager.rotation_euler = (0.0, 0.0, LAYOUT["pager_yaw"])
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    lo, hi = world_bbox(meshes)
    # origin: the centre of the footprint, to the nearest centimetre
    cx, cy = round((lo.x + hi.x) / 2, 2), round((lo.y + hi.y) / 2, 2)
    for root in (clock, pager):
        root.location.x -= cx
        root.location.y -= cy
    bpy.context.view_layer.update()
    lo, hi = world_bbox(meshes)
    return dict(meshes=meshes, clock=clock, pager=pager, lo=lo, hi=hi, M=M,
                tris=sum(tri_count(o) for o in meshes if o.name[:1] != "d") +
                tri_count(digits[0]) * 8 + tri_count(digits[1]) * 4)


def export_glb(sd, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)           # the exporter logs every primitive
    for ob in bpy.context.scene.objects:
        ob.select_set(ob.type == "MESH")
    plain = Path(tempfile.mkdtemp(prefix="oncall-glb-")) / "plain.glb"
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


def read_glb_json(path: Path):
    data = path.read_bytes()
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "not a GLB"
    clen, _ctype = struct.unpack_from("<II", data, 12)
    return json.loads(data[20:20 + clen].decode("utf-8")), len(data)


REQUIRED_NODES = (["clock", "colon", "lamp", "pager", "pager_screen", "pager_glass"] +
                  [f"d{i}_{s}" for i in range(4) for s in ("top", "bottom", "flap")])
REQUIRED_MATERIALS = ("petrol", "porcelain", "teal", "silver", "brass", "ink", "lamp", "pager_screen", "glass")


def check(path: Path):
    gj, size = read_glb_json(path)
    nodes = gj.get("nodes", [])
    names = [n.get("name") for n in nodes]
    mats = [m["name"] for m in gj.get("materials", [])]
    problems = []
    if size > GLB_BUDGET:
        problems.append(f"size {size} > {GLB_BUDGET}")
    problems += [f"missing node {n}" for n in REQUIRED_NODES if n not in names]
    problems += [f"missing material {m}" for m in REQUIRED_MATERIALS if m not in mats]
    problems += [f"unexpected material {m}" for m in mats if m not in REQUIRED_MATERIALS]
    if gj.get("images") or gj.get("textures"):
        problems.append("textures present")
    if not all("TEXCOORD_0" in p["attributes"] for m in gj.get("meshes", []) for p in m["primitives"]):
        problems.append("a primitive without UVs")
    print(f"[glb] {path}  {size} bytes ({size / 1024:.1f} KiB)  meshes={len(gj.get('meshes', []))} "
          f"materials={mats} ext={gj.get('extensionsUsed', [])}")
    print("[nodes]")
    for n in nodes:
        t = [round(v, 4) for v in n.get("translation", [0, 0, 0])]
        r = " rot=" + str([round(v, 4) for v in n["rotation"]]) if "rotation" in n else ""
        kids = " children=" + str([names[c] for c in n["children"]]) if n.get("children") else ""
        ex = " extras=" + json.dumps(n["extras"]) if n.get("extras") else ""
        print(f"  {n['name']:<14} t={t}{r}{kids}{ex}")
    if problems:
        print("[check] FAILED: " + "; ".join(problems))
        return False
    print("[check] OK: nodes, materials, UVs everywhere, no embedded textures, size budget.")
    return True


def render_preview(sd, out: Path):
    """A quick Cycles still from the page's camera (front three-quarter from the right)."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 640, 400
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.03, 0.032, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sc.world = world
    floor = slab("floor", 60, 60, 1, -0.02, 0.0, 2, mat=sd["M"]["petrol"])
    floor.location = (0, 0, 0)
    target = Vector((0.0, 0.0, 1.6))
    az, el, dist = math.radians(32.0), math.radians(24.0), 19.0
    cam_d = bpy.data.cameras.new("cam")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.angle_y = math.radians(30.0)
    cam = link(bpy.data.objects.new("cam", cam_d))
    cam.location = target + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    def area(name, loc, power, size, col):
        d = bpy.data.lights.new(name, "AREA")
        d.energy, d.size, d.color = power, size, col
        ob = link(bpy.data.objects.new(name, d))
        ob.location = loc
        ob.rotation_euler = (target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    area("key", (-9.0, -10.0, 14.0), 9000.0, 5.0, (1.0, 0.888, 0.768))
    area("rim", (8.0, 9.0, 5.0), 4000.0, 6.0, (0.72, 0.86, 0.95))
    area("fill", (9.0, -9.0, 1.5), 900.0, 8.0, (0.85, 0.82, 0.76))
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="PNG", help="also render a 640 px Cycles still (32 samples, 2 threads)")
    ap.add_argument("--no-bake", action="store_true", help="keep the mask on disk (only valid while the UV layout is unchanged)")
    ap.add_argument("--bake-size", type=int, default=2048)
    ap.add_argument("--bake-spp", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scratch", type=Path, default=None, help="where to keep the bake's PNG source")
    args = ap.parse_args(argv)
    t0 = time.time()
    sd = build_scene()
    lo, hi = sd["lo"], sd["hi"]
    # The cards and the pager's display keep their own UVs (numerals, the display's canvas);
    # everything else gets the mask's layout.
    keep = lambda o: o.name[:1] == "d" or o.name == "pager_screen"  # noqa: E731
    targets = [o for o in sd["meshes"] if not keep(o)]
    B.unwrap(targets, args.bake_size)
    size, raw = export_glb(sd, GLB_PATH)
    print(f"[build] {time.time() - t0:.1f}s  triangles drawn={sd['tris']}  {size} bytes ({raw} before compression)")
    print(f"[bbox] glTF min=({lo.x:.3f}, {lo.z:.3f}, {-hi.y:.3f}) max=({hi.x:.3f}, {hi.z:.3f}, {-lo.y:.3f}) "
          f"size={hi.x - lo.x:.3f} x {hi.z - lo.z:.3f} x {hi.y - lo.y:.3f}")
    ok = check(GLB_PATH)
    if args.preview:
        render_preview(sd, Path(args.preview))
        return 0 if ok else 1
    if not args.no_bake:
        B.bake_mask_set([o for o in targets if o.name != "pager_glass"], args.bake_size, args.bake_spp, MASK_DIR,
                        threads=args.threads, scratch=args.scratch, hide=("pager_glass",), scale=SCALE)
    total = size + (MASK_DIR / "mask-2k.webp").stat().st_size
    print(f"[done] {time.time() - t0:.1f}s  high-tier download (GLB + 2k mask) {total} bytes, budget {TOTAL_BUDGET}")
    if total > TOTAL_BUDGET:
        print("[export] over the download budget")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
