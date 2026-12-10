#!/usr/bin/env python3
"""
Hero asset for the "engineer's workbench" portfolio: a machined bench instrument that comes apart
into five engraved layers (bottom -> top):

    base     PLATFORM: petrol anodised plate with an inlaid porcelain routing bed; four satin-brass
             event paths run from screw terminals round the bed to the ingest ports
    ingress  INGEST: porcelain module, four numbered intake ports in machined silver fittings
    queue    PERSIST (durable outbox): teal module; eight retained-event pucks msg_0..msg_7 in a
             channel behind a frosted cover (`cover`) held by a silver retaining frame
    worker   DISPATCH: brushed-silver open frame; the dispatcher wheel `rotor` spins on local Z; a
             `breaker` lever on the front rail
    store    OBSERVE: petrol cap; a gauge (`needle`, `crystal`) in a knurled brass bezel reading
             events per second, the `status_lamp`, a folding carry handle

Everything is generated from an empty scene with bpy + bmesh: geometry, lettering (the site's own
IBM Plex Mono), one unique UV set, the baked mask (ambient occlusion assembled and taken apart,
curvature) and the tiling detail map. No external or downloaded assets.

Usage (from the repo root):
    .blender-venv/bin/python blender/build_instrument.py --no-posters            # model + bakes + verify
    .blender-venv/bin/python blender/build_instrument.py --no-posters --no-bake  # model only (same UVs)
    .blender-venv/bin/python blender/build_instrument.py --no-posters --bake-size 1024 --bake-spp 16   # quick look
    .blender-venv/bin/python blender/build_instrument.py --preview-dir /tmp/p    # + Cycles previews of the model

Outputs: public/models/instrument.glb (meshopt + quantized), public/models/instrument/mask-2k.webp,
mask-1k.webp, detail.webp. Posters (poster*.png/webp) only when render_posters.py is run.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import bpy  # noqa: E402  (must precede bmesh/mathutils when bpy is used as a module)
import bmesh  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "public" / "models"
GLB_PATH = MODELS / "instrument.glb"
MASK_DIR = MODELS / "instrument"            # baked textures live beside the model
GLB_BUDGET = 760_000          # bytes, meshopt-compressed geometry
TOTAL_BUDGET = 1_200_000      # bytes on the high tier: GLB + 2k mask + detail tile

# ============================================================================ palette
# Exact brief colours (sRGB hex), converted to linear for Blender.
PALETTE = {
    "petrol": "#102B2C",
    "porcelain": "#EDF1E8",
    "teal": "#2F5856",
    "silver": "#BFC9C2",
    "brass": "#C8AD71",
    "red": "#AF6358",
}


def srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lin(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(srgb_to_lin(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


# glTF-facing materials: plain metallic/roughness factors. The site re-surfaces them by name
# (src/scene.ts FINISH): the part before "_" is the finish, "_turned..." asks for lathe marks
# round the axis in the material's `turn` extra (mesh-local glTF x, z).
MATERIALS = {
    "petrol":    dict(hex=PALETTE["petrol"], metallic=0.35, roughness=0.38),   # anodised: dyed oxide over metal
    "porcelain": dict(hex=PALETTE["porcelain"], metallic=0.0, roughness=0.30),
    "teal":      dict(hex=PALETTE["teal"], metallic=0.30, roughness=0.40),
    "silver":    dict(hex=PALETTE["silver"], metallic=1.0, roughness=0.30),
    "brass":     dict(hex=PALETTE["brass"], metallic=1.0, roughness=0.42),     # satin, restrained
    "silver_turned": dict(hex=PALETTE["silver"], metallic=1.0, roughness=0.30, turn=(0.0, 0.0)),   # rotor, bell ring
    "brass_turned":  dict(hex=PALETTE["brass"], metallic=1.0, roughness=0.42, turn=(0.0, 0.0)),    # hub cap
    "brass_turned-dial": dict(hex=PALETTE["brass"], metallic=1.0, roughness=0.42),                 # gauge bezel
    "msg":       dict(hex="#9CC2BA", metallic=0.0, roughness=0.30),     # lighter celadon teal (site tints it)
    "lamp":      dict(hex=PALETTE["red"], metallic=0.0, roughness=0.26,
                      emission=PALETTE["red"], emission_strength=0.6),
    "frost":     dict(hex="#E8EEE8", metallic=0.0, roughness=0.35, alpha=0.45),     # frosted cover (blended)
    "glass":     dict(hex="#FFFFFF", metallic=0.0, roughness=0.03, alpha=0.12),     # gauge crystal
    "ink":       dict(hex="#16292A", metallic=0.0, roughness=0.55),     # printed and ink-filled marks on light parts
    "mark":      dict(hex="#B9C4BE", metallic=0.2, roughness=0.60),     # laser marks on anodised parts
    "rubber":    dict(hex="#101A1A", metallic=0.0, roughness=0.85),     # feet, o-rings, connector inserts
}

# ============================================================================ dimensions (m)
MW, MD, MR = 0.192, 0.152, 0.013        # module footprint shared by ingress/queue/worker/store
LEDGE = 0.028                           # bed margin around the modules
BW, BD = MW + 2 * LEDGE, MD + 2 * LEDGE
BR = MR + LEDGE                         # concentric with the module corners
FOOT_H = 0.004
BED_Z1 = 0.022                          # bed top (petrol rim and porcelain panel are flush)
PANEL_T = 0.003                         # porcelain panel thickness == socket depth
SOCKET_Z = BED_Z1 - PANEL_T             # modules seat on the petrol socket floor
RIM = 0.006                             # petrol rim around the porcelain panel
SOCKET_GAP = 0.0015                     # clearance between module and socket wall

H_INGRESS, H_QUEUE, H_WORKER, H_STORE = 0.042, 0.036, 0.046, 0.028
Z_INGRESS = SOCKET_Z
Z_QUEUE = Z_INGRESS + H_INGRESS
Z_WORKER = Z_QUEUE + H_QUEUE
Z_STORE = Z_WORKER + H_WORKER
Z_TOP = Z_STORE + H_STORE
LAYER_Z = {"base": 0.0, "ingress": Z_INGRESS, "queue": Z_QUEUE, "worker": Z_WORKER, "store": Z_STORE}

FRONT = -MD / 2                         # module front-face plane (Blender -Y is the front)

# Cumulative lift of each layer when fully open (0.62 x the layer's height per gap, as before).
EXPLODE = {"base": 0.0, "ingress": 0.028, "queue": 0.0525, "worker": 0.083, "store": 0.103}

# Every interface: two ground dowels on the long axis, four socket cap screws at the corners.
PIN_XY = ((-0.086, 0.0), (0.086, 0.0))
PIN_R, PIN_UP = 0.0025, 0.0060
SCREW_XY = ((-0.084, -0.064), (0.084, -0.064), (-0.084, 0.064), (0.084, 0.064))
CBORE_R, CBORE_D = 0.00375, 0.0044      # M4 counterbore
PRINT = 0.00012                         # how far a printed / laser mark floats off its face

# Ingest ports and the four inbound bus lanes that feed them
PORT_X = (-0.054, -0.018, 0.018, 0.054)
PORT_W, PORT_H = 0.0200, 0.0080
PORT_Z = Z_INGRESS + 0.0165
LANE_PITCH = 0.0042
LANE_CH_W = 0.0028                      # groove width in the porcelain
LANE_W = 0.0016                         # brass strip width
LANE_TURN_R = 0.003
LANE_TOP = BED_Z1 + 0.00025             # the brass stands a quarter millimetre proud of the bed
RISER_TOP = PORT_Z - PORT_H / 2 - 0.0030
RISER_FACE = FRONT - 0.0002             # riser tops, just proud of the module face

# Queue channel, cover and pucks
CH_HALF_L, CH_H = 0.072, 0.0145
CH_ZC = Z_QUEUE + 0.0155
CH_DEPTH = 0.013
PUCK_R, PUCK_T, PUCK_PITCH = 0.0065, 0.005, 0.0152
PUCK_X0 = -0.0472                       # first puck; the row rests against the gate on the right
PANE_GROW, PANE_T = 0.0025, 0.0020
PANE_Y = FRONT + 0.0004                 # pane front face, behind the retaining frame
FRAME_W, FRAME_H, FRAME_T = 0.166, 0.023, 0.0012

# Worker
BORE_R = 0.064
BORE_FLOOR = Z_WORKER + 0.005
ROTOR_R = 0.058
ROTOR_Z = BORE_FLOOR + 0.0025           # rotor origin: on the spin axis, top of the bearing boss
WIN_ZC = Z_WORKER + 0.0260
WIN_W, WIN_D, WIN_H = 0.144, 0.100, 0.026      # front / side window size: an open frame around the rotor
BREAKER_X, BREAKER_Z = 0.052, Z_WORKER + 0.0068

# Store
DIAL_C = (0.018, 0.0)
DIAL_R = 0.0499
BEZEL_RI, BEZEL_RO = 0.0500, 0.0580
FACE_Z = Z_TOP + 0.0004                 # dial face sits on the cap, inside a raised bezel
LAMP_C = (-0.068, -0.020)
HANDLE_C = (-0.068, 0.030)
GAUGE_MAX = 15.0                        # events per second at full scale
GAUGE_A0, GAUGE_SWEEP = 225.0, 270.0    # degrees: where 0 sits, and the clockwise sweep to full scale


class LOD:
    """Tessellation. One design; 'render' only raises the segment counts for offline renders."""

    def __init__(self, render: bool = False):
        r = render
        self.render = r
        self.corner = 12 if r else 10        # segments per 90 deg, module corners (13 mm)
        self.corner_bed = 18 if r else 16    # bed corners (41 mm)
        self.fillet = 4 if r else 3          # segments across a rounded top edge
        self.c_bore = 96 if r else 72
        self.c_dial = 96 if r else 72
        self.c_rotor = 96 if r else 64
        self.c_puck = 48 if r else 32
        self.c_m = 40 if r else 20           # hub, lamp, boss
        self.c_s = 24 if r else 12           # screws, pads
        self.c_xs = 16 if r else 10          # dowel pins
        self.stadium = 10 if r else 7        # segments per semicircle (ports)
        self.stadium_l = 16 if r else 10     # long stadium (queue channel / cover)
        self.arc = 10 if r else 6            # segments per 90 deg of a lane bend
        self.cap = 8 if r else 4             # round cap segments on strips
        self.blade = 12 if r else 8
        self.blades = 12
        self.slot = 6 if r else 4
        self.turn = 6 if r else 3            # segments for the tight lane turn into each port
        self.c_feet = 24 if r else 16
        self.knurl = 144 if r else 120       # teeth round the gauge bezel
        self.text = 3 if r else 2            # curve resolution of the lettering
        self.small_sharp = 35.0


# ============================================================================ scene utils
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _CACHE.clear()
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


def cut(target, cutters, op="DIFFERENCE"):
    """Exact booleans, one cutter at a time; faces made by a cutter keep the cutter's material."""
    for c in cutters:
        m = target.modifiers.new("cut", "BOOLEAN")
        m.operation = op
        m.solver = "EXACT"
        m.object = c
        m.material_mode = "TRANSFER"
        bake(target)
        delete(c)
    return target


def crisp(ob, angle=35.0):
    """Smooth shading with sharp edges split above `angle` (small procedural parts)."""
    me = ob.data
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))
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


def parent_keep(child, parent):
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


def vstadium(w, h, seg, cx=0.0, cy=0.0):
    """Vertical stadium (h > w), CCW."""
    r = w * 0.5
    hh = h * 0.5 - r
    pts = []
    for i in range(seg + 1):
        a = math.radians(180.0 + 180.0 * i / seg)
        pts.append((cx + r * math.cos(a), cy - hh + r * math.sin(a)))
    for i in range(seg + 1):
        a = math.radians(180.0 * i / seg)
        pts.append((cx + r * math.cos(a), cy + hh + r * math.sin(a)))
    return pts


def circle(r, seg, cx=0.0, cy=0.0, phase=0.0):
    return [(cx + r * math.cos(phase + 2 * math.pi * i / seg),
             cy + r * math.sin(phase + 2 * math.pi * i / seg)) for i in range(seg)]


def signed_area(pts):
    a = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        a += x0 * y1 - x1 * y0
    return a * 0.5


def ccw(pts):
    return pts if signed_area(pts) > 0 else pts[::-1]


def strip_outline(path, w, cap0="round", cap1="round", cap_seg=6, uv=False):
    """Closed CCW outline of a polyline swept with width w (mitred joints; round/square/flat caps).
    With uv=True also returns the same outline straightened: (distance along the path, offset)."""
    P = [Vector(p) for p in path]
    n = len(P)
    hw = w * 0.5
    dirs = [(P[i + 1] - P[i]).normalized() for i in range(n - 1)]
    nors = [Vector((-d.y, d.x)) for d in dirs]
    run = [0.0]
    for i in range(n - 1):
        run.append(run[-1] + (P[i + 1] - P[i]).length)
    left, right = [], []
    for i in range(n):
        if i == 0:
            m, s = nors[0], 1.0
        elif i == n - 1:
            m, s = nors[-1], 1.0
        else:
            m = (nors[i - 1] + nors[i]).normalized()
            s = 1.0 / max(0.25, m.dot(nors[i]))
        left.append(P[i] + m * hw * s)
        right.append(P[i] - m * hw * s)

    def cap(center, d, nrm, kind, s0, sgn):
        """Cap points and their straightened coordinates (s0: path distance at this end)."""
        if kind == "round":
            angs = [math.radians(-90.0 + 180.0 * j / cap_seg) for j in range(1, cap_seg)]
            return ([center + (d * math.cos(a) + nrm * math.sin(a)) * hw for a in angs],
                    [(s0 + sgn * hw * math.cos(a), sgn * hw * math.sin(a)) for a in angs])
        if kind == "square":
            return ([center - nrm * hw + d * hw, center + nrm * hw + d * hw],
                    [(s0 + sgn * hw, -sgn * hw), (s0 + sgn * hw, sgn * hw)])
        return [], []

    c1, u1 = cap(P[-1], dirs[-1], nors[-1], cap1, run[-1], 1.0)
    c0, u0 = cap(P[0], -dirs[0], -nors[0], cap0, 0.0, -1.0)
    poly = [(v.x, v.y) for v in right + c1 + left[::-1] + c0]
    flat = [(r, -hw) for r in run] + u1 + [(r, hw) for r in run[::-1]] + u0
    if signed_area(poly) < 0:
        poly, flat = poly[::-1], flat[::-1]
    return (poly, flat) if uv else poly


def arc_pts(c, r, a0, a1, seg, include_start=True):
    out = []
    for i in range(seg + 1):
        if i == 0 and not include_start:
            continue
        a = math.radians(a0 + (a1 - a0) * i / seg)
        out.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    return out


# ============================================================================ 3D builders
def _co(u, v, t, axis):
    if axis == "Z":
        return (u, v, t)
    if axis == "Y":
        return (u, t, v)
    return (t, u, v)


UV_NAME, UV_FLAG = "mask", "uvk"


def _uv(bm):
    """The mask UV layer and the face flag that says "these UVs were laid out by the builder"."""
    return (bm.loops.layers.uv.get(UV_NAME) or bm.loops.layers.uv.new(UV_NAME),
            bm.faces.layers.int.get(UV_FLAG) or bm.faces.layers.int.new(UV_FLAG))


def _set_uv(f, uvl, flag, by_vert):
    for l in f.loops:
        l[uvl].uv = by_vert[l.vert]
    f[flag] = 1


def loft(name, rings, axis="Z", mat=None, closed=False, cap0=True, cap1=True, drop_bands=(), seam=0, cap1_uv=None):
    """Connect rings of equal point count: rings = [(t, [(u, v), ...]), ...].
    Built closed so normals recalculate robustly; hidden caps/bands are deleted afterwards.

    UVs are laid out as the part is built, in metres: the wall is one straight strip (arc length
    round the ring from point `seam`, by distance along the rings), each cap its own flat outline.
    Booleans carry them into every cut, so a cutter's wall becomes the UVs of the hole it makes."""
    bm = bmesh.new()
    uvl, flag = _uv(bm)
    vr = [[bm.verts.new(_co(u, v, t, axis)) for (u, v) in pts] for t, pts in rings]
    n = len(vr[0])
    order = [(seam + i) % n for i in range(n)]
    arcs = []                                # per ring: arc length to each point, and each edge's length
    for ring in vr:
        s, acc, edge = [0.0] * n, 0.0, [0.0] * n
        for k, i in enumerate(order):
            s[i] = acc
            edge[i] = (ring[(i + 1) % n].co - ring[i].co).length
            acc += edge[i]
        arcs.append((s, edge))
    vs = [0.0]
    for a, b in zip(vr[:-1], vr[1:]):
        vs.append(vs[-1] + sum((q.co - p_.co).length for p_, q in zip(a, b)) / n)
    pairs = [(k, k + 1, vs[k], vs[k + 1]) for k in range(len(vr) - 1)]
    if closed:
        last = len(vr) - 1
        pairs.append((last, 0, vs[last], vs[last] + sum((q.co - p_.co).length for p_, q in zip(vr[last], vr[0])) / n))
    drop = []
    for bi, (ka, kb, va, vb) in enumerate(pairs):
        a, b = vr[ka], vr[kb]
        (sa, ea), (sb, eb) = arcs[ka], arcs[kb]
        for i in range(n):
            j = (i + 1) % n
            f = bm.faces.new((a[i], a[j], b[j], b[i]))
            for l, uv in zip(f.loops, ((sa[i], va), (sa[i] + ea[i], va), (sb[i] + eb[i], vb), (sb[i], vb))):
                l[uvl].uv = uv
            f[flag] = 1
            if bi in drop_bands:
                drop.append(f)
    if not closed:
        f0 = bm.faces.new(vr[0][::-1])
        _set_uv(f0, uvl, flag, {v: uv for v, uv in zip(vr[0], rings[0][1])})
        f1 = bm.faces.new(vr[-1])
        _set_uv(f1, uvl, flag, {v: uv for v, uv in zip(vr[-1], cap1_uv or rings[-1][1])})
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
    recalculated, then hidden caps / bands (band i joins profile point i and i+1) deleted.

    UVs, in metres: bands that are mostly radial (faces, shoulders) lie flat as they are; the
    rest (walls, cones) unroll into one strip, angle by distance along the profile."""
    cx, cy, cz = center

    def co(u, v, h):
        if axis == "Z":
            return (cx + u, cy + v, cz + h)
        if axis == "Y":
            return (cx + u, cy + h, cz + v)
        return (cx + h, cy + u, cz + v)

    bm = bmesh.new()
    uvl, flag = _uv(bm)
    rings, flat_uv = [], []
    for r, h in profile:
        if r < 1e-9:
            rings.append([bm.verts.new(co(0.0, 0.0, h))])
            flat_uv.append([(0.0, 0.0)])
        else:
            pts = [(r * math.cos(phase + 2 * math.pi * i / seg), r * math.sin(phase + 2 * math.pi * i / seg))
                   for i in range(seg)]
            rings.append([bm.verts.new(co(x, y, h)) for (x, y) in pts])
            flat_uv.append(pts)
    drop = []
    r_ref = max(r for r, _ in profile)
    run = [0.0]
    for (r0, h0), (r1, h1) in zip(profile[:-1], profile[1:]):
        run.append(run[-1] + math.hypot(r1 - r0, h1 - h0))
    step = 2 * math.pi * r_ref / seg

    def connect(ka, kb, va, vb, bi):
        a, b = rings[ka], rings[kb]
        if len(a) == 1 and len(b) == 1:
            return
        (r0, h0), (r1, h1) = profile[ka], profile[kb]
        # a face that reaches the axis lies flat; a ring (bezel top, shoulder) unrolls with the walls
        flat = abs(h1 - h0) < 0.35 * abs(r1 - r0) and min(r0, r1) < 0.3 * max(r0, r1)
        fs = []
        for i in range(seg):
            j = (i + 1) % seg
            if len(a) == 1:
                vs_, uv = (a[0], b[i], b[j]), (((i + 0.5) * step, va), (i * step, vb), ((i + 1) * step, vb))
                fl = (flat_uv[ka][0], flat_uv[kb][i], flat_uv[kb][j])
            elif len(b) == 1:
                vs_, uv = (a[i], a[j], b[0]), ((i * step, va), ((i + 1) * step, va), ((i + 0.5) * step, vb))
                fl = (flat_uv[ka][i], flat_uv[ka][j], flat_uv[kb][0])
            else:
                vs_ = (a[i], a[j], b[j], b[i])
                uv = ((i * step, va), ((i + 1) * step, va), ((i + 1) * step, vb), (i * step, vb))
                fl = (flat_uv[ka][i], flat_uv[ka][j], flat_uv[kb][j], flat_uv[kb][i])
            f = bm.faces.new(vs_)
            for l, q in zip(f.loops, fl if flat else uv):
                l[uvl].uv = q
            f[flag] = 1
            fs.append(f)
        if bi in drop_bands:
            drop.extend(fs)

    for bi in range(len(rings) - 1):
        connect(bi, bi + 1, run[bi], run[bi + 1], bi)
    if closed:
        last = len(rings) - 1
        connect(last, 0, run[last], run[last] + math.hypot(profile[0][0] - profile[last][0],
                                                              profile[0][1] - profile[last][1]), last)
    else:
        if len(rings[0]) > 1:
            f = bm.faces.new(rings[0][::-1])
            _set_uv(f, uvl, flag, {v: uv for v, uv in zip(rings[0], flat_uv[0])})
            if not cap0:
                drop.append(f)
        if len(rings[-1]) > 1:
            f = bm.faces.new(rings[-1])
            _set_uv(f, uvl, flag, {v: uv for v, uv in zip(rings[-1], flat_uv[-1])})
            if not cap1:
                drop.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="FACES_ONLY")
    return bm_to_obj(name, bm, mat)


def disc(name, r, seg, z, cx, cy, mat):
    """Single upward-facing n-gon."""
    bm = bmesh.new()
    uvl, flag = _uv(bm)
    pts = circle(r, seg, cx, cy)
    vs = [bm.verts.new((x, y, z)) for (x, y) in pts]
    _set_uv(bm.faces.new(vs), uvl, flag, dict(zip(vs, pts)))
    return bm_to_obj(name, bm, mat)


def prism(name, pts, t0, t1, axis="Z", mat=None):
    return loft(name, [(t0, pts), (t1, pts)], axis, mat=mat)


def flared(name, outline, t_face, t_end, chamfer, axis, mat, over=0.0015):
    """Cutter for an opening in a face at t_face running to t_end; `outline(offset)` returns the
    opening outline grown by `offset`. A 45 deg entry flare models the chamfer on the cut edge.
    Keep chamfer+over below the tightest bend radius of the outline or it self-intersects."""
    s = 1.0 if t_end > t_face else -1.0
    if chamfer <= 0:
        return loft(name, [(t_face - s * over, outline(0.0)), (t_end, outline(0.0))], axis, mat=mat)
    return loft(name, [(t_face - s * over, outline(chamfer + over)), (t_face + s * chamfer, outline(0.0)),
                       (t_end, outline(0.0))], axis, mat=mat)


def inlay_strip(name, path, w, t_floor, t_top, chamfer, axis, mat, cap0, cap1, cap_seg):
    """A strip along `path` (2D, in the face plane) from t_floor up to t_top along the face normal,
    with a modelled chamfer on its exposed top edge. The hidden floor face is dropped. Its top is
    unwrapped straight (along the path), so a long curved lane is one thin strip in the mask."""
    c = min(chamfer, w * 0.3)
    s = 1.0 if t_top > t_floor else -1.0
    full = strip_outline(path, w, cap0, cap1, cap_seg)
    if c <= 0:
        _, flat = strip_outline(path, w, cap0, cap1, cap_seg, uv=True)
        return crisp(loft(name, [(t_floor, full), (t_top, full)], axis, mat=mat, cap0=False, cap1_uv=flat), 35.0)
    inner, flat = strip_outline(path, w - 2 * c, cap0, cap1, cap_seg, uv=True)
    ob = loft(name, [(t_floor, full), (t_top - s * c, full), (t_top, inner)], axis, mat=mat, cap0=False, cap1_uv=flat)
    return crisp(ob, 35.0)


# ============================================================================ machined-part helpers
def rings_module(z0, z1, top_r, bot_c=0.0008, grooves=(), n=3):
    """Wall profile [(z, inset)] of a machined block: chamfered seat, parting lines / seams as
    shallow grooves [(z_centre, width, depth)], and a rounded top edge of radius top_r."""
    out = [(z0, bot_c * 0.6), (z0 + bot_c, 0.0)]
    for zc, w, dpt in sorted(grooves):
        out += [(zc - w / 2, 0.0), (zc - w * 0.12, dpt), (zc + w * 0.12, dpt), (zc + w / 2, 0.0)]
    for k in range(n + 1):
        a = math.radians(90.0 * k / n)
        out.append((z1 - top_r + top_r * math.sin(a), top_r * (1.0 - math.cos(a))))
    return out


def ring_slab(name, w, d, r, rings, seg, mat=None, cx=0.0, cy=0.0, axis="Z", cap0=True, cap1=True):
    """Rounded-rectangle block whose wall follows `rings` [(t, inset)]."""
    return loft(name, [(t, rrect(w - 2 * i, d - 2 * i, r - i, seg, cx, cy)) for t, i in rings], axis, mat=mat,
                cap0=cap0, cap1=cap1, seam=2 * (seg + 1))      # the strip's seam: left end of the rear face


def circle_like_rrect(r, seg, cx=0.0, cy=0.0):
    """A circle with a rounded rectangle's point count and order (so the two can be lofted)."""
    return [(cx + r * math.cos(math.radians(a0 + 90.0 * i / seg)), cy + r * math.sin(math.radians(a0 + 90.0 * i / seg)))
            for a0 in (-90.0, 0.0, 90.0, 180.0) for i in range(seg + 1)]


def shell(name, w, d, r, z0, z1, top_r, grooves, seg, mat, lod, bot_c=0.0008, pocket=None, mouth=None):
    """A machined block as one loft: seat chamfer, wall with its parting lines, rounded top edge,
    then the top face running inward to `pocket` (w, d, r, depth, cy: a milled relief whose floor
    closes the part) or to `mouth` (a circle of that radius, for a bore cut afterwards). The whole
    skin is one UV strip; only the pocket floor / cap is a separate island."""
    rings = [(z, rrect(w - 2 * i, d - 2 * i, r - i, seg)) for z, i in rings_module(z0, z1, top_r, bot_c, grooves, lod.fillet)]
    if pocket:
        pw, pd, pr, depth, cy = pocket
        c = 0.0004
        rings += [(z1, rrect(pw + 2 * c, pd + 2 * c, pr + c, seg, 0.0, cy)), (z1 - c, rrect(pw, pd, pr, seg, 0.0, cy)),
                  (z1 - depth, rrect(pw, pd, pr, seg, 0.0, cy))]
    if mouth:
        rings.append((z1, circle_like_rrect(mouth, seg)))
    return loft(name, rings, "Z", mat=mat, seam=2 * (seg + 1))


def weighted(ob):
    """Face-area weighted normals, keeping the sharp edges: flats stay flat right up to a fillet."""
    m = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA"
    m.weight = 50
    m.keep_sharp = True
    return bake(ob)


def proto(ob):
    """Keep a part's mesh as a stamp and drop its object."""
    me = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    return me


def stamp(me, loc, rot=None, name="stamp"):
    """A copy of a stamp mesh, placed (and turned) in the layer's frame."""
    ob = link(bpy.data.objects.new(name, me.copy()))
    ob.data.transform(Matrix.Translation(Vector(loc)) @ (rot if rot is not None else Matrix.Identity(4)))
    return ob


# A part modelled pointing up (+Z), turned to point out of a face.
OUT = {
    ("Y", -1): Matrix.Rotation(math.radians(90.0), 4, "X"),      # front
    ("Y", 1): Matrix.Rotation(math.radians(-90.0), 4, "X"),      # rear
    ("X", 1): Matrix.Rotation(math.radians(90.0), 4, "Y"),       # right
    ("X", -1): Matrix.Rotation(math.radians(-90.0), 4, "Y"),     # left
    ("Z", 1): Matrix.Identity(4),
}

_CACHE: dict = {}


def fasteners(lod, M):
    """Stamps: an M4 socket cap screw, an M2 countersunk screw, an M3 slotted terminal screw."""
    if "fast" in _CACHE:
        return _CACHE["fast"]
    out = {}
    r, h, c = 0.0033, 0.0036, 0.0004
    ob = lathe("cap", [(0.0, 0.0), (r, 0.0), (r, h - c), (r - c, h), (0.0, h)], lod.c_s, M["silver"])
    cut(ob, [prism("hex", circle(0.00175, 6, 0.0, 0.0, math.radians(30)), h - 0.0021, h + 0.001, mat=M["silver"])])
    out["cap"] = proto(crisp(ob, 40.0))
    r = 0.0015
    ob = lathe("csk", [(0.0, -0.0006), (r, -0.0006), (r, -0.00012), (r - 0.00012, 0.0), (0.0, 0.0)], 10, M["silver"])
    cut(ob, [prism("hex", circle(0.00072, 6, 0.0, 0.0, math.radians(30)), -0.00045, 0.001, mat=M["silver"])])
    out["csk"] = proto(crisp(ob, 40.0))
    r, h = 0.0019, 0.0011
    ob = lathe("slot", [(0.0, 0.0), (r, 0.0), (r, h * 0.45), (r * 0.82, h * 0.86), (r * 0.5, h), (0.0, h)], lod.c_s,
               M["brass"])
    cut(ob, [prism("slit", [(-0.003, -0.00028), (0.003, -0.00028), (0.003, 0.00028), (-0.003, 0.00028)],
                   h - 0.00055, h + 0.001, mat=M["brass"])])
    out["slot"] = proto(crisp(ob, 40.0))
    _CACHE["fast"] = out
    return out


def hole_ax(name, axis, u, v, t_face, depth, r, seg, mat, chamfer=0.0003):
    """Round blind hole into a face at t_face along `axis`; depth is signed (the way in)."""
    return flared(name, lambda o: circle(r + o, seg, u, v), t_face, t_face + depth, chamfer, axis, mat)


def seat_screws(cutters, parts, z_top, lod, M, mat):
    """Four M4 socket cap screws in counterbores at the corners of a module's top face."""
    for (x, y) in SCREW_XY:
        cutters.append(hole_ax("cbore", "Z", x, y, z_top, -CBORE_D, CBORE_R, lod.c_s + 4, mat, chamfer=0.0004))
        parts.append(stamp(fasteners(lod, M)["cap"], (x, y, z_top - CBORE_D)))


def dowel(x, y, z_base, M, lod):
    """Ground steel locating pin with a lead-in chamfer, standing PIN_UP proud."""
    c = 0.0007
    ob = lathe("pin", [(PIN_R, z_base - 0.002), (PIN_R, z_base + PIN_UP - c), (PIN_R - c, z_base + PIN_UP),
                       (0.0, z_base + PIN_UP)], lod.c_xs, mat=M["silver"], center=(x, y, 0.0), cap0=False)
    return crisp(ob, lod.small_sharp)


def quad(name, pts, mat):
    """One flat polygon from 3D corners (printed marks)."""
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(p) for p in pts])
    return bm_to_obj(name, bm, mat)


# ---------------------------------------------------------------------------- lettering
def woff_to_ttf(src: Path, dst: Path):
    """Unpack a WOFF 1.0 container into the sfnt Blender can load."""
    import zlib
    data = src.read_bytes()
    sig, flavor, _length, n = struct.unpack_from(">4sIIH", data, 0)
    assert sig == b"wOFF"
    tables = []
    for i in range(n):
        tag, off, comp, orig, checksum = struct.unpack_from(">4sIIII", data, 44 + 20 * i)
        raw = data[off:off + comp]
        tables.append((tag, checksum, zlib.decompress(raw) if comp < orig else raw))
    es = n.bit_length() - 1
    out = bytearray(struct.pack(">IHHHH", flavor, n, 16 << es, es, 16 * n - (16 << es)))
    pos = 12 + 16 * n
    body = bytearray()
    for tag, checksum, raw in tables:
        out += struct.pack(">4sIII", tag, checksum, pos + len(body), len(raw))
        body += raw + b"\0" * (-len(raw) % 4)
    dst.write_bytes(bytes(out + body))


PLEX_WOFF = ROOT / "node_modules" / "@fontsource" / "ibm-plex-mono" / "files" / "ibm-plex-mono-latin-500-normal.woff"


def _text_mesh(s, lod, track):
    if "font" not in _CACHE:
        f = None
        if PLEX_WOFF.exists():                 # the site's own mono face
            ttf = Path(tempfile.gettempdir()) / "instrument-plex-mono-500.ttf"
            woff_to_ttf(PLEX_WOFF, ttf)
            f = bpy.data.fonts.load(str(ttf))
        else:
            print("[text] IBM Plex Mono not found in node_modules; using Blender's built-in font")
        _CACHE["font"] = f
    cu = bpy.data.curves.new("t", "FONT")
    cu.body = s
    if _CACHE["font"] is not None:
        cu.font = _CACHE["font"]
    cu.size = 1.0
    cu.resolution_u = lod.text
    cu.space_character = track
    ob = link(bpy.data.objects.new("t", cu))
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    return me


# Text space (x along the line, y up, z out of the face) -> the layer's frame, per face.
FACE = {
    "front": Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))),
    "top": Matrix.Identity(4),
    "right": Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))),
}


def text(s, cap, mat, lod, origin, face="front", align="left", track=1.08, vcenter=False):
    """Lettering as flat geometry (it stays sharp at any distance): cap height `cap`, anchored at
    `origin` on its baseline (left / center / right), lying on `face`."""
    if "cap_unit" not in _CACHE:
        h = _text_mesh("H", lod, 1.0)
        _CACHE["cap_unit"] = max(v.co.y for v in h.vertices)
        bpy.data.meshes.remove(h)
    me = _text_mesh(s, lod, track)
    k = cap / _CACHE["cap_unit"]
    xs = [v.co.x for v in me.vertices]
    x0, x1 = min(xs), max(xs)
    dx = {"left": -x0, "center": -(x0 + x1) / 2, "right": -x1}[align]
    dy = -_CACHE["cap_unit"] / 2 if vcenter else 0.0
    me.transform(Matrix.Translation(Vector(origin)) @ FACE[face] @ Matrix.Scale(k, 4) @ Matrix.Translation((dx, dy, 0.0)))
    me.materials.append(mat)
    return link(bpy.data.objects.new("text", me))


# ============================================================================ materials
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
        if "alpha" in s:
            bsdf.inputs["Alpha"].default_value = s["alpha"]
            m.surface_render_method = "BLENDED"
        if "emission" in s:
            bsdf.inputs["Emission Color"].default_value = (*hex_lin(s["emission"]), 1.0)
            bsdf.inputs["Emission Strength"].default_value = s.get("emission_strength", 1.0)
        if "turn" in s:
            m["turn"] = [float(s["turn"][0]), float(s["turn"][1])]
        m.use_backface_culling = True          # closed / hidden-back parts -> doubleSided: false
        m.diffuse_color = (*col, s.get("alpha", 1.0))
        m.metallic = s["metallic"]
        m.roughness = s["roughness"]
        mats[name] = m
    # the gauge bezel is turned about the dial's centre (store-local glTF x, z)
    mats["brass_turned-dial"]["turn"] = [DIAL_C[0], -DIAL_C[1]]
    return mats


# ============================================================================ event paths
def lane_paths(lod):
    """Centre-lines (Blender XY) of the four inbound brass lanes on the routing bed.

    Each lane starts at a screw terminal on the left ledge, runs forward, bends concentric with
    the bed corner, runs along the front ledge and turns into the socket directly below its
    ingest port (lane k -> port k, a non-crossing fan-out). The final point lies on the socket
    floor under the ingress module (its contact pad)."""
    sx, sy = MW / 2 + SOCKET_GAP, MD / 2 + SOCKET_GAP
    ccx, ccy = -(MW / 2 - MR), -(MD / 2 - MR)          # shared corner centre (bed & socket)
    ledge = BR - RIM - (MR + SOCKET_GAP)                # porcelain ledge width
    d0 = (ledge - 3 * LANE_PITCH) / 2
    paths = []
    for k in range(4):
        d = d0 + k * LANE_PITCH
        rr = MR + SOCKET_GAP + d
        x_l, y_f = -(sx + d), -(sy + d)
        px = PORT_X[k]
        pts = [(x_l, 0.052 - 0.0055 * k), (x_l, ccy)]
        pts += arc_pts((ccx, ccy), rr, 180.0, 270.0, lod.arc, include_start=False)
        pts += [(px - LANE_TURN_R, y_f)]
        pts += arc_pts((px - LANE_TURN_R, y_f + LANE_TURN_R), LANE_TURN_R, 270.0, 360.0,
                       lod.turn, include_start=False)
        pts += [(px, -sy + 0.009)]
        paths.append(pts)
    return paths


# ============================================================================ layers
def build_base(lod, M):
    """PLATFORM: petrol plate, inlaid porcelain routing bed, brass lanes from four screw terminals."""
    sy = MD / 2 + SOCKET_GAP
    z0, z1 = FOOT_H, BED_Z1
    F = fasteners(lod, M)
    # --- petrol plate: a foot line near the bench, rounded top edge
    gap, c = 0.0003, 0.0003
    seg = lod.corner_bed
    rings = [(z, rrect(BW - 2 * i, BD - 2 * i, BR - i, seg))
             for z, i in rings_module(z0, z1, 0.0022, 0.0010, [(z0 + 0.0032, 0.0010, 0.0008)], lod.fillet)
             + [(z1, RIM - gap - c), (z1 - c, RIM - gap), (SOCKET_Z, RIM - gap)]]      # rim, then the bed's pocket
    plate = loft("base", rings, "Z", mat=M["petrol"], seam=2 * (seg + 1))
    cutters = []
    # milled vent slots on the front face, right of centre
    for i in range(7):
        x = 0.0500 + i * 0.0034
        cutters.append(flared("slot", lambda o, x=x: vstadium(0.0015 + 2 * o, 0.0076 + 2 * o, lod.slot, x, 0.0134),
                              -BD / 2, -BD / 2 + 0.0024, 0.0003, "Y", M["petrol"], over=0.0004))
    # handling slots on the short sides
    for sgn in (-1, 1):
        cutters.append(flared("grip", lambda o: stadium(0.040 + 2 * o, 0.0076 + 2 * o, lod.stadium, 0.0, 0.0134),
                              sgn * BW / 2, sgn * (BW / 2 - 0.0040), 0.0007, "X", M["petrol"]))
    # recessed gland plate on the rear edge
    cutters.append(flared("glands", lambda o: rrect(0.060 + 2 * o, 0.0120 + 2 * o, 0.003 + o, 3, 0.046, 0.0132),
                          BD / 2, BD / 2 - 0.0062, 0.0005, "Y", M["petrol"]))
    cut(plate, cutters)
    crisp(plate, 40.0)
    parts = []
    for gx in (0.031, 0.061):                   # two cable glands: hex nut and dome, inside the recess
        g = lathe("gland", [(0.0052, BD / 2 - 0.0062), (0.0052, BD / 2 - 0.0036), (0.0040, BD / 2 - 0.0036),
                            (0.0040, BD / 2 - 0.0016), (0.0032, BD / 2 - 0.0004), (0.0, BD / 2 - 0.0004)],
                  6, M["silver"], axis="Y", center=(gx, 0.0, 0.0132), cap0=False)
        parts.append(crisp(g, 25.0))

    # --- porcelain routing bed panel: a ring round the module socket; lane grooves cut through it
    c = 0.0005
    L = (BW - 2 * RIM - MW - 2 * SOCKET_GAP) / 2          # ledge width: the socket is the panel's inset
    prof = [(SOCKET_Z, 0.0), (BED_Z1 - c, 0.0), (BED_Z1, c), (BED_Z1, L - c), (BED_Z1 - c, L), (SOCKET_Z, L)]
    panel = loft("panel", [(z, rrect(BW - 2 * RIM - 2 * i, BD - 2 * RIM - 2 * i, BR - RIM - i, seg)) for z, i in prof],
                 "Z", mat=M["porcelain"], closed=True, seam=2 * (seg + 1))
    cutters = []
    paths = lane_paths(lod)
    ledge_paths = [p[:-1] + [(p[-1][0], -sy)] for p in paths]      # stop at the socket wall
    for p in ledge_paths:
        cutters.append(flared("groove", lambda o, p=p: strip_outline(p, LANE_CH_W + 2 * o, "round", "square",
                                                                      lod.cap),
                              BED_Z1, SOCKET_Z - 0.001, 0.0003, "Z", M["petrol"], over=0.0003))
    cut(panel, cutters)
    parts.append(crisp(panel, 40.0))

    # --- satin-brass event paths standing just proud of the bed, screw terminals, socket contacts
    for k, (p, full) in enumerate(zip(ledge_paths, paths)):
        parts.append(inlay_strip("lane", p, LANE_W, SOCKET_Z, LANE_TOP, 0.0003, "Z", M["brass"], "round", "flat",
                                 lod.cap))
        x, y = p[0]
        wz = LANE_TOP + 0.0001
        w = ring_slab("washer", 0.0048, 0.0048, 0.0007, [(wz - 0.0006, 0.0), (wz + 0.00035, 0.0), (wz + 0.0006, 0.00025)],
                      2, M["brass"], cx=x, cy=y, cap0=False)
        parts.append(crisp(w, 40.0))
        parts.append(stamp(F["slot"], (x, y, wz + 0.0006), Matrix.Rotation(math.radians(20.0 + 35.0 * k), 4, "Z")))
        parts.append(text(str(k + 1), 0.0030, M["ink"], lod, (x, y + 0.0048, BED_Z1 + PRINT), "top", "center"))
        ex, ey = full[-1]
        parts.append(inlay_strip("trace", [(ex, -sy - 0.0002), (ex, ey)], LANE_W, SOCKET_Z - 0.0003,
                                 SOCKET_Z + 0.00015, 0.0001, "Z", M["brass"], "flat", "round", lod.cap))
    # the bed is held down by countersunk screws where the lanes leave room
    for (x, y) in ((0.104, -0.084), (0.104, 0.084), (-0.104, 0.084)):
        parts.append(stamp(F["csk"], (x, y, BED_Z1 + 0.00006)))

    # --- turned feet on rubber pads, and the dowels that locate the ingest module
    for sx in (-1, 1):
        for sy_ in (-1, 1):
            cxy = (sx * 0.086, sy_ * 0.066, 0.0)
            f = lathe("foot", [(0.0092, 0.0015), (0.0100, 0.0021), (0.0100, FOOT_H + 0.0008)],
                      lod.c_feet, M["petrol"], center=cxy, cap0=False, cap1=False)
            parts.append(crisp(f, lod.small_sharp))
            pad = lathe("pad", [(0.0, 0.0), (0.0082, 0.0), (0.0088, 0.0005), (0.0088, 0.0016)],
                        lod.c_feet, M["rubber"], center=cxy, cap1=False)
            parts.append(crisp(pad, lod.small_sharp))
    for (x, y) in PIN_XY:
        parts.append(dowel(x, y, SOCKET_Z, M, lod))

    # --- engraving: the layer's name, laser-marked on the front face
    parts.append(text("PLATFORM 1/5", 0.0045, M["mark"], lod, (-0.082, -BD / 2 - PRINT, z0 + 0.0072)))

    base = join(plate, parts)
    base.name, base.data.name = "base", "base_geo"
    tidy_materials(base)
    set_origin(base, (0.0, 0.0, 0.0))
    return weighted(base), paths


def port_fitting(x, lod, M):
    """Machined silver bulkhead fitting lining a stadium port: flange, raised lip, sleeve."""
    def outline(o):
        return stadium(PORT_W + 2 * o, PORT_H + 2 * o, lod.stadium, x, PORT_Z)
    yf = FRONT
    prof = [(0.0000, yf + 0.0095),                              # sleeve, inside the port
            (0.0000, yf - 0.0011), (0.0005, yf - 0.0016),       # lead-in
            (0.0014, yf - 0.0016), (0.0018, yf - 0.0012),       # raised lip
            (0.0018, yf - 0.0008), (0.0031, yf - 0.0008),       # flange face
            (0.0035, yf - 0.0004), (0.0035, yf + 0.0002),       # flange edge
            (0.0006, yf + 0.0002), (0.0006, yf + 0.0095)]
    rings = [(t, outline(o)) for (o, t) in prof]
    ob = loft("fitting", rings, "Y", mat=M["silver"], closed=True, drop_bands=(8, 9, 10))
    return crisp(ob, 40.0)


def bus_header(parts, cx, cy, z, M, n=8):
    """Board-to-board header on a module's top: a dark insert with a row of brass contacts."""
    h = 0.0010
    blk = ring_slab("header", 0.046, 0.0086, 0.0016, [(z, 0.0), (z + h - 0.0003, 0.0), (z + h, 0.0003)], 3,
                    M["rubber"], cx=cx, cy=cy, cap0=False)
    parts.append(crisp(blk, 40.0))
    for i in range(n):
        x = cx + (i - (n - 1) / 2) * 0.0050
        parts.append(quad("contact", [(x - 0.0014, cy - 0.0026, z + h + 0.00008), (x + 0.0014, cy - 0.0026, z + h + 0.00008),
                                      (x + 0.0014, cy + 0.0026, z + h + 0.00008), (x - 0.0014, cy + 0.0026, z + h + 0.00008)],
                          M["brass"]))


def build_ingress(lod, M):
    """INGEST: porcelain module, four numbered intake ports in silver fittings, brass risers."""
    z0, z1 = Z_INGRESS, Z_INGRESS + H_INGRESS
    body = shell("ingress", MW, MD, MR, z0, z1, 0.0020, [(BED_Z1 + 0.0024, 0.0010, 0.0008), (z1 - 0.0036, 0.0007, 0.0006)],
                 lod.corner, M["porcelain"], lod, pocket=(0.150, 0.100, 0.008, 0.0012, 0.0))
    cutters, parts = [], []
    for x in PORT_X:
        cutters.append(prism("port", stadium(PORT_W + 0.0012, PORT_H + 0.0012, lod.stadium, x, PORT_Z),
                             FRONT - 0.002, FRONT + 0.0110, axis="Y", mat=M["teal"]))
        cutters.append(flared("riser", lambda o, x=x: strip_outline([(x, z0 - 0.003), (x, RISER_TOP)],
                                                                     LANE_CH_W + 2 * o, "square", "round", lod.cap),
                              FRONT, FRONT + 0.0012, 0.0003, "Y", M["teal"], over=0.0004))
    # vent slots through both short sides
    for sgn in (-1, 1):
        for i in range(6):
            y = (i - 2.5) * 0.0056
            cutters.append(flared("vent", lambda o, y=y: vstadium(0.0024 + 2 * o, 0.0150 + 2 * o, lod.slot, y, z0 + 0.0245),
                                  sgn * MW / 2, sgn * (MW / 2 - 0.0050), 0.0004, "X", M["teal"], over=0.0005))
    access_panel(cutters, parts, "Y", 1, MD / 2, 0.0, z0 + 0.0230, 0.120, 0.0180, lod, M, M["porcelain"], M["porcelain"])
    # top: the relief pocket carries the bus header; corner screws
    seat_screws(cutters, parts, z1, lod, M, M["porcelain"])
    cut(body, cutters)
    crisp(body, 40.0)
    bus_header(parts, 0.0, 0.034, z1 - 0.0012, M)
    for k, x in enumerate(PORT_X):
        parts.append(port_fitting(x, lod, M))
        # dark insert tongue with four brass contacts
        tw, th = PORT_W - 0.0062, 0.0014
        tongue = loft("tongue", [(FRONT + 0.0026, stadium(tw, th, 2, x, PORT_Z)),
                                 (FRONT + 0.0108, stadium(tw, th, 2, x, PORT_Z))], "Y", mat=M["rubber"], cap1=False)
        parts.append(crisp(tongue))
        for j in range(4):
            cx_ = x + (j - 1.5) * 0.0029
            zt = PORT_Z + th / 2 + 0.00006
            parts.append(quad("pad", [(cx_ - 0.0009, FRONT + 0.0030, zt), (cx_ + 0.0009, FRONT + 0.0030, zt),
                                      (cx_ + 0.0009, FRONT + 0.0100, zt), (cx_ - 0.0009, FRONT + 0.0100, zt)], M["brass"]))
            yt = FRONT + 0.0026 - 0.00006                 # and its end, which is what the eye meets
            parts.append(quad("tip", [(cx_ - 0.0009, yt, PORT_Z - th / 2), (cx_ + 0.0009, yt, PORT_Z - th / 2),
                                      (cx_ + 0.0009, yt, zt), (cx_ - 0.0009, yt, zt)], M["brass"]))
        parts.append(inlay_strip("riser", [(x, z0 + 0.0001), (x, RISER_TOP)], LANE_W, FRONT + 0.0012,
                                 RISER_FACE, 0.0003, "Y", M["brass"], "flat", "round", lod.cap))
        parts.append(text(str(k + 1), 0.0036, M["ink"], lod, (x, FRONT - PRINT, PORT_Z + 0.0094), "front", "center"))
    parts.append(text("INGEST 2/5", 0.0045, M["ink"], lod, (-0.082, FRONT - PRINT, z0 + 0.0322)))
    for (x, y) in PIN_XY:
        parts.append(dowel(x, y, z1, M, lod))
    ob = join(body, parts)
    ob.name, ob.data.name = "ingress", "ingress_geo"
    tidy_materials(ob)
    set_origin(ob, (0.0, 0.0, z0))
    return weighted(ob)


def puck_mesh(lod, M):
    """Retained-event puck: chamfered disc, a turned ring and a centre dimple on its face."""
    t, r, c = PUCK_T, PUCK_R, 0.0006
    f = -t / 2                                       # front face (toward the cover)
    prof = [(0.0, f + 0.0005), (0.30 * r, f + 0.0005), (0.36 * r, f), (0.66 * r, f), (0.70 * r, f + 0.0003),
            (0.76 * r, f + 0.0003), (0.80 * r, f), (r - c, f), (r, f + c), (r, t / 2 - c), (r - c, t / 2), (0.0, t / 2)]
    ob = lathe("msg_proto", prof, lod.c_puck, M["msg"], axis="Y")
    crisp(ob, 35.0)
    weighted(ob)
    me = ob.data
    me.name = "msg_geo"
    bpy.data.objects.remove(ob, do_unlink=True)
    return me


def access_panel(cutters, parts, axis, sgn, t_face, cu, cv, w, h, lod, M, body_mat, plate_mat):
    """A blanking plate let into a face: a pocket, the plate with a seam all round it, four
    countersunk screws. (cu, cv) is the centre in the face's own two axes."""
    depth, gap, c = 0.0018, 0.0007, 0.0003
    cutters.append(flared("pocket", lambda o: rrect(w + 2 * o, h + 2 * o, 0.0030 + o, 3, cu, cv),
                          t_face, t_face - sgn * depth, 0.0003, axis, body_mat))
    t1 = t_face - sgn * 0.00025
    pw, ph = w - 2 * gap, h - 2 * gap
    plate = loft("plate", [(t_face - sgn * depth, rrect(pw, ph, 0.0023, 3, cu, cv)),
                           (t1 - sgn * c, rrect(pw, ph, 0.0023, 3, cu, cv)),
                           (t1, rrect(pw - 2 * c, ph - 2 * c, 0.0023 - c, 3, cu, cv))], axis, mat=plate_mat, cap0=False)
    parts.append(crisp(plate, 40.0))
    F = fasteners(lod, M)
    for su in (-1, 1):
        for sv in (-1, 1):
            u, v = cu + su * (pw / 2 - 0.0042), cv + sv * (ph / 2 - 0.0042)
            parts.append(stamp(F["csk"], _co(u, v, t1 + sgn * 0.00005, axis), OUT[(axis, sgn)]))


def build_queue(lod, M):
    """PERSIST (durable outbox): teal module; eight retained-event pucks in a channel behind a
    frosted inspection cover held by a silver retaining frame."""
    z0, z1 = Z_QUEUE, Z_QUEUE + H_QUEUE
    F = fasteners(lod, M)
    body = shell("queue", MW, MD, MR, z0, z1, 0.0016, [(z0 + 0.0022, 0.0010, 0.0008)], lod.corner, M["teal"], lod,
                 pocket=(0.150, 0.092, 0.008, 0.0012, 0.010))
    pane_o = lambda o: stadium(2 * (CH_HALF_L + PANE_GROW + o), CH_H + 2 * (PANE_GROW + o), lod.stadium_l, 0.0, CH_ZC)
    cutters, parts = [], []
    cutters += [
        prism("channel", stadium(2 * CH_HALF_L, CH_H, lod.stadium_l, 0.0, CH_ZC),
              FRONT - 0.002, FRONT + CH_DEPTH, axis="Y", mat=M["teal"]),
        prism("rebate", pane_o(0.0002), FRONT - 0.002, PANE_Y + PANE_T + 0.0002, axis="Y", mat=M["teal"]),
    ]
    # blanking plates on both short sides and the rear
    for sgn in (-1, 1):
        access_panel(cutters, parts, "X", sgn, sgn * MW / 2, 0.0, z0 + 0.0195, 0.096, 0.0190, lod, M, M["teal"], M["teal"])
    access_panel(cutters, parts, "Y", 1, MD / 2, 0.0, z0 + 0.0195, 0.136, 0.0190, lod, M, M["teal"], M["teal"])
    # top: the relief pocket (set back from the channel) carries the bus header; corner screws
    seat_screws(cutters, parts, z1, lod, M, M["teal"])
    cut(body, cutters)
    crisp(body, 40.0)
    bus_header(parts, 0.0, 0.038, z1 - 0.0012, M)

    # silver retaining frame: plate proud of the face, stadium aperture, six countersunk screws
    c = 0.0004
    fr = lambda o: rrect(FRAME_W + 2 * o, FRAME_H + 2 * o, 0.0042 + o, 4, 0.0, CH_ZC)
    frame = loft("frame", [(FRONT + 0.0002, fr(0.0)), (FRONT - FRAME_T + c, fr(0.0)), (FRONT - FRAME_T, fr(-c))], "Y",
                 mat=M["silver"])                 # closed, so the aperture cuts clean through
    ap_w, ap_h = 2 * CH_HALF_L + 0.0016, CH_H + 0.0016
    cut(frame, [flared("aperture", lambda o: stadium(ap_w + 2 * o, ap_h + 2 * o, lod.stadium_l, 0.0, CH_ZC),
                       FRONT - FRAME_T, FRONT + 0.001, 0.0005, "Y", M["silver"])])
    parts.append(crisp(frame, 40.0))
    yf = FRONT - FRAME_T - 0.00005
    for (x, dz) in ((-0.0792, -0.0076), (-0.0792, 0.0076), (0.0792, -0.0076), (0.0792, 0.0076), (0.0, -0.0096), (0.0, 0.0096)):
        parts.append(stamp(F["csk"], (x, yf, CH_ZC + dz), OUT[("Y", -1)]))

    # inside the channel: a sprung follower on the left, a gate on the right (the queue's direction)
    fy = PANE_Y + PANE_T + 0.0008 + PUCK_T / 2
    fz = CH_ZC - CH_H / 2 + PUCK_R + 0.0002
    spring = [(0.0030 + (0.0016 if i % 2 else 0.0), -0.0705 + i * 0.0011) for i in range(12)]
    sp = lathe("spring", spring, 12, M["silver"], axis="X", center=(0.0, fy, fz), cap0=False, cap1=False)
    parts.append(crisp(sp, 70.0))
    x1 = PUCK_X0 - PUCK_R - 0.0004
    fo = lathe("follower", [(0.0, -0.0584), (0.0056, -0.0584), (0.0060, -0.0580), (0.0060, x1 - 0.0004), (0.0056, x1),
                            (0.0, x1)], 16, M["silver"], axis="X", center=(0.0, fy, fz))
    parts.append(crisp(fo, 40.0))
    gx = PUCK_X0 + 7 * PUCK_PITCH + PUCK_R + 0.0004
    gate = loft("gate", [(gx, rrect(0.0052, CH_H - 0.0010, 0.0006, 2, fy, CH_ZC)),
                         (gx + 0.0022, rrect(0.0052, CH_H - 0.0010, 0.0006, 2, fy, CH_ZC))], "X", mat=M["silver"])
    parts.append(crisp(gate, 40.0))

    # print: graduations along the cover's lower edge, the layer's name and what the window shows
    ty = PANE_Y - PRINT
    zb = CH_ZC - ap_h / 2 + 0.0006
    for i in range(21):
        x = -0.060 + i * 0.006
        major = i % 5 == 0
        w, hgt = (0.00032, 0.0030) if major else (0.00022, 0.0018)
        parts.append(quad("tick", [(x - w, ty, zb), (x + w, ty, zb), (x + w, ty, zb + hgt), (x - w, ty, zb + hgt)], M["ink"]))
    parts.append(text("PERSIST 3/5", 0.0042, M["mark"], lod, (-0.082, FRONT - PRINT, z0 + 0.0290)))
    parts.append(text("OUTBOX", 0.0042, M["mark"], lod, (0.082, FRONT - PRINT, z0 + 0.0290), "front", "right"))
    for (x, y) in PIN_XY:
        parts.append(dowel(x, y, z1, M, lod))
    ob = join(body, parts)
    ob.name, ob.data.name = "queue", "queue_geo"
    tidy_materials(ob)
    set_origin(ob, (0.0, 0.0, z0))
    weighted(ob)

    # frosted inspection cover: its own node, so the site can blend it (and the bake can see past it)
    c = 0.0004
    pane = loft("cover", [(PANE_Y + PANE_T, pane_o(0.0)), (PANE_Y + c, pane_o(0.0)), (PANE_Y, pane_o(-c))], "Y",
                mat=M["frost"])
    crisp(pane, 35.0)
    pane.data.name = "cover_geo"
    set_origin(pane, (0.0, PANE_Y, CH_ZC))
    parent_keep(pane, ob)

    me = puck_mesh(lod, M)                       # retained-event pucks: shared mesh, one object each
    pucks = []
    for i in range(8):
        p = link(bpy.data.objects.new(f"msg_{i}", me))
        p.location = (PUCK_X0 + i * PUCK_PITCH, fy, fz)
        parent_keep(p, ob)
        pucks.append(p)
    return ob, pucks, pane


def blade_centerline(theta0, lod):
    r0, r1, k = 0.0150, ROTOR_R - 0.0030, 0.50       # log-spiral -> backward-curved blades
    out = []
    for i in range(lod.blade + 1):
        r = r0 + (r1 - r0) * i / lod.blade
        th = theta0 + k * math.log(r / r0)
        out.append((r * math.cos(th), r * math.sin(th)))
    return out


def build_rotor(lod, M):
    """Dispatcher wheel: back plate, twelve backward-curved blades, a shroud ring with a bell
    mouth, hub with a brass cap. Spins about its own Z (glTF Y)."""
    z = ROTOR_Z
    T, B = M["silver_turned"], M["brass_turned"]
    disc_ = lathe("rotor", [(0.0, z), (ROTOR_R - 0.0006, z), (ROTOR_R, z + 0.0006), (ROTOR_R, z + 0.0018),
                            (ROTOR_R - 0.0006, z + 0.0024), (0.0, z + 0.0024)], lod.c_rotor, T)
    # a balance drilling between two blades
    cut(disc_, [hole_ax("balance", "Z", 0.026 * math.cos(2.2), 0.026 * math.sin(2.2), z + 0.0024, -0.0012, 0.0019, 10, T,
                        chamfer=0.0003)])
    crisp(disc_, 35.0)
    parts = []
    bt = z + 0.0250                                  # blade tops
    w, c = 0.0015, 0.0004
    for i in range(lod.blades):
        th0 = 2 * math.pi * i / lod.blades
        rings = []
        for (zz, ww, tw) in ((z + 0.0022, w, 0.0), (bt - c, w, 1.0), (bt, w - 2 * c, 1.0)):
            cl = blade_centerline(th0 + math.radians(-5.0) * tw, lod)     # a few degrees of twist
            rings.append((zz, strip_outline(cl, ww, "round", "round", 3)))
        parts.append(crisp(loft("blade", rings, "Z", mat=M["silver"], cap0=False), 35.0))
    # shroud ring over the blade tips, curling up into a bell-mouth inlet
    ri, ro, zt = 0.0380, ROTOR_R, bt + 0.0014
    prof = [(ro, bt - 0.0004), (ro, zt - 0.0004), (ro - 0.0004, zt), (ri + 0.0040, zt)]
    for a in (30.0, 60.0, 90.0):                     # quarter-round lip, rising toward the axis
        prof.append((ri + 0.0040 - 0.0040 * math.sin(math.radians(a)), zt + 0.0040 * (1.0 - math.cos(math.radians(a)))))
    prof += [(ri - 0.0008, zt + 0.0040), (ri - 0.0008, zt + 0.0034), (ri + 0.0030, bt - 0.0004)]
    parts.append(crisp(lathe("shroud", prof, lod.c_rotor, T, closed=True), 35.0))
    hub = lathe("hub", [(0.0118, z + 0.0022), (0.0118, z + 0.0296), (0.0110, z + 0.0304), (0.0, z + 0.0304)],
                lod.c_m, T, cap0=False)
    cap = lathe("hubcap", [(0.0078, z + 0.0302), (0.0078, z + 0.0318), (0.0066, z + 0.0330),
                           (0.0040, z + 0.0338), (0.0, z + 0.0340)], lod.c_m, B, cap0=False)
    parts += [crisp(hub, 35.0), crisp(cap, 50.0)]
    for i in range(3):                               # hub cap screws
        a = 2 * math.pi * i / 3 + 0.5
        parts.append(stamp(fasteners(lod, M)["csk"], (0.0096 * math.cos(a), 0.0096 * math.sin(a), z + 0.03045),
                           Matrix.Scale(0.8, 4)))
    rotor = join(disc_, parts)
    rotor.name, rotor.data.name = "rotor", "rotor_geo"
    tidy_materials(rotor)
    set_origin(rotor, (0.0, 0.0, ROTOR_Z))
    return weighted(rotor)


def build_worker(lod, M):
    """DISPATCH: brushed-silver open frame round a bore, the dispatcher wheel inside, a breaker
    lever on the front rail."""
    z0, z1 = Z_WORKER, Z_WORKER + H_WORKER
    body = shell("worker", MW, MD, MR, z0, z1, 0.0016, [(z0 + 0.0022, 0.0010, 0.0008)], lod.corner, M["silver"], lod,
                 mouth=0.0702)
    # bore, with a seat for the bell-mouth ring round its mouth
    prof = [(0.0, BORE_FLOOR), (BORE_R - 0.0015, BORE_FLOOR), (BORE_R - 0.0004, BORE_FLOOR + 0.0004),
            (BORE_R, BORE_FLOOR + 0.0015), (BORE_R, z1 - 0.0012), (0.0704, z1 - 0.0012), (0.0704, z1 + 0.002),
            (0.0, z1 + 0.002)]
    cutters = [lathe("bore", prof, lod.c_bore, M["teal"])]
    win = lambda w, h: (lambda o: rrect(w + 2 * o, h + 2 * o, 0.0045 + o, 4, 0.0, WIN_ZC))
    cutters.append(flared("win_f", win(WIN_W, WIN_H), FRONT, -0.040, 0.0010, "Y", M["silver"]))
    cutters.append(flared("win_r", win(WIN_D, WIN_H), MW / 2, 0.040, 0.0010, "X", M["silver"]))
    cutters.append(flared("win_l", win(WIN_D, WIN_H), -MW / 2, -0.040, 0.0010, "X", M["silver"]))
    # relief slots milled into the corner posts, so the frame's flats break
    for sx in (-1, 1):
        cutters.append(flared("relief", lambda o, sx=sx: vstadium(0.0040 + 2 * o, 0.0200 + 2 * o, lod.slot, sx * 0.0778, WIN_ZC),
                              FRONT, FRONT + 0.0014, 0.0004, "Y", M["silver"], over=0.0005))
        for sy_ in (-1, 1):
            cutters.append(flared("relief", lambda o, sy_=sy_: vstadium(0.0040 + 2 * o, 0.0200 + 2 * o, lod.slot, sy_ * 0.0568, WIN_ZC),
                                  sx * MW / 2, sx * (MW / 2 - 0.0014), 0.0004, "X", M["silver"], over=0.0005))
    # guarded cut-out for the breaker lever
    cutters.append(flared("guard", lambda o: stadium(0.0150 + 2 * o, 0.0052 + 2 * o, lod.slot + 1, BREAKER_X, BREAKER_Z),
                          FRONT, FRONT + 0.0030, 0.0004, "Y", M["teal"], over=0.0006))
    parts = []
    access_panel(cutters, parts, "Y", 1, MD / 2, 0.0, WIN_ZC, 0.120, 0.0220, lod, M, M["silver"], M["silver"])
    seat_screws(cutters, parts, z1, lod, M, M["silver"])
    cut(body, cutters)
    crisp(body, 40.0)
    boss = lathe("boss", [(0.0130, BORE_FLOOR - 0.0005), (0.0130, ROTOR_Z - 0.0005), (0.0125, ROTOR_Z),
                          (0.0, ROTOR_Z)], lod.c_m, M["silver"], cap0=False)
    parts.append(crisp(boss))
    # bell-mouth ring pressed into the bore's mouth (a separate turned part: its seam shows)
    zt = z1 + 0.0003
    ring = [(0.0702, z1 - 0.0012), (0.0702, zt - 0.0003), (0.0699, zt), (0.0668, zt)]
    for a in (30.0, 60.0, 90.0):
        ring.append((0.0668 - 0.0034 * math.sin(math.radians(a)), zt - 0.0034 * (1.0 - math.cos(math.radians(a)))))
    ring += [(0.0634, zt - 0.0042), (0.0642, zt - 0.0042), (0.0642, z1 - 0.0012)]
    parts.append(crisp(lathe("bell", ring, lod.c_bore, M["silver_turned"], closed=True), 35.0))
    # engraving: the layer's name on the front rail, and the breaker's two positions
    parts.append(text("DISPATCH 4/5", 0.0045, M["ink"], lod, (-0.082, FRONT - PRINT, z0 + 0.0048)))
    parts.append(text("CLOSED", 0.0026, M["ink"], lod, (BREAKER_X - 0.0100, FRONT - PRINT, BREAKER_Z - 0.0013), "front", "right"))
    parts.append(text("OPEN", 0.0026, M["ink"], lod, (BREAKER_X + 0.0100, FRONT - PRINT, BREAKER_Z - 0.0013), "front", "left"))
    for (x, y) in PIN_XY:
        parts.append(dowel(x, y, z1, M, lod))
    ob = join(body, parts)
    ob.name, ob.data.name = "worker", "worker_geo"
    tidy_materials(ob)
    set_origin(ob, (0.0, 0.0, z0))
    weighted(ob)
    rotor = build_rotor(lod, M)
    parent_keep(rotor, ob)

    # breaker lever: its own node, pivoting about the vertical; straight out is its half-way point
    lever = lathe("breaker", [(0.0019, 0.0010), (0.0019, 0.0002), (0.0011, -0.0002), (0.0011, -0.0052), (0.0016, -0.0058),
                              (0.0016, -0.0078), (0.0012, -0.0083), (0.0, -0.0083)], 12, M["silver"], axis="Y",
                  cap0=False)
    crisp(lever, 35.0)
    lever.data.transform(Matrix.Translation((BREAKER_X, FRONT + 0.0016, BREAKER_Z)))
    lever.data.name = "breaker_geo"
    set_origin(lever, (BREAKER_X, FRONT + 0.0016, BREAKER_Z))
    lever["throw"] = 0.42                        # radians either side: -closed, +open (glTF Y)
    parent_keep(lever, ob)
    return ob, rotor, lever


def knurl_band(name, r_out, depth, teeth, z0, z1, r_top, mat, cx, cy):
    """Straight-knurled rim: `teeth` ridges round a cylinder, closing in to r_top at the top."""
    n = teeth * 2
    zig = [(cx + (r_out - (depth if i % 2 else 0.0)) * math.cos(2 * math.pi * i / n),
            cy + (r_out - (depth if i % 2 else 0.0)) * math.sin(2 * math.pi * i / n)) for i in range(n)]
    top = circle(r_top, n, cx, cy)
    ob = loft(name, [(z0, zig), (z1 - 0.0004, zig), (z1, top)], "Z", mat=mat, cap0=False, cap1=False)
    return crisp(ob, 28.0)


def build_store(lod, M):
    """OBSERVE: petrol cap. A gauge in a knurled brass bezel under a crystal (its needle is a
    node the site drives with the delivered rate), the status lamp, a folding carry handle."""
    z0, z1 = Z_STORE, Z_TOP
    F = fasteners(lod, M)
    body = shell("store", MW, MD, MR, z0, z1, 0.0024, [(z0 + 0.0022, 0.0010, 0.0008), (z1 - 0.0066, 0.0008, 0.0007)],
                 lod.corner, M["petrol"], lod)
    dx, dy = DIAL_C
    lx, ly = LAMP_C
    hx, hy = HANDLE_C
    cutters, parts = [], []
    # milled slots on the front face (they echo the bed's), finger grips on both short sides
    for i in range(7):
        x = 0.0500 + i * 0.0034
        cutters.append(flared("slot", lambda o, x=x: vstadium(0.0015 + 2 * o, 0.0090 + 2 * o, lod.slot, x, z0 + 0.0122),
                              FRONT, FRONT + 0.0024, 0.0003, "Y", M["petrol"], over=0.0004))
    for i in range(11):
        x = (i - 5) * 0.0034
        cutters.append(flared("slot", lambda o, x=x: vstadium(0.0015 + 2 * o, 0.0090 + 2 * o, lod.slot, x, z0 + 0.0122),
                              MD / 2, MD / 2 - 0.0024, 0.0003, "Y", M["petrol"], over=0.0004))
    for sgn in (-1, 1):
        cutters.append(flared("grip", lambda o: stadium(0.060 + 2 * o, 0.0090 + 2 * o, lod.stadium, 0.0, z0 + 0.0122),
                              sgn * MW / 2, sgn * (MW / 2 - 0.0036), 0.0008, "X", M["petrol"]))
    # pocket for the folded carry handle
    cutters.append(flared("handle", lambda o: rrect(0.0180 + 2 * o, 0.0560 + 2 * o, 0.0060 + o, 5, hx, hy), z1, z1 - 0.0060,
                          0.0006, "Z", M["petrol"]))
    seat_screws(cutters, parts, z1, lod, M, M["petrol"])
    cut(body, cutters)
    crisp(body, 40.0)

    # --- carry handle: two posts and a bar lying in the pocket
    for sgn in (-1, 1):
        post = lathe("post", [(0.0030, z1 - 0.0061), (0.0030, z1 - 0.0034), (0.0, z1 - 0.0034)], 12, M["silver"],
                     center=(hx, hy + sgn * 0.0190, 0.0), cap0=False)
        parts.append(crisp(post, 35.0))
    bar = lathe("bar", [(0.0, hy - 0.0232), (0.0022, hy - 0.0232), (0.0027, hy - 0.0227), (0.0027, hy + 0.0227),
                        (0.0022, hy + 0.0232), (0.0, hy + 0.0232)], 14, M["silver"], axis="Y", center=(hx, 0.0, z1 - 0.0031))
    parts.append(crisp(bar, 35.0))

    # --- gauge: porcelain dial, knurled brass bezel with three screws, printed scale
    Bz = M["brass_turned-dial"]
    parts.append(disc("dialface", DIAL_R, lod.c_dial, FACE_Z, dx, dy, M["porcelain"]))
    bz = Z_TOP + 0.0034
    bez = lathe("bezel", [(BEZEL_RI, FACE_Z - 0.0002), (BEZEL_RI, bz - 0.0007), (BEZEL_RI + 0.0007, bz),
                          (BEZEL_RO - 0.0026, bz), (BEZEL_RO - 0.0020, bz - 0.0006), (BEZEL_RO - 0.0016, bz - 0.0006)],
                lod.c_dial, Bz, center=(dx, dy, 0.0), cap0=False, cap1=False)
    parts.append(crisp(bez, 40.0))
    parts.append(knurl_band("knurl", BEZEL_RO, 0.0008, lod.knurl, Z_TOP - 0.0002, bz - 0.0006, BEZEL_RO - 0.0016, Bz, dx, dy))
    for i in range(3):
        a = math.radians(90.0 + 120.0 * i)
        parts.append(stamp(F["csk"], (dx + 0.0530 * math.cos(a), dy + 0.0530 * math.sin(a), bz + 0.00005)))
    # scale: 0 to 15 events per second over 270 degrees, a graduation every half
    c = Vector((dx, dy))
    pz = FACE_Z + PRINT
    for i in range(31):
        a = math.radians(GAUGE_A0 - i * GAUGE_SWEEP / 30.0)
        L, W = (0.0062, 0.00095) if i % 10 == 0 else ((0.0048, 0.00060) if i % 2 == 0 else (0.0030, 0.00042))
        u = Vector((math.cos(a), math.sin(a)))
        v = Vector((-u.y, u.x))
        r1, r0 = 0.0462, 0.0462 - L
        pts = ccw([tuple(c + u * r0 - v * W / 2), tuple(c + u * r1 - v * W / 2),
                   tuple(c + u * r1 + v * W / 2), tuple(c + u * r0 + v * W / 2)])
        parts.append(flat_poly("tick", pts, pz, M["ink"]))
        if i % 10 == 0:
            q = c + u * 0.0330
            parts.append(text(str(int(round(i * GAUGE_MAX / 30.0))), 0.0050, M["ink"], lod, (q.x, q.y, pz), "top", "center",
                              track=1.0, vcenter=True))
    parts.append(flat_ring("ring", dx, dy, 0.0470, 0.0474, lod.c_dial, pz, M["ink"]))
    parts.append(text("events/s", 0.0034, M["ink"], lod, (dx, dy - 0.0215, pz), "top", "center", track=1.0))

    # --- status lamp surround: knurled brass bezel, a dark o-ring under the lens
    lb = lathe("lampbezel", [(0.0070, Z_TOP), (0.0070, Z_TOP + 0.0017), (0.0075, Z_TOP + 0.0022),
                             (0.0080, Z_TOP + 0.0022)], lod.c_m, M["brass"], center=(lx, ly, 0.0), cap0=False, cap1=False)
    parts.append(crisp(lb, 40.0))
    parts.append(knurl_band("lampknurl", 0.0094, 0.0005, 36, Z_TOP - 0.0002, Z_TOP + 0.0022, 0.0080, M["brass"], lx, ly))
    oring = lathe("oring", [(0.0061, Z_TOP + 0.0003), (0.0064, Z_TOP + 0.0009), (0.0068, Z_TOP + 0.0009),
                            (0.0070, Z_TOP + 0.0003)], lod.c_m, M["rubber"], center=(lx, ly, 0.0), cap0=False, cap1=False)
    parts.append(crisp(oring, 60.0))

    # --- engraving
    parts.append(text("OBSERVE 5/5", 0.0045, M["mark"], lod, (-0.082, FRONT - PRINT, z0 + 0.0100)))

    ob = join(body, parts)
    ob.name, ob.data.name = "store", "store_geo"
    tidy_materials(ob)
    set_origin(ob, (0.0, 0.0, z0))
    weighted(ob)

    # status lamp: faceted lens, one mesh, one material (`lamp`), origin at its seat
    lamp = lathe("status_lamp", [(0.0, Z_TOP), (0.0060, Z_TOP), (0.0060, Z_TOP + 0.0014),
                                 (0.0052, Z_TOP + 0.0027), (0.0034, Z_TOP + 0.0037), (0.0, Z_TOP + 0.0042)],
                 12, M["lamp"], center=(lx, ly, 0.0))
    lamp.data.shade_flat()
    lamp.data.name = "status_lamp_geo"
    set_origin(lamp, (lx, ly, Z_TOP))
    parent_keep(lamp, ob)

    # needle: its own node on the dial's axis, modelled pointing at 0; the site turns it clockwise
    a = math.radians(GAUGE_A0)
    u = Vector((math.cos(a), math.sin(a)))
    v = Vector((-u.y, u.x))
    outline = [c + u * 0.0445 + v * 0.00028, c + v * 0.0010, c - u * 0.0085 + v * 0.0014, c - u * 0.0102,
               c - u * 0.0085 - v * 0.0014, c - v * 0.0010, c + u * 0.0445 - v * 0.00028]
    nz = FACE_Z + 0.0012
    ol = ccw([tuple(q) for q in outline])
    needle = loft("needle", [(nz, ol), (nz + 0.0005, ol)], "Z", mat=M["ink"])
    crisp(needle)
    nhub = lathe("nhub", [(0.0036, FACE_Z + 0.0001), (0.0036, nz + 0.0009), (0.0028, nz + 0.0015),
                          (0.0010, nz + 0.0018), (0.0, nz + 0.0018)], lod.c_s, M["brass"], center=(dx, dy, 0.0), cap0=False)
    crisp(nhub, 50.0)
    needle = join(needle, [nhub])
    needle.name, needle.data.name = "needle", "needle_geo"
    set_origin(needle, (dx, dy, FACE_Z))
    needle["sweep"] = math.radians(GAUGE_SWEEP)     # radians, clockwise from above, 0 -> full scale
    needle["full_scale"] = GAUGE_MAX                # events per second
    parent_keep(needle, ob)

    # crystal: a shallow dome over the dial, its own node (drawn as reflections only)
    r = BEZEL_RI - 0.0002
    dome = [(r, bz - 0.0010)]
    for k in range(1, 7):
        t = k / 6.0
        dome.append((r * (1.0 - t), bz - 0.0010 + 0.0018 * (1.0 - (1.0 - t) ** 2)))
    crystal = lathe("crystal", dome, 48, M["glass"], center=(dx, dy, 0.0), cap0=False)
    crystal.data.shade_smooth()
    crystal.data.name = "crystal_geo"
    set_origin(crystal, (dx, dy, bz - 0.0010))
    parent_keep(crystal, ob)
    return ob, lamp, needle, crystal


def flat_poly(name, pts, z, mat):
    """Single upward-facing polygon (printed markings)."""
    bm = bmesh.new()
    bm.faces.new([bm.verts.new((x, y, z)) for (x, y) in ccw(pts)])
    return bm_to_obj(name, bm, mat)


def flat_ring(name, cx, cy, r0, r1, seg, z, mat):
    """Flat upward-facing annulus (printed ring line)."""
    bm = bmesh.new()
    a = [bm.verts.new((x, y, z)) for (x, y) in circle(r0, seg, cx, cy)]
    b = [bm.verts.new((x, y, z)) for (x, y) in circle(r1, seg, cx, cy)]
    for i in range(seg):
        j = (i + 1) % seg
        bm.faces.new((a[i], b[i], b[j], a[j]))
    for f in bm.faces:
        if f.normal.z < 0:
            f.normal_flip()
    return bm_to_obj(name, bm, mat)


# ============================================================================ assembly
LAYER_NAMES = ("base", "ingress", "queue", "worker", "store")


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


def layer_tree(ob):
    return [ob] + [c for c in ob.children_recursive if c.type == "MESH"]


def to_gltf(x, y, z, nd=5):
    return [round(x, nd), round(z, nd), round(-y, nd) + 0.0]


def build_scene(lod: LOD):
    reset_scene()
    _CACHE.clear()
    M = make_materials()
    t0 = time.time()
    base, paths = build_base(lod, M)
    ingress = build_ingress(lod, M)
    queue, pucks, cover = build_queue(lod, M)
    worker, rotor, breaker = build_worker(lod, M)
    store, lamp, needle, crystal = build_store(lod, M)
    layers = {"base": base, "ingress": ingress, "queue": queue, "worker": worker, "store": store}
    bpy.context.view_layer.update()

    # explode offsets (custom property -> glTF extras): the layer's lift when fully open
    explode = dict(EXPLODE)
    for name in LAYER_NAMES:
        layers[name]["explode"] = explode[name]

    # brass event-path centre-lines for the site's particle animation (node-local glTF frame, Y-up)
    base["event_paths"] = [[c for (x, y) in p for c in to_gltf(x, y, LANE_TOP, 4)] for p in paths]
    ingress["event_paths"] = [[c for pt in ((x, RISER_FACE, 0.0001), (x, RISER_FACE, RISER_TOP - Z_INGRESS),
                                            (x, FRONT + 0.0040, PORT_Z - Z_INGRESS))
                               for c in to_gltf(*pt, nd=4)] for x in PORT_X]

    stats = {name: sum(tri_count(o) for o in layer_tree(ob)) for name, ob in layers.items()}
    print(f"[build] lod={'render' if lod.render else 'export'}  {time.time() - t0:.1f}s  tris drawn={stats}"
          f"  total={sum(stats.values())}")
    return dict(layers=layers, pucks=pucks, rotor=rotor, lamp=lamp, needle=needle, breaker=breaker, cover=cover,
                crystal=crystal, explode=explode, paths=paths, M=M)


def set_explode(sd, factor):
    """Move layers to `factor` x their explode offsets (posters / checks)."""
    for name, ob in sd["layers"].items():
        ob.location.z = LAYER_Z[name] + factor * sd["explode"][name]
    bpy.context.view_layer.update()


# ============================================================================ UVs
NO_BAKE = ("ink", "mark", "lamp", "glass", "frost")   # flat prints, lenses, covers: one neutral texel
NEUTRAL_UV = (1.0 - 3.0 / 512.0, 3.0 / 512.0)        # that texel (kept white / mid-grey by `bake_masks`)
SEE_THROUGH = ("cover", "crystal")                   # transparent nodes: hidden from the bakes


def uv_targets(sd):
    """Every mesh object once; the eight pucks share one mesh, so one of them stands for all."""
    out = []
    for ob in sd["layers"].values():
        for o in layer_tree(ob):
            if o.name.startswith("msg_") and o.name != "msg_3":
                continue
            out.append(o)
    return out


def bake_targets(sd):
    return [o for o in uv_targets(sd) if o.name not in SEE_THROUGH]


def _uv_islands(bm, uvl):
    """Faces grouped by UV connectivity (union-find over shared (vertex, uv) corners)."""
    parent = list(range(len(bm.faces)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen = {}
    for f in bm.faces:
        for l in f.loops:
            uv = l[uvl].uv
            key = (l.vert.index, round(uv.x, 5), round(uv.y, 5))
            g = seen.setdefault(key, f.index)
            ra, rb = find(g), find(f.index)
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for f in bm.faces:
        groups.setdefault(find(f.index), []).append(f)
    return list(groups.values())


def unwrap(objs, size, shape="CONCAVE"):
    """One unique UV set for the whole asset. Lofts and lathes lay out their own UVs as they are
    built (and booleans carry them); anything else is smart-projected. All islands are brought
    to one texel density, what nobody sees (undersides) and what needs no mask (prints, lenses)
    is shrunk, and everything is packed once into the square."""
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in objs:
        me = o.data
        if UV_NAME not in me.uv_layers:
            me.uv_layers.new(name=UV_NAME)
        for l in [l for l in me.uv_layers if l.name != UV_NAME]:
            me.uv_layers.remove(l)
        me.uv_layers[UV_NAME].active = True
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    loose = 0
    for o in objs:
        bm = bmesh.from_edit_mesh(o.data)
        flag = bm.faces.layers.int.get(UV_FLAG)
        for f in bm.faces:
            f.select = flag is None or f[flag] == 0
            loose += f.select
        bm.select_flush_mode()
        bmesh.update_edit_mesh(o.data)
    if loose:
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.0, area_weight=0.0,
                                 correct_aspect=True, scale_to_bounds=False)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    flat = []
    n_isl = 0
    for o in objs:
        bm = bmesh.from_edit_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        bm.verts.index_update()
        uvl = bm.loops.layers.uv.verify()
        names = [m.name.split(".")[0] if m else "" for m in o.data.materials]
        for isl in _uv_islands(bm, uvl):
            n_isl += 1
            nobake = all(names[f.material_index] in NO_BAKE for f in isl) if names else False
            under = all(f.normal.z < -0.7 for f in isl)
            k = 0.02 if nobake else (0.4 if under else 1.0)
            if k == 1.0:
                continue
            loops = [l for f in isl for l in f.loops]
            c = sum((l[uvl].uv for l in loops), Vector((0.0, 0.0))) / len(loops)
            for l in loops:
                l[uvl].uv = c + (l[uvl].uv - c) * k
            if nobake:
                flat.append((o, [f.index for f in isl]))
        bmesh.update_edit_mesh(o.data)
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=6.0 / size, shape_method=shape)
    for o, faces in flat:
        bm = bmesh.from_edit_mesh(o.data)
        bm.faces.ensure_lookup_table()
        uvl = bm.loops.layers.uv.verify()
        for fi in faces:
            for l in bm.faces[fi].loops:
                l[uvl].uv = NEUTRAL_UV
        bmesh.update_edit_mesh(o.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    # how much of the square the layout uses
    area = 0.0
    for o in objs:
        me = o.data
        uv = np.zeros(len(me.loops) * 2, np.float32)
        me.uv_layers[UV_NAME].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        for p_ in me.polygons:
            q = uv[p_.loop_start:p_.loop_start + p_.loop_total]
            area += abs(0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])))
    print(f"[uv] {n_isl} islands, {loose} faces smart-projected, {area * 100:.0f} % of the square used")


# ============================================================================ bakes
def _pixels(img):
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)


def _dilate(chan, cover, rounds):
    """Grow baked texels into the gutters so bilinear and mip sampling never reach empty ones."""
    chan = chan.copy()
    cover = cover.copy()
    for _ in range(rounds):
        acc = np.zeros_like(chan)
        cnt = np.zeros(cover.shape, np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                c = np.roll(np.roll(cover, dy, 0), dx, 1)
                acc += np.roll(np.roll(chan, dy, 0), dx, 1) * c[..., None]
                cnt += c
        grow = (~cover) & (cnt > 0)
        chan[grow] = acc[grow] / cnt[grow][..., None]
        cover = cover | grow
    return chan, cover


def _blur3(a):
    out = a * 4.0
    for d in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        out = out + np.roll(a, d, (0, 1)) * 2.0
    for d in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        out = out + np.roll(a, d, (0, 1))
    return out / 16.0


def _save_rgb(arr, path: Path):
    """arr: float (h, w, 3) in 0..1, bottom row first (Blender's order). 8-bit PNG, data as is."""
    h, w, _ = arr.shape
    img = bpy.data.images.new("_out", w, h, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(arr, 0.0, 1.0)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def _to_webp(png: Path, webp: Path, quality, resize=None):
    """Lossy WebP through ImageMagick (sharp chroma: the channels are independent data)."""
    exe = shutil.which("convert") or shutil.which("magick")
    if not exe:
        raise RuntimeError("ImageMagick `convert` is needed to write the WebP textures")
    cmd = [exe, str(png)]
    if resize:
        cmd += ["-filter", "Box", "-resize", f"{resize}x{resize}"]
    cmd += ["-quality", str(quality), "-define", "webp:method=6", "-define", "webp:use-sharp-yuv=true", str(webp)]
    subprocess.run(cmd, check=True)
    return webp.stat().st_size


def bake_masks(sd, size, spp, threads=4, scratch: Path | None = None):
    """The instrument's mask set: see bake_mask_set."""
    return bake_mask_set(bake_targets(sd), size, spp, MASK_DIR, threads=threads, scratch=scratch, hide=SEE_THROUGH,
                         explode=lambda f: set_explode(sd, f))


def bake_mask_set(targets, size, spp, out_dir: Path, threads=4, scratch: Path | None = None, hide=(), explode=None,
                  scale=1.0):
    """Bake an asset's one mask set in Cycles (CPU) and write it into out_dir.

    targets: the mesh objects that carry the mask; hide: names of see-through nodes kept out of the
    bakes; explode(f): poses the asset assembled (0) / taken apart (1), or None for an asset that
    does not come apart (B then repeats R); scale: model units per real metre (the probe
    distances are real sizes).

    Channels (linear, 8 bit):  R  ambient occlusion, assembled (self + bench)
                               G  curvature: 0.5 flat, toward 1 on convex edges (wear), toward 0
                                  in concave corners (cavity)
                               B  ambient occlusion with every layer at its `explode` offset
    Run after the GLB is exported: it replaces every material with the bake material."""
    t0 = time.time()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.cycles.samples = spp
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 1
    if sc.world is None:
        sc.world = bpy.data.worlds.new("bake")
    sc.world.light_settings.distance = 0.05 * scale   # about 30 % of the instrument's height
    sc.render.bake.margin = 0
    sc.render.bake.use_clear = False

    img = bpy.data.images.new("mask_bake", size, size, alpha=True)
    img.colorspace_settings.name = "Non-Color"

    mat = bpy.data.materials.new("bake")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    ao_in = nt.nodes.new("ShaderNodeAmbientOcclusion")     # rays into the solid: thin = convex edge
    ao_in.inside = True
    ao_in.only_local = True
    ao_in.samples = 16
    ao_in.inputs["Distance"].default_value = 0.0016 * scale
    ao_out = nt.nodes.new("ShaderNodeAmbientOcclusion")    # short rays out: creases and corners
    ao_out.only_local = True
    ao_out.samples = 16
    ao_out.inputs["Distance"].default_value = 0.0030 * scale
    nt.links.new(ao_in.outputs["AO"], comb.inputs[0])
    nt.links.new(ao_out.outputs["AO"], comb.inputs[1])
    nt.links.new(comb.outputs[0], emit.inputs["Color"])
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    nt.nodes.active = tex
    tex.select = True

    explode_given = explode is not None
    explode = explode or (lambda f: None)
    for ob in bpy.context.scene.objects:
        if ob.name in hide:
            ob.hide_render = True
        if ob.type == "MESH":
            me = ob.data
            if not me.materials:
                me.materials.append(mat)
            for i in range(len(me.materials)):
                me.materials[i] = mat
        ob.select_set(False)

    # the bench the instrument stands on
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bench = bm_to_obj("bench", bm, mat)
    bench.scale = (scale, scale, 1.0)
    bench.location.z = -0.0002 * scale
    for o in targets:
        o.select_set(True)
    bpy.context.view_layer.objects.active = targets[0]

    def run(kind):
        img.pixels.foreach_set(np.zeros(size * size * 4, np.float32))
        t = time.time()
        bpy.ops.object.bake(type=kind)
        px = _pixels(img)
        print(f"[bake] {kind:4s} {size}x{size} {sc.cycles.samples} spp  {time.time() - t:.1f}s")
        return px

    explode(0.0)
    a = run("AO")
    cover = a[..., 3] > 0.5
    ao_asm = a[..., 0]
    explode(1.0)
    ao_exp = run("AO")[..., 0] if explode_given else ao_asm
    # curvature with the layers apart, so a seat is a face and not a crease
    sc.cycles.samples = max(4, spp // 8)
    c = run("EMIT")
    explode(0.0)
    FLAT = 0.88                                       # what the inward probe returns on an open flat
    convex = np.clip((FLAT - c[..., 0]) / FLAT * 1.7, 0.0, 1.0)
    cavity = np.clip((1.0 - c[..., 1]) * 1.5, 0.0, 1.0)
    curv = 0.5 + 0.5 * convex - 0.5 * cavity * (1.0 - convex)

    mask = np.stack([ao_asm, curv, ao_exp], -1)
    mask[~cover] = (1.0, 0.5, 1.0)
    soft = _blur3(mask)                              # one tap of noise out; keeps 2-texel edge lines
    w = _blur3(cover.astype(np.float32))[..., None]
    neutral = np.array([1.0, 0.5, 1.0], np.float32)
    mask = np.where(cover[..., None], (soft - (1.0 - w) * neutral) / np.maximum(w, 1e-4), mask)
    mask, _ = _dilate(mask, cover, 8)
    # the neutral texel block that prints and lenses read
    u, v = NEUTRAL_UV
    px, py, r = int(u * size), int(v * size), max(2, size // 256)
    mask[py - r:py + r + 1, px - r:px + r + 1] = (1.0, 0.5, 1.0)
    fill = float(cover.mean())

    out_dir.mkdir(parents=True, exist_ok=True)
    work = scratch or Path(tempfile.mkdtemp(prefix="instrument-bake-"))
    work.mkdir(parents=True, exist_ok=True)
    png = work / f"mask-{size}.png"
    _save_rgb(mask, png)
    sizes = {}
    if size >= 2048:
        sizes["mask-2k.webp"] = _to_webp(png, out_dir / "mask-2k.webp", 86, 2048 if size > 2048 else None)
        sizes["mask-1k.webp"] = _to_webp(png, out_dir / "mask-1k.webp", 84, 1024)
    else:
        # a fast iteration bake: both tiers read the same small map
        sizes["mask-2k.webp"] = _to_webp(png, out_dir / "mask-2k.webp", 86)
        sizes["mask-1k.webp"] = _to_webp(png, out_dir / "mask-1k.webp", 84, min(size, 1024))
    if scratch:                                      # the three channels, side by side, for a look
        _save_rgb(np.concatenate([np.repeat(mask[..., i:i + 1], 3, -1) for i in range(3)], 1), work / "mask-channels.png")
    print(f"[bake] texel fill {fill * 100:.0f} %  {sizes}  {time.time() - t0:.1f}s  (source {png})")
    return sizes


# ============================================================================ detail tile
def write_detail(path: Path, size=256, seed=7):
    """The shared tiling micro-surface, generated (no downloaded texture):
         R, G  slope of an isotropic grain (bead-blast / orange peel when magnified), 0.5 = flat
         B     slope across a brushed streak field (long along U, fine along V), 0.5 = flat
    Periodic in both axes (built in Fourier space)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None] * size
    fx = np.fft.fftfreq(size)[None, :] * size

    def field(shape_fn):
        spec = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) * shape_fn(fx, fy)
        f = np.real(np.fft.ifft2(spec))
        return f / (f.std() + 1e-9)

    # grain: band-limited, wavelengths about 3 to 14 texels, with a little coarse wander
    grain = field(lambda x, y: np.exp(-((np.hypot(x, y) - 34.0) / 16.0) ** 2) + 0.35 * np.exp(-(np.hypot(x, y) / 9.0) ** 2))
    gx = np.roll(grain, -1, 1) - np.roll(grain, 1, 1)
    gy = np.roll(grain, -1, 0) - np.roll(grain, 1, 0)
    k = 0.5 / max(np.abs(gx).max(), np.abs(gy).max())
    # streaks: nearly constant along U (only the 3 lowest U frequencies), all scales along V
    streak = field(lambda x, y: (np.abs(x) <= 3) * (1.0 / (1.0 + (np.abs(y) / 20.0) ** 1.2)) * (np.abs(y) > 1.5))
    sy = np.roll(streak, -1, 0) - np.roll(streak, 1, 0)
    ks = 0.5 / (np.abs(sy).max() * 0.6)
    img = np.stack([0.5 + gx * k, 0.5 + gy * k, np.clip(0.5 + sy * ks, 0.0, 1.0)], -1).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    png = Path(tempfile.mkdtemp(prefix="instrument-detail-")) / "detail.png"
    _save_rgb(img, png)
    n = _to_webp(png, path, 90)
    print(f"[detail] {path.name} {size}x{size}  {n} bytes")
    return n


# ============================================================================ export
def export_glb(sd, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ob in bpy.context.scene.objects:
        ob.select_set(False)
    for ob in sd["layers"].values():
        for o in layer_tree(ob):
            o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=True, export_extras=True,
        export_yup=True, export_apply=True, export_texcoords=True, export_normals=True,
        export_tangents=False, export_vertex_color="NONE", export_attributes=False,
        export_materials="EXPORT", export_image_format="NONE", export_cameras=False,
        export_lights=False, export_animations=False, export_skins=False, export_morph=False,
        export_draco_mesh_compression_enable=False, export_meshopt_compression_enable=False,
        export_use_gltfpack=False,
    )
    return path.stat().st_size


def read_glb(path: Path):
    data = path.read_bytes()
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "not a GLB"
    off, chunks = 12, {}
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunks[ctype] = data[off + 8: off + 8 + clen]
        off += 8 + clen
    return json.loads(chunks[0x4E4F534A].decode("utf-8")), chunks.get(0x004E4942, b""), len(data)


def read_glb_json(path: Path):
    gj, _bin, n = read_glb(path)
    return gj, n


def meshopt_lib():
    so = Path(bpy.utils.resource_path("LOCAL")).parent / "lib" / "libmeshoptimizer.so"
    lib = ctypes.CDLL(str(so))
    z = ctypes.c_size_t
    lib.meshopt_encodeVertexBufferBound.restype = z
    lib.meshopt_encodeVertexBufferBound.argtypes = [z, z]
    lib.meshopt_encodeVertexBuffer.restype = z
    lib.meshopt_encodeVertexBuffer.argtypes = [ctypes.c_void_p, z, ctypes.c_void_p, z, z]
    lib.meshopt_encodeIndexBufferBound.restype = z
    lib.meshopt_encodeIndexBufferBound.argtypes = [z, z]
    lib.meshopt_encodeIndexBuffer.restype = z
    lib.meshopt_encodeIndexBuffer.argtypes = [ctypes.c_void_p, z, ctypes.c_void_p, z]
    lib.meshopt_encodeFilterOct.restype = None
    lib.meshopt_encodeFilterOct.argtypes = [ctypes.c_void_p, z, z, ctypes.c_int, ctypes.c_void_p]
    lib.meshopt_encodeFilterExp.restype = None
    lib.meshopt_encodeFilterExp.argtypes = [ctypes.c_void_p, z, z, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.meshopt_optimizeVertexCache.restype = None
    lib.meshopt_optimizeVertexCache.argtypes = [ctypes.c_void_p, ctypes.c_void_p, z, z]
    lib.meshopt_optimizeVertexFetchRemap.restype = z
    lib.meshopt_optimizeVertexFetchRemap.argtypes = [ctypes.c_void_p, ctypes.c_void_p, z, z]
    lib.meshopt_encodeVertexVersion.argtypes = [ctypes.c_int]
    lib.meshopt_encodeIndexVersion.argtypes = [ctypes.c_int]
    lib.meshopt_encodeVertexVersion(0)        # the EXT_meshopt_compression bitstream
    lib.meshopt_encodeIndexVersion(1)
    return lib


def pack_glb(src: Path, dst: Path):
    """Quantise (KHR_mesh_quantization) and compress (EXT_meshopt_compression) Blender's plain GLB.

    Positions become normalised int16 read directly as metres when the asset is under 1 m (node
    transforms, extras and origins are untouched; one step is 0.03 mm); a larger asset keeps
    float positions behind meshopt's exponential filter (15-bit mantissa). Normals are octahedral
    in int16, UVs normalised uint16, indices uint16. Uses the meshoptimizer library that ships
    inside the bpy module; three.js decodes with its bundled MeshoptDecoder."""
    gj, bin_, _ = read_glb(src)
    lib = meshopt_lib()
    views, acc = gj["bufferViews"], gj["accessors"]
    DT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read(i):
        a = acc[i]
        bv = views[a["bufferView"]]
        assert not bv.get("byteStride"), "interleaved source views are not expected"
        n = NC[a["type"]]
        return np.frombuffer(bin_, DT[a["componentType"]], a["count"] * n,
                             bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], n)

    small = all(max(abs(v) for v in a["min"] + a["max"]) < 1.0
                for m in gj["meshes"] for p in m["primitives"] for a in [acc[p["attributes"]["POSITION"]]])
    comp = bytearray()
    new_views, new_acc, done = [], [], {}
    raw_off = 0

    def add_view(raw: np.ndarray, count, stride, mode, filt=None, target=34962):
        nonlocal raw_off
        if mode == "TRIANGLES":
            bound = lib.meshopt_encodeIndexBufferBound(count, int(raw.max()) + 1)
            buf = (ctypes.c_ubyte * bound)()
            src32 = np.ascontiguousarray(raw, np.uint32)
            n = lib.meshopt_encodeIndexBuffer(buf, bound, src32.ctypes.data_as(ctypes.c_void_p), count)
        else:
            data = np.ascontiguousarray(raw)
            assert data.nbytes == count * stride
            bound = lib.meshopt_encodeVertexBufferBound(count, stride)
            buf = (ctypes.c_ubyte * bound)()
            n = lib.meshopt_encodeVertexBuffer(buf, bound, data.ctypes.data_as(ctypes.c_void_p), count, stride)
        assert n > 0, "meshopt encode failed"
        ext = {"buffer": 0, "byteOffset": len(comp), "byteLength": n, "byteStride": stride, "count": count,
               "mode": mode}
        if filt:
            ext["filter"] = filt
        comp.extend(bytes(buf[:n]))
        comp.extend(b"\0" * (-len(comp) % 4))
        v = {"buffer": 1, "byteOffset": raw_off, "byteLength": count * stride, "target": target,
             "extensions": {"EXT_meshopt_compression": ext}}
        if mode == "ATTRIBUTES":
            v["byteStride"] = stride
        raw_off += count * stride + (-(count * stride) % 4)
        new_views.append(v)
        return len(new_views) - 1

    for mesh in gj["meshes"]:
        for prim in mesh["primitives"]:
            key = (prim["indices"], tuple(sorted(prim["attributes"].items())))
            if key in done:
                prim["indices"], prim["attributes"] = done[key]
                continue
            assert set(prim["attributes"]) <= {"POSITION", "NORMAL", "TEXCOORD_0"}, prim["attributes"]
            idx = np.ascontiguousarray(read(prim["indices"]).ravel(), np.uint32)
            pos = read(prim["attributes"]["POSITION"]).astype(np.float32)
            nor = read(prim["attributes"]["NORMAL"]).astype(np.float32)
            uv = read(prim["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in prim["attributes"] else None
            nv, ni = len(pos), len(idx)
            assert nv <= 65535, "a primitive has more than 65535 vertices"
            # triangle order for the vertex cache, then vertices in first-use order
            idx2 = np.empty(ni, np.uint32)
            lib.meshopt_optimizeVertexCache(idx2.ctypes.data_as(ctypes.c_void_p), idx.ctypes.data_as(ctypes.c_void_p), ni, nv)
            remap = np.empty(nv, np.uint32)
            used = lib.meshopt_optimizeVertexFetchRemap(remap.ctypes.data_as(ctypes.c_void_p),
                                                         idx2.ctypes.data_as(ctypes.c_void_p), ni, nv)
            assert used == nv, "unreferenced vertices in a primitive"
            idx2 = remap[idx2]
            order = np.empty(nv, np.uint32)
            order[remap] = np.arange(nv, dtype=np.uint32)
            pos, nor = pos[order], nor[order]
            if small:
                q = np.zeros((nv, 4), np.int16)
                q[:, :3] = np.round(pos * 32767.0)
                pos_acc = {"bufferView": add_view(q, nv, 8, "ATTRIBUTES"), "componentType": 5122, "normalized": True,
                           "count": nv, "type": "VEC3", "min": q[:, :3].min(0).tolist(), "max": q[:, :3].max(0).tolist()}
            else:
                src = np.ascontiguousarray(pos, np.float32)
                e = np.empty((nv, 3), np.int32)
                lib.meshopt_encodeFilterExp(e.ctypes.data_as(ctypes.c_void_p), nv, 12, 15, src.ctypes.data_as(ctypes.c_void_p), 1)
                dec = ((e << 8) >> 8).astype(np.float64) * np.exp2((e >> 24).astype(np.float64))   # what a reader gets
                pos_acc = {"bufferView": add_view(e, nv, 12, "ATTRIBUTES", "EXPONENTIAL"), "componentType": 5126,
                           "count": nv, "type": "VEC3", "min": dec.min(0).tolist(), "max": dec.max(0).tolist()}
            n4 = np.zeros((nv, 4), np.float32)
            n4[:, :3] = nor
            oct_ = np.empty((nv, 4), np.int16)
            lib.meshopt_encodeFilterOct(oct_.ctypes.data_as(ctypes.c_void_p), nv, 8, 12, n4.ctypes.data_as(ctypes.c_void_p))
            attrs = {}
            new_acc.append(pos_acc)
            attrs["POSITION"] = len(new_acc) - 1
            new_acc.append({"bufferView": add_view(oct_, nv, 8, "ATTRIBUTES", "OCTAHEDRAL"), "componentType": 5122,
                            "normalized": True, "count": nv, "type": "VEC3"})
            attrs["NORMAL"] = len(new_acc) - 1
            if uv is not None:
                uq = np.round(np.clip(uv[order], 0.0, 1.0) * 65535.0).astype(np.uint16)
                new_acc.append({"bufferView": add_view(uq, nv, 4, "ATTRIBUTES"), "componentType": 5123,
                                "normalized": True, "count": nv, "type": "VEC2"})
                attrs["TEXCOORD_0"] = len(new_acc) - 1
            new_acc.append({"bufferView": add_view(idx2, ni, 2, "TRIANGLES", target=34963), "componentType": 5123,
                            "count": ni, "type": "SCALAR"})
            done[key] = (len(new_acc) - 1, attrs)
            prim["indices"], prim["attributes"] = done[key]

    gj["accessors"], gj["bufferViews"] = new_acc, new_views
    gj["buffers"] = [{"byteLength": len(comp)},
                     {"byteLength": raw_off, "extensions": {"EXT_meshopt_compression": {"fallback": True}}}]
    for k in ("extensionsUsed", "extensionsRequired"):
        gj[k] = sorted(set(gj.get(k, [])) | {"EXT_meshopt_compression", "KHR_mesh_quantization"})
    js = json.dumps(gj, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    body = bytes(comp)
    total = 12 + 8 + len(js) + 8 + len(body)
    dst.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                    + struct.pack("<II", len(body), 0x004E4942) + body)
    return total


# ============================================================================ previews
PREVIEWS = {
    # name: (explode, yaw deg (0 = straight at the front, + = from the right), pitch deg, target, distance, lens mm)
    "assembled": (0.0, 24.0, 22.0, (0.0, 0.0, 0.085), 0.66, 70.0),
    "exploded": (1.0, -30.0, 30.0, (0.0, 0.0, 0.135), 0.92, 70.0),
    "close-front": (0.0, 12.0, 10.0, (0.0, -0.076, 0.082), 0.44, 85.0),
    "close-top": (0.0, 20.0, 42.0, (0.0, 0.0, 0.172), 0.46, 85.0),
    "close-open": (1.0, -24.0, 36.0, (0.0, -0.01, 0.155), 0.56, 85.0),
    "side": (0.0, 62.0, 16.0, (0.0, 0.0, 0.085), 0.66, 70.0),
}


def render_previews(sd, out: Path, only=None, size=(640, 480), samples=40, threads=2):
    """Quick Cycles looks at the model itself (plain factors, no bakes): one lamp, a dim room."""
    out.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    for name, lift in (("petrol", 2.0), ("teal", 1.25)):          # as the site lifts the dyed anodise
        b = sd["M"][name].node_tree.nodes.get("Principled BSDF")
        col = b.inputs["Base Color"].default_value
        b.inputs["Base Color"].default_value = (col[0] * lift, col[1] * lift, col[2] * lift, 1.0)
        b.inputs["Metallic"].default_value = 0.7
        b.inputs["Roughness"].default_value = 0.45
    world = bpy.data.worlds.new("preview")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.03, 0.07, 0.07, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    sc.world = world
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3.0)
    floor = bpy.data.materials.new("floor")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.012, 0.03, 0.03, 1.0)
    floor.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.5
    bm_to_obj("floor", bm, floor)

    def lamp(name, loc, energy, size_, color):
        li = bpy.data.lights.new(name, "AREA")
        li.energy, li.size, li.color = energy, size_, color
        ob = link(bpy.data.objects.new(name, li))
        ob.location = loc
        ob.rotation_euler = (Vector((0.0, 0.0, 0.08)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    lamp("key", (-0.45, -0.55, 0.75), 45.0, 0.35, (1.0, 0.93, 0.85))
    lamp("fill", (0.7, -0.5, 0.25), 9.0, 0.6, (0.8, 0.9, 0.95))
    lamp("rim", (0.3, 0.8, 0.45), 14.0, 0.5, (0.8, 0.92, 1.0))
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit = "HORIZONTAL"
    cam.clip_start, cam.clip_end = 0.01, 20.0
    cob = link(bpy.data.objects.new("cam", cam))
    sc.camera = cob
    for name, (ex, yaw, pitch, tgt, dist, lens) in PREVIEWS.items():
        if only and name not in only:
            continue
        set_explode(sd, ex)
        y, p_ = math.radians(yaw), math.radians(pitch)
        t = Vector(tgt)
        cob.location = t + Vector((math.sin(y) * math.cos(p_), -math.cos(y) * math.cos(p_), math.sin(p_))) * dist
        cob.rotation_euler = (t - cob.location).to_track_quat("-Z", "Y").to_euler()
        cam.lens = lens
        sc.render.filepath = str(out / f"{name}.png")
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[preview] {name}  {time.time() - t0:.1f}s  {sc.render.filepath}")
    set_explode(sd, 0.0)


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--posters", action="store_true", help="also render the no-WebGL fallback posters (about 20 min)")
    ap.add_argument("--no-posters", action="store_true", help="(the default now; kept so older commands still run)")
    ap.add_argument("--preview", action="store_true", help="with --posters: quick low-sample poster renders")
    ap.add_argument("--no-verify", action="store_true", help="skip the fresh-session GLB re-import check")
    ap.add_argument("--no-bake", action="store_true", help="keep the mask textures on disk (geometry-only iteration; "
                    "only valid while the UV layout is unchanged)")
    ap.add_argument("--bake-size", type=int, default=2048, help="mask size in pixels (default 2048)")
    ap.add_argument("--bake-spp", type=int, default=128, help="AO samples per texel (default 128)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scratch", type=Path, default=None, help="where to keep the bake's PNG source")
    ap.add_argument("--preview-dir", type=Path, default=None, help="render quick Cycles looks of the model here and stop")
    ap.add_argument("--views", default="", help="comma-separated preview names (default: all)")
    args = ap.parse_args(argv)

    t0 = time.time()
    sd = build_scene(LOD(render=False))
    if args.preview_dir:
        render_previews(sd, args.preview_dir, [v for v in args.views.split(",") if v] or None, threads=min(2, args.threads))
        return
    t = time.time()
    unwrap(uv_targets(sd), args.bake_size)
    print(f"[uv] {time.time() - t:.1f}s")
    plain = Path(tempfile.mkdtemp(prefix="instrument-glb-")) / "plain.glb"
    raw = export_glb(sd, plain)
    size = pack_glb(plain, GLB_PATH)
    gj, _ = read_glb_json(GLB_PATH)
    print(f"[export] {GLB_PATH}  {size} bytes ({size / 1024:.1f} KiB; {raw} before compression)  "
          f"meshes={len(gj.get('meshes', []))} nodes={len(gj.get('nodes', []))} "
          f"materials={[m['name'] for m in gj.get('materials', [])]} ext={gj.get('extensionsUsed', [])}")
    print(f"[explode] {sd['explode']}")
    if size > GLB_BUDGET:
        print(f"[export] WARNING: {size} bytes exceeds the {GLB_BUDGET} byte budget")
    if not (MASK_DIR / "detail.webp").exists():
        write_detail(MASK_DIR / "detail.webp")
    if not args.no_bake:
        bake_masks(sd, args.bake_size, args.bake_spp, args.threads, args.scratch)

    py = sys.executable
    if not args.no_verify:
        subprocess.run([py, str(HERE / "verify_glb.py"), str(GLB_PATH)], check=True)
    if args.posters and not args.no_posters:
        subprocess.run([py, str(HERE / "render_posters.py")] + (["--preview"] if args.preview else []), check=True)
    print(f"[done] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
