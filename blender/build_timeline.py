#!/usr/bin/env python3
"""
The experience station's timeline drum: year gates on two ground bars in a cast cradle, machined
in the hero instrument's family. Generated from an empty scene with bpy + bmesh: no external
assets, no lettering (the page beside it carries the names and the dates).

  hoop     a year gate: a machined ring with a real T-section (a 110 x 32 mm flange outside, a
           42 mm web inside, chamfered edges, a fillet under the flange), 60 graduations
           engraved across its outer face and filled with ink (every fifth long, the four
           quarter marks the full width).
  now      the brass cursor ring of the present: it travels inside the gates.
  clamp    what holds a gate on a bed bar: a split block round the bar with a pinch bolt, a slot
           the gate's flange sits in, and two jaws screwed down over the flange's lips.
  saddle   a cast end frame: an I-section casting (a rim round a recessed web, filleted, five
           ribs a side) with a boss round each bed bar, shaft collars, the tie rods' nuts and
           washers, two screws that hold the scale down, and two levelling feet.
  bar      a ground bed bar; rod a tie rod; scale the graduated bar under the gates (its month
           marks are the site's).
  rail     one metre of a role's rail: an extrusion with a seat for its porcelain strip and a
           parting groove down each side; rail_live the same in brass; inlay one metre of the
           strip; cap the turned end fitting with its set screw.

The UV layout, the mask bake (R occlusion, G curvature) and the GLB compression are the
instrument's (blender/build_instrument.py); the site surfaces the model by material name
(src/world/objects/surface.ts) and assembles the drum from these parts by date
(src/world/objects/timeline.ts): a gate and two clamps to the year, the rails cut to their
roles, the long parts stretched if the axis ever grows past five years.

Usage (from the repo root):
    .blender-venv/bin/python blender/build_timeline.py                  # model, UVs, mask bake (2048, 24 spp)
    .blender-venv/bin/python blender/build_timeline.py --bake-size 1024 --bake-spp 8    # quick look
    .blender-venv/bin/python blender/build_timeline.py --no-bake        # model only (same UV layout)
    .blender-venv/bin/python blender/build_timeline.py --preview /abs.png [--view rest|clamp|saddle|rail]

Outputs: public/models/timeline.glb (meshopt-compressed), public/models/timeline/mask-2k.webp,
mask-1k.webp. World scale, metres. glTF frame: Y up, the drum's axis is the z axis through the
origin, time runs toward -Z; the floor the feet stand on is y = -2.65.

Nodes (every one a root, every one a prototype at the origin)
-------------------------------------------------------------
Extras: hoop.years (the axis the long parts are made for), clamp.angle, saddle.at, bar.x, rod.x,
scale.top, scale.width, now.inner (the ring's bore), inlay.top (over the rail's axis).

hoop, now, cap   turned parts: the node is turned so its local +Y is the part's axis (glTF +Z),
                 which is what the site's lathe-mark finish wants. Place by translation along z.
clamp            modelled at six o'clock under the axis; turn it about z to its bar (+-28 deg).
saddle           modelled in the plane z = 0; stands at z = +-3.12.
bar, rod         modelled on the +x side (x = 1.0305 and 0.70); the other is the same at -x.
scale            on the axis' vertical plane, top face y = -2.21.
rail, rail_live, inlay   one metre, from z = 0 to z = -1, on the axis; scale in z, then move.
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
import bmesh  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import build_instrument as B  # noqa: E402

GLB_PATH = ROOT / "public" / "models" / "timeline.glb"
MASK_DIR = ROOT / "public" / "models" / "timeline"
GLB_BUDGET = 200_000     # bytes, meshopt-compressed
MASK_BUDGET = 140_000    # the 2k mask
TRI_BUDGET = 22_000      # the file's own triangles (the site draws a gate and two clamps to the year)
SCALE = 10.0             # model units per real metre: the bake's probe distances and the site's detail tile

# The same factors as blender/build_instrument.py; the site swaps them by name anyway.
MATERIALS = {
    "petrol":        dict(hex="#102B2C", metallic=0.35, roughness=0.38),
    "silver":        dict(hex="#BFC9C2", metallic=1.0, roughness=0.30),
    "silver_turned": dict(hex="#BFC9C2", metallic=1.0, roughness=0.30),
    "brass":         dict(hex="#C8AD71", metallic=1.0, roughness=0.42),
    "brass_turned":  dict(hex="#C8AD71", metallic=1.0, roughness=0.42),
    "porcelain":     dict(hex="#EDF1E8", metallic=0.0, roughness=0.30),
    "ink":           dict(hex="#16292A", metallic=0.0, roughness=0.55),
}

# ============================================================================ dimensions (m)
# Blender frame while building: X = across, Y = time (glTF -z), Z = height over the drum's axis.
FL = -2.65                  # the floor under the feet
PER_MONTH = 0.13
YEAR = 12 * PER_MONTH
HALF = 2.5 * YEAR           # the gates stand from -HALF to +HALF (five years, six gates)
R1, RF, R0 = 2.150, 2.118, 2.060    # a gate: outer face, under the flange, the web's inner edge
FW, WW = 0.055, 0.021               # half widths of the flange and of the web
SEG = 120                           # round a gate (two to a graduation)
NOW_R1, NOW_R0 = 2.040, 1.965       # the cursor ring clears the gates' webs
BAR_A = math.radians(28.0)          # the bed bars, either side of six o'clock
BAR_R = 0.045
BAR_RHO = R1 + BAR_R                # a gate stands on the bar
BAR_X, BAR_Z = BAR_RHO * math.sin(BAR_A), -BAR_RHO * math.cos(BAR_A)
SADDLE_Y = 3.12                     # the end frames, between the last two gates
SADDLE_R = 2.26                     # their top edge, round the drum's axis
SADDLE_X = 1.33
FOOT_H = 0.13                       # the casting's underside over the floor
YR, YW = 0.14, 0.028                # half depths: the rim, the web
RIM, FIL = 0.058, 0.024             # the rim's width, the fillet into the web
ROD_X, ROD_Z, ROD_R = 0.70, FL + FOOT_H + 0.105, 0.022
SCALE_TOP, SCALE_W, SCALE_T = -SADDLE_R + 0.05, 0.24, 0.05
RAIL_W, RAIL_H, RAIL_R = 0.34, 0.15, 0.045
CAP_R = 0.135
LOD = B.LOD(False)
TURN = (math.pi / 2, 0.0, 0.0)      # a turned part's node: local +Z (its axis) points to -Y, toward the viewer


# ============================================================================ small builders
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


def cbox(name, x0, x1, y0, y1, z0, z1, c, mat):
    """A box from its extents with every edge chamfered by c."""
    lo = (min(x0, x1), min(y0, y1), min(z0, z1))
    hi = (max(x0, x1), max(y0, y1), max(z0, z1))
    bm = bmesh.new()
    B._uv(bm)       # the mask's layers, unset: unwrap lays these faces out itself
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector([lo[i] + (v.co[i] + 0.5) * (hi[i] - lo[i]) for i in range(3)])
    if c > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=c, offset_type="OFFSET", segments=1, profile=0.5,
                        affect="EDGES", clamp_overlap=True)
    ob = B.bm_to_obj(name, bm, mat)
    return B.crisp(ob, 35.0)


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


def chop(ob, limit=1.6):
    """Break the long UV strips the builders lay out (a gate's skin is one strip 13.5 m long) into
    pieces the packer can place: faces move apart by the cell their centre is in."""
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


def offset_poly(pts, d):
    """A closed outline moved inward by d (mitred)."""
    n = len(pts)
    ccw = B.signed_area(pts) > 0
    out = []
    for i in range(n):
        p0, p1, p2 = Vector(pts[i - 1]), Vector(pts[i]), Vector(pts[(i + 1) % n])
        e0, e1 = (p1 - p0).normalized(), (p2 - p1).normalized()
        n0, n1 = Vector((-e0.y, e0.x)), Vector((-e1.y, e1.x))        # left normals: inward for CCW
        m = (n0 + n1).normalized()
        k = d / max(0.4, m.dot(n1))
        out.append(tuple(p1 + m * (k if ccw else -k)))
    return out


def move(ob, m):
    ob.data.transform(m)
    return ob


def paint(ob, mat):
    for i in range(len(ob.data.materials)):
        ob.data.materials[i] = mat
    return ob


def cap_screw(M, r, at, mat=None):
    """A socket cap screw of head radius r, its seat at the origin of `at`, pointing along +Z."""
    F = B.fasteners(LOD, M)
    ob = B.stamp(F["cap"], (0.0, 0.0, 0.0), Matrix.Scale(r / 0.0033, 4))
    return move(paint(ob, mat or M["silver"]), at)


def hex_nut(name, af, h, mat, hole=0.0):
    """A hex nut (across flats af, height h) with both faces chamfered, its seat at z = 0."""
    r = af / math.sqrt(3.0)             # across corners / 2
    c = min(0.14 * af, 0.3 * h)
    prof = [(max(hole, 0.0), 0.0), (r - c, 0.0), (r, c), (r, h - c), (r - c, h), (max(hole, 0.0), h)]
    ob = B.lathe(name, prof, 6, mat, cap0=False, cap1=hole > 0)
    return B.crisp(ob, 25.0)


def washer(name, r, t, mat):
    c = t * 0.35
    ob = B.lathe(name, [(r - c, 0.0), (r, c), (r, t - c), (r - c, t), (r * 0.45, t)], 20, mat, cap0=False, cap1=False)
    return B.crisp(ob, 30.0)


def finish(name, parts, turned=False):
    """Join the parts into one node, one primitive per material, weighted normals."""
    ob = B.join(parts[0], parts[1:])
    ob.name = name
    ob.data.name = name + "_geo"
    B.tidy_materials(ob)
    chop(ob)
    if turned:
        ob.rotation_euler = TURN
    return B.weighted(ob)


FACE_X = {1: Matrix.Rotation(math.pi / 2, 4, "Y"), -1: Matrix.Rotation(-math.pi / 2, 4, "Y")}   # +Z -> +-X
FACE_Y = {1: Matrix.Rotation(-math.pi / 2, 4, "X"), -1: Matrix.Rotation(math.pi / 2, 4, "X")}   # +Z -> +-Y


# ============================================================================ the gates
def build_hoop(M):
    """Built round +Z (the node turns it): the T's flange outside, its web toward the axis."""
    c = 0.004
    up = [(R1, FW - c), (R1 - c, FW), (RF + 0.003, FW), (RF, FW - 0.003), (RF, WW + 0.009),
          (RF - 0.009, WW), (R0 + c, WW), (R0, WW - c)]
    prof = up + [(r, -h) for r, h in reversed(up)]
    ob = B.lathe("hoop", prof, SEG, M["silver_turned"], closed=True)
    # 60 graduations across the outer face, each in the middle of a facet: engraved, ink-filled.
    ticks = []
    for i in range(60):
        quarter, major = i % 15 == 0, i % 5 == 0
        ln, w = (0.094, 0.022) if quarter else (0.080, 0.016) if major else (0.050, 0.011)
        a = 2 * math.pi * (i + 0.25) / 60

        def rect(o, ln=ln, w=w):
            return [(-w / 2 - o, -ln / 2 - o), (w / 2 + o, -ln / 2 - o), (w / 2 + o, ln / 2 + o), (-w / 2 - o, ln / 2 + o)]

        t = B.flared("tick", rect, R1 - 0.0004, R1 - 0.0055, 0.0, "X", M["ink"], over=0.002)
        ticks.append(move(t, Matrix.Rotation(a, 4, "Z")))
    B.cut(ob, [B.join(ticks[0], ticks[1:])])
    B.crisp(ob, 35.0)
    return finish("hoop", [ob], turned=True)


def build_now(M):
    c = 0.004
    prof = [(NOW_R1, 0.007), (NOW_R1, 0.032 - c), (NOW_R1 - c, 0.032), (NOW_R0 + c, 0.032), (NOW_R0, 0.032 - c),
            (NOW_R0, -0.032 + c), (NOW_R0 + c, -0.032), (NOW_R1 - c, -0.032), (NOW_R1, -0.032 + c), (NOW_R1, -0.007),
            (NOW_R1 - 0.006, 0.0)]
    ob = B.lathe("now", prof, SEG, M["brass_turned"], closed=True)
    return finish("now", [B.crisp(ob, 35.0)], turned=True)


def build_clamp(M):
    """At six o'clock: x along the gate's rim, y along the drum, the bar's centre at z = -BAR_RHO."""
    top, bot = -RF, -(BAR_RHO + 0.105)
    hx, hy = 0.085, 0.100
    body = cbox("clamp", -hx, hx, -hy, hy, bot, top, 0.007, M["petrol"])
    B.cut(body, [cbox("slot", -hx - 0.02, hx + 0.02, -FW - 0.002, FW + 0.002, -R1 - 0.002, top + 0.02, 0.0, M["petrol"]),
                 cbox("slit", -0.004, 0.004, -hy - 0.02, hy + 0.02, bot - 0.02, -BAR_RHO, 0.0, M["petrol"])])
    B.crisp(body, 35.0)
    parts = [body]
    for s in (-1, 1):                       # the jaws over the flange's lips, a cap screw each
        y0, y1 = s * (WW + 0.009), s * (hy - 0.002)
        parts.append(cbox("jaw", -hx + 0.010, hx - 0.010, y0, y1, top + 0.0005, top + 0.020, 0.004, M["silver"]))
        parts.append(cap_screw(M, 0.017, Matrix.Translation((0.0, s * 0.079, top + 0.020))))
    # The pinch bolt under the bar: a cap screw's head on one cheek, a nut on the other.
    zb = -(BAR_RHO + BAR_R + 0.030)
    parts.append(cap_screw(M, 0.016, Matrix.Translation((hx, 0.0, zb)) @ FACE_X[1]))
    parts.append(move(hex_nut("nut", 0.030, 0.014, M["silver"]), Matrix.Translation((-hx, 0.0, zb)) @ FACE_X[-1]))
    return finish("clamp", parts)


# ============================================================================ the cradle
def saddle_outline():
    """The casting's outline in the frame's plane (x, z), counter-clockwise: a flat foot, cheeks
    up to a boss round each bed bar, a top edge round the drum's axis between them."""
    rb = 0.115
    zb = FL + FOOT_H
    P = (SADDLE_X, zb + 0.27)
    d = math.hypot(P[0] - BAR_X, P[1] - BAR_Z)
    a_t = math.atan2(P[1] - BAR_Z, P[0] - BAR_X) + math.acos(rb / d)    # the cheek meets the boss on a tangent
    lo, hi = math.radians(10.0), BAR_A                                   # where the top edge runs into the boss
    for _ in range(50):
        mid = (lo + hi) / 2
        q = (SADDLE_R * math.sin(mid), -SADDLE_R * math.cos(mid))
        if math.hypot(q[0] - BAR_X, q[1] - BAR_Z) > rb:
            lo = mid
        else:
            hi = mid
    phi = lo
    q = (SADDLE_R * math.sin(phi), -SADDLE_R * math.cos(phi))
    a_j = math.atan2(q[1] - BAR_Z, q[0] - BAR_X)
    while a_j < a_t:
        a_j += 2 * math.pi
    n_b, n_a = 10, 14
    boss = [(BAR_X + rb * math.cos(a_t + (a_j - a_t) * i / n_b), BAR_Z + rb * math.sin(a_t + (a_j - a_t) * i / n_b))
            for i in range(n_b + 1)]
    arc = [(SADDLE_R * math.sin(phi - 2 * phi * i / n_a), -SADDLE_R * math.cos(phi - 2 * phi * i / n_a))
           for i in range(1, n_a)]
    right = [(SADDLE_X - 0.05, zb), (SADDLE_X, zb + 0.05), P]
    left = [(-x, z) for x, z in reversed(right)]
    return [(0.0, zb)] + right + boss + arc + [(-x, z) for x, z in reversed(boss)] + left


def build_saddle(M):
    out = saddle_outline()
    c = 0.006
    fil = [(YW + FIL * (1 - math.cos(a)), RIM + FIL * (1 - math.sin(a))) for a in (0.0, math.pi / 6, math.pi / 3, math.pi / 2)]
    front = fil + [(YR - c, RIM), (YR, RIM - c), (YR, c), (YR - c, 0.0)]
    prof = front + [(-y, i) for y, i in reversed(front)]
    body = B.loft("saddle", [(y, offset_poly(out, i)) for y, i in prof], "Y", mat=M["petrol"])
    B.crisp(body, 35.0)
    parts = [body]
    zb = FL + FOOT_H

    def top_at(x):                          # the top edge's underside, clear of the bosses
        return -math.sqrt(SADDLE_R ** 2 - x * x) - RIM + 0.012

    for x in (0.0, -0.40, 0.40, -0.84, 0.84):       # ribs across the web's pocket, drafted
        for s in (-1, 1):
            rings = []
            for y, hw in ((YW - 0.004, 0.028), (YR - 0.026, 0.019), (YR - 0.020, 0.014)):
                x0, x1 = x - hw, x + hw
                rings.append((s * y, [(x0, zb + RIM - 0.012), (x1, zb + RIM - 0.012), (x1, top_at(x1)), (x0, top_at(x0))]))
            rib = B.loft("rib", rings, "Y", mat=M["petrol"], cap0=False)
            parts.append(B.crisp(rib, 35.0))
    for sx in (-1, 1):
        bx = sx * BAR_X
        for s in (-1, 1):                   # a shaft collar on the bar either side of its boss
            y0, y1 = s * (YR + 0.004), s * (YR + 0.044)
            col = B.lathe("collar", [(BAR_R - 0.002, y0), (0.074, y0), (0.080, y0 + s * 0.006), (0.080, y1 - s * 0.006),
                                     (0.074, y1), (BAR_R - 0.002, y1)], 16, M["silver"], "Y", (bx, 0.0, BAR_Z),
                          cap0=False, cap1=False)
            parts.append(B.crisp(col, 35.0))
            parts.append(cap_screw(M, 0.011, Matrix.Translation((bx, (y0 + y1) / 2, BAR_Z + 0.078))))
            # the tie rod's washer and nut on the web, in the pocket
            at = Matrix.Translation((sx * ROD_X, s * YW, ROD_Z)) @ FACE_Y[s]
            parts.append(move(washer("washer", 0.052, 0.008, M["silver"]), at))
            parts.append(move(hex_nut("nut", 0.058, 0.030, M["silver"], hole=ROD_R - 0.002),
                              at @ Matrix.Translation((0.0, 0.0, 0.008))))
        # two screws hold the scale down on the top edge
        parts.append(cap_screw(M, 0.017, Matrix.Translation((sx * 0.075, 0.0, SCALE_TOP))))
        # a levelling foot: a turned pad, a ball neck, a threaded stem with a jam nut under the casting
        fx = sx * 1.12
        pad = B.lathe("foot", [(0.0, FL + 0.002), (0.104, FL + 0.002), (0.110, FL + 0.008), (0.110, FL + 0.022),
                               (0.088, FL + 0.036), (0.046, FL + 0.042), (0.034, FL + 0.058), (0.026, FL + 0.064),
                               (0.026, zb + 0.004)], 18, M["silver"], center=(fx, 0.0, 0.0), cap0=False, cap1=False)
        parts.append(B.crisp(pad, 35.0))
        parts.append(move(hex_nut("jam", 0.084, 0.034, M["silver"], hole=0.024), Matrix.Translation((fx, 0.0, zb - 0.036))))
    return finish("saddle", parts)


def run(lo, hi, step=1.0):
    """Stops along a long part, so its skin can be laid out in pieces."""
    n = max(1, round((hi - lo) / step))
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


def build_bar(M):
    e, c = HALF + 0.135, 0.006
    prof = [(0.0, -e), (BAR_R - c, -e), (BAR_R, -e + c)] + [(BAR_R, y) for y in run(-e + 0.3, e - 0.3)] + \
           [(BAR_R, e - c), (BAR_R - c, e), (0.0, e)]
    ob = B.lathe("bar", prof, 16, M["silver"], "Y", (BAR_X, 0.0, BAR_Z))
    return finish("bar", [B.crisp(ob, 35.0)])


def build_rod(M):
    e, c = SADDLE_Y + YW + 0.075, 0.004
    prof = [(0.0, -e), (ROD_R - c, -e), (ROD_R, -e + c)] + [(ROD_R, y) for y in run(-e + 0.2, e - 0.2)] + \
           [(ROD_R, e - c), (ROD_R - c, e), (0.0, e)]
    ob = B.lathe("rod", prof, 10, M["silver"], "Y", (ROD_X, 0.0, ROD_Z))
    return finish("rod", [B.crisp(ob, 35.0)])


def build_scale(M):
    e, c = HALF + 0.06, 0.005
    hw, z1, z0 = SCALE_W / 2, SCALE_TOP, SCALE_TOP - SCALE_T
    sec = [(-hw + c, z0), (hw - c, z0), (hw, z0 + c), (hw, z1 - c), (hw - c, z1), (-hw + c, z1), (-hw, z1 - c), (-hw, z0 + c)]
    small = [(x * 0.96, z0 + (z - z0) * 0.9 + 0.0025) for x, z in sec]
    rings = [(-e, small)] + [(y, sec) for y in run(-e + 0.006, e - 0.006)] + [(e, small)]
    ob = B.loft("scale", rings, "Y", mat=M["silver"])
    return finish("scale", [B.crisp(ob, 35.0)])


# ============================================================================ the rails
def rail_section():
    """The extrusion (x, z), counter-clockwise: rounded corners, a seat for the porcelain strip
    along the top, a parting groove down each side."""
    a, b = RAIL_W / 2, RAIL_H / 2
    rr = B.rrect(RAIL_W, RAIL_H, RAIL_R, 4)
    g = 0.102
    side_r = [(a, -0.006), (a - 0.006, 0.0), (a, 0.006)]
    seat = [(g + 0.003, b), (g, b - 0.003), (g, b - 0.014), (-g, b - 0.014), (-g, b - 0.003), (-g - 0.003, b)]
    side_l = [(-x, -z) for x, z in side_r]
    return rr[0:5] + side_r + rr[5:10] + seat + rr[10:15] + side_l + rr[15:20]


def build_rail(M):
    sec = rail_section()
    small = [(x * 0.965, z * 0.93) for x, z in sec]
    ob = B.loft("rail", [(0.0, small), (0.010, sec), (0.990, sec), (1.0, small)], "Y", mat=M["petrol"])
    return finish("rail", [B.crisp(ob, 35.0)])


def build_inlay(M):
    zt, zb, c = RAIL_H / 2 + 0.004, RAIL_H / 2 - 0.0135, 0.003
    sec = [(-0.1, zb), (0.1, zb), (0.1, zt - c), (0.1 - c, zt), (-0.1 + c, zt), (-0.1, zt - c)]
    low = [(x, min(z, zt - c)) for x, z in sec]
    ob = B.loft("inlay", [(0.0, low), (0.004, sec), (0.996, sec), (1.0, low)], "Y", mat=M["porcelain"])
    prune(ob, lambda ctr, n: n.z < -0.9)
    return finish("inlay", [B.crisp(ob, 35.0)])


def build_cap(M):
    """Built round +Z (the node turns it), the same from both sides so one part serves both ends;
    in its own frame +Y is up, where the set screw is."""
    h = 0.040
    up = [(0.0, h), (0.046, h), (0.052, h - 0.006), (0.094, h - 0.006), (0.100, h), (CAP_R - 0.009, h),
          (CAP_R, h - 0.009)]
    prof = up + [(r, -z) for r, z in reversed(up)]
    ob = B.lathe("cap", prof, 30, M["silver_turned"])
    B.cut(ob, [B.flared("hole", lambda o: B.circle(0.0135 + o, 12), CAP_R, CAP_R - 0.028, 0.0025, "Y", M["silver_turned"],
                        over=0.004)])
    B.crisp(ob, 35.0)
    k = 0.0125 / 0.0033
    screw = cap_screw(M, 0.0125, Matrix.Translation((0.0, CAP_R - 0.007 - 0.0036 * k, 0.0)) @ FACE_Y[1], M["silver_turned"])
    return finish("cap", [ob, screw], turned=True)


# ============================================================================ scene
ORDER = ("hoop", "now", "clamp", "saddle", "bar", "rod", "scale", "rail", "inlay", "cap")
# How much of the common texel density each part keeps: what is long and plain gives way.
TEXELS = {"now": 0.5, "saddle": 0.9, "bar": 0.4, "rod": 0.3, "scale": 0.45, "rail": 0.7, "inlay": 0.5}


def build_scene():
    B.reset_scene()
    M = make_materials()
    nodes = dict(hoop=build_hoop(M), now=build_now(M), clamp=build_clamp(M), saddle=build_saddle(M), bar=build_bar(M),
                 rod=build_rod(M), scale=build_scale(M), rail=build_rail(M), inlay=build_inlay(M), cap=build_cap(M))
    # What the site needs to assemble them (glTF extras, metres and radians).
    nodes["hoop"]["years"] = 5                      # the long parts are made for this many
    nodes["clamp"]["angle"] = BAR_A                 # either side of six o'clock, about the drum's axis
    nodes["saddle"]["at"] = SADDLE_Y                # +-z
    nodes["bar"]["x"] = BAR_X
    nodes["rod"]["x"] = ROD_X
    nodes["scale"]["top"] = SCALE_TOP
    nodes["scale"]["width"] = SCALE_W
    nodes["now"]["inner"] = NOW_R0
    nodes["inlay"]["top"] = RAIL_H / 2 + 0.004
    bpy.context.view_layer.update()
    tris = {k: B.tri_count(o) for k, o in nodes.items()}
    drawn = (tris["hoop"] * 6 + tris["clamp"] * 12 + tris["saddle"] * 2 + tris["bar"] * 2 + tris["rod"] * 2 + tris["scale"]
             + tris["now"] + (tris["rail"] + tris["inlay"] + 2 * tris["cap"]) * 5)
    return dict(nodes=nodes, M=M, tris=tris, drawn=drawn)


def reweigh(objs, size, weights, probe, fit=1.0):
    """A second pass over the instrument's layout: each part's islands are scaled by its weight
    and the square is packed again, into `fit` of its side (what keeps the mask in its byte
    budget; the neutral texel is in the corner that leaves free). `probe` names the part whose
    texel size is reported."""
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    for o in objs:
        k = weights.get(o.name, 1.0)
        if k == 1.0:
            continue
        bm = bmesh.from_edit_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        bm.verts.index_update()
        uvl = bm.loops.layers.uv.verify()
        names = [m.name for m in o.data.materials]
        for isl in B._uv_islands(bm, uvl):
            if names[isl[0].material_index] in B.NO_BAKE:
                continue
            loops = [l for f in isl for l in f.loops]
            c = sum((l[uvl].uv for l in loops), Vector((0.0, 0.0))) / len(loops)
            for l in loops:
                l[uvl].uv = c + (l[uvl].uv - c) * k
        bmesh.update_edit_mesh(o.data)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=6.0 / size, shape_method="CONCAVE")
    # prints and engraving read the neutral texel again
    for o in objs:
        bm = bmesh.from_edit_mesh(o.data)
        uvl = bm.loops.layers.uv.verify()
        names = [m.name for m in o.data.materials]
        for f in bm.faces:
            flat = names and names[f.material_index] in B.NO_BAKE
            for l in f.loops:
                l[uvl].uv = B.NEUTRAL_UV if flat else l[uvl].uv * fit
        bmesh.update_edit_mesh(o.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    area, m2, probe_uv = 0.0, 0.0, 0.0
    for o in objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        uvl = bm.loops.layers.uv.verify()
        for f in bm.faces:
            q = [l[uvl].uv for l in f.loops]
            a = abs(0.5 * sum(q[i].x * q[(i + 1) % len(q)].y - q[(i + 1) % len(q)].x * q[i].y for i in range(len(q))))
            area += a
            if o.name == probe and a > 0:
                m2 += f.calc_area()
                probe_uv += a
        bm.free()
    texel = 1000.0 / (math.sqrt(probe_uv / m2) * size)
    print(f"[uv] repacked: {area * 100:.0f} % of the square used, {texel:.1f} mm to the texel on the {probe} at {size} px")


def live_rail(sd):
    """The brass rail: the extrusion again, with the same UVs, in the live role's metal."""
    rail = sd["nodes"]["rail"]
    live = B.link(bpy.data.objects.new("rail_live", rail.data.copy()))
    live.data.name = "rail_live_geo"
    paint(live, sd["M"]["brass"])
    sd["nodes"]["rail_live"] = live
    return live


def export_glb(sd, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)           # the exporter logs every primitive
    for ob in bpy.context.scene.objects:
        ob.select_set(ob in sd["nodes"].values())
    plain = Path(tempfile.mkdtemp(prefix="timeline-glb-")) / "plain.glb"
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


REQUIRED_NODES = ORDER + ("rail_live",)


def check(path: Path, sd):
    gj, size = B.read_glb_json(path)
    nodes = gj.get("nodes", [])
    names = [n.get("name") for n in nodes]
    mats = [m["name"] for m in gj.get("materials", [])]
    prims = {m["name"]: len(m["primitives"]) for m in gj.get("meshes", [])}
    acc = gj["accessors"]
    tris = sum(acc[p["indices"]]["count"] // 3 for m in gj["meshes"] for p in m["primitives"])
    problems = []
    if size > GLB_BUDGET:
        problems.append(f"size {size} > {GLB_BUDGET}")
    if tris > TRI_BUDGET:
        problems.append(f"{tris} triangles > {TRI_BUDGET}")
    problems += [f"missing node {n}" for n in REQUIRED_NODES if n not in names]
    problems += [f"missing material {m}" for m in MATERIALS if m not in mats]
    problems += [f"unexpected material {m}" for m in mats if m not in MATERIALS]
    if gj.get("images") or gj.get("textures"):
        problems.append("textures present")
    if not all("TEXCOORD_0" in p["attributes"] for m in gj.get("meshes", []) for p in m["primitives"]):
        problems.append("a primitive without UVs")
    print(f"[glb] {path}  {size} bytes ({size / 1024:.1f} KiB)  primitives={prims} ext={gj.get('extensionsUsed', [])}")
    print(f"[tris] {tris} in the file: {sd['tris']}; as drawn for five years (6 gates, 12 clamps, 5 rails) = {sd['drawn']}")
    for n in nodes:
        r = " rot=" + str([round(v, 4) for v in n["rotation"]]) if "rotation" in n else ""
        print(f"  {n['name']:<10}{r}")
    if problems:
        print("[check] FAILED: " + "; ".join(problems))
        return False
    print("[check] OK: nodes, materials, UVs everywhere, no embedded textures, size and triangle budgets.")
    return True


def stage(sd, lift=0.0):
    """Stand the parts as the site assembles them for a five-year axis (for the bake and the
    preview): the prototypes at a middle gate, their repeats as plain copies round them."""
    n = sd["nodes"]
    copies = []

    def copy(proto, loc, rot=None, scale=None):
        dup = B.link(bpy.data.objects.new(proto.name + "_copy", proto.data))
        dup.location = loc
        dup.rotation_euler = rot if rot is not None else proto.rotation_euler
        if scale:
            dup.scale = scale
        copies.append(dup)
        return dup

    gates = [-HALF + YEAR * i for i in range(6)]
    for i, y in enumerate(gates):
        if i == 2:
            n["hoop"].location = (0.0, y, lift)
        else:
            copy(n["hoop"], (0.0, y, lift))
        for s in (-1, 1):
            rot = (0.0, -s * BAR_A, 0.0)
            if i == 2 and s == 1:
                n["clamp"].location, n["clamp"].rotation_euler = (0.0, y, lift), rot
            else:
                copy(n["clamp"], (0.0, y, lift), rot)
    n["saddle"].location = (0.0, -SADDLE_Y, lift)
    copy(n["saddle"], (0.0, SADDLE_Y, lift))
    for k in ("bar", "rod", "scale"):
        n[k].location = (0.0, 0.0, lift)
    copy(n["bar"], (-2 * BAR_X, 0.0, lift))
    copy(n["rod"], (-2 * ROD_X, 0.0, lift))
    n["now"].location = (0.0, HALF - 0.55, lift)
    # the rails, as the site fans them round the axis: the prototype is the one on top
    angles = [160, 126, 92, 58, 24]
    spans = [(1, 8), (5, 24), (12, 30), (29, 56), (55, 58.6)]       # months from January 2022
    for i, (a, (m0, m1)) in enumerate(zip(angles, spans)):
        x, z = math.cos(math.radians(a)) * 1.35, math.sin(math.radians(a)) * 1.35 - 0.25 + lift
        y0, ln = -HALF + m0 * PER_MONTH, (m1 - m0) * PER_MONTH
        if i == 2:
            n["rail"].location, n["rail"].scale = (x, y0, z), (1.0, ln, 1.0)
            n["inlay"].location, n["inlay"].scale = (x, y0 + 0.03, z), (1.0, ln - 0.06, 1.0)
            n["cap"].location = (x, y0, z)
            copy(n["cap"], (x, y0 + ln, z))
        else:
            copy(n["rail"], (x, y0, z), scale=(1.0, ln, 1.0))
            copy(n["inlay"], (x, y0 + 0.03, z), scale=(1.0, ln - 0.06, 1.0))
            copy(n["cap"], (x, y0, z))
            copy(n["cap"], (x, y0 + ln, z))
    if "rail_live" in n:
        n["rail_live"].hide_render = True
    bpy.context.view_layer.update()
    return copies


VIEWS = {  # camera (x, y, z over the floor), aim, vertical field of view
    "rest": ((-8.6, -12.4, 5.6), (0.0, 0.0, 2.3), 30.0),
    "clamp": ((2.6, -2.9, 1.5), (1.0, -0.78, 0.72), 30.0),
    "saddle": ((-2.6, -6.6, 1.7), (0.3, -3.12, 0.5), 32.0),
    "rail": ((-1.6, -4.4, 4.6), (-0.05, -2.3, 3.75), 30.0),
}


def render_preview(sd, out: Path, view: str, samples=32):
    """A quick Cycles still of the model's own factors (no bakes), staged as in the hall."""
    stage(sd, lift=-FL)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 900, 600
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.07, 0.075, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sc.world = world
    cbox("floor", -40, 40, -40, 40, -0.02, 0.0, 0.0, sd["M"]["petrol"])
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
        ob.rotation_euler = (Vector((0.0, 0.0, 2.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    area("key", (-6.0, -7.0, 12.0), 9000.0, 5.0, (1.0, 0.888, 0.768))
    area("rim", (8.0, 9.0, 6.0), 5000.0, 7.0, (0.72, 0.86, 0.95))
    area("fill", (7.0, -8.0, 2.5), 1200.0, 8.0, (0.85, 0.82, 0.76))
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="PNG", help="render a 900 px Cycles still (32 samples, 2 threads) instead of exporting")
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
    reweigh(targets, args.bake_size, TEXELS, "hoop", fit=0.96)
    live_rail(sd)
    size, raw = export_glb(sd, GLB_PATH)
    print(f"[export] {size} bytes ({raw} before compression)")
    ok = check(GLB_PATH, sd)
    if not args.no_bake:
        # The bake's bench is the floor the feet stand on: everything is lifted so it is at zero.
        stage(sd, lift=-FL)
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
