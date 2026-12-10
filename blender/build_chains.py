#!/usr/bin/env python3
"""
The registry station: Proof of Humanity on two chains. Two machined towers of four tiers each
(submitted, vouched, challenge, registered) joined at the registered tier by a lattice bridge.
The site (src/world/objects/chains.ts) draws one tower twice, moves the identity tokens and
keeps its own lights; this script builds what is solid.

    tower      what one tower has once: plinth with a brass band, the turned spindle in its lower
               bearing, the crown cap with its brass collar and the finial's turned base (set
               screw), the registered tier's brass rim band
      names      the four tier names engraved on the rims (the page's own labels, in the site's
                 mono face), ink-filled
      tier_0..3  one mesh, four nodes: the turned ring (rounded lip, drip groove), the porcelain
                 scale let into it with 60 ink-filled graduations, the anodised token track, the
                 spindle's bearing housing and lock collar, three cast brackets, each bolted to
                 the rim with two socket screws
      column_0..2  one mesh, three nodes: a turned post on a foot flange with a stop collar under
                   each bracket and an acorn cap
    span       in the object's own frame: two brass rails with an expansion sleeve at mid-span,
               turned stanchions, a flat-bar lattice riveted at the crossings and to the lower
               chords, cross ties, the token guide, a machined saddle on each registered tier,
               and the two finials (a bevelled octahedron, a rectangular-section ring)
    token      the identity token: a bobbin (two flanges, a waist, an index notch)

Everything is generated from an empty scene with bpy + bmesh; the builders, the UV layout, the
mask bake and the GLB compression are the instrument's (blender/build_instrument.py). Blender
frame: Z up, the front is -Y; in glTF the object's origin is midway between the towers at
mid-height, as the module it replaces (the nodes carry a +2.75 lift: the plinths stand on z = 0
here, for the bake's bench). The second tower exists only in this scene, for the bake and the
preview; it is not exported.

Usage (from the repo root):
    .blender-venv/bin/python blender/build_chains.py                     # model, UVs, mask bake (2048, 32 spp)
    .blender-venv/bin/python blender/build_chains.py --bake-size 1024 --bake-spp 8     # quick look
    .blender-venv/bin/python blender/build_chains.py --no-bake           # model only (same UV layout)
    .blender-venv/bin/python blender/build_chains.py --preview out.png [--view az,el,dist,x,y,z]   # Cycles still, no export

Outputs: public/models/chains.glb (meshopt-compressed), public/models/chains/mask-2k.webp, mask-1k.webp.
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import subprocess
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

MODELS = ROOT / "public" / "models"
GLB_PATH = MODELS / "chains.glb"
MASK_DIR = MODELS / "chains"            # the baked mask lives beside the model
GLB_BUDGET = 260_000                    # bytes, meshopt-compressed
MASK_BUDGET = 160_000                   # the 2k mask
TRI_BUDGET = 47_000                     # drawn: two towers and the bridge (the tokens are the site's count)
SCALE = 10.0                            # model units per real metre: a 1 m bench model, 10 m in the hall

# The site re-surfaces these by name (src/world/objects/surface.ts): the part before "_" is the
# finish; "_turned" asks for lathe marks round the mesh's own Y axis (so only parts turned on the
# tower's axis, or on a column's, carry it).
MATERIALS = {
    "petrol":        dict(hex="#102B2C", metallic=0.35, roughness=0.38),   # cast brackets, ties, token guide
    "petrol_turned": dict(hex="#102B2C", metallic=0.35, roughness=0.38),   # plinth, crown, token tracks
    "silver":        dict(hex="#BFC9C2", metallic=1.0, roughness=0.30),    # screws, stanchions, lattice, saddles
    "silver_turned": dict(hex="#BFC9C2", metallic=1.0, roughness=0.30),    # tier rings, spindle, housings, columns
    "brass":         dict(hex="#C8AD71", metallic=1.0, roughness=0.42),    # rails, chords, rivets, finials
    "brass_turned":  dict(hex="#C8AD71", metallic=1.0, roughness=0.42),    # plinth band, registered rim, collar
    "porcelain":     dict(hex="#EDF1E8", metallic=0.0, roughness=0.30),    # the graduated scales
    "ink":           dict(hex="#16292A", metallic=0.0, roughness=0.55),    # ink-filled engraving
    "token":         dict(hex="#EDF1E8", metallic=0.35, roughness=0.38),   # the site's own instanced material
}

# ============================================================================ dimensions
# In the object's frame (glTF: x right, y up, z to the viewer), as src/world/objects/chains.ts.
LIFT = 2.75                             # the plinths' underside, below the origin
TOWER_X = 3.4
TIER_Y = (-1.55, -0.45, 0.65, 1.75)
NAMES = ("SUBMITTED", "VOUCHED", "CHALLENGE", "REGISTERED")
BRIDGE = ((-TOWER_X + 1.42, TIER_Y[3] + 0.22), (-1.25, TIER_Y[3] + 0.95), (0.0, TIER_Y[3] + 1.25),
          (1.25, TIER_Y[3] + 0.95), (TOWER_X - 1.42, TIER_Y[3] + 0.22))
RAIL_Z = 0.22                           # the two side frames, either side of the token path
CHORD_DROP = 0.30                       # lower chords, straight below the rails

RIM = 1.43                              # a tier's outer wall
LAND = 0.119                            # scale height above the tier's mid-plane
TRACK = 0.155                           # token track height (a token stands on it)
R_COL = 1.50                            # the three columns stand outside the tiers
COL_R = 0.05
COL_A = (30.0, 150.0, 270.0)            # degrees, in the site's convention: (cos a, sin a) on x, z
PLINTH_TOP = -2.45
SEG = 56                                # round a tier
PRINT = 0.0012                          # how far ink floats off its face
CAP = 0.086                             # the names' cap height: 6 % of the tier radius

LOD = B.LOD(False)


# ============================================================================ helpers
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
        mats[name] = m
    return mats


def move(ob, m):
    ob.data.transform(m)
    return ob


def polar(a_deg, r, z=0.0):
    """A point at the site's angle a (x = cos, z = sin) in Blender's frame (the front is -Y)."""
    a = math.radians(a_deg)
    return Vector((r * math.cos(a), -r * math.sin(a), z))


def out_of(direction):
    """Turns a part modelled pointing up (+Z) to point along `direction`."""
    return Vector((0.0, 0.0, 1.0)).rotation_difference(Vector(direction).normalized()).to_matrix().to_4x4()


def arc(c, r, a0, a1, n, first=True):
    return B.arc_pts(c, r, a0, a1, n, include_start=first)


def offset_poly(pts, d):
    """A closed outline moved inward by d (mitred)."""
    n = len(pts)
    ccw = B.signed_area(pts) > 0
    out = []
    for i in range(n):
        p0, p1, p2 = Vector(pts[i - 1]), Vector(pts[i]), Vector(pts[(i + 1) % n])
        e0, e1 = (p1 - p0).normalized(), (p2 - p1).normalized()
        n0, n1 = Vector((-e0.y, e0.x)), Vector((-e1.y, e1.x))
        m = (n0 + n1).normalized()
        k = d / max(0.4, m.dot(n1))
        out.append(tuple(p1 + m * (k if ccw else -k)))
    return out


def finish(parts, name):
    """Join parts into one named object: one primitive per material, weighted normals."""
    ob = B.join(parts[0], parts[1:])
    ob.name, ob.data.name = name, name + "_geo"
    B.tidy_materials(ob)
    return B.weighted(ob)


def box(name, c, ex, ey, ez, mat, ends=True):
    """A bar centred on c with half-axes ex, ey, ez (vectors); `ends` False leaves the ±ex faces off."""
    c, ex, ey, ez = Vector(c), Vector(ex), Vector(ey), Vector(ez)
    bm = bmesh.new()
    v = [bm.verts.new(c + ex * sx + ey * sy + ez * sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    quads = [(0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)] + ([(0, 2, 3, 1), (4, 5, 7, 6)] if ends else [])
    for q in quads:
        bm.faces.new([v[i] for i in q])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    ob = B.bm_to_obj(name, bm, mat)
    if not ends:                            # recalc needs a closed shell to know which way is out
        for p in ob.data.polygons:
            if (Vector(p.center) - c).dot(Vector(p.normal)) < 0:
                p.flip()
    return ob


def sweep(name, centres, ups, section, mat, across=Vector((0.0, -1.0, 0.0)), cap=True):
    """A section [(u, v)] (u across, v along `up`) swept through `centres`; UVs laid out as it is
    built (round the section by distance along the run)."""
    bm = bmesh.new()
    uvl, flag = B._uv(bm)
    n = len(section)
    rings = [[bm.verts.new(c + across * u + up * v) for (u, v) in section] for c, up in zip(centres, ups)]
    girth = [0.0]
    for i in range(n):
        a, b = Vector(section[i]), Vector(section[(i + 1) % n])
        girth.append(girth[-1] + (b - a).length)
    run = 0.0
    for i in range(len(rings) - 1):
        step = (centres[i + 1] - centres[i]).length
        for k in range(n):
            j = (k + 1) % n
            f = bm.faces.new((rings[i][k], rings[i][j], rings[i + 1][j], rings[i + 1][k]))
            for l, uv in zip(f.loops, ((girth[k], run), (girth[k + 1], run), (girth[k + 1], run + step), (girth[k], run + step))):
                l[uvl].uv = uv
            f[flag] = 1
        run += step
    if cap:
        for ring in (rings[0][::-1], rings[-1]):
            f = bm.faces.new(ring)
            for l, uv in zip(f.loops, section if ring is rings[-1] else section[::-1]):
                l[uvl].uv = uv
            f[flag] = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return B.bm_to_obj(name, bm, mat)


def annulus(name, r0, r1, z, seg, mat):
    """A flat ring facing up, unrolled into one straight strip of the mask."""
    bm = bmesh.new()
    uvl, flag = B._uv(bm)
    ro, ri = max(r0, r1), min(r0, r1)
    step = 2 * math.pi * ro / seg
    a = [bm.verts.new((x, y, z)) for (x, y) in B.circle(ro, seg)]
    b = [bm.verts.new((x, y, z)) for (x, y) in B.circle(ri, seg)]
    for i in range(seg):
        j = (i + 1) % seg
        f = bm.faces.new((a[i], a[j], b[j], b[i]))
        for l, uv in zip(f.loops, ((i * step, 0.0), ((i + 1) * step, 0.0), ((i + 1) * step, ro - ri), (i * step, ro - ri))):
            l[uvl].uv = uv
        f[flag] = 1
        f.normal_update()
        if f.normal.z < 0:
            f.normal_flip()
    return B.bm_to_obj(name, bm, mat)


def cap_screw(M, r, at, direction):
    """A socket cap screw's head, seated at `at`, pointing along `direction`; its hex is ink."""
    h = r * 0.9
    head = B.crisp(B.lathe("screw", [(r, 0.0), (r, h * 0.8), (r * 0.82, h), (0.0, h)], 8, M["silver"], cap0=False), 40.0)
    hexa = B.flat_poly("hex", B.circle(r * 0.5, 6), h + PRINT, M["ink"])
    m = Matrix.Translation(Vector(at)) @ out_of(direction)
    return [move(head, m), move(hexa, m)]


def rivet(M, r, at, direction):
    dome = B.lathe("rivet", [(r, 0.0), (r * 0.74, r * 0.48), (0.0, r * 0.7)], 5, M["brass"], cap0=False)
    return move(B.crisp(dome, 60.0), Matrix.Translation(Vector(at)) @ out_of(direction))


def rim_text(s, cap, r, z, mat):
    """A word bent round a cylinder of radius r, centred on the front, its middle at height z."""
    if "cap_unit" not in B._CACHE:
        h = B._text_mesh("H", LOD, 1.0)
        B._CACHE["cap_unit"] = max(v.co.y for v in h.vertices)
        bpy.data.meshes.remove(h)
    unit = B._CACHE["cap_unit"]
    me = B._text_mesh(s, LOD, 1.12)
    k = cap / unit
    xs = [v.co.x for v in me.vertices]
    x0 = (min(xs) + max(xs)) / 2
    for v in me.vertices:
        a = (v.co.x - x0) * k / r
        v.co = Vector(((r + PRINT) * math.sin(a), -(r + PRINT) * math.cos(a), z + (v.co.y - unit / 2) * k))
    me.materials.append(mat)
    return B.link(bpy.data.objects.new("name", me))


# ---------------------------------------------------------------------------- the bridge's curve
def catmull(points, t):
    """three.js CatmullRomCurve3 (centripetal, open) at parameter t, for 2D points."""
    P = [Vector(p) for p in points]
    n = len(P)
    p = (n - 1) * t
    i = min(int(math.floor(p)), n - 2)
    w = p - i
    p0 = P[i - 1] if i > 0 else P[0] * 2 - P[1]
    p1, p2 = P[i], P[i + 1]
    p3 = P[i + 2] if i + 2 < n else P[n - 1] * 2 - P[n - 2]
    d0, d1, d2 = ((p0 - p1).length_squared ** 0.25, (p1 - p2).length_squared ** 0.25, (p2 - p3).length_squared ** 0.25)
    out = []
    for x0, x1, x2, x3 in zip(p0, p1, p2, p3):
        t1 = ((x1 - x0) / d0 - (x2 - x0) / (d0 + d1) + (x2 - x1) / d1) * d1
        t2 = ((x2 - x1) / d1 - (x3 - x1) / (d1 + d2) + (x3 - x2) / d2) * d1
        c2, c3 = -3 * x1 + 3 * x2 - 2 * t1 - t2, 2 * x1 - 2 * x2 + t1 + t2
        out.append(x1 + t1 * w + c2 * w * w + c3 * w * w * w)
    return Vector(out)


class Arch:
    """The bridge's centre line by arc length (as the site's getPointAt), in Blender's frame."""

    def __init__(self, n=400):
        self.pts = [catmull(BRIDGE, i / n) for i in range(n + 1)]
        self.run = [0.0]
        for a, b in zip(self.pts[:-1], self.pts[1:]):
            self.run.append(self.run[-1] + (b - a).length)
        self.length = self.run[-1]

    def at(self, u):
        """Point, unit tangent and unit normal (up) at arc-length fraction u; u may run a little past the ends."""
        s = u * self.length
        if s <= 0.0 or s >= self.length:
            end = 0 if s <= 0.0 else len(self.pts) - 1
            t = (self.pts[1] - self.pts[0] if end == 0 else self.pts[-1] - self.pts[-2]).normalized()
            p = self.pts[end] + t * (s if end == 0 else s - self.length)
        else:
            lo, hi = 0, len(self.run) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if self.run[mid] <= s else (lo, mid)
            f = (s - self.run[lo]) / (self.run[hi] - self.run[lo])
            p = self.pts[lo].lerp(self.pts[hi], f)
            t = (self.pts[hi] - self.pts[lo]).normalized()
        return Vector((p.x, 0.0, p.y)), Vector((t.x, 0.0, t.y)), Vector((-t.y, 0.0, t.x))


# ============================================================================ parts
def build_tier(M):
    """One tier, in its own frame (origin on the tower's axis, at the tier's mid-plane)."""
    parts = []
    c = 0.05                                # lip radius
    ring = B.lathe("ring", [(1.308, LAND), (1.318, 0.13)]
                   + [(RIM - c + c * math.cos(math.radians(a)), 0.13 - c + c * math.sin(math.radians(a))) for a in (90, 60, 30, 0)]
                   + [(RIM - c + c * math.cos(math.radians(a)), -0.13 + c - c * math.sin(math.radians(a))) for a in (0, 45, 90)]
                   + [(1.30, -0.13), (1.28, -0.106), (1.235, -0.106), (1.215, -0.13), (0.39, -0.13)],
                   SEG, M["silver_turned"], cap0=False, cap1=False)
    # the token track: an anodised plate standing a little proud of the scale
    track = B.lathe("track", [(1.046, LAND - 0.004), (1.046, TRACK - 0.01), (1.036, TRACK), (0.492, TRACK),
                              (0.482, TRACK - 0.01), (0.482, 0.122)], SEG, M["petrol_turned"], cap0=False, cap1=False)
    # the scale: a porcelain ring let into the land between the lip and the track
    scale = annulus("scale", 1.308, 1.046, LAND, SEG, M["porcelain"])
    # the spindle's bearing housing (flange, neck, a lip round the bore) and the lock collar under the tier
    housing = B.lathe("housing", [(0.482, 0.1), (0.482, 0.124), (0.455, 0.124), (0.455, 0.168), (0.445, 0.178), (0.402, 0.178),
                                  (0.385, 0.192), (0.385, 0.246), (0.371, 0.26), (0.25, 0.26), (0.238, 0.248)],
                      24, M["silver_turned"], cap0=False, cap1=False, drop_bands=(0,))
    collar = B.lathe("collar", [(0.40, -0.128), (0.40, -0.186), (0.386, -0.2), (0.238, -0.2)], 24, M["silver_turned"],
                     cap0=False, cap1=False)
    parts += [B.crisp(p, 40.0) for p in (ring, track, scale, housing, collar)]

    # 60 graduations, every fifth one long, ink-filled
    bm = bmesh.new()
    for i in range(60):
        a = 2 * math.pi * i / 60
        major = i % 5 == 0
        r0, r1, w = (1.15 if major else 1.21), 1.292, (0.009 if major else 0.0055)
        u, t = Vector((math.cos(a), math.sin(a), 0.0)), Vector((-math.sin(a), math.cos(a), 0.0))
        z = Vector((0.0, 0.0, LAND + PRINT))
        bm.faces.new([bm.verts.new(p) for p in (u * r0 - t * w + z, u * r1 - t * w + z, u * r1 + t * w + z, u * r0 + t * w + z)])
    parts.append(B.bm_to_obj("ticks", bm, M["ink"]))

    # three cast brackets: a boss round the column, two ears lying on the rim, a socket screw in each
    for a in COL_A:
        er, et = polar(a, 1.0), polar(a + 90.0, 1.0)
        centre = polar(a, R_COL)
        wall = lambda v, o=0.0: math.sqrt((RIM - 0.006 + o) ** 2 - v * v) - R_COL      # noqa: E731
        vs = (-0.2, -0.1, 0.0, 0.1, 0.2)
        outline = [(wall(v), v) for v in vs]
        outline += [(wall(0.205, 0.035), 0.205), (wall(0.195, 0.046), 0.195), (wall(0.125, 0.046), 0.125)]
        outline += arc((0.0, 0.0), 0.098, 112.0, -112.0, 8)
        outline += [(wall(0.125, 0.046), -0.125), (wall(0.195, 0.046), -0.195), (wall(0.205, 0.035), -0.205)]
        outline = B.ccw(outline)
        ch = 0.008
        rings = [(z, [tuple((centre + er * u + et * v).xy) for (u, v) in (offset_poly(outline, i) if i else outline)])
                 for z, i in ((-0.085, ch), (-0.085 + ch, 0.0), (0.085 - ch, 0.0), (0.085, ch))]
        parts.append(B.crisp(B.loft("bracket", rings, "Z", mat=M["petrol"]), 40.0))
        for sgn in (-1, 1):
            d = math.degrees(math.asin(0.158 / RIM))
            parts += cap_screw(M, 0.027, polar(a + sgn * d, RIM + 0.039), polar(a + sgn * d, 1.0))
    return finish(parts, "tier")


def build_column(M):
    """A column in its own frame: the axis through the origin, standing on the plinth at z = 0."""
    r = COL_R
    prof = [(0.115, 0.0), (0.115, 0.03), (0.1, 0.045), (0.074, 0.045), (r, 0.078)]
    drop = []
    for y in TIER_Y:
        zc = y - 0.085 - PLINTH_TOP             # the underside of this tier's bracket
        prof += [(r, zc - 0.05), (0.071, zc - 0.04), (0.071, zc + 0.004)]
        drop.append(len(prof) - 1)              # inside the bracket: nothing to draw
        prof.append((r, zc + 0.166))
    top = TIER_Y[3] + 0.085 - PLINTH_TOP
    prof += [(r, top + 0.015), (0.066, top + 0.025), (0.066, top + 0.06), (0.05, top + 0.095), (0.0, top + 0.112)]
    ob = B.lathe("column", prof, 12, M["silver_turned"], cap0=False, drop_bands=tuple(drop))
    ob = B.weighted(B.crisp(ob, 40.0))
    ob.data.name = "column_geo"
    return ob


def build_tower(M):
    """What a tower has once, in the tower's frame (z = 0 at mid-height)."""
    parts = []
    c = 0.05
    plinth = B.lathe("plinth", [(1.692, -LIFT), (1.70, -LIFT + 0.008), (1.70, PLINTH_TOP - c)]
                     + [(1.70 - c + c * math.cos(math.radians(a)), PLINTH_TOP - c + c * math.sin(math.radians(a))) for a in (30, 60, 90)]
                     + [(0.6, PLINTH_TOP)], 64, M["petrol_turned"], cap0=False, cap1=False)
    band = B.lathe("band", [(1.70, -2.60), (1.709, -2.591), (1.709, -2.539), (1.70, -2.53)], 64, M["brass_turned"],
                   cap0=False, cap1=False)
    boss = B.lathe("boss", [(0.602, PLINTH_TOP - 0.002), (0.59, -2.39), (0.31, -2.39)], 32, M["petrol_turned"],
                   cap0=False, cap1=False)
    bearing = B.lathe("bearing", [(0.32, -2.392), (0.32, -2.35), (0.3, -2.33), (0.235, -2.33)], 24, M["silver_turned"],
                      cap0=False, cap1=False)
    spindle = B.lathe("spindle", [(0.22, -2.335), (0.22, 2.43)], 24, M["silver_turned"], cap0=False, cap1=False)
    crown = B.lathe("crown", [(0.215, 2.42), (0.46, 2.42), (0.5, 2.45), (0.5, 2.57)]
                    + [(0.44 + 0.06 * math.cos(math.radians(a)), 2.57 + 0.06 * math.sin(math.radians(a))) for a in (30, 60, 90)]
                    + [(0.16, 2.63)], 40, M["petrol_turned"], cap0=False, cap1=False)
    ring = B.lathe("crownring", [(0.432, 2.628), (0.426, 2.66), (0.366, 2.66), (0.36, 2.628)], 40, M["brass_turned"],
                   closed=True, drop_bands=(3,))
    # the finial's base: a turned pedestal with a cup; a set screw holds what stands in it
    base = B.lathe("finialbase", [(0.17, 2.628), (0.17, 2.664), (0.152, 2.684), (0.088, 2.698), (0.06, 2.738), (0.06, 2.776),
                                  (0.09, 2.814), (0.098, 2.846), (0.086, 2.846), (0.07, 2.822)], 20, M["brass_turned"],
                      cap0=False, cap1=False)
    rimband = B.lathe("rimband", [(RIM, TIER_Y[3] - 0.086), (RIM + 0.007, TIER_Y[3] - 0.079), (RIM + 0.007, TIER_Y[3] + 0.079),
                                  (RIM, TIER_Y[3] + 0.086)], SEG, M["brass_turned"], cap0=False, cap1=False)
    parts += [B.crisp(p, 40.0) for p in (plinth, band, boss, bearing, spindle, crown, ring, base, rimband)]
    screw = B.lathe("setscrew", [(0.016, 0.0), (0.016, 0.012), (0.012, 0.016), (0.0, 0.016)], 6, M["silver"], cap0=False)
    at = Matrix.Translation((0.0, -0.058, 2.757)) @ out_of((0.0, -1.0, 0.0))
    slot = B.quad("slot", [(-0.011, -0.003, 0.016 + PRINT), (0.011, -0.003, 0.016 + PRINT), (0.011, 0.003, 0.016 + PRINT),
                           (-0.011, 0.003, 0.016 + PRINT)], M["ink"])
    parts += [move(B.crisp(screw, 40.0), at), move(slot, at)]
    tower = finish(parts, "tower")
    # The tier names, engraved and ink-filled on the rims: their own node, so the bake (one tier
    # stands for all four) does not print one tier's name into every rim's occlusion.
    names = finish([rim_text(name, CAP, RIM + (0.007 if k == 3 else 0.0), TIER_Y[k], M["ink"]) for k, name in enumerate(NAMES)],
                   "names")
    names.parent = tower
    names.matrix_parent_inverse = Matrix.Identity(4)
    return tower, names


def build_span(M):
    """The bridge, its saddles and the two finials, in the object's own frame."""
    A = Arch()
    parts = []
    # the rails: a rounded bar on each side of the token path, run a little into the saddles
    w, h, r = 0.06, 0.04, 0.017
    bar = [(-w, -h + r), (-w + r, -h), (w - r, -h), (w, -h + r), (w, h - r), (w - r, h), (-w + r, h), (-w, h - r)]
    over = 0.07 / A.length
    us = [-over + (1 + 2 * over) * i / 44 for i in range(45)]
    pts, ups = [A.at(u)[0] for u in us], [A.at(u)[2] for u in us]
    lower = [(-0.011, -0.03), (0.011, -0.03), (0.011, 0.03), (-0.011, 0.03)]
    guide = [(-0.026, -0.022), (0.026, -0.022), (0.026, -0.008), (-0.026, -0.008)]
    us2 = [i / 28 for i in range(29)]
    down = Vector((0.0, 0.0, -CHORD_DROP))
    zup = [Vector((0.0, 0.0, 1.0))] * len(us2)
    for side in (-1, 1):
        dy = Vector((0.0, -side * RAIL_Z, 0.0))
        parts.append(B.crisp(sweep("rail", [p + dy for p in pts], ups, bar, M["brass"]), 50.0))
        parts.append(B.crisp(sweep("chord", [A.at(u)[0] + dy + down for u in us2], zup, lower, M["brass"]), 40.0))
        # the expansion sleeve at mid-span
        d = 0.085 / A.length
        mid = [A.at(0.5 + d * k) for k in (-1, 0, 1)]
        parts.append(B.crisp(sweep("sleeve", [m[0] + dy for m in mid], [m[2] for m in mid], [(u * 1.2, v * 1.26) for u, v in bar],
                                   M["brass"]), 50.0))
        parts.append(B.crisp(sweep("gap", [A.at(0.5 + d * k)[0] + dy for k in (-0.07, 0.07)], [mid[1][2]] * 2,
                                   [(u * 1.215, v * 1.28) for u, v in bar], M["ink"]), 50.0))
    parts.append(B.crisp(sweep("guide", [A.at(u)[0] for u in us2], [A.at(u)[2] for u in us2], guide, M["petrol"]), 40.0))

    bays = 10
    for k in range(bays + 1):
        p, t, n = A.at(k / bays)
        inner = 0 < k < bays
        for side in (-1, 1):
            out = Vector((0.0, -side, 0.0))
            top = p + out * RAIL_Z
            if inner:
                # a turned stanchion from the chord up to the rail
                z0, z1 = top.z - CHORD_DROP + 0.028, top.z - h / max(n.z, 0.5) + 0.004
                L = z1 - z0
                post = B.lathe("stanchion", [(0.021, 0.0), (0.021, 0.014), (0.0125, 0.03), (0.0125, L - 0.03), (0.021, L - 0.014),
                                             (0.021, L)], 6, M["silver"], center=(top.x, top.y, z0), cap0=False, cap1=False)
                parts.append(B.crisp(post, 50.0))
                parts.append(rivet(M, 0.015, top + down + out * 0.011, out))
            if k < bays:
                # the bay's two flat bars, one on each face of the chord, riveted where they cross
                q = A.at((k + 1) / bays)[0] + out * RAIL_Z
                for face, (a, b) in ((1, (top + down, q)), (-1, (top, q + down))):
                    lay = out * face * 0.017
                    a2, b2 = a + (b - a) * 0.04, b + (a - b) * 0.04
                    along = (b2 - a2) / 2
                    across = along.cross(out).normalized() * 0.021
                    parts.append(B.crisp(box("lattice", (a2 + b2) / 2 + lay, along, across, out * 0.006, M["silver"], ends=False), 40.0))
                    parts.append(rivet(M, 0.015, (top + q) / 2 + down / 2 + lay + out * face * 0.006, out * face))
        if inner:
            # cross ties: one under the token guide, one between the lower chords
            parts.append(B.crisp(box("tie", p - n * 0.034, t * 0.016, n * 0.012, Vector((0.0, RAIL_Z - 0.04, 0.0)), M["petrol"],
                                     ends=False), 40.0))
            if k % 2 == 1:
                parts.append(B.crisp(box("tie", p + down, Vector((0.016, 0.0, 0.0)), Vector((0.0, 0.0, 0.016)),
                                         Vector((0.0, RAIL_Z - 0.01, 0.0)), M["petrol"], ends=False), 40.0))

    for side in (-1, 1):
        # a machined saddle on the registered tier's lip: the rails land on it, two screws hold it
        cx = side * (TOWER_X - 1.29)
        z0, z1 = TIER_Y[3] + 0.1, TIER_Y[3] + 0.2
        saddle = B.ring_slab("saddle", 0.30, 0.66, 0.035, [(z0, 0.0), (z1 - 0.014, 0.0), (z1, 0.014)], 3, M["silver"], cx=cx)
        parts.append(B.crisp(saddle, 40.0))
        for y in (-0.115, 0.115):
            parts += cap_screw(M, 0.03, (cx - side * 0.04, y, z1), (0.0, 0.0, 1.0))

    # Finials. Ethereum (the tower at -x): a bevelled octahedron. Gnosis (+x): a rectangular-section ring.
    bm = bmesh.new()
    a, hh = 0.22, 0.352
    tip = [bm.verts.new((0.0, 0.0, s * hh)) for s in (-1, 1)]
    eq = [bm.verts.new((a * math.cos(math.radians(90 * i)), a * math.sin(math.radians(90 * i)), 0.0)) for i in range(4)]
    for i in range(4):
        bm.faces.new((eq[i], eq[(i + 1) % 4], tip[1]))
        bm.faces.new((eq[(i + 1) % 4], eq[i], tip[0]))
    bmesh.ops.bevel(bm, geom=bm.edges[:] + bm.verts[:], offset=0.014, offset_type="OFFSET", segments=1, affect="EDGES")
    oct_ = B.bm_to_obj("octahedron", bm, M["brass"])
    parts.append(move(B.crisp(oct_, 25.0), Matrix.Translation((-TOWER_X, 0.0, 3.06))))
    ro, ri, t, ch = 0.245, 0.155, 0.034, 0.009
    hoop = B.lathe("hoop", [(ri, -t + ch), (ri + ch, -t), (ro - ch, -t), (ro, -t + ch), (ro, t - ch), (ro - ch, t), (ri + ch, t),
                            (ri, t - ch)], 40, M["brass"], axis="Y", center=(TOWER_X, 0.0, 3.07), closed=True)
    parts.append(B.crisp(hoop, 30.0))
    return finish(parts, "span")


def build_token(M):
    """The identity token: a bobbin 0.25 tall, with an index notch in its upper flange."""
    r, w, h = 0.065, 0.036, 0.125
    seg = 16
    ob = B.lathe("token", [(0.0, -h), (r - 0.01, -h), (r, -h + 0.01), (r, -h + 0.04), (w, -h + 0.062), (w, h - 0.062),
                           (r, h - 0.04), (r, h - 0.01), (r - 0.01, h), (0.0, h)], seg, M["token"])
    for v in ob.data.vertices:                  # the notch: one facet of the upper flange's rim, cut back
        if v.co.z > h - 0.045 and Vector((v.co.x, v.co.y)).length > r - 0.011:
            ang = math.atan2(v.co.y, v.co.x)
            if abs(ang + math.pi / 2) < math.pi / seg + 1e-4:
                v.co.x *= 0.7
                v.co.y *= 0.7
    ob = B.weighted(B.crisp(ob, 40.0))
    ob.data.name = "token_geo"
    return ob


def linked(src, name, location, parent=None):
    ob = B.link(bpy.data.objects.new(name, src.data))
    if parent is not None:
        ob.parent = parent
        ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.location = location
    return ob


def build_scene():
    B.reset_scene()
    M = make_materials()
    t0 = time.time()
    tower, names = build_tower(M)
    tower.location = (-TOWER_X, 0.0, LIFT)
    tier = build_tier(M)
    tiers = []
    for k, y in enumerate(TIER_Y):
        if k == 1:                              # the one that is unwrapped and baked: a tier above and below it
            tier.name = "tier_1"
            tier.parent = tower
            tier.matrix_parent_inverse = Matrix.Identity(4)
            tier.location = (0.0, 0.0, y)
            tiers.append(tier)
        else:
            tiers.append(linked(tier, f"tier_{k}", (0.0, 0.0, y), tower))
    column = build_column(M)
    columns = []
    for i, a in enumerate(COL_A):
        at = polar(a, R_COL, PLINTH_TOP)
        if i == 0:
            column.name = "column_0"
            column.parent = tower
            column.matrix_parent_inverse = Matrix.Identity(4)
            column.location = at
            columns.append(column)
        else:
            columns.append(linked(column, f"column_{i}", at, tower))
    span = build_span(M)
    span.location = (0.0, 0.0, LIFT)
    token = build_token(M)
    token.location = (0.0, -2.2, 0.125)          # standing on the bench, clear of everything
    # The other tower: here for the bake's occlusion and the preview only.
    twin = linked(tower, "twin", (TOWER_X, 0.0, LIFT))
    extra = [twin] + [linked(o, "twin_" + o.name, o.location, twin) for o in tiers + columns]
    bpy.context.view_layer.update()
    export = [tower, names, *tiers, *columns, span, token]
    unique = [tower, names, tier, column, span, token]
    count = lambda o: B.tri_count(o)            # noqa: E731
    drawn = 2 * (count(tower) + count(names) + 4 * count(tier) + 3 * count(column)) + count(span)
    print(f"[build] {time.time() - t0:.1f}s  tris: tower {count(tower)}, names {count(names)}, tier {count(tier)}, column {count(column)}, "
          f"span {count(span)}, token {count(token)}; unique {sum(count(o) for o in unique)}, drawn (two towers and the bridge) {drawn}")
    return dict(export=export, unique=unique, extra=extra, M=M, drawn=drawn)


# ============================================================================ export
def export_glb(sd, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)               # the exporter logs every primitive
    for ob in bpy.context.scene.objects:
        ob.select_set(ob in sd["export"])
    plain = Path(tempfile.mkdtemp(prefix="chains-glb-")) / "plain.glb"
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


def report(sd, size, raw):
    gj, _ = B.read_glb_json(GLB_PATH)
    names = [n["name"] for n in gj["nodes"]]
    lo, hi = B.world_bbox([o for o in sd["export"] if o.name not in ("token", "names")] + sd["extra"])
    acc = gj["accessors"]
    tris = sum(acc[p["indices"]]["count"] // 3 for m in gj["meshes"] for p in m["primitives"])
    print(f"[export] {GLB_PATH}  {size} bytes ({size / 1024:.1f} KiB; {raw} before compression), budget {GLB_BUDGET}")
    print(f"[export] {tris} unique triangles in {len(gj['meshes'])} meshes, {sd['drawn']} drawn; nodes ({len(names)}): {', '.join(names)}")
    print(f"[export] materials: {[m['name'] for m in gj['materials']]}  ext={gj.get('extensionsUsed', [])} "
          f"images={len(gj.get('images', []))}")
    print(f"[bbox] object frame min ({lo.x:.3f}, {lo.z - LIFT:.3f}, {-hi.y:.3f})  max ({hi.x:.3f}, {hi.z - LIFT:.3f}, {-lo.y:.3f})  "
          f"size {hi.x - lo.x:.3f} x {hi.z - lo.z:.3f} x {hi.y - lo.y:.3f}")
    need = ["tower", "names", "span", "token"] + [f"tier_{k}" for k in range(4)] + [f"column_{i}" for i in range(3)]
    missing = [n for n in need if n not in names]
    assert not missing, f"missing nodes {missing}"
    assert len(gj["meshes"]) == 6, "tiers and columns must share their meshes"
    assert all("TEXCOORD_0" in p["attributes"] for m in gj["meshes"] for p in m["primitives"]), "every primitive carries UVs"
    assert not gj.get("images")
    assert sd["drawn"] <= TRI_BUDGET, "over the triangle budget"


def fit_mask(png: Path, webp: Path, limit: int):
    """Re-encode the 2k mask to a byte target when the shared encoder's setting leaves it over budget."""
    exe = shutil.which("convert") or shutil.which("magick")
    subprocess.run([exe, str(png), "-define", "webp:method=6", "-define", "webp:use-sharp-yuv=true",
                    "-define", f"webp:target-size={int(limit * 0.94)}", str(webp)], check=True)
    return webp.stat().st_size


# ============================================================================ preview
def render_preview(sd, out: Path, view):
    """A quick Cycles still, by default from the site's close camera angle."""
    az, el, dist, tx, ty, tz = view
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 40
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 1000, 640
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.03, 0.032, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sc.world = world
    for name, coat in (("petrol", 0.4), ("petrol_turned", 0.4), ("porcelain", 0.6)):
        sd["M"][name].node_tree.nodes.get("Principled BSDF").inputs["Coat Weight"].default_value = coat
    floor = B.loft("floor", [(-0.02, B.circle(40.0, 48)), (0.0, B.circle(40.0, 48))], "Z", mat=sd["M"]["petrol"])
    floor.location = (0.0, 0.0, 0.0)
    target = Vector((tx, -tz, ty + LIFT))
    a, e = math.radians(az), math.radians(el)
    cam_d = bpy.data.cameras.new("cam")
    cam_d.sensor_fit = "VERTICAL"
    cam_d.angle_y = math.radians(30.0)
    cam = B.link(bpy.data.objects.new("cam", cam_d))
    cam.location = target + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    def area(name, loc, power, size, col):
        d = bpy.data.lights.new(name, "AREA")
        d.energy, d.size, d.color = power, size, col
        ob = B.link(bpy.data.objects.new(name, d))
        ob.location = loc
        ob.rotation_euler = (Vector((0.0, 0.0, LIFT)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    area("key", (-9.0, -10.0, 14.0), 14000.0, 5.0, (1.0, 0.888, 0.768))
    area("rim", (8.0, 9.0, 7.0), 6000.0, 6.0, (0.72, 0.86, 0.95))
    area("fill", (9.0, -9.0, 3.5), 1500.0, 8.0, (0.85, 0.82, 0.76))
    sc.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="PNG", help="render a Cycles still (1000 px, 40 samples, 2 threads); no export")
    ap.add_argument("--view", default="16,14,24,0,0.2,0", help="preview camera: azimuth, elevation, distance, target x, y, z (the site's frame)")
    ap.add_argument("--no-bake", action="store_true", help="keep the mask on disk (only valid while the UV layout is unchanged)")
    ap.add_argument("--bake-size", type=int, default=2048)
    ap.add_argument("--bake-spp", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scratch", type=Path, default=None, help="where to keep the bake's PNG source")
    args = ap.parse_args(argv)

    t0 = time.time()
    sd = build_scene()
    if args.preview:
        render_preview(sd, Path(args.preview), [float(x) for x in args.view.split(",")])
        return 0
    B.unwrap(sd["unique"], args.bake_size)
    size, raw = export_glb(sd, GLB_PATH)
    report(sd, size, raw)
    if not args.no_bake:
        scratch = args.scratch or Path(tempfile.mkdtemp(prefix="chains-bake-"))
        B.bake_mask_set([o for o in sd["unique"] if o.name != "names"], args.bake_size, args.bake_spp, MASK_DIR,
                        threads=args.threads, scratch=scratch, hide=("names",), scale=SCALE)
        if (MASK_DIR / "mask-2k.webp").stat().st_size > MASK_BUDGET:
            print(f"[bake] mask-2k.webp re-encoded to {fit_mask(scratch / f'mask-{args.bake_size}.png', MASK_DIR / 'mask-2k.webp', MASK_BUDGET)} bytes")
    mask = (MASK_DIR / "mask-2k.webp").stat().st_size if (MASK_DIR / "mask-2k.webp").exists() else 0
    print(f"[done] {time.time() - t0:.1f}s  GLB {size} bytes (budget {GLB_BUDGET}), 2k mask {mask} bytes (budget {MASK_BUDGET})")
    if size > GLB_BUDGET or mask > MASK_BUDGET:
        print("[export] over the download budget")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
