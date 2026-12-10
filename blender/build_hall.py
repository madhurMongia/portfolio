#!/usr/bin/env python3
"""
The machine hall's kit (src/world/objects/hall.ts): its plan, its models and its baked maps, all
generated from an empty scene with bpy + bmesh and numpy. No external assets.

Usage (from the repo root):
    .blender-venv/bin/python blender/build_hall.py            # public/models/hall.glb + blender/hall_layout.json
    .blender-venv/bin/python blender/build_hall.py --bake     # + models/hall/floor*.webp (Cycles, about 3 min)
    .blender-venv/bin/python blender/build_hall.py --tiles    # + models/hall/tile-*.webp (seconds)
    .blender-venv/bin/python blender/build_hall.py --preview /abs/dir   # + small Cycles previews

hall.glb (metres, Y up, identity transforms; KHR_mesh_quantization: byte normals and colours).
Every primitive carries ambient occlusion per vertex in COLOR_0, baked here by ray casting
against the part, the floor and stand-ins for its neighbours. Parts are split by glTF material
(petrol, ink, silver, brass, porcelain, glass, teal): hall.ts merges them and gives each its
surface. TEXCOORD_0, where present, names what the shader draws on a face: U is free, the integer
part of 1 - V is the zone (see build_pod and build_gantry).

  layout        an empty whose extras hold the plan as JSON (pods, bollards, ladders, glyphs)
  pod           a contained-aisle pod at real size, 3.6 x 2.5 x 7.2 m: 24 racks of 600 x 1200 x
                2200 mm in two rows either side of a glazed, roofed aisle. Origin at the centre
                of its footprint on the floor, long side along Z.
  podfar        the same without chamfers or door leaves, for the banks away from the nave
  rackfront     one rack's front in relief (door slab, status strip, swing handle, hinges,
                label holder, feet): the first of the +X row; hall.ts repeats it twelve times
  gantry        the +X half of a portal frame (hall.ts mirrors it), origin on the floor under
                mid-span, spanning X: a wide-flange column at x = 12.0 .. 13.8 on a base plate
                (11.55 .. 14.25, grout to 14.3), clear height 22.5 m, top of the beam 25.1 m,
                handrail to 26.24 m. The teal parts are its lamps (light bar, up-light lenses).
  gantryladder  the caged ladder up the nave face of the -X column (to x = -11.16)
  bollard       a 0.9 m post with a porcelain band
  ladder        a rolling platform ladder, 2.35 m to the top of its guard

models/hall/floor.webp (1024 x 4096, the whole floor; floor-low.webp at half size):
  R = ambient occlusion from everything that stands on the floor, G = sqrt of the light the
  pods' end doors spill on it. models/hall/tile-n.webp, tile-m.webp (1024 x 1024, 2.4 m): the
  raised floor's tile set, a normal map and a mask (joint occlusion, roughness, albedo).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import bpy  # noqa: E402  (must precede bmesh/mathutils when bpy is used as a module)
import bmesh  # noqa: E402
from mathutils import Vector  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GLB_PATH = ROOT / "public" / "models" / "hall.glb"
GLB_BUDGET = 600_000  # bytes
SPILL_MAX = 0.5        # irradiance (door radiance = 1) stored as 1.0 in the floor map's G
TEX_DIR = ROOT / "public" / "models" / "hall"
LAYOUT_PATH = HERE / "hall_layout.json"

# ============================================================================ layout
# The hall in world metres as the site sees it (three.js: Y up, the journey runs toward -Z, the
# floor at y = FLOOR_Y). Blender works Z up with the floor at 0: three (x, y, z) is Blender
# (x, -z, y - FLOOR_Y). This is the one place the hall's plan lives: hall.ts reads it from the
# GLB (node "layout", extras) and this script builds the bake scene from it.
FLOOR_Y = -7.5
WALL_X = 60.0
EAVE_Y, RIDGE_Y = 19.0, 24.5
HALL_Z0, HALL_Z1 = 62.0, -292.0
GANTRY_Z = [-31, -78.5, -108.5, -135, -161, -198, -247]   # as src/world/world.ts places them
STATIONS = {
    "hero": dict(x=0, z=0, yaw=-0.42),
    "instrument": dict(x=0, z=-62, yaw=0),
    "chains": dict(x=0, z=-95, yaw=-0.2),
    "embedding": dict(x=0, z=-122, yaw=0),
    "speed": dict(x=0, z=-148, yaw=0),
    "timeline": dict(x=0, z=-174, yaw=0.15),
    "oncall": dict(x=0, z=-222, yaw=-0.25),
}
POD_NAVE = 17.5       # half-width kept clear of pods
POD_GAP = 1.8         # cross-aisle between two pods of a bank
BANK_PITCH = 6.0      # bank to bank (3.6 m of pod, 2.4 m of service aisle)
BANK_FILL = [1.0, 0.92, 0.8, 0.62, 0.45, 0.3]
GLYPHS = "0123456789ABCDEFGHJKLM"


def make_layout(seed=20260411):
    """Six banks of pods either side of the nave, long side to it, on a 9 m pitch so the
    cross-aisles line up across the hall; the banks toward the walls thin out. `low` marks what
    the low tier draws (the bank on the nave). Each pod carries its aisle number (bank letter,
    position) as three glyph indices, hundreds first."""
    import random
    R = random.Random(seed).random
    pods = []
    pitch = 12 * 0.6 + POD_GAP
    for si, side in enumerate((-1, 1)):
        for b, fill in enumerate(BANK_FILL):
            x = side * (POD_NAVE + 1.8 + b * BANK_PITCH)
            for j in range(28):
                z = -8.5 - j * pitch
                keep = R() < fill
                seed_ = 1 + int(R() * 997)
                if not keep:
                    continue
                n = j + 1
                code = (10 + si * 6 + b) * 10000 + (n // 10) * 100 + n % 10
                pods.append([x, round(z, 3), seed_, code, int(b == 0)])
    bollards = [[sx * 13.2 + dx, z + dz] for z in GANTRY_Z for sx in (-1, 1) for dx in (-1.75, 1.75) for dz in (-2.0, 2.0)]
    # Rolling ladders parked at the nave end of a cross-aisle, turned to the pod they serve: x, z, yaw.
    cross = lambda j: -8.5 - j * pitch - pitch / 2
    ladders = [[16.2, cross(3) + 0.1, math.pi], [-16.3, cross(9), 0.0], [16.2, cross(15), math.pi], [-16.2, cross(20) - 0.1, 0.0], [16.3, cross(23), 0.0]]
    return dict(
        floorY=FLOOR_Y, wallX=WALL_X, z0=HALL_Z0, z1=HALL_Z1, gantryZ=GANTRY_Z, stations=STATIONS,
        pod=dict(w=3.6, l=7.2, h=2.5, racks=12), pods=pods, glyphs=GLYPHS, bollards=bollards, ladders=ladders,
        # The floor map (models/hall/floor.webp): u = (x - x0) / (x1 - x0), v = (z0 - z) / (z0 - z1).
        # R = occlusion, G = light spilled from the pods' end doors.
        floorMap=dict(x0=-WALL_X, x1=WALL_X, z0=HALL_Z0, z1=HALL_Z1),
    )


PALETTE = {"petrol": "#102B2C", "teal": "#2F5856", "silver": "#BFC9C2", "brass": "#C8AD71", "ink": "#16292A", "porcelain": "#EDF1E8"}
MATERIALS = {
    "petrol": dict(hex=PALETTE["petrol"], metallic=0.35, roughness=0.38),
    "silver": dict(hex=PALETTE["silver"], metallic=1.0, roughness=0.30),
    "brass": dict(hex=PALETTE["brass"], metallic=1.0, roughness=0.42),
    "teal": dict(hex=PALETTE["teal"], metallic=0.30, roughness=0.40),
    "ink": dict(hex=PALETTE["ink"], metallic=0.0, roughness=0.55),
    "porcelain": dict(hex=PALETTE["porcelain"], metallic=0.0, roughness=0.45),
    "glass": dict(hex=PALETTE["teal"], metallic=0.0, roughness=0.1),     # hall.ts draws what is behind it
}


def srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lin(h: str):
    h = h.lstrip("#")
    return tuple(srgb_to_lin(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0


def make_materials():
    out = {}
    for name, p in MATERIALS.items():
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        r, g, b = hex_lin(p["hex"])
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Metallic"].default_value = p["metallic"]
        bsdf.inputs["Roughness"].default_value = p["roughness"]
        out[name] = m
    return out


# ============================================================================ kit builder
def zuv(zone: int, s: float, t: float):
    """Zone UV: U is free (it may repeat), the integer part of V names the zone."""
    return (s, zone + 0.02 + 0.96 * min(1.0, max(0.0, t)))


class Kit:
    """One glTF node of the hall kit. Chamfered boxes, prisms and quads per material, zone UVs,
    custom normals (a chamfer shades from one flat face's normal to the next: flat faces stay
    flat, edges catch a highlight) and ambient occlusion baked per face corner (COLOR_0)."""

    def __init__(self, name: str, mats: list[str]):
        self.name = name
        self.bm = bmesh.new()
        self.mats = mats
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.nrm: dict = {}          # BMVert -> custom normal

    def _v(self, p, n):
        v = self.bm.verts.new(p)
        self.nrm[v] = Vector(n).normalized()
        return v

    def _f(self, verts, mat, uvs=None, want=None):
        if want is not None:
            a, b, c = verts[0].co, verts[1].co, verts[2].co
            if (b - a).cross(c - a).dot(Vector(want)) < 0:
                verts = list(reversed(verts))
                uvs = None if uvs is None else list(reversed(uvs))
        f = self.bm.faces.new(verts)
        f.material_index = self.mats.index(mat)
        f.smooth = True
        for i, loop in enumerate(f.loops):
            loop[self.uv].uv = uvs[i] if uvs is not None else (0.5, 0.5)
        return f

    def quad(self, pts, n, mat, uvs=None):
        return self._f([self._v(p, n) for p in pts], mat, uvs, n)

    def box(self, lo, hi, mat, bevel=0.0, skip="", uvf=None):
        """Axis-aligned box with chamfered edges. `skip` names the sides left out (x = the -X
        side, X = the +X side ...); an edge is chamfered only where both its faces exist.
        `uvf(axis, side, point)` may return a zone UV for a face's corner (or None)."""
        lo, hi = Vector(lo), Vector(hi)
        present = [["xyz"[a] not in skip, "XYZ"[a] not in skip] for a in range(3)]
        b = min(bevel, 0.49 * min(hi[i] - lo[i] for i in range(3)))

        def pt(a, sa, sb, sc):
            """Corner (sb, sc) of face (a, sa): inset along the other two axes where chamfered."""
            bax, cax = (a + 1) % 3, (a + 2) % 3
            p = [0.0, 0.0, 0.0]
            p[a] = hi[a] if sa else lo[a]
            for ax, s in ((bax, sb), (cax, sc)):
                inset = b if (b > 0 and present[ax][s]) else 0.0
                p[ax] = (hi[ax] - inset) if s else (lo[ax] + inset)
            return tuple(p)

        verts = {}
        def vert(a, sa, sb, sc):
            key = (a, sa, sb, sc)
            if key not in verts:
                n = [0.0, 0.0, 0.0]
                n[a] = 1.0 if sa else -1.0
                verts[key] = self._v(pt(a, sa, sb, sc), n)
            return verts[key]

        def uv_of(a, sa, v):
            return None if uvf is None else uvf(a, sa, v.co)

        for a in range(3):
            for sa in (0, 1):
                if not present[a][sa]:
                    continue
                n = [0.0, 0.0, 0.0]
                n[a] = 1.0 if sa else -1.0
                vs = [vert(a, sa, 0, 0), vert(a, sa, 1, 0), vert(a, sa, 1, 1), vert(a, sa, 0, 1)]
                uvs = [uv_of(a, sa, v) for v in vs]
                self._f(vs, mat, None if uvs[0] is None else uvs, n)
        if b <= 0:
            return
        # Edge chamfers: between face (a, sa) and face (bx, sb), for both ends along the third axis.
        for a in range(3):
            bx, cx = (a + 1) % 3, (a + 2) % 3
            for sa in (0, 1):
                for sb in (0, 1):
                    if not (present[a][sa] and present[bx][sb]):
                        continue
                    # face a's corners use (sb, sc) in axes (bx, cx); face bx's use (sc, sa) in (cx, a)
                    q = [vert(a, sa, sb, 0), vert(a, sa, sb, 1), vert(bx, sb, 1, sa), vert(bx, sb, 0, sa)]
                    n = [0.0, 0.0, 0.0]
                    n[a] = 1.0 if sa else -1.0
                    n[bx] = 1.0 if sb else -1.0
                    uvs = [uv_of(a, sa, q[0]), uv_of(a, sa, q[1]), uv_of(a, sa, q[1]), uv_of(a, sa, q[0])]
                    self._f(q, mat, None if uvs[0] is None else uvs, n)
        for sx in (0, 1):
            for sy in (0, 1):
                for sz in (0, 1):
                    if present[0][sx] and present[1][sy] and present[2][sz]:
                        tri = [vert(0, sx, sy, sz), vert(1, sy, sz, sx), vert(2, sz, sx, sy)]
                        self._f(tri, mat, None, (1 if sx else -1, 1 if sy else -1, 1 if sz else -1))

    def cyl(self, p0, p1, r, seg, mat, caps=(True, True), r1=None, phase=0.0):
        """A cylinder (or cone frustum, radius r at p0 and r1 at p1) with smooth sides."""
        p0, p1 = Vector(p0), Vector(p1)
        r1 = r if r1 is None else r1
        a = (p1 - p0).normalized()
        u = a.orthogonal().normalized()
        w = a.cross(u)
        slope = (r - r1) / max((p1 - p0).length, 1e-9)
        ring0, ring1 = [], []
        for i in range(seg):
            t = phase + 2 * math.pi * i / seg
            d = u * math.cos(t) + w * math.sin(t)
            n = (d + a * slope).normalized()
            ring0.append(self._v(p0 + d * r, n))
            ring1.append(self._v(p1 + d * r1, n))
        for i in range(seg):
            j = (i + 1) % seg
            self._f([ring0[i], ring0[j], ring1[j], ring1[i]], mat, None, (ring0[i].co + ring0[j].co) / 2 - p0)
        for on, pc, ring, n, rr in ((caps[0], p0, ring0, -a, r), (caps[1], p1, ring1, a, r1)):
            if on and rr > 0:
                self._f([self._v(v.co, n) for v in ring], mat, None, n)

    def member(self, p0, p1, w, ref, mat, h=None, caps=False, off=0.0):
        """A flat-sided bar from p0 to p1: `w` wide in the plane whose normal is `ref`, `h` deep
        along it (square when omitted), moved `off` sideways in that plane."""
        p0, p1 = Vector(p0), Vector(p1)
        a = (p1 - p0).normalized()
        u = Vector(ref).normalized()
        v = a.cross(u).normalized()
        u = v.cross(a).normalized()
        hu, hv = (h if h is not None else w) * 0.5, w * 0.5
        p0, p1 = p0 + v * off, p1 + v * off
        ring = [(u * hu + v * hv), (u * hu - v * hv), (-u * hu - v * hv), (-u * hu + v * hv)]
        for i in range(4):
            c0, c1 = ring[i], ring[(i + 1) % 4]
            self.quad([p0 + c0, p0 + c1, p1 + c1, p1 + c0], c0 + c1, mat)
        if caps:
            self.quad([p0 + c for c in ring], -a, mat)
            self.quad([p1 + c for c in ring], a, mat)

    def prism(self, outline, z0, z1, mat, smooth=None, caps=(False, True), axis="z", top=None):
        """Extrude a closed 2D outline (counter-clockwise, in x, y) from z0 to z1 (to the outline
        `top` there, when given). `smooth[i]` marks outline vertex i as a rounded corner: its two
        walls share a normal there, weighted by their length so long flats stay flat."""
        n = len(outline)
        smooth = smooth or [False] * n
        top = top or outline
        def lift(p, z):
            return (p[0], p[1], z) if axis == "z" else (p[0], z, p[1]) if axis == "y" else (z, p[0], p[1])
        def wall_n(i):
            a, b = Vector(outline[i % n]), Vector(outline[(i + 1) % n])
            d = b - a
            return Vector((d.y, -d.x))          # length = the wall's length
        for i in range(n):
            j = (i + 1) % n
            ni = wall_n(i).normalized()
            na = (wall_n(i) + wall_n(i - 1)).normalized() if smooth[i] else ni
            nb = (wall_n(i) + wall_n(j)).normalized() if smooth[j] else ni
            pts = [lift(outline[i], z0), lift(outline[j], z0), lift(top[j], z1), lift(top[i], z1)]
            nrm = [lift(na, 0), lift(nb, 0), lift(nb, 0), lift(na, 0)]
            self._f([self._v(p, q) for p, q in zip(pts, nrm)], mat, None, lift(ni, 0))
        for on, z, s in ((caps[0], z0, -1), (caps[1], z1, 1)):
            if on:
                nn = lift((0, 0), s)
                self._f([self._v(lift(p, z), nn) for p in outline], mat, None, nn)

    def cut(self, heights, axis=2):
        """Loops across everything at the given heights, so the vertex occlusion has somewhere
        to put a contact gradient on tall faces."""
        for h in heights:
            co, no = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            co[axis], no[axis] = h, 1.0
            before = set(self.bm.verts)
            geom = list(self.bm.verts) + list(self.bm.edges) + list(self.bm.faces)
            bmesh.ops.bisect_plane(self.bm, geom=geom, dist=1e-5, plane_co=co, plane_no=no)
            new = [v for v in self.bm.verts if v not in before]
            for v in new:
                # A new vertex lies on a cut edge: its old neighbours along that edge (walls are
                # ruled surfaces here) share the normal it should have.
                cands = [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in before and abs(e.other_vert(v).co[axis] - h) > 1e-6]
                cands = [o for o in cands if self.nrm.get(o) is not None]
                self.nrm[v] = (sum((self.nrm[o] for o in cands), Vector()) if cands else v.link_faces[0].normal).normalized()

    def occlude(self, env=(), dist=1.2, rays=48, floor=True, strength=1.0):
        """Ambient occlusion per face corner, by ray casting against this mesh, the floor and
        `env` (boxes as (lo, hi) pairs standing in for the neighbours)."""
        from mathutils.bvhtree import BVHTree
        bm = self.bm
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        vs = [v.co.copy() for v in bm.verts]
        polys = [[v.index for v in f.verts] for f in bm.faces]
        bm.verts.index_update()
        polys = [[v.index for v in f.verts] for f in bm.faces]
        def add_box(lo, hi):
            base = len(vs)
            for i in range(8):
                vs.append(Vector((hi[0] if i & 1 else lo[0], hi[1] if i & 2 else lo[1], hi[2] if i & 4 else lo[2])))
            for q in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
                polys.append([base + k for k in q])
        for lo, hi in env:
            add_box(lo, hi)
        if floor:
            base = len(vs)
            vs.extend(Vector(p) for p in ((-99, -99, 0), (99, -99, 0), (99, 99, 0), (-99, 99, 0)))
            polys.append([base, base + 1, base + 2, base + 3])
        tree = BVHTree.FromPolygons(vs, polys, all_triangles=False, epsilon=0.0)
        # Cosine-weighted directions about +Z.
        dirs = []
        for i in range(rays):
            u, t = (i + 0.5) / rays, 2.399963 * i
            r = math.sqrt(u)
            dirs.append((r * math.cos(t), r * math.sin(t), math.sqrt(1 - u)))
        col = bm.loops.layers.color.new("ao")
        for f in bm.faces:
            n = f.normal
            if n.length < 0.5:
                continue
            tx = n.orthogonal().normalized()
            ty = n.cross(tx)
            c = f.calc_center_median()
            for loop in f.loops:
                p = loop.vert.co + (c - loop.vert.co) * 0.06 + n * 0.003
                hit = 0.0
                for dx, dy, dz in dirs:
                    d = tx * dx + ty * dy + n * dz
                    h = tree.ray_cast(p, d, dist)
                    if h[0] is not None:
                        hit += 1.0 - 0.5 * (h[3] / dist)       # nearer things occlude more
                a = max(0.0, 1.0 - strength * hit / rays)
                # A byte colour layer holds sRGB; the exporter writes it back out as linear.
                a = 12.92 * a if a <= 0.0031308 else 1.055 * a ** (1 / 2.4) - 0.055
                loop[col] = (a, a, a, 1.0)
        self.has_ao = True

    def finish(self, materials: dict):
        me = bpy.data.meshes.new(self.name + "_geo")
        bm = self.bm
        bm.verts.index_update()
        normals = [None] * len(bm.verts)
        for v in bm.verts:
            n = self.nrm.get(v)
            normals[v.index] = tuple(n) if n is not None else tuple(v.normal)
        bm.to_mesh(me)
        bm.free()
        for m in self.mats:
            me.materials.append(materials[m])
        me.normals_split_custom_set_from_vertices(normals)
        if "ao" in me.color_attributes:
            me.color_attributes.active_color = me.color_attributes["ao"]
            me.color_attributes.render_color_index = me.color_attributes.find("ao")
        ob = bpy.data.objects.new(self.name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob


# ============================================================================ pod
# A contained-aisle pod at real size: two rows of twelve 600 x 1200 x 2200 mm racks on a 100 mm
# plinth, fronts outward, either side of a 1200 mm aisle that is roofed with clear panels and
# closed by a glazed sliding double door at each end. 3.6 m across (X), 7.2 m long (Y), 2.5 m high.
POD_N = 12
RACK_W, RACK_D, RACK_H = 0.6, 1.2, 2.2
POD_AISLE = 1.2
POD_L = POD_N * RACK_W                 # 7.2
POD_W = 2 * RACK_D + POD_AISLE         # 3.6
POD_Z0, POD_Z1, POD_TOP = 0.1, 0.1 + RACK_H, 2.5


def build_pod(materials, far=False):
    """The pod's shell (node `pod`): what every pod is drawn with; `far` builds the plain
    version (node `podfar`: no chamfers, no door leaves) for the banks away from the nave. Rack fronts, the aisle behind
    its glass and the ladders' rungs are drawn by the shader (zones); see hall.ts.

    Zones (TEXCOORD_0: U free, floor(1 - V) the zone, its fraction the second coordinate):
      1  rack fronts on the +X side: U = 0..12 along the row, V = bottom to top of the 2.2 m front
      2  rack fronts on the -X side (the +X face turned through 180 degrees)
      3  rack roofs: U = 0..12 along the row, V = from the front edge to the aisle
      4  cable ladder: U = metres along, V = across
      5  roof glass, 6 end-door glass: the shader draws the aisle inside from the local position
      7  aisle number plate: U, V = 0..1 across and up the plate (read from outside)
    """
    k = Kit("podfar" if far else "pod", ["petrol", "ink", "silver", "brass", "porcelain", "glass"])
    bv = 0.0 if far else 1.0
    hw, hl = POD_W / 2, POD_L / 2
    ax = POD_AISLE / 2
    # Plinth, set back 40 mm.
    k.box((-hw + 0.04, -hl + 0.04, 0.0), (hw - 0.04, hl - 0.04, POD_Z0), "ink", skip="zZ")
    for sx in (-1, 1):
        x0, x1 = sorted((sx * ax, sx * hw))
        def uvf(a, sa, p, sx=sx):
            s = (p.y + hl) / RACK_W if sx > 0 else (hl - p.y) / RACK_W
            if a == 0 and (sa == 1) == (sx > 0):
                return zuv(1 if sx > 0 else 2, s, (p.z - POD_Z0) / RACK_H)
            if a == 2 and sa == 1:
                return zuv(3, s, (hw - abs(p.x)) / RACK_D)
            return (0.5, 0.5)
        k.box((x0, -hl, POD_Z0), (x1, hl, POD_Z1), "petrol", bevel=0.012 * bv, skip="z" + ("x" if sx > 0 else "X"), uvf=uvf)
        if not far:
            # The end racks' side panels: a slab 10 mm proud with a label holder.
            for sy in (-1, 1):
                ya, yb = sorted((sy * hl, sy * (hl + 0.01)))
                k.box((x0 + 0.06, ya, POD_Z0 + 0.05), (x1 - 0.06, yb, POD_Z1 - 0.05), "petrol", bevel=0.004, skip="yY"[sy < 0])
                yc, yd = sorted((sy * (hl + 0.01), sy * (hl + 0.013)))
                xl = sx * (ax + 0.2)
                k.box((xl - 0.06, yc, 1.62), (xl + 0.06, yd, 1.67), "silver", bevel=0.0015, skip="yY"[sy < 0])
        # Cable ladder along the row: two rails on brackets, the rungs and cables drawn between.
        lx = sx * (ax + RACK_D * 0.55)
        for dx in (-0.2, 0.17):
            k.box((lx + dx, -hl, POD_Z1 + 0.06), (lx + dx + 0.03, hl, POD_Z1 + 0.15), "silver", skip="z" + ("yY" if far else ""))
        for y in (() if far else (-2.7, -0.9, 0.9, 2.7)):
            k.box((lx - 0.2, y - 0.02, POD_Z1), (lx + 0.2, y + 0.02, POD_Z1 + 0.06), "ink", skip="zZ")
        zl = POD_Z1 + 0.1
        k.quad([(lx - 0.17, -hl, zl), (lx + 0.17, -hl, zl), (lx + 0.17, hl, zl), (lx - 0.17, hl, zl)], (0, 0, 1), "silver",
               [zuv(4, -hl, 0), zuv(4, -hl, 1), zuv(4, hl, 1), zuv(4, hl, 0)])
        # The containment roof's long rails.
        k.box((sx * ax - 0.03, -hl, POD_Z1), (sx * ax + 0.03, hl, POD_TOP), "silver", bevel=0.008 * bv, skip="z")
    # Cross bars and the clear panels under them.
    for i in range(7):
        y = -hl + i * (POD_L / 6)
        y = min(hl - 0.03, max(-hl + 0.03, y))
        k.box((-ax + 0.03, y - 0.03, POD_TOP - 0.07), (ax - 0.03, y + 0.03, POD_TOP), "silver", bevel=0.006 * bv, skip="xXz")
    zg = POD_TOP - 0.05
    k.quad([(-ax + 0.03, -hl, zg), (ax - 0.03, -hl, zg), (ax - 0.03, hl, zg), (-ax + 0.03, hl, zg)], (0, 0, 1), "glass",
           [zuv(5, 0, 0), zuv(5, 1, 0), zuv(5, 1, 1), zuv(5, 0, 1)])
    # End doors: a frame, a header with the aisle's number, two glazed sliding leaves with brass pulls.
    for sy in (-1, 1):
        def yy(a, b, sy=sy):
            return tuple(sorted((sy * (hl + a), sy * (hl + b))))
        for sx in (-1, 1):
            xa, xb = sorted((sx * ax, sx * (ax - 0.06)))
            ya, yb = yy(-0.02, 0.035)
            k.box((xa, ya, 0.0), (xb, yb, POD_Z1), "silver", bevel=0.006 * bv, skip="z" + ("y" if sy > 0 else "Y"))
        ya, yb = yy(-0.02, 0.045)
        k.box((-ax, ya, 2.08), (ax, yb, POD_Z1), "petrol", bevel=0.008 * bv, skip="y" if sy > 0 else "Y")
        yp = sy * (hl + 0.047)
        pw, ph, pz = 0.36, 0.085, 2.19
        us = (1, 0) if sy > 0 else (0, 1)
        k.quad([(-pw, yp, pz - ph), (pw, yp, pz - ph), (pw, yp, pz + ph), (-pw, yp, pz + ph)], (0, sy, 0), "porcelain",
               [zuv(7, us[0], 0), zuv(7, us[1], 0), zuv(7, us[1], 1), zuv(7, us[0], 1)])
        ya, yb = yy(-0.015, 0.012)
        back = "y" if sy > 0 else "Y"
        for leaf in (() if far else (-1, 1)):
            xo, xi = leaf * (ax - 0.06), leaf * 0.004
            la, lb = sorted((xo, xi))
            for xa, xb in ((la, la + 0.04), (lb - 0.04, lb)):
                k.box((xa, ya, 0.02), (xb, yb, 2.08), "silver", bevel=0.004, skip=back + "Z")
            k.box((la + 0.04, ya, 0.02), (lb - 0.04, yb, 0.17), "silver", bevel=0.004, skip=back + "xX")
            k.box((la + 0.04, ya, 2.03), (lb - 0.04, yb, 2.08), "silver", bevel=0.004, skip=back + "xXZ")
            # Pull: a brass bar on two posts.
            px = leaf * 0.07
            pa, pb = yy(0.012, 0.05)
            for z in (0.98, 1.24):
                k.box((px - 0.006, pa, z - 0.006), (px + 0.006, pb, z + 0.006), "brass", skip="yY")
            pa, pb = yy(0.05, 0.068)
            k.box((px - 0.009, pa, 0.93), (px + 0.009, pb, 1.29), "brass", bevel=0.004)
        yg = sy * (hl - 0.005)
        k.quad([(-ax + 0.06, yg, 0.02), (ax - 0.06, yg, 0.02), (ax - 0.06, yg, 2.08), (-ax + 0.06, yg, 2.08)], (0, sy, 0), "glass",
               [zuv(6, 0, 0), zuv(6, 1, 0), zuv(6, 1, 1), zuv(6, 0, 1)])
    # Its neighbours: the next pods along the bank and the next bank.
    env = [((-hw, s * (hl + POD_GAP), 0), (hw, s * (hl + POD_GAP + POD_L), POD_TOP)) for s in (-1, 1)]
    env = [(tuple(min(a, b) for a, b in zip(lo, hi)), tuple(max(a, b) for a, b in zip(lo, hi))) for lo, hi in env]
    k.occlude(env=env, dist=1.6)
    return k.finish(materials)


def build_rackfront(materials):
    """Node `rackfront`: one rack's front in relief, the first of the +X row (hall.ts repeats it
    twelve times along the row, 0.6 m and one unit of U apart, over the shell's flat face on the
    pods nearest the camera). A door slab with a real gap either side, the status strip, a swing
    handle on an escutcheon, hinges, a label holder and levelling feet. Zone 1 UVs as the
    shell's face, so the shader draws the same door on both."""
    k = Kit("rackfront", ["petrol", "ink", "silver", "brass", "porcelain"])
    hw, hl = POD_W / 2, POD_L / 2
    def front(a, sa, p):
        if a == 0 and sa == 1:
            return zuv(1, (p.y + hl) / RACK_W, (p.z - POD_Z0) / RACK_H)
        return (0.5, 0.5)
    for i in range(1):
        y0 = -hl + i * RACK_W
        # Door slab, 22 mm proud of the frame.
        k.box((hw, y0 + 0.012, POD_Z0 + 0.04), (hw + 0.022, y0 + RACK_W - 0.012, POD_Z1 - 0.012), "petrol", bevel=0.005, skip="x", uvf=front)
        # Status strip at eye height.
        zs = POD_Z0 + 1.415
        k.box((hw + 0.022, y0 + 0.045, zs), (hw + 0.03, y0 + RACK_W - 0.045, zs + 0.045), "ink", bevel=0.003, skip="x", uvf=front)
        # Swing handle: a brass lever on a silver escutcheon, a lock barrel under it.
        ya = y0 + RACK_W - 0.066
        k.box((hw + 0.022, ya, 1.02), (hw + 0.027, ya + 0.036, 1.20), "silver", bevel=0.002, skip="x")
        k.box((hw + 0.027, ya + 0.009, 1.065), (hw + 0.045, ya + 0.027, 1.185), "brass", bevel=0.004, skip="x")
        k.cyl((hw + 0.027, ya + 0.018, 1.04), (hw + 0.032, ya + 0.018, 1.04), 0.008, 8, "silver", caps=(False, True))
        # Hinges in the gap on the other side.
        for z in (0.42, 1.95):
            k.cyl((hw + 0.013, y0 + 0.006, z), (hw + 0.013, y0 + 0.006, z + 0.075), 0.0085, 6, "silver")
        # Label holder, top left.
        k.box((hw + 0.022, y0 + 0.05, 2.205), (hw + 0.025, y0 + 0.15, 2.245), "silver", bevel=0.0015, skip="x")
        k.quad([(hw + 0.0252, y0 + 0.056, 2.211), (hw + 0.0252, y0 + 0.144, 2.211), (hw + 0.0252, y0 + 0.144, 2.239), (hw + 0.0252, y0 + 0.056, 2.239)],
               (1, 0, 0), "porcelain")
        # Levelling feet under the frame.
        for dy in (0.07, RACK_W - 0.07):
            k.cyl((hw - 0.022, y0 + dy, 0.0), (hw - 0.022, y0 + dy, POD_Z0), 0.018, 6, "silver", caps=(False, False))
    k.occlude(env=[((-hw, -hl, POD_Z0), (hw, hl, POD_Z1)), ((-hw + 0.04, -hl + 0.04, 0), (hw - 0.04, hl - 0.04, POD_Z0))], dist=0.5, rays=40)
    return k.finish(materials)


# ============================================================================ scale kit
def build_bollard(materials):
    """Node `bollard`: a 0.9 m steel post with a porcelain band, on a bolted flange."""
    k = Kit("bollard", ["petrol", "silver", "porcelain"])
    k.cyl((0, 0, 0), (0, 0, 0.02), 0.13, 12, "silver", caps=(False, True))
    k.cyl((0, 0, 0.02), (0, 0, 0.86), 0.085, 12, "petrol", caps=(False, False))
    k.cyl((0, 0, 0.86), (0, 0, 0.9), 0.085, 12, "petrol", caps=(False, True), r1=0.05)
    k.cyl((0, 0, 0.62), (0, 0, 0.74), 0.088, 12, "porcelain", caps=(False, False))
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        k.cyl((0.105 * math.cos(a), 0.105 * math.sin(a), 0.02), (0.105 * math.cos(a), 0.105 * math.sin(a), 0.032), 0.012, 6, "silver", caps=(False, True))
    k.cut([0.25])
    k.occlude(dist=0.6, rays=32)
    return k.finish(materials)


def build_ladder(materials):
    """Node `ladder`: a rolling platform ladder (four treads to a 1.25 m platform with a 1.1 m
    guard round it): what someone stands on to reach a pod's cable ladder. It is climbed from
    the -Y end."""
    k = Kit("ladder", ["silver", "ink", "petrol"])
    t, w = 0.032, 0.3               # tube size, half width
    rise, run, n = 0.25, 0.22, 4
    top = (n + 1) * rise            # platform height
    yf = -0.1 - n * run             # the lowest tread's nose
    for sx in (-1, 1):
        x0, x1 = sorted((sx * w, sx * (w - t)))
        k.prism([(yf - 0.04, 0.02), (yf + 0.05, 0.02), (-0.06, top - 0.03), (-0.15, top - 0.03)], x0, x1, "silver", caps=(True, True), axis="x")
        k.prism([(yf - 0.02, 0.93), (yf + 0.02, 0.90), (-0.1, top + 1.07), (-0.1, top + 1.1)], x0, x1, "silver", caps=(True, True), axis="x")
        k.box((x0, yf - 0.02, 0.02), (x1, yf + 0.012, 0.93), "silver")
        for y in (-0.1, 0.5):
            k.box((x0, y - t / 2, 0.06), (x1, y + t / 2, top + 1.1), "silver", skip="z")
        k.box((x0, -0.1, top + 1.1 - t), (x1, 0.5, top + 1.1), "silver")
        k.box((x0, -0.1, top + 0.55 - t / 2), (x1, 0.5, top + 0.55 + t / 2), "silver", skip="yY")
        k.box((x0, yf, 0.06), (x1, 0.5, 0.06 + t), "silver")
        for y in (yf + 0.05, 0.45):
            k.cyl((sx * (w - 0.05), y, 0.035), (sx * w, y, 0.035), 0.035, 8, "ink")
    for j in range(1, n + 1):
        z = top - j * rise
        k.box((-w + t, -0.1 - j * run, z - 0.025), (w - t, -0.1 - (j - 1) * run, z), "ink", bevel=0.004)
    k.box((-w + t, -0.1, top - 0.03), (w - t, 0.5, top), "ink", bevel=0.004)
    k.box((-w, 0.5 - t, top + 1.1 - t), (w, 0.5, top + 1.1), "silver")
    k.box((-w, 0.5 - t, top + 0.55 - t / 2), (w, 0.5, top + 0.55 + t / 2), "silver", skip="xX")
    k.box((-w, 0.5 - 0.012, top), (w, 0.5, top + 0.1), "petrol", skip="z")
    k.occlude(dist=0.5, rays=24)
    return k.finish(materials)


# ============================================================================ gantry
G_INNER = 12.0          # half the clear width
G_LEG_X, G_LEG_Y = 1.8, 2.2     # column section: depth across the span, flange width along the direction of travel
G_CLEAR = 22.5          # beam underside above the floor
G_TOP = G_CLEAR + 2.6   # 25.1
G_CHORD = 0.32
G_PLATE = 0.19          # top of the base plate (50 mm of grout, 140 mm of steel)


def h_section(hx, hy, tf, tw, r, tip=0.02):
    """Wide-flange outline (counter-clockwise; flanges at x = +-hx, the web along x) with root
    fillets between web and flange and eased flange tips. Returns points and smooth flags."""
    pts, sm = [], []
    def add(x, y, s=False):
        pts.append((x, y))
        sm.append(s)
    k = r * (1 - 0.7071)
    # Lower channel (y < 0), left to right, then the right flange, upper channel, left flange.
    for sy in (-1, 1):
        s = -sy                                    # walking +x along the lower side, -x along the upper
        xa, xb = (-hx, hx) if sy < 0 else (hx, -hx)
        d = 1 if sy < 0 else -1
        add(xa, sy * (hy - tip), True)
        add(xa + d * tip, sy * hy, True)
        add(xa + d * (tf - tip), sy * hy, True)
        add(xa + d * tf, sy * (hy - tip), True)
        add(xa + d * tf, sy * (tw + r), True)
        add(xa + d * (tf + k), sy * (tw + k), True)
        add(xa + d * (tf + r), sy * tw, True)
        add(xb - d * (tf + r), sy * tw, True)
        add(xb - d * (tf + k), sy * (tw + k), True)
        add(xb - d * tf, sy * (tw + r), True)
        add(xb - d * tf, sy * (hy - tip), True)
        add(xb - d * (tf - tip), sy * hy, True)
        add(xb - d * tip, sy * hy, True)
        add(xb, sy * (hy - tip), True)
    return pts, sm


def grow(outline, d):
    """The outline moved out by d along its vertex normals (for weld beads)."""
    n = len(outline)
    out = []
    for i in range(n):
        a, b, c = Vector(outline[i - 1]), Vector(outline[i]), Vector(outline[(i + 1) % n])
        n1 = Vector(((b - a).y, -(b - a).x)).normalized()
        n2 = Vector(((c - b).y, -(c - b).x)).normalized()
        m = (n1 + n2)
        m = m.normalized() if m.length > 1e-6 else n1
        out.append((b.x + m.x * d, b.y + m.y * d))
    return out


def build_gantry(materials):
    """Node `gantry`: the +X half of the portal (hall.ts mirrors it): a wide-flange steel column (root fillets, stiffeners, a welded foot on a
    grouted base plate held by eight anchor bolts, an up-light with a louvre and a cable riser in
    the web channels, a bay number painted on the web) and half the lattice beam (hollow chords,
    angle lacing on bolted gussets, a splice at mid-span, cable trays, the light bar on its
    hangers, a handrail along the top). Node `gantryladder`: the caged ladder up the nave face
    of the -X column, drawn once per gantry.

    Zone 8 (the web faces at 2.3 .. 2.9 m): the bay number, two glyphs, U = 0..2 across."""
    k = Kit("gantry", ["petrol", "ink", "silver", "teal", "porcelain"])
    hx, hy = G_LEG_X / 2, G_LEG_Y / 2          # 0.9, 1.1
    tf, tw = 0.14, 0.07
    sec, sm = h_section(hx, hy, tf, tw, 0.12)

    for side in (1,):
        cx = side * (G_INNER + hx)
        at = lambda pts: [(cx + x, y) for x, y in pts]
        # Grout, base plate, anchor bolts: washer, hex nut, the thread standing proud.
        k.box((cx - 1.4, -1.65, 0.0), (cx + 1.4, 1.65, 0.05), "ink", skip="z")
        k.box((cx - 1.35, -1.6, 0.05), (cx + 1.35, 1.6, G_PLATE), "petrol", bevel=0.02, skip="z")
        for bx in (cx - 1.13, cx + 1.13):
            for by in (-1.2, -0.4, 0.4, 1.2):
                k.box((bx - 0.11, by - 0.11, G_PLATE), (bx + 0.11, by + 0.11, G_PLATE + 0.025), "silver", bevel=0.006, skip="z")
                k.cyl((bx, by, G_PLATE + 0.025), (bx, by, G_PLATE + 0.105), 0.081, 6, "silver", caps=(False, False), phase=0.3)
                k.cyl((bx, by, G_PLATE + 0.105), (bx, by, G_PLATE + 0.125), 0.081, 6, "silver", caps=(False, True), r1=0.066, phase=0.3)
                k.cyl((bx, by, G_PLATE + 0.125), (bx, by, G_PLATE + 0.2), 0.04, 8, "silver", caps=(False, True))
        # The column and the weld that holds it to the plate.
        k.prism(at(sec), G_PLATE, G_TOP, "petrol", smooth=sm, caps=(False, False))
        k.prism(at(grow(sec, 0.035)), G_PLATE, G_PLATE + 0.012, "petrol", smooth=sm, caps=(False, False), top=at(grow(sec, 0.03)))
        k.prism(at(grow(sec, 0.03)), G_PLATE + 0.012, G_PLATE + 0.04, "petrol", smooth=sm, caps=(False, False), top=at(grow(sec, 0.002)))
        # Stiffeners between the flanges, both sides of the web, with a weld line of their own.
        z = 3.3
        while z < G_CLEAR - 1.0:
            for sy in (-1, 1):
                ya, yb = sorted((sy * tw, sy * (hy - 0.07)))
                k.box((cx - hx + tf, ya, z - 0.035), (cx + hx - tf, yb, z + 0.035), "petrol", bevel=0.012, skip="xX" + ("Y" if sy < 0 else "y"))
            z += 3.2
        # The knee: cover plates box the column where the beam frames in, under a cap plate.
        for sy in (-1, 1):
            ya, yb = sorted((sy * (hy - 0.0), sy * (hy - 0.05)))
            k.box((cx - hx + tf, ya, G_CLEAR - 0.4), (cx + hx - tf, yb, G_TOP), "petrol", bevel=0.01, skip="xXZ" + ("Y" if sy < 0 else "y"))
        k.box((cx - hx - 0.16, -hy - 0.16, G_TOP), (cx + hx + 0.16, hy + 0.16, G_TOP + 0.2), "petrol", bevel=0.03)
        for sy in (-1, 1):
            # Up-light at the foot of each web channel: a housing, the lens, a louvre over it.
            ya, yb = sorted((sy * 0.3, sy * 0.86))
            k.box((cx - 0.42, ya, G_PLATE), (cx + 0.42, yb, G_PLATE + 0.34), "petrol", bevel=0.02, skip="z")
            k.quad([(cx - 0.36, ya + 0.06, G_PLATE + 0.345), (cx + 0.36, ya + 0.06, G_PLATE + 0.345), (cx + 0.36, yb - 0.06, G_PLATE + 0.345),
                    (cx - 0.36, yb - 0.06, G_PLATE + 0.345)], (0, 0, 1), "teal")
            for i in range(5):
                x = cx - 0.3 + i * 0.15
                k.box((x - 0.012, ya + 0.04, G_PLATE + 0.34), (x + 0.012, yb - 0.04, G_PLATE + 0.4), "ink", skip="z")
            # Cable riser up the web: three cables in clips.
            for i, r in enumerate((0.04, 0.03, 0.035)):
                x = cx + 0.46 + i * 0.09
                k.cyl((x, sy * (tw + r), G_PLATE), (x, sy * (tw + r), G_CLEAR + 0.3), r, 6, "ink", caps=(False, False))
            z = 1.6
            while z < G_CLEAR:
                ya, yb = sorted((sy * tw, sy * (tw + 0.1)))
                k.box((cx + 0.39, ya, z - 0.03), (cx + 0.71, yb, z + 0.03), "silver", skip="y" if sy > 0 else "Y")
                z += 3.2
            # The bay number, painted on the web at eye height (well, the hall's eye height).
            yw = sy * (tw + 0.002)
            us = (0, 2) if sy < 0 else (2, 0)
            k.quad([(cx - 0.47, yw, 2.3), (cx + 0.19, yw, 2.3), (cx + 0.19, yw, 2.95), (cx - 0.47, yw, 2.95)], (0, sy, 0), "petrol",
                   [zuv(8, us[0], 0), zuv(8, us[1], 0), zuv(8, us[1], 1), zuv(8, us[0], 1)])

    ci = G_CHORD / 2
    xe = G_INNER
    zb0, zb1 = G_CLEAR + ci, G_TOP - ci
    yf, yk = -1.0, 1.0
    # Beam: four hollow-section chords with end plates, spliced at mid-span.
    for y in (yf, yk):
        for z in (zb0, zb1):
            k.box((0.0, y - ci, z - ci), (xe, y + ci, z + ci), "petrol", bevel=0.025, skip="xX")
            for sx in (1,):
                xa, xb = sorted((sx * (xe - 0.04), sx * xe))
                k.box((xa, y - ci - 0.06, z - ci - 0.06), (xb, y + ci + 0.06, z + ci + 0.06), "petrol", skip="xX"[sx > 0])
            # Splice: cover plates on the outer and the upper/lower face, four bolts each.
            so = 1 if y > 0 else -1
            ya, yb = sorted((y + so * ci, y + so * (ci + 0.03)))
            k.box((0.0, ya, z - ci + 0.04), (0.5, yb, z + ci - 0.04), "petrol", bevel=0.008, skip="x" + "yY"[so < 0])
            for bx in (0.14, 0.36):
                yc, yd = sorted((y + so * (ci + 0.03), y + so * (ci + 0.055)))
                k.box((bx - 0.03, yc, z - 0.03), (bx + 0.03, yd, z + 0.03), "silver", skip="yY"[so < 0])
    panels = 5                                      # this half's; the diagonals rise from mid-span outward
    xs = [i * G_INNER / panels for i in range(panels + 1)]
    for y, sy in ((yf, -1), (yk, 1)):
        nrm = (0, sy, 0)
        yo = y + sy * ci                            # the chords' outer face
        for i, x in enumerate(xs):
            # Gusset plates on the chords' outer faces at every node, bolted through.
            for z in (zb0, zb1):
                if (i % 2 == 0) == (z == zb0) or 0 < i < panels:
                    ya, yb = sorted((yo, yo + sy * 0.03))
                    zc = z + (0.2 if z == zb0 else -0.2)
                    k.box((max(0.0, x - 0.34), ya, zc - 0.36), (min(xe, x + 0.34), yb, zc + 0.36), "petrol", bevel=0.008, skip=("x" if i == 0 else "") + "yY"[sy < 0])
                    for bx in (-0.2, 0.2):
                        for bz in (-0.2, 0.12):
                            if 0.0 < x + bx < xe:
                                yc, yd = sorted((yo + sy * 0.03, yo + sy * 0.052))
                                k.box((x + bx - 0.028, yc, zc + bz - 0.028), (x + bx + 0.028, yd, zc + bz + 0.028), "silver", skip="yY"[sy < 0])
            # Lacing: angles (a flat on the gussets, a leg standing off it).
            ym = yo + sy * 0.045
            if i < panels:
                k.member((x, ym, zb0 + 0.1), (x, ym, zb1 - 0.1), 0.16 if i else 0.08, nrm, "petrol", h=0.03, off=0.0 if i else (-0.04 if sy > 0 else 0.04))
                if i:
                    k.member((x, ym + sy * 0.06, zb0 + 0.1), (x, ym + sy * 0.06, zb1 - 0.1), 0.03, nrm, "petrol", h=0.1, off=0.065)
            if i < panels:
                za, zc = (zb0, zb1) if i % 2 == 0 else (zb1, zb0)
                p0, p1 = Vector((x, ym, za)), Vector((xs[i + 1], ym, zc))
                d = (p1 - p0).normalized()
                k.member(p0 + d * 0.25, p1 - d * 0.25, 0.16, nrm, "petrol", h=0.03)
                k.member(p0 + d * 0.25 + Vector((0, sy * 0.06, 0)), p1 - d * 0.25 + Vector((0, sy * 0.06, 0)), 0.03, nrm, "petrol", h=0.1, off=0.065)
    for i, x in enumerate(xs):
        if i < panels:
            hw_ = 0.14 if i else 0.07                # the strut on the mid-span line is halved by the mirror
            k.member((x + (0.035 if not i else 0.0), yf + ci, zb1), (x + (0.035 if not i else 0.0), yk - ci, zb1), hw_, (0, 0, 1), "petrol", h=0.14)
            k.member((x + (0.035 if not i else 0.0), yf + ci, zb0), (x + (0.035 if not i else 0.0), yk - ci, zb0), hw_, (0, 0, -1), "petrol", h=0.14)
        if i < panels:
            ya, yc = (yf, yk) if i % 2 == 0 else (yk, yf)
            k.member((x, ya, zb1 + ci + 0.02), (xs[i + 1], yc, zb1 + ci + 0.02), 0.14, (0, 0, 1), "petrol", h=0.03)

    # Haunch braces from the columns up to the bottom chords, on end plates.
    for side in (1,):
        for y, sy in ((yf, -1), (yk, 1)):
            k.member((side * G_INNER, y, G_CLEAR - 3.3), (side * (G_INNER - 3.3), y, zb0 - ci), 0.26, (0, sy, 0), "petrol", h=0.26, caps=True)
            xa, xb = sorted((side * G_INNER, side * (G_INNER - 0.04)))
            k.box((xa, y - 0.24, G_CLEAR - 3.75), (xb, y + 0.24, G_CLEAR - 2.95), "petrol", bevel=0.008, skip="xX"[side < 0])

    # Two cable trays inside the beam, just above its underside, each carrying its cables.
    for y in (-0.5, 0.5):
        k.box((0.0, y - 0.27, G_CLEAR + 0.36), (xe, y + 0.27, G_CLEAR + 0.39), "silver", skip="xXZ")
        for sy in (-1, 1):
            ya, yb = sorted((y + sy * 0.27, y + sy * 0.25))
            k.box((0.0, ya, G_CLEAR + 0.36), (xe, yb, G_CLEAR + 0.5), "silver", skip="xXz")
        for i, r in enumerate((0.05, 0.04, 0.055, 0.035, 0.045)):
            k.cyl((0.0, y - 0.19 + i * 0.095, G_CLEAR + 0.39 + r), (xe, y - 0.19 + i * 0.095, G_CLEAR + 0.39 + r), r, 6, "ink", caps=(False, False))

    # The light bar: an extruded housing with end caps, a diffuser, hung on six wires with
    # turnbuckles; its underside is 22.05 m up.
    lb0, lb1 = G_CLEAR - 0.45, G_CLEAR - 0.30
    k.box((0.0, -0.11, lb0), (10.4, 0.11, lb1), "teal", bevel=0.02, skip="xXZ")
    k.box((0.0, -0.16, lb1), (10.5, 0.16, lb1 + 0.09), "petrol", bevel=0.02, skip="x")
    for sx in (1,):
        xa, xb = sorted((sx * 10.4, sx * 10.5))
        k.box((xa, -0.13, lb0 - 0.01), (xb, 0.13, lb1), "petrol", bevel=0.01, skip="Z")
    for i in range(3, 6):
        x = -9.6 + i * (19.2 / 5)
        k.cyl((x, 0, lb1 + 0.09), (x, 0, G_CLEAR + 0.02), 0.012, 5, "silver", caps=(False, False))
        k.box((x - 0.022, -0.022, lb1 + 0.16), (x + 0.022, 0.022, lb1 + 0.26), "silver")

    # Access: a handrail along the top chords (the caged ladder is its own node).
    for y, sy in ((yf, -1), (yk, 1)):
        z0 = G_TOP + 0.02
        for x in [(-G_INNER + 0.3) + j * ((2 * G_INNER - 0.6) / 9) for j in range(5, 10)]:
            k.box((x - 0.022, y - 0.022, z0), (x + 0.022, y + 0.022, z0 + 1.1), "silver", skip="z")
        for dz, t in ((1.1, 0.024), (0.55, 0.018)):
            k.box((0.0, y - t, z0 + dz - t), (G_INNER - 0.3, y + t, z0 + dz + t), "silver", skip="x")
        k.box((0.0, y - 0.008, z0), (G_INNER - 0.3, y + 0.008, z0 + 0.1), "petrol", skip="xz")
    k.cut([0.6, 1.6, 4.5])
    k.occlude(dist=2.2, rays=28)
    return k.finish(materials)




def build_gantry_ladder(materials):
    """Node `gantryladder`: a caged ladder up the nave face of the -X column, from 0.4 m to a
    landing level above the beam's underside."""
    k = Kit("gantryladder", ["silver"])
    lx = -G_INNER                                   # the flange face the ladder stands off
    for y in (-0.25, 0.25):
        k.box((lx + 0.16, y - 0.02, 0.4), (lx + 0.2, y + 0.02, G_CLEAR + 1.2), "silver", skip="z")
    z = 0.7
    i = 0
    while z < G_CLEAR + 0.9:
        k.box((lx + 0.165, -0.25, z - 0.014), (lx + 0.195, 0.25, z + 0.014), "silver", skip="yY")
        if i % 10 == 0:                              # stand-offs back to the flange
            for y in (-0.25, 0.25):
                k.box((lx, y - 0.02, z - 0.02), (lx + 0.16, y + 0.02, z + 0.02), "silver", skip="xX")
        z += 0.3
        i += 1
    hoop = [(0.2 + 0.62 * math.sin(a), 0.36 * math.cos(a)) for a in (math.radians(v) for v in (0, 30, 60, 90, 120, 150, 180))]
    hoop = [(0.2, 0.36)] + hoop[1:-1] + [(0.2, -0.36)]
    z = 2.6
    while z < G_CLEAR + 1.0:
        for (ax_, ay), (bx_, by) in zip(hoop[:-1], hoop[1:]):
            k.member((lx + ax_, ay, z), (lx + bx_, by, z), 0.05, (0, 0, 1), "silver", h=0.012)
        z += 1.5
    for px, py in hoop[1:-1:1]:
        k.box((lx + px - 0.006, py - 0.02, 2.6), (lx + px + 0.006, py + 0.02, G_CLEAR + 0.6), "silver", skip="zZ")
    # The column it is bolted to, for the occlusion.
    k.occlude(env=[((-G_INNER - 0.14, -1.1, 0.0), (-G_INNER, 1.1, G_TOP))], dist=1.0, rays=20)
    return k.finish(materials)


# ============================================================================ export / checks
def layout_node(layout: dict):
    """An empty carrying the plan as a JSON string (glTF extras): hall.ts stands the racks from it."""
    ob = bpy.data.objects.new("layout", None)
    bpy.context.scene.collection.objects.link(ob)
    ob["layout"] = json.dumps(layout, separators=(",", ":"))
    return ob


# ============================================================================ bakes
def cycles_setup(samples: int, threads: int = 3):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    if sc.world is None:
        sc.world = bpy.data.worlds.new("bake-world")
    return sc


def proxy_box(name, size, loc, rot_z=0.0):
    """A box of full size (sx, sy, sz) standing on z = loc[2], for the bake scene."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], (v.co.z + 0.5) * size[2]))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    ob.rotation_euler = (0, 0, rot_z)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def proxy_drum(name, radius, height, loc, seg=48):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=radius, radius2=radius, depth=height)
    for v in bm.verts:
        v.co.z += height / 2
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    return ob


def hall_scene(layout: dict, gantry):
    """Everything of the hall that shades its floor, as plain geometry in Blender space
    (x, -z, height above the floor), with rough stand-ins for the station objects. Returns the
    pods' end doors (the emitters for the spill bake)."""
    doors = []
    glow = bpy.data.materials.new("door-glow")
    glow.use_nodes = True
    nt = glow.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    out_ = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], out_.inputs[0])
    for i, (x, z, _seed, _code, _low) in enumerate(layout["pods"]):
        proxy_box(f"pod{i}", (POD_W, POD_L, POD_Z1), (x, -z, 0.0))
        for sy in (-1, 1):
            d = proxy_box(f"door{i}{sy}", (1.08, 0.01, 2.06), (x, -z + sy * (POD_L / 2 + 0.02), 0.02))
            d.data.materials.append(glow)
            doors.append(d)
    out = []
    for i, z in enumerate(layout["gantryZ"]):
        for sx in (1, -1):
            g = bpy.data.objects.new(f"gan{i}{sx}", gantry.data)
            g.location = (0, -z, 0)
            g.scale = (sx, 1, 1)
            bpy.context.scene.collection.objects.link(g)
            out.append(g)
    for x, z in layout["bollards"]:
        proxy_drum("bol", 0.09, 0.9, (x, -z, 0), seg=8)
    st = layout["stations"]
    h = 0.35
    s = st["hero"]
    out.append(proxy_box("b-hero", (8.6, 6.4, h), (s["x"], -s["z"], 0), s["yaw"]))
    s = st["instrument"]
    out.append(proxy_drum("b-inst", 4.65, h, (s["x"], -s["z"], 0)))
    s = st["chains"]
    for sx in (-1, 1):
        out.append(proxy_drum(f"b-chain{sx}", 2.95, h, (s["x"] + sx * 3.4 * math.cos(s["yaw"]), -s["z"] + sx * 3.4 * math.sin(s["yaw"]), 0)))
    s = st["embedding"]
    out.append(proxy_drum("b-emb", 3.5, 0.3, (s["x"], -s["z"], 0)))
    s = st["timeline"]
    c, sn = math.cos(s["yaw"]), math.sin(s["yaw"])
    for dz in (-3.12, 3.12):   # the two saddles (three: local z = dz; Blender local y = -dz)
        out.append(proxy_box(f"b-saddle{dz}", (2.5, 0.52, 2.2), (s["x"] + sn * dz, -s["z"] - c * dz, 0), s["yaw"]))
    for dx in (-0.9, 0.9):
        out.append(proxy_box(f"b-rail{dx}", (0.3, 6.9, 0.2), (s["x"] + c * dx, -s["z"] + sn * dx, 0), s["yaw"]))
    s = st["oncall"]
    out.append(proxy_box("b-oncall", (8.8, 6.0, h), (s["x"], -s["z"], 0), s["yaw"]))
    # The station objects themselves, roughly: what stands on each base keeps light off it.
    s = st["hero"]
    out.append(proxy_box("o-console", (6.2, 4.2, 1.2), (s["x"], -s["z"], h), s["yaw"]))
    s = st["instrument"]
    out.append(proxy_box("o-inst", (5.6, 4.8, 3.6), (s["x"], -s["z"], 0.9)))
    s = st["chains"]
    for sx in (-1, 1):
        out.append(proxy_drum(f"o-tower{sx}", 2.2, 9.0, (s["x"] + sx * 3.4 * math.cos(s["yaw"]), -s["z"] + sx * 3.4 * math.sin(s["yaw"]), h)))
    s = st["timeline"]
    out.append(proxy_box("o-drum", (3.6, 6.0, 3.6), (s["x"], -s["z"], 1.2), s["yaw"]))
    s = st["oncall"]
    out.append(proxy_box("o-clock", (5.4, 2.6, 3.0), (s["x"], -s["z"], h), s["yaw"]))
    # Walls (the roof is too far up to shade the floor at this range).
    zc, ln = -(HALL_Z0 + HALL_Z1) / 2, HALL_Z0 - HALL_Z1
    out.append(proxy_box("w-x0", (0.5, ln, 26.0), (-WALL_X - 0.25, zc, 0)))
    out.append(proxy_box("w-x1", (0.5, ln, 26.0), (WALL_X + 0.25, zc, 0)))
    out.append(proxy_box("w-z0", (2 * WALL_X, 0.5, 26.0), (0, -HALL_Z0 - 0.25, 0)))
    out.append(proxy_box("w-z1", (2 * WALL_X, 0.5, 26.0), (0, -HALL_Z1 + 0.25, 0)))
    return doors


def bake_floor(layout: dict, gantry, size=(1024, 4096), samples=64, distance=4.0):
    """The floor map. R: ambient occlusion from everything that stands on the floor (pods,
    gantry feet, bollards, bases and what stands on them, walls) within `distance` metres.
    G: the light the pods' glazed end doors spill on the floor (their aisles are lit).
    Returns two float arrays h x w."""
    import numpy as np
    import time
    sc = cycles_setup(samples)
    doors = hall_scene(layout, gantry)
    w, h = size
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    x0, x1, y0, y1 = -WALL_X, WALL_X, -HALL_Z0, -HALL_Z1
    vs = [bm.verts.new(p) for p in ((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0))]
    f = bm.faces.new(vs)
    for loop, t in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv].uv = t
    me = bpy.data.meshes.new("floor")
    bm.to_mesh(me)
    bm.free()
    floor = bpy.data.objects.new("floor", me)
    sc.collection.objects.link(floor)
    mat = bpy.data.materials.new("floor-bake")
    mat.use_nodes = True
    img = bpy.data.images.new("floor-bake", w, h, alpha=False, float_buffer=True)
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    me.materials.append(mat)
    sc.world.light_settings.distance = distance
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    for ob in sc.objects:
        ob.select_set(False)
    floor.select_set(True)
    bpy.context.view_layer.objects.active = floor
    sc.render.bake.margin = 2
    px = np.empty(w * h * 4, dtype=np.float32)

    t0 = time.time()
    for d in doors:
        d.hide_render = True
    bpy.ops.object.bake(type="AO")
    img.pixels.foreach_get(px)
    ao = px.reshape(h, w, 4)[:, :, 0].copy()
    print(f"[bake] floor AO {w}x{h} @ {samples} spp, {distance} m: {time.time() - t0:.1f} s  mean={ao.mean():.3f}")

    return ao, spill_map(layout, size)


def spill_map(layout: dict, size):
    """The light each pod's glazed end doors (1.08 x 2.06 m, radiance 1) throw on the floor of
    the cross-aisle in front of them: summed analytically from a grid of points on each door.
    The pod across the cross-aisle stops it; sideways it runs on into the nave and the service
    aisles. (Cycles needs most of an hour for this many small emitters; this takes seconds.)"""
    import numpy as np
    w, h = size
    E = np.zeros((h, w), dtype=np.float32)
    fx, fz = w / (2 * WALL_X), h / (HALL_Z0 - HALL_Z1)          # texels per metre
    have = {(round(p[0], 1), round(p[1], 1)) for p in layout["pods"]}
    pitch = POD_L + POD_GAP
    pts = [(ex, ey) for ex in (-0.36, 0.0, 0.36) for ey in (0.3, 0.8, 1.3, 1.8)]
    area = 1.08 * 2.06 / len(pts)
    for x, z, *_ in layout["pods"]:
        for s in (-1, 1):                                       # the door facing +z, the one facing -z
            zd = z + s * (POD_L / 2 + 0.02)
            reach = POD_GAP - 0.04 if (round(x, 1), round(z + s * pitch, 1)) in have else 9.0
            za, zb = sorted((zd, zd + s * reach))
            c0, c1 = max(0, int((x - 9 + WALL_X) * fx)), min(w, int((x + 9 + WALL_X) * fx) + 1)
            r0, r1 = max(0, int((HALL_Z0 - zb) * fz)), min(h, int((HALL_Z0 - za) * fz) + 1)
            X = (np.arange(c0, c1) + 0.5) / fx - WALL_X
            Z = HALL_Z0 - (np.arange(r0, r1) + 0.5) / fz
            dzf = np.clip((Z - zd) * s, 0.0, None)[:, None]
            for ex, ey in pts:
                dx = (X - (x + ex))[None, :]
                r2 = dx * dx + dzf * dzf + ey * ey
                E[r0:r1, c0:c1] += (area * ey / math.pi) * dzf / (r2 * r2)
    # Nothing lands under a pod.
    for x, z, *_ in layout["pods"]:
        c0, c1 = int((x - POD_W / 2 + WALL_X) * fx) + 1, int((x + POD_W / 2 + WALL_X) * fx)
        r0, r1 = int((HALL_Z0 - (z + POD_L / 2)) * fz) + 1, int((HALL_Z0 - (z - POD_L / 2)) * fz)
        E[r0:r1, c0:c1] = 0.0
    print(f"[bake] door spill: mean={E.mean():.4f} p99={np.percentile(E, 99):.3f} max={E.max():.3f}")
    return E


def blur(a, sigma: float):
    """Separable gaussian (numpy only)."""
    import numpy as np
    r = max(1, int(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda m: np.convolve(np.pad(m, r, mode="edge"), k, mode="valid"), 0, a)
    return np.apply_along_axis(lambda m: np.convolve(np.pad(m, r, mode="edge"), k, mode="valid"), 1, a)


def make_tiles(size=1024, seed=7):
    """The raised floor's tile set, tiling every 2.4 m (a 4 x 4 block of 600 mm tiles), from a
    height field: each tile a hair higher or lower and tilted its own way, a chamfered joint
    between tiles, a pedestal screw at each corner, a few scuff arcs, fine undulation.
    Returns (normal, mask) as float arrays, row 0 at the top. Normal: RGB = n * 0.5 + 0.5 with
    +R along U, +G along V (up the image). Mask: R = occlusion in the joints, G = roughness
    (0.5 = the material's own), B = albedo (0.5 = unchanged)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = size
    t = n // 4                                    # pixels per tile
    mm = 2400.0 / n                               # millimetres per pixel
    yy, xx = np.mgrid[0:n, 0:n]
    tx, ty = xx // t, yy // t
    fx, fy = (xx % t + 0.5) / t - 0.5, (yy % t + 0.5) / t - 0.5       # -0.5 .. 0.5 across a tile
    def smooth_noise(cut, power=1.0):
        """Tileable band-limited noise, unit variance."""
        f = np.fft.fft2(rng.standard_normal((n, n)))
        kx = np.fft.fftfreq(n)[None, :] * n
        ky = np.fft.fftfreq(n)[:, None] * n
        k = np.hypot(kx, ky)
        f *= np.exp(-(k / cut) ** 2) * (1.0 / np.maximum(k, 1.0) ** power)
        a = np.real(np.fft.ifft2(f))
        return (a - a.mean()) / a.std()
    lift = rng.uniform(-0.35, 0.35, (4, 4))[ty, tx]                  # mm
    sx_, sy_ = rng.uniform(-1.0, 1.0, (4, 4))[ty, tx], rng.uniform(-1.0, 1.0, (4, 4))[ty, tx]
    h = lift + (sx_ * fx + sy_ * fy) * 0.6                            # tilt: up to 0.6 mm across a tile
    h += 0.03 * smooth_noise(40.0, 0.5) + 0.015 * smooth_noise(160.0)  # undulation, orange peel
    # Joints: a 3 mm gap 3.5 mm deep with a 4 mm chamfer either side.
    d = np.minimum(np.minimum(xx % t, t - 1 - xx % t), np.minimum(yy % t, t - 1 - yy % t)) * mm + mm / 2
    joint = np.clip((5.5 - d) / 4.0, 0.0, 1.0)
    h -= 3.5 * joint ** 1.5
    # Pedestal screws: a countersunk head 25 mm in from each corner.
    cx_, cy_ = np.minimum(xx % t, t - 1 - xx % t) * mm, np.minimum(yy % t, t - 1 - yy % t) * mm
    rs = np.hypot(cx_ - 26.0, cy_ - 26.0)
    screw = np.clip((8.0 - rs) / 3.0, 0.0, 1.0)
    h -= 0.8 * screw
    slot = (np.abs(cx_ - cy_) < 1.6) & (rs < 6.0)
    h -= 0.6 * slot
    # Scuff arcs: where a castor turned.
    rough = np.zeros((n, n))
    for _ in range(12):
        ax_, ay_, rad = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(60, 260) / mm
        a0, span = rng.uniform(0, 2 * np.pi), rng.uniform(0.25, 0.9)
        dx = (xx - ax_ + n / 2) % n - n / 2
        dy = (yy - ay_ + n / 2) % n - n / 2
        r = np.hypot(dx, dy)
        ang = (np.arctan2(dy, dx) - a0) % (2 * np.pi)
        w = rng.uniform(1.2, 3.0)
        arc = np.exp(-((r - rad) / w) ** 2) * np.clip(1 - np.abs(ang / span - 0.5) * 2, 0, 1) ** 0.5 * (ang < span)
        rough += arc * rng.uniform(0.2, 0.7)
        h -= 0.05 * arc
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * mm)
    gy = -(np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * mm)             # +V is up the image
    nz = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    normal = np.stack([-gx * nz, -gy * nz, nz], axis=-1) * 0.5 + 0.5
    ao = 1.0 - 0.85 * np.clip((7.0 - d) / 6.0, 0.0, 1.0) ** 1.2 - 0.5 * screw
    tile_r = rng.uniform(-1, 1, (4, 4))[ty, tx]
    rgh = 0.5 + 0.10 * tile_r + 0.10 * smooth_noise(6.0) + 0.05 * smooth_noise(90.0) + 0.28 * np.clip(rough, 0, 1) + 0.3 * joint
    speck = smooth_noise(400.0)
    alb = 0.5 + 0.09 * rng.uniform(-1, 1, (4, 4))[ty, tx] + 0.05 * smooth_noise(10.0) + 0.07 * np.clip(speck - 1.6, 0, 1.5) - 0.06 * np.clip(-speck - 1.7, 0, 1.5)
    alb -= 0.2 * joint + 0.05 * np.clip(rough, 0, 1)
    mask = np.stack([ao, rgh, alb], axis=-1)
    return np.clip(normal, 0, 1), np.clip(mask, 0, 1)


def save_webp(path: Path, rgb, quality=84):
    """rgb: float array h x w x 3 in 0..1, row 0 at the bottom (Blender's order)."""
    import numpy as np
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    a = (np.clip(rgb[::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(a, "RGB").save(path, "WEBP", quality=quality, method=6)
    print(f"[tex] {path}  {a.shape[1]}x{a.shape[0]}  {path.stat().st_size / 1024:.1f} KiB")
    return path.stat().st_size


def export_glb(objs, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    for ob in bpy.context.scene.objects:
        ob.select_set(False)
    for ob in objs:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=True, export_extras=True,
        export_yup=True, export_apply=True, export_texcoords=True, export_normals=True,
        export_tangents=False, export_vertex_color="ACTIVE", export_all_vertex_colors=False,
        export_active_vertex_color_when_no_material=True, export_attributes=False,
        export_materials="EXPORT", export_image_format="NONE", export_cameras=False,
        export_lights=False, export_animations=False, export_skins=False, export_morph=False,
        export_draco_mesh_compression_enable=False, export_meshopt_compression_enable=False,
        export_use_gltfpack=False,
    )
    return path.stat().st_size


def quantise(path: Path):
    """Rewrite the GLB smaller (KHR_mesh_quantization, which three.js reads natively): normals
    as signed bytes, the occlusion colour as unsigned bytes, and no texture coordinates on
    primitives that have no zone (hall.ts fills them in)."""
    import numpy as np
    data = path.read_bytes()
    clen, _ = struct.unpack_from("<II", data, 12)
    gj = json.loads(data[20:20 + clen].decode("utf-8"))
    bin_ = data[20 + clen + 8:]
    acc, views = gj["accessors"], gj["bufferViews"]
    comp = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    def read(i):
        a = acc[i]
        v = views[a["bufferView"]]
        n = width[a["type"]]
        dt = np.dtype(comp[a["componentType"]])
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", dt.itemsize * n)
        raw = np.frombuffer(bin_, dtype=np.uint8, count=(a["count"] - 1) * stride + dt.itemsize * n, offset=off)
        if stride == dt.itemsize * n:
            return raw.view(dt).reshape(a["count"], n).copy()
        rows = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * n), strides=(stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(a["count"], n).copy()
    out, new_views, new_acc = bytearray(), [], []
    def write(arr, type_, ctype, normalized=False, target=None, minmax=False, stride=None):
        raw = arr.tobytes()
        if stride and stride != arr.dtype.itemsize * arr.shape[1]:
            pad = np.zeros((arr.shape[0], stride), dtype=np.uint8)
            pad[:, :arr.dtype.itemsize * arr.shape[1]] = arr.view(np.uint8).reshape(arr.shape[0], -1)
            raw = pad.tobytes()
        while len(out) % 4:
            out.append(0)
        v = dict(buffer=0, byteOffset=len(out), byteLength=len(raw))
        if target:
            v["target"] = target
        if stride:
            v["byteStride"] = stride
        out.extend(raw)
        new_views.append(v)
        a = dict(bufferView=len(new_views) - 1, componentType=ctype, count=int(arr.shape[0]), type=type_)
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]
        new_acc.append(a)
        return len(new_acc) - 1
    for mesh in gj["meshes"]:
        for p in mesh["primitives"]:
            at = p["attributes"]
            pos = read(at["POSITION"]).astype(np.float32)
            new = dict(POSITION=write(pos, "VEC3", 5126, target=34962, minmax=True))
            nrm = read(at["NORMAL"]).astype(np.float64)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            new["NORMAL"] = write(np.round(nrm * 127).astype(np.int8), "VEC3", 5120, normalized=True, target=34962, stride=4)
            if "TEXCOORD_0" in at:
                uv = read(at["TEXCOORD_0"]).astype(np.float32)
                if np.abs(uv - 0.5).max() > 1e-4:
                    new["TEXCOORD_0"] = write(uv, "VEC2", 5126, target=34962)
            if "COLOR_0" in at:
                a = acc[at["COLOR_0"]]
                col = read(at["COLOR_0"]).astype(np.float64)
                if a["componentType"] != 5126:
                    col /= {5121: 255.0, 5123: 65535.0}[a["componentType"]]
                c4 = np.ones((col.shape[0], 4))
                c4[:, :col.shape[1]] = col
                new["COLOR_0"] = write(np.round(np.clip(c4, 0, 1) * 255).astype(np.uint8), "VEC4", 5121, normalized=True, target=34962)
            idx = read(p["indices"]).astype(np.uint32)
            small = int(idx.max()) < 65535
            p["indices"] = write(idx.astype(np.uint16 if small else np.uint32), "SCALAR", 5123 if small else 5125, target=34963)
            p["attributes"] = new
    gj["accessors"], gj["bufferViews"] = new_acc, new_views
    while len(out) % 4:
        out.append(0)
    gj["buffers"] = [dict(byteLength=len(out))]
    gj["extensionsUsed"] = sorted(set(gj.get("extensionsUsed", [])) | {"KHR_mesh_quantization"})
    gj["extensionsRequired"] = sorted(set(gj.get("extensionsRequired", [])) | {"KHR_mesh_quantization"})
    js = json.dumps(gj, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(out), 0x004E4942) + bytes(out))


def report(path: Path):
    data = path.read_bytes()
    clen, _ = struct.unpack_from("<II", data, 12)
    gj = json.loads(data[20:20 + clen].decode("utf-8"))
    acc = gj["accessors"]
    for node in gj["nodes"]:
        if "mesh" not in node:
            continue
        mesh = gj["meshes"][node["mesh"]]
        tris = verts = 0
        lo, hi = [1e9] * 3, [-1e9] * 3
        mats = []
        for p in mesh["primitives"]:
            a = acc[p["attributes"]["POSITION"]]
            verts += a["count"]
            tris += acc[p["indices"]]["count"] // 3
            lo = [min(l, v) for l, v in zip(lo, a["min"])]
            hi = [max(h, v) for h, v in zip(hi, a["max"])]
            mats.append(gj["materials"][p["material"]]["name"])
        print(f"[glb] node {node['name']:<7} tris={tris:<5} verts={verts:<5} materials={mats} "
              f"min={[round(v, 2) for v in lo]} max={[round(v, 2) for v in hi]} "
              f"ao={'COLOR_0' in mesh['primitives'][0]['attributes']}")
    assert not gj.get("images") and not gj.get("textures"), "textures are not allowed"
    assert gj.get("extensionsRequired", []) in ([], ["KHR_mesh_quantization"]), "no required extensions but quantization"
    print(f"[glb] {path}  {len(data)} bytes ({len(data) / 1024:.1f} KiB), budget {GLB_BUDGET}")
    assert len(data) <= GLB_BUDGET, "hall.glb is over budget"


def preview(objs, out: Path):
    """Small Cycles previews (640 px, 32 samples, 2 threads) for judging silhouettes."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 32
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 640, 640
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.05, 0.05, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(42), 0, math.radians(-30))
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    views = {"pod": ((7.5, -9.5, 4.5), (0, 0, 1.2)), "podfar": ((7.5, -9.5, 4.5), (0, 0, 1.2)), "rackfront": ((3.4, -4.6, 1.5), (1.8, -3.3, 1.2)), "bollard": ((1.5, -1.5, 1.2), (0, 0, 0.45)),
             "ladder": ((3.0, -3.5, 2.4), (0, 0, 1.1)), "gantry": ((22, -50, 9), (6, 0, 12.5)), "gantryladder": ((-6.5, -6, 3.0), (-11.6, 0, 2.6)), "foot": ((8.4, -4.2, 1.6), (12.4, 0, 1.2))}
    out.mkdir(parents=True, exist_ok=True)
    for ob, view in [(o, o.name) for o in objs] + [(o, "foot") for o in objs if o.name == "gantry"]:
        for other in objs:
            other.hide_render = other is not ob
        pos, look = views[view]
        cam.location = pos
        cam.rotation_euler = (Vector(look) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out / f"hall-{view}.png")
        bpy.ops.render.render(write_still=True)
        print("[preview]", sc.render.filepath)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="DIR", help="also render small Cycles previews into DIR")
    ap.add_argument("--bake", action="store_true", help="also bake the floor map into public/models/hall/ (Cycles, a few minutes)")
    ap.add_argument("--tiles", action="store_true", help="also write the floor's tile set (normal and mask) into public/models/hall/")
    ap.add_argument("--samples", type=int, default=64)
    args = ap.parse_args(argv)
    reset_scene()
    materials = make_materials()
    layout = make_layout()
    LAYOUT_PATH.write_text(json.dumps(layout, indent=1) + "\n")
    gantry = build_gantry(materials)
    objs = [build_gantry_ladder(materials), build_pod(materials), build_pod(materials, far=True), build_rackfront(materials), build_bollard(materials), build_ladder(materials), gantry]
    export_glb(objs + [layout_node(layout)], GLB_PATH)
    quantise(GLB_PATH)
    report(GLB_PATH)
    if args.preview:
        preview(objs, Path(args.preview))
    if args.tiles:
        normal, mask = make_tiles()
        # save_webp() expects row 0 at the bottom.
        save_webp(TEX_DIR / "tile-n.webp", normal[::-1], quality=88)
        save_webp(TEX_DIR / "tile-m.webp", mask[::-1], quality=80)
        low = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 3).mean(axis=(1, 3))
        save_webp(TEX_DIR / "tile-n-low.webp", low(normal)[::-1], quality=86)
        save_webp(TEX_DIR / "tile-m-low.webp", low(mask)[::-1], quality=78)
    if args.bake:
        import numpy as np
        ao, spill = bake_floor(layout, gantry, samples=args.samples)
        ao = blur(ao, 0.8)
        # The spill is stored as its square root (more steps in the dim end), 1.0 = SPILL_MAX.
        spill = np.sqrt(np.clip(blur(spill, 0.8) / SPILL_MAX, 0, 1))
        rgb = np.stack([ao, spill, np.zeros_like(ao)], axis=-1)
        save_webp(TEX_DIR / "floor.webp", rgb)
        save_webp(TEX_DIR / "floor-low.webp", rgb[::2, ::2], quality=80)


if __name__ == "__main__":
    main(sys.argv[1:])
