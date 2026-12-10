#!/usr/bin/env python3
"""
The hero's operator console: the terminal a backend engineer watches production on, built as a
sibling of the bench instrument (blender/build_instrument.py) at world scale (metres).

    base     petrol anodised plinth under the display (foot line, rounded edge) with a ribbed
             anti-slip mat let into it; four satin-brass lanes run in grooves across the mat from
             the keyboard deck to the display's pedestal
    deck     low wedge-shaped keyboard tray docked into the plinth's front: sculpted keycaps with
             their legends on switch housings in a milled well with a gasket line (porcelain
             letters, teal modifiers, one brass Enter), a control column on the right (knurled
             jog dial, two round keys), CONSOLE engraved on the front edge
    keys     every fixed keycap, one mesh; key_0..key_6 (six letters and the space bar) and
             key_enter are separate nodes so the site can dip them (travel along their local +Y)
    yoke     brushed-silver cross beam on a turned pedestal, two arms, a knurled tension knob and
             a socket bolt on the trunnions; the cable from the head's rear, clipped down the left
             arm into a gland
    head     the display housing, tilted back 12 degrees on the yoke: parting line, porcelain
             bezel in a shadow gap, rack handles, cooling slots (chin, top, rear louvres),
             countersunk screws in finishing washers, a plate with the page's prompt, lamp bezel,
             toggle
      screen   one quad, material `screen`, UV 0..1 over exactly the visible display
      glass    the cover glass in front of it, material `glass` (the site draws it as reflections)
      lamp     the status lamp's lens, material `lamp`

Everything is generated from an empty scene with bpy + bmesh; the builders, the UV layout, the
mask bake and the GLB compression are the instrument's (blender/build_instrument.py). Lettering
only says what is true: a keyboard's own legends, the word the page uses for this object, the
page's prompt. Blender frame: Z up, the screen faces -Y, so in glTF the console stands on y = 0,
faces +Z and its footprint is centred on the origin.

Usage (from the repo root):
    .blender-venv/bin/python blender/build_terminal.py                    # model, UVs, mask bake (2048, 32 spp)
    .blender-venv/bin/python blender/build_terminal.py --bake-size 1024 --bake-spp 8    # quick look
    .blender-venv/bin/python blender/build_terminal.py --no-bake          # model only (same UV layout)
    .blender-venv/bin/python blender/build_terminal.py --preview DIR      # quick Cycles views in DIR (no export)
    .blender-venv/bin/python blender/build_terminal.py --poster           # public/models/poster-terminal.webp (no export)

Outputs: public/models/terminal.glb (meshopt-compressed), public/models/terminal/mask-2k.webp, mask-1k.webp.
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

MODELS = ROOT / "public" / "models"
GLB_PATH = MODELS / "terminal.glb"
MASK_DIR = MODELS / "terminal"          # the baked mask lives beside the model
POSTER_PATH = MODELS / "poster-terminal.webp"
GLB_BUDGET = 480_000                    # bytes, meshopt-compressed
TOTAL_BUDGET = 700_000                  # GLB + 2k mask (the detail tile is the instrument's, shared)
POSTER_BUDGET = 220_000
POSTER_QUALITY = 86
SCALE = 10.0                            # model units per real metre: a 650 mm desk unit, 6.5 m in the hall

# The site re-surfaces these by name (src/world/objects/surface.ts): the part before "_" is the
# finish; "_turned..." asks for lathe marks round the axis in the material's `turn` extra.
MATERIALS = {
    "petrol":    dict(hex="#102B2C", metallic=0.35, roughness=0.38),
    "porcelain": dict(hex="#EDF1E8", metallic=0.0, roughness=0.30),
    "teal":      dict(hex="#2F5856", metallic=0.30, roughness=0.40),
    "silver":    dict(hex="#BFC9C2", metallic=1.0, roughness=0.30),
    "brass":     dict(hex="#C8AD71", metallic=1.0, roughness=0.42),
    "ink":       dict(hex="#16292A", metallic=0.0, roughness=0.55),     # print on light parts, dark recesses
    "mark":      dict(hex="#B9C4BE", metallic=0.2, roughness=0.60),     # print on dark parts
    "rubber":    dict(hex="#101A1A", metallic=0.0, roughness=0.85),     # cable, switch housings, gasket
    "rubber_ribbed": dict(hex="#13201F", metallic=0.0, roughness=0.80), # the plinth's anti-slip mat
    "glass":     dict(hex="#FFFFFF", metallic=0.0, roughness=0.03, alpha=0.12),   # cover glass over the display
    # The site replaces both: the display is a canvas texture, the lamp breathes in brass.
    "screen":    dict(hex="#0A1D1E", metallic=0.0, roughness=0.25, emission="#16393A", emission_strength=0.5),
    "lamp":      dict(hex="#1B2E2E", metallic=0.0, roughness=0.26, emission="#C8AD71", emission_strength=1.0),
}

# ============================================================================ dimensions (m)
BASE_W, BASE_D, BASE_R, BASE_H = 6.5, 3.25, 0.42, 0.16
BASE_YC = 2.25 - BASE_D / 2             # the plinth carries the display; the deck docks into its front
RIM = 0.15                              # petrol rim round the inlaid mat
BED_Z = BASE_H - 0.012                  # the mat sits a hair below the rim
MAT_T = 0.02                            # mat thickness (its pocket's depth below BED_Z)

TILT = math.radians(12.0)               # the head leans back on its trunnions
SCREEN_W, SCREEN_H = 4.60, 2.99         # visible display (40 x 14 character cells)
LIP, LIP_D = 0.045, 0.06                # the bezel's sloped inner lip: width, depth
BAND = 0.105                            # flat porcelain band round the lip
BZ_W, BZ_H, BZ_R = SCREEN_W + 2 * (LIP + BAND), SCREEN_H + 2 * (LIP + BAND), 0.10
GAP = 0.014                             # shadow gap between bezel and housing
POCKET = 0.10
PROUD = 0.012                           # bezel face stands this far out of the housing face
SIDE, TOP, CHIN = 0.28, 0.24, 0.50      # petrol margins round the bezel
HEAD_W, HEAD_H, HEAD_D, HEAD_R = BZ_W + 2 * SIDE, BZ_H + TOP + CHIN, 0.70, 0.18
HUMP = 0.42                             # rear housing depth
YF = -HEAD_D / 2                        # housing front face, head frame (origin = trunnion axis)
BZ_ZC = -HEAD_H / 2 + CHIN + BZ_H / 2   # bezel / display centre height in the head frame
CHIN_ZC = -HEAD_H / 2 + CHIN / 2 - 0.01
LAMP_R = 0.082

ARM_GAP, ARM_T = 0.07, 0.18
ARM_X = HEAD_W / 2 + ARM_GAP            # inner face of an arm
BEAM_Z0, BEAM_Z1 = 0.36, 0.54
PIV_Y = 1.10
PIV_Z = BEAM_Z1 + 0.10 + HEAD_H / 2 * math.cos(TILT) + HEAD_D / 2 * math.sin(TILT)
PED_R = 0.62

U = 0.23                                # key pitch
DECK_W, DECK_D, DECK_R = 4.80, 1.45, 0.14
DECK_Y0 = -2.25
DECK_YC = DECK_Y0 + DECK_D / 2
DECK_HF, DECK_RISE = 0.11, 0.21         # front height, extra height at the rear
DECK_A = math.atan2(DECK_RISE, DECK_D)
WELL_W, WELL_D, WELL_DEPTH = 15 * U + 0.05, 5 * U + 0.05, 0.04
WELL_X = -DECK_W / 2 + 0.17 + WELL_W / 2
WELL_Y = DECK_YC + 0.025
KEY_H = 0.10
KEY_LIFT = 0.012                        # caps stand this far off the plate, on their switch housings
PANEL_X = (WELL_X + WELL_W / 2 + DECK_W / 2) / 2     # centre of the control column
PRINT = 0.0012                          # how far a printed mark floats off its face

# Key rows, rear to front, in units. Real stagger comes from the 1.5 / 1.75 / 2.25 u lead keys.
ROWS = (
    [1.0] * 13 + [2.0],
    [1.5] + [1.0] * 12 + [1.5],
    [1.75] + [1.0] * 11 + [2.25],
    [2.25] + [1.0] * 10 + [2.75],
    [1.25, 1.25, 1.25, 6.25, 1.25, 1.25, 1.25, 1.25],
)
# What each key is, on the standard layout those rows are (nothing invented: a keyboard's own legends).
LEGENDS = (
    list("`1234567890-=") + ["bksp"],
    ["tab"] + list("QWERTYUIOP[]") + ["\\"],
    ["caps"] + list("ASDFGHJKL;'") + ["enter"],
    ["shift"] + list("ZXCVBNM,./") + ["shift"],
    ["ctrl", "fn", "alt", "", "alt", "fn", "menu", "ctrl"],
)
ENTER = (2, 12)
SPACE = (4, 3)
DIP_KEYS = ((1, 3), (1, 8), (2, 2), (2, 6), (2, 9), (3, 5), SPACE)     # key_0 .. key_6
HOMING = ((2, 4), (2, 7))               # F and J carry a bar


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
        if "alpha" in s:
            bsdf.inputs["Alpha"].default_value = s["alpha"]
            m.surface_render_method = "BLENDED"
        if "emission" in s:
            bsdf.inputs["Emission Color"].default_value = (*B.hex_lin(s["emission"]), 1.0)
            bsdf.inputs["Emission Strength"].default_value = s["emission_strength"]
        m.use_backface_culling = True
        m.diffuse_color = (*col, s.get("alpha", 1.0))
        mats[name] = m
    return mats


def move(ob, m):
    ob.data.transform(m)
    return ob


def rounded(t0, t1, r0, r1, grooves=(), n=3):
    """Wall profile [(t, inset)] from a face at t0 to a face at t1, both edges rounded (radii r0,
    r1), with V grooves [(t_centre, width, depth)] along the way (parting lines)."""
    s = 1.0 if t1 > t0 else -1.0
    out = [(t0 + s * (r0 - r0 * math.sin(math.radians(a))), r0 * (1.0 - math.cos(math.radians(a))))
           for a in [90.0 - 90.0 * k / n for k in range(n + 1)]] if r0 > 0 else [(t0, 0.0)]
    for tc, w, dpt in sorted(grooves, key=lambda g: s * g[0]):
        out += [(tc - s * w / 2, 0.0), (tc - s * w * 0.12, dpt), (tc + s * w * 0.12, dpt), (tc + s * w / 2, 0.0)]
    out += [(t1 - s * (r1 - r1 * math.sin(math.radians(a))), r1 * (1.0 - math.cos(math.radians(a))))
            for a in [90.0 * k / n for k in range(n + 1)]] if r1 > 0 else [(t1, 0.0)]
    return out


def offset_poly(pts, d):
    """A convex-ish closed outline moved inward by d (mitred)."""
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


def tube(name, path, r, seg, mat):
    """A round cable swept along a polyline (parallel-transported frames), ends open."""
    P = [Vector(p) for p in path]
    T = [(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized() for i in range(len(P))]
    n = T[0].orthogonal().normalized()
    rings = []
    for i, (p, t) in enumerate(zip(P, T)):
        if i:
            n = (n - t * n.dot(t)).normalized()
        b = t.cross(n)
        rings.append([p + (n * math.cos(2 * math.pi * k / seg) + b * math.sin(2 * math.pi * k / seg)) * r
                      for k in range(seg)])
    bm = bmesh.new()
    uvl, flag = B._uv(bm)
    vr = [[bm.verts.new(q) for q in ring] for ring in rings]
    run = 0.0
    for i in range(len(vr) - 1):
        step = (P[i + 1] - P[i]).length
        for k in range(seg):
            j = (k + 1) % seg
            f = bm.faces.new((vr[i][k], vr[i][j], vr[i + 1][j], vr[i + 1][k]))
            w = 2 * math.pi * r / seg
            for l, uv in zip(f.loops, ((k * w, run), ((k + 1) * w, run), ((k + 1) * w, run + step), (k * w, run + step))):
                l[uvl].uv = uv
            f[flag] = 1
        run += step
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    ob = B.bm_to_obj(name, bm, mat)
    ob.data.shade_smooth()
    return ob


def smooth_path(pts, rounds=2):
    """Chaikin corner cutting: a few control points become a cable's lazy curve."""
    P = [Vector(p) for p in pts]
    for _ in range(rounds):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [a * 0.75 + b * 0.25, a * 0.25 + b * 0.75]
        Q.append(P[-1])
        P = Q
    return P


def screw(M, r, proud=0.0):
    """A countersunk brass screw in a silver finishing washer, modelled pointing up at the origin."""
    F = B.fasteners(LOD, M)
    k = r / 0.0015
    head = B.stamp(F["csk"], (0.0, 0.0, r * 0.62 + proud), Matrix.Scale(k, 4))
    for i in range(len(head.data.materials)):
        head.data.materials[i] = M["brass"]
    washer = B.lathe("washer", [(r * 1.75, -0.002), (r * 1.75, r * 0.14), (r * 1.15, r * 0.6), (r * 1.02, r * 0.6),
                                (r * 1.02, r * 0.2)], 14, M["silver"], cap0=False, cap1=False)
    return B.join(B.crisp(washer, 40.0), [head])


FACE_FRONT = Matrix.Rotation(math.pi / 2, 4, "X")       # +Z -> -Y (the head's front)
LOD = B.LOD(False)


def face_x(sign):
    return Matrix.Rotation(sign * math.pi / 2, 4, "Y")  # +Z -> +/-X


def deck_z(y):
    """How far the deck's top has risen at depth y (the wedge)."""
    return DECK_RISE * (y - DECK_Y0) / DECK_D


def wedge(ob):
    """Shear a part built on the flat deck onto the wedge: tops rise to the rear, the seat stays."""
    for v in ob.data.vertices:
        if v.co.z > 1e-5:
            v.co.z += deck_z(v.co.y)
    return ob


def deck_frame(x, v, lift=0.0, well=False):
    """Deck-top (or well-floor) frame at flat coordinates: x across, v up the slope from the
    well's centre line, `lift` along the surface normal."""
    h = DECK_HF - (WELL_DEPTH if well else 0.0)
    zc = h + DECK_RISE * (WELL_Y - DECK_Y0) / DECK_D
    rot = Matrix.Rotation(DECK_A, 4, "X")
    return Matrix.Translation((x, WELL_Y, zc)) @ rot @ Matrix.Translation((0.0, v, lift))


# ============================================================================ parts
def build_base(M):
    """Plinth: petrol plate with a foot line and a rounded edge, a ribbed anti-slip mat let into
    it, four brass lanes in grooves from under the deck to the pedestal."""
    seg = 8
    iw, idp, ir = BASE_W - 2 * RIM, BASE_D - 2 * RIM, BASE_R - RIM
    floor = BED_Z - MAT_T
    rings = [(z, B.rrect(BASE_W - 2 * i, BASE_D - 2 * i, BASE_R - i, seg, 0.0, BASE_YC))
             for z, i in [(0.0, 0.006), (0.01, 0.0), (0.030, 0.0), (0.0365, 0.005), (0.0385, 0.005), (0.045, 0.0)]
             + rounded(0.05, BASE_H, 0.0, 0.035)[1:]
             + [(BASE_H, RIM - 0.006), (BASE_H - 0.006, RIM), (floor, RIM)]]
    ob = B.loft("base", rings, "Z", mat=M["petrol"], cap0=False, seam=2 * (seg + 1))
    B.crisp(ob, 40.0)
    parts = []
    # the mat: its own part with a shadow gap all round, lane grooves cut through it
    g, c = 0.012, 0.004
    mat_ = B.loft("mat", [(z, B.rrect(iw - 2 * (g + i), idp - 2 * (g + i), ir - g - i, seg, 0.0, BASE_YC))
                          for z, i in ((floor, 0.0), (BED_Z - c, 0.0), (BED_Z, c))], "Z", mat=M["rubber_ribbed"],
                  seam=2 * (seg + 1))
    y0, y1 = DECK_Y0 + DECK_D - 0.03, PIV_Y - PED_R + 0.05
    lanes = []
    for i in range(4):
        xe = -0.165 + 0.11 * i
        xs = xe + 0.46
        lanes.append([(xs, y0), (xs, y0 + 0.36), (xe, y0 + 0.82), (xe, y1)])
    B.cut(mat_, [B.flared("groove", lambda o, p=p: B.strip_outline(p, 0.072 + 2 * o, "flat", "flat", 2), BED_Z, floor - 0.01,
                          0.004, "Z", M["petrol"], over=0.004) for p in lanes])
    parts.append(B.crisp(mat_, 40.0))
    for p in lanes:                         # the brass stands a little proud of the mat
        parts.append(B.inlay_strip("lane", p, 0.046, floor, BED_Z + 0.008, 0.005, "Z", M["brass"], "flat", "flat", 2))
    ob = B.join(ob, parts)
    B.tidy_materials(ob)
    return B.weighted(ob)


def build_deck(M):
    """Keyboard deck: a wedge with a rounded edge, the key well (its floor is the switch plate), a
    gasket line round the well, the control column, corner screws and an engraved front edge."""
    seg = 6
    c = 0.004
    rings = [(z, B.rrect(DECK_W - 2 * i, DECK_D - 2 * i, DECK_R - i, seg, 0.0, DECK_YC))
             for z, i in [(0.0, 0.005), (0.008, 0.0)] + rounded(0.012, DECK_HF, 0.0, 0.04)[1:]]
    rings += [(DECK_HF, B.rrect(WELL_W + 2 * c, WELL_D + 2 * c, 0.045 + c, seg, WELL_X, WELL_Y)),
              (DECK_HF - c, B.rrect(WELL_W, WELL_D, 0.045, seg, WELL_X, WELL_Y)),
              (DECK_HF - WELL_DEPTH, B.rrect(WELL_W, WELL_D, 0.045, seg, WELL_X, WELL_Y))]
    ob = B.loft("deck", rings, "Z", mat=M["petrol"], cap0=False, seam=2 * (seg + 1))
    wedge(B.crisp(ob, 40.0))
    parts = []
    # gasket: a dark rubber bead round the well
    go, gi = 0.030, 0.010
    gz = DECK_HF
    gasket = B.loft("gasket", [(gz - 0.004, B.rrect(WELL_W + 2 * go, WELL_D + 2 * go, 0.045 + go, seg, WELL_X, WELL_Y)),
                               (gz + 0.0035, B.rrect(WELL_W + 2 * go - 0.006, WELL_D + 2 * go - 0.006, 0.042 + go, seg, WELL_X, WELL_Y)),
                               (gz + 0.0035, B.rrect(WELL_W + 2 * gi + 0.006, WELL_D + 2 * gi + 0.006, 0.048 + gi, seg, WELL_X, WELL_Y)),
                               (gz - 0.004, B.rrect(WELL_W + 2 * gi, WELL_D + 2 * gi, 0.045 + gi, seg, WELL_X, WELL_Y))],
                    "Z", mat=M["rubber"], closed=True)
    parts.append(wedge(B.crisp(gasket, 40.0)))

    # Control column: a jog dial (a graduated porcelain scale in a brass rim, round a knurled
    # silver wheel with a porcelain face and an index mark) and two round keys in silver collars.
    dial = deck_frame(PANEL_X, 0.17)
    rim = B.lathe("rim", [(0.432, -0.004), (0.432, 0.014), (0.422, 0.024), (0.408, 0.024), (0.404, 0.012)], 40,
                  M["brass"], cap0=False, cap1=False)
    scale = B.flat_ring("scale", 0.0, 0.0, 0.29, 0.406, 40, 0.012, M["porcelain"])
    grip = B.knurl_band("grip", 0.290, 0.012, 44, 0.012, 0.104, 0.270, M["silver"], 0.0, 0.0)
    crown = B.lathe("crown", [(0.270, 0.104), (0.262, 0.120), (0.236, 0.120), (0.224, 0.109)], 44, M["silver"],
                    cap0=False, cap1=False)
    face = B.lathe("face", [(0.228, 0.109), (0.0, 0.109)], 40, M["porcelain"], cap0=False)
    mark = B.quad("mark", [(-0.012, 0.08, 0.1102), (0.012, 0.08, 0.1102), (0.012, 0.205, 0.1102), (-0.012, 0.205, 0.1102)],
                  M["ink"])
    for p in (rim, face, crown):
        parts.append(move(B.crisp(p, 40.0), dial))
    parts += [move(scale, dial), move(grip, dial), move(mark, dial)]
    for i in range(21):                     # graduations over 300 degrees, every fifth one long
        a = math.radians(240.0 - 15.0 * i)
        major = i % 5 == 0
        u, w = Vector((math.cos(a), math.sin(a))), (0.013 if major else 0.008)
        n = Vector((-u.y, u.x)) * (w / 2)
        r0, r1 = (0.318 if major else 0.345), 0.39
        tick = B.flat_poly("tick", [tuple(u * r0 - n), tuple(u * r1 - n), tuple(u * r1 + n), tuple(u * r0 + n)],
                           0.0135, M["ink"])
        parts.append(move(tick, dial))
    for i, x in enumerate((-0.16, 0.16)):
        btn = deck_frame(PANEL_X + x, -0.47)
        collar = B.lathe("collar", [(0.112, -0.004), (0.112, 0.015), (0.104, 0.023), (0.083, 0.023)], 20, M["silver"],
                         cap0=False, cap1=False)
        cap = B.lathe("cap", [(0.081, 0.0), (0.081, 0.042), (0.07, 0.053), (0.0, 0.053)], 20,
                      M["porcelain"] if i == 0 else M["teal"], cap0=False)
        parts += [move(B.crisp(collar, 40.0), btn), move(B.crisp(cap, 40.0), btn)]
        if i == 0:                          # the key the page names: "press / for a shell"
            parts.append(move(B.text("/", 0.07, M["ink"], LOD, (0.0, 0.0, 0.053 + PRINT), "top", "center", vcenter=True), btn))
    # Countersunk screws in the rim's corners.
    hx, hv = DECK_W / 2 - 0.085, DECK_D / 2 - 0.075
    for sx in (-1, 1):
        for sv in (-1, 1):
            parts.append(move(screw(M, 0.030), deck_frame(sx * hx, sv * hv + (DECK_YC - WELL_Y) / math.cos(DECK_A))))
    # Engraved on the front edge: what the page calls it.
    parts.append(B.text("CONSOLE", 0.042, M["mark"], LOD, (-DECK_W / 2 + 0.22, DECK_Y0 - PRINT, 0.034), "front"))
    ob = B.join(ob, parts)
    B.tidy_materials(ob)
    return B.weighted(ob)


def keycap(name, w, d, mat, M, legend="", homing=False):
    """A sculpted cap: flared skirt, drafted sides, a rounded top edge and a shallow dish, standing
    on its dark switch housing. Local frame: z = 0 on the switch plate, top at KEY_LIFT + KEY_H."""
    z0 = KEY_LIFT
    prof = [(z0, 0.0, 0.014), (z0 + 0.008, 0.004, 0.016), (z0 + KEY_H - 0.020, 0.020, 0.022),
            (z0 + KEY_H - 0.008, 0.0245, 0.022), (z0 + KEY_H - 0.002, 0.0305, 0.020), (z0 + KEY_H, 0.037, 0.018),
            (z0 + KEY_H - 0.0025, 0.052, 0.014), (z0 + KEY_H - 0.0045, 0.072, 0.010)]
    hw = min(w, d) / 2
    rings = [(z, B.rrect(max(w - 2 * i, 0.02), max(d - 2 * i, 0.02), min(r, hw - i - 0.002), 3)) for z, i, r in prof
             if i < hw - 0.012]
    ob = B.loft(name, rings, "Z", mat=mat, cap0=False)
    B.crisp(ob, 40.0)
    top = rings[-1][0]
    parts = [B.loft("switch", [(0.0, B.rrect(w - 0.07, d - 0.07, 0.008, 1)), (z0 + 0.004, B.rrect(w - 0.07, d - 0.07, 0.008, 1))],
                    "Z", mat=M["rubber"], cap0=False, cap1=False)]
    ink = M["ink"] if mat is M["porcelain"] or mat is M["brass"] else M["mark"]
    if legend:
        cap = 0.046 if len(legend) == 1 else 0.026
        parts.append(B.text(legend, cap, ink, LOD, (0.0, 0.006 if homing else 0.0, top + PRINT), "top", "center", track=1.0,
                            vcenter=True))
    if homing:
        parts.append(B.loft("bar", [(top - 0.001, B.rrect(0.07, 0.012, 0.005, 2, 0.0, -0.043)),
                                    (top + 0.004, B.rrect(0.066, 0.008, 0.003, 2, 0.0, -0.043))], "Z", mat=mat, cap0=False))
    ob = B.join(ob, parts)
    ob.name = name
    return ob


def build_keys(M):
    import random
    rnd = random.Random(404)                # the field stops looking stamped: a hair of height and tilt per key
    fixed, dips = [], {}
    for r, row in enumerate(ROWS):
        x = -7.5 * U
        for i, units in enumerate(row):
            w = units * U
            cx, v = x + w / 2, (2 - r) * U
            x += w
            alpha = units == 1.0 and r < 4 or (r, i) == SPACE
            mat = M["brass"] if (r, i) == ENTER else M["porcelain"] if alpha else M["teal"]
            ob = keycap("key", w - 0.028, U - 0.028, mat, M, LEGENDS[r][i], (r, i) in HOMING)
            frame = deck_frame(WELL_X + cx, v, well=True)
            if (r, i) == ENTER or (r, i) in DIP_KEYS:
                name = "key_enter" if (r, i) == ENTER else f"key_{DIP_KEYS.index((r, i))}"
                B.tidy_materials(ob)
                B.weighted(ob)
                ob.name, ob.data.name = name, name + "_geo"
                ob.matrix_world = frame
                dips[name] = ob
            else:
                jitter = (Matrix.Translation((0.0, 0.0, rnd.uniform(-0.001, 0.001)))
                          @ Matrix.Rotation(math.radians(rnd.uniform(-0.5, 0.5)), 4, "X")
                          @ Matrix.Rotation(math.radians(rnd.uniform(-0.5, 0.5)), 4, "Y"))
                fixed.append(move(ob, frame @ jitter))
    keys = B.join(fixed[0], fixed[1:])
    keys.name, keys.data.name = "keys", "keys_geo"
    B.tidy_materials(keys)
    B.weighted(keys)
    return keys, dips


def build_yoke(M):
    """Brushed cross beam on a turned pedestal, two arms to the trunnions; a knurled tension knob on
    the right trunnion, a socket bolt on the left."""
    F = B.fasteners(LOD, M)
    parts = []
    z1, z2 = BED_Z + 0.075, BED_Z + 0.13
    c = (0.0, PIV_Y, 0.0)
    foot = B.lathe("foot", [(PED_R, BED_Z - 0.002), (PED_R, z1 - 0.02), (PED_R - 0.02, z1), (0.48, z1)], 40,
                   M["petrol"], center=c, cap0=False, cap1=False)
    collar = B.lathe("collar", [(0.50, z1 - 0.002), (0.50, z2 - 0.012), (0.488, z2), (0.40, z2)], 40, M["brass"],
                     center=c, cap0=False, cap1=False)
    column = B.lathe("column", [(0.42, z2 - 0.002), (0.42, BEAM_Z0 + 0.002)], 40, M["silver"], center=c,
                     cap0=False, cap1=False)
    parts += [B.crisp(foot, 40.0), B.crisp(collar, 40.0), B.crisp(column, 40.0)]

    bw, bd, br = 2 * ARM_X + 0.02, 0.50, 0.05
    beam = B.ring_slab("beam", bw, bd, br, rounded(BEAM_Z0, BEAM_Z1, 0.022, 0.022, n=2), 4, M["silver"], cy=PIV_Y)
    parts.append(B.crisp(beam, 40.0))

    # Arms: a machined profile that tapers from the beam to a round eye at the trunnion.
    b, rr, rc, zb, zt = 0.29, 0.27, 0.06, 0.30, 1.05
    dist = math.hypot(b, zt - PIV_Z)
    a_r = math.degrees(math.atan2(zt - PIV_Z, b) + math.acos(rr / dist))
    prof = (B.arc_pts((-b + rc, zb + rc), rc, 180.0, 270.0, 3) + B.arc_pts((b - rc, zb + rc), rc, 270.0, 360.0, 3) +
            [(b, zt)] + B.arc_pts((0.0, PIV_Z), rr, a_r, 180.0 - a_r, 18) + [(-b, zt)])
    prof = [(y + PIV_Y, z) for (y, z) in prof]
    pc = (0.0, PIV_Y, PIV_Z)
    for s in (-1, 1):
        x0, x1 = s * ARM_X, s * (ARM_X + ARM_T)
        R = 0.05                            # round edges keep the lamp's glint small
        rings = [(t, offset_poly(prof, i)) for t, i in rounded(x0, x1, R, R, n=3)]
        arm = B.loft("arm", rings, "X", mat=M["silver"])
        parts.append(B.crisp(arm, 40.0))
        boss = B.lathe("boss", [(0.17, s * (HEAD_W / 2 - 0.01)), (0.17, x0 + s * 0.005)], 24, M["silver"], "X", pc,
                       cap0=False, cap1=False)
        washer = B.lathe("washer", [(0.225, x1 - s * 0.002), (0.225, x1 + s * 0.03), (0.21, x1 + s * 0.045),
                                    (0.14, x1 + s * 0.045)], 24, M["silver"], "X", pc, cap0=False, cap1=False)
        parts += [B.crisp(boss, 40.0), B.crisp(washer, 40.0)]
        at = Matrix.Translation((x1 + s * 0.043, PIV_Y, PIV_Z)) @ face_x(s)
        if s > 0:                           # tension knob: a knurled brass wheel on a silver neck
            neck = B.lathe("neck", [(0.11, -0.004), (0.11, 0.05)], 20, M["silver"], cap0=False, cap1=False)
            grip = B.knurl_band("knob", 0.20, 0.010, 36, 0.05, 0.15, 0.185, M["brass"], 0.0, 0.0)
            cap = B.lathe("knobcap", [(0.20, 0.05), (0.185, 0.045), (0.11, 0.045)], 36, M["brass"], cap0=False, cap1=False)
            top = B.lathe("knobtop", [(0.185, 0.15), (0.17, 0.158), (0.06, 0.158), (0.05, 0.150), (0.0, 0.150)], 36,
                          M["brass"], cap0=False)
            parts += [move(B.crisp(p, 40.0), at) for p in (neck, cap, top)] + [move(grip, at)]
        else:                               # socket-head bolt
            bolt = B.stamp(F["cap"], (0.0, 0.0, 0.0), Matrix.Scale(0.15 / 0.0033, 4))
            for i in range(len(bolt.data.materials)):
                bolt.data.materials[i] = M["brass"]
            parts.append(move(bolt, at @ Matrix.Translation((0.0, 0.0, -0.06))))
        for dy in (-0.15, 0.15):
            parts.append(move(screw(M, 0.034), Matrix.Translation((x1, PIV_Y + dy, (BEAM_Z0 + BEAM_Z1) / 2)) @ face_x(s)))

    # The cable: out of the head's rear, round to the left arm, down its outer face in two P-clips,
    # into the plinth through a gland.
    xo = -(ARM_X + ARM_T + 0.058)
    yb = PIV_Y + 0.10
    ctrl = [(-1.55, PIV_Y + 0.62, PIV_Z - 0.55), (-1.80, PIV_Y + 1.00, PIV_Z - 0.75), (-2.60, PIV_Y + 0.95, PIV_Z - 1.00),
            (xo - 0.06, PIV_Y + 0.50, PIV_Z - 1.25), (xo, yb, 1.22), (xo, yb, 0.90), (xo, yb, 0.50), (xo, yb, 0.30),
            (xo, yb, BED_Z - 0.01)]
    cable = tube("cable", smooth_path(ctrl), 0.05, 10, M["rubber"])
    parts.append(cable)
    for z in (1.00, 0.56):                  # P-clips: a band round the cable, a screw into the arm
        clip = B.lathe("clip", [(0.058, z - 0.045), (0.066, z - 0.035), (0.066, z + 0.035), (0.058, z + 0.045)], 14,
                       M["silver"], center=(xo, yb, 0.0), cap0=False, cap1=False)
        tab = B.ring_slab("tab", 0.07, 0.13, 0.012, [(-0.004, 0.0), (0.008, 0.0), (0.012, 0.004)], 2, M["silver"], cap0=False)
        parts += [B.crisp(clip, 40.0),
                  move(B.crisp(tab, 40.0), Matrix.Translation((-(ARM_X + ARM_T), yb + 0.115, z)) @ face_x(-1)),
                  move(screw(M, 0.018), Matrix.Translation((-(ARM_X + ARM_T) - 0.012, yb + 0.14, z)) @ face_x(-1))]
    gland = B.lathe("gland", [(0.105, BED_Z - 0.004), (0.105, BASE_H + 0.035), (0.075, BASE_H + 0.035),
                              (0.075, BASE_H + 0.085), (0.058, BASE_H + 0.10)], 6, M["silver"], center=(xo, yb, 0.0),
                    cap0=False, cap1=False)
    parts.append(B.crisp(gland, 25.0))
    ob = B.join(parts[0], parts[1:])
    ob.name, ob.data.name = "yoke", "yoke_geo"
    B.tidy_materials(ob)
    return B.weighted(ob)


def build_head(M):
    """Built in the head frame: origin on the trunnion axis, front face at y = YF."""
    W, H, D = HEAD_W, HEAD_H, HEAD_D
    yb = D / 2
    seg = 6
    # housing: rounded front and rear edges, a parting line where the front frame meets the shell
    body = B.ring_slab("head", W, H, HEAD_R, rounded(YF, yb, 0.045, 0.09, [(YF + 0.17, 0.016, 0.011)]), seg, M["petrol"],
                       axis="Y")
    cutters = [B.flared("pocket", lambda o: B.rrect(BZ_W + 2 * (GAP + o), BZ_H + 2 * (GAP + o), BZ_R + GAP + o, 5,
                                                    0.0, BZ_ZC), YF, YF + POCKET, 0.012, "Y", M["petrol"], over=0.02)]
    for i in range(9):                      # chin: a bank of milled cooling slots
        x = -W / 2 + 0.40 + 0.11 * i
        cutters.append(B.flared("slot", lambda o, x=x: B.vstadium(0.05 + 2 * o, 0.30 + 2 * o, 3, x, CHIN_ZC),
                                YF, YF + 0.09, 0.008, "Y", M["petrol"], over=0.01))
    for i in range(12):                     # top: exhaust slots, seen when the camera flies over
        x = (i - 5.5) * 0.16
        cutters.append(B.flared("vent", lambda o, x=x: B.vstadium(0.05 + 2 * o, 0.38 + 2 * o, 3, x, 0.02), H / 2, H / 2 - 0.10,
                                0.008, "Z", M["petrol"], over=0.01))
    B.cut(body, cutters)
    B.crisp(body, 40.0)
    parts = []

    hw, hh, hr = W - 1.1, H - 1.0, 0.3
    hump = B.ring_slab("hump", hw, hh, hr, [(yb - 0.02, 0.0)] + rounded(yb, yb + HUMP, 0.0, 0.14, n=4)[1:], seg, M["petrol"],
                       axis="Y")
    louvres = []
    for i in range(7):                      # rear: louvres across the hump
        z = (i - 3) * 0.20
        louvres.append(B.flared("louvre", lambda o, z=z: B.stadium(1.9 + 2 * o, 0.06 + 2 * o, 3, 0.0, z), yb + HUMP,
                                yb + HUMP - 0.09, 0.01, "Y", M["petrol"], over=0.012))
    B.cut(hump, louvres)
    parts.append(B.crisp(hump, 40.0))

    # Porcelain bezel: a flat band with rounded edges, then a lip sloping in to the glass.
    ybf = YF - PROUD
    r = 0.024
    lip_w, lip_h, lip_r = SCREEN_W + 2 * LIP, SCREEN_H + 2 * LIP, 0.03 + LIP
    rings = [(t, B.rrect(BZ_W - 2 * i, BZ_H - 2 * i, BZ_R - i, 5, 0.0, BZ_ZC))
             for t, i in [(YF + POCKET - 0.004, 0.0)] + rounded(YF + POCKET - 0.05, ybf, 0.0, r)[1:]]
    rings += [(ybf, B.rrect(lip_w + 0.012, lip_h + 0.012, lip_r + 0.006, 5, 0.0, BZ_ZC)),
              (ybf + 0.006, B.rrect(lip_w, lip_h, lip_r, 5, 0.0, BZ_ZC)),
              (ybf + LIP_D, B.rrect(SCREEN_W, SCREEN_H, 0.03, 5, 0.0, BZ_ZC))]
    bezel = B.loft("bezel", rings, "Y", mat=M["porcelain"], cap0=False, cap1=False, seam=12)
    parts.append(B.crisp(bezel, 40.0))

    # Countersunk screws in finishing washers at the housing's corners.
    for sx in (-1, 1):
        for z in (H / 2 - TOP / 2 - 0.005, -H / 2 + 0.15):
            parts.append(move(screw(M, 0.040), Matrix.Translation((sx * (W / 2 - SIDE / 2 - 0.005), YF, z)) @ FACE_FRONT))

    # Rack handles in the side margins: a brushed bar on two posts, brass ferrules.
    for sx in (-1, 1):
        hx, r = sx * (W / 2 - SIDE / 2 - 0.005), 0.042
        bar = B.lathe("bar", [(0.0, -0.93), (r - 0.012, -0.93), (r, -0.918), (r, 0.918), (r - 0.012, 0.93), (0.0, 0.93)],
                      14, M["silver"], "Z", (hx, YF - 0.21, BZ_ZC))
        parts.append(B.crisp(bar, 50.0))
        for sz in (-1, 1):
            c = (hx, 0.0, BZ_ZC + sz * 0.74)
            post = B.lathe("post", [(r * 0.8, YF - 0.012), (r * 0.8, YF - 0.20)], 12, M["silver"], "Y", c,
                           cap0=False, cap1=False)
            ferrule = B.lathe("ferrule", [(0.062, YF + 0.002), (0.062, YF - 0.014), (r * 0.8, YF - 0.03)], 14,
                              M["brass"], "Y", c, cap0=False, cap1=False)
            parts += [B.crisp(post, 50.0), B.crisp(ferrule, 40.0)]

    # Chin: the plate that says whose console this is (the page's own prompt), a status lamp in a
    # knurled brass bezel, a brass toggle in a hex collar.
    plate = B.ring_slab("plate", 1.16, 0.19, 0.022, [(YF + 0.002, 0.0), (YF - 0.006, 0.0), (YF - 0.010, 0.004)], 3,
                        M["silver"], cy=CHIN_ZC, axis="Y", cap0=False)
    parts.append(B.crisp(plate, 40.0))
    parts.append(B.text("madhur@prod", 0.062, M["ink"], LOD, (0.0, YF - 0.010 - PRINT, CHIN_ZC - 0.026), "front", "center"))
    for sx in (-1, 1):
        rivet = B.lathe("rivet", [(0.016, YF - 0.009), (0.013, YF - 0.016), (0.0, YF - 0.018)], 8, M["silver"], "Y",
                        (sx * 0.535, 0.0, CHIN_ZC), cap0=False)
        parts.append(B.crisp(rivet, 60.0))
    lx, tx = W / 2 - 0.92, W / 2 - 0.42
    lamp_bezel = B.lathe("lampbezel", [(LAMP_R, YF + 0.002), (LAMP_R, YF - 0.026), (LAMP_R + 0.01, YF - 0.036),
                                       (LAMP_R + 0.030, YF - 0.036)], 28, M["brass"], "Y", (lx, 0.0, CHIN_ZC),
                         cap0=False, cap1=False)
    parts.append(B.crisp(lamp_bezel, 40.0))
    knurl = B.knurl_band("lampknurl", LAMP_R + 0.050, 0.006, 30, -0.002, 0.036, LAMP_R + 0.030, M["brass"], 0.0, 0.0)
    parts.append(move(knurl, Matrix.Translation((lx, YF, CHIN_ZC)) @ FACE_FRONT))
    nut = B.lathe("nut", [(0.098, YF + 0.002), (0.098, YF - 0.032), (0.08, YF - 0.046), (0.0, YF - 0.046)], 6,
                  M["silver"], "Y", (tx, 0.0, CHIN_ZC), cap0=False)
    parts.append(B.crisp(nut, 25.0))
    lever = B.lathe("lever", [(0.026, 0.0), (0.026, -0.08), (0.044, -0.25), (0.04, -0.28), (0.0, -0.294)], 14,
                    M["brass"], "Y", cap0=False)
    move(B.crisp(lever, 50.0), Matrix.Translation((tx, YF - 0.04, CHIN_ZC)) @ Matrix.Rotation(math.radians(-32), 4, "X"))
    parts.append(lever)

    # A black border round the display, under the glass.
    ys = ybf + LIP_D + 0.002
    bo = B.rrect(SCREEN_W + 0.02, SCREEN_H + 0.02, 0.03, 3, 0.0, BZ_ZC)
    bi = B.rrect(SCREEN_W - 0.05, SCREEN_H - 0.05, 0.02, 3, 0.0, BZ_ZC)
    bm = bmesh.new()
    vo = [bm.verts.new((x, ys - 0.003, z)) for (x, z) in bo]
    vi = [bm.verts.new((x, ys - 0.003, z)) for (x, z) in bi]
    for i in range(len(vo)):
        j = (i + 1) % len(vo)
        f = bm.faces.new((vo[i], vo[j], vi[j], vi[i]))
        f.normal_update()
        if f.normal.y > 0:
            f.normal_flip()
    parts.append(B.bm_to_obj("border", bm, M["ink"]))

    head = B.join(body, parts)
    head.name, head.data.name = "head", "head_geo"
    B.tidy_materials(head)
    B.weighted(head)

    lamp = B.lathe("lamp", [(0.0, YF), (LAMP_R, YF), (LAMP_R, YF - 0.018), (LAMP_R * 0.88, YF - 0.035),
                            (LAMP_R * 0.64, YF - 0.048), (LAMP_R * 0.33, YF - 0.055), (0.0, YF - 0.056)], 16,
                   M["lamp"], "Y", (lx, 0.0, CHIN_ZC))
    B.crisp(lamp, 50.0)
    lamp.data.name = "lamp_geo"
    B.set_origin(lamp, (lx, YF, CHIN_ZC))

    # The display: one quad a hair behind the lip, UV (0,0) bottom left .. (1,1) top right as seen.
    z0, z1 = BZ_ZC - SCREEN_H / 2, BZ_ZC + SCREEN_H / 2
    bm = bmesh.new()
    f = bm.faces.new([bm.verts.new(p) for p in ((-SCREEN_W / 2, ys, z0), (SCREEN_W / 2, ys, z0),
                                                 (SCREEN_W / 2, ys, z1), (-SCREEN_W / 2, ys, z1))])
    uv = bm.loops.layers.uv.new("UVMap")
    for loop, st in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv].uv = st
    bm.normal_update()
    assert f.normal.y < -0.99, "screen must face the front"
    screen = B.bm_to_obj("screen", bm, M["screen"])

    # The cover glass: a sheet 2 mm (real) in front of the display, its own node (drawn as reflections).
    yg = ys - 0.02
    gw, gh = SCREEN_W + 0.035, SCREEN_H + 0.035
    glass = B.quad("glass", [(-gw / 2, yg, BZ_ZC - gh / 2), (gw / 2, yg, BZ_ZC - gh / 2), (gw / 2, yg, BZ_ZC + gh / 2),
                             (-gw / 2, yg, BZ_ZC + gh / 2)], M["glass"])
    glass.data.name = "glass_geo"

    head.location = (0.0, PIV_Y, PIV_Z)
    head.rotation_euler = (-TILT, 0.0, 0.0)
    for child in (screen, lamp, glass):
        child.parent = head
        child.matrix_parent_inverse = Matrix.Identity(4)
    return head, screen, lamp, glass


def build_scene():
    B.reset_scene()
    M = make_materials()
    t0 = time.time()
    base = build_base(M)
    deck = build_deck(M)
    keys, dips = build_keys(M)
    yoke = build_yoke(M)
    head, screen, lamp, glass = build_head(M)
    bpy.context.view_layer.update()
    objs = [base, deck, keys, *dips.values(), yoke, head, screen, lamp, glass]
    tris = {o.name: B.tri_count(o) for o in objs if not o.name.startswith("key_")}
    print(f"[build] {time.time() - t0:.1f}s  tris={tris}  total={sum(B.tri_count(o) for o in objs)}")
    return dict(objs=objs, head=head, screen=screen, lamp=lamp, glass=glass, M=M)


# ============================================================================ export
def export_glb(sd, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.INFO)           # the exporter logs every primitive
    for ob in bpy.context.scene.objects:
        ob.select_set(ob in sd["objs"])
    plain = Path(tempfile.mkdtemp(prefix="terminal-glb-")) / "plain.glb"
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
    lo, hi = B.world_bbox(sd["objs"])
    acc = gj["accessors"]
    tris = sum(acc[p["indices"]]["count"] // 3 for m in gj["meshes"] for p in m["primitives"])
    print(f"[export] {GLB_PATH}  {size} bytes ({size / 1024:.1f} KiB; {raw} before compression), budget {GLB_BUDGET}")
    print(f"[export] {tris} triangles, nodes ({len(names)}): {', '.join(names)}")
    print(f"[export] materials: {[m['name'] for m in gj['materials']]}  ext={gj.get('extensionsUsed', [])} "
          f"images={len(gj.get('images', []))}")
    print(f"[bbox] glTF min ({lo.x:.3f}, {lo.z:.3f}, {-hi.y:.3f})  max ({hi.x:.3f}, {hi.z:.3f}, {-lo.y:.3f})  "
          f"size {hi.x - lo.x:.3f} x {hi.z - lo.z:.3f} x {hi.y - lo.y:.3f}")
    sc = sd["screen"].matrix_world @ Vector((0.0, sd["screen"].data.vertices[0].co.y, BZ_ZC))
    print(f"[screen] centre glTF ({sc.x:.3f}, {sc.z:.3f}, {-sc.y:.3f})  {SCREEN_W} x {SCREEN_H} m, "
          f"tilted back {math.degrees(TILT):.0f} deg")
    need = ["base", "deck", "keys", "yoke", "head", "screen", "lamp", "glass", "key_enter"] + [f"key_{i}" for i in range(7)]
    missing = [n for n in need if n not in names]
    assert not missing, f"missing nodes {missing}"
    assert all("TEXCOORD_0" in p["attributes"] for m in gj["meshes"] for p in m["primitives"]), "every primitive carries UVs"
    assert not gj.get("images")
    assert tris <= 60_000, "over the triangle budget"


# ============================================================================ renders
def load_mono_font():
    B._text_mesh("0", LOD, 1.0)             # loads the site's mono face into the instrument's cache
    return B._CACHE.get("font")


def emission(name, hexcol, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    b.inputs["Emission Color"].default_value = (*B.hex_lin(hexcol), 1.0)
    b.inputs["Emission Strength"].default_value = strength
    return m


def dress_for_render(sd, prompt):
    """Render-only: a thin clear coat on the anodised and glazed parts, a softly lit display and,
    for the poster, the prompt with its block cursor set in the site's mono face."""
    M = sd["M"]
    for name, coat, rough in (("petrol", 0.4, 0.3), ("porcelain", 0.25, 0.4), ("teal", 0.3, 0.3)):
        b = M[name].node_tree.nodes.get("Principled BSDF")
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = rough
    b = M["screen"].node_tree.nodes.get("Principled BSDF")
    b.inputs["Emission Strength"].default_value = 0.55
    b = M["lamp"].node_tree.nodes.get("Principled BSDF")
    b.inputs["Emission Strength"].default_value = 2.3
    if not prompt:
        return
    # Same grid as src/world/objects/terminal.ts: 40 columns x 14 rows inside a 3.3 % / 3.9 % margin.
    cell_w, cell_h = SCREEN_W * (1 - 2 * 0.033) / 40, SCREEN_H * (1 - 2 * 0.039) / 14
    em = cell_w / 0.6
    x0 = -SCREEN_W / 2 + SCREEN_W * 0.033
    base_z = BZ_ZC + SCREEN_H / 2 - SCREEN_H * 0.039 - cell_h * 0.5 - em * 0.25
    y = sd["screen"].data.vertices[0].co.y - 0.004
    cu = bpy.data.curves.new("prompt", "FONT")
    font = load_mono_font()
    if font:
        cu.font = font
    text = bpy.data.objects.new("prompt", cu)
    bpy.context.scene.collection.objects.link(text)
    widths = []
    for n in (1, 21):                       # measure one advance, then size the face to the grid
        cu.body = "0" * n
        bpy.context.view_layer.update()
        widths.append(text.dimensions.x)
    cu.size = cell_w / ((widths[1] - widths[0]) / 20.0)
    cu.body = prompt
    text.data.materials.append(emission("prompt_ink", "#EDF1E8", 1.6))
    text.matrix_world = sd["head"].matrix_world @ Matrix.Translation((x0, y, base_z)) @ FACE_FRONT
    cx = x0 + cell_w * (len(prompt) + 1)
    bm = bmesh.new()
    bm.faces.new([bm.verts.new(p) for p in ((cx, y, base_z - em * 0.2), (cx + cell_w * 0.92, y, base_z - em * 0.2),
                                             (cx + cell_w * 0.92, y, base_z + em * 0.82), (cx, y, base_z + em * 0.82))])
    cursor = B.bm_to_obj("cursor", bm, emission("cursor_ink", "#EDF1E8", 1.6))
    cursor.matrix_world = sd["head"].matrix_world


def setup_studio(aim, catcher):
    """The live world's light (src/three-studio.ts) at the console's scale: the lamp upper left, a
    cool rim behind right, the authored petrol room for reflections."""
    import render_posters as R
    sc = bpy.context.scene
    key = R.area_light("key", aim + R.cam_dir(-30.0, 48.0) * 14.5, aim, 4.7, 4600.0, R.lin("#FFF2E3"), "DISK")
    # The rim casts no shadow: at 18 degrees it would lay one across the whole floor in front.
    rim = R.area_light("rim", aim + R.cam_dir(158.0, 18.0) * 22.0, aim, (1.3, 11.8), 2100.0, (0.72, 0.86, 0.95),
                       "RECTANGLE", shadow=False)
    R.setup_world(dict(
        ambient=dict(low=(0.0012, 0.0035, 0.0038), high=(0.0060, 0.0150, 0.0165)),
        reflect=dict(floor=("#0A1D1E", 0.5), horizon=("#16393A", 0.9), sky=("#102B2C", 0.7), line=1.4,
                     lobes=[(58.0, -12.0, 3.0, "#D9D2C2", 0.80), (-108.5, -8.0, 3.0, "#D2CCBE", 0.55),
                            (175.0, 50.0, 4.0, "#E6EEE8", 1.10)])))
    # The floor it stands on: dark petrol bounce, a contact shadow in alpha, nothing else.
    me = bpy.data.meshes.new("floor")
    n = 64
    me.from_pydata([(24 * math.cos(2 * math.pi * i / n), 24 * math.sin(2 * math.pi * i / n), 0.0) for i in range(n)],
                   [], [list(range(n))])
    floor = bpy.data.objects.new("floor", me)
    sc.collection.objects.link(floor)
    fm = bpy.data.materials.new("floor")
    fm.use_nodes = True
    fb = fm.node_tree.nodes.get("Principled BSDF")
    fb.inputs["Base Color"].default_value = (*B.hex_lin("#102B2C"), 1.0)
    fb.inputs["Roughness"].default_value = 0.6
    me.materials.append(fm)
    floor.is_shadow_catcher = catcher
    floor.visible_glossy = False
    return key, rim, floor


def render(path, az, el, dist, aim, res, samples, threads, fov=30.0, fmt="PNG", denoise=False, film=False):
    import render_posters as R
    sc = bpy.context.scene
    cam = sc.camera
    if cam is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(cam)
        sc.camera = cam
    cam.data.sensor_fit = "VERTICAL"
    cam.data.sensor_height = 36.0
    cam.data.lens = 18.0 / math.tan(math.radians(fov) / 2)
    cam.data.clip_start, cam.data.clip_end = 0.1, 500.0
    cam.location = aim + R.cam_dir(az, el) * dist
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = denoise
    if denoise:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 3
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.blur_glossy = 0.5
    sc.cycles.sample_clamp_indirect = 6.0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = film
    sc.view_settings.view_transform = "Khronos PBR Neutral"     # three.js NeutralToneMapping
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = fmt
    sc.render.image_settings.color_mode = "RGBA"
    if fmt == "WEBP":
        sc.render.image_settings.quality = 86
    sc.render.filepath = str(path)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[render] {path}  {res[0]}x{res[1]}  {samples} spp  {time.time() - t0:.0f}s")


def finish_poster(raw: Path, out: Path):
    """Straight-alpha RGBA like the instrument's posters: the contact shadow is tinted dark petrol
    (never grey) and alpha falls to exactly 0 over the outer 5 % of the frame."""
    import numpy as np
    import render_posters as R
    img = R.load_pixels(raw)
    h, w = img.shape[:2]
    img[..., :3] = np.maximum(img[..., :3], R.disp(R.SHADOW_HEX))
    img[..., 3:] *= R.edge_fade(h, w)
    R.save_image(img, out, "WEBP" if out.suffix == ".webp" else "PNG", quality=POSTER_QUALITY)
    edge = max(img[0, :, 3].max(), img[-1, :, 3].max(), img[:, 0, 3].max(), img[:, -1, 3].max())
    print(f"[poster] alpha on the frame edge {edge:.3f}, coverage {float((img[..., 3] > 0.5).mean()):.2f}")


PREVIEWS = (  # name, azimuth, elevation, distance, aim height
    ("hero", 28.0, 14.0, 17.0, 2.3),
    ("front", 0.0, 6.0, 17.0, 2.3),
    ("over", 12.0, 60.0, 15.0, 1.6),
    ("keys", 35.0, 32.0, 7.5, 0.6),
    ("chin", 30.0, 8.0, 6.0, 1.0),
    ("back", 150.0, 20.0, 18.0, 2.3),
    ("left", -55.0, 12.0, 14.0, 1.6),
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="DIR", help="render quick Cycles views (640 px, 32 spp, 2 threads) into DIR; no export")
    ap.add_argument("--views", default="", help="comma-separated preview names (default: all)")
    ap.add_argument("--poster", action="store_true", help="render public/models/poster-terminal.webp; no export")
    ap.add_argument("--poster-samples", type=int, default=128)
    ap.add_argument("--poster-scale", type=float, default=1.0, help="e.g. 0.5 for a quick 600x500 look")
    ap.add_argument("--poster-out", default=str(POSTER_PATH), help="write the poster elsewhere (.webp or .png)")
    ap.add_argument("--no-bake", action="store_true", help="keep the mask on disk (only valid while the UV layout is unchanged)")
    ap.add_argument("--bake-size", type=int, default=2048)
    ap.add_argument("--bake-spp", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scratch", type=Path, default=None, help="where to keep the bake's PNG source")
    args = ap.parse_args(argv)

    t0 = time.time()
    sd = build_scene()
    if args.preview or args.poster:
        dress_for_render(sd, "madhur@prod:~$" if args.poster else "")
        setup_studio(Vector((0.0, 0.0, 2.3)), catcher=args.poster)
    if args.preview:
        out = Path(args.preview)
        out.mkdir(parents=True, exist_ok=True)
        only = [v for v in args.views.split(",") if v]
        for name, az, el, dist, h in PREVIEWS:
            if not only or name in only:
                render(out / f"bl-{name}.png", az, el, dist, Vector((0.0, 0.0, h)), (640, 480), 32, 2, denoise=True)
    if args.poster:
        out = Path(args.poster_out)
        res = (round(1200 * args.poster_scale), round(1000 * args.poster_scale))
        raw = Path(tempfile.gettempdir()) / "terminal-poster-raw.png"
        render(raw, 27.0, 17.0, 17.6, Vector((0.0, 0.1, 2.2)), res, args.poster_samples,
               3 if args.poster_scale == 1.0 else 2, fov=28.0, denoise=True, film=True)
        finish_poster(raw, out)
        print(f"[poster] {out}  {out.stat().st_size} bytes (limit {POSTER_BUDGET})")
        if out.stat().st_size > POSTER_BUDGET:
            sys.exit("[poster] over budget")
    if args.preview or args.poster:
        return

    targets = [o for o in sd["objs"] if o is not sd["screen"]]      # the screen keeps its canvas UVs
    B.unwrap(targets, args.bake_size)
    size, raw = export_glb(sd, GLB_PATH)
    report(sd, size, raw)
    if not args.no_bake:
        B.bake_mask_set([o for o in targets if o is not sd["glass"]], args.bake_size, args.bake_spp, MASK_DIR,
                        threads=args.threads, scratch=args.scratch, hide=("glass",), scale=SCALE)
    total = size + (MASK_DIR / "mask-2k.webp").stat().st_size
    print(f"[done] {time.time() - t0:.1f}s  high-tier download (GLB + 2k mask) {total} bytes, budget {TOTAL_BUDGET}")
    if size > GLB_BUDGET or total > TOTAL_BUDGET:
        sys.exit("[export] over the download budget")


if __name__ == "__main__":
    main()
