#!/usr/bin/env python3
"""
Render the transparent hero posters with Cycles (CPU, all 4 threads, OpenImageDenoise).

    poster.webp / poster.png                    assembled instrument, status lamp lit (healthy: brass)
    poster-exploded.webp / poster-exploded.png  same camera, every layer at its `explode` offset, lamp
                                                unpowered: the live hero's opening pose

Art direction: an instrument on a dark petrol bench under one lamp. One warm key lamp from the upper
left and a subtle cool rim from behind right are the only lights on the instrument; a dim petrol room
keeps the shadow sides petrol instead of black. Metal and glaze also mirror an authored room built
like the live scene's environment (src/three-studio.ts: floor, horizon line, a fill card low at the
front right, the lamp's spill on the ceiling behind) plus a lobe at the back left so left-facing metal
reads as metal. That room is seen by glossy rays only, so it shapes reflections without adding light.

The film is transparent: the site composites the posters over its own petrol lamp falloff. Each poster
is a beauty pass (the instrument) and a shadow pass in which only the bench is seen, as a Cycles shadow
catcher; the catcher's contact shadow becomes alpha, tinted dark petrol (the live scene's contact-shadow
colour). Alpha is exactly 0 along the frame edges.

The poster camera is solved on the export-LOD build, i.e. on exactly the mesh in instrument.glb that
the hero's three.js scene solves on (scene.ts solvePoster), so the live frame lands on the poster.
The image itself is rendered from the render-LOD build of the same design (denser curves, the
sub-millimetre chamfers).

Usage (from the portfolio root):
    .blender-venv/bin/python blender/render_posters.py               # final: 1600x2000, 256 spp + OIDN
    .blender-venv/bin/python blender/render_posters.py --preview     # quick: 640x800, 48 spp
    .blender-venv/bin/python blender/render_posters.py --only assembled --res 800 1000 --samples 128 --out /tmp/x
    .blender-venv/bin/python blender/render_posters.py --dry         # solve + print the camera only
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True        # keep blender/ free of __pycache__ when importing build_instrument

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Euler, Vector  # noqa: E402

import build_instrument as B  # noqa: E402

BENCH_HEX = "#102B2C"                 # the site's bench / lamp-pool colour (previews)
BENCH_EDGE_HEX = "#0A1D1E"            # the site's falloff edge colour (previews)
SHADOW_HEX = "#040D0E"                # contact-shadow tint baked into alpha: the live scene's, dark petrol
SHADOW_MAX_ALPHA = 0.82

# Camera: three.js-style yaw/pitch around the model (yaw 0 = straight at the front, negative = from
# the left), vertical FOV in degrees. The hero reproduces exactly this camera in three.js: do not change.
CAM_YAW_DEG = -31.5
CAM_PITCH_DEG = 21.0
CAM_VFOV_DEG = 28.0
MARGIN_X = 0.12                       # horizontal margin each side, assembled
CENTER_BIAS_Y = -0.04                 # assembled object sits 4 % low so the exploded stack keeps headroom

# Status lamp per poster, matching the live scene (scene.ts): the opening pose is unpowered (dark glass
# lens), the healthy resting state glows brass. Red is reserved for an interrupted service.
LAMP_GLASS_HEX = "#1B2E2E"
LAMP_STATES = {
    "off": None,
    "ok": ("#C8AD71", 2.3),           # scene.ts LAMP_OK = brass x 2.3
}
JOBS = (  # tag, explode factor, lamp state, outputs
    ("assembled", 0.0, "ok", ("poster.png", "poster.webp")),
    ("exploded", 1.0, "off", ("poster-exploded.png", "poster-exploded.webp")),
)
WEBP_QUALITY = 88
SHADOW_SAMPLES = 64                   # the shadow pass only shades the bench
SHADOW_SCALE = 50                     # % resolution of the shadow pass (soft: upsampled bilinearly)
BEAUTY_BOUNCES = 6


# ============================================================================ helpers
def lin(h):
    return B.hex_lin(h)


def disp(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def cam_dir(yaw_deg, pitch_deg):
    """three.js (Y-up) yaw/pitch direction from target to camera, converted to Blender (Z-up)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    gx, gy, gz = math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)
    return Vector((gx, -gz, gy))


# ============================================================================ look-dev materials
def upgrade_materials(M):
    """Render-only micro detail on top of the exact glTF factors (base colour / metallic / roughness
    are unchanged, so the poster and the WebGL asset agree)."""
    def tree(m):
        nt = m.node_tree
        return nt, nt.nodes.get("Principled BSDF")

    def rough_noise(m, amount, scale, stretch=(1.0, 1.0, 1.0), bump=0.0, bump_dist=0.00002):
        nt, bsdf = tree(m)
        base = bsdf.inputs["Roughness"].default_value
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = stretch
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = 3.0
        nz.inputs["Roughness"].default_value = 0.55
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = base - amount
        mr.inputs["To Max"].default_value = base + amount
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
        if bump > 0:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = bump
            bp.inputs["Distance"].default_value = bump_dist
            nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
            nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])

    def aniso(m, amount):
        nt, bsdf = tree(m)
        bsdf.inputs["Anisotropic"].default_value = amount
        tg = nt.nodes.new("ShaderNodeTangent")
        tg.direction_type = "RADIAL"
        tg.axis = "Z"
        nt.links.new(tg.outputs["Tangent"], bsdf.inputs["Tangent"])

    for name in ("petrol", "teal"):                      # anodised: bead-blast satin + thin oxide coat
        rough_noise(M[name], 0.035, 2600.0, bump=0.05)
        _, b = tree(M[name])
        b.inputs["Coat Weight"].default_value = 0.18
        b.inputs["Coat Roughness"].default_value = 0.18
    for name in ("silver", "silver_turned"):             # brushed, spun about Z
        rough_noise(M[name], 0.03, 1400.0, stretch=(1.0, 1.0, 40.0), bump=0.03)
        aniso(M[name], 0.55)
    for name in ("brass", "brass_turned", "brass_turned-dial"):   # satin brass
        rough_noise(M[name], 0.03, 1500.0, stretch=(1.0, 1.0, 30.0), bump=0.025)
        aniso(M[name], 0.35)
    _, b = tree(M["porcelain"])                          # glazed ceramic
    b.inputs["Coat Weight"].default_value = 0.35
    b.inputs["Coat Roughness"].default_value = 0.07
    _, b = tree(M["msg"])                                # celadon pucks
    b.inputs["Coat Weight"].default_value = 0.45
    b.inputs["Coat Roughness"].default_value = 0.08
    # frosted inspection cover: shadow rays pass straight through (as with any glass in a studio
    # render without caustics), so the retained-event pucks behind it are actually lit
    # (the GLB carries both see-through parts as blended sheets; here they are real glass)
    for name, weight, rough in (("frost", 0.88, 0.22), ("glass", 1.0, 0.0)):
        nt, b = tree(M[name])
        b.inputs["IOR"].default_value = 1.5
        b.inputs["Alpha"].default_value = 1.0
        b.inputs["Transmission Weight"].default_value = weight
        b.inputs["Roughness"].default_value = rough
        out = nt.nodes.get("Material Output")
        lp = nt.nodes.new("ShaderNodeLightPath")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs["Fac"])
        nt.links.new(b.outputs["BSDF"], mx.inputs[1])
        nt.links.new(tr.outputs["BSDF"], mx.inputs[2])
        nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])
    # status lamp: the live scene's dark glass lens; set_lamp() switches its emission per poster
    _, b = tree(M["lamp"])
    b.inputs["Base Color"].default_value = (*lin(LAMP_GLASS_HEX), 1.0)
    b.inputs["Roughness"].default_value = 0.18
    b.inputs["Coat Weight"].default_value = 0.6
    b.inputs["Coat Roughness"].default_value = 0.04


def set_lamp(M, state):
    """Status lamp emission for one poster (see LAMP_STATES)."""
    b = M["lamp"].node_tree.nodes.get("Principled BSDF")
    spec = LAMP_STATES[state]
    if spec is None:
        b.inputs["Emission Strength"].default_value = 0.0
        return
    hexcol, strength = spec
    b.inputs["Emission Color"].default_value = (*lin(hexcol), 1.0)
    b.inputs["Emission Strength"].default_value = strength


# ============================================================================ dark bench studio
STUDIO = {
    "aim": (0.0, 0.0, 0.085),
    # The bench lamp: `left` deg to the left of the camera, `up` deg above the bench, `dist` m from the
    # aim point. A warm disc close enough that inverse-square falloff pools the light: the cap's upper
    # left catches the most, the bed's front right falls off. (`spread` stays 180: Blender conserves
    # power when it narrows, so a tighter beam only brightens.) Colour: the live key's #FFF2E3.
    "key": dict(left=30.0, up=48.0, dist=0.55, size=0.18, power=5.5, color=lin("#FFF2E3"), spread=180.0),
    # A cool strip from behind right (model-frame yaw, as the live rim), low so it rims edges rather
    # than top-lighting the bench.
    "rim": dict(yaw=126.5, up=18.0, dist=0.85, size=(0.05, 0.45), power=3.0, color=(0.72, 0.86, 0.95)),
    # The dim petrol room as diffuse light sees it (linear RGB, below / above the horizon).
    "ambient": dict(low=(0.0012, 0.0035, 0.0038), high=(0.0060, 0.0150, 0.0165)),
    # The room as metal and glaze mirror it (glossy rays only). Hex colours x strength, directions in
    # the model frame (degrees): the live environment's fill and top lobes rotated by the hero's yaw,
    # warmed so brass mirrors as brass, plus the back-left lobe for the left faces.
    "reflect": dict(
        floor=("#0A1D1E", 0.5), horizon=("#16393A", 0.9), sky=("#102B2C", 0.7), line=1.4,
        lobes=[  # (yaw, up, sharpness, hex, strength)
            (26.5, -12.0, 3.0, "#D9D2C2", 0.80),     # fill card, low at the front right: front faces
            (-140.0, -8.0, 3.0, "#D2CCBE", 0.55),    # the lamp's pool on the bench, back left: left faces
            (143.5, 50.0, 4.0, "#E6EEE8", 1.10),     # the lamp's spill on the ceiling behind: top faces
        ],
    ),
    # Contact shadow (shadow pass only): a high, broad overhead source, like an overcast ceiling. It
    # projects every layer inside the bed's footprint and gives the bed's edge a ~1.3 cm penumbra, so
    # the catcher records a footprint-centred contact shadow; `ratio` is its irradiance over the key's
    # on the bench, i.e. how far it dilutes the lamp's own (offset) cast shadow.
    "contact": dict(size=1.2, height=2.0, ratio=3.0),
}


def area_light(name, loc, target, size, power, color, shape, spread_deg=180.0, shadow=True):
    d = bpy.data.lights.new(name, "AREA")
    d.shape = shape
    if isinstance(size, (tuple, list)):
        d.size, d.size_y = size
    else:
        d.size = d.size_y = size
    d.energy = power
    d.color = color
    d.use_shadow = shadow
    d.spread = math.radians(spread_deg)
    ob = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


def node_math(nt, op, a, b=None, vector=False):
    n = nt.nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    n.operation = op
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float, tuple, list, Vector)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    if vector:
        return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else n.outputs["Vector"]
    return n.outputs["Value"]


def vscale(nt, vec, scalar):
    """Constant colour/vector times a scalar socket."""
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = "SCALE"
    n.inputs[0].default_value = vec
    nt.links.new(scalar, n.inputs["Scale"])
    return n.outputs["Vector"]


def smoothstep(nt, x, e0, e1):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.interpolation_type = "SMOOTHSTEP"
    n.inputs["From Min"].default_value = e0
    n.inputs["From Max"].default_value = e1
    nt.links.new(x, n.inputs["Value"])
    return n.outputs["Result"]


def vmix(nt, a, b, fac):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "VECTOR"
    n.clamp_factor = True
    nt.links.new(fac, n.inputs["Factor"])
    for sock, v in ((n.inputs[4], a), (n.inputs[5], b)):
        if isinstance(v, (tuple, list, Vector)):
            sock.default_value = v
        else:
            nt.links.new(v, sock)
    return n.outputs[1]


def setup_world(cfg):
    """Diffuse rays see a dim petrol room; glossy rays see the authored reflection room."""
    w = bpy.data.worlds.new("room")
    bpy.context.scene.world = w
    w.use_nodes = True
    w.cycles.sampling_method = "NONE"      # BSDF sampling only: exact with the Light Path split below
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    d = node_math(nt, "NORMALIZE", tc.outputs["Generated"], vector=True)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(d, sep.inputs["Vector"])
    h = sep.outputs["Z"]

    amb = cfg["ambient"]
    amb_col = vmix(nt, amb["low"], amb["high"], smoothstep(nt, h, -0.2, 0.7))

    r = cfg["reflect"]
    col = lambda spec: tuple(c * spec[1] for c in lin(spec[0]))
    env = vmix(nt, col(r["floor"]), col(r["horizon"]), smoothstep(nt, h, -0.5, 0.05))
    env = vmix(nt, env, col(r["sky"]), smoothstep(nt, h, 0.05, 0.9))
    # a faint horizon line: flat faces get a clean, continuous reflection
    g = node_math(nt, "DIVIDE", node_math(nt, "SUBTRACT", h, 0.1), 0.045)
    g = node_math(nt, "EXPONENT", node_math(nt, "MULTIPLY", node_math(nt, "MULTIPLY", g, g), -1.0))
    env = node_math(nt, "ADD", env, vscale(nt, tuple(c * r["line"] for c in col(r["horizon"])), g), vector=True)
    for (yaw, up, k, hexcol, strength) in r["lobes"]:
        dot = node_math(nt, "DOT_PRODUCT", d, tuple(cam_dir(yaw, up)), vector=True)
        lobe = node_math(nt, "POWER", node_math(nt, "MAXIMUM", dot, 0.0), float(k))
        env = node_math(nt, "ADD", env, vscale(nt, tuple(c * strength for c in lin(hexcol)), lobe), vector=True)

    bg_amb = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(amb_col, bg_amb.inputs["Color"])
    bg_env = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(env, bg_env.inputs["Color"])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Glossy Ray"], mx.inputs["Fac"])
    nt.links.new(bg_amb.outputs["Background"], mx.inputs[1])
    nt.links.new(bg_env.outputs["Background"], mx.inputs[2])
    nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])
    return w


def instrument_objects(sd):
    return [o for ob in sd["layers"].values() for o in B.layer_tree(ob)]


def setup_studio(sd, cfg=None):
    """Lights, room and bench. No light linking (it biases Cycles' light sampling here): the beauty
    and the contact shadow are separate passes instead, switched by use_pass()."""
    cfg = cfg or STUDIO
    sc = bpy.context.scene
    aim = Vector(cfg["aim"])

    # bench: a 0.9 m disc (covers every shadow). Beauty pass: invisible to the camera, glossy rays pass
    # through it to the reflection room (as in the live scene, whose bench is the environment's floor),
    # diffuse rays bounce off its dark petrol. Shadow pass: the shadow catcher.
    me = bpy.data.meshes.new("bench")
    n = 96
    me.from_pydata([(0.9 * math.cos(2 * math.pi * i / n), 0.9 * math.sin(2 * math.pi * i / n), 0.0)
                    for i in range(n)], [], [list(range(n))])
    bench = bpy.data.objects.new("bench", me)
    sc.collection.objects.link(bench)
    gm = bpy.data.materials.new("bench")
    gm.use_nodes = True
    gb = gm.node_tree.nodes.get("Principled BSDF")
    gb.inputs["Base Color"].default_value = (*lin(BENCH_HEX), 1.0)
    gb.inputs["Roughness"].default_value = 0.6
    me.materials.append(gm)
    bench.visible_glossy = False

    k = cfg["key"]
    key_yaw = CAM_YAW_DEG - k["left"]
    key = area_light("key_lamp", aim + cam_dir(key_yaw, k["up"]) * k["dist"], aim, k["size"], k["power"],
                     k["color"], "DISK", k.get("spread", 180.0))

    r = cfg["rim"]
    rim = area_light("rim", aim + cam_dir(r["yaw"], r["up"]) * r["dist"], aim, r["size"], r["power"],
                     r["color"], "RECTANGLE", r.get("spread", 180.0))

    # contact light (shadow pass only): overhead and soft; its irradiance on the bench is `ratio` x the
    # key's, which sets how much it dilutes the lamp's cast shadow into a footprint-centred one
    c = cfg["contact"]
    e_key = k["power"] / (math.pi * k["dist"] ** 2) * math.sin(math.radians(k["up"]))
    p_c = c["ratio"] * e_key * math.pi * c["height"] ** 2
    con = area_light("contact", (0.0, 0.0, c["height"]), (0.0, 0.0, 0.0), c["size"], max(p_c, 1e-6),
                     (1.0, 1.0, 1.0), "SQUARE")

    setup_world(cfg)
    rig = dict(bench=bench, key=key, rim=rim, contact=con, key_yaw=key_yaw, inst=instrument_objects(sd))
    use_pass(rig, "beauty")
    return rig


def use_pass(rig, which):
    """'beauty': the lit instrument over transparent film. 'shadow': only the bench is seen (as a
    shadow catcher); the instrument still casts shadows from the key and the overhead contact light."""
    beauty = which == "beauty"
    sc = bpy.context.scene
    bench = rig["bench"]
    bench.is_shadow_catcher = not beauty
    bench.visible_camera = not beauty
    for o in rig["inst"]:
        o.visible_camera = beauty
    rig["rim"].hide_render = not beauty
    rig["contact"].hide_render = beauty
    sc.view_layers[0].cycles.use_pass_shadow_catcher = not beauty
    sc.render.use_compositing = not beauty
    sc.cycles.max_bounces = BEAUTY_BOUNCES if beauty else 1
    sc.render.resolution_percentage = 100 if beauty else SHADOW_SCALE


# ============================================================================ camera
def mesh_points(sd):
    pts = []
    for ob in sd["layers"].values():
        for o in B.layer_tree(ob):
            mw = np.array(o.matrix_world)
            n = len(o.data.vertices)
            co = np.empty(n * 3, np.float32)
            o.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            pts.append(co @ mw[:3, :3].T + mw[:3, 3])
    return np.concatenate(pts)


def project(cam, pts, res):
    dg = bpy.context.evaluated_depsgraph_get()
    P = np.array(cam.calc_matrix_camera(dg, x=res[0], y=res[1]))
    V = np.array(cam.matrix_world.inverted())
    h = np.c_[pts, np.ones(len(pts))]
    c = h @ (P @ V).T
    return c[:, :2] / c[:, 3:4]  # NDC [-1, 1]


def new_camera():
    sc = bpy.context.scene
    cd = bpy.data.cameras.new("poster_cam")
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 36.0
    cd.lens = 18.0 / math.tan(math.radians(CAM_VFOV_DEG) / 2)
    cd.clip_start = 0.01
    cd.clip_end = 50.0
    cam = bpy.data.objects.new("poster_cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def place_camera(sd, res):
    """Look along the poster yaw/pitch; iterate target (in the image plane) and distance until the
    assembled instrument's width fills 1 - 2 * MARGIN_X of the frame with its centre CENTER_BIAS_Y low."""
    cam = new_camera()
    d = cam_dir(CAM_YAW_DEG, CAM_PITCH_DEG)
    B.set_explode(sd, 0.0)
    pts = mesh_points(sd)
    target = Vector(((pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2,
                     (pts[:, 2].min() + pts[:, 2].max()) / 2))
    dist = 1.2
    aspect = res[0] / res[1]
    for _ in range(12):
        cam.location = target + d * dist
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        ndc = project(cam, pts, res)
        x0, x1 = ndc[:, 0].min(), ndc[:, 0].max()
        y0, y1 = ndc[:, 1].min(), ndc[:, 1].max()
        width_frac = (x1 - x0) / 2.0
        want = 1.0 - 2 * MARGIN_X
        # recentre (move the target in the camera plane), then rescale distance
        right = cam.matrix_world.to_3x3() @ Vector((1, 0, 0))
        up = cam.matrix_world.to_3x3() @ Vector((0, 1, 0))
        half_h = dist * math.tan(math.radians(CAM_VFOV_DEG) / 2)
        half_w = half_h * aspect
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - CENTER_BIAS_Y * 2
        target = target + right * (cx * half_w) + up * (cy * half_h)
        dist *= width_frac / want
    cam.location = target + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return cam, target, dist


def solve_camera(res):
    """Solve the poster camera on the export-LOD build (the GLB's own mesh) and return plain values."""
    sd = B.build_scene(B.LOD(render=False))
    cam, target, dist = place_camera(sd, res)
    return dict(location=tuple(cam.location), rotation=tuple(cam.rotation_euler), target=tuple(target), dist=dist)


def camera_from(solved):
    cam = new_camera()
    cam.location = solved["location"]
    cam.rotation_euler = Euler(solved["rotation"])
    bpy.context.view_layer.update()
    return cam


def framing_report(sd, cam, res):
    out = {}
    for name, f in (("assembled", 0.0), ("exploded", 1.0)):
        B.set_explode(sd, f)
        ndc = project(cam, mesh_points(sd), res)
        x0, x1 = ndc[:, 0].min(), ndc[:, 0].max()
        y0, y1 = ndc[:, 1].min(), ndc[:, 1].max()
        out[name] = dict(left=(x0 + 1) / 2, right=(1 - x1) / 2, bottom=(y0 + 1) / 2, top=(1 - y1) / 2)
    B.set_explode(sd, 0.0)
    return out


# ============================================================================ render
def setup_render(res, samples, preview):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 4
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02 if preview else 0.01
    sc.cycles.adaptive_min_samples = 0 if preview else 64
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    sc.cycles.denoising_prefilter = "ACCURATE"
    sc.cycles.denoising_quality = "HIGH"
    sc.cycles.use_light_tree = True
    sc.cycles.max_bounces = BEAUTY_BOUNCES
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 4     # in and out of the frosted pane, onto the pucks
    sc.cycles.transparent_max_bounces = 4
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.blur_glossy = 0.5
    sc.cycles.sample_clamp_indirect = 6.0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.render.filter_size = 1.2
    sc.render.compositor_device = "CPU"
    vs = sc.view_settings
    vs.view_transform = "Khronos PBR Neutral"   # = three.js NeutralToneMapping, the live hero's
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0
    sc.view_layers[0].cycles.use_pass_shadow_catcher = True


def setup_compositor(shadow_dir: Path):
    sc = bpy.context.scene
    tree = bpy.data.node_groups.new("poster_comp", "CompositorNodeTree")
    sc.compositing_node_group = tree
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = tree.nodes.new("CompositorNodeRLayers")
    go = tree.nodes.new("NodeGroupOutput")
    tree.links.new(rl.outputs["Image"], go.inputs[0])
    fo = tree.nodes.new("CompositorNodeOutputFile")
    fo.directory = str(shadow_dir) + "/"
    fo.file_name = "shadow_"
    fo.format.media_type = "IMAGE"
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.save_as_render = False
    fo.file_output_items.new("RGBA", "catcher")
    tree.links.new(rl.outputs["Shadow Catcher"], fo.inputs[0])
    return fo


def load_pixels(path):
    im = bpy.data.images.load(str(path), check_existing=False)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)   # row 0 = bottom


# ============================================================================ composite (RGBA)
def edge_fade(h, w, frac=0.05):
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.linspace(0.0, 1.0, w)[None, :]
    d = np.minimum(np.minimum(xx, 1 - xx) * w / max(h, w), np.minimum(yy, 1 - yy) * h / max(h, w))
    t = np.clip(d / frac, 0.0, 1.0)
    return (t * t * (3 - 2 * t))[..., None]


def resize_bilinear(img, h, w):
    """Pixel-centre-aligned bilinear resize (the half-resolution shadow pass -> the beauty frame)."""
    H, W = img.shape[:2]
    ys = (np.arange(h) + 0.5) * H / h - 0.5
    xs = (np.arange(w) + 0.5) * W / w - 0.5
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    y1, x1 = np.clip(y0 + 1, 0, H - 1), np.clip(x0 + 1, 0, W - 1)
    y0, x0 = np.clip(y0, 0, H - 1), np.clip(x0, 0, W - 1)
    top = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    bot = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def composite(rgba_png, shadow_exr, strength=1.15, gamma=0.85, seed=7):
    """Straight-alpha RGBA: the (PBR Neutral) object render over a dark-petrol contact shadow whose
    opacity comes from the shadow-catcher pass. Edges are exactly transparent."""
    fg = load_pixels(rgba_png)
    sh = load_pixels(shadow_exr)[..., :3]
    h, w = fg.shape[:2]
    if sh.shape[:2] != (h, w):
        sh = resize_bilinear(sh, h, w)
    s = np.clip(sh.mean(axis=2, keepdims=True), 0.0, 1.0)              # 1 = unshadowed
    sa = np.clip(np.power(1.0 - s, gamma) * strength, 0.0, SHADOW_MAX_ALPHA) * edge_fade(h, w)
    sa[sa < 1.0 / 512] = 0.0
    oa = fg[..., 3:4]
    a = oa + sa * (1.0 - oa)
    tint = disp(SHADOW_HEX)
    rgb = np.where(a > 0, (fg[..., :3] * oa + tint * sa * (1.0 - oa)) / np.maximum(a, 1e-6), 0.0)
    # triangular dither (+-1 LSB) against 8-bit banding in the instrument's dark gradients. The shadow
    # is one flat tint and its alpha ramps are too soft to band, so noise there would only bloat files.
    rng = np.random.default_rng(seed)
    nz = (rng.random((h, w, 1)) - rng.random((h, w, 1))) / 255.0
    rgb = np.clip(rgb + nz * (oa > 0), 0.0, 1.0)
    return np.concatenate([rgb, a], axis=2).astype(np.float32)


def over_bench(rgba):
    """Preview only: the RGBA poster over a petrol lamp falloff like the site's (#102B2C -> #0A1D1E)."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.sqrt(((xx - 0.5 * w) / (0.62 * w)) ** 2 + ((yy - 0.42 * h) / (0.55 * h)) ** 2)
    f = np.clip((t - 0.1) / 0.9, 0.0, 1.0)[..., None]
    f = f * f * (3 - 2 * f)
    bg = disp(BENCH_HEX) * (1 - f) + disp(BENCH_EDGE_HEX) * f
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + bg * (1 - a)


def write_png(img, path):
    """8-bit PNG (RGB or RGBA) with per-row adaptive filtering and zlib level 9."""
    data = np.round(np.clip(img[::-1], 0.0, 1.0) * 255.0).astype(np.int16)    # top-down rows
    h, w, c = data.shape
    cur = data.reshape(h, w * c)
    prev = np.vstack([np.zeros((1, w * c), np.int16), cur[:-1]])
    left = np.hstack([np.zeros((h, c), np.int16), cur[:, :-c]])
    upl = np.hstack([np.zeros((h, c), np.int16), prev[:, :-c]])
    p = left + prev - upl
    pa, pb, pc = np.abs(p - left), np.abs(p - prev), np.abs(p - upl)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, upl))
    cands = [cur, cur - left, cur - prev, cur - ((left + prev) >> 1), cur - paeth]
    best = np.stack([np.abs(((f + 128) % 256) - 128).sum(axis=1) for f in cands]).argmin(axis=0)
    rows = np.empty((h, w * c + 1), np.uint8)
    rows[:, 0] = best
    for k, f in enumerate(cands):
        sel = best == k
        rows[sel, 1:] = (f[sel] % 256).astype(np.uint8)

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ctype = 6 if c == 4 else 2
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)) +
           chunk(b"sRGB", b"\x00") + chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def save_image(img, path, fmt, quality=WEBP_QUALITY):
    """Save RGB or straight-alpha RGBA (rows bottom-up) as PNG (own encoder) or WebP (Blender)."""
    if fmt == "PNG":
        return write_png(img, path)
    h, w, c = img.shape
    im = bpy.data.images.new(Path(path).stem, w, h, alpha=(c == 4), float_buffer=False)
    im.alpha_mode = "STRAIGHT"
    px = np.ones((h, w, 4), np.float32)
    px[..., :c] = np.round(np.clip(img, 0.0, 1.0) * 255.0) / 255.0
    im.pixels.foreach_set(px.ravel())
    im.file_format = fmt
    im.filepath_raw = str(path)
    im.save(filepath=str(path), quality=quality)
    bpy.data.images.remove(im)


def render_one(tag, ctx):
    """Beauty pass (RGBA) + shadow pass (shadow catcher), composited. Returns (rgba, seconds, seconds)."""
    sc = bpy.context.scene
    work, rig = ctx["work"], ctx["rig"]
    samples = sc.cycles.samples
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "16"

    use_pass(rig, "beauty")
    main = work / f"{tag}_rgba.png"
    sc.render.filepath = str(main)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0

    for f in work.glob("shadow_*"):
        f.unlink()
    use_pass(rig, "shadow")
    sc.cycles.samples = min(samples, SHADOW_SAMPLES)
    sc.render.filepath = str(work / f"{tag}_shadowpass.png")
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    dt_s = time.time() - t1
    sc.cycles.samples = samples
    use_pass(rig, "beauty")
    rgba = composite(main, next(work.glob("shadow_*.exr")))
    return rgba, dt, dt_s


# ============================================================================ pipeline
def prepare(res, samples, preview, lod="render", studio=None, work=None):
    """Solve the camera on the GLB mesh, build the render scene, light it. Returns a context dict."""
    solved = solve_camera(res)
    sd = B.build_scene(B.LOD(render=(lod == "render")))
    upgrade_materials(sd["M"])
    rig = setup_studio(sd, studio)
    setup_render(res, samples, preview)
    work = work or Path(tempfile.mkdtemp(prefix="poster_"))
    setup_compositor(work)                 # wired while the shadow-catcher pass is enabled
    use_pass(rig, "beauty")
    cam = camera_from(solved)
    return dict(sd=sd, rig=rig, cam=cam, solved=solved, work=work, res=res, samples=samples)


def light_report(ctx, studio=None):
    cfg = studio or STUDIO
    aim = Vector(cfg["aim"])
    out = {}
    for name, ob in (("key", ctx["rig"]["key"]), ("rim", ctx["rig"]["rim"])):
        d = (ob.location - aim).normalized()
        g = B.to_gltf(d.x, d.y, d.z, 4)
        yaw = math.degrees(math.atan2(g[0], g[2]))
        out[name] = {
            "type": f"area {ob.data.shape.lower()}", "size_m": [round(ob.data.size, 3), round(ob.data.size_y, 3)],
            "power_w": round(ob.data.energy, 3), "color_linear": [round(c, 3) for c in ob.data.color],
            "distance_m": round((ob.location - aim).length, 3), "aim_gltf": B.to_gltf(*aim),
            "dir_gltf_model": g, "yaw_deg_model": round(yaw, 1), "elevation_deg": round(math.degrees(math.asin(g[1])), 1),
            "yaw_deg_from_camera": round(yaw - CAM_YAW_DEG, 1),
            "spread_deg": round(math.degrees(ob.data.spread), 1),
        }
    c = ctx["rig"]["contact"]
    out["contact_shadow_pass"] = {"overhead_square_m": round(c.data.size, 3), "height_m": round(c.location.z, 3),
                                  "irradiance_vs_key_on_bench": cfg["contact"]["ratio"],
                                  "note": "shadow pass only; the rim is off there"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--res", type=int, nargs=2, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--out", type=str, default=str(B.MODELS))
    ap.add_argument("--only", choices=("assembled", "exploded"), default=None)
    ap.add_argument("--lod", choices=("render", "export"), default="render")
    ap.add_argument("--dry", action="store_true", help="only solve the camera and print the framing")
    ap.add_argument("--bench-preview", type=str, default=None,
                    help="also write previews composited over a petrol falloff into this folder")
    args = ap.parse_args(argv)

    res = tuple(args.res) if args.res else ((640, 800) if args.preview else (1600, 2000))
    samples = args.samples or (48 if args.preview else 256)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = prepare(res, samples, args.preview, args.lod)
    sd, cam, solved, work = ctx["sd"], ctx["cam"], ctx["solved"], ctx["work"]
    fr = framing_report(sd, cam, res)
    target = Vector(solved["target"])
    report = {
        "resolution": res, "samples": samples, "background": "transparent (straight alpha)",
        "camera_solved_on": "export LOD = the mesh in instrument.glb",
        "camera_blender": {"location": [round(v, 5) for v in cam.location], "target": [round(v, 5) for v in target],
                           "lens_mm": round(cam.data.lens, 3), "sensor_height_mm": 36.0, "sensor_fit": "VERTICAL",
                           "vfov_deg": CAM_VFOV_DEG},
        "camera_gltf": {"position": B.to_gltf(*cam.location), "target": B.to_gltf(*target), "vfov_deg": CAM_VFOV_DEG,
                        "yaw_deg": CAM_YAW_DEG, "pitch_deg": CAM_PITCH_DEG, "distance": round(solved["dist"], 5),
                        "margin_x": MARGIN_X, "center_bias_y": CENTER_BIAS_Y},
        "framing_margins": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in fr.items()},
        "lights": light_report(ctx),
        "status_lamp": {tag: lamp for tag, _, lamp, _ in JOBS},
    }
    print("[camera]", json.dumps(report, indent=1))
    if args.dry:
        return

    for tag, f, lamp, outputs in JOBS:
        if args.only and tag != args.only:
            continue
        B.set_explode(sd, f)
        set_lamp(sd["M"], lamp)
        rgba, dt, dt_s = render_one(tag, ctx)
        print(f"[render] {tag}: {res[0]}x{res[1]} {samples} spp in {dt:.1f}s (+ shadow pass {dt_s:.1f}s)")
        for name in outputs:
            fmt = "PNG" if name.endswith(".png") else "WEBP"
            save_image(rgba, out_dir / name, fmt)
            print(f"[write] {out_dir / name}  {(out_dir / name).stat().st_size} bytes")
        if args.bench_preview:
            pv = Path(args.bench_preview)
            pv.mkdir(parents=True, exist_ok=True)
            save_image(over_bench(rgba), pv / f"preview-{tag}-on-petrol.png", "PNG")
        report[f"render_seconds_{tag}"] = round(dt, 1)
        report[f"shadow_pass_seconds_{tag}"] = round(dt_s, 1)
    cam_json = (HERE if out_dir.resolve() == B.MODELS.resolve() else out_dir) / "poster_camera.json"
    cam_json.write_text(json.dumps(report, indent=1) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    B.set_explode(sd, 0.0)


if __name__ == "__main__":
    main()
