#!/usr/bin/env python3
"""
Fresh-session verification of public/models/instrument.glb and its textures.

1. Parses the GLB container directly: file size, extensions, materials, node tree + extras,
   per-mesh vertex/triangle counts, and the assembled / fully-exploded bounding boxes in glTF
   space (metres, Y-up) computed from the vertex buffers, which are decoded here the way the
   site decodes them (EXT_meshopt_compression, KHR_mesh_quantization).
2. Checks the surfacing contract: every primitive carries the one unique UV set inside 0..1,
   the mask and detail textures exist beside the model, and the whole download fits the budget.
3. Writes a decoded copy, re-imports it into an empty bpy scene and checks the object
   hierarchy, names, imported custom properties and material names as a consumer sees them.

Exits non-zero if any contract check fails.

Usage:  .blender-venv/bin/python blender/verify_glb.py [path/to/instrument.glb]
"""

from __future__ import annotations

import ctypes
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "public" / "models" / "instrument.glb"

LAYERS = ["base", "ingress", "queue", "worker", "store"]
CHILDREN = {**{f"msg_{i}": "queue" for i in range(8)}, "rotor": "worker", "status_lamp": "store"}
REQUIRED_MATERIALS = ["msg", "lamp"]
BUDGET = 760_000              # the GLB
TOTAL_BUDGET = 1_200_000      # GLB + mask-2k + detail (what the high tier downloads)
TRI_BUDGET = 66_000           # unique triangles ("about 60 k")
TEXTURES = ["mask-2k.webp", "mask-1k.webp", "detail.webp"]
MESHOPT = "EXT_meshopt_compression"


def parse_glb(path: Path):
    data = path.read_bytes()
    magic, version, total = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2, "not a glTF 2.0 binary"
    off, chunks = 12, {}
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunks[ctype] = data[off + 8: off + 8 + clen]
        off += 8 + clen
    return json.loads(chunks[0x4E4F534A]), chunks.get(0x004E4942, b""), len(data)


_LIB = None
_VIEWS: dict = {}


def meshopt():
    """The meshoptimizer library that ships inside the bpy module (decode side)."""
    global _LIB
    if _LIB is None:
        import bpy
        lib = ctypes.CDLL(str(Path(bpy.utils.resource_path("LOCAL")).parent / "lib" / "libmeshoptimizer.so"))
        z = ctypes.c_size_t
        lib.meshopt_decodeVertexBuffer.argtypes = [ctypes.c_void_p, z, z, ctypes.c_void_p, z]
        lib.meshopt_decodeIndexBuffer.argtypes = [ctypes.c_void_p, z, z, ctypes.c_void_p, z]
        lib.meshopt_decodeFilterOct.argtypes = [ctypes.c_void_p, z, z]
        lib.meshopt_decodeFilterOct.restype = None
        _LIB = lib
    return _LIB


def view_bytes(gj, bin_, vi):
    """A bufferView's bytes, decoded when it is meshopt-compressed."""
    key = (id(bin_), vi)
    if key in _VIEWS:
        return _VIEWS[key]
    bv = gj["bufferViews"][vi]
    ext = bv.get("extensions", {}).get(MESHOPT)
    if ext is None:
        out = bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
    else:
        lib = meshopt()
        src = bin_[ext.get("byteOffset", 0): ext.get("byteOffset", 0) + ext["byteLength"]]
        count, stride = ext["count"], ext["byteStride"]
        dst = (ctypes.c_ubyte * (count * stride))()
        if ext["mode"] == "ATTRIBUTES":
            rc = lib.meshopt_decodeVertexBuffer(dst, count, stride, src, len(src))
        elif ext["mode"] == "TRIANGLES":
            rc = lib.meshopt_decodeIndexBuffer(dst, count, stride, src, len(src))
        else:
            raise AssertionError(f"unexpected meshopt mode {ext['mode']}")
        assert rc == 0, f"meshopt decode failed on bufferView {vi}"
        if ext.get("filter") == "OCTAHEDRAL":
            lib.meshopt_decodeFilterOct(dst, count, stride)
        elif ext.get("filter", "NONE") != "NONE":
            raise AssertionError(f"unexpected meshopt filter {ext['filter']}")
        out = bytes(dst)
    _VIEWS[key] = out
    return out


def accessor(gj, bin_, idx):
    """Accessor values as floats in real units (normalised integers are scaled) or raw integers."""
    a = gj["accessors"][idx]
    bv = gj["bufferViews"][a["bufferView"]]
    dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5122: np.int16, 5121: np.uint8, 5120: np.int8}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    data = view_bytes(gj, bin_, a["bufferView"])
    item = n * np.dtype(dt).itemsize
    stride = bv.get("byteStride", 0) or item
    off = a.get("byteOffset", 0)
    raw = np.frombuffer(data, np.uint8, stride * (a["count"] - 1) + item, off)
    if stride != item:
        raw = np.lib.stride_tricks.as_strided(raw, (a["count"], item), (stride, 1)).copy()
    out = np.frombuffer(raw.tobytes(), dt).reshape(a["count"], n)
    if a.get("normalized"):
        scale = {np.int16: 32767.0, np.uint16: 65535.0, np.int8: 127.0, np.uint8: 255.0}[dt]
        out = np.maximum(out.astype(np.float64) / scale, -1.0)
    return out


def write_plain(gj, bin_, path: Path):
    """A decoded, extension-free copy (float32 attributes) for importers without the decoders."""
    g = json.loads(json.dumps(gj))
    blob, views, accs = bytearray(), [], []
    for i, a in enumerate(gj["accessors"]):
        v = accessor(gj, bin_, i)
        is_index = a["type"] == "SCALAR" and not a.get("normalized")
        arr = v.astype(np.uint32) if is_index else v.astype(np.float32)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes,
                      "target": 34963 if is_index else 34962})
        blob += arr.tobytes() + b"\0" * (-arr.nbytes % 4)
        acc = {"bufferView": i, "componentType": 5125 if is_index else 5126, "count": a["count"], "type": a["type"]}
        if "min" in a:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accs.append(acc)
    g["accessors"], g["bufferViews"], g["buffers"] = accs, views, [{"byteLength": len(blob)}]
    for k in ("extensionsUsed", "extensionsRequired"):
        left = [e for e in g.get(k, []) if e not in (MESHOPT, "KHR_mesh_quantization")]
        if left:
            g[k] = left
        else:
            g.pop(k, None)
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A)
                     + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def trs(node):
    t = np.array(node.get("translation", [0, 0, 0]), float)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), float)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def gltf_report(path: Path):
    gj, bin_, size = parse_glb(path)
    errors = []
    nodes = gj["nodes"]
    names = [n.get("name") for n in nodes]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    roots = gj["scenes"][gj.get("scene", 0)]["nodes"]

    print(f"file: {path}")
    print(f"size: {size} bytes ({size / 1024:.1f} KiB)  budget {BUDGET}  -> {'OK' if size <= BUDGET else 'OVER'}")
    if size > BUDGET:
        errors.append("over size budget")
    print(f"asset: {gj['asset']}")
    print(f"extensionsUsed: {gj.get('extensionsUsed', [])}  extensionsRequired: {gj.get('extensionsRequired', [])}")
    for bad in ("KHR_draco_mesh_compression", "KHR_meshopt_compression", "KHR_texture_basisu",
                "KHR_materials_transmission"):
        if bad in gj.get("extensionsUsed", []):
            errors.append(f"uses {bad}")
    for need in (MESHOPT, "KHR_mesh_quantization"):
        if need not in gj.get("extensionsRequired", []):
            errors.append(f"{need} is not declared as required")
    if gj.get("images") or gj.get("textures"):
        errors.append("the GLB embeds images/textures (they ship as separate WebP files)")
    tex_dir = path.parent / "instrument"
    sizes = {t: (tex_dir / t).stat().st_size if (tex_dir / t).exists() else None for t in TEXTURES}
    for t, n in sizes.items():
        if n is None:
            errors.append(f"missing texture {tex_dir / t}")
    total = size + (sizes["mask-2k.webp"] or 0) + (sizes["detail.webp"] or 0)
    print(f"textures: {sizes}")
    print(f"high-tier download (GLB + mask-2k + detail): {total} bytes  budget {TOTAL_BUDGET}  -> "
          f"{'OK' if total <= TOTAL_BUDGET else 'OVER'}")
    if total > TOTAL_BUDGET:
        errors.append("over the total download budget")
    print(f"images: {len(gj.get('images', []))}  textures: {len(gj.get('textures', []))}  "
          f"animations: {len(gj.get('animations', []))}")

    print("\nmaterials:")
    for m in gj.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        bc = [round(v, 4) for v in pbr.get("baseColorFactor", [1, 1, 1, 1])]
        srgb = "#" + "".join(f"{int(round(255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055))):02X}"
                             for c in bc[:3])
        extra = {k: v for k, v in m.get("extensions", {}).items()}
        print(f"  {m['name']:10s} baseColor={srgb} metallic={pbr.get('metallicFactor', 1.0):.2f} "
              f"roughness={pbr.get('roughnessFactor', 1.0):.2f} emissive={m.get('emissiveFactor')} "
              f"doubleSided={m.get('doubleSided', False)} alphaMode={m.get('alphaMode', 'OPAQUE')} ext={extra}")
    mat_names = [m["name"] for m in gj.get("materials", [])]
    for req in REQUIRED_MATERIALS:
        if req not in mat_names:
            errors.append(f"missing material {req}")

    # world matrices
    world = {}

    def walk(i, pm):
        world[i] = pm @ trs(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, world[i])

    for r in roots:
        walk(r, np.eye(4))

    print("\nnode tree (glTF, metres, Y-up):")

    def show(i, depth):
        n = nodes[i]
        mesh = gj["meshes"][n["mesh"]] if "mesh" in n else None
        info = ""
        if mesh is not None:
            vc = sum(gj["accessors"][p["attributes"]["POSITION"]]["count"] for p in mesh["primitives"])
            tc = sum(gj["accessors"][p["indices"]]["count"] // 3 for p in mesh["primitives"])
            mats = [gj["materials"][p["material"]]["name"] for p in mesh["primitives"] if "material" in p]
            info = f" mesh={mesh['name']} verts={vc} tris={tc} materials={mats}"
        ex = n.get("extras", {})
        ex_s = {k: (v if not isinstance(v, list) else f"[{len(v)} paths]") for k, v in ex.items()}
        t = [round(v, 4) for v in n.get("translation", [0, 0, 0])]
        rot = n.get("rotation")
        print(f"  {'  ' * depth}{n.get('name')}  t={t}{' rot=' + str(rot) if rot else ''}{info}"
              f"{'  extras=' + json.dumps(ex_s) if ex_s else ''}")
        for c in n.get("children", []):
            show(c, depth + 1)

    for r in roots:
        show(r, 0)

    # contract checks
    for name in LAYERS:
        if name not in names:
            errors.append(f"missing node {name}")
            continue
        i = names.index(name)
        if i not in roots:
            errors.append(f"{name} is not a top-level node")
        ex = nodes[i].get("extras", {})
        if not isinstance(ex.get("explode"), (int, float)):
            errors.append(f"{name} has no numeric extras.explode")
    for child, par in CHILDREN.items():
        if child not in names:
            errors.append(f"missing node {child}")
            continue
        ci = names.index(child)
        if ci not in parent or names[parent[ci]] != par:
            errors.append(f"{child} is not a child of {par}")
        if "mesh" in nodes[ci]:
            prims = gj["meshes"][nodes[ci]["mesh"]]["primitives"]
            want = "msg" if child.startswith("msg_") else ("lamp" if child == "status_lamp" else None)
            if want and [gj["materials"][p["material"]]["name"] for p in prims] != [want]:
                errors.append(f"{child} should have exactly one primitive with material {want}")
    if "rotor" in names and nodes[names.index("rotor")].get("rotation"):
        errors.append("rotor has a rotation; its spin axis must be local +Y")

    # bounding boxes from the vertex buffers
    def bbox(explode_factor):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        offsets = {}
        for name in LAYERS:
            if name in names:
                offsets[names.index(name)] = nodes[names.index(name)].get("extras", {}).get("explode", 0.0)

        def w2(i, pm):
            m = trs(nodes[i])
            if i in offsets:
                m[1, 3] += explode_factor * offsets[i]
            wm = pm @ m
            if "mesh" in nodes[i]:
                for p in gj["meshes"][nodes[i]["mesh"]]["primitives"]:
                    pos = accessor(gj, bin_, p["attributes"]["POSITION"]).astype(float)
                    wp = pos @ wm[:3, :3].T + wm[:3, 3]
                    lo[:] = np.minimum(lo, wp.min(0))
                    hi[:] = np.maximum(hi, wp.max(0))
            for c in nodes[i].get("children", []):
                w2(c, wm)

        for r in roots:
            w2(r, np.eye(4))
        return lo, hi

    out = {}
    for label, f in (("assembled", 0.0), ("exploded", 1.0)):
        lo, hi = bbox(f)
        size3 = hi - lo
        out[label] = dict(min=[round(float(v), 4) for v in lo], max=[round(float(v), 4) for v in hi],
                          size=[round(float(v), 4) for v in size3])
        print(f"\nbbox {label:9s} min={out[label]['min']} max={out[label]['max']} size(x,y,z)={out[label]['size']}")
    tv = sum(gj["accessors"][p["attributes"]["POSITION"]]["count"] for m in gj["meshes"] for p in m["primitives"])
    tt = sum(gj["accessors"][p["indices"]]["count"] // 3 for m in gj["meshes"] for p in m["primitives"])
    drawn = sum(gj["accessors"][p["indices"]]["count"] // 3 for n in nodes if "mesh" in n
                for p in gj["meshes"][n["mesh"]]["primitives"])
    print(f"unique geometry: {tv} vertices, {tt} triangles, {len(gj['meshes'])} meshes; drawn: {drawn} triangles, "
          f"{sum(len(gj['meshes'][n['mesh']]['primitives']) for n in nodes if 'mesh' in n)} primitives")
    if tt > TRI_BUDGET:
        errors.append(f"{tt} unique triangles exceeds the {TRI_BUDGET} budget")

    # surfacing contract: one unique UV set on every primitive, inside the texture
    lo_uv, hi_uv = np.full(2, np.inf), np.full(2, -np.inf)
    for m in gj["meshes"]:
        for p in m["primitives"]:
            if set(p["attributes"]) != {"POSITION", "NORMAL", "TEXCOORD_0"}:
                errors.append(f"{m['name']}: attributes {sorted(p['attributes'])}, expected POSITION, NORMAL, TEXCOORD_0")
                continue
            uv = accessor(gj, bin_, p["attributes"]["TEXCOORD_0"])
            lo_uv, hi_uv = np.minimum(lo_uv, uv.min(0)), np.maximum(hi_uv, uv.max(0))
            nrm = accessor(gj, bin_, p["attributes"]["NORMAL"])
            if abs(np.linalg.norm(nrm, axis=1) - 1.0).max() > 0.02:
                errors.append(f"{m['name']}: normals are not unit length after decoding")
    print(f"mask UVs: min={np.round(lo_uv, 4).tolist()} max={np.round(hi_uv, 4).tolist()}")
    if lo_uv.min() < 0.0 or hi_uv.max() > 1.0:
        errors.append("mask UVs leave the 0..1 square")
    return errors, out, (gj, bin_)


def blender_reimport(gj, bin_):
    import bpy  # fresh interpreter -> fresh bpy session

    errors = []
    plain = Path(tempfile.mkdtemp(prefix="instrument-verify-")) / "decoded.glb"
    write_plain(gj, bin_, plain)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(plain))
    objs = {o.name: o for o in bpy.context.scene.objects}
    print("\nre-imported in a fresh bpy session (Blender Z-up):")

    def show(o, depth):
        props = {k: (o[k] if not hasattr(o[k], "__len__") or isinstance(o[k], str) else f"<{len(o[k])} items>")
                 for k in o.keys()}
        mats = [m.name for m in o.data.materials] if o.type == "MESH" else []
        print(f"  {'  ' * depth}{o.name} [{o.type}] loc={[round(v, 4) for v in o.location]} "
              f"mats={mats} props={props}")
        for c in sorted(o.children, key=lambda c: c.name):
            show(c, depth + 1)

    for o in sorted((o for o in objs.values() if o.parent is None), key=lambda o: o.name):
        show(o, 0)
    for name in LAYERS + list(CHILDREN):
        if name not in objs:
            errors.append(f"[bpy] missing object {name}")
    for child, par in CHILDREN.items():
        if child in objs and (objs[child].parent is None or objs[child].parent.name != par):
            errors.append(f"[bpy] {child} parent is not {par}")
    for name in LAYERS:
        if name in objs and "explode" not in objs[name].keys():
            errors.append(f"[bpy] {name} lost its explode property")
    mats = {m.name for m in bpy.data.materials}
    for req in REQUIRED_MATERIALS:
        if req not in mats:
            errors.append(f"[bpy] missing material {req}")
    if "rotor" in objs:
        r = objs["rotor"]
        print(f"  rotor local rotation (quat) {tuple(round(v, 5) for v in r.rotation_quaternion)}  "
              f"-> spin axis = local Z in Blender = local Y in glTF")
    print(f"  materials in file: {sorted(mats)}")
    return errors


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    errors, _, parsed = gltf_report(path)
    errors += blender_reimport(*parsed)
    print()
    if errors:
        print("VERIFY FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("VERIFY OK: names, hierarchy, explode extras, materials (msg, lamp), meshopt + quantized glTF decodes, "
          "mask UVs, textures present, triangle and download budgets.")


if __name__ == "__main__":
    main()
