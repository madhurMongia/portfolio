import * as THREE from 'three';

/*
 * Shared pieces for the world's object modules: the shared interface types (so the world's own
 * declarations stay compatible), the palette, a seeded
 * RNG, the machined material set that matches the hero instrument (blender/README.md), a
 * "turned metal" finish for lathe parts, and the point-sprite helpers used by every particle layer.
 */

export interface WorldFrame {
  t: number;
  dt: number;
  scroll: number;
  station: string;
  local: number;
  stations: Record<string, number>;
  pointer: { x: number; y: number };
  reduced: boolean;
  quality: 'low' | 'high';
  /** Smoothed scroll velocity, viewports per second, signed. */
  velocity?: number;
  /** Journey position (0 = hero, 1 = the gate, 2 = pipeline ... 9 = contact). */
  v?: number;
  /** The flight being flown (0 = hero to gate ... 8 = about to contact) and how far along it. */
  leg?: number;
  p?: number;
  /** The camera's world position (read only). */
  camera?: { x: number; y: number; z: number };
}

export interface WorldObject {
  group: THREE.Object3D;
  update(f: WorldFrame): void;
  dispose(): void;
}

export interface ObjectOptions {
  quality: 'low' | 'high';
  reduced: boolean;
  seed?: number;
}

export const PALETTE = {
  bench: '#0A1D1E',
  petrol: '#102B2C',
  petrol2: '#16393A',
  teal: '#2F5856',
  silver: '#BFC9C2',
  porcelain: '#EDF1E8',
  brass: '#C8AD71',
  red: '#AF6358',
  ink: '#16292A',
} as const;

export const TAU = Math.PI * 2;

/** Linear-space colour from a palette hex, optionally scaled (for additive glow). */
export const lin = (hex: string, k = 1) => new THREE.Color(hex).multiplyScalar(k);

/** mulberry32: small, fast, deterministic. */
export function rng(seed: number) {
  let a = seed >>> 0 || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal from a uniform source (Box-Muller). */
export function gauss(r: () => number) {
  const u = Math.max(1e-9, r());
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * v);
}

export const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth = (e0: number, e1: number, x: number) => {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};
/** Frame-rate independent exponential approach. */
export const damp = (cur: number, target: number, lambda: number, dt: number) =>
  lerp(cur, target, 1 - Math.exp(-lambda * dt));
export const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/* ------------------------------------------------------------------------------------------ */
/* Machined materials                                                                          */
/* ------------------------------------------------------------------------------------------ */

export interface Machined {
  petrol: THREE.MeshStandardMaterial;
  petrolTurned: THREE.MeshStandardMaterial;
  porcelain: THREE.MeshStandardMaterial;
  teal: THREE.MeshStandardMaterial;
  silver: THREE.MeshStandardMaterial;
  silverTurned: THREE.MeshStandardMaterial;
  brass: THREE.MeshStandardMaterial;
  brassTurned: THREE.MeshStandardMaterial;
  ink: THREE.MeshStandardMaterial;
  all: THREE.Material[];
}

/**
 * The instrument's material set (blender/README.md "Materials"), lifted for large parts: a thin
 * clear coat on anodised petrol and glazed porcelain, brushed silver and satin brass. On `high`
 * these are physical materials; `low` uses standard ones. All rely on `scene.environment`.
 */
export function machined(quality: 'low' | 'high', fx: Effects = {}): Machined {
  const high = quality === 'high';
  const mk = (p: THREE.MeshPhysicalMaterialParameters) => {
    if (high) return new THREE.MeshPhysicalMaterial(p);
    const { clearcoat: _c, clearcoatRoughness: _r, ...rest } = p;
    return new THREE.MeshStandardMaterial(rest as THREE.MeshStandardMaterialParameters);
  };
  const petrol = mk({ color: PALETTE.petrol, metalness: 0.4, roughness: 0.36, clearcoat: 0.4, clearcoatRoughness: 0.3, envMapIntensity: 0.75 });
  const petrolTurned = mk({ color: PALETTE.petrol, metalness: 0.45, roughness: 0.32, clearcoat: 0.4, clearcoatRoughness: 0.28, envMapIntensity: 0.85 });
  const porcelain = mk({ color: PALETTE.porcelain, metalness: 0, roughness: 0.46, clearcoat: 0.25, clearcoatRoughness: 0.4, envMapIntensity: 0.5 });
  const teal = mk({ color: PALETTE.teal, metalness: 0.35, roughness: 0.38, clearcoat: 0.3, clearcoatRoughness: 0.3, envMapIntensity: 0.8 });
  const silver = mk({ color: PALETTE.silver, metalness: 1, roughness: 0.32, envMapIntensity: 1.2 });
  const silverTurned = mk({ color: PALETTE.silver, metalness: 1, roughness: 0.28, envMapIntensity: 1.3 });
  const brass = mk({ color: PALETTE.brass, metalness: 1, roughness: 0.34, envMapIntensity: 1.35 });
  const brassTurned = mk({ color: PALETTE.brass, metalness: 1, roughness: 0.3, envMapIntensity: 1.4 });
  const ink = new THREE.MeshStandardMaterial({ color: PALETTE.ink, metalness: 0, roughness: 0.55 });
  const axis = fx.turnAxis ?? 'z';
  patch(petrol, fx);
  // Glazed porcelain is not turned on a lathe: no grooves (they drew arcs across keycaps and bezels).
  patch(porcelain, fx);
  patch(teal, fx);
  patch(silver, fx);
  patch(brass, fx);
  patch(ink, fx);
  patch(petrolTurned, { ...fx, turned: { axis, freq: 90, amount: 0.1 } });
  patch(silverTurned, { ...fx, turned: { axis, freq: 140, amount: 0.16 } });
  patch(brassTurned, { ...fx, turned: { axis, freq: 160, amount: 0.14 } });
  return {
    petrol,
    petrolTurned,
    porcelain,
    teal,
    silver,
    silverTurned,
    brass,
    brassTurned,
    ink,
    all: [petrol, petrolTurned, porcelain, teal, silver, silverTurned, brass, brassTurned, ink],
  };
}

/** Per-object effect uniforms shared by every material of that object. */
export interface Effects {
  /** Grey-to-colour mix for hover/focus emphasis (1 = full colour). */
  emphasis?: { value: number };
  /** World-space scroll-velocity wave: `y += sin(x * 0.6 + t * 2) * v * 0.12`, clamped. */
  wave?: { velocity: { value: number }; time: { value: number } };
  turnAxis?: 'y' | 'z';
  turned?: { axis: 'y' | 'z'; freq: number; amount: number };
}

/** GLSL for emphasis: `col = mix(lum * 0.55, col, uMix)`. */
export const EMPH_GLSL = /* glsl */ `
uniform float uMix;
vec3 emph(vec3 c) {
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  return mix(vec3(l * 0.55), c, uMix);
}
`;

/** GLSL for the velocity wave on a world-space position. */
export const WAVE_GLSL = /* glsl */ `
uniform float uVelocity;
uniform float uWaveTime;
float waveY(vec3 wp) {
  return clamp(sin(wp.x * 0.6 + uWaveTime * 2.0) * uVelocity * 0.12, -0.5, 0.5);
}
`;

/**
 * One onBeforeCompile for the machined materials: emphasis, the velocity wave, and a
 * lathe-turned finish (concentric micro-grooves round a local axis: the normal tilts along the
 * radius with a high-frequency sine and roughness follows, so highlights break into fine rings
 * the way a turned face catches a lamp).
 */
export function patch(m: THREE.MeshStandardMaterial, fx: Effects) {
  const t = fx.turned;
  const key = `fx-${fx.emphasis ? 'e' : ''}${fx.wave ? 'w' : ''}${t ? `t${t.axis}` : ''}`;
  if (key === 'fx-') return;
  const turnFreq = t ? { value: t.freq } : null;
  const turnAmt = t ? { value: t.amount } : null;
  m.onBeforeCompile = (s) => {
    if (fx.emphasis) {
      s.uniforms.uMix = fx.emphasis;
      s.fragmentShader = s.fragmentShader
        .replace('#include <common>', `#include <common>\n${EMPH_GLSL}`)
        .replace('#include <tonemapping_fragment>', 'gl_FragColor.rgb = emph(gl_FragColor.rgb);\n#include <tonemapping_fragment>');
    }
    if (fx.wave) {
      s.uniforms.uVelocity = fx.wave.velocity;
      s.uniforms.uWaveTime = fx.wave.time;
      // Displace in world space after projection setup, so instanced parts (whatever their
      // instance scale) move exactly with the meshes they belong to.
      s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\n${WAVE_GLSL}`).replace(
        '#include <project_vertex>',
        `#include <project_vertex>
  {
    vec4 waveP = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
    waveP = instanceMatrix * waveP;
    #endif
    waveP = modelMatrix * waveP;
    mvPosition.xyz += (viewMatrix * vec4(0.0, waveY(waveP.xyz), 0.0, 0.0)).xyz;
    gl_Position = projectionMatrix * mvPosition;
  }`,
      );
    }
    if (t && turnFreq && turnAmt) {
      s.uniforms.uTurnFreq = turnFreq;
      s.uniforms.uTurnAmt = turnAmt;
      const radial = t.axis === 'z' ? 'vec3(position.xy, 0.0)' : 'vec3(position.x, 0.0, position.z)';
      const rad = t.axis === 'z' ? 'length(vTurnPos.xy)' : 'length(vTurnPos.xz)';
      s.vertexShader = s.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vTurnPos;\nvarying vec3 vTurnRad;')
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>\nvTurnPos = position;\nvTurnRad = normalize(normalMatrix * (${radial} + vec3(1e-5)));`,
        );
      s.fragmentShader = s.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform float uTurnFreq;\nuniform float uTurnAmt;\nvarying vec3 vTurnPos;\nvarying vec3 vTurnRad;')
        .replace(
          '#include <normal_fragment_maps>',
          `#include <normal_fragment_maps>
  float turnR = ${rad};
  float turnG = sin(turnR * uTurnFreq) + 0.5 * sin(turnR * (uTurnFreq * 2.71) + 1.3);
  normal = normalize(normal + vTurnRad * turnG * uTurnAmt);`,
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `#include <roughnessmap_fragment>
  roughnessFactor = clamp(roughnessFactor * (1.0 + 0.18 * sin(${rad} * (uTurnFreq * 0.5))), 0.04, 1.0);`,
        );
    }
  };
  m.customProgramCacheKey = () => key;
}

/* ------------------------------------------------------------------------------------------ */
/* Point sprites                                                                               */
/* ------------------------------------------------------------------------------------------ */

const _size = new THREE.Vector2();

/** Keeps a `uViewH` uniform at the drawing-buffer height (or the bound render target's). */
export function trackViewport(obj: THREE.Object3D, u: { value: number }) {
  obj.onBeforeRender = (renderer) => {
    const rt = renderer.getRenderTarget();
    u.value = rt ? rt.height : renderer.getDrawingBufferSize(_size).y;
  };
}

/**
 * GLSL helpers for size-attenuated sprites in world units. Sub-two-pixel sprites are held at two
 * pixels and dimmed by their area instead, so distant points fade rather than shimmer.
 */
export const SPRITE_VERT = /* glsl */ `
uniform float uViewH;
float spritePx(float worldSize, float depth) {
  return worldSize * projectionMatrix[1][1] * 0.5 * uViewH / max(depth, 0.05);
}
float spriteEnergy(inout float px) {
  float e = 1.0;
  if (px < 2.0) { e = max(px * px * 0.25, 0.0); px = 2.0; }
  return e;
}
`;

/** A crisp bead: hot core, soft shoulder. Returns intensity; discards outside the disc. */
export const SPRITE_FRAG = /* glsl */ `
float bead(vec2 pc, float hard) {
  vec2 p = pc * 2.0 - 1.0;
  float d = dot(p, p);
  if (d > 1.0) discard;
  float core = exp(-d * hard);
  float halo = exp(-d * 3.0) * 0.28;
  return (core + halo) * (1.0 - d);
}
`;

/**
 * Scene fog for additive layers, evaluated in the vertex shader: lights fade to black (additive
 * black is the fog), and cut through haze further than surfaces (`uFogSoft` < 1).
 */
export const FOG_GLSL = /* glsl */ `
#ifdef USE_FOG
uniform float fogDensity;
uniform float fogNear;
uniform float fogFar;
#endif
uniform float uFogSoft;
float fogKeep(float depth) {
#ifdef USE_FOG
  #ifdef FOG_EXP2
  float fk = fogDensity * uFogSoft * depth;
  return exp(-fk * fk);
  #else
  return 1.0 - smoothstep(fogNear, fogFar, depth * uFogSoft);
  #endif
#else
  return 1.0;
#endif
}
`;

/**
 * Shared settings for additive glow layers. They take the scene's fog (softened) and the
 * object's emphasis uniform, so `uMix`, `uFogSoft` and the three fog uniforms always exist.
 */
export function additive(params: THREE.ShaderMaterialParameters & { emphasis?: { value: number }; fogSoft?: number }) {
  const { emphasis, fogSoft, uniforms, ...rest } = params;
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    fog: true,
    ...rest,
    uniforms: {
      ...THREE.UniformsUtils.clone(THREE.UniformsLib.fog),
      uFogSoft: { value: fogSoft ?? 0.6 },
      uMix: emphasis ?? { value: 1 },
      ...uniforms,
    },
  });
}

/** Disposes every geometry and material under `root` once. */
export function disposeTree(root: THREE.Object3D, extra: { dispose(): void }[] = []) {
  const geos = new Set<THREE.BufferGeometry>();
  const mats = new Set<THREE.Material>();
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    if ((o as THREE.InstancedMesh).isInstancedMesh) (o as THREE.InstancedMesh).dispose();
    if (m.geometry) geos.add(m.geometry);
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => mats.add(x));
    else if (mat) mats.add(mat);
  });
  geos.forEach((g) => g.dispose());
  mats.forEach((m) => m.dispose());
  extra.forEach((e) => e.dispose());
}

/* ------------------------------------------------------------------------------------------ */
/* Profiles                                                                                    */
/* ------------------------------------------------------------------------------------------ */

/**
 * A rounded-rectangle cross-section for LatheGeometry, as (radius, height) points in the order
 * that gives outward normals. `f` is the fillet radius; `seg` points per fillet.
 */
export function ringProfile(r0: number, r1: number, h0: number, h1: number, f: number, seg = 4) {
  const pts: THREE.Vector2[] = [];
  const corner = (cx: number, cy: number, a0: number) => {
    for (let i = 0; i <= seg; i++) {
      const a = a0 + (i / seg) * (Math.PI / 2);
      pts.push(new THREE.Vector2(cx + Math.cos(a) * f, cy + Math.sin(a) * f));
    }
  };
  // Lathe revolves (x = radius, y = height). Walk: inner-bottom -> outer-bottom -> outer-top ->
  // inner-top -> back to start, so the surface normals point out of the solid.
  corner(r0 + f, h0 + f, Math.PI); // inner bottom (180..270)
  corner(r1 - f, h0 + f, -Math.PI / 2); // outer bottom (270..360)
  corner(r1 - f, h1 - f, 0); // outer top (0..90)
  corner(r0 + f, h1 - f, Math.PI / 2); // inner top (90..180)
  pts.push(pts[0].clone());
  return pts;
}

/** Lathe a ring profile around Y, then (optionally) turn it to face +Z. */
export function latheRing(
  r0: number,
  r1: number,
  h0: number,
  h1: number,
  f: number,
  segments: number,
  faceZ: boolean,
  filletSeg = 4,
) {
  const g = new THREE.LatheGeometry(ringProfile(r0, r1, h0, h1, f, filletSeg), segments);
  if (faceZ) g.rotateX(Math.PI / 2);
  return g;
}

interface PresenceSlot {
  uniforms: Record<string, THREE.IUniform>;
  shaders: { uniforms: Record<string, THREE.IUniform> }[];
}
const presenceSlots = new WeakMap<THREE.Material, PresenceSlot>();

/** Registers a material whose shader already applies `uHere`/`uHereRoom`, avoiding recompilation in `bindPresence`. */
export function registerPresence(m: THREE.Material, uniforms: Record<string, THREE.IUniform>): PresenceSlot {
  const slot: PresenceSlot = { uniforms, shaders: [] };
  presenceSlots.set(m, slot);
  return slot;
}

/** Shares a parent material's built-in presence hook with a cloned material. */
export function sharePresence(src: THREE.Material, dst: THREE.Material) {
  const slot = presenceSlots.get(src);
  if (slot) presenceSlots.set(dst, slot);
}

/**
 * Presence. An object that comes into the journey must not switch on: every material under
 * `root` gets one more uniform, `uHere` (0 = not here, 1 = here), applied last in its fragment
 * shader. Solid surfaces come out of the room's own colour, as if out of the fog; additive
 * light is scaled; blended surfaces fade. It works on any material whose fragment shader ends
 * with main()'s closing brace (three's own all do), so modules need to know nothing about it.
 * Safe to call again later: materials already bound are skipped.
 */
export function bindPresence(root: THREE.Object3D, here: { value: number }, room: THREE.Color) {
  const fog = { value: room };
  const END = /\}\s*$/;
  root.traverse((n) => {
    const held = (n as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
    if (!held) return;
    for (const m of Array.isArray(held) ? held : [held]) {
      if (m.userData.here || (m as THREE.RawShaderMaterial).isRawShaderMaterial) continue;
      m.userData.here = true;
      const slot = presenceSlots.get(m);
      if (slot) {
        slot.uniforms.uHere = here;
        slot.uniforms.uHereRoom = fog;
        for (const sh of slot.shaders) {
          sh.uniforms.uHere = here;
          sh.uniforms.uHereRoom = fog;
        }
        continue;
      }
      const mode = m.blending === THREE.AdditiveBlending ? 'a' : m.transparent ? 't' : 'o';
      const last =
        mode === 'a'
          ? 'gl_FragColor.rgb *= uHere;'
          : mode === 't'
            ? 'gl_FragColor.a *= uHere;'
            : 'gl_FragColor.rgb = mix(uHereRoom, gl_FragColor.rgb, uHere);';
      const add = (src: string) => (END.test(src) ? `uniform float uHere;\nuniform vec3 uHereRoom;\n${src.replace(END, `\t${last}\n}\n`)}` : src);
      const custom = m as THREE.ShaderMaterial;
      if (custom.isShaderMaterial) {
        custom.uniforms.uHere = here;
        custom.uniforms.uHereRoom = fog;
        custom.fragmentShader = add(custom.fragmentShader);
      } else {
        const before = m.onBeforeCompile;
        const key = m.customProgramCacheKey();
        m.onBeforeCompile = (s, r) => {
          before.call(m, s, r);
          s.uniforms.uHere = here;
          s.uniforms.uHereRoom = fog;
          s.fragmentShader = add(s.fragmentShader);
        };
        m.customProgramCacheKey = () => `${key}|here-${mode}`;
      }
      m.needsUpdate = true;
    }
  });
}

function dropCpuBuffer(this: THREE.BufferAttribute) {
  (this as unknown as { array: ArrayLike<number> | null }).array = null;
}

/**
 * Precomputes bounding spheres and attaches a one-shot onUpload hook to immutable static
 * vertex/index BufferAttributes so CPU TypedArrays are freed right after gl.bufferData().
 * Geometries marked `userData.dynamicCpu = true` and instanced/interleaved/dynamic attributes are skipped.
 */
export function releaseStaticGeometry(root: THREE.Object3D): void {
  const geos = new Set<THREE.BufferGeometry>();
  root.traverse((obj) => {
    const g = (obj as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    if (!g || g.userData.dynamicCpu || g.userData.cpuReleased) return;
    if (!g.boundingSphere && g.getAttribute('position')?.array) g.computeBoundingSphere();
    geos.add(g);
  });
  for (const g of geos) {
    g.userData.cpuReleased = true;
    const idx = g.getIndex();
    if (idx && idx.usage === THREE.StaticDrawUsage && idx.array) {
      idx.onUpload(dropCpuBuffer);
    }
    for (const attr of Object.values(g.attributes)) {
      if (
        attr instanceof THREE.BufferAttribute &&
        !(attr instanceof THREE.InstancedBufferAttribute) &&
        attr.usage === THREE.StaticDrawUsage &&
        attr.array
      ) {
        attr.onUpload(dropCpuBuffer);
      }
    }
  }
}
