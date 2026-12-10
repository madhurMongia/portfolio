import * as THREE from 'three';
import { MeshSurfaceSampler } from 'three/examples/jsm/math/MeshSurfaceSampler.js';
import {
  EMPH_GLSL,
  FOG_GLSL,
  PALETTE,
  SPRITE_FRAG,
  SPRITE_VERT,
  TAU,
  WAVE_GLSL,
  additive,
  clamp01,
  damp,
  disposeTree,
  easeInOut,
  latheRing,
  lerp,
  lin,
  patch,
  rng,
  smooth,
  trackViewport,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';
import { loadSurfaced } from './surface';

/*
 * Proof of Humanity on two chains: two machined registry towers (Ethereum on the left, Gnosis on
 * the right), four tiers each (submitted, vouched, challenge period, registered), joined at the
 * registered tier by a lattice bridge. Illustrative identity tokens (small bobbins, no faces)
 * rise through the tiers; some are challenged and fall away in red; registered ones cross the
 * bridge to the other chain as brass light. Every token's state is a pure function of time
 * (a 20 s loop), so the scene is deterministic and loops forever.
 *
 * The solids are a Blender model (blender/build_chains.py: models/chains.glb, one tower, the
 * bridge and a token) wearing the baked finishes of ./surface. One tower is drawn twice; what is
 * not turned on a tower's axis is merged per finish, so the solids are nine draw calls and the
 * tokens a tenth. The lights (token glow, the bridge's channel, the challenge sweep) and both
 * flight handovers are this module's own.
 *
 * Local origin: midway between the towers, at mid-height. Extent about 10.2 x 6.1 x 3.4 m.
 * Recommended: scale 1 (or fit to ~2 m), station `registry`, seen from the front, slightly above.
 */

export interface Chains extends WorldObject {
  setVelocity(v: number): void;
  setEmphasis(e: number): void;
  /**
   * A foreground wipe for the flight in: fragments right of screen fraction `x` (0 left edge,
   * 1 right edge) are held back; with `side` -1, those left of it. `setWipe(2)` (the default)
   * switches it off.
   */
  setWipe(x: number, side?: 1 | -1): void;
}

const PERIOD = 20;
/** The registry's place on the journey (frame.v): the flight in is 3..4, the flight out 4..5. */
const REGISTRY_AT = 4;
const TIER_Y = [-1.55, -0.45, 0.65, 1.75];
const TOWER_X = 3.4;
const BRIDGE = new THREE.CatmullRomCurve3(
  [
    new THREE.Vector3(-TOWER_X + 1.42, TIER_Y[3] + 0.22, 0),
    new THREE.Vector3(-1.25, TIER_Y[3] + 0.95, 0),
    new THREE.Vector3(0, TIER_Y[3] + 1.25, 0),
    new THREE.Vector3(1.25, TIER_Y[3] + 0.95, 0),
    new THREE.Vector3(TOWER_X - 1.42, TIER_Y[3] + 0.22, 0),
  ],
  false,
  'centripetal',
);

const offsetCurve = (dz: number, dy: number) =>
  new THREE.CatmullRomCurve3(BRIDGE.points.map((p) => p.clone().add(new THREE.Vector3(0, dy, dz))), false, 'centripetal');

/* ------------------------------------------------------------------------------------------ */
/* The towers' masses, for the surface sampler                                                 */
/* ------------------------------------------------------------------------------------------ */

/**
 * `count` points on the registry's surfaces (both towers, their columns and the bridge rails),
 * spread by area, in the chains' local frame. Deterministic for a seed: the duplicate finder
 * starts its 5,740 points here when the towers come apart. It runs before the model has loaded
 * (and without it), so it samples the model's main masses, described again here: plinth,
 * spindle, crown, the four tier rings with their bearing housings, the three columns outside
 * them, the bridge's rails and lower chords.
 */
export function sampleTowerSurface(count: number, seed = 404): Float32Array {
  const parts: THREE.BufferGeometry[] = [];
  const m4 = new THREE.Matrix4();
  const place = (g: THREE.BufferGeometry, x = 0, y = 0, z = 0) => {
    const c = g.index ? g.toNonIndexed() : g.clone();
    c.applyMatrix4(m4.makeTranslation(x, y, z));
    parts.push(c);
  };
  const plinth = latheRing(0.3, 1.7, -2.75, -2.45, 0.05, 16, false, 1);
  const spindle = new THREE.CylinderGeometry(0.22, 0.22, 4.8, 10, 1, true);
  const crown = latheRing(0, 0.5, 2.42, 2.63, 0.05, 16, false, 1);
  const tier = latheRing(0.39, 1.43, -0.13, 0.13, 0.05, 16, false, 1);
  const housing = latheRing(0.24, 0.455, -0.2, 0.26, 0.02, 10, false, 1);
  const column = new THREE.CylinderGeometry(0.05, 0.05, 4.4, 6, 1, true);
  const own: THREE.BufferGeometry[] = [plinth, spindle, crown, tier, housing, column];
  for (const x of [-TOWER_X, TOWER_X]) {
    place(plinth, x);
    place(spindle, x, 0.05);
    place(crown, x);
    for (const y of TIER_Y) {
      place(tier, x, y);
      place(housing, x, y);
    }
    for (let i = 0; i < 3; i++) {
      const a = (i / 3) * TAU + Math.PI / 6;
      place(column, x + Math.cos(a) * 1.5, -0.25, Math.sin(a) * 1.5);
    }
  }
  for (const [dz, dy, r] of [[-0.22, 0, 0.05], [0.22, 0, 0.05], [-0.22, -0.3, 0.03], [0.22, -0.3, 0.03]]) {
    const tube = new THREE.TubeGeometry(offsetCurve(dz, dy), 24, r, 6);
    own.push(tube);
    place(tube);
  }
  let n = 0;
  for (const g of parts) n += g.getAttribute('position').count;
  const pos = new Float32Array(n * 3);
  let o = 0;
  for (const g of parts) {
    pos.set(g.getAttribute('position').array as Float32Array, o);
    o += g.getAttribute('position').count * 3;
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  // The typings lag the class: setRandomGenerator exists (three r187) and makes it deterministic.
  const sampler = new MeshSurfaceSampler(new THREE.Mesh(merged)) as MeshSurfaceSampler & {
    setRandomGenerator(r: () => number): MeshSurfaceSampler;
  };
  sampler.setRandomGenerator(rng(seed)).build();
  const out = new Float32Array(count * 3);
  const p = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    sampler.sample(p);
    out[i * 3] = p.x;
    out[i * 3 + 1] = p.y;
    out[i * 3 + 2] = p.z;
  }
  [...parts, ...own, merged].forEach((g) => g.dispose());
  return out;
}

interface Piece {
  geo: THREE.BufferGeometry;
  at: THREE.Matrix4;
}

/** Several of the model's primitives as one plain geometry, each moved to its place first. */
function mergePieces(pieces: Piece[]) {
  let nv = 0;
  let ni = 0;
  for (const p of pieces) {
    nv += p.geo.getAttribute('position').count;
    ni += p.geo.index!.count;
  }
  const pos = new Float32Array(nv * 3);
  const nor = new Float32Array(nv * 3);
  const uv = new Float32Array(nv * 2);
  const idx = nv > 65535 ? new Uint32Array(ni) : new Uint16Array(ni);
  const v = new THREE.Vector3();
  const n3 = new THREE.Matrix3();
  let vo = 0;
  let io = 0;
  for (const { geo, at } of pieces) {
    // The file's attributes are quantised (and interleaved): read them through their accessors.
    const P = geo.getAttribute('position');
    const N = geo.getAttribute('normal');
    const U = geo.getAttribute('uv');
    const I = geo.index!;
    n3.getNormalMatrix(at);
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i).applyMatrix4(at).toArray(pos, (vo + i) * 3);
      v.fromBufferAttribute(N, i).applyMatrix3(n3).normalize().toArray(nor, (vo + i) * 3);
      uv[(vo + i) * 2] = U.getX(i);
      uv[(vo + i) * 2 + 1] = U.getY(i);
    }
    for (let i = 0; i < I.count; i++) idx[io + i] = I.getX(i) + vo;
    vo += P.count;
    io += I.count;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}

/* ------------------------------------------------------------------------------------------ */
/* Handovers: built by the bead front on the way in, taken apart into points on the way out    */
/* ------------------------------------------------------------------------------------------ */

/**
 * The flight in (recovery to registry, position p): which tower the bead front reaches first
 * (+1 = the Gnosis tower at +x, whose plate the hall's brass floor trace runs into), when its
 * plinth appears, how much later each stage above it follows, and when the second tower starts.
 * The bridge draws across from the first tower over the last 0.14.
 */
export const BUILD = { first: 1, t0: 0.55, stage: 0.024, second: 0.14, each: 0.08, bridge: 0.86 } as const;

/** The flight out (registry to duplicates): the dissolve threshold at flight position p. */
export const dissolveAt = (p: number) => (p <= 0 ? -1 : lerp(-0.02, 1.02, clamp01((p - 0.05) / 0.5)));
/** ...and the flight position at which a surface point with that field value is released. */
export const releaseAt = (field: number) => 0.05 + (0.5 * (field + 0.02)) / 1.04;

const hash3 = (x: number, y: number, z: number) => {
  let h = (Math.imul(x, 0x8da6b343) ^ Math.imul(y, 0xd8163841) ^ Math.imul(z, 0xcb1ab31f)) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x2c1b3c6d) >>> 0;
  h ^= h >>> 12;
  h = Math.imul(h, 0x297a2d39) >>> 0;
  h ^= h >>> 15;
  return (h >>> 8) / 16777216;
};
const fr = Math.fround;
/** Value noise on an integer lattice; the same arithmetic as `chVn` in the shader. */
function vnoise(x: number, y: number, z: number) {
  x = fr(x + 64);
  y = fr(y + 64);
  z = fr(z + 64);
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  let fx = x - ix;
  let fy = y - iy;
  let fz = z - iz;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  fz = fz * fz * (3 - 2 * fz);
  const at = (dx: number, dy: number, dz: number) => hash3(ix + dx, iy + dy, iz + dz);
  const x00 = lerp(at(0, 0, 0), at(1, 0, 0), fx);
  const x10 = lerp(at(0, 1, 0), at(1, 1, 0), fx);
  const x01 = lerp(at(0, 0, 1), at(1, 0, 1), fx);
  const x11 = lerp(at(0, 1, 1), at(1, 1, 1), fx);
  return lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz);
}
/**
 * The dissolve field at a point in the chains' frame, 0..1: noise, leaning on height so the
 * crowns go first and the plinths last. A fragment is gone once the threshold passes its value.
 */
export function dissolveField(x: number, y: number, z: number) {
  const n = 0.7 * vnoise(x * 1.5, y * 1.5, z * 1.5) + 0.3 * vnoise(x * 4.1, y * 4.1, z * 4.1);
  return 0.6 * n + 0.4 * clamp01((3.2 - y) / 6);
}

const f3 = (n: number) => n.toFixed(3);
/** Stage of the build-on for a point in the chains' frame: x = arrived 0..1, y = 1 on the bridge. */
const CH_STAGE = /* glsl */ `
uniform float uChBuild;
vec2 chStage(vec3 p) {
  if (uChBuild > 0.9999) return vec2(1.0, 0.0);
  if (abs(p.x) < 1.99 && p.y > 1.5) {
    float u = 0.5 - ${f3(BUILD.first)} * p.x / 3.98;
    return vec2(smoothstep(0.0, 0.03, uChBuild - ${f3(BUILD.bridge)} - 0.11 * u), 1.0);
  }
  float second = step(p.x * ${f3(BUILD.first)}, 0.0);
  float s = p.y < -1.85 ? 0.0 : p.y > 2.3 ? 5.0 : min(4.0, 1.0 + floor((p.y + 1.85) / 1.1));
  float t = ${f3(BUILD.t0)} + second * ${f3(BUILD.second)} + s * ${f3(BUILD.stage)};
  return vec2(smoothstep(0.0, ${f3(BUILD.each)}, uChBuild - t), 0.0);
}`;

/** The bridge between the saddles (chains' frame): 1 at mid-span, 0 where it lands on the tiers. */
const CH_SPAN = /* glsl */ `
float chSpan(vec3 p) { return (1.0 - smoothstep(1.1, 1.96, abs(p.x))) * step(1.5, p.y); }`;

const CH_VERT_PARS = /* glsl */ `
uniform mat4 uChToLocal;
varying vec3 vChP;
varying vec3 vChS;
${WAVE_GLSL}
${CH_SPAN}
${CH_STAGE}`;

/**
 * After <project_vertex>: the position in the chains' frame, the drop into place, and the span's
 * flex with the scroll (the velocity wave, held at both saddles so the bridge never leaves them).
 */
const chVert = (rigid: boolean) => /* glsl */ `
  {
    vec4 chW = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
    chW = instanceMatrix * chW;
    #endif
    chW = modelMatrix * chW;
    vChP = (uChToLocal * chW).xyz;
    vChS = vChP;
    ${rigid ? /* glsl */ `#ifdef USE_INSTANCING
    vChS = (uChToLocal * (modelMatrix * (instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)))).xyz;
    #endif
    float chLift = 0.0;` : /* glsl */ `float chLift = waveY(chW.xyz) * chSpan(vChP);`}
    vec2 chSt = chStage(vChS);
    if (chSt.x < 0.9999 && chSt.y < 0.5) {
      float chUp = 1.0 - chSt.x;
      chLift += 0.4 * chUp * chUp;
    }
    if (chLift != 0.0) {
      mvPosition.xyz += (viewMatrix * vec4(0.0, chLift, 0.0, 0.0)).xyz;
      gl_Position = projectionMatrix * mvPosition;
    }
  }`;

const chFragPars = (high: boolean) => /* glsl */ `
uniform float uChThr;
uniform vec3 uChBrass;
uniform vec3 uChWipe; // screen fraction, drawing-buffer width, side
varying vec3 vChP;
varying vec3 vChS;
${CH_STAGE}
float chIgn(vec2 f) { return fract(52.9829189 * fract(dot(f, vec2(0.06711056, 0.00583715)))); }
${high ? /* glsl */ `
float chHash(ivec3 c) {
  highp uint h = (uint(c.x) * 0x8da6b343u) ^ (uint(c.y) * 0xd8163841u) ^ (uint(c.z) * 0xcb1ab31fu);
  h ^= h >> 15u;
  h *= 0x2c1b3c6du;
  h ^= h >> 12u;
  h *= 0x297a2d39u;
  h ^= h >> 15u;
  return float(h >> 8u) / 16777216.0;
}
float chVn(vec3 p) {
  p += 64.0;
  ivec3 i = ivec3(floor(p));
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float x00 = mix(chHash(i), chHash(i + ivec3(1, 0, 0)), f.x);
  float x10 = mix(chHash(i + ivec3(0, 1, 0)), chHash(i + ivec3(1, 1, 0)), f.x);
  float x01 = mix(chHash(i + ivec3(0, 0, 1)), chHash(i + ivec3(1, 0, 1)), f.x);
  float x11 = mix(chHash(i + ivec3(0, 1, 1)), chHash(i + ivec3(1, 1, 1)), f.x);
  return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}
float chField(vec3 p) {
  float n = 0.7 * chVn(p * 1.5) + 0.3 * chVn(p * 4.1);
  return 0.6 * n + 0.4 * clamp((3.2 - p.y) / 6.0, 0.0, 1.0);
}` : ''}`;

/**
 * At the top of the fragment's main: the wipe, the build-on (the part condenses out of noise
 * with a brass edge; on low it is a plain dither) and the dissolve (the reverse, by `chField`).
 */
const chFrag = (high: boolean) => /* glsl */ `
  float chGlow = 0.0;
  {
    if ((gl_FragCoord.x - uChWipe.x * uChWipe.y) * uChWipe.z > 0.0) discard;
    vec2 chSt = chStage(vChS);
    if (chSt.x < 0.9999) {
      ${high ? /* glsl */ `float chD = chSt.x * 1.16 - 0.08 - chVn(vChP * 2.6);
      if (chD < 0.0) discard;
      chGlow = (1.0 - smoothstep(0.0, 0.04, chD)) + 0.3 * (1.0 - chSt.x);` : /* glsl */ `if (chSt.x <= chIgn(gl_FragCoord.xy)) discard;
      chGlow = 0.35 * (1.0 - chSt.x);`}
    }
    if (uChThr > -0.5) {
      ${high ? /* glsl */ `float chD = chField(vChP) - uChThr;
      if (chD < 0.0) discard;
      chGlow += 1.0 - smoothstep(0.0, 0.022, chD);` : /* glsl */ `if (chIgn(gl_FragCoord.xy + 17.0) < uChThr) discard;`}
    }
  }`;

const glowVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
attribute vec3 aColor;
attribute float aSize;
uniform float uChLive;
varying vec3 vColor;
varying float vHard;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float d = -mv.z;
  gl_Position = projectionMatrix * mv;
  float px = spritePx(aSize, d);
  float e = spriteEnergy(px);
  gl_PointSize = min(px, 64.0);
  vColor = aColor * e * fogKeep(d) * uChLive;
  vHard = 6.0;
  if (aSize <= 0.0 || uChLive <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`;

const glowFrag = /* glsl */ `
${SPRITE_FRAG}
${EMPH_GLSL}
varying vec3 vColor;
varying float vHard;
void main() {
  float b = bead(gl_PointCoord, vHard);
  gl_FragColor = vec4(emph(vColor * b), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const channelVert = /* glsl */ `
${FOG_GLSL}
${WAVE_GLSL}
varying float vU;
varying float vFog;
varying float vRim;
void main() {
  vU = uv.x;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  // With the rails: the span flexes between the saddles.
  wp.y += waveY(wp.xyz) * (1.0 - smoothstep(1.1, 1.96, abs(position.x)));
  vec4 mv = viewMatrix * wp;
  vFog = fogKeep(-mv.z);
  vec3 n = normalize(normalMatrix * normal);
  vRim = 1.0 - abs(dot(n, normalize(-mv.xyz)));
  gl_Position = projectionMatrix * mv;
}`;

const channelFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uTeal;
uniform vec3 uBrass;
uniform float uHeads[8];
uniform float uChLive;
varying float vU;
varying float vFog;
varying float vRim;
void main() {
  vec3 col = uTeal * (0.25 + 0.6 * vRim);
  float lit = 0.0;
  for (int i = 0; i < 8; i++) {
    float h = uHeads[i];
    if (h < -0.5) continue;
    // A brass head with a comet tail behind it, in the direction of travel (sign of h).
    float dir = h >= 2.0 ? -1.0 : 1.0;
    float p = h >= 2.0 ? h - 3.0 : h;
    float d = (p - vU) * dir;
    lit += step(0.0, d) * exp(-d * 18.0) + exp(-d * d * 4000.0);
  }
  col += uBrass * min(lit, 2.0) * 1.6;
  gl_FragColor = vec4(emph(col * vFog * uChLive), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

interface TokenPose {
  pos: THREE.Vector3;
  scale: number;
  color: THREE.Color;
  glow: number;
  glowColor: THREE.Color;
  registered: number;
  /** Bridge parameter (0..1 along the arch, left to right) when crossing, else -1. */
  bridge: number;
  dir: number;
}

export async function create(opts: ObjectOptions & { base?: string }): Promise<Chains> {
  const high = opts.quality === 'high';
  const R = rng(opts.seed ?? 404);
  const group = new THREE.Group();
  group.name = 'chains';
  group.userData.extent = 10.2;
  const emphasis = { value: 1 };
  const velocity = { value: 0 };
  const waveTime = { value: 0 };
  // Handover state, shared by every material: see BUILD and dissolveAt.
  const hand = {
    uChToLocal: { value: new THREE.Matrix4() },
    uChBuild: { value: 1 },
    uChThr: { value: -1 },
    uChBrass: { value: lin(PALETTE.brass, 2.1) },
    uChWipe: { value: new THREE.Vector3(2, 1000, 1) },
    /** The registry's own lights (token glow, the bridge channel, the challenge sweep): 0..1. */
    uChLive: { value: 1 },
  };
  /**
   * Adds the build-on, the dissolve, the wipe and the span's flex to a lit material, after its
   * own patch (the baked finish of ./surface, or the tokens'). The brass edge of the build and
   * of the dissolve is light: it is added after the finish's radiance hold, so it still blooms.
   */
  const handover = <T extends THREE.MeshStandardMaterial>(m: T, rigid = false) => {
    const before = m.onBeforeCompile;
    const key = m.customProgramCacheKey();
    m.onBeforeCompile = (s, r) => {
      before.call(m, s, r);
      s.uniforms.uChToLocal = hand.uChToLocal;
      s.uniforms.uChBuild = hand.uChBuild;
      s.uniforms.uChThr = hand.uChThr;
      s.uniforms.uChBrass = hand.uChBrass;
      s.uniforms.uChWipe = hand.uChWipe;
      s.uniforms.uVelocity = velocity;
      s.uniforms.uWaveTime = waveTime;
      s.vertexShader = s.vertexShader
        .replace('#include <common>', `#include <common>\n${CH_VERT_PARS}`)
        .replace('#include <project_vertex>', `#include <project_vertex>\n${chVert(rigid)}`);
      s.fragmentShader = s.fragmentShader
        .replace('#include <common>', `#include <common>\n${chFragPars(high)}`)
        .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>\n${chFrag(high)}`)
        .replace('#include <tonemapping_fragment>', 'gl_FragColor.rgb += uChBrass * chGlow;\n#include <tonemapping_fragment>');
    };
    m.customProgramCacheKey = () => `${key}-hand${rigid ? 'r' : ''}${high ? 'h' : 'l'}`;
    return m;
  };
  const m4 = new THREE.Matrix4();
  const e = new THREE.Euler();
  const v = new THREE.Vector3();
  const sc = new THREE.Vector3();

  /* Model ------------------------------------------------------------------------------------ */
  // The tiers lie under the hall's lamp: porcelain is taken down and every finish is held under
  // the bloom threshold (0.9); metal may glint a hair above it. Only the lights bloom.
  const surfaced = await loadSurfaced({
    base: opts.base ?? import.meta.env.BASE_URL,
    asset: 'chains',
    quality: opts.quality,
    scale: 10,
    emphasis,
    hold: (finish) => (finish === 'brass' ? 0.98 : finish === 'silver' ? 0.95 : 0.86),
    tint: { porcelain: 0.8 },
  });
  const root = surfaced.scene;
  root.updateMatrixWorld(true);
  const need = (name: string) => {
    const o = root.getObjectByName(name);
    if (!o) throw new Error(`chains.glb: node "${name}" is missing`);
    return o;
  };
  // The file holds one tower (its tiers and columns as repeated nodes), the span between the two
  // and a token. Parts turned on the tower's axis keep that axis as their own (the finish draws
  // lathe marks round it), so they stay one mesh drawn at both towers; a column likewise, at all
  // six places. Everything else is merged per finish in the object's frame.
  const towerAt = [-TOWER_X, TOWER_X].map((x) => new THREE.Matrix4().makeTranslation(x, 0, 0));
  const turned = new Map<THREE.Material, Piece[]>();
  const loose = new Map<THREE.Material, Piece[]>();
  const columns: { mesh: THREE.Mesh; at: THREE.Matrix4 }[] = [];
  const push = (map: Map<THREE.Material, Piece[]>, mat: THREE.Material, piece: Piece) => {
    const list = map.get(mat);
    if (list) list.push(piece);
    else map.set(mat, [piece]);
  };
  const within = (node: THREE.Object3D, each: (mesh: THREE.Mesh, at: THREE.Matrix4) => void) => {
    const inv = new THREE.Matrix4().copy(node.matrixWorld).invert();
    node.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) each(mesh, new THREE.Matrix4().multiplyMatrices(inv, mesh.matrixWorld));
    });
  };
  within(need('tower'), (mesh, at) => {
    const mat = mesh.material as THREE.Material;
    if (mesh.name.startsWith('column')) columns.push({ mesh, at });
    else if (mat.name.includes('_turned')) push(turned, mat, { geo: mesh.geometry, at });
    else for (const t of towerAt) push(loose, mat, { geo: mesh.geometry, at: t.clone().multiply(at) });
  });
  within(need('span'), (mesh, at) => push(loose, mesh.material as THREE.Material, { geo: mesh.geometry, at }));
  if (!columns.length) throw new Error('chains.glb: the columns are missing');
  const tokenNode = need('token') as THREE.Mesh;
  const spent = new Set<THREE.BufferGeometry>();
  turned.forEach((pieces, mat) => {
    const mesh = new THREE.InstancedMesh(mergePieces(pieces), handover(mat as THREE.MeshStandardMaterial), 2);
    towerAt.forEach((t, i) => mesh.setMatrixAt(i, t));
    group.add(mesh);
    pieces.forEach((p) => spent.add(p.geo));
  });
  loose.forEach((pieces, mat) => {
    group.add(new THREE.Mesh(mergePieces(pieces), handover(mat as THREE.MeshStandardMaterial)));
    pieces.forEach((p) => spent.add(p.geo));
  });
  {
    const mat = columns[0].mesh.material as THREE.MeshStandardMaterial;
    const mesh = new THREE.InstancedMesh(columns[0].mesh.geometry, turned.has(mat) || loose.has(mat) ? mat : handover(mat), columns.length * 2);
    towerAt.forEach((t, s) => columns.forEach((c, i) => mesh.setMatrixAt(s * columns.length + i, m4.multiplyMatrices(t, c.at))));
    group.add(mesh);
  }
  spent.forEach((g) => g.dispose());
  // The tokens read the same baked mask (their own island: the waist sits in its flanges' shade).
  let mask: THREE.Texture | null = null;
  turned.forEach((_, mat) => (mask ??= (mat as THREE.MeshStandardMaterial).aoMap));

  /* The registry's own light: the challenge sweep, and a soft shadow under each plinth ----------- */
  const arcs: THREE.Mesh[] = [];
  const arcMat = additive({
    emphasis,
    vertexShader: /* glsl */ `${FOG_GLSL}
      varying float vA;
      varying float vFog;
      void main() {
        vA = uv.x;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vFog = fogKeep(-mv.z);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `${EMPH_GLSL}
      uniform vec3 uBrass;
      uniform float uChLive;
      varying float vA;
      varying float vFog;
      void main() {
        gl_FragColor = vec4(emph(uBrass * pow(vA, 2.0) * 1.4 * vFog * uChLive), 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
    uniforms: { uBrass: { value: lin(PALETTE.brass, 1) }, uChLive: hand.uChLive },
  });
  const arcGeo = new THREE.TorusGeometry(1.66, 0.018, 6, 64, Math.PI * 0.6);
  const contactGeo = new THREE.PlaneGeometry(3.4, 3.4);
  contactGeo.rotateX(-Math.PI / 2);
  const contactMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { uColor: { value: lin(PALETTE.bench) }, uChLive: hand.uChLive },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform vec3 uColor; uniform float uChLive; varying vec2 vUv; void main(){
      float a = (1.0 - smoothstep(0.12, 0.5, length(vUv - 0.5))) * 0.35 * uChLive;
      gl_FragColor = vec4(uColor, a);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  });
  for (const x of [-TOWER_X, TOWER_X]) {
    const contact = new THREE.Mesh(contactGeo, contactMat);
    contact.position.set(x, -2.77, 0);
    // The challenge period: a brass sweep circling the tier like a timer, clear of the columns.
    const arc = new THREE.Mesh(arcGeo, arcMat);
    arc.rotation.x = Math.PI / 2;
    arc.position.set(x, TIER_Y[2], 0);
    group.add(contact, arc);
    arcs.push(arc);
  }

  /* The bridge's channel: light running in the token guide --------------------------------------- */
  const heads = new Array(8).fill(-1);
  const channel = new THREE.Mesh(
    new THREE.TubeGeometry(BRIDGE, 160, 0.03, 8),
    additive({
      emphasis,
      vertexShader: channelVert,
      fragmentShader: channelFrag,
      uniforms: {
        uVelocity: velocity,
        uWaveTime: waveTime,
        uTeal: { value: lin(PALETTE.teal, 1.8) },
        uBrass: { value: lin(PALETTE.brass, 1.2) },
        uHeads: { value: heads },
        uChLive: hand.uChLive,
      },
    }),
  );
  group.add(channel);

  /* Tokens ----------------------------------------------------------------------------------- */
  const perTower = high ? 26 : 14;
  const T = perTower * 2;
  // A bobbin from the model (two flanges, a waist, an index notch): 0.25 tall, standing on its track.
  const bobbin = tokenNode.geometry;
  const registered = new THREE.InstancedBufferAttribute(new Float32Array(T), 1).setUsage(THREE.DynamicDrawUsage);
  bobbin.setAttribute('aRegistered', registered);
  const tokenWas = tokenNode.material as THREE.Material;
  const tokenMat = new (high ? THREE.MeshPhysicalMaterial : THREE.MeshStandardMaterial)({
    color: '#ffffff',
    metalness: 0.35,
    roughness: 0.38,
    envMapIntensity: 0.8,
    aoMap: mask,
  });
  tokenWas.dispose();
  patch(tokenMat, { emphasis });
  const tokenCompile = tokenMat.onBeforeCompile;
  tokenMat.onBeforeCompile = (shader, renderer) => {
    tokenCompile.call(tokenMat, shader, renderer);
    shader.uniforms.uRegisteredEmission = { value: lin(PALETTE.brass, 0.6) };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aRegistered;\nvarying float vRegistered;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvRegistered = aRegistered;');
    // Lit porcelain is held under the bloom threshold like the towers; a registered token's own
    // brass light is added after the hold.
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uRegisteredEmission;\nvarying float vRegistered;')
      .replace(
        '#include <tonemapping_fragment>',
        'gl_FragColor.rgb *= 0.86 / max(0.86, max(gl_FragColor.r, max(gl_FragColor.g, gl_FragColor.b)));\ngl_FragColor.rgb += uRegisteredEmission * vRegistered;\n#include <tonemapping_fragment>',
      );
  };
  tokenMat.customProgramCacheKey = () => 'registry-bobbins-emphasis-hold-emission-v1';
  // A token appears with the tier it stands on, whole.
  handover(tokenMat, true);
  const tokens = new THREE.InstancedMesh(bobbin, tokenMat, T);
  tokens.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  // Tokens move every frame; a cached instance bound would cull them wrongly.
  tokens.frustumCulled = false;
  group.add(tokens);
  const seeds = Array.from({ length: T }, (_, i) => ({
    side: i < perTower ? 0 : 1,
    offset: ((i % perTower) / perTower + (R() - 0.5) * 0.02) * PERIOD,
    radius: 0.68 + R() * 0.28,
    angle: R() * TAU,
    speed: 0.18 + R() * 0.14,
    challenged: R() < 0.24,
    bridges: R() < 0.45,
    tilt: R() * TAU,
  }));
  // Every token needs its colour buffer from the start.
  const white = new THREE.Color(1, 1, 1);
  for (let i = 0; i < T; i++) tokens.setColorAt(i, white);

  const TRAIL = 6;
  const glowN = T * (1 + TRAIL);
  const gPos = new Float32Array(glowN * 3);
  const gCol = new Float32Array(glowN * 3);
  const gSize = new Float32Array(glowN);
  const glowGeo = new THREE.BufferGeometry();
  glowGeo.userData.dynamicCpu = true;
  glowGeo.setAttribute('position', new THREE.BufferAttribute(gPos, 3).setUsage(THREE.DynamicDrawUsage));
  glowGeo.setAttribute('aColor', new THREE.BufferAttribute(gCol, 3).setUsage(THREE.DynamicDrawUsage));
  glowGeo.setAttribute('aSize', new THREE.BufferAttribute(gSize, 1).setUsage(THREE.DynamicDrawUsage));
  const viewH = { value: 1000 };
  const glow = new THREE.Points(glowGeo, additive({ emphasis, vertexShader: glowVert, fragmentShader: glowFrag, uniforms: { uViewH: viewH, uChLive: hand.uChLive } }));
  glow.frustumCulled = false;
  trackViewport(glow, viewH);
  // The wipe is given as a screen fraction: keep the drawing buffer's width beside it.
  const bufferSize = new THREE.Vector2();
  tokens.onBeforeRender = (renderer) => {
    const rt = renderer.getRenderTarget();
    hand.uChWipe.value.y = rt ? rt.width : renderer.getDrawingBufferSize(bufferSize).x;
  };
  group.add(glow);

  const C = {
    porcelain: lin(PALETTE.porcelain, 0.95),
    vouched: lin(PALETTE.porcelain, 0.95),
    silver: lin(PALETTE.porcelain, 0.95),
    brass: lin(PALETTE.brass),
    red: lin(PALETTE.red, 1.1),
    gBrass: lin(PALETTE.brass, 1.6),
    gRed: lin(PALETTE.red, 1.8),
  };
  const pose: TokenPose = { pos: new THREE.Vector3(), scale: 1, color: new THREE.Color(), glow: 0, glowColor: new THREE.Color(), registered: 0, bridge: -1, dir: 1 };
  const orbitAt = (s: (typeof seeds)[number], tier: number, t: number, out: THREE.Vector3) => {
    const a = s.angle + t * s.speed * (s.side === 0 ? 1 : -1);
    const x = s.side === 0 ? -TOWER_X : TOWER_X;
    return out.set(x + Math.cos(a) * s.radius, TIER_Y[tier] + 0.28, Math.sin(a) * s.radius);
  };
  const pA = new THREE.Vector3();
  const pB = new THREE.Vector3();
  const outward = new THREE.Vector3();
  const rise = (s: (typeof seeds)[number], t: number, u: number, from: number, to: number, a: number, b: number, colA: THREE.Color, colB: THREE.Color) => {
    const k = easeInOut(clamp01((u - a) / (b - a)));
    orbitAt(s, from, t, pA);
    orbitAt(s, to, t, pB);
    pose.pos.lerpVectors(pA, pB, k);
    pose.color.copy(colA).lerp(colB, k);
  };
  const tokenPose = (s: (typeof seeds)[number], t: number) => {
    const u = (((t + s.offset) % PERIOD) + PERIOD) % PERIOD / PERIOD;
    pose.scale = 1;
    pose.glow = 0;
    pose.registered = 0;
    pose.bridge = -1;
    pose.dir = s.side === 0 ? 1 : -1;
    if (u < 0.06) {
      // Submitted: rises from the plinth to the first tier.
      const k = easeInOut(u / 0.06);
      orbitAt(s, 0, t, pB);
      pose.pos.copy(pB).setY(lerp(-2.4, pB.y, k));
      pose.scale = k;
      pose.color.copy(C.porcelain);
    } else if (u < 0.24) {
      orbitAt(s, 0, t, pose.pos);
      pose.color.copy(C.porcelain);
    } else if (u < 0.3) rise(s, t, u, 0, 1, 0.24, 0.3, C.porcelain, C.vouched);
    else if (u < 0.46) {
      orbitAt(s, 1, t, pose.pos);
      pose.color.copy(C.vouched);
    } else if (u < 0.52) rise(s, t, u, 1, 2, 0.46, 0.52, C.vouched, C.silver);
    else if (u < 0.64 || (!s.challenged && u < 0.7)) {
      orbitAt(s, 2, t, pose.pos);
      pose.color.copy(C.silver);
      if (s.challenged && u > 0.6) {
        // Challenged: the token flashes red, then falls away.
        const k = (u - 0.6) / 0.04;
        pose.color.copy(C.silver).lerp(C.red, k);
        pose.glow = 0.9 * k;
        pose.glowColor.copy(C.gRed);
      }
    } else if (s.challenged) {
      if (u < 0.82) {
        const k = (u - 0.64) / 0.18;
        orbitAt(s, 2, t, pA);
        outward.set(pA.x - (s.side === 0 ? -TOWER_X : TOWER_X), 0, pA.z).normalize();
        pose.pos.copy(pA).addScaledVector(outward, k * 1.1).setY(pA.y - 3.2 * k * k);
        pose.color.copy(C.red);
        pose.scale = 1 - k * 0.6;
        pose.glow = 0.75 * (1 - k);
        pose.glowColor.copy(C.gRed);
      } else pose.scale = 0;
    } else if (u < 0.76) {
      rise(s, t, u, 2, 3, 0.7, 0.76, C.silver, C.brass);
      pose.registered = clamp01((u - 0.7) / 0.06);
    }
    else if (u < 0.86 || !s.bridges) {
      orbitAt(s, 3, t, pose.pos);
      pose.color.copy(C.brass);
      pose.registered = 1;
      pose.glow = 0.4;
      pose.glowColor.copy(C.gBrass);
      if (u > 0.95) pose.scale = 1 - (u - 0.95) / 0.05;
    } else {
      // Registered and bridged: run to the bridge head, cross as light, merge on the far side.
      const start = s.side === 0 ? 0 : 1;
      if (u < 0.88) {
        const k = easeInOut((u - 0.86) / 0.02);
        orbitAt(s, 3, t, pA);
        // Up onto the saddle, to the height it crosses at.
        BRIDGE.getPointAt(start, pB);
        pB.y += 0.16;
        pose.pos.lerpVectors(pA, pB, k);
      } else {
        const k = easeInOut(clamp01((u - 0.88) / 0.1));
        const b = s.side === 0 ? k : 1 - k;
        BRIDGE.getPointAt(b, pose.pos);
        pose.pos.y += 0.16;
        pose.bridge = b;
        if (u > 0.97) pose.scale = 1 - clamp01((u - 0.97) / 0.03);
      }
      pose.color.copy(C.brass);
      pose.registered = 1;
      pose.glow = 0.85;
      pose.glowColor.copy(C.gBrass);
    }
    return pose;
  };

  const qTok = new THREE.Quaternion();
  const col = new THREE.Color();
  let clock = 7.3;
  const render = (t: number) => {
    let h = 0;
    heads.fill(-1);
    for (let i = 0; i < T; i++) {
      const s = seeds[i];
      const p = tokenPose(s, t);
      const scl = Math.max(p.scale, 0.0001);
      // Upright identity tokens follow the process, rather than tumbling like loose coins.
      qTok.setFromEuler(e.set(Math.sin(t * 0.7 + s.tilt) * 0.06, s.tilt, Math.cos(t * 0.5 + s.tilt) * 0.06));
      m4.compose(p.pos, qTok, sc.set(scl, scl, scl));
      tokens.setMatrixAt(i, m4);
      tokens.setColorAt(i, p.color);
      registered.setX(i, p.registered);
      const base = i * (1 + TRAIL);
      gPos[base * 3] = p.pos.x;
      gPos[base * 3 + 1] = p.pos.y;
      gPos[base * 3 + 2] = p.pos.z;
      col.copy(p.glowColor).multiplyScalar(p.glow * p.scale);
      gCol[base * 3] = col.r;
      gCol[base * 3 + 1] = col.g;
      gCol[base * 3 + 2] = col.b;
      gSize[base] = p.glow > 0 && p.scale > 0 ? 0.18 + 0.12 * p.glow : 0;
      for (let k = 1; k <= TRAIL; k++) {
        const o = base + k;
        if (p.bridge >= 0) {
          const b = clamp01(p.bridge - p.dir * k * 0.022);
          BRIDGE.getPointAt(b, v);
          v.y += 0.16;
          gPos[o * 3] = v.x;
          gPos[o * 3 + 1] = v.y;
          gPos[o * 3 + 2] = v.z;
          const f = (1 - k / (TRAIL + 1)) * p.scale;
          gCol[o * 3] = C.gBrass.r * f;
          gCol[o * 3 + 1] = C.gBrass.g * f;
          gCol[o * 3 + 2] = C.gBrass.b * f;
          gSize[o] = 0.24 * (1 - k / (TRAIL + 2));
        } else gSize[o] = 0;
      }
      if (p.bridge >= 0 && h < 8) heads[h++] = p.dir > 0 ? p.bridge : p.bridge + 3;
    }
    tokens.instanceMatrix.needsUpdate = true;
    if (tokens.instanceColor) tokens.instanceColor.needsUpdate = true;
    registered.needsUpdate = true;
    glowGeo.getAttribute('position').needsUpdate = true;
    glowGeo.getAttribute('aColor').needsUpdate = true;
    glowGeo.getAttribute('aSize').needsUpdate = true;
    for (let i = 0; i < arcs.length; i++) arcs[i].rotation.z = t * (i ? -0.5 : 0.5);
  };
  render(clock);

  let velTarget = 0;
  /** Where the journey is decides how much of the registry stands: a pure function of `v`. */
  const stand = (f: WorldFrame) => {
    const at = f.v;
    let build = 1;
    let gone = 0;
    let show = true;
    if (at !== undefined) {
      // The calm version has no flights: whole at the station, absent on the way.
      if (f.reduced) show = Math.abs(at - REGISTRY_AT) < 0.5;
      else {
        build = at < REGISTRY_AT ? clamp01(at - (REGISTRY_AT - 1)) : 1;
        gone = at > REGISTRY_AT ? clamp01(at - REGISTRY_AT) : 0;
        show = build > BUILD.t0 - 0.01 && gone < 0.57;
      }
    }
    group.visible = show;
    hand.uChBuild.value = build;
    hand.uChThr.value = high ? dissolveAt(gone) : gone <= 0 ? -1 : smooth(0.05, 0.55, gone);
    hand.uChLive.value = smooth(0.9, 1, build) * (1 - smooth(0.02, 0.22, gone));
    if (show) {
      group.updateWorldMatrix(true, false);
      hand.uChToLocal.value.copy(group.matrixWorld).invert();
    }
  };
  return {
    group,
    setVelocity(x) {
      velTarget = Math.max(-4, Math.min(4, x));
    },
    setEmphasis(x) {
      emphasis.value = clamp01(x);
    },
    setWipe(x, side = 1) {
      hand.uChWipe.value.x = x;
      hand.uChWipe.value.z = side;
    },
    update(f: WorldFrame) {
      stand(f);
      if (f.reduced) {
        velocity.value = 0;
        return;
      }
      if (!group.visible) return;
      const dt = Math.min(f.dt, 0.1);
      clock += dt;
      waveTime.value = f.t;
      velocity.value = damp(velocity.value, velTarget, 6, dt);
      render(clock);
    },
    dispose() {
      disposeTree(group);
      surfaced.dispose();
    },
  };
}
