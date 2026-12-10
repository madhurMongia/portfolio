import * as THREE from 'three';
import { dissolveField, releaseAt, sampleTowerSurface } from './chains';
import {
  EMPH_GLSL,
  FOG_GLSL,
  PALETTE,
  SPRITE_FRAG,
  SPRITE_VERT,
  TAU,
  additive,
  clamp01,
  disposeTree,
  easeInOut,
  gauss,
  lin,
  rng,
  smooth,
  trackViewport,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';

/*
 * The duplicate finder as a point cloud: exactly 5,740 points (the size of the Proof of Humanity
 * face index), illustrative only (no face data): clustered like an embedding space, silver and
 * teal, with expired and rejected records dimmer. Every six seconds a probe appears beside a
 * cluster, a brass ring grows until it holds the five nearest neighbours (computed for real, by
 * brute force in the cloud's own space), each neighbour lights as the ring reaches it, and links
 * draw to them. The cloud turns slowly; the probe, ring and links turn with it.
 *
 * Local origin: the cloud's centre. Radius about 3.6 m (with the graduated frame, 4.3 m).
 * Recommended: scale 1, station `duplicates`.
 */

export const POINT_COUNT = 5740;
const K = 5;
const PERIOD = 6;

export interface Embedding extends WorldObject {
  setEmphasis(e: number): void;
  /** Positions in the cloud's local space (read-only), e.g. for labels. */
  readonly positions: Float32Array;
}

export interface EmbeddingOptions extends ObjectOptions {
  /** Station positions in world space: `registry` (the towers the points come from), `duplicates`
   *  (this cloud) and `speed` (the lane they leave on). */
  stations?: Record<string, { x: number; y: number; z: number }>;
}

/** The cloud's place on the journey (frame.v): the flight in is 4..5, the flight out 5..6. */
const CLOUD_AT = 5;
/** Where the neighbours stand when the world gives no stations (world metres), and their yaw. */
const REGISTRY = { x: 0, y: -4.38, z: -95 };
const REGISTRY_YAW = -0.2;
const DUPLICATES = { x: 0, y: -3.1, z: -122 };
const SPEED = { x: 0, y: -7.15, z: -148 };
/** The speed station's brass lane, from its start line: x offset, and the filament's height. */
const LANE = { x: 2.5, y: 0.24 };
/** How many points make the journey from the towers on the low tier (the rest fade in). */
const LOW_MORPH = 2000;

/*
 * Where a point is, in the object's frame, as a function of the two flights.
 * uMorph (the flight in): 0 = on the registry towers' surfaces, 1 = in the cloud. Each point is
 * released when the towers' dissolve reaches it (aRel.x), then flies with a swell mid-way.
 * uFall (the flight out): 0 = the cloud, 1 = gone. The cloud winds down onto the speed
 * station's brass lane, then runs it and is taken in at the finish gate.
 */
const PLACE_GLSL = /* glsl */ `
uniform float uMorph;
uniform float uFall;
uniform float uTime;
uniform mat3 uRot;
uniform vec3 uLane;
attribute vec3 aFrom;
attribute vec2 aRel;
attribute float aSeed;
vec3 flow(vec3 p) {
  return vec3(sin(p.y * 1.3 + p.z * 0.7) + cos(p.z * 1.1), sin(p.z * 1.2 + p.x * 0.8) + cos(p.x * 0.9), sin(p.x * 1.4 + p.y * 0.6) + cos(p.y));
}
// xyz: position; w: presence 0..1. heat: 1 = in flight (brass), 0 = at home. lane: 1 = wound
// onto the lane's axis, where thousands of points share a line and each must give less light.
vec4 place(vec3 home, float m, float c, out float heat, out float lane) {
  vec3 pos = uRot * home;
  float vis = 1.0;
  heat = 0.0;
  lane = 0.0;
  if (m < 1.0) {
    if (aRel.y > 0.5) {
      float k = clamp((m - aRel.x) / (0.3 + 0.06 * aSeed), 0.0, 1.0);
      float e = k < 0.5 ? 4.0 * k * k * k : 1.0 - pow(-2.0 * k + 2.0, 3.0) / 2.0;
      float swell = sin(3.14159 * k);
      pos = mix(aFrom, pos, e)
        + flow(aFrom * 0.3 + uTime * 0.04) * 2.1 * swell
        + flow(aFrom.zxy * 1.1 + aSeed * 2.0) * 0.55 * swell;
      vis = smoothstep(aRel.x - 0.012, aRel.x + 0.004, m);
      // Brass while it travels, its own colour as it settles into its cluster.
      heat = 1.0 - smoothstep(0.45, 0.97, k);
    } else {
      vis = smoothstep(0.7 + 0.2 * aSeed, 0.8 + 0.2 * aSeed, m);
    }
  }
  if (c > 0.0) {
    float s2 = fract(aSeed * 7.31);
    float exy = smoothstep(0.08 + 0.12 * aSeed, 0.46 + 0.12 * aSeed, c);
    float ez = smoothstep(0.12 + 0.22 * s2, 0.44 + 0.22 * s2, c);
    // Wind in round the lane's axis rather than fall straight onto it.
    float a = 3.4 * exy * (0.4 + aSeed);
    vec2 off = (pos.xy - uLane.xy) * (1.0 - exy);
    pos.xy = uLane.xy + vec2(cos(a) * off.x - sin(a) * off.y, sin(a) * off.x + cos(a) * off.y);
    // One line down the hall, from under the cloud to the far end of the lane's bed, drawn from
    // the near end (the far points are the last to leave)...
    pos.z = mix(pos.z, mix(4.0, uLane.z - 6.0, s2), ez);
    // ...which then runs the lane and is taken in at the finish gate, seven metres down it.
    pos.z -= pow(clamp((c - 0.6) / 0.34, 0.0, 1.0), 2.0) * 62.0 * (0.8 + 0.4 * aSeed);
    vis *= smoothstep(uLane.z - 8.2, uLane.z - 6.6, pos.z) * (1.0 - smoothstep(0.92, 0.97, c));
    heat = exy;
    lane = exy;
  }
  return vec4(pos, vis);
}`;

const cloudVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
${PLACE_GLSL}
uniform float uTwinkle;
uniform vec3 uHot;
attribute vec3 aColor;
attribute float aSize;
varying vec3 vColor;
varying float vHard;
void main() {
  float heat;
  float lane;
  vec4 at = place(position, uMorph, uFall, heat, lane);
  vec4 mv = modelViewMatrix * vec4(at.xyz, 1.0);
  float d = -mv.z;
  gl_Position = projectionMatrix * mv;
  float px = spritePx(aSize * (1.0 + 0.8 * heat) * (1.0 - 0.4 * lane), d);
  float e = spriteEnergy(px);
  // On the lane the points share one line: close to the lens they must stay beads, not a blob.
  gl_PointSize = min(px, mix(32.0, 5.0, lane));
  float tw = 1.0 + uTwinkle * 0.18 * sin(uTime * (0.8 + aSeed * 2.0) + aSeed * 50.0);
  vColor = mix(aColor, uHot, heat) * (1.0 - 0.6 * lane) * e * tw * smoothstep(0.5, 2.0, d) * fogKeep(d) * at.w;
  vHard = 7.0;
  if (at.w <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`;

/** The same points a second time, as short lines from where each was a moment ago. */
const streakVert = /* glsl */ `
${FOG_GLSL}
${PLACE_GLSL}
uniform vec3 uHot;
uniform float uLag;
attribute vec3 aTo;
attribute vec3 aColor;
varying vec3 vColor;
void main() {
  float heat;
  float lane;
  float tail = position.x;
  vec4 at = place(aTo, uMorph - tail * uLag * step(uMorph, 0.9999), uFall - tail * uLag, heat, lane);
  vec4 mv = modelViewMatrix * vec4(at.xyz, 1.0);
  gl_Position = projectionMatrix * mv;
  // Only what is moving leaves a line: nothing at home, nothing still on the towers.
  vColor = mix(aColor, uHot, heat) * heat * (1.0 - 0.7 * lane) * (1.0 - tail) * at.w * fogKeep(-mv.z) * 0.6;
}`;

const streakFrag = /* glsl */ `
${EMPH_GLSL}
varying vec3 vColor;
void main() {
  gl_FragColor = vec4(emph(vColor), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const hiVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
attribute float aLit;
uniform float uSize;
uniform vec3 uColor;
varying vec3 vColor;
varying float vHard;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float d = -mv.z;
  gl_Position = projectionMatrix * mv;
  float px = spritePx(uSize * (0.6 + 0.4 * aLit), d);
  float e = spriteEnergy(px);
  gl_PointSize = min(px, 64.0);
  vColor = uColor * aLit * e * fogKeep(d);
  vHard = 5.0;
}`;

const pointFrag = /* glsl */ `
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

const ringVert = /* glsl */ `
${FOG_GLSL}
uniform float uRadius;
varying vec2 vP;
varying float vFog;
void main() {
  // Billboard: the ring always faces the camera, centred on the probe.
  vec4 c = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  vP = position.xy;
  vFog = fogKeep(-c.z);
  c.xy += position.xy * uRadius * 1.25;
  gl_Position = projectionMatrix * c;
}`;

const ringFrag = /* glsl */ `
${EMPH_GLSL}
varying float vFog;
uniform float uRadius;
uniform float uAlpha;
uniform float uSweep;
uniform vec3 uBrass;
varying vec2 vP;
void main() {
  float r = length(vP) * 1.25;
  float px = fwidth(r);
  float line = 1.0 - smoothstep(px * 0.9, px * 2.4, abs(r - 1.0));
  // Dial ticks just outside the ring, 60 round, every fifth longer.
  float a = atan(vP.y, vP.x);
  float t60 = abs(fract(a / 6.2831853 * 60.0 + 0.5) - 0.5);
  float major = step(abs(fract(a / 6.2831853 * 12.0 + 0.5) - 0.5), 0.02);
  float tickDist = t60 / 60.0 * 6.2831853 * r;
  float tick = (1.0 - smoothstep(0.003, 0.003 + px, tickDist)) * step(1.03, r) * step(r, mix(1.07, 1.14, major));
  float halo = exp(-pow((r - 1.0) / 0.05, 2.0)) * 0.3;
  // A brighter arc sweeps round while the ring is growing.
  float arc = smoothstep(0.75, 1.0, cos(a - uSweep)) * exp(-pow((r - 1.0) / 0.03, 2.0));
  float v = (line + tick * 0.7 + halo + arc * 0.8) * uAlpha;
  if (v < 0.002) discard;
  gl_FragColor = vec4(emph(uBrass * v * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const linkVert = /* glsl */ `
${FOG_GLSL}
varying float vFog;
uniform vec3 uProbe;
uniform float uGrow[${K}];
attribute float aIdx;
attribute float aEnd;
varying float vEnd;
void main() {
  int i = int(aIdx + 0.5);
  vec3 p = mix(uProbe, position, aEnd * uGrow[i]);
  vEnd = aEnd;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const linkFrag = /* glsl */ `
${EMPH_GLSL}
varying float vFog;
uniform vec3 uBrass;
uniform float uAlpha;
varying float vEnd;
void main() {
  gl_FragColor = vec4(emph(uBrass * uAlpha * (0.55 + 0.45 * vEnd) * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const frameFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uTeal;
uniform float uPresence;
varying float vA;
varying float vFog;
void main() {
  gl_FragColor = vec4(emph(uTeal * vA * vFog * uPresence), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

export function create(opts: EmbeddingOptions): Embedding {
  const high = opts.quality === 'high';
  const R = rng(opts.seed ?? 5740);
  const emphasis = { value: 1 };
  const group = new THREE.Group();
  group.name = 'embedding';
  group.userData.extent = 8.9;
  const cloud = new THREE.Group();
  group.add(cloud);

  /* The cloud -------------------------------------------------------------------------------- */
  const clusters: { c: THREE.Vector3; m: THREE.Matrix3; w: number; teal: number }[] = [];
  const nC = 28;
  let wsum = 0;
  for (let i = 0; i < nC; i++) {
    let c = new THREE.Vector3();
    for (let tries = 0; tries < 40; tries++) {
      c = new THREE.Vector3(gauss(R), gauss(R), gauss(R)).normalize().multiplyScalar(0.6 + Math.pow(R(), 0.6) * 2.5);
      if (clusters.every((o) => o.c.distanceTo(c) > 0.85)) break;
    }
    // Anisotropic spread: a random orthonormal frame scaled per axis.
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(R() * TAU, R() * TAU, R() * TAU));
    const basis = new THREE.Matrix4().makeRotationFromQuaternion(q);
    const s = new THREE.Matrix4().makeScale(0.1 + R() * 0.28, 0.1 + R() * 0.2, 0.08 + R() * 0.14);
    const m = new THREE.Matrix3().setFromMatrix4(basis.multiply(s));
    const w = 0.3 + Math.pow(R(), 1.6) * 2.2;
    wsum += w;
    clusters.push({ c, m, w, teal: R() });
  }
  const positions = new Float32Array(POINT_COUNT * 3);
  const colors = new Float32Array(POINT_COUNT * 3);
  const sizes = new Float32Array(POINT_COUNT);
  const seeds = new Float32Array(POINT_COUNT);
  const silver = lin(PALETTE.silver, 0.62);
  const teal = lin(PALETTE.teal, 3.4);
  const tmp = new THREE.Vector3();
  const col = new THREE.Color();
  for (let i = 0; i < POINT_COUNT; i++) {
    let x = R() * wsum;
    let ci = 0;
    while (ci < nC - 1 && (x -= clusters[ci].w) > 0) ci++;
    const cl = clusters[ci];
    if (R() < 0.06) {
      // Loners: records that resemble nobody.
      tmp.set(gauss(R), gauss(R), gauss(R)).multiplyScalar(1.5);
    } else {
      tmp.set(gauss(R), gauss(R), gauss(R)).applyMatrix3(cl.m).add(cl.c);
    }
    tmp.clampLength(0, 3.7);
    positions.set([tmp.x, tmp.y, tmp.z], i * 3);
    // Expired and rejected records stay in the index, dimmer.
    const dim = R() < 0.22;
    col.copy(silver).lerp(teal, cl.teal < 0.45 ? 0.85 : 0.15 + R() * 0.2);
    if (dim) col.multiplyScalar(0.3);
    colors.set([col.r, col.g, col.b], i * 3);
    sizes[i] = (0.032 + R() * 0.03) * (dim ? 0.85 : 1);
    seeds[i] = R();
  }
  // Where each point starts: on the registry towers, 27 m up the hall, in this object's frame.
  const st = opts.stations ?? {};
  const reg = st.registry ?? REGISTRY;
  const here = st.duplicates ?? DUPLICATES;
  const speed = st.speed ?? SPEED;
  const from = sampleTowerSurface(POINT_COUNT, opts.seed ?? 5740);
  const rel = new Float32Array(POINT_COUNT * 2);
  const cy = Math.cos(REGISTRY_YAW);
  const sy = Math.sin(REGISTRY_YAW);
  for (let i = 0; i < POINT_COUNT; i++) {
    const x = from[i * 3];
    const y = from[i * 3 + 1];
    const z = from[i * 3 + 2];
    // Released as the towers' dissolve reaches it (the same field the towers' shader uses).
    rel[i * 2] = releaseAt(dissolveField(x, y, z));
    rel[i * 2 + 1] = high || i < LOW_MORPH ? 1 : 0;
    from[i * 3] = x * cy + z * sy + reg.x - here.x;
    from[i * 3 + 1] = y + reg.y - here.y;
    from[i * 3 + 2] = -x * sy + z * cy + reg.z - here.z;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
  geo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geo.setAttribute('aFrom', new THREE.BufferAttribute(from, 3));
  geo.setAttribute('aRel', new THREE.BufferAttribute(rel, 2));
  const viewH = { value: 1000 };
  const uTime = { value: 0 };
  const uTwinkle = { value: opts.reduced ? 0 : 1 };
  const flight = {
    uTime,
    uMorph: { value: 1 },
    uFall: { value: 0 },
    uRot: { value: new THREE.Matrix3() },
    uLane: { value: new THREE.Vector3(speed.x + LANE.x - here.x, speed.y + LANE.y - here.y, speed.z - here.z) },
    uHot: { value: lin(PALETTE.brass, 1.25) },
  };
  const points = new THREE.Points(geo, additive({ emphasis, vertexShader: cloudVert, fragmentShader: pointFrag, uniforms: { uViewH: viewH, uTwinkle, ...flight } }));
  trackViewport(points, viewH);
  // The points turn with the cloud in the shader (uRot), so their flights stay in the hall's frame.
  points.frustumCulled = false;
  group.add(points);

  // In flight (high tier) every point also draws a short line back to where it just was.
  const uLag = { value: 0.007 };
  let streaks: THREE.LineSegments | null = null;
  if (high) {
    const sGeo = new THREE.InstancedBufferGeometry();
    sGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0]), 3));
    sGeo.setAttribute('aTo', new THREE.InstancedBufferAttribute(positions, 3));
    sGeo.setAttribute('aColor', new THREE.InstancedBufferAttribute(colors, 3));
    sGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seeds, 1));
    sGeo.setAttribute('aFrom', new THREE.InstancedBufferAttribute(from, 3));
    sGeo.setAttribute('aRel', new THREE.InstancedBufferAttribute(rel, 2));
    sGeo.instanceCount = POINT_COUNT;
    streaks = new THREE.LineSegments(sGeo, additive({ emphasis, vertexShader: streakVert, fragmentShader: streakFrag, uniforms: { uLag, ...flight } }));
    streaks.frustumCulled = false;
    streaks.visible = false;
    group.add(streaks);
  }

  /* Graduated frame: three engraved axes and an equator dial --------------------------------- */
  // The instrument round the cloud (frame, probe, ring, links) is there only once the points are.
  const uPresence = { value: 1 };
  const fPos: number[] = [];
  const fA: number[] = [];
  const seg = (a: THREE.Vector3, b: THREE.Vector3, alpha: number) => {
    fPos.push(a.x, a.y, a.z, b.x, b.y, b.z);
    fA.push(alpha, alpha);
  };
  const axes = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
  axes.forEach((ax, i) => {
    seg(ax.clone().multiplyScalar(-4.1), ax.clone().multiplyScalar(4.1), 0.32);
    const side = axes[(i + 1) % 3];
    for (let k = -8; k <= 8; k++) {
      if (k === 0) continue;
      const p = ax.clone().multiplyScalar(k * 0.5);
      const l = k % 2 === 0 ? 0.09 : 0.045;
      seg(p.clone().addScaledVector(side, -l), p.clone().addScaledVector(side, l), 0.45);
    }
  });
  const eqR = 4.3;
  const eqN = 120;
  for (let i = 0; i < eqN; i++) {
    const a0 = (i / eqN) * TAU;
    const a1 = ((i + 1) / eqN) * TAU;
    seg(new THREE.Vector3(Math.cos(a0) * eqR, 0, Math.sin(a0) * eqR), new THREE.Vector3(Math.cos(a1) * eqR, 0, Math.sin(a1) * eqR), 0.3);
    const l = i % 10 === 0 ? 0.16 : 0.06;
    seg(
      new THREE.Vector3(Math.cos(a0) * eqR, 0, Math.sin(a0) * eqR),
      new THREE.Vector3(Math.cos(a0) * (eqR + l), 0, Math.sin(a0) * (eqR + l)),
      i % 10 === 0 ? 0.6 : 0.35,
    );
  }
  const frameGeo = new THREE.BufferGeometry();
  frameGeo.setAttribute('position', new THREE.Float32BufferAttribute(fPos, 3));
  frameGeo.setAttribute('aA', new THREE.Float32BufferAttribute(fA, 1));
  const frame = new THREE.LineSegments(
    frameGeo,
    additive({
      emphasis,
      vertexShader: /* glsl */ `${FOG_GLSL}
        attribute float aA;
        varying float vA;
        varying float vFog;
        void main() {
          vA = aA;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vFog = fogKeep(-mv.z);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: frameFrag,
      uniforms: { uTeal: { value: lin(PALETTE.teal, 2.2) }, uPresence },
    }),
  );
  cloud.add(frame);

  /* Probe, ring, links, neighbours ----------------------------------------------------------- */
  const brass = lin(PALETTE.brass, 1.8);
  const probePos = new THREE.Vector3();
  const nbr: number[] = new Array(K).fill(0);
  const nbrD: number[] = new Array(K).fill(0);

  const hiGeo = new THREE.BufferGeometry();
  hiGeo.userData.dynamicCpu = true;
  const hiPos = new Float32Array((K + 1) * 3);
  const hiLit = new Float32Array(K + 1);
  hiGeo.setAttribute('position', new THREE.BufferAttribute(hiPos, 3));
  hiGeo.setAttribute('aLit', new THREE.BufferAttribute(hiLit, 1));
  const hi = new THREE.Points(
    hiGeo,
    additive({ emphasis, vertexShader: hiVert, fragmentShader: pointFrag, uniforms: { uViewH: viewH, uSize: { value: 0.085 }, uColor: { value: brass } } }),
  );
  hi.frustumCulled = false;
  trackViewport(hi, viewH);
  cloud.add(hi);

  const uRadius = { value: 0.001 };
  const uAlpha = { value: 0 };
  const uSweep = { value: 0 };
  const ring = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    additive({ emphasis, vertexShader: ringVert, fragmentShader: ringFrag, uniforms: { uRadius, uAlpha, uSweep, uBrass: { value: brass } } }),
  );
  ring.frustumCulled = false;
  cloud.add(ring);

  const linkPos = new Float32Array(K * 2 * 3);
  const linkIdx = new Float32Array(K * 2);
  const linkEnd = new Float32Array(K * 2);
  for (let i = 0; i < K; i++) {
    linkIdx[i * 2] = linkIdx[i * 2 + 1] = i;
    linkEnd[i * 2] = 0;
    linkEnd[i * 2 + 1] = 1;
  }
  const linkGeo = new THREE.BufferGeometry();
  linkGeo.userData.dynamicCpu = true;
  linkGeo.setAttribute('position', new THREE.BufferAttribute(linkPos, 3));
  linkGeo.setAttribute('aIdx', new THREE.BufferAttribute(linkIdx, 1));
  linkGeo.setAttribute('aEnd', new THREE.BufferAttribute(linkEnd, 1));
  const uGrow = { value: new Array(K).fill(0) as number[] };
  const uLinkAlpha = { value: 0 };
  const links = new THREE.LineSegments(
    linkGeo,
    additive({ emphasis, vertexShader: linkVert, fragmentShader: linkFrag, uniforms: { uProbe: { value: probePos }, uGrow, uBrass: { value: brass }, uAlpha: uLinkAlpha } }),
  );
  links.frustumCulled = false;
  cloud.add(links);

  /** Real k-NN: brute force over all 5,740 points, keeping the five smallest distances. */
  const knn = (p: THREE.Vector3) => {
    nbrD.fill(Infinity);
    for (let i = 0; i < POINT_COUNT; i++) {
      const dx = positions[i * 3] - p.x;
      const dy = positions[i * 3 + 1] - p.y;
      const dz = positions[i * 3 + 2] - p.z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d >= nbrD[K - 1]) continue;
      let j = K - 1;
      while (j > 0 && nbrD[j - 1] > d) {
        nbrD[j] = nbrD[j - 1];
        nbr[j] = nbr[j - 1];
        j--;
      }
      nbrD[j] = d;
      nbr[j] = i;
    }
    for (let j = 0; j < K; j++) nbrD[j] = Math.sqrt(nbrD[j]);
  };

  // Probes come from a deterministic sequence: a new submission that resembles an existing one.
  let cycle = -1;
  const startProbe = (n: number) => {
    const r = rng((opts.seed ?? 5740) * 31 + n * 7919);
    const i = Math.floor(r() * POINT_COUNT);
    probePos.set(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    probePos.add(tmp.set(gauss(r), gauss(r), gauss(r)).normalize().multiplyScalar(0.3 + r() * 0.35));
    knn(probePos);
    hiPos.set([probePos.x, probePos.y, probePos.z], 0);
    for (let j = 0; j < K; j++) {
      const k = nbr[j];
      hiPos.set([positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]], (j + 1) * 3);
      linkPos.set([positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]], j * 6);
      linkPos.set([positions[k * 3], positions[k * 3 + 1], positions[k * 3 + 2]], j * 6 + 3);
    }
    (hiGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (linkGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    ring.position.copy(probePos);
  };

  const pose = (t: number) => {
    const n = Math.floor(t / PERIOD);
    if (n !== cycle) {
      cycle = n;
      startProbe(n);
    }
    const u = t - n * PERIOD;
    const appear = smooth(0, 0.4, u);
    const out = 1 - smooth(4.8, 6.0, u);
    const grow = easeInOut(clamp01((u - 0.4) / 2.0));
    const rMax = nbrD[K - 1] * 1.04;
    const rr = Math.max(0.001, grow * rMax);
    const shown = uPresence.value;
    uRadius.value = rr;
    uAlpha.value = appear * out * (grow > 0 ? 1 : 0.4) * shown;
    uSweep.value = u * 3.2;
    hiLit[0] = appear * out * 1.6 * shown;
    for (let j = 0; j < K; j++) {
      // A neighbour lights when the ring reaches it; its link draws over the next 0.35 s.
      const reach = nbrD[j] <= rr + 1e-6 ? 1 : 0;
      const tReach = 0.4 + 2.0 * invEase(clamp01(nbrD[j] / Math.max(rMax, 1e-6)));
      const g = clamp01((u - tReach) / 0.35) * reach;
      uGrow.value[j] = easeInOut(g);
      hiLit[j + 1] = reach * out * (0.8 + 0.2 * Math.sin(u * 6 + j)) * shown;
    }
    uLinkAlpha.value = out * 0.9 * shown;
    (hiGeo.getAttribute('aLit') as THREE.BufferAttribute).needsUpdate = true;
  };

  let t = 2.9; // reduced motion rests mid-cycle: ring grown, links drawn
  pose(t);

  const turn = new THREE.Matrix4();
  /** Where the journey is decides where the points are: a pure function of `v`. */
  const fly = (f: WorldFrame) => {
    const at = f.v;
    let morph = 1;
    let fall = 0;
    let show = true;
    if (at !== undefined) {
      // The calm version has no flights: whole at the station, absent on the way.
      if (f.reduced) show = Math.abs(at - CLOUD_AT) < 0.5;
      else {
        morph = at < CLOUD_AT ? clamp01(at - (CLOUD_AT - 1)) : 1;
        fall = at > CLOUD_AT ? clamp01(at - CLOUD_AT) : 0;
        show = fall < 0.97;
      }
    }
    group.visible = show;
    flight.uMorph.value = morph;
    flight.uFall.value = fall;
    uPresence.value = smooth(0.84, 1, morph) * (1 - smooth(0, 0.1, fall));
    cloud.visible = uPresence.value > 0;
    flight.uRot.value.setFromMatrix4(turn.makeRotationFromEuler(cloud.rotation));
    if (streaks) {
      streaks.visible = show && (morph < 1 || fall > 0);
      // A longer line when the page is thrown than when it is scrubbed.
      uLag.value = 0.007 + 0.01 * Math.min(2, Math.abs(f.velocity ?? 0));
    }
  };
  fly({ reduced: opts.reduced } as WorldFrame);

  return {
    group,
    positions,
    setEmphasis(e) {
      emphasis.value = clamp01(e);
    },
    update(f: WorldFrame) {
      if (f.reduced) {
        uTwinkle.value = 0;
        fly(f);
        return;
      }
      uTwinkle.value = 1;
      const dt = Math.min(f.dt, 0.1);
      t += dt;
      uTime.value = f.t;
      cloud.rotation.y += dt * 0.07;
      cloud.rotation.x = Math.sin(f.t * 0.05) * 0.12;
      fly(f);
      pose(t);
    },
    dispose() {
      disposeTree(group);
    },
  };
}

/** Inverse of easeInOut (cubic), so a neighbour's capture time matches the ring's radius. */
function invEase(y: number) {
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 24; i++) {
    const m = (lo + hi) / 2;
    if (easeInOut(m) < y) lo = m;
    else hi = m;
  }
  return (lo + hi) / 2;
}
