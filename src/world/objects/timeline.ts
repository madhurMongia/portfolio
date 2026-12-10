import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  EMPH_GLSL,
  FOG_GLSL,
  PALETTE,
  SPRITE_FRAG,
  SPRITE_VERT,
  WAVE_GLSL,
  additive,
  clamp01,
  damp,
  disposeTree,
  lin,
  sharePresence,
  trackViewport,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';
import { loadSurfaced } from './surface';

/*
 * Experience as machined rails in depth. Time runs along -z (month 0 = January 2022 at the near
 * end), 0.13 m per month; five rails sit at their actual role date ranges, fanned round the
 * axis inside the year gates, so overlapping roles read as rails side by side over the same
 * span (translucent braces mark each overlap). PepsiCo is brass and live, running into a
 * glowing "now" plane at today's date. Data pulses run along each rail during its span.
 *
 * The solid parts are a Blender model (blender/build_timeline.py, public/models/timeline.glb)
 * wearing the baked finishes of ./surface. The file is a kit: a year gate (a machined T-section
 * ring with engraved graduations: twelve months, four quarters), the clamp that holds a gate on
 * a bed bar, a cast end frame on levelling feet, the two ground bed bars, tie rods, the scale
 * under the gates, a metre of rail, of its porcelain strip, the turned end fitting, and the
 * brass cursor ring of the present. This module assembles the drum from the dates: a gate and
 * two clamps to the year, the rails cut to their roles, the long parts stretched if the axis
 * ever grows past the five years they are made for. One draw per finish.
 *
 * Local origin: the middle of the time axis, on the axis; the feet stand 2.65 m below it.
 * Extent about 4.3 x 4.4 x 8.1 m. Recommended: station `experience`, viewed three-quarter from
 * the near end and a little above.
 */

export interface Timeline extends WorldObject {
  setVelocity(v: number): void;
  setEmphasis(e: number): void;
}

/** Month index from January 2022 (0) of the first day of a month. */
const M = (year: number, month: number) => (year - 2022) * 12 + (month - 1);

export interface Role {
  name: string;
  from: number;
  /** End of the last month, or null for "present". */
  to: number | null;
  live?: boolean;
}

export const ROLES: Role[] = [
  { name: 'StackPro', from: M(2022, 2), to: M(2022, 8) + 1 },
  { name: 'Ringover', from: M(2022, 6), to: M(2023, 12) + 1 },
  { name: 'Samsung', from: M(2024, 1), to: M(2024, 6) + 1 },
  { name: 'Kleros', from: M(2024, 6), to: M(2026, 8) + 1 },
  { name: 'PepsiCo', from: M(2026, 8), to: null, live: true },
];

const PER_MONTH = 0.13;
/** Lit metal is held under the bloom threshold (0.9): only the present and the pulses bloom. */
const HOLD: Record<string, number> = { brass: 0.88, silver: 0.86 };
/** The scroll-velocity wave on the parts that carry `aWave` (the rails; the cradle stands still). */
const WAVE_VERT = /* glsl */ `
  {
    vec4 waveP = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
    waveP = instanceMatrix * waveP;
    #endif
    waveP = modelMatrix * waveP;
    mvPosition.xyz += (viewMatrix * vec4(0.0, waveY(waveP.xyz) * aWave, 0.0, 0.0)).xyz;
    gl_Position = projectionMatrix * mvPosition;
  }`;

const pulseVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
${WAVE_GLSL}
uniform float uTime;
uniform float uZ0[5];
uniform float uZ1[5];
uniform vec2 uXY[5];
uniform vec3 uColA;
uniform vec3 uColB;
attribute vec3 aP; // x: rail, y: phase, z: speed
varying vec3 vColor;
varying float vHard;
void main() {
  int r = int(aP.x + 0.5);
  float z0 = uZ0[r];
  float z1 = uZ1[r];
  float u = fract(aP.y + uTime * aP.z / max(z0 - z1, 0.1));
  vec3 p = vec3(uXY[r], mix(z0, z1, u));
  // Events wind round their rail in a tight helix while they run its span.
  float ang = u * (z0 - z1) * 9.0 + aP.y * 6.2831853 * 3.0;
  p.xy += vec2(cos(ang), sin(ang)) * (0.19 + 0.1 * fract(aP.y * 7.31));
  vec4 wp = modelMatrix * vec4(p, 1.0);
  wp.y += waveY(wp.xyz);
  vec4 mv = viewMatrix * wp;
  float d = -mv.z;
  gl_Position = projectionMatrix * mv;
  float px = spritePx(0.075, d);
  float e = spriteEnergy(px);
  gl_PointSize = min(px, 40.0);
  float ends = smoothstep(0.0, 0.06, u) * (1.0 - smoothstep(0.94, 1.0, u));
  vColor = (r == 4 ? uColB : uColA) * e * ends * fogKeep(d);
  vHard = 9.0;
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

const nowVert = /* glsl */ `
${FOG_GLSL}
uniform float uRadius;
varying vec2 vP;
varying float vFog;
void main() {
  vP = position.xy / uRadius;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const nowFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uBrass;
uniform float uTime;
varying vec2 vP;
varying float vFog;
void main() {
  float r = length(vP);
  if (r > 1.0) discard;
  // A glowing plane of the present: bright rim, soft core, fine scan lines drifting upwards.
  float rim = smoothstep(0.86, 0.995, r) * (1.0 - smoothstep(0.995, 1.0, r));
  float core = exp(-r * r * 2.2) * 0.22;
  float scan = pow(0.5 + 0.5 * sin(vP.y * 90.0 - uTime * 1.5), 8.0) * 0.12 * (1.0 - r);
  float pulse = 0.85 + 0.15 * sin(uTime * 1.7);
  vec3 col = uBrass * (rim * 1.3 + core + scan) * pulse;
  gl_FragColor = vec4(emph(col * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const braceVert = /* glsl */ `
${FOG_GLSL}
${WAVE_GLSL}
varying vec2 vUv;
varying float vFog;
void main() {
  vUv = uv;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  wp.y += waveY(wp.xyz);
  vec4 mv = viewMatrix * wp;
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const braceFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uTeal;
uniform float uLen;
varying vec2 vUv;
varying float vFog;
void main() {
  // Engraved hatching across the overlap, brighter at its two edges.
  float hatch = smoothstep(0.82, 0.98, sin((vUv.x * uLen * 9.0 + vUv.y * 2.0) * 3.14159));
  float edge = 1.0 - smoothstep(0.0, 0.04, min(vUv.x, 1.0 - vUv.x));
  vec3 col = uTeal * (0.1 + hatch * 0.35 + edge * 0.7);
  gl_FragColor = vec4(emph(col * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

export async function create(opts: ObjectOptions & { now?: Date; base?: string }): Promise<Timeline> {
  const high = opts.quality === 'high';
  const group = new THREE.Group();
  group.name = 'timeline';
  group.userData.extent = 7.8;
  const emphasis = { value: 1 };
  const velocity = { value: 0 };
  const waveTime = { value: 0 };
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const v = new THREE.Vector3();
  const sc = new THREE.Vector3();

  const now = opts.now ?? new Date();
  const nowMonth = Math.max(M(2026, 8) + 1, (now.getUTCFullYear() - 2022) * 12 + now.getUTCMonth() + now.getUTCDate() / 31);
  const span = Math.max(60, Math.ceil(nowMonth / 12) * 12);
  const z = (m: number) => (span / 2 - m) * PER_MONTH;

  /* The model ---------------------------------------------------------------------------------- */
  const surfaced = await loadSurfaced({
    base: opts.base ?? import.meta.env.BASE_URL,
    asset: 'timeline',
    quality: opts.quality,
    scale: 10,
    emphasis,
    hold: (finish) => HOLD[finish] ?? 0.8,
    tint: { porcelain: 0.6 },
  });
  const root = surfaced.scene;
  root.updateMatrixWorld(true);
  const need = (name: string) => {
    const o = root.getObjectByName(name);
    if (!o) throw new Error(`timeline.glb: node "${name}" is missing`);
    return o;
  };
  const meshesOf = (o: THREE.Object3D) => {
    const out: THREE.Mesh[] = [];
    o.traverse((x) => {
      if ((x as THREE.Mesh).isMesh) out.push(x as THREE.Mesh);
    });
    return out;
  };
  const finishOf = (m: THREE.Mesh) => (m.material as THREE.Material).name;
  /** A node's one part in a finish. */
  const part = (name: string, finish: string) => {
    const mesh = meshesOf(need(name)).find((m) => finishOf(m) === finish);
    if (!mesh) throw new Error(`timeline.glb: "${name}" has no ${finish} part`);
    return mesh;
  };
  const extra = (name: string, key: string, fallback: number) => {
    const x = need(name).userData[key];
    return typeof x === 'number' ? x : fallback;
  };

  /**
   * Adds the rails' flex to a finish, after its own patch (the baked finish of ./surface), and
   * for the live parts their light: added after the finish's radiance hold, so it still blooms.
   */
  const derive = <T extends THREE.MeshStandardMaterial>(src: T, glow?: { value: THREE.Color }) => {
    const m = src.clone() as T;
    sharePresence(src, m);
    const before = src.onBeforeCompile;
    const key = src.customProgramCacheKey();
    m.onBeforeCompile = (s, r) => {
      before.call(m, s, r);
      s.uniforms.uVelocity = velocity;
      s.uniforms.uWaveTime = waveTime;
      s.vertexShader = s.vertexShader
        .replace('#include <common>', `#include <common>\n${WAVE_GLSL}\nattribute float aWave;`)
        .replace('#include <project_vertex>', `#include <project_vertex>\n${WAVE_VERT}`);
      if (glow) {
        s.uniforms.uLive = glow;
        s.fragmentShader = s.fragmentShader
          .replace('#include <common>', '#include <common>\nuniform vec3 uLive;')
          .replace('#include <tonemapping_fragment>', 'gl_FragColor.rgb += emph(uLive);\n#include <tonemapping_fragment>');
      }
    };
    m.customProgramCacheKey = () => `${key}-rail${glow ? '-live' : ''}`;
    return m;
  };

  /**
   * One finish, one draw: every part is copied into its finish's frame (plain float attributes,
   * its place and stretch applied) and the copies are merged. `aWave` says whether a vertex
   * flexes with the scroll.
   */
  interface Lot {
    material: THREE.Material;
    frame: THREE.Matrix4;
    toFrame: THREE.Matrix4;
    geos: THREE.BufferGeometry[];
  }
  const lots = new Map<string, Lot>();
  const lot = (name: string, material: THREE.Material, turn = 0) => {
    const frame = new THREE.Matrix4().makeRotationY(turn);
    const made: Lot = { material, frame, toFrame: frame.clone().invert(), geos: [] };
    lots.set(name, made);
    return made;
  };
  const copy = (src: THREE.BufferGeometry, at: THREE.Matrix4, into: Lot, wave = 0) => {
    const g = new THREE.BufferGeometry();
    const n = src.getAttribute('position').count;
    for (const [name, size] of [['position', 3], ['normal', 3], ['uv', 2]] as const) {
      const a = src.getAttribute(name);
      const out = new Float32Array(n * size);
      for (let i = 0; i < n; i++) {
        out[i * size] = a.getX(i);
        out[i * size + 1] = a.getY(i);
        if (size === 3) out[i * size + 2] = a.getZ(i);
      }
      g.setAttribute(name, new THREE.BufferAttribute(out, size));
    }
    const index = src.getIndex();
    if (index) g.setIndex(new THREE.BufferAttribute(Uint32Array.from(index.array), 1));
    g.applyMatrix4(m4.multiplyMatrices(into.toFrame, at));
    g.setAttribute('aWave', new THREE.BufferAttribute(new Float32Array(n).fill(wave), 1));
    into.geos.push(g);
  };
  /** Every part of a node, each into its own finish. */
  const place = (name: string, at: THREE.Matrix4, wave = 0) => {
    for (const mesh of meshesOf(need(name))) {
      const into = lots.get(finishOf(mesh));
      if (into) copy(mesh.geometry, new THREE.Matrix4().multiplyMatrices(at, mesh.matrixWorld), into, wave);
    }
  };
  const at = (x: number, y: number, zz: number, sz = 1, turnZ = 0) =>
    new THREE.Matrix4().compose(new THREE.Vector3(x, y, zz), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), turnZ), new THREE.Vector3(1, 1, sz));

  const hoopMesh = part('hoop', 'silver_turned');
  const turnedMat = hoopMesh.material as THREE.MeshStandardMaterial;
  const brassLin = lin(PALETTE.brass, 1);
  const glow = { value: brassLin.clone().multiplyScalar(0.45) };
  const petrol = lot('petrol', derive(part('rail', 'petrol').material as THREE.MeshStandardMaterial));
  // Brushed parts run along the drum: the finish's streaks follow a mesh's own x.
  lot('silver', part('bar', 'silver').material as THREE.Material, Math.PI / 2);
  lot('porcelain', derive(part('inlay', 'porcelain').material as THREE.MeshStandardMaterial));
  const ink = lot('ink', derive(part('hoop', 'ink').material as THREE.MeshStandardMaterial));
  const live = lot('live', derive(part('rail_live', 'brass').material as THREE.MeshStandardMaterial, glow), Math.PI / 2);

  /* Year gates, clamps and the cradle ----------------------------------------------------------- */
  const years = span / 12;
  const stretch = years / extra('hoop', 'years', 5);
  const gates = new THREE.InstancedMesh(hoopMesh.geometry, turnedMat, years + 1);
  gates.name = 'timeline-gates';
  // A turned part's own +y is its axis (the drum's +z): gates differ by a step along it.
  gates.quaternion.copy(need('hoop').quaternion);
  const toTurned = gates.quaternion.clone().invert();
  const clampAngle = extra('clamp', 'angle', 0.4887);
  for (let y = 0; y <= years; y++) {
    const gz = z(y * 12);
    gates.setMatrixAt(y, m4.compose(v.set(0, 0, gz).applyQuaternion(toTurned), q.identity(), sc.set(1, 1, 1)));
    place('hoop', at(0, 0, gz)); // its engraving: the gate itself is drawn above
    for (const side of [-1, 1]) place('clamp', at(0, 0, gz, 1, side * clampAngle));
  }
  group.add(gates);
  const saddleAt = extra('saddle', 'at', 3.12) * stretch;
  for (const end of [-1, 1]) place('saddle', at(0, 0, end * saddleAt));
  for (const name of ['bar', 'rod']) {
    place(name, at(0, 0, 0, stretch));
    place(name, at(-2 * extra(name, 'x', 0), 0, 0, stretch));
  }
  place('scale', at(0, 0, 0, stretch));

  /* Rails -------------------------------------------------------------------------------------- */
  const angles = [160, 126, 92, 58, 24].map((d) => (d * Math.PI) / 180);
  const railXY = angles.map((a) => new THREE.Vector2(Math.cos(a) * 1.35, Math.sin(a) * 1.35 - 0.25));
  const z0s: number[] = [];
  const z1s: number[] = [];
  const capMesh = part('cap', 'silver_turned');
  capMesh.geometry.setAttribute('aWave', new THREE.BufferAttribute(new Float32Array(capMesh.geometry.getAttribute('position').count).fill(1), 1));
  const caps = new THREE.InstancedMesh(capMesh.geometry, derive(turnedMat), ROLES.length * 2);
  caps.name = 'timeline-caps';
  caps.quaternion.copy(need('cap').quaternion);
  // Month marks: a printed line, reading the mask's neutral texel like the model's own engraving.
  const inkUv = part('hoop', 'ink').geometry.getAttribute('uv');
  const mark = new THREE.BoxGeometry(1, 1, 1);
  const markUv = mark.getAttribute('uv');
  for (let i = 0; i < markUv.count; i++) markUv.setXY(i, inkUv.getX(0), inkUv.getY(0));
  const tick = (x: number, y: number, zz: number, w: number, wave: number) =>
    copy(mark, m4.compose(v.set(x, y + 0.001, zz), q.identity(), sc.set(w, 0.002, 0.012)).clone(), ink, wave);
  const railGeo = part('rail', 'petrol').geometry;
  const liveGeo = part('rail_live', 'brass').geometry;
  const inlayTop = extra('inlay', 'top', 0.079);
  ROLES.forEach((role, i) => {
    const end = role.to ?? nowMonth;
    const zA = z(role.from);
    const zB = z(end);
    z0s.push(zA);
    z1s.push(zB);
    const len = zA - zB;
    const { x, y } = railXY[i];
    // The model's metre of rail runs from z = 0 to z = -1.
    if (role.live) copy(liveGeo, at(x, y, zA, len), live, 1);
    else copy(railGeo, at(x, y, zA, len), petrol, 1);
    place('inlay', at(x, y, zA - 0.03, Math.max(len - 0.06, 0.05)), 1);
    [zA, zB].forEach((zz, k) => caps.setMatrixAt(i * 2 + k, m4.compose(v.set(x, y, zz).applyQuaternion(toTurned), q.identity(), sc.set(1, 1, 1))));
    // Month graduations on the porcelain strip.
    for (let m = Math.ceil(role.from); m <= Math.floor(end); m++) {
      if (zA - z(m) < 0.05 || z(m) - zB < 0.05) continue; // under an end fitting
      tick(x, y + inlayTop, z(m), m % 12 === 0 ? 0.14 : 0.08, 1);
    }
  });
  group.add(caps);
  // The scale under the gates, graduated in months.
  const scaleTop = extra('scale', 'top', -2.21);
  const scaleW = extra('scale', 'width', 0.24);
  for (let m = 0; m <= span; m++) tick(0, scaleTop, z(m), m % 12 === 0 ? scaleW * 0.84 : m % 6 === 0 ? scaleW * 0.6 : scaleW * 0.4, 0);

  for (const [name, { material, frame, geos }] of lots) {
    if (!geos.length) continue;
    const geo = mergeGeometries(geos);
    geos.forEach((g) => g.dispose());
    if (!geo) continue;
    const mesh = new THREE.Mesh(geo, material);
    mesh.name = `timeline-${name}`;
    mesh.applyMatrix4(frame);
    group.add(mesh);
  }
  mark.dispose();

  /* Overlap braces --------------------------------------------------------------------------- */
  for (let i = 0; i < ROLES.length - 1; i++) {
    const a = ROLES[i];
    const b = ROLES[i + 1];
    const from = Math.max(a.from, b.from);
    const to = Math.min(a.to ?? nowMonth, b.to ?? nowMonth);
    if (to <= from) continue;
    const pa = railXY[i];
    const pb = railXY[i + 1];
    const g = new THREE.BufferGeometry();
    const zA = z(from);
    const zB = z(to);
    g.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([pa.x, pa.y, zA, pa.x, pa.y, zB, pb.x, pb.y, zA, pb.x, pb.y, zB], 3),
    );
    g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 1, 1], 2));
    g.setIndex([0, 1, 2, 2, 1, 3]);
    const brace = new THREE.Mesh(
      g,
      additive({
        emphasis,
        side: THREE.DoubleSide,
        vertexShader: braceVert,
        fragmentShader: braceFrag,
        uniforms: { uTeal: { value: lin(PALETTE.teal, 2.4) }, uLen: { value: (to - from) * PER_MONTH }, uVelocity: velocity, uWaveTime: waveTime },
      }),
    );
    group.add(brace);
  }

  /* Now -------------------------------------------------------------------------------------- */
  // The present is a brass cursor ring inside the gates, a lit plane across its bore.
  const uTime = { value: 0 };
  const zNow = z(nowMonth);
  const bore = extra('now', 'inner', 1.965);
  const nowPlane = new THREE.Mesh(
    new THREE.CircleGeometry(bore, high ? 96 : 64),
    additive({
      emphasis,
      side: THREE.DoubleSide,
      vertexShader: nowVert,
      fragmentShader: nowFrag,
      uniforms: { uBrass: { value: lin(PALETTE.brass, 1.5) }, uTime, uRadius: { value: bore } },
    }),
  );
  nowPlane.position.z = zNow - 0.12;
  group.add(nowPlane);
  const ringMesh = part('now', 'brass_turned');
  ringMesh.geometry.setAttribute('aWave', new THREE.BufferAttribute(new Float32Array(ringMesh.geometry.getAttribute('position').count), 1));
  const nowRing = new THREE.Mesh(ringMesh.geometry, derive(ringMesh.material as THREE.MeshStandardMaterial, glow));
  nowRing.name = 'timeline-now';
  nowRing.quaternion.copy(need('now').quaternion);
  nowRing.position.z = zNow - 0.12;
  group.add(nowRing);

  /* Pulses ----------------------------------------------------------------------------------- */
  const perRail = high ? 140 : 40;
  const pN = perRail * ROLES.length;
  const aP = new Float32Array(pN * 3);
  for (let i = 0; i < pN; i++) {
    const r = Math.floor(i / perRail);
    aP.set([r, (i % perRail) / perRail, r === 4 ? 0.5 : 0.28], i * 3);
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pN * 3), 3));
  pGeo.setAttribute('aP', new THREE.BufferAttribute(aP, 3));
  const viewH = { value: 1000 };
  const pulses = new THREE.Points(
    pGeo,
    additive({
      emphasis,
      vertexShader: pulseVert,
      fragmentShader: pointFrag,
      uniforms: {
        uViewH: viewH,
        uTime,
        uVelocity: velocity,
        uWaveTime: waveTime,
        uZ0: { value: z0s },
        uZ1: { value: z1s },
        uXY: { value: railXY },
        uColA: { value: lin(PALETTE.teal, 3.2) },
        uColB: { value: lin(PALETTE.brass, 2.0) },
      },
    }),
  );
  pulses.frustumCulled = false;
  trackViewport(pulses, viewH);
  group.add(pulses);

  let clock = 4;
  let velTarget = 0;
  return {
    group,
    setVelocity(x) {
      velTarget = Math.max(-4, Math.min(4, x));
    },
    setEmphasis(x) {
      emphasis.value = clamp01(x);
    },
    update(f: WorldFrame) {
      if (f.reduced) {
        velocity.value = 0;
        return;
      }
      const dt = Math.min(f.dt, 0.1);
      clock += dt;
      uTime.value = clock;
      waveTime.value = f.t;
      velocity.value = damp(velocity.value, velTarget, 6, dt);
      // The live rail and the cursor ring breathe with the present.
      glow.value.copy(brassLin).multiplyScalar(0.4 + 0.12 * Math.sin(clock * 1.7));
    },
    dispose() {
      disposeTree(group);
      disposeTree(root);
      surfaced.dispose();
    },
  };
}
