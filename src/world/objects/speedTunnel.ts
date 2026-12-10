import * as THREE from 'three';
import { deinterleaveGeometry, mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  EMPH_GLSL,
  FOG_GLSL,
  PALETTE,
  additive,
  clamp01,
  damp,
  disposeTree,
  lin,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';
import { loadSurfaced } from './surface';

/*
 * Ringover's transfer comparison on one physical time axis: one metre is one second.
 *
 * The old lane (x = -3.2) is a single-file track 1,200 m long (the source says OVER twenty
 * minutes): rails on pressed sleepers, a sleeper every second (for the first hundred), a hoop
 * every ten, a portal with a lit numeral every minute. The new lane (x = +2.5) is a linear-motor
 * track seven metres long, its brass deck one plate to the second, that ends in a finish gate.
 * Both carry the same load, up to 1,000 records, drawn as the same small tiles: on the old lane
 * they leave a 10 x 10 x 10 stack one at a time, 1.2 m apart; on the new lane the whole stack
 * crosses at once. This illustrates the profile statement; it is not a reconstructed benchmark.
 *
 * The solid parts are a Blender model (blender/build_speed.py, public/models/speed.glb) wearing
 * the baked finishes of ./surface: what stands once is one node, what repeats (ten metres of
 * track, a hoop, a portal, a record) is a prototype instanced here. The lights, the numerals and
 * the records' motion are this module's.
 *
 * setElapsed(seconds) is the DOM figure's 500x replay: while 0 < seconds < 1200 the lanes show
 * exactly that moment. At 0 or 1200 (the figure armed or finished, both of which it draws as the
 * final state) the object rests: the old lane lit to twenty minutes, the stack docked in the
 * gate, and then, at real speed, records trickling down the old lane at one metre a second
 * while the stack re-runs its seven metres beside them.
 *
 * Origin: the shared start line, y = 0 the running surface, front toward +z. The hall floor is
 * at y = -0.35 and the beds lie on it: nothing here goes below. View from the near end; do not
 * fit the 1,200 m extent into a frame.
 */
export interface SpeedTunnel extends WorldObject {
  setEmphasis(e: number): void;
  setElapsed(seconds: number): void;
  /** Scroll velocity (viewports/s, signed): the lit trail and the records ripple with it. */
  setVelocity(v: number): void;
}

const BEFORE_S = 20 * 60;
const AFTER_S = 7;
const RECORDS = 1000;
const GAP = BEFORE_S / RECORDS; // metres (seconds) between two records on the old lane
const X0 = -3.2; // old lane
const X1 = 2.5; // new lane
const TOK = 0.14; // one record tile (the model's `record`)
const PITCH = 0.2;
const STACK_Z = 4.5 * PITCH + TOK / 2; // centre of a stack whose front face is on the start line
const HOLD = 6; // seconds the finished replay is held before the lanes run at real speed
const TILE_HOLD = '0.86'; // a lit tile's radiance stays under the bloom threshold (0.9)
const LOOP = 20 * GAP; // 24 s: the stack departs with a record on the old lane
const DEPART = 14 * GAP; // 16.8 s into the loop, so the finish stands lit two thirds of the time

const f2 = (n: number) => n.toFixed(4);

/* Records are machined tiles: a standard material whose vertices are placed per instance. */
const TOKEN_PARS = /* glsl */ `
attribute vec4 aT; // kind (0 on the old lane, 1 old stack, 2 new stack), then index or grid cell
uniform float uElapsed;
uniform float uFlow;
uniform float uQueue;
uniform float uStackZ;
uniform float uStackK;
uniform float uDock;
uniform float uMark;
uniform float uHead;
uniform float uTime;
uniform float uVel;
uniform float uAlive;
uniform vec3 uTileCool;
uniform vec3 uTileBrass;
uniform vec3 uTileWait;
varying vec3 vTint;
varying vec3 vGlow;
varying float vMetal;
`;

const TOKEN_BEGIN = /* glsl */ `
vec3 tokC;
float tokS;
if (aT.x < 0.5) {
  // Record i is done at (i + 1) * GAP seconds and rides the lane 1.2 m behind the one before.
  float done = (aT.y + 1.0) * ${f2(GAP)};
  float dist = aT.y * ${f2(GAP)} + uFlow;
  tokS = step(done, uElapsed + 0.0005);
  float hop = max(0.0, sin(dist * 0.7 - uTime * 6.0)) * uVel * 0.07;
  tokC = vec3(${f2(X0)}, ${f2(TOK * 0.5 + 0.004)} + hop, -dist);
  float live = max(exp(-max(uElapsed - done, 0.0) / 16.0) * uHead, 1.0 - smoothstep(0.25, 0.45, abs(dist - uMark)));
  live = clamp(live, 0.0, 1.0);
  vTint = mix(uTileCool, uTileBrass, live);
  vMetal = live;
  vGlow = mix(uTileCool * 0.1, uTileBrass * 2.6, live);
} else {
  vec3 g = (aT.yzw - vec3(4.5, 0.0, 4.5)) * ${f2(PITCH)};
  g.y += ${f2(TOK * 0.5 + 0.004)};
  if (aT.x < 1.5) {
    // The waiting stack empties from the top, a record at a time.
    tokC = vec3(${f2(X0)}, 0.0, ${f2(STACK_Z + 0.1)}) + g;
    tokS = step(aT.z * 100.0 + aT.w * 10.0 + aT.y + 0.5, uQueue * ${RECORDS}.0);
    vTint = uTileWait;
    vMetal = 0.55;
    vGlow = vec3(0.0);
  } else {
    tokC = vec3(${f2(X1)}, 0.0, uStackZ) + g;
    tokS = uStackK;
    float sweep = exp(-pow((g.y - mod(uTime * 0.45, 5.0) + 0.5) / 0.1, 2.0)) * uAlive;
    vTint = uTileBrass;
    vMetal = 1.0;
    vGlow = uTileBrass * (0.1 + 0.2 * uDock + 1.3 * sweep * uDock);
  }
}
// Past seventy metres a tile is under a pixel: it shrinks away and the lit rails carry on.
#ifndef TOKEN_SHADOW
if (aT.x < 0.5) tokS *= 1.0 - smoothstep(70.0, 130.0, -(modelViewMatrix * vec4(tokC, 1.0)).z);
#else
if (aT.x < 0.5) tokS *= step(-tokC.z, 30.0);
#endif
vec3 transformed = tokC + position * tokS;
`;

/* Lit strips: kind 0 follows the old lane's head, 1 the new lane's, 2 the finish, 3 is the head. */
const LIGHT_GLSL = /* glsl */ `
uniform float uElapsed;
uniform float uAfter;
uniform float uDock;
uniform float uHead;
uniform float uTime;
uniform float uVel;
uniform vec3 uCool;
uniform vec3 uBrass;
uniform vec3 uGhost;
vec3 lampColor(float kind, float dist) {
  if (kind < 0.5) {
    float lit = smoothstep(0.0, 1.0, uElapsed - dist);
    float hot = exp(-max(uElapsed - dist, 0.0) / 45.0) * uHead;
    float ripple = 1.0 + uVel * 0.45 * sin(dist * 0.35 - uTime * 7.0);
    return mix(uGhost, mix(uCool, uBrass * 1.3, hot) * ripple, lit);
  }
  if (kind < 1.5) return mix(uGhost, uBrass, smoothstep(0.0, 0.12, uAfter - dist));
  if (kind < 2.5) return mix(uGhost * 1.7, uBrass, uDock);
  return uBrass * uHead;
}`;

const lightVert = /* glsl */ `
${FOG_GLSL}
attribute vec3 aL; // kind, intensity, the distance from which a strip keeps its apparent width
uniform float uElapsed;
varying float vDist;
varying float vFog;
varying vec2 vL;
void main() {
  vec4 p = instanceMatrix * vec4(position, 1.0);
  if (aL.x > 2.5) p.z -= uElapsed;
  vDist = -p.z;
  vL = aL.xy;
  float d = -(modelViewMatrix * p).z;
  // A strip a few centimetres wide is under a pixel at fifty metres: past aL.z it widens with
  // distance instead, so the lit rails still draw a line where the lane meets the fog.
  if (aL.z > 0.0) {
    float cx = instanceMatrix[3].x;
    p.x = cx + (p.x - cx) * max(1.0, d / aL.z);
  }
  vFog = fogKeep(d);
  gl_Position = projectionMatrix * modelViewMatrix * p;
}`;

const lightFrag = /* glsl */ `
${EMPH_GLSL}
${LIGHT_GLSL}
varying float vDist;
varying float vFog;
varying vec2 vL;
void main() {
  gl_FragColor = vec4(emph(lampColor(vL.x, vDist) * vL.y * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const numeralVert = /* glsl */ `
${FOG_GLSL}
attribute vec4 aN; // atlas column, row, distance along the lane, kind
uniform vec2 uCell;
varying vec2 vUv;
varying vec2 vN;
varying float vFog;
void main() {
  vUv = vec2((aN.x + uv.x) * uCell.x, 1.0 - (aN.y + 1.0 - uv.y) * uCell.y);
  vN = aN.zw;
  vec4 mv = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const numeralFrag = /* glsl */ `
${EMPH_GLSL}
${LIGHT_GLSL}
uniform sampler2D uMap;
varying vec2 vUv;
varying vec2 vN;
varying float vFog;
void main() {
  float a = texture2D(uMap, vUv).r;
  gl_FragColor = vec4(emph(lampColor(vN.y, vN.x) * a * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const FONT = '600 118px "IBM Plex Sans", system-ui, sans-serif';
const UNIT_FONT = '500 44px "IBM Plex Sans", system-ui, sans-serif';
const CELL_W = 176;
const CELL_H = 112;

/* The model's measures (blender/build_speed.py), by which the lights are set on it. */
const STRIP_X = 1.1; // the new lane's brass wear strips, either side of its axis
const STRIP_H = 0.09; // their tops
const STUD_X = 1.2; // the land beside a strip, where a stud marks each second
const DECK = 1.01; // half the deck's width
const GATE_W = 1.42; // the finish gate: half its opening
const GATE_H = 3.0;
const GATE_MID = AFTER_S + 0.22; // the middle of its depth, where the light curtain stands
const RIB_W = 1.05; // a hoop: its posts' centres
const RIB_H = 4.2;
const MIN_W = 1.3; // a minute portal
const MIN_H = 4.6;
const SEGMENT = 10; // metres of track in the `old_near` prototype
const NEAR = 100; // the old lane is built from that prototype this far; then the model's `far`

export async function create(opts: ObjectOptions & { base?: string }): Promise<SpeedTunnel> {
  const high = opts.quality === 'high';
  const group = new THREE.Group();
  group.name = 'speedTunnel';
  group.userData.extent = BEFORE_S + 1;
  group.userData.timeScale = { unitsPerSecond: 1, beforeSeconds: BEFORE_S, afterSeconds: AFTER_S };
  group.userData.elapsedSeconds = BEFORE_S;
  const emphasis = { value: 1 };

  /* ---------------------------------------------------------------- the model */
  // Brushed brass and silver under the station's lamp: every finish is held under the bloom
  // threshold (0.9), so only the lights below bloom.
  const surfaced = await loadSurfaced({
    base: opts.base ?? import.meta.env.BASE_URL,
    asset: 'speed',
    quality: opts.quality,
    scale: 12,
    emphasis,
    hold: (finish) => (finish === 'brass' ? 0.88 : finish === 'silver' ? 0.86 : 0.8),
  });
  const root = surfaced.scene;
  const need = (name: string) => {
    const o = root.getObjectByName(name);
    if (!o) throw new Error(`speed.glb: node "${name}" is missing`);
    o.updateMatrix();
    return o;
  };
  const meshesOf = (o: THREE.Object3D) => {
    const out: THREE.Mesh[] = [];
    o.traverse((x) => {
      if ((x as THREE.Mesh).isMesh) out.push(x as THREE.Mesh);
    });
    return out;
  };
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const v = new THREE.Vector3();
  const sc = new THREE.Vector3();
  const END = -BEFORE_S;
  const FIN = -AFTER_S;

  // What stands once: the new lane, its gate, the start line, the old lane's apron. The old
  // lane past the prototypes (`far`: bed, rails, the rail along the hoops' crowns) joins it,
  // one draw per finish.
  const lane = need('lane');
  const far = need('far');
  const toLane = lane.matrix.clone().invert().multiply(far.matrix);
  for (const part of meshesOf(far)) {
    const host = meshesOf(lane).find((m) => m.material === part.material);
    if (!host) continue;
    deinterleaveGeometry(host.geometry);
    deinterleaveGeometry(part.geometry);
    const merged = mergeGeometries([host.geometry, part.geometry.applyMatrix4(toLane)]);
    if (!merged) continue;
    host.geometry.dispose();
    part.geometry.dispose();
    host.geometry = merged;
    part.removeFromParent();
  }
  if (!meshesOf(far).length) far.removeFromParent();
  // The clear cover over the coils mirrors the hall's roof lights once the station's probe is
  // in it, and at this grazing angle it mirrors them whole: a sheen, held far under the bloom
  // threshold, or nine metres of glass flare white.
  for (const part of meshesOf(need('cover'))) {
    const glass = part.material as THREE.MeshStandardMaterial;
    glass.onBeforeCompile = (sh) => {
      sh.uniforms.uMix = emphasis;
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>\n${EMPH_GLSL}`)
        .replace(
          '#include <tonemapping_fragment>',
          'gl_FragColor.rgb *= 0.14 / max(0.14, max(gl_FragColor.r, max(gl_FragColor.g, gl_FragColor.b)));\ngl_FragColor.rgb = emph(gl_FragColor.rgb);\n#include <tonemapping_fragment>',
        );
    };
    glass.customProgramCacheKey = () => 'speed-cover';
  }
  group.add(root);

  /** A prototype of the model, drawn at each distance down a lane (one draw per finish). */
  const repeat = (name: string, x: number, at: number[], noShadow = false) => {
    if (!at.length) return;
    const proto = need(name);
    for (const part of meshesOf(proto)) {
      const mesh = new THREE.InstancedMesh(part.geometry, part.material, at.length);
      at.forEach((s, i) => mesh.setMatrixAt(i, m4.compose(v.set(x, 0, -s), proto.quaternion, proto.scale)));
      mesh.computeBoundingSphere();
      mesh.name = `speed-${name}${noShadow ? '-far' : ''}`;
      if (noShadow) mesh.userData.noShadow = true;
      group.add(mesh);
    }
  };
  // Rails on sleepers, ten metres at a time, as far as a sleeper can be told from the next.
  const segments: number[] = [];
  for (let s = 0; s < NEAR; s += SEGMENT) segments.push(s);
  repeat('old_near', X0, segments.filter((s) => s < 30));
  repeat('old_near', X0, segments.filter((s) => s >= 30), true);
  need('old_near').removeFromParent();
  // A hoop every ten seconds, a portal every sixty (past 400 m the fog hides all solid hoops).
  const ribAt: number[] = [];
  for (let s = 10; s < BEFORE_S; s += 10) if (s % 60 !== 0 && (high ? s <= 400 : s <= 300)) ribAt.push(s);
  repeat('rib', X0, ribAt.filter((s) => s <= 30));
  repeat('rib', X0, ribAt.filter((s) => s > 30), true);
  need('rib').removeFromParent();
  const minutes = BEFORE_S / 60;
  const visibleGates = Array.from({ length: Math.min(minutes, 7) }, (_, i) => (i + 1) * 60);
  repeat('gate', X0, visibleGates, true);
  need('gate').removeFromParent();
  // The record tile; the phone tier draws it without its notch.
  const record = need(high ? 'record' : 'record_lo') as THREE.Mesh;
  const tile = record.geometry;
  need('record').removeFromParent();
  need('record_lo').removeFromParent();

  /* ---------------------------------------------------------------- lit strips */
  const shared = {
    uElapsed: { value: BEFORE_S },
    uAfter: { value: AFTER_S },
    uDock: { value: 1 },
    uHead: { value: 0 },
    uTime: { value: 0 },
    uVel: { value: 0 },
    uCool: { value: lin(PALETTE.porcelain, 0.95).lerp(lin(PALETTE.teal, 1.6), 0.16) },
    // Lit, not neon: enough to catch the bloom with a tight halo.
    uBrass: { value: lin(PALETTE.brass, 1.45) },
    uGhost: { value: lin(PALETTE.teal, 0.22) },
  };
  const lamps: number[] = []; // x, y, z, w, h, d, kind, intensity, keep-width distance
  const lamp = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, kind: number, k: number, keep = 0) =>
    lamps.push((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, Math.abs(x1 - x0), Math.abs(y1 - y0), Math.abs(z1 - z0), kind, k, keep);
  // The trail: both rail heads, lit as far as the old path has got.
  for (const side of [-1, 1]) lamp(X0 + side * 0.62 - 0.014, X0 + side * 0.62 + 0.014, 0.11, 0.122, 0, END, 0, 0.85, 14);
  // A third line overhead, along the ribs' crowns.
  lamp(X0 - 0.014, X0 + 0.014, RIB_H - 0.014, RIB_H - 0.002, -10, END, 0, 0.85, 14);
  for (const s of ribAt) {
    const z = -s + 0.051;
    for (const side of [-1, 1]) lamp(X0 + side * RIB_W - 0.012, X0 + side * RIB_W + 0.012, 0.12, RIB_H - 0.1, z, z + 0.012, 0, 1);
    lamp(X0 - RIB_W, X0 + RIB_W, RIB_H - 0.062, RIB_H - 0.038, z, z + 0.012, 0, 1);
  }
  for (let m = 1; m <= minutes; m++) {
    const z = -m * 60 + 0.161;
    for (const side of [-1, 1]) lamp(X0 + side * (MIN_W - 0.09) - 0.03, X0 + side * (MIN_W - 0.09) + 0.03, 0, MIN_H, z, z + 0.014, 0, 1.5, 45);
    lamp(X0 - MIN_W + 0.12, X0 + MIN_W - 0.12, MIN_H + 0.04, MIN_H + 0.1, z, z + 0.014, 0, 1.5);
  }
  // The head of the old path.
  lamp(X0 - 0.7, X0 + 0.7, 0.02, 0.2, -0.07, 0.07, 3, 1.6);
  // New lane: a line along each wear strip, a stud per second beside it, and the finish.
  for (const side of [-1, 1]) {
    lamp(X1 + side * STRIP_X - 0.016, X1 + side * STRIP_X + 0.016, STRIP_H, STRIP_H + 0.012, 0, FIN, 1, 0.6);
    for (let s = 1; s <= AFTER_S; s++) lamp(X1 + side * STUD_X - 0.026, X1 + side * STUD_X + 0.026, -0.004, 0.014, -s + 0.04, -s + 0.11, 1, 0.9);
    lamp(X1 + side * (GATE_W - 0.03) - 0.022, X1 + side * (GATE_W - 0.03) + 0.022, 0, GATE_H - 0.06, FIN + 0.031, FIN + 0.043, 2, 1.1);
    // The light curtain: a lens down each rail inside the opening.
    lamp(X1 + side * (GATE_W - 0.136) - 0.007, X1 + side * (GATE_W - 0.136) + 0.007, 0.3, GATE_H - 0.26, -GATE_MID - 0.022, -GATE_MID + 0.022, 2, 1.3);
  }
  lamp(X1 - GATE_W + 0.06, X1 + GATE_W - 0.06, GATE_H - 0.052, GATE_H - 0.008, FIN + 0.031, FIN + 0.043, 2, 1.1);
  lamp(X1 - DECK, X1 + DECK, 0, 0.014, FIN, FIN + 0.07, 2, 1);
  // ...and its beams across the opening, faint in the hall's haze.
  for (let y = 0.45; y < GATE_H - 0.3; y += 0.25) lamp(X1 - GATE_W + 0.14, X1 + GATE_W - 0.14, y - 0.005, y + 0.005, -GATE_MID - 0.005, -GATE_MID + 0.005, 2, 0.22);

  const lampCount = lamps.length / 9;
  const lightMat = additive({ emphasis, fogSoft: 0.42, vertexShader: lightVert, fragmentShader: lightFrag, uniforms: shared });
  const aL = new Float32Array(lampCount * 3);
  const unit = new THREE.BoxGeometry(1, 1, 1);
  unit.setAttribute('aL', new THREE.InstancedBufferAttribute(aL, 3));
  const lights = new THREE.InstancedMesh(unit, lightMat, lampCount);
  for (let i = 0; i < lampCount; i++) {
    const o = i * 9;
    m4.compose(v.set(lamps[o], lamps[o + 1], lamps[o + 2]), q, sc.set(lamps[o + 3], lamps[o + 4], lamps[o + 5]));
    lights.setMatrixAt(i, m4);
    aL.set(lamps.slice(o + 6, o + 9), i * 3);
  }
  lights.frustumCulled = false;
  lights.name = 'speed-lights';
  group.add(lights);

  /* ---------------------------------------------------------------- numerals */
  // Figures stand on the gates like sign lettering: every fifth minute down the old lane, "7 s" at the finish.
  const numbered = high ? minutes : 5;
  const labels: string[] = [];
  // Only every fifth minute is signed (the figure's own axis: 5, 10, 15, 20), each with its
  // unit: no sign stands near enough to the finish to be read together with its "7 s".
  const marks = [5, 10, 15, 20].filter((m) => m <= numbered);
  for (const m of marks) labels.push(`${m} min`);
  labels.push('7 s');
  const cols = high ? 6 : 3;
  const rows = Math.ceil(labels.length / cols);
  const canvas = document.createElement('canvas');
  canvas.width = cols * CELL_W;
  canvas.height = rows * CELL_H;
  const ctx = canvas.getContext('2d');
  const atlas = new THREE.CanvasTexture(canvas);
  atlas.anisotropy = 4;
  let disposed = false;
  const paint = () => {
    if (!ctx || disposed) return;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#fff';
    ctx.font = FONT;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    const cap = ctx.measureText('0').actualBoundingBoxAscent;
    labels.forEach((text, i) => {
      const cx = ((i % cols) + 0.5) * CELL_W;
      const top = Math.floor(i / cols) * CELL_H;
      const base = top + (CELL_H + cap) / 2;
      const minute = /^(\d+) min$/.exec(text);
      if (!minute) {
        ctx.font = FONT;
        ctx.textAlign = 'center';
        ctx.fillText(text, cx, base, CELL_W - 10);
        return;
      }
      // The figure at full size, its unit at half, fitted to the cell together.
      ctx.font = FONT;
      const wn = ctx.measureText(minute[1]).width;
      ctx.font = UNIT_FONT;
      const wu = ctx.measureText(' min').width;
      const k = Math.min(1, (CELL_W - 10) / (wn + wu));
      ctx.save();
      ctx.translate(cx - ((wn + wu) * k) / 2, base);
      ctx.scale(k, 1);
      ctx.textAlign = 'left';
      ctx.font = FONT;
      ctx.fillText(minute[1], 0, 0);
      ctx.font = UNIT_FONT;
      ctx.fillText(' min', wn, 0);
      ctx.restore();
    });
    atlas.needsUpdate = true;
  };
  paint();
  // The page loads IBM Plex Sans; where it lands late (or never) the fallback is already drawn.
  if (typeof document !== 'undefined' && document.fonts) {
    void document.fonts.load(FONT, '0123456789 smin').then(paint, () => undefined);
    void document.fonts.ready.then(paint, () => undefined);
  }
  const numGeo = new THREE.PlaneGeometry(1, 1);
  const aN = new Float32Array(labels.length * 4);
  const numMat = additive({
    emphasis,
    fogSoft: 0.42,
    vertexShader: numeralVert,
    fragmentShader: numeralFrag,
    uniforms: { ...shared, uMap: { value: atlas }, uCell: { value: new THREE.Vector2(1 / cols, 1 / rows) } },
  });
  const numerals = new THREE.InstancedMesh(numGeo, numMat, labels.length);
  labels.forEach((_, i) => {
    const finish = i === labels.length - 1;
    // The digits fill about three quarters of a cell's height.
    const h = finish ? 1.9 : 3.0;
    const y = (finish ? GATE_H + 0.62 : MIN_H + 0.52) + h * 0.47;
    m4.compose(v.set(finish ? X1 : X0, y, finish ? FIN - 0.22 : -marks[i] * 60), q, sc.set((h * CELL_W) / CELL_H, h, 1));
    numerals.setMatrixAt(i, m4);
    aN.set([i % cols, Math.floor(i / cols), finish ? 0 : marks[i] * 60, finish ? 2 : 0], i * 4);
  });
  numGeo.setAttribute('aN', new THREE.InstancedBufferAttribute(aN, 4));
  numerals.frustumCulled = false;
  numerals.name = 'speed-numerals';
  group.add(numerals);

  /* ---------------------------------------------------------------- records */
  // Past 130 m the vertex shader shrinks flowing tiles to 0; 140/120 tiles span 168/144 m, covering
  // every reachable camera depth (including the v=6.35 exit) while skipping always-zero-scale tiles.
  const flowing = high ? 140 : 120;
  const tok: number[] = [];
  for (let i = 0; i < flowing; i++) tok.push(0, i, 0, 0);
  // Place kind 2 (new stack) before kind 1 (old waiting stack) so instanceCount can skip hidden
  // waiting-stack tiles whenever uQueue < 1 (including 0 at rest).
  for (const kind of [2, 1]) {
    for (let y = 0; y < 10; y++) {
      for (let z = 0; z < 10; z++) {
        for (let x = 0; x < 10; x++) {
          tok.push(kind, x, y, z);
        }
      }
    }
  }
  const baseInstances = flowing + 1000;
  // The model's tile (chamfered, an index notch in its top edge), placed per instance.
  const tokGeo = new THREE.InstancedBufferGeometry();
  tokGeo.index = tile.index;
  tokGeo.setAttribute('position', tile.getAttribute('position'));
  tokGeo.setAttribute('normal', tile.getAttribute('normal'));
  tokGeo.setAttribute('aT', new THREE.InstancedBufferAttribute(new Float32Array(tok), 4));
  tokGeo.instanceCount = baseInstances;
  const tokU = {
    uElapsed: shared.uElapsed,
    uDock: shared.uDock,
    uHead: shared.uHead,
    uTime: shared.uTime,
    uVel: shared.uVel,
    uFlow: { value: GAP },
    uQueue: { value: 1 },
    uStackZ: { value: STACK_Z - AFTER_S },
    uStackK: { value: 1 },
    uMark: { value: -9 },
    uAlive: { value: 1 },
    uMix: emphasis,
    uTileCool: { value: lin(PALETTE.porcelain) },
    uTileBrass: { value: lin(PALETTE.brass) },
    uTileWait: { value: lin(PALETTE.teal).lerp(lin(PALETTE.silver), 0.2) },
  };
  const tokMat = new THREE.MeshStandardMaterial({ color: '#ffffff', metalness: 1, roughness: 0.46, envMapIntensity: 1.15 });
  tokMat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, tokU);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', `#include <common>\n${TOKEN_PARS}`).replace('#include <begin_vertex>', TOKEN_BEGIN);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${EMPH_GLSL}\nvarying vec3 vTint;\nvarying vec3 vGlow;\nvarying float vMetal;`)
      .replace('#include <color_fragment>', '#include <color_fragment>\ndiffuseColor.rgb = vTint;')
      .replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\nmetalnessFactor = vMetal;')
      // Lit metal is held under the bloom threshold like the rest of the model; a tile's own
      // light (the live record, the sweep over the docked stack) is added over that.
      .replace(
        '#include <tonemapping_fragment>',
        `gl_FragColor.rgb *= ${TILE_HOLD} / max(${TILE_HOLD}, max(gl_FragColor.r, max(gl_FragColor.g, gl_FragColor.b)));
gl_FragColor.rgb = emph(gl_FragColor.rgb + vGlow);
#include <tonemapping_fragment>`,
      );
  };
  tokMat.customProgramCacheKey = () => 'speed-records';
  const tokens = new THREE.Mesh(tokGeo, tokMat);
  // The lamp's shadow pass must place the tiles the same way, or the stack casts none.
  const tokDepth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  tokDepth.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, tokU);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', `#include <common>\n#define TOKEN_SHADOW\n${TOKEN_PARS}`).replace('#include <begin_vertex>', TOKEN_BEGIN);
  };
  tokDepth.customProgramCacheKey = () => 'speed-records-depth';
  tokens.customDepthMaterial = tokDepth;
  tokens.frustumCulled = false;
  tokens.name = 'speed-records';
  group.add(tokens);

  /* ---------------------------------------------------------------- state */
  let elapsed = BEFORE_S;
  let velocity = 0;
  let rest = HOLD; // seconds at rest since the last replay (starts past the hold)
  const DOCKED = STACK_Z - AFTER_S;

  const finished = () => {
    shared.uElapsed.value = BEFORE_S;
    shared.uAfter.value = AFTER_S;
    shared.uHead.value = 0;
    tokU.uFlow.value = GAP;
    tokU.uStackZ.value = DOCKED;
    tokU.uStackK.value = 1;
    tokU.uMark.value = -9;
  };

  return {
    group,
    setEmphasis(x) {
      emphasis.value = clamp01(x);
    },
    setElapsed(seconds) {
      if (!Number.isFinite(seconds)) return;
      elapsed = Math.max(0, Math.min(BEFORE_S, seconds));
      group.userData.elapsedSeconds = elapsed;
    },
    setVelocity(x) {
      if (Number.isFinite(x)) velocity = Math.min(1, Math.abs(x) / 3);
    },
    update(f: WorldFrame) {
      const dt = Math.min(0.1, Math.max(0, f.dt));
      if (f.reduced || opts.reduced) {
        // A composed still: twenty minutes lit, every record out on the lane, the stack docked.
        finished();
        shared.uDock.value = 1;
        shared.uVel.value = 0;
        tokU.uQueue.value = 0;
        tokU.uAlive.value = 0;
        tokGeo.instanceCount = baseInstances;
        return;
      }
      shared.uTime.value = f.t;
      shared.uVel.value = damp(shared.uVel.value, velocity, 5, dt);
      tokU.uAlive.value = 1;
      if (elapsed > 0 && elapsed < BEFORE_S) {
        // The 500x replay: exactly this moment on both lanes.
        rest = 0;
        const after = Math.min(elapsed, AFTER_S);
        shared.uElapsed.value = elapsed;
        shared.uAfter.value = after;
        shared.uHead.value = 1;
        shared.uDock.value = elapsed >= AFTER_S ? 1 : 0;
        tokU.uFlow.value = GAP;
        tokU.uQueue.value = 1 - elapsed / BEFORE_S;
        tokU.uStackZ.value = STACK_Z - after;
        tokU.uStackK.value = 1;
        tokU.uMark.value = -9;
        tokGeo.instanceCount = baseInstances + Math.min(1000, Math.ceil(tokU.uQueue.value * 1000));
        return;
      }
      rest += dt;
      finished();
      const live = rest - HOLD;
      let dock = 1;
      if (live < 0) {
        tokU.uQueue.value = 0;
      } else {
        // Real speed: a record leaves the old stack every 1.2 s; the new stack crosses in seven.
        const p = live % LOOP;
        tokU.uFlow.value = live % GAP;
        tokU.uQueue.value = damp(tokU.uQueue.value, 1, 1.4, dt);
        if (p >= DEPART - 1 && p < DEPART) {
          const k = clamp01(1 - (p - (DEPART - 1)) / 0.8);
          tokU.uStackK.value = k;
          shared.uAfter.value = AFTER_S * k;
          dock = 0;
        } else if (p >= DEPART && p < DEPART + AFTER_S) {
          const s = p - DEPART;
          tokU.uStackK.value = clamp01(s / 0.4);
          tokU.uStackZ.value = STACK_Z - s;
          shared.uAfter.value = s;
          dock = 0;
        }
        // The record that left with the stack stays brass: it is still on its way.
        if (live >= DEPART) tokU.uMark.value = p >= DEPART ? p - DEPART : p + LOOP - DEPART;
      }
      tokGeo.instanceCount = baseInstances + Math.min(1000, Math.ceil(tokU.uQueue.value * 1000));
      shared.uDock.value = damp(shared.uDock.value, dock, 9, dt);
    },
    dispose() {
      disposed = true;
      disposeTree(group, [atlas, tokDepth]);
      surfaced.dispose();
    },
  };
}
