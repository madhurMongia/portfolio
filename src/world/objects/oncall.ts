import * as THREE from 'three';
import {
  EMPH_GLSL,
  FOG_GLSL,
  PALETTE,
  TAU,
  additive,
  clamp01,
  damp,
  disposeTree,
  lin,
  patch,
  smooth,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';
import { loadSurfaced } from './surface';

/*
 * The closing station, "Got a system that only fails at 3 a.m.?": the on-call moment itself.
 * A machined split-flap clock (blender/build_oncall.py, public/models/oncall.glb) shows the
 * visitor's real local time. When the camera arrives the flaps cascade, one digit at a time the
 * way a split-flap wheel must, to 03:00; the alarm lamp on the cap snaps on red; the pager lying
 * in front of the clock buzzes and walks a few centimetres across the surface.
 *
 * Local frame: origin at the centre of the footprint (7.2 x 4.6 m), y = 0 is the surface the
 * clock and the pager stand on, front toward +Z. Best seen from the front right, 20-30 degrees up.
 *
 * Each digit is three leaves on one axle: a static upper card, a static lower card and the leaf
 * that falls. During a flip the leaf carries the old digit's top on its face and the new digit's
 * bottom on its back; the upper card already shows the new top behind it. When it lands the
 * lower card takes the new bottom and the leaf returns, unseen, to the top.
 */

export interface OnCall extends WorldObject {
  /** 0 = far away, 1 = the camera has arrived. Crossing 0.55 upward plays the page; falling below 0.2 re-arms it. */
  setArrive(a: number): void;
  setEmphasis(e: number): void;
  /** Seconds since the last flap landed on 03:00, or -1 while the page has not landed. */
  sinceLanded(): number;
}

/** Flaps on each digit's wheel (H H : M M): tens of hours 0-2, hours 0-9, tens of minutes 0-5, minutes 0-9. */
const WHEEL = [3, 10, 6, 10];
const PAGE = [0, 3, 0, 0];
/** Seconds each digit waits before joining a cascade: minutes first, then hours. */
const STAGGER = [1.1, 0.9, 0.2, 0];
const FALL = 0.11; // one leaf's fall
const STEP = 0.15; // fall + settle: the wheel's pace
const LAMP_AT = 0.12; // after the last flap lands
const PAGER_AT = 0.67;
const LAMP_STEADY = 4.2; // x linear #AF6358: above the bloom threshold
const PAGER_TEXT = '500';

interface Card {
  uv: THREE.BufferAttribute;
  /** The model's UVs: the unit square across this half of a digit cell (glTF v, top down). */
  base: Float32Array;
  /** Per vertex: FRONT, BACK (the leaf's back face) or RIM (its 12 mm edge). */
  back: Uint8Array;
  /** Vertex colour: a falling leaf is stopped down while it faces the lamp, so it never flares. */
  tint: THREE.BufferAttribute;
  shade: number;
}

interface Digit {
  top: Card;
  bottom: Card;
  flap: Card;
  leaf: THREE.Object3D;
  wheel: number;
  cur: number;
  next: number;
  target: number;
  wait: number;
  /** Seconds into the current flip, or -1 at rest. */
  ft: number;
}

const FRONT = 0;
const BACK = 1;
const RIM = 2;
const ALL = 3;
/** Atlas cells: 6 x 2. Digits 0-9 fill the first five columns; the last column holds the leaf-edge swatch. */
const COLS = 6;

/** Point a card (or one face of the leaf) at half of a digit in the atlas. */
function paint(card: Card, digit: number, lower: boolean, side: number) {
  const u0 = (digit % 5) / COLS;
  const v0 = (Math.floor(digit / 5) + (lower ? 0.5 : 0)) / 2;
  const { uv, base, back } = card;
  for (let i = 0; i < uv.count; i++) {
    if (back[i] === RIM || (side !== ALL && back[i] !== side)) continue;
    uv.setXY(i, u0 + base[i * 2] / COLS, v0 + base[i * 2 + 1] / 4);
  }
  uv.needsUpdate = true;
}

function makeCard(mesh: THREE.Mesh): Card {
  const g = mesh.geometry.clone(); // the four digits share their meshes in the file
  g.userData.dynamicCpu = true;
  mesh.geometry = g;
  const uv = g.getAttribute('uv') as THREE.BufferAttribute;
  const normal = g.getAttribute('normal');
  const base = new Float32Array(uv.count * 2);
  const back = new Uint8Array(uv.count);
  for (let i = 0; i < uv.count; i++) {
    base[i * 2] = uv.getX(i);
    base[i * 2 + 1] = uv.getY(i);
    const nz = normal.getZ(i);
    back[i] = nz < -0.5 ? BACK : nz > 0.5 ? FRONT : RIM;
    // A leaf's edge is unglazed and sits in the pack's shade: it takes the swatch, not a digit.
    if (back[i] === RIM) uv.setXY(i, 5.5 / COLS, 0.5);
  }
  const tint = new THREE.BufferAttribute(new Float32Array(uv.count * 3).fill(1), 3);
  g.setAttribute('color', tint);
  return { uv, base, back, tint, shade: 1 };
}

function shade(card: Card, k: number) {
  if (Math.abs(k - card.shade) < 0.004) return;
  card.shade = k;
  (card.tint.array as Float32Array).fill(k);
  card.tint.needsUpdate = true;
}

const FONT = '"IBM Plex Sans", system-ui, sans-serif';

/** Digits 0-9, ink on porcelain, one cell each, with the shade the upper leaf casts. */
function drawAtlas(ctx: CanvasRenderingContext2D, cw: number, ch: number) {
  ctx.fillStyle = PALETTE.porcelain;
  ctx.fillRect(0, 0, cw * COLS, ch * 2);
  ctx.fillStyle = 'rgba(22,41,42,0.8)';
  ctx.fillRect(cw * 5, 0, cw, ch * 2);
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.font = `600 100px ${FONT}`;
  const probe = ctx.measureText('0');
  const inkH = probe.actualBoundingBoxAscent + probe.actualBoundingBoxDescent;
  const inkW = probe.actualBoundingBoxLeft + probe.actualBoundingBoxRight;
  const px = 100 * Math.min((0.6 * ch) / inkH, (0.7 * cw) / inkW);
  ctx.font = `600 ${px.toFixed(1)}px ${FONT}`;
  const zero = ctx.measureText('0');
  // Every digit shares the baseline that centres the zero on the split.
  const baseline = ch / 2 + (zero.actualBoundingBoxAscent - zero.actualBoundingBoxDescent) / 2;
  for (let d = 0; d < 10; d++) {
    const x0 = (d % 5) * cw;
    const y0 = Math.floor(d / 5) * ch;
    const m = ctx.measureText(String(d));
    ctx.fillStyle = PALETTE.ink;
    ctx.fillText(String(d), x0 + cw / 2 - (m.actualBoundingBoxRight - m.actualBoundingBoxLeft) / 2, y0 + baseline);
    // Upper leaf: a breath of shade toward the axle. Lower leaf: the upper one's shadow.
    const up = ctx.createLinearGradient(0, y0, 0, y0 + ch / 2);
    up.addColorStop(0, 'rgba(22,41,42,0)');
    up.addColorStop(0.8, 'rgba(22,41,42,0)');
    up.addColorStop(1, 'rgba(22,41,42,0.1)');
    ctx.fillStyle = up;
    ctx.fillRect(x0, y0, cw, ch / 2);
    const low = ctx.createLinearGradient(0, y0 + ch / 2, 0, y0 + ch);
    low.addColorStop(0, 'rgba(22,41,42,0.3)');
    low.addColorStop(0.1, 'rgba(22,41,42,0.09)');
    low.addColorStop(0.3, 'rgba(22,41,42,0.045)');
    low.addColorStop(1, 'rgba(22,41,42,0.045)');
    ctx.fillStyle = low;
    ctx.fillRect(x0, y0 + ch / 2, cw, ch / 2);
  }
}

/** The pager's display as an emissive map: a lit panel with dark figures. */
function drawScreen(ctx: CanvasRenderingContext2D, w: number, h: number) {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);
  // A numeric display's cell rows, barely there.
  ctx.fillStyle = 'rgba(0,0,0,0.1)';
  for (let y = 0; y < h; y += 4) ctx.fillRect(0, y, w, 1);
  ctx.fillStyle = '#0a0a0a';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = `600 ${Math.round(h * 0.74)}px ${FONT}`;
  ctx.fillText(PAGER_TEXT, w * 0.09, h * 0.54);
  // Unread mark.
  ctx.beginPath();
  ctx.arc(w * 0.89, h * 0.5, h * 0.13, 0, TAU);
  ctx.fill();
}

const haloVert = /* glsl */ `
${FOG_GLSL}
uniform float uSize;
varying vec2 vUv;
varying float vFog;
void main() {
  vUv = uv;
  vec4 mv = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  vFog = fogKeep(-mv.z);
  // A camera-facing card, pulled toward the eye so the glow spills over the bezel and the cap.
  mv.xy += position.xy * uSize * length(modelMatrix[0].xyz);
  mv.z += 0.45;
  gl_Position = projectionMatrix * mv;
}`;

const haloFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uColor;
uniform float uLevel;
varying vec2 vUv;
varying float vFog;
void main() {
  float r = length(vUv - 0.5) * 2.0;
  float g = (exp(-r * r * 9.0) * 0.3 + exp(-r * r * 45.0) * 0.7) * smoothstep(1.0, 0.2, r);
  gl_FragColor = vec4(emph(uColor * g * uLevel * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const spillVert = /* glsl */ `
${FOG_GLSL}
varying vec2 vP;
varying float vFog;
void main() {
  vP = position.xz;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const spillFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uColor;
uniform float uLevel;
uniform vec2 uLamp;
varying vec2 vP;
varying float vFog;
void main() {
  float d = length(vP - uLamp);
  // The lens lights the anodised cap round it: inverse-square, gone within two metres.
  float g = 1.0 / (1.0 + d * d * 9.0) * smoothstep(1.9, 0.5, d);
  gl_FragColor = vec4(emph(uColor * g * uLevel * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const hash = (n: number) => {
  const s = Math.sin(n * 127.1) * 43758.5453;
  return s - Math.floor(s);
};

/** The lamp after the last flap lands: three hard pulses, then a steady glow with a slow breath. */
function lampLevel(ts: number) {
  const t = ts - LAMP_AT;
  if (t < 0) return 0;
  const k = Math.min(2, Math.floor(t / 0.3));
  const pulse = 1.2 + 8.5 * Math.exp(-(t - k * 0.3) * 8);
  const steady = LAMP_STEADY + 0.6 * Math.sin(TAU * 0.2 * (t - 0.9));
  const s = smooth(0.9, 1.5, t);
  return pulse * (1 - s) + steady * s;
}

/** The pager: two half-second bursts, then one short burst every nine seconds. */
function buzzing(ts: number) {
  const t = ts - PAGER_AT;
  if (t < 0) return 0;
  if (t < 0.5) return 1;
  if (t < 0.78) return 0;
  if (t < 1.28) return 1;
  return (t - 1.28) % 9 > 8.55 ? 1 : 0;
}

export async function create(opts: ObjectOptions & { base?: string }): Promise<OnCall> {
  const high = opts.quality === 'high';
  const emphasis = { value: 1 };
  // Housings, bed, mechanism and pager wear the baked finishes (./surface: one mask of occlusion
  // and edge wear, the shared detail map). The glazed bed and the waiting leaves lie under the
  // lamp: porcelain is taken a stop down and every finish is held under the bloom threshold.
  const surfaced = await loadSurfaced({
    base: opts.base ?? import.meta.env.BASE_URL,
    asset: 'oncall',
    quality: opts.quality,
    scale: 20,
    emphasis,
    hold: (finish) => (finish === 'brass' ? 0.98 : finish === 'silver' ? 0.95 : 0.86),
    tint: { porcelain: 0.5 },
  });
  const root = surfaced.scene;
  const group = new THREE.Group();
  group.name = 'oncall';
  group.add(root);
  root.updateMatrixWorld(true);
  const size = new THREE.Box3().setFromObject(root).getSize(new THREE.Vector3());
  group.userData.extent = Math.max(size.x, size.y, size.z);

  const need = <T extends THREE.Object3D>(name: string) => {
    const o = root.getObjectByName(name);
    if (!o) throw new Error(`oncall.glb: node "${name}" is missing`);
    return o as T;
  };
  const clock = need('clock');
  const lamp = need<THREE.Mesh>('lamp');
  const colon = need<THREE.Mesh>('colon');
  const pager = need('pager');
  const screen = need<THREE.Mesh>('pager_screen');
  const cardSize = (clock.userData.card as number[] | undefined) ?? [1.06, 0.9];
  const cap = (clock.userData.spill as number[] | undefined) ?? [-3.09, -0.84, 3.09, 0.84, 3.33];

  /* Materials -------------------------------------------------------------------------------- */
  const cell = high ? 256 : 160;
  const cellH = Math.round((cell * cardSize[1] * 2) / cardSize[0]);
  const atlasCanvas = document.createElement('canvas');
  atlasCanvas.width = cell * COLS;
  atlasCanvas.height = cellH * 2;
  const atlasCtx = atlasCanvas.getContext('2d') as CanvasRenderingContext2D;
  const atlas = new THREE.CanvasTexture(atlasCanvas);
  atlas.colorSpace = THREE.SRGBColorSpace;
  atlas.flipY = false; // glTF UVs run top down
  atlas.anisotropy = high ? 8 : 2;

  const screenCanvas = document.createElement('canvas');
  screenCanvas.width = 256;
  screenCanvas.height = 60;
  const screenCtx = screenCanvas.getContext('2d') as CanvasRenderingContext2D;
  const screenTex = new THREE.CanvasTexture(screenCanvas);
  screenTex.colorSpace = THREE.SRGBColorSpace;
  screenTex.flipY = false;

  const redraw = () => {
    drawAtlas(atlasCtx, cell, cellH);
    drawScreen(screenCtx, screenCanvas.width, screenCanvas.height);
    atlas.needsUpdate = true;
    screenTex.needsUpdate = true;
  };
  redraw();
  let dead = false;
  // The site loads IBM Plex Sans; until it is ready (or where it is absent) the fallback draws.
  document.fonts?.load('600 64px "IBM Plex Sans"', '0123456789').then(
    () => {
      if (!dead) redraw();
    },
    () => {},
  );

  const Phys = high ? THREE.MeshPhysicalMaterial : THREE.MeshStandardMaterial;
  const glaze = high ? { clearcoat: 0.25, clearcoatRoughness: 0.4 } : {};
  const cardMat = new Phys({ map: atlas, vertexColors: true, metalness: 0, roughness: 0.46, envMapIntensity: 0.5, ...glaze });
  const lampMat = new Phys({
    color: lin(PALETTE.red, 0.45),
    metalness: 0,
    roughness: 0.2,
    emissive: PALETTE.red,
    emissiveIntensity: 0,
    envMapIntensity: 0.9,
    ...(high ? { clearcoat: 1, clearcoatRoughness: 0.08 } : {}),
  });
  const screenMat = new Phys({
    color: lin(PALETTE.ink, 0.7),
    metalness: 0,
    roughness: 0.16,
    emissive: PALETTE.red,
    emissiveMap: screenTex,
    emissiveIntensity: 0,
    envMapIntensity: 0.9,
    ...(high ? { clearcoat: 1, clearcoatRoughness: 0.1 } : {}),
  });
  const colonMat = new THREE.MeshStandardMaterial({
    color: PALETTE.brass,
    metalness: 1,
    roughness: 0.32,
    emissive: PALETTE.brass,
    emissiveIntensity: 0.4,
    envMapIntensity: 1.4,
  });
  for (const m of [cardMat, lampMat, screenMat, colonMat]) patch(m, { emphasis });

  // The parts the site animates keep their own materials; everything else is surfaced.
  const byName: Record<string, THREE.Material> = { lamp: lampMat, pager_screen: screenMat };
  const stale = new Set<{ dispose(): void }>();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const old = mesh.material as THREE.Material;
    const now = byName[old.name];
    if (!now) return;
    stale.add(old);
    mesh.material = now;
  });
  colon.material = colonMat;

  /* Digits ----------------------------------------------------------------------------------- */
  const digits: Digit[] = [];
  for (let i = 0; i < 4; i++) {
    const parts = ['top', 'bottom', 'flap'].map((s) => {
      const mesh = need<THREE.Mesh>(`d${i}_${s}`);
      stale.add(mesh.geometry);
      mesh.material = cardMat;
      return makeCard(mesh);
    });
    digits.push({
      top: parts[0],
      bottom: parts[1],
      flap: parts[2],
      leaf: need(`d${i}_flap`),
      wheel: WHEEL[i],
      cur: 0,
      next: 0,
      target: 0,
      wait: 0,
      ft: -1,
    });
  }
  stale.forEach((x) => x.dispose());

  const rest = (d: Digit, v: number) => {
    d.cur = d.next = d.target = v;
    d.wait = 0;
    d.ft = -1;
    paint(d.top, v, false, ALL);
    paint(d.bottom, v, true, ALL);
    paint(d.flap, v, false, FRONT);
    d.leaf.rotation.x = 0;
    shade(d.flap, 1);
  };

  /** Advances one digit; true while it still has somewhere to go. */
  const turn = (d: Digit, dt: number) => {
    let left = dt;
    if (d.wait > 0) {
      const w = Math.min(d.wait, left);
      d.wait -= w;
      left -= w;
    }
    while (left > 0) {
      if (d.ft < 0) {
        if (d.cur === d.target) break;
        // Release the next leaf: the new top is already behind it, the new bottom rides its back.
        d.next = (d.cur + 1) % d.wheel;
        paint(d.top, d.next, false, ALL);
        paint(d.flap, d.cur, false, FRONT);
        paint(d.flap, d.next, true, BACK);
        d.ft = 0;
      }
      const remaining = STEP - d.ft;
      if (left < remaining) {
        d.ft += left;
        break;
      }
      left -= remaining;
      d.cur = d.next;
      d.ft = -1;
      paint(d.bottom, d.cur, true, ALL);
      paint(d.flap, d.cur, false, FRONT);
    }
    if (d.ft < 0) {
      d.leaf.rotation.x = 0;
      shade(d.flap, 1);
      return d.wait > 0 || d.cur !== d.target;
    }
    if (d.ft < FALL) {
      // A nudge off the catch, then gravity.
      const p = d.ft / FALL;
      d.leaf.rotation.x = Math.PI * (0.14 * p + 0.86 * p * p);
    } else {
      // It slaps the pack and lifts once, a few degrees.
      const s = (d.ft - FALL) / (STEP - FALL);
      d.leaf.rotation.x = Math.PI - 0.13 * Math.sin(s * Math.PI) * (1 - s);
    }
    shade(d.flap, 1 - 0.42 * Math.sin(d.leaf.rotation.x));
    return true;
  };

  /* Local time ------------------------------------------------------------------------------- */
  const local = [0, 0, 0, 0];
  let nextMinute = 0;
  const readClock = () => {
    const now = new Date();
    const h = now.getHours();
    const m = now.getMinutes();
    local[0] = Math.floor(h / 10);
    local[1] = h % 10;
    local[2] = Math.floor(m / 10);
    local[3] = m % 10;
    nextMinute = now.getTime() + (60 - now.getSeconds()) * 1000 - now.getMilliseconds();
  };
  const aim = (to: number[], cascade: boolean) => {
    for (let i = 0; i < 4; i++) {
      const d = digits[i];
      const idle = d.ft < 0 && d.wait <= 0 && d.cur === d.target;
      d.target = to[i];
      if (cascade && idle && d.cur !== d.target) d.wait = STAGGER[i];
    }
  };

  /* Lamp light: a glow card and its spill on the cap -------------------------------------------- */
  const uLevel = { value: 0 };
  const red = lin(PALETTE.red, 1);
  const halo = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    additive({ emphasis, vertexShader: haloVert, fragmentShader: haloFrag, uniforms: { uSize: { value: 2.4 }, uColor: { value: red.clone().multiplyScalar(0.085) }, uLevel } }),
  );
  halo.position.copy(lamp.position).add(new THREE.Vector3(0, 0.16, 0));
  // The glow must not count towards the object's size, and is never culled on its own.
  halo.geometry.boundingBox = new THREE.Box3(new THREE.Vector3(-0.1, -0.1, -0.1), new THREE.Vector3(0.1, 0.1, 0.1));
  halo.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1.6);
  halo.renderOrder = 3;
  const spillGeo = new THREE.PlaneGeometry(cap[2] - cap[0], cap[3] - cap[1]).rotateX(-Math.PI / 2);
  spillGeo.translate((cap[0] + cap[2]) / 2, cap[4] + 0.006, (cap[1] + cap[3]) / 2);
  const spill = new THREE.Mesh(
    spillGeo,
    additive({
      emphasis,
      vertexShader: spillVert,
      fragmentShader: spillFrag,
      uniforms: { uColor: { value: red.clone().multiplyScalar(0.05) }, uLevel, uLamp: { value: new THREE.Vector2(lamp.position.x, lamp.position.z) } },
    }),
  );
  spill.renderOrder = 2;
  clock.add(halo, spill);

  /* State ------------------------------------------------------------------------------------ */
  const home = pager.position.clone();
  const yaw = pager.rotation.y;
  let arrive = 0;
  let paged = false;
  let landed = false;
  let ts = 0; // seconds since the last flap landed on 03:00
  let still = false;
  let lampNow = 0;
  let screenNow = 0;
  let colonNow = 0.4;
  let buzz = 0;
  let walk = 0; // seconds the pager has spent buzzing: its path across the surface
  let tick = 0;

  const light = (level: number, panel: number, dots: number) => {
    lampMat.emissiveIntensity = level;
    uLevel.value = level;
    screenMat.emissiveIntensity = panel;
    colonMat.emissiveIntensity = dots;
  };
  const hold = () => {
    // The composed still: 03:00, lamp steady, pager lit and at rest.
    still = true;
    for (let i = 0; i < 4; i++) rest(digits[i], PAGE[i]);
    lampNow = LAMP_STEADY;
    screenNow = 2.2;
    colonNow = 1.6;
    buzz = 0;
    light(lampNow, screenNow, colonNow);
    pager.position.copy(home);
    pager.rotation.set(0, yaw, 0);
  };

  readClock();
  for (let i = 0; i < 4; i++) rest(digits[i], local[i]);
  if (opts.reduced) hold();
  else light(0, 0, colonNow);

  return {
    group,
    setArrive(a) {
      arrive = clamp01(a);
    },
    setEmphasis(e) {
      emphasis.value = clamp01(e);
    },
    sinceLanded: () => (paged && landed ? ts : -1),
    update(f: WorldFrame) {
      if (f.reduced) {
        if (!still) hold();
        return;
      }
      const dt = Math.min(f.dt, 0.25);
      if (still) {
        // Motion came back: carry on from the still if the visitor is here, else show the time.
        still = false;
        paged = arrive >= 0.55;
        landed = paged;
        ts = 10;
        if (!paged) {
          readClock();
          aim(local, true);
        }
      }
      if (!paged && arrive >= 0.55) {
        paged = true;
        landed = false;
        aim(PAGE, true);
      } else if (paged && arrive < 0.2) {
        paged = false;
        readClock();
        aim(local, true);
      }
      if (!paged && Date.now() >= nextMinute) {
        readClock();
        aim(local, false);
      }

      let moving = false;
      for (let i = 0; i < 4; i++) if (turn(digits[i], dt)) moving = true;
      if (paged) {
        if (landed) ts += dt;
        else if (!moving) {
          landed = true;
          ts = 0;
        }
      }
      const live = paged && landed;

      lampNow = live ? lampLevel(ts) : damp(lampNow, 0, 9, dt);
      buzz = damp(buzz, live ? buzzing(ts) : 0, 45, dt);
      screenNow = live && ts >= PAGER_AT ? 2.2 + 1.4 * buzz : damp(screenNow, 0, 9, dt);
      // The colon holds a low glow with the time, and blinks once a second while the page is live.
      const dots = live ? (f.t - Math.floor(f.t) < 0.5 ? 2.3 : 0.15) : 0.4;
      colonNow = damp(colonNow, dots, 28, dt);
      light(lampNow, screenNow, colonNow);

      // A vibrating pager: hard jitter of a few centimetres, and a slow walk and turn while it buzzes.
      if (buzz > 0.002) {
        walk += dt * buzz;
        tick += 1;
        const j = 0.032 * buzz;
        pager.position.set(
          home.x + 0.16 * Math.sin(walk * 0.9) + (hash(tick) - 0.5) * 2 * j,
          home.y + (0.004 + hash(tick + 0.37) * 0.012) * buzz,
          home.z + 0.13 * (Math.sin(walk * 0.7 + 0.5) - Math.sin(0.5)) + (hash(tick + 0.71) - 0.5) * 2 * j,
        );
        pager.rotation.set(
          (hash(tick + 0.13) - 0.5) * 0.008 * buzz,
          yaw + 0.1 * Math.sin(walk * 0.6) + (hash(tick + 0.53) - 0.5) * 0.024 * buzz,
          (hash(tick + 0.91) - 0.5) * 0.008 * buzz,
        );
      } else if (pager.position.y !== home.y) {
        pager.position.y = home.y;
        pager.rotation.x = 0;
        pager.rotation.z = 0;
      }
    },
    dispose() {
      dead = true;
      disposeTree(group, [atlas, screenTex]);
      surfaced.dispose();
    },
  };
}
