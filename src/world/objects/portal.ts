import * as THREE from 'three';
import {
  EMPH_GLSL,
  FOG_GLSL,
  PALETTE,
  SPRITE_FRAG,
  SPRITE_VERT,
  TAU,
  additive,
  clamp01,
  damp,
  disposeTree,
  latheRing,
  lin,
  machined,
  patch,
  releaseStaticGeometry,
  rng,
  smooth,
  trackViewport,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';
import { loadSurfaced, type Surface } from './surface';

/*
 * The gate between the hero and the pipeline chapter: the instrument's dial ring scaled up to a
 * 7.7 m machined bezel (petrol anodised housing with a knurled rim, porcelain dial face with ink
 * graduations, a raised brass inlay ring, a brushed-silver bore), 72 light segments in a dark
 * glass channel that ignite in sequence as the camera approaches, two gimbal rings that swing
 * into alignment, six event routes converging into three pipeline inputs, and a lens membrane
 * with a fresnel rim that opens as the camera passes through.
 *
 * It stands in a fork: two cast uprights (blender/build_gate_stand.py,
 * public/models/gate-stand.glb, wearing the baked finishes of ./surface) carry the outer gimbal's
 * pivots. The gate itself is built here and appears at once; the uprights' model loads behind it
 * and joins when it arrives (a plain stand takes its place if the file cannot be read).
 *
 * Faces +Z (the camera approaches from +Z travelling towards -Z). Local origin: the ring centre.
 * Recommended: scale 1, between `hero` and `pipeline` (e.g. z = -14), drive `setApproach` from
 * the camera's distance to the gate (0 at ~30 m, 1 when the camera is in the ring plane).
 */

export interface Portal extends WorldObject {
  /** 0 = far, 1 = passing through. Until it is called, the gate follows the frame's `portal` station. */
  setApproach(a: number): void;
  setEmphasis(e: number): void;
  /**
   * Where the floor is, in the gate's own units below the ring's centre (a negative y). The
   * stand's two uprights are cut to that height. Until it is called there is no stand.
   */
  setGround(y: number): void;
  /** Settles once the stand is in place: its model, or the plain stand if the model failed to load. */
  ready: Promise<void>;
}

const SEGMENTS = 96;
const BORE = 2.58;

const segVert = /* glsl */ `
#include <fog_pars_vertex>
uniform float uApproach;
uniform float uTime;
varying float vLit;
varying float vHead;
varying vec3 vN;
varying vec3 vV;
void main() {
  float i = float(gl_InstanceID) / ${SEGMENTS}.0;
  float a = uApproach * 1.12;
  vLit = smoothstep(i - 0.02, i + 0.004, a);
  float d = (a - i) * ${SEGMENTS}.0 / 4.0;
  vHead = exp(-d * d) * step(a, 1.1);
  float full = smoothstep(0.98, 1.1, a);
  vLit *= mix(1.0, 0.82 + 0.18 * sin(uTime * 2.2 - i * 18.85), full);
  vec4 mvPosition = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  vN = normalize(normalMatrix * mat3(instanceMatrix) * normal);
  vV = normalize(-mvPosition.xyz);
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

const segFrag = /* glsl */ `
#include <fog_pars_fragment>
${EMPH_GLSL}
uniform vec3 uBrass;
uniform vec3 uTeal;
varying float vLit;
varying float vHead;
varying vec3 vN;
varying vec3 vV;
void main() {
  float f = pow(max(1.0 - max(dot(normalize(vN), normalize(vV)), 0.0), 0.0), 3.0);
  vec3 glass = vec3(0.012, 0.03, 0.03) + uTeal * 0.06 + vec3(0.25, 0.3, 0.3) * f;
  vec3 col = glass + uBrass * (vLit * 1.25 + vHead * 2.6);
  gl_FragColor = vec4(emph(col), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}`;

const membraneVert = /* glsl */ `
${FOG_GLSL}
varying float vFog;
varying vec2 vP;
varying vec3 vView;
varying vec3 vWorld;
void main() {
  vP = position.xy / ${BORE.toFixed(2)};
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorld = wp.xyz;
  vec4 mv = viewMatrix * wp;
  vView = normalize(cameraPosition - wp.xyz);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const membraneFrag = /* glsl */ `
${EMPH_GLSL}
varying float vFog;
uniform float uApproach;
uniform float uTime;
uniform vec3 uTeal;
uniform vec3 uBrass;
uniform vec3 uSilver;
uniform mat3 uRot;
varying vec2 vP;
varying vec3 vView;
varying vec3 vWorld;
void main() {
  float r = length(vP);
  if (r > 1.0) discard;
  // A lens bulge: fake normal from the radius, fresnel against the true view direction.
  vec3 nl = normalize(uRot * vec3(vP * 0.85, sqrt(max(1.0 - r * r * 0.72, 0.0))));
  float fres = pow(max(1.0 - abs(dot(nl, normalize(vView))), 0.0), 3.5);
  float rim = smoothstep(0.78, 1.0, r);
  // Slow interference rings that run inwards; they quicken as the gate wakes.
  float ph = r * 26.0 + uTime * (0.6 + 2.4 * uApproach);
  float rings = pow(max(0.5 + 0.5 * sin(ph), 0.0), 6.0) * (1.0 - smoothstep(0.25, 1.0, r)) * (0.06 + 0.22 * uApproach);
  float ang = r > 1e-5 ? atan(vP.y, vP.x) : 0.0;
  float swirl = 0.5 + 0.5 * sin(ang * 6.0 + r * 9.0 - uTime * 0.7);
  vec3 col = uTeal * (0.1 + 0.3 * fres + 0.45 * rim * rim) * (0.75 + 0.25 * swirl);
  col += mix(uTeal * 1.6, uBrass, 0.35 + 0.65 * uApproach) * rings;
  // Chromatic edge: teal outside, brass just inside the bore.
  col += uBrass * smoothstep(0.9, 0.985, r) * (1.0 - smoothstep(0.985, 1.0, r)) * (0.3 + 0.6 * uApproach);
  col += uSilver * fres * 0.04;
  // The iris opens from the centre as the camera arrives, so passing through never flashes.
  float open = smoothstep(0.7, 1.0, uApproach);
  float iris = smoothstep(open * 1.15 - 0.2, open * 1.15, r);
  col *= mix(1.0, iris, open);
  gl_FragColor = vec4(emph(col * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

// Six incoming routes merge into the instrument's three ingest/persist/dispatch lanes. The
// particles and guide paths use exactly the same positions; no rotating spiral or random field.
const flowPosition = /* glsl */ `
vec3 route(float lane, float u) {
  float a = lane / 6.0 * 6.2831853;
  vec2 start = vec2(cos(a), sin(a)) * ${(BORE * 0.9).toFixed(3)};
  float pair = floor(lane / 2.0) - 1.0;
  vec2 end = vec2(pair * 0.72, -0.5);
  float join = smoothstep(0.0, 0.82, u);
  return vec3(mix(start, end, join), -u * 13.0);
}`;

const flowVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
${flowPosition}
uniform float uClock;
uniform float uApproach;
uniform vec3 uTeal;
uniform vec3 uBrass;
attribute vec4 aSeed; // phase, route, live rank, size
varying vec3 vColor;
varying float vHard;
void main() {
  float ph = fract(aSeed.x + uClock * 0.075);
  float lane = floor(aSeed.y * 6.0);
  vec3 p = route(lane, ph);
  // A narrow authored channel, with only enough variation to read individual events.
  p.xy += vec2(sin(aSeed.z * 53.0), cos(aSeed.z * 31.0)) * 0.035;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  float d = -mv.z;
  gl_Position = projectionMatrix * mv;
  float brass = step(aSeed.z, mix(0.1, 0.3, uApproach));
  vec3 col = mix(uTeal, uBrass, brass);
  float b = smoothstep(0.0, 0.05, ph) * (1.0 - smoothstep(0.93, 1.0, ph));
  b *= smoothstep(0.45, 1.8, d);
  float px = spritePx(aSeed.w * mix(1.0, 1.2, brass), d);
  float energy = spriteEnergy(px);
  gl_PointSize = min(px, mix(6.0, 18.0, 1.0 - smoothstep(2.0, 20.0, d)));
  vColor = col * b * energy * (0.4 + 0.25 * uApproach) * fogKeep(d);
  vHard = mix(9.0, 14.0, brass);
}`;

const routeVert = /* glsl */ `
${FOG_GLSL}
${flowPosition}
attribute vec2 aRoute;
varying float vFog;
void main() {
  vec4 mv = modelViewMatrix * vec4(route(aRoute.x, aRoute.y), 1.0);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;
const routeFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uTeal;
varying float vFog;
void main() {
  gl_FragColor = vec4(emph(uTeal * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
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

const haloFrag = /* glsl */ `
${EMPH_GLSL}
varying float vFog;
uniform float uApproach;
uniform vec3 uTeal;
uniform vec3 uBrass;
varying vec2 vUv;
void main() {
  float r = length(vUv - 0.5) * 2.0 * 6.5;
  // A soft aura hugging the ring, a fainter outer glow, nothing over the bore.
  float ring = exp(-pow((r - 3.3) / 0.9, 2.0));
  float wide = exp(-pow((r - 3.6) / 2.6, 2.0)) * 0.35;
  float inner = smoothstep(2.2, 2.8, r);
  vec3 col = mix(uTeal * 1.1, uBrass * 0.9, uApproach * 0.7) * (ring * 0.26 + wide * 0.14) * inner;
  gl_FragColor = vec4(emph(col * (0.5 + 0.35 * uApproach) * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

export function create(opts: ObjectOptions & { base?: string }): Portal {
  const high = opts.quality === 'high';
  const R = rng(opts.seed ?? 31);
  const emphasis = { value: 1 };
  const M = machined(opts.quality, { emphasis });
  // The brass inlay carries its own emission so bloom catches it as the gate wakes (0.35 -> 1.2).
  const inlay = new (opts.quality === 'high' ? THREE.MeshPhysicalMaterial : THREE.MeshStandardMaterial)({
    color: PALETTE.brass,
    metalness: 1,
    roughness: 0.3,
    emissive: PALETTE.brass,
    emissiveIntensity: 0.35,
    envMapIntensity: 1.7,
  });
  patch(inlay, { emphasis, turned: { axis: 'z', freq: 160, amount: 0.14 } });
  const group = new THREE.Group();
  group.name = 'portal';
  group.userData.extent = 9.2;
  const seg = high ? 128 : 96;

  /* Bezel ------------------------------------------------------------------------------------ */
  const body = new THREE.Group();
  group.add(body);
  const add = (g: THREE.BufferGeometry, m: THREE.Material, parent: THREE.Object3D = body) => {
    const mesh = new THREE.Mesh(g, m);
    parent.add(mesh);
    return mesh;
  };
  const housing = add(latheRing(2.7, 3.85, -0.5, 0.38, 0.07, seg, true, 5), M.petrolTurned);
  add(latheRing(BORE, 2.74, -0.62, 0.5, 0.035, seg, true), M.silverTurned);
  add(latheRing(2.76, 2.97, 0.33, 0.385, 0.01, seg, true), M.ink);
  add(latheRing(3.1, 3.3, -0.62, -0.46, 0.02, seg, true), M.brassTurned);
  // Bore grooves: three fine silver steps inside the throat.
  [-0.36, -0.12, 0.12].forEach((z) => add(latheRing(BORE - 0.03, BORE + 0.02, z - 0.02, z + 0.02, 0.008, seg, true, 2), M.silver));

  // The dial: porcelain face, ink graduations and the brass inlay turn together (they unlock).
  const dial = new THREE.Group();
  body.add(dial);
  add(latheRing(2.99, 3.43, 0.34, 0.42, 0.015, seg, true), M.porcelain, dial);
  add(latheRing(3.47, 3.55, 0.34, 0.46, 0.02, seg, true), inlay, dial);
  const box = new THREE.BoxGeometry(1, 1, 1);
  const ticks = new THREE.InstancedMesh(box, M.ink, 120);
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const e = new THREE.Euler();
  const v = new THREE.Vector3();
  const sc = new THREE.Vector3();
  for (let i = 0; i < 120; i++) {
    const a = (i / 120) * TAU;
    const major = i % 10 === 0;
    const mid = i % 5 === 0;
    const len = major ? 0.22 : mid ? 0.14 : 0.08;
    const w = major ? 0.024 : mid ? 0.015 : 0.01;
    const r = 3.4 - len / 2;
    v.set(Math.cos(a) * r, Math.sin(a) * r, 0.424);
    q.setFromEuler(e.set(0, 0, a - Math.PI / 2));
    m4.compose(v, q, sc.set(w, len, 0.008));
    ticks.setMatrixAt(i, m4);
  }
  dial.add(ticks);
  // Index marks on the inlay: four brass lozenges.
  const lozenge = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.06, 0.06, 0.03, 24).rotateX(Math.PI / 2), M.brass, 4);
  for (let i = 0; i < 4; i++) {
    const a = Math.PI / 2 + (i * TAU) / 4;
    m4.compose(v.set(Math.cos(a) * 3.21, Math.sin(a) * 3.21, 0.43), q.identity(), sc.set(1, 1, 1));
    lozenge.setMatrixAt(i, m4);
  }
  dial.add(lozenge);

  // Knurled rim.
  const knurlN = high ? 240 : 150;
  const knurl = new THREE.InstancedMesh(box, M.petrol, knurlN);
  for (let i = 0; i < knurlN; i++) {
    const a = (i / knurlN) * TAU;
    v.set(Math.cos(a) * 3.86, Math.sin(a) * 3.86, -0.06);
    q.setFromEuler(e.set(0, 0, a - Math.PI / 2));
    m4.compose(v, q, sc.set(0.045, 0.04, 0.62));
    knurl.setMatrixAt(i, m4);
  }
  body.add(knurl);

  // Cap screws round the housing face.
  const screwGeo = new THREE.CylinderGeometry(0.052, 0.058, 0.04, 24).rotateX(Math.PI / 2);
  const screws = new THREE.InstancedMesh(screwGeo, M.brassTurned, 12);
  for (let i = 0; i < 12; i++) {
    const a = ((i + 0.5) / 12) * TAU;
    m4.compose(v.set(Math.cos(a) * 3.7, Math.sin(a) * 3.7, 0.39), q.identity(), sc.set(1, 1, 1));
    screws.setMatrixAt(i, m4);
  }
  body.add(screws);

  /* Light segments --------------------------------------------------------------------------- */
  const uApproach = { value: 0 };
  const uTime = { value: 0 };
  const segGeo = new THREE.BoxGeometry(0.17, 0.13, 0.03, 1, 1, 1);
  const segMat = new THREE.ShaderMaterial({
    vertexShader: segVert,
    fragmentShader: segFrag,
    fog: true,
    uniforms: {
      ...THREE.UniformsUtils.clone(THREE.UniformsLib.fog),
      uMix: emphasis,
      uApproach,
      uTime,
      uBrass: { value: lin(PALETTE.brass, 1) },
      uTeal: { value: lin(PALETTE.teal, 1) },
    },
  });
  const segs = new THREE.InstancedMesh(segGeo, segMat, SEGMENTS);
  for (let i = 0; i < SEGMENTS; i++) {
    // Index 0 at twelve o'clock, then clockwise.
    const a = Math.PI / 2 - ((i + 0.5) / SEGMENTS) * TAU;
    v.set(Math.cos(a) * 2.865, Math.sin(a) * 2.865, 0.398);
    q.setFromEuler(e.set(0, 0, a - Math.PI / 2));
    m4.compose(v, q, sc.set(1, 1, 1));
    segs.setMatrixAt(i, m4);
  }
  body.add(segs);

  /* Gimbals ---------------------------------------------------------------------------------- */
  const gimbalA = new THREE.Group();
  const gimbalB = new THREE.Group();
  group.add(gimbalA, gimbalB);
  const ringA = add(new THREE.TorusGeometry(4.55, 0.045, 12, high ? 144 : 96), M.silverTurned, gimbalA);
  ringA.name = 'gimbalA';
  const beadGeo = new THREE.SphereGeometry(0.12, 24, 16);
  const beads = new THREE.InstancedMesh(beadGeo, M.brass, 3);
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * TAU + 0.4;
    m4.compose(v.set(Math.cos(a) * 4.55, Math.sin(a) * 4.55, 0), q.identity(), sc.set(1, 1, 1));
    beads.setMatrixAt(i, m4);
  }
  gimbalA.add(beads);
  // Pivot collars where the outer gimbal would be held.
  const collar = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.1, 0.1, 0.22, 24), M.petrol, 2);
  for (let i = 0; i < 2; i++) {
    m4.compose(v.set(i ? 4.55 : -4.55, 0, 0), q.setFromEuler(e.set(0, 0, Math.PI / 2)), sc.set(1, 1, 1));
    collar.setMatrixAt(i, m4);
  }
  gimbalA.add(collar);

  /* Stand ------------------------------------------------------------------------------------ */
  // The gate does not hang in the air: the outer gimbal's pivots are carried by two uprights
  // (a fork, as a telescope's or a globe's): a cast, tapered I-section column that flares into
  // a bolted foot, a split bearing block at the pivot. Their height is set by the world
  // (setGround): the head and the foot keep their size, the shaft between them is stretched.
  const stand = new THREE.Group();
  stand.visible = false;
  group.add(stand);
  const PIVOT = 4.86;
  let ground: number | null = null;
  /** Cuts the uprights to a floor; false if there is no room for them. Set when the stand exists. */
  let fit: ((y: number) => boolean) | null = null;
  const standParts: THREE.Mesh[] = [];
  const stood = () => {
    stand.traverse((x) => {
      if ((x as THREE.Mesh).isMesh) standParts.push(x as THREE.Mesh);
    });
    stand.visible = ground !== null && !!fit && fit(ground);
    releaseStaticGeometry(stand);
  };
  /**
   * The world dresses an object once, when it mounts it (the station's probe as its environment,
   * the lamp's shadow, dithering on the phone tier); the stand arrives later and wears what the
   * gate's housing wears.
   */
  const dress = () => {
    for (const part of standParts) {
      part.castShadow = housing.castShadow;
      part.receiveShadow = housing.receiveShadow;
      const m = part.material as THREE.MeshStandardMaterial;
      if (m.envMap !== M.petrolTurned.envMap) m.envMap = M.petrolTurned.envMap;
      if (m.dithering !== M.petrolTurned.dithering) {
        m.dithering = M.petrolTurned.dithering;
        m.needsUpdate = true;
      }
    }
  };
  /** The model: one upright, stood on both sides (it is the same front and back). */
  const castStand = (model: THREE.Group) => {
    const parts = ['head', 'shaft', 'foot'].map((name) => {
      const o = model.getObjectByName(name);
      if (!o) throw new Error(`gate-stand.glb: node "${name}" is missing`);
      return o;
    });
    const num = (o: THREE.Object3D, key: string) => {
      const x = o.userData[key];
      if (typeof x !== 'number' || !(x > 0)) throw new Error(`gate-stand.glb: "${o.name}" has no ${key}`);
      return x;
    };
    const neck = num(parts[0], 'neck');
    const length = num(parts[1], 'length');
    const height = num(parts[2], 'height');
    const shafts: THREE.Object3D[] = [];
    const feet: THREE.Object3D[] = [];
    for (const side of [-1, 1]) {
      const upright = new THREE.Group();
      upright.position.x = side * PIVOT;
      upright.rotation.y = side > 0 ? 0 : Math.PI; // the model's +x points away from the ring
      const [head, shaft, foot] = parts.map((o) => o.clone());
      shaft.position.y = -neck;
      upright.add(head, shaft, foot);
      shafts.push(shaft);
      feet.push(foot);
      stand.add(upright);
    }
    fit = (y) => {
      const between = -y - neck - height;
      if (between < 0.4) return false;
      for (const shaft of shafts) shaft.scale.y = between / length;
      for (const foot of feet) foot.position.y = y;
      return true;
    };
  };
  /** Without the model: a tapered column on a bolted disc, a round block at the pivot. */
  const plainStand = () => {
    const columns: THREE.Mesh[] = [];
    const feet: THREE.Object3D[] = [];
    for (const side of [-1, 1]) {
      // Unit-height column, its top at the pivot: scaled in y to reach the floor.
      const col = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.5, 1, 24, 1).translate(0, -0.5, 0), M.petrol);
      col.position.set(side * (PIVOT + 0.12), -0.3, 0);
      stand.add(col);
      columns.push(col);
      const block = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.34, 0.36, 32).rotateZ(Math.PI / 2), M.petrol);
      block.position.set(side * (PIVOT + 0.06), 0, 0);
      stand.add(block);
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.22, 0.07, 32).rotateZ(Math.PI / 2), M.brassTurned);
      cap.position.set(side * (PIVOT + 0.27), 0, 0);
      stand.add(cap);
      const journal = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.3, 20).rotateZ(Math.PI / 2), M.silver);
      journal.position.set(side * (PIVOT - 0.2), 0, 0);
      stand.add(journal);
      const foot = new THREE.Group();
      foot.position.x = side * (PIVOT + 0.12);
      const plate = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.96, 0.14, 40), M.petrol);
      plate.position.y = 0.07;
      foot.add(plate);
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * TAU + 0.26;
        const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.06, 6), M.brass);
        bolt.position.set(Math.cos(a) * 0.76, 0.17, Math.sin(a) * 0.76);
        foot.add(bolt);
      }
      stand.add(foot);
      feet.push(foot);
    }
    fit = (y) => {
      const drop = -y - 0.3;
      if (drop < 0.6) return false;
      for (const col of columns) col.scale.y = drop - 0.1;
      for (const foot of feet) foot.position.y = y;
      return true;
    };
  };
  let surfaced: Surface | null = null;
  let disposed = false;
  const ready = loadSurfaced({
    base: opts.base ?? import.meta.env.BASE_URL,
    asset: 'gate-stand',
    quality: opts.quality,
    scale: 24,
    emphasis,
    // Under the hall's lamp: every finish is held under the bloom threshold (0.9).
    hold: (finish) => (finish === 'brass' ? 0.88 : 0.8),
  })
    .then((made) => {
      surfaced = made;
      if (!disposed) castStand(made.scene);
    })
    .catch((err) => {
      console.warn('The gate\'s stand could not be loaded; a plain one stands in.', err);
      if (disposed) return;
      stand.clear();
      plainStand();
    })
    .then(() => {
      if (disposed) {
        surfaced?.dispose();
        return;
      }
      stood();
      dress();
    });

  add(new THREE.TorusGeometry(4.22, 0.016, 8, high ? 144 : 96), M.brassTurned, gimbalB);
  const fineN = high ? 180 : 120;
  const fine = new THREE.InstancedMesh(box, M.silver, fineN);
  for (let i = 0; i < fineN; i++) {
    const a = (i / fineN) * TAU;
    const len = i % 15 === 0 ? 0.2 : 0.09;
    v.set(Math.cos(a) * (4.22 + len / 2), Math.sin(a) * (4.22 + len / 2), 0);
    q.setFromEuler(e.set(0, 0, a - Math.PI / 2));
    m4.compose(v, q, sc.set(0.014, len, 0.014));
    fine.setMatrixAt(i, m4);
  }
  gimbalB.add(fine);

  /* Membrane, event routes, halo -------------------------------------------------------------------- */
  const rot = new THREE.Matrix3();
  const membraneMat = additive({
    emphasis,
    vertexShader: membraneVert,
    fragmentShader: membraneFrag,
    side: THREE.DoubleSide,
    uniforms: {
      uApproach,
      uTime,
      uTeal: { value: lin(PALETTE.teal, 1.4) },
      uBrass: { value: lin(PALETTE.brass, 1.6) },
      uSilver: { value: lin(PALETTE.silver, 1) },
      uRot: { value: rot },
    },
  });
  const membrane = new THREE.Mesh(new THREE.CircleGeometry(BORE, high ? 64 : 48), membraneMat);
  membrane.position.z = 0.02;
  membrane.onBeforeRender = () => {
    rot.setFromMatrix4(membrane.matrixWorld);
  };
  membrane.renderOrder = 3;
  group.add(membrane);

  const flowN = high ? 4500 : 1100;
  const sSeed = new Float32Array(flowN * 4);
  for (let i = 0; i < flowN; i++) sSeed.set([R(), R(), R(), 0.023 + R() * R() * 0.035], i * 4);
  const flowGeo = new THREE.BufferGeometry();
  flowGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(flowN * 3), 3));
  flowGeo.setAttribute('aSeed', new THREE.BufferAttribute(sSeed, 4));
  const viewH = { value: 1000 };
  const uClock = { value: 20 };
  const flow = new THREE.Points(
    flowGeo,
    additive({
      emphasis,
      vertexShader: flowVert,
      fragmentShader: pointFrag,
      uniforms: { uViewH: viewH, uClock, uApproach, uTime, uTeal: { value: lin(PALETTE.teal, 2.4) }, uBrass: { value: lin(PALETTE.brass, 1.5) } },
    }),
  );
  flow.frustumCulled = false;
  flow.renderOrder = 4;
  trackViewport(flow, viewH);
  group.add(flow);

  // A single draw call for all six etched paths, matching the GPU event positions above.
  const pathSamples = high ? 72 : 40;
  const routeAttr = new Float32Array(6 * pathSamples * 2 * 2);
  let at = 0;
  for (let lane = 0; lane < 6; lane++) {
    for (let i = 0; i < pathSamples; i++) {
      routeAttr[at++] = lane;
      routeAttr[at++] = i / pathSamples;
      routeAttr[at++] = lane;
      routeAttr[at++] = (i + 1) / pathSamples;
    }
  }
  const routeGeo = new THREE.BufferGeometry();
  routeGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(routeAttr.length / 2 * 3), 3));
  routeGeo.setAttribute('aRoute', new THREE.BufferAttribute(routeAttr, 2));
  const routes = new THREE.LineSegments(routeGeo, additive({
    emphasis, vertexShader: routeVert, fragmentShader: routeFrag,
    uniforms: { uTeal: { value: lin(PALETTE.teal, 0.8) } },
  }));
  routes.frustumCulled = false;
  group.add(routes);

  const halo = new THREE.Mesh(
    new THREE.PlaneGeometry(13, 13),
    additive({
      emphasis,
      vertexShader: /* glsl */ `${FOG_GLSL}
        varying vec2 vUv;
        varying float vFog;
        void main() {
          vUv = uv;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vFog = fogKeep(-mv.z);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: haloFrag,
      uniforms: { uApproach, uTeal: { value: lin(PALETTE.teal, 1) }, uBrass: { value: lin(PALETTE.brass, 1) } },
    }),
  );
  halo.position.z = -0.75;
  // The aura must not count towards the gate's size when the world fits it to a station.
  halo.geometry.boundingBox = new THREE.Box3(new THREE.Vector3(-3.9, -3.9, -0.1), new THREE.Vector3(3.9, 3.9, 0.1));
  halo.renderOrder = 0;
  group.add(halo);

  /* State ------------------------------------------------------------------------------------ */
  let target = 0;
  let explicit = false;
  let clock = 20;
  const pose = (a: number, t: number) => {
    uApproach.value = a;
    const s = smooth(0, 0.85, a);
    gimbalA.rotation.set(0.5 * (1 - s), 0, 0);
    beads.rotation.z = t * 0.12;
    gimbalB.rotation.set(0, -0.38 * (1 - s), 0);
    gimbalB.rotation.z = -t * 0.05;
    dial.rotation.z = -s * (Math.PI / 6);
    inlay.emissiveIntensity = 0.35 + 0.85 * s;
  };
  pose(0, 0);

  return {
    group,
    setApproach(a) {
      explicit = true;
      target = clamp01(a);
    },
    setEmphasis(x) {
      emphasis.value = clamp01(x);
    },
    setGround(y) {
      ground = y;
      stand.visible = !!fit && fit(y);
    },
    ready,
    update(f: WorldFrame) {
      const dt = Math.min(f.dt, 0.1);
      if (standParts.length) dress();
      if (!explicit && f.stations) {
        // Driven by the journey: wakes as the gate's station nears, stays lit once passed.
        const st = f.stations;
        const past = (st.pipeline ?? 0) > (st.hero ?? 0) && (st.portal ?? 0) < 1;
        target = past ? 1 : clamp01((st.portal ?? 0) * 1.05);
      }
      if (f.reduced) {
        pose(target, 0);
        return;
      }
      const a = damp(uApproach.value, target, 4, dt);
      clock += dt * (0.6 + 2.2 * a);
      uClock.value = clock;
      uTime.value = f.t;
      pose(a, f.t);
    },
    dispose() {
      disposed = true;
      disposeTree(group);
      M.teal.dispose();
      surfaced?.dispose();
    },
  };
}
