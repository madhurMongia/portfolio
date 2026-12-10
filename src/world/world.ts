import {
  AdditiveBlending,
  BackSide,
  CubeCamera,
  BufferAttribute,
  BufferGeometry,
  Color,
  FogExp2,
  GridHelper,
  Group,
  Line,
  LineBasicMaterial,
  HalfFloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  NeutralToneMapping,
  PCFShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  PMREMGenerator,
  PointLight,
  SpotLight,
  Points,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  SRGBColorSpace,
  Vector2,
  Vector3,
  WebGLCubeRenderTarget,
  WebGLRenderer,
  WebGLRenderTarget,
  type MeshStandardMaterial,
  type Texture,
  type Material,
  type Object3D,
} from 'three';
import { LAMP, createEnvironment, createLampLobes, createLights } from '../three-studio';
import { createInstrument, type Instrument, type LayerName } from '../scene';
import { TERM_EVENT, publishBoot, type SimDetail, type TermDetail } from '../dom';
import { flightWindows } from '../flight';
import { createPost, type Post } from './post';
import { bindPresence, releaseStaticGeometry } from './objects/common';
import { resetSharedAssetCaches } from './objects/surface';
import {
  Rig,
  SEQUENCE,
  SMOOTH,
  applyLens,
  approach,
  clamp01,
  journey,
  lerp,
  mkPose,
  orbit,
  seqIndex,
  smooth01,
  type Key,
  type SeqName,
} from './camera';

/**
 * The world: one fixed WebGL canvas behind all content. One renderer,
 * one scene, one camera that travels a path through the stations as the page scrolls. The
 * world is a machine hall: the journey opens at the operator console,
 * the camera flies through a gate, the instrument (the PepsiCo service) comes apart for the
 * pipeline and stands close for recovery, the object modules hold the later stations, and it
 * ends at the on-call clock.
 *
 * World units are metres at the object modules' scale (src/world/objects: the gate is 7.7 m
 * across, the event lanes run z +40 .. -270). The camera flies from z ≈ +21 (hero) to z ≈ -200
 * (contact) along the lanes' clear core; the instrument stands in it at S times its real size.
 * FogExp2 in petrol hides each station from the last.
 */

export type Quality = 'low' | 'high';

export interface WorldOptions {
  canvas: HTMLCanvasElement;
  context: WebGL2RenderingContext;
  quality: Quality;
  reduced: () => boolean;
  /** True while the page's scroll is being eased (Lenis); false for native scrolling and jumps. */
  smoothed?: () => boolean;
  /** Frame scheduling in step with the page's scroll (defaults to requestAnimationFrame). */
  requestFrame?: (cb: FrameRequestCallback) => number;
  cancelFrame?: (id: number) => void;
  modelUrl: string;
  callouts: HTMLElement | null;
  /** The region of the hero the console is framed in (a layout box on the page). */
  heroSlot: HTMLElement | null;
  /** The hero's objects are mounted and drawn (fade the canvas in). */
  onFirstFrame(): void;
  /** The instrument is ready at the pipeline. */
  onInstrument(): void;
  /** The key light's on-screen direction near the hero (for the name's shadow). */
  onLight?(x: number, y: number): void;
  /** The instrument could not be built (model failed to load): fall back to the posters. */
  onFail(reason: unknown): void;
  /** Real loading progress of the instrument, 0..1 (the model's bytes, then compiling). */
  onProgress?(p: number): void;
}

export interface World {
  /**
   * Draw a brass connector from a point on the page (document px, e.g. the end of a heading)
   * to a station's object, or clear it with null. One line at a time.
   */
  link(station: string | null, from?: { x: number; y: number }): void;
  setSim(s: SimDetail): void;
  setHot(layer: LayerName | null): void;
  /** Re-measure station rects (after layout changes the world can't observe). */
  refresh(): void;
  dispose(): void;
}

/** The frame every object module receives (structurally the contract's WorldFrame). */
interface Frame {
  t: number;
  dt: number;
  scroll: number;
  station: string;
  local: number;
  stations: Record<string, number>;
  pointer: { x: number; y: number };
  reduced: boolean;
  quality: Quality;
  /** Smoothed scroll velocity (viewports per second, signed), for things that ripple with it. */
  velocity: number;
  /** Journey position (0 = hero, 1 = the gate, 2 = pipeline, ...). */
  v: number;
  /** The leg being flown (0 = hero to gate ... 8 = about to contact) and how far along it, 0..1. */
  leg: number;
  p: number;
  /** The camera's world position (read only). */
  camera: Vector3;
  /** True during an offscreen environment-probe capture, or 'restore' when reinstating live hall state. */
  probe?: boolean | 'restore';
}
interface WorldObjectLike {
  group: Object3D;
  update(f: Frame): void;
  dispose(): void;
}
type Factory = (o: Record<string, unknown>) => WorldObjectLike | Promise<WorldObjectLike>;

// ------------------------------------------------------------------ layout of the world

/** The instrument's size in the world: 24 times real size (about 6 m across). */
const S = 24;
/** Background, fog and the room's horizon: a petrol a few L* below the page's. */
const ROOM = '#0b1f20';

/** The hall's floor, and where an object's base stands on it (a low plate, never a plinth). */
const FLOOR = -7.5;
const STAND = FLOOR + 0.35;

/**
 * Where each station's subject stands (world metres; the camera travels toward -z). Every
 * object stands on the hall floor; these are the object origins.
 */
const SPOT: Record<SeqName, Vector3> = {
  hero: new Vector3(0, STAND, 0),
  portal: new Vector3(0, 1, -16),
  pipeline: new Vector3(0, STAND, -62),
  recovery: new Vector3(0, STAND, -62),
  // The towers' feet are 2.77 m below their origin, the drum's cradle feet 2.65 m (on the hall's plate),
  // and the cloud floats just clear of its projector ring.
  registry: new Vector3(0, STAND + 2.77, -95),
  duplicates: new Vector3(0, -3.1, -122),
  speed: new Vector3(0, STAND, -148),
  experience: new Vector3(0, STAND + 2.65, -174),
  about: new Vector3(0, -5, -200),
  contact: new Vector3(0, STAND, -222),
};

/**
 * Object modules: their station and the journey range in which they are drawn and updated.
 * Modules are authored at world scale and mounted at scale 1 on their station's spot.
 * `fade`: how much of the range's start and end the object spends coming out of, and going
 * back into, the room's colour (see bindPresence). The towers, the cloud, the console and the
 * gate hand over by their own means and have none.
 */
const PLACE: Record<string, { at: SeqName; range: [number, number]; yaw?: number; offset?: Vector3; fade?: [number, number] }> = {
  terminal: { at: 'hero', range: [-1, 1.2], yaw: -0.42 },
  portal: { at: 'portal', range: [-1, 2.4] },
  chains: { at: 'registry', range: [3.02, 4.98], yaw: -0.2 },
  embedding: { at: 'duplicates', range: [4.02, 5.98] },
  speedTunnel: { at: 'speed', range: [5.02, 6.62], fade: [0.25, 0.25] },
  timeline: { at: 'experience', range: [6.4, 7.62], yaw: 0.15, fade: [0.25, 0.25] },
  oncall: { at: 'contact', range: [7.3, 10], yaw: -0.25, fade: [0.25, 0] },
};

/** Objects the opening frame needs: the canvas fades in once these are mounted (or have failed). */
const OPENING = ['hall', 'terminal', 'portal', 'eventField'];

/** How far (radians) the camera swings round each station's subject across its dwell. */
const ORBIT: Partial<Record<SeqName, number>> = { hero: 0.16, pipeline: 0.28, recovery: 0.16, registry: 0.26, duplicates: 0.24, speed: 0.08, experience: 0.24, about: 0.1, contact: 0.22 };
/** The speed streak's strength in the middle of each flight (leg 0 = hero to gate ...). */
const WARP = [0.2, 0.1, 0, 0.25, 0.15, 0.6, 0.2, 0, 0.1];

/** How far (radians per station of travel) each object turns on its plinth as the camera passes. */
// Only objects that stand on one centred base turn; the towers and the hoops keep their feet.
const TURN: Record<string, number> = { terminal: 0.4, oncall: 0.35 };

/** World objects that cast and take the station lamp's shadow (the instrument does too, in src/scene.ts). */
const SHADOWS = new Set(['terminal', 'oncall', 'chains', 'timeline', 'speedTunnel', 'portal']);
/** The underside of the hall's pendant lamps (src/world/objects/hall.ts, LAMP_Y). */
const LAMP_TOP = 12;
/** Where the key light and its shadow stand, by journey position. */
const SHADOW_AT: [number, SeqName][] = [[0, 'hero'], [2, 'pipeline'], [3, 'pipeline'], [4, 'registry'], [6, 'speed'], [7, 'experience'], [9, 'contact']];

/** The instrument stands at the pipeline only; it is drawn while the camera is near it. */
const INSTRUMENT_RANGE: [number, number] = [0.7, 3.9];
const YAW_PIPE = 0.5;
const YAW_CLOSE = 0.3;
const IDX_PORTAL = seqIndex('portal');
const IDX_PIPELINE = seqIndex('pipeline');
const IDX_REGISTRY = seqIndex('registry');
const IDX_EXPERIENCE = seqIndex('experience');
const IDX_ABOUT = seqIndex('about');
const IDX_CONTACT = seqIndex('contact');
/** The console's size as framed in the hero (m): width, height, and where its middle is. */
const CONSOLE = { w: 8.4, h: 6.2, mid: 2.5 };

const rad = (d: number) => (d * Math.PI) / 180;

// ------------------------------------------------------------------ shaders

const BACKDROP_VERT = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

/** The room beyond the fog: petrol at the horizon (the fog's own colour), the lamp's warm haze. */
const BACKDROP_FRAG = /* glsl */ `
varying vec3 vDir;
uniform vec3 uHorizon;
uniform vec3 uTop;
uniform vec3 uBottom;
uniform vec3 uLamp;
uniform vec3 uLampDir;
uniform vec3 uCool;
void main() {
  vec3 d = normalize(vDir);
  float h = d.y;
  vec3 c = mix(uHorizon, uTop, smoothstep(0.02, 0.75, h));
  c = mix(c, uBottom, smoothstep(0.0, -0.35, h));
  c += uLamp * pow(max(dot(d, uLampDir), 0.0), 5.0);
  c += uCool * pow(max(dot(d, -uLampDir), 0.0), 3.0) * smoothstep(-0.1, 0.3, h);
  gl_FragColor = vec4(c, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const DUST_VERT = /* glsl */ `
attribute vec4 aSeed;
uniform float uTime;
uniform float uViewH;
uniform float uFog;
varying float vAlpha;
varying float vTone;
void main() {
  vec3 p = position;
  float ph = aSeed.x * 6.2831;
  p.x += sin(uTime * (0.07 + aSeed.y * 0.06) + ph) * 0.6;
  p.y += sin(uTime * (0.05 + aSeed.z * 0.05) + ph * 1.7) * 0.45;
  p.z += cos(uTime * (0.06 + aSeed.y * 0.05) + ph * 0.6) * 0.6;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  float depth = -mv.z;
  float size = mix(0.04, 0.13, aSeed.w);
  float px = size * projectionMatrix[1][1] * 0.5 * uViewH / max(depth, 0.05);
  float e = 1.0;
  if (px < 1.5) { e = px * px / 2.25; px = 1.5; }
  gl_PointSize = px;
  gl_Position = projectionMatrix * mv;
  float fog = exp(-uFog * uFog * depth * depth);
  float near = smoothstep(1.0, 4.0, depth);
  float twinkle = 0.65 + 0.35 * sin(uTime * (0.6 + aSeed.z) + ph * 3.0);
  vAlpha = e * fog * near * twinkle;
  vTone = aSeed.y;
}`;

const DUST_FRAG = /* glsl */ `
varying float vAlpha;
varying float vTone;
uniform vec3 uA;
uniform vec3 uB;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d = dot(q, q);
  if (d > 1.0) discard;
  float k = exp(-d * 3.5) * (1.0 - d);
  gl_FragColor = vec4(mix(uA, uB, vTone) * k * vAlpha, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

// ------------------------------------------------------------------ helpers

const linear = (hex: string, k = 1) => new Color(hex).multiplyScalar(k);
const dirOf = (azimuth: number, elevation: number) =>
  new Vector3(Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation));

function normalizeRegistry(mod: Record<string, unknown>): [string, Factory][] {
  const out: [string, Factory][] = [];
  const add = (name: string, f: unknown) => {
    if (typeof f === 'function') out.push([name, f as Factory]);
    else if (f && typeof f === 'object') {
      // A module namespace: its `create` (or default) export is the factory.
      const m = f as Record<string, unknown>;
      const fn = m.create ?? m.default ?? Object.entries(m).find(([k, v]) => /^create[A-Z]/.test(k) && typeof v === 'function')?.[1];
      if (typeof fn === 'function') out.push([name, fn as Factory]);
    }
  };
  const table = (mod.objects ?? mod.default ?? null) as unknown;
  if (Array.isArray(table)) {
    for (const e of table) {
      const x = e as { name?: string; create?: unknown; factory?: unknown };
      if (x && x.name) add(x.name, x.create ?? x.factory);
    }
  } else if (table && typeof table === 'object') {
    for (const [k, v] of Object.entries(table as Record<string, unknown>)) add(k, v);
  }
  if (!out.length) {
    for (const [k, v] of Object.entries(mod)) {
      const m = /^create([A-Z]\w*)$/.exec(k);
      if (m) add(m[1][0].toLowerCase() + m[1].slice(1), v);
    }
  }
  return out;
}

// ------------------------------------------------------------------ factory

export async function createWorld(o: WorldOptions): Promise<World> {
  const high = o.quality === 'high';
  const { canvas } = o;
  const renderer = new WebGLRenderer({ canvas, context: o.context, antialias: !high, alpha: false, powerPreference: 'high-performance' });
  // Skip synchronous gl.getProgramInfoLog/getShaderInfoLog validation stalls in production builds.
  renderer.debug.checkShaderErrors = import.meta.env.DEV;
  // Count the complete rendered frame, including shadows and composer passes.
  // Three otherwise resets these counters on each pass, leaving QA with only the last quad.
  renderer.info.autoReset = false;
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = NeutralToneMapping;
  renderer.toneMappingExposure = 1;
  renderer.setClearColor(new Color(ROOM), 1);
  renderer.transmissionResolutionScale = 0.5;
  renderer.shadowMap.enabled = high;
  renderer.shadowMap.type = PCFShadowMap;

  const scene = new Scene();
  const fog = new FogExp2(new Color(ROOM), 0.03);
  scene.fog = fog;
  const env = createEnvironment(renderer);
  scene.environment = env;
  // Yield once after WebGL init + PMREM bake so the entry curtain paints smoothly during boot.
  await yieldTask();
  if (o.context?.isContextLost()) {
    env.dispose();
    renderer.dispose();
    throw new Error('WebGL context lost');
  }
  const lights = createLights(scene, high, S);
  // The light that is seen is the light that lights: over each station hangs a pendant lamp
  // (the hall draws it and its shaft), and a spot shines from it onto the station's object,
  // casting the shadows. The studio key stays as a modelling light from the front left, with
  // no shadow of its own. (?spot=0 keeps the earlier arrangement, for comparison.)
  const spotOn = high && !/[?&]spot=0\b/.test(location.search);
  // (No falloff with distance: the object's top is much nearer the lamp than its foot, and an
  // inverse-square lamp burned the instrument's dial while its base stayed dim.)
  const spot = new SpotLight(new Color('#fff0dc'), 0, 0, 0.44, 0.6, 0);
  if (spotOn) {
    spot.castShadow = true;
    spot.shadow.mapSize.set(1024, 1024);
    spot.shadow.camera.near = 2;
    spot.shadow.camera.far = 34;
    spot.shadow.bias = -0.00025;
    spot.shadow.normalBias = 0.024;
    spot.shadow.radius = 3;
    lights.key.castShadow = false;
    scene.add(spot, spot.target);
  }
  const KEY_FULL = lights.key.intensity;

  const camera = new PerspectiveCamera(30, 1, 0.1, 600);
  scene.add(camera);
  // The alarm lamp's light on the hall: dark until the 03:00 page lands (it exists from the
  // start so no program is rebuilt when it comes on).
  const pageLight = new PointLight(new Color('#d9503f'), 0, 90, 1.6);
  pageLight.position.copy(SPOT.contact).add(new Vector3(3.2, 8.5, 3));
  scene.add(pageLight);
  // A light under the hand: a warm lamp that hangs in front of whatever the camera is looking
  // at and follows the cursor, so moving the mouse relights the machined metal.
  const handLight = new PointLight(new Color('#ffe6bd'), 0, 46, 1.8);
  scene.add(handLight);
  const handAt = new Vector3();

  // ---------------------------------------------------------------- the room
  const lampDir = dirOf(LAMP.azimuth, LAMP.elevation * 0.55);
  const backdrop = new Mesh(
    new SphereGeometry(300, 48, 24),
    new ShaderMaterial({
      vertexShader: BACKDROP_VERT,
      fragmentShader: BACKDROP_FRAG,
      side: BackSide,
      depthWrite: false,
      fog: false,
      uniforms: {
        uHorizon: { value: linear(ROOM) },
        uTop: { value: linear('#081819') },
        uBottom: { value: linear('#071617') },
        uLamp: { value: linear('#2f5856', 0.45) },
        uLampDir: { value: lampDir },
        uCool: { value: linear('#16393a', 0.35) },
      },
    }),
  );
  backdrop.renderOrder = -10;
  backdrop.frustumCulled = false;
  scene.add(backdrop);

  // One orientation cue: a faint ground grid far below the lanes; the fog eats it by ~60 m.
  const grid = new GridHelper(400, 80, new Color('#bfc9c2'), new Color('#bfc9c2'));
  {
    const m = grid.material as LineBasicMaterial;
    m.transparent = true;
    m.opacity = 0.07;
    m.depthWrite = false;
    m.toneMapped = false;
  }
  grid.position.set(0, -7.5, -110);
  scene.add(grid);

  // The connector: a 1px brass line from a hovered or focused heading to its object.
  const linkGeo = new BufferGeometry();
  linkGeo.setAttribute('position', new BufferAttribute(new Float32Array(6), 3));
  const linkMat = new LineBasicMaterial({ color: new Color('#c8ad71'), transparent: true, opacity: 0, depthTest: false, depthWrite: false, fog: false, toneMapped: false });
  const link = new Line(linkGeo, linkMat);
  link.frustumCulled = false;
  link.renderOrder = 30;
  link.visible = false;
  scene.add(link);
  let linkTo: string | null = null;
  let lastLink: string | null = null;
  let linkFrom = { x: 0, y: 0 };
  let linkGrow = 0;
  let linkAlpha = 0;
  const linkA = new Vector3();
  const linkB = new Vector3();

  // ---------------------------------------------------------------- dust (the air)
  const rig = new Rig();
  const dustCount = high ? 1800 : 600;
  const dustGeo = new BufferGeometry();
  const dustMat = new ShaderMaterial({
    vertexShader: DUST_VERT,
    fragmentShader: DUST_FRAG,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uViewH: { value: 900 },
      uFog: { value: 0.03 },
      uA: { value: linear('#5f8f8a', 0.55) },
      uB: { value: linear('#bfc9c2', 0.7) },
    },
  });
  const dust = new Points(dustGeo, dustMat);
  dust.frustumCulled = false;
  scene.add(dust);
  function seedDust() {
    const path = rig.path;
    if (!path) return;
    const pos = new Float32Array(dustCount * 3);
    const seed = new Float32Array(dustCount * 4);
    let s = 1234567;
    const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    const p = new Vector3();
    for (let i = 0; i < dustCount; i++) {
      path.getPoint(Math.min(1, rnd() * 1.04), p);
      const a = rnd() * Math.PI * 2;
      const r = 1.5 + Math.pow(rnd(), 0.7) * 16;
      pos[i * 3] = p.x + Math.cos(a) * r;
      pos[i * 3 + 1] = p.y + Math.sin(a) * r * 0.6;
      pos[i * 3 + 2] = p.z + (rnd() - 0.5) * 12;
      seed[i * 4] = rnd();
      seed[i * 4 + 1] = rnd();
      seed[i * 4 + 2] = rnd();
      seed[i * 4 + 3] = rnd();
    }
    dustGeo.setAttribute('position', new BufferAttribute(pos, 3));
    dustGeo.setAttribute('aSeed', new BufferAttribute(seed, 4));
  }

  // The low tier has no finish pass: the same falloff behind the reading column is a quad drawn
  // last, straight in clip space, blending toward the room's colour.
  const scrimMat = new ShaderMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
    fog: false,
    uniforms: { uSide: { value: -1 }, uScrim: { value: 0.5 }, uScrimW: { value: 0.46 }, uRoom: { value: linear(ROOM) } },
    vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`,
    fragmentShader: /* glsl */ `
uniform float uSide;
uniform float uScrim;
uniform float uScrimW;
uniform vec3 uRoom;
varying vec2 vUv;
void main() {
  float side = uSide < 0.0 ? vUv.x : 1.0 - vUv.x;
  float a = (1.0 - smoothstep(0.0, uScrimW, side)) * abs(uSide) * uScrim;
  gl_FragColor = vec4(uRoom, a);
  #include <colorspace_fragment>
}`,
  });
  const scrim = new Mesh(new PlaneGeometry(2, 2), scrimMat);
  scrim.frustumCulled = false;
  scrim.renderOrder = 25;
  scrim.visible = !high;
  scene.add(scrim);

  // ---------------------------------------------------------------- post
  // The high tier draws through its own pipeline (src/world/post.ts): the scene into a
  // multisampled HDR target, contact shade, bloom, tone map, the edge pass, the finish pass.
  const post: Post | null = high
    ? createPost(renderer, scene, camera, { ao: !/[?&]ao=0\b/.test(location.search), smaa: !/[?&]smaa=0\b/.test(location.search) })
    : null;
  const postOn = post !== null;
  const finish = post?.finish ?? null;
  /** The contact shade has been shed for good (see shed()). */
  let aoOff = false;
  /** 1 at a stop, 0 in flight: what belongs to the stops (contact shade, the floor's mirror) follows it. */
  let stopK = 1;
  let postW = 1;
  let postH = 1;
  const markGtaoDirty = () => post?.markGtaoDirty();

  /**
   * Compile programs for either the whole scene or one newly mounted subtree, targeting the
   * composer's linear buffer on the high tier so no flight hitches on a compile.
   */
  const compiledTextures = new WeakSet<Texture>();
  async function initObjectTextures(root: Object3D) {
    const texs: Texture[] = [];
    root.traverse((x) => {
      const mats = (x as Mesh).material;
      for (const m of Array.isArray(mats) ? mats : mats ? [mats] : []) {
        const std = m as unknown as Record<string, unknown>;
        for (const k of ['map', 'aoMap', 'emissiveMap', 'normalMap', 'roughnessMap', 'metalnessMap']) {
          const t = std[k] as Texture | undefined;
          if (t && t.isTexture && !compiledTextures.has(t)) {
            compiledTextures.add(t);
            texs.push(t);
          }
        }
        const uniforms = (m as ShaderMaterial).uniforms;
        if (uniforms) {
          for (const u of Object.values(uniforms)) {
            const t = u?.value as Texture | undefined;
            if (t && t.isTexture && !compiledTextures.has(t)) {
              compiledTextures.add(t);
              texs.push(t);
            }
          }
        }
      }
    });
    for (const t of texs) {
      if (disposed) return;
      renderer.initTexture(t);
      await yieldTask();
    }
  }
  async function precompile(target: Object3D = scene) {
    if (disposed) return;
    const keep = renderer.getRenderTarget();
    if (post) renderer.setRenderTarget(post.msaaRT);
    const hidden: Object3D[] = [];
    target.traverse((x) => {
      if (!x.visible) {
        hidden.push(x);
        x.visible = true;
      }
    });
    // Temporarily reveal target's ancestors so compileAsync actually visits it.
    for (let p = target.parent; p && p !== scene; p = p.parent) {
      if (!p.visible) {
        hidden.push(p);
        p.visible = true;
      }
    }
    let pending: Promise<unknown>;
    try {
      pending = target === scene ? renderer.compileAsync(scene, camera) : renderer.compileAsync(target, camera, scene);
    } finally {
      // compileAsync synchronously traverses and queues shaders before returning its readiness poll;
      // restore visibility and render target immediately so concurrent frames never see leaked state.
      for (const x of hidden) x.visible = false;
      renderer.setRenderTarget(keep);
    }
    await pending;
  }

  // ---------------------------------------------------------------- stations
  const stationEls: Partial<Record<SeqName, HTMLElement>> = {};
  for (const name of SEQUENCE) {
    const el =
      name === 'portal'
        ? document.querySelector<HTMLElement>('[data-gate]')
        : document.querySelector<HTMLElement>(`section[data-station="${name}"], [data-station="${name}"]`);
    if (el) stationEls[name] = el;
  }
  let rests: number[] = SEQUENCE.map((_, i) => i * 800);
  let wins: (readonly [number, number] | null)[] = [];
  const tops: number[] = SEQUENCE.map(() => 0);
  const heights: number[] = SEQUENCE.map(() => 1);
  let maxScroll = 1;
  let vh = window.innerHeight;
  let W = 1;
  let H = 1;
  let wide = true;
  let labels = false;
  let slotRect: { x: number; y: number; w: number; h: number } | null = null;
  let portalScale = 1;

  /** The hero's slot on the page (document px): the console is framed inside it. */
  function measureSlot() {
    const r = o.heroSlot?.getBoundingClientRect();
    if (!r || r.width < 40 || r.height < 40) return null;
    return { x: r.left + window.scrollX, y: r.top + window.scrollY, w: r.width, h: r.height };
  }

  function measure() {
    vh = window.innerHeight;
    W = Math.max(1, canvas.clientWidth || window.innerWidth);
    H = Math.max(1, canvas.clientHeight || window.innerHeight);
    wide = W >= 1100;
    maxScroll = Math.max(1, document.documentElement.scrollHeight - vh);
    const sy = window.scrollY;
    const raw = SEQUENCE.map((name, i) => {
      const el = stationEls[name];
      if (!el) return NaN;
      const r = el.getBoundingClientRect();
      tops[i] = r.top + sy;
      heights[i] = Math.max(1, r.height);
      if (name === 'hero') return 0;
      return Math.min(maxScroll, Math.max(0, tops[i] + r.height / 2 - vh / 2));
    });
    // Missing stations sit between their neighbours; rests always increase.
    for (let i = 0; i < raw.length; i++) {
      if (!Number.isNaN(raw[i])) continue;
      let j = i + 1;
      while (j < raw.length && Number.isNaN(raw[j])) j++;
      const a = i > 0 ? raw[i - 1] : 0;
      const b = j < raw.length ? raw[j] : maxScroll;
      raw[i] = a + (b - a) / (j - i + 1);
    }
    for (let i = 1; i < raw.length; i++) raw[i] = Math.max(raw[i], raw[i - 1] + 1);
    rests = raw;
    // The flight rooms' windows, by the stop each flight leaves (clamped between its rests).
    wins = SEQUENCE.map(() => null);
    for (const w of flightWindows()) {
      const i = SEQUENCE.indexOf(w.from as SeqName);
      if (i < 0 || i >= rests.length - 1) continue;
      const a = Math.max(rests[i], Math.min(rests[i + 1], w.start));
      const b = Math.max(a, Math.min(rests[i + 1], w.end));
      if (b - a > 40) wins[i] = [a, b];
    }
    labels = !!o.callouts && getComputedStyle(o.callouts).display !== 'none';
    slotRect = measureSlot();
    buildKeys();
    resize();
  }

  // ---------------------------------------------------------------- keys
  let instrument: Instrument | null = null;
  /** Each object's largest side (m), from its module (group.userData.extent) once mounted. */
  const extents: Record<string, number> = { chains: 10.2, embedding: 8.9, speedTunnel: 8.4, timeline: 7.8, portal: 9.2 };

  function buildKeys() {
    const k: Key[] = [];
    const at = (n: SeqName) => seqIndex(n);
    const n = !wide;
    // Hero: the operator console, framed inside the hero's slot on the page (lower right on
    // wide screens, the middle band on phones), seen from the front and a little above.
    {
      const look = SPOT.hero.clone().add(new Vector3(0, CONSOLE.mid, 0));
      const dist = 26;
      const pos = orbit(look, dist, 0, 0.2);
      const heroWide = wide || (W >= 900 && W / H >= 1.25);
      let zoom: number;
      let ax: number;
      let ay: number;
      if (heroWide) {
        // Wide screens: the console is the subject. It takes the right half at about 46% of
        // the width (never more than 60% of the height) and stands on the bottom margin.
        zoom = Math.max(CONSOLE.w / (2 * dist * (W / H) * 0.46), CONSOLE.h / (2 * dist * 0.6));
        const tall = CONSOLE.h / (2 * zoom * dist);
        ax = 0.72;
        ay = 1 - 36 / H - tall * 0.5;
      } else {
        // Narrow screens: it fits the part of the hero's slot that is on screen.
        const R = slotRect;
        const top = R ? Math.max(0, R.y) : 0;
        const bottom = R ? Math.min(H - 56, R.y + R.h) : H;
        const boxH = Math.max(120, bottom - top);
        zoom = R ? Math.max((CONSOLE.h * H) / (2 * dist * boxH * 0.9), (CONSOLE.w * H) / (2 * dist * R.w * 0.9)) : 0.3;
        ax = R ? (R.x + R.w * 0.5) / W : 0.5;
        ay = R ? (top + boxH * 0.56) / H : 0.62;
      }
      k.push({ at: 0, pos, look, zoom, ax, ay, fog: 0.008 });
      // Compose the complete gate above the instrument, independently of the image's aspect
      // ratio. This is measured only on refresh: the camera still follows one reversible path.
      const forward = look.clone().sub(pos).normalize();
      const right = new Vector3().crossVectors(forward, new Vector3(0, 1, 0)).normalize();
      const up = new Vector3().crossVectors(right, forward).normalize();
      const depth = 34;
      // The gate stands back, above and beyond the console: where the journey goes next.
      const gateX = heroWide ? 0.83 : 0.5;
      const gateY = heroWide ? 0.25 : 0.49;
      // The outer gimbal extends beyond the dial's advertised extent; leave that metal clear
      // of the masthead too. Phones put the role above the ring and the instrument below it.
      const diameter = heroWide ? 0.3 : Math.min(0.32, (W / H) * 0.75);
      SPOT.portal.copy(pos).addScaledVector(forward, depth)
        .addScaledVector(right, (gateX - ax) * 2 * zoom * depth * (W / H))
        .addScaledVector(up, (ay - gateY) * 2 * zoom * depth);
      portalScale = (diameter * 2 * zoom * depth) / (extents.portal * Math.abs(forward.z));
      if (portalMount) {
        portalMount.mount.position.copy(SPOT.portal);
        portalMount.mount.scale.setScalar(portalScale);
        // Its stand reaches the hall floor from wherever the hero's composition has put it.
        (portalMount.obj as WorldObjectLike & { setGround?(y: number): void }).setGround?.((FLOOR - SPOT.portal.y) / portalScale);
      }
      // Leaving, the console stays in the lower part of the frame while its text lifts off
      // the glass: the handover is what this stretch is about, so it is not flown past.
      k.push({
        at: 0.22,
        pos: pos.clone().add(new Vector3(0.6, 2.2, -5)),
        look: look.clone().lerp(SPOT.portal, 0.4),
        zoom: lerp(zoom, Math.tan(rad(21)), 0.4),
        ax: heroWide ? 0.6 : 0.5,
        ay: 0.55,
        fog: 0.01,
      });
    }
    // Lift off over the instrument, the gate ahead; the view widens as it nears (42° → 55°).
    k.push({ at: 0.45, pos: SPOT.portal.clone().add(new Vector3(1.2, 2.8, 14)), look: SPOT.portal.clone(), zoom: Math.tan(rad(21)), ax: 0.5, ay: 0.5, fog: 0.012 });
    // Through the gate, looking at the arriving pipeline rather than a wall of fog.
    const arrival = SPOT.pipeline.clone().add(new Vector3(0, 3.4, 0));
    k.push({ at: at('portal'), pos: SPOT.portal.clone(), look: arrival.clone(), zoom: Math.tan(rad(27.5)), ax: 0.5, ay: 0.5, fog: 0.016 });
    k.push({ at: 1.3, pos: SPOT.portal.clone().lerp(new Vector3(2.6, -1, -36), 0.76), look: arrival.clone(), zoom: Math.tan(rad(21)), ax: wide ? 0.57 : 0.5, ay: wide ? 0.5 : 0.38, fog: 0.013 });
    // The pipeline, taken apart, beside its text.
    {
      const look = SPOT.pipeline.clone().add(new Vector3(0, 0.145 * S, 0));
      k.push({ at: at('pipeline'), pos: orbit(look, (n ? 1.3 : 1.05) * S, 0.04, 0.27), look, zoom: n ? 0.3 : 0.24, ax: n ? 0.5 : 0.64, ay: n ? 0.3 : 0.52, fog: 0.014 });
    }
    // Recovery: close on the outbox, dispatcher and cover.
    {
      const look = SPOT.recovery.clone().add(new Vector3(0, 0.125 * S, 0));
      if (!n) {
        // On the way: the machine reaches its final size by mid-flight while the lens keeps
        // narrowing, so through the scan the hall behind it goes on closing in (a dolly-zoom).
        const mid = SPOT.pipeline.clone().lerp(SPOT.recovery, 0.5).add(new Vector3(0, 0.135 * S, 0));
        k.push({ at: 2.45, pos: orbit(mid, 0.875 * S, 0.2, 0.235), look: mid, zoom: 0.185, ax: 0.69, ay: 0.49, fog: 0.015 });
      }
      k.push({ at: at('recovery'), pos: orbit(look, (n ? 0.95 : 0.74) * S, 0.34, 0.2), look, zoom: n ? 0.3 : 0.23, ax: n ? 0.5 : 0.74, ay: n ? 0.22 : 0.46, fog: 0.016 });
      // Leave it low: a run along the floor's brass bus with the beads that build the registry,
      // close past a gantry column (the column crosses the frame like a wipe).
      const fly = { zoom: 0.3, ax: 0.5, ay: n ? 0.4 : 0.5, fog: 0.016 };
      k.push({ at: 3.3, pos: new Vector3(7.2, FLOOR + 1.2, -70), look: new Vector3(8.2, FLOOR + 0.6, -81), ...fly });
      k.push({ at: 3.55, pos: new Vector3(10.4, FLOOR + 1.4, -78.5), look: new Vector3(5.5, FLOOR + 1.5, -90.5), ...fly });
    }
    // The later stations: each object a confident presence opposite the reading column. The
    // camera distance comes from the object's own extent, so it spans `frac` of the viewport
    // width (about 55% on desktop, most of a phone's width).
    const aspect = W / H;
    const station = (name: SeqName, obj: string, az: number, pitch: number, zoom: number, ax: number, ay: number, fogD: number, frac = 0.48) => {
      const look = SPOT[name].clone();
      const extent = extents[obj] ?? 9;
      const dist = Math.max(7, extent / ((n ? 0.85 : frac) * 2 * zoom * aspect));
      k.push({ at: at(name), pos: orbit(look, dist, az, pitch), look, zoom, ax: n ? 0.5 : ax, ay: n ? 0.3 : ay, fog: Math.min(fogD, 0.4 / dist) });
      return { look, dist, az, pitch };
    };
    // Between two objects the camera lifts over the one it leaves (never through it).
    const reg = station('registry', 'chains', 0.28, 0.24, Math.tan(rad(24)), 0.22, 0.5, 0.02, 0.43);
    const dup = station('duplicates', 'embedding', -0.3, 0.12, Math.tan(rad(26)), 0.3, 0.48, 0.02, 0.52);
    // Registry to duplicates: one arc round the swarm as the towers come apart into the
    // cloud's points. No lift: the camera swings from one view to the other, a little wider
    // in the middle, its aim travelling from the towers to the cloud.
    for (const p of [0.25, 0.5, 0.75]) {
      const e = smooth01(p);
      const look = reg.look.clone().lerp(dup.look, smooth01((p - 0.2) / 0.6));
      const dist = lerp(reg.dist, dup.dist, e) * (1 + 0.15 * Math.sin(Math.PI * p));
      k.push({ at: 4 + p, pos: orbit(look, dist, lerp(reg.az, dup.az, e), lerp(reg.pitch, dup.pitch, e)), look, zoom: 0.3, ax: 0.5, ay: n ? 0.4 : 0.5, fog: 0.016 });
    }
    // Duplicates to speed: swing in behind the cloud as it winds down into a line, and run
    // along that line into the brass lane.
    k.push({ at: 5.4, pos: new Vector3(4.5, -3.2, -116), look: new Vector3(1.6, -5, -134), zoom: 0.3, ax: 0.5, ay: n ? 0.4 : 0.5, fog: 0.014 });
    k.push({ at: 5.8, pos: new Vector3(3.2, -5.4, -131), look: new Vector3(2.4, -6.9, -152), zoom: 0.34, ax: 0.5, ay: n ? 0.4 : 0.5, fog: 0.012 });
    // Seconds are metres here: fit the entrance, not the old lane's entire 1,200 m length.
    // Its far end should disappear into the room while the seven-metre brass lane ends nearby.
    k.push({ at: at('speed'), pos: SPOT.speed.clone().add(new Vector3(n ? 0 : 0.5, n ? 5 : 3.5, n ? 15 : 10)), look: SPOT.speed.clone().add(new Vector3(0, 0.4, -35)), zoom: Math.tan(rad(34)), ax: n ? 0.5 : 0.38, ay: n ? 0.3 : 0.5, fog: 0.009 });
    // Speed to experience: no lift. The camera drops onto the lane, runs along it and turns
    // off it toward the drum (the roll is added in the frame: one gesture with the shear).
    k.push({ at: 6.35, pos: new Vector3(1.2, -5.6, -150), look: new Vector3(1.5, -6.4, -164), zoom: 0.5, ax: 0.5, ay: n ? 0.4 : 0.5, fog: 0.014 });
    k.push({ at: 6.7, pos: new Vector3(-3.5, -4.2, -158), look: SPOT.experience.clone(), zoom: 0.36, ax: 0.5, ay: n ? 0.4 : 0.5, fog: 0.018 });
    // Experience: the role details read in the right-hand column (the big company names on the
    // left are display type), so the timeline stands left, behind the names.
    station('experience', 'timeline', -0.6, 0.2, 0.32, 0.25, 0.55, 0.02, 0.5);
    // Experience to about: a level pass beside the drum as the hall's lamps go out, down into
    // the aisle: a crane, not a hop.
    k.push({ at: 7.45, pos: new Vector3(-6.2, -1.2, -172), look: new Vector3(-1.5, -4.2, -196), zoom: 0.27, ax: 0.5, ay: n ? 0.36 : 0.5, fog: 0.02 });
    // About: low in the aisle, a long look down the hall to the on-call lamp in the fog.
    k.push({ at: at('about'), pos: new Vector3(n ? 0 : -3, -1.4, -183), look: new Vector3(0, -5.4, -226), zoom: 0.34, ax: 0.5, ay: n ? 0.24 : 0.27, fog: 0.009 });
    // Contact: the on-call clock, from the front right and above, beside the question.
    {
      const look = SPOT.contact.clone().add(new Vector3(0, 1.7, 0));
      const extent = extents.oncall ?? 9;
      const zoom = n ? 0.3 : 0.25;
      const dist = Math.max(12, extent / ((n ? 0.86 : 0.42) * 2 * zoom * aspect));
      k.push({ at: at('contact'), pos: orbit(look, dist, 0.16, 0.36), look, zoom, ax: n ? 0.5 : 0.7, ay: n ? 0.7 : 0.52, fog: 0.012 });
    }
    rig.setKeys(k);
    // Route joins are baked from the full rig path; rebuild whenever any key or anchor moved.
    const arrivalSig = `${SPOT.portal.x.toFixed(3)},${SPOT.portal.y.toFixed(3)},${SPOT.portal.z.toFixed(3)}|${SPOT.pipeline.x.toFixed(3)},${SPOT.pipeline.y.toFixed(3)},${SPOT.pipeline.z.toFixed(3)}|${k.map((pt) => `${pt.pos.x.toFixed(2)},${pt.pos.y.toFixed(2)},${pt.pos.z.toFixed(2)}`).join(';')}`;
    if (eventFieldObj && arrivalSig !== lastArrivalSig) {
      lastArrivalSig = arrivalSig;
      eventFieldObj.setArrival?.(SPOT.portal, SPOT.pipeline, rig.path);
    }
    if (!dustGeo.getAttribute('position')) seedDust();
  }

  /**
   * The hall's gantries are architecture: square to the hall, on its axis, one between every
   * two stations (never beside a station's subject), so every flight passes under a frame.
   */
  const GANTRY_Z = [-31, -78.5, -108.5, -135, -161, -198, -247];
  function placeGantries() {
    const hall = mounted.find((m) => m.name === 'hall')?.obj as (WorldObjectLike & {
      setGantries?(list: { pos: Vector3; dir: Vector3 }[]): void;
    }) | undefined;
    hall?.setGantries?.(GANTRY_Z.map((z) => ({ pos: new Vector3(0, 0, z), dir: new Vector3(0, 0, -1) })));
  }

  // ---------------------------------------------------------------- sizing
  const coarse = window.matchMedia('(pointer: coarse)').matches;
  /** True when Lenis is smoothing the scroll (a fine pointer, full motion). */
  const eased = !coarse && !o.reduced();
  let dprCap = high ? 1.75 : 1.5;
  const budget = high ? 4.6e6 : 2.4e6;
  let sizedW = 0;
  let sizedH = 0;
  let sizedDpr = 0;
  function resize() {
    const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, dprCap, Math.sqrt(budget / (W * H))));
    if (W === sizedW && H === sizedH && dpr === sizedDpr) return;
    sizedW = W;
    sizedH = H;
    sizedDpr = dpr;
    renderer.setPixelRatio(dpr);
    renderer.setSize(W, H, false);
    if (post) {
      const pw = Math.max(1, Math.round(W * dpr));
      const ph = Math.max(1, Math.round(H * dpr));
      postW = pw;
      postH = ph;
      post.setSize(pw, ph);
      reflRT?.setSize(Math.max(2, Math.round(pw * 0.35)), Math.max(2, Math.round(ph * 0.35)));
    }
    finish?.uniforms.uRes.value.set(postOn ? postW : W * dpr, postOn ? postH : H * dpr);
    devRT?.dispose();
    devRT = null;
    develop = -1;
    dustMat.uniforms.uViewH.value = H * dpr;
    wake();
  }

  // ---------------------------------------------------------------- pointer
  const pointer = { x: 0, y: 0 };
  const pointerT = { x: 0, y: 0 };
  // Dragging on open ground (anything that is not text or a control) swings the camera round
  // the subject; letting go lets it swing back.
  const SOLID = 'a, button, input, select, textarea, label, canvas, p, h1, h2, h3, li, dl, figure, [role="tab"], .sh, .masthead, .rail, .boot';
  let dragFrom: number | null = null;
  let dragTarget = 0;
  let drag = 0;
  const onDown = (e: PointerEvent) => {
    if (e.pointerType !== 'mouse' || e.button !== 0 || o.reduced()) return;
    const hit = e.target as Element | null;
    // The console's own region is a button, but a drag that starts on it still looks around.
    if (hit?.closest?.(SOLID) && !hit.closest('[data-slot="hero"]')) return;
    dragFrom = e.clientX;
  };
  const onUp = () => {
    if (dragFrom === null) return;
    dragFrom = null;
    dragTarget = 0;
    // A look-around that ends on a control is not a click on it.
    if (document.documentElement.classList.contains('is-looking')) document.documentElement.dataset.looked = String(performance.now());
    document.documentElement.classList.remove('is-looking');
    wake();
  };
  const onMove = (e: PointerEvent) => {
    if (e.pointerType !== 'mouse') return;
    pointerT.x = (e.clientX / window.innerWidth) * 2 - 1;
    pointerT.y = (e.clientY / window.innerHeight) * 2 - 1;
    if (dragFrom !== null) {
      const dx = (e.clientX - dragFrom) / Math.max(1, window.innerWidth);
      if (Math.abs(dx) > 0.004) document.documentElement.classList.add('is-looking');
      dragTarget = Math.max(-0.85, Math.min(0.85, -dx * 2.4));
    }
  };
  const onLeave = () => {
    pointerT.x = pointerT.y = 0;
  };
  window.addEventListener('pointermove', onMove, { passive: true });
  window.addEventListener('pointerdown', onDown, { passive: true });
  window.addEventListener('pointerup', onUp, { passive: true });
  window.addEventListener('pointercancel', onUp, { passive: true });
  document.documentElement.addEventListener('mouseleave', onLeave);

  // ---------------------------------------------------------------- objects
  interface Mounted {
    name: string;
    obj: WorldObjectLike;
    mount: Group;
    range: [number, number];
    /** Grey (0) to full colour (1): a heading linked to another station dims this one. */
    emph: number;
    /** Presence, 0..1: how far the object has come into the journey (see bindPresence). */
    here: { value: number };
  }
  const mounted: Mounted[] = [];
  /** The object that stands at each station, for the lamp over it. */
  const standing: Partial<Record<SeqName, Mounted>> = {};
  let portalMount: Mounted | undefined;
  let oncallObj: (WorldObjectLike & { sinceLanded?(): number }) | undefined;
  let eventFieldObj: (WorldObjectLike & { setArrival?(portal: Vector3, pipeline: Vector3, path: Rig['path']): void }) | undefined;
  let lastArrivalSig = '';
  let disposed = false;

  function mountObject(name: string, obj: WorldObjectLike) {
    const place = PLACE[name];
    const mount = new Group();
    mount.name = `mount:${name}`;
    mount.add(obj.group);
    if (place) {
      mount.position.copy(SPOT[place.at]);
      if (place.offset) mount.position.add(place.offset);
      mount.rotation.y = place.yaw ?? 0;
      if (name === 'portal') mount.scale.setScalar(portalScale);
    }
    scene.add(mount);
    const here = { value: 1 };
    const entry: Mounted = { name, obj, mount, range: place ? place.range : [-Infinity, Infinity], emph: 1, here };
    mounted.push(entry);
    if (place && SHADOWS.has(name)) standing[place.at] = entry;
    if (name === 'hall') hallMount = entry;
    else if (name !== 'eventField') reflKeep.add(mount);
    if (name === 'portal') portalMount = entry;
    else if (name === 'oncall') oncallObj = obj as WorldObjectLike & { sinceLanded?(): number };
    else if (name === 'eventField') eventFieldObj = obj as WorldObjectLike & { setArrival?(portal: Vector3, pipeline: Vector3, path: Rig['path']): void };
    if (place?.fade) bindPresence(mount, here, fog.color);
    if (PROBE_OF[name]) wearProbe(PROBE_OF[name]);
    if (name === 'portal') (obj as WorldObjectLike & { setGround?(y: number): void }).setGround?.((FLOOR - SPOT.portal.y) / portalScale);
    if (name === 'speedTunnel') document.documentElement.classList.add('has-speed-tunnel');
    markGtaoDirty();
    const ext = obj.group.userData.extent;
    if (typeof ext === 'number' && ext > 0 && ext !== extents[name]) {
      extents[name] = ext;
      buildKeys();
    }
  }

  // ---------------------------------------------------------------- hall probes
  // A station's object mirrors the hall where it stands (the roof strips, the lit aisles, the
  // gantry over it), not one studio for the whole world. When the camera first comes to rest
  // at a station the hall is photographed from the object's place into a small cube, with the
  // bench lamp's own lobes laid over it; the cube is filtered once and worn by that object's
  // materials as their environment. One probe per station, each built once.
  const PROBE_OF: Record<string, SeqName> = { terminal: 'hero', portal: 'portal', instrument: 'pipeline', chains: 'registry', speedTunnel: 'speed', timeline: 'experience', oncall: 'contact' };
  const PROBE_AT: Partial<Record<SeqName, SeqName>> = { recovery: 'pipeline' };
  const probeOn = high && !/[?&]probe=0\b/.test(location.search);
  const probeRT = probeOn ? new WebGLCubeRenderTarget(256, { type: HalfFloatType }) : null;
  const probeCam = probeRT ? new CubeCamera(0.5, 600, probeRT) : null;
  const pmrem = probeOn ? new PMREMGenerator(renderer) : null;
  // The photograph is copied once through a filter before it is blurred into an environment:
  // one bad texel (a division by nothing in some shader, seen from an angle no visitor's camera
  // takes) would otherwise spread through every blur level and black out whatever wears it.
  const cleanRT = probeOn ? new WebGLCubeRenderTarget(256, { type: HalfFloatType }) : null;
  const cleanCam = cleanRT ? new CubeCamera(0.1, 10, cleanRT) : null;
  const cleanMat = new ShaderMaterial({
    uniforms: { tCube: { value: null as Texture | null } },
    side: BackSide,
    depthTest: false,
    depthWrite: false,
    vertexShader: 'varying vec3 vDir;\nvoid main() {\n  vDir = position;\n  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);\n}',
    fragmentShader:
      'uniform samplerCube tCube;\nvarying vec3 vDir;\nfloat ok(float x) { return isnan(x) || isinf(x) ? 0.0 : clamp(x, 0.0, 24.0); }\nvoid main() {\n  vec3 c = textureCube(tCube, normalize(vDir)).rgb;\n  gl_FragColor = vec4(ok(c.r), ok(c.g), ok(c.b), 1.0);\n}',
  });
  const cleanScene = new Scene();
  cleanScene.add(new Mesh(new SphereGeometry(2, 32, 16), cleanMat));
  const probes = new Map<SeqName, Texture>();
  const lobes = createLampLobes();
  scene.add(lobes);
  /** The objects that stand at a station (their roots). */
  const standingAt = (at: SeqName) => {
    const out: Object3D[] = mounted.filter((m) => PROBE_OF[m.name] === at).map((m) => m.obj.group);
    if (instrument && at === 'pipeline') out.push(instrument.group);
    return out;
  };
  function wearProbe(at: SeqName) {
    const tex = probes.get(at);
    if (!tex) return;
    for (const root of standingAt(at)) {
      root.traverse((x) => {
        const mats = (x as Mesh).material;
        for (const m of Array.isArray(mats) ? mats : mats ? [mats] : []) {
          const std = m as MeshStandardMaterial;
          if (std.isMeshStandardMaterial && std.envMap !== tex) std.envMap = tex;
        }
      });
    }
  }
  function buildProbe(at: SeqName) {
    const hall = hallMount;
    if (!probeCam || !probeRT || !pmrem || !hall || probes.has(at)) return;
    // Only the hall, its light and the lamp's lobes are in the picture.
    const hidden: Object3D[] = [];
    for (const child of scene.children) {
      const keep = child === hall.mount || child === backdrop || child === lobes || ((child as { isLight?: boolean }).isLight && child !== handLight && child !== pageLight);
      if (!keep && child.visible) {
        child.visible = false;
        hidden.push(child);
      }
    }
    probeCam.position.copy(SPOT[at]);
    probeCam.position.y = Math.max(SPOT[at].y, FLOOR + 0.4) + 2.2;
    lobes.position.copy(probeCam.position);
    lobes.visible = true;
    const keepTarget = renderer.getRenderTarget();
    const keepShadows = renderer.shadowMap.autoUpdate;
    renderer.shadowMap.autoUpdate = false;
    try {
      // Apply the destination station's hall lamp/pod/carriage state from the probe's own vantage
      // without disturbing live gantry crossing/flash state.
      hall.obj.update({
        ...frameInfo,
        v: seqIndex(at),
        dt: 0,
        camera: probeCam.position,
        probe: true,
      });
      probeCam.update(renderer, scene);
      cleanMat.uniforms.tCube.value = probeRT.texture;
      cleanCam!.update(renderer, cleanScene);
      probes.set(at, pmrem.fromCubemap(cleanRT!.texture).texture);
    } finally {
      lobes.visible = false;
      for (const x of hidden) x.visible = true;
      renderer.shadowMap.autoUpdate = keepShadows;
      renderer.setRenderTarget(keepTarget);
      hall.obj.update({ ...frameInfo, v, dt: 0, probe: 'restore' });
    }
    wearProbe(at);
  }
  /**
   * Build the opening probes (hero + portal) immediately at open so the first frame has exact
   * reflections without blocking boot on all 7 cubemaps. Remaining station probes are built one
   * per idle task (or on demand in probeFor/jump) well before the camera reaches them.
   */
  const PROBE_QUEUE: SeqName[] = ['pipeline', 'registry', 'speed', 'experience', 'contact'];
  const PROBE_VALID = new Set<SeqName>(Object.values(PROBE_OF));
  async function buildOpeningProbesAsync() {
    if (!probeOn || !hallMount) return;
    const initial = new Set<SeqName>(['hero', 'portal']);
    const cur = SEQUENCE[Math.max(0, Math.min(SEQUENCE.length - 1, Math.round(v)))];
    const p = PROBE_AT[cur] ?? cur;
    if (PROBE_VALID.has(p)) initial.add(p);
    for (const at of initial) {
      if (disposed) return;
      buildProbe(at);
      await yieldTask();
    }
  }
  async function warmRemainingProbes() {
    if (!probeOn || !hallMount) return;
    for (const at of PROBE_QUEUE) {
      if (disposed) return;
      if (probes.has(at)) continue;
      await yieldTask();
      if (disposed || probes.has(at)) continue;
      warming++;
      try {
        buildProbe(at);
      } finally {
        warming--;
      }
    }
  }

  /** The probe for wherever journey position x rests, if it is due. */
  function probeFor(x: number) {
    if (!probeOn) return;
    const name = SEQUENCE[Math.max(0, Math.min(SEQUENCE.length - 1, Math.round(x)))];
    buildProbe(PROBE_AT[name] ?? name);
  }

  // ---------------------------------------------------------------- floor reflection
  // The hall's satin floor mirrors what stands on it: each frame the station's objects (not
  // the hall, whose lights the floor already mirrors analytically) are drawn once more from a
  // camera mirrored in the floor, at half resolution, and the floor's shader reads that image
  // through its own blur. First thing to go on a slow machine (adapt()); ?refl=0 turns it off.
  const reflOn = high && !/[?&]refl=0\b/.test(location.search);
  const reflRT = reflOn ? new WebGLRenderTarget(2, 2, { type: HalfFloatType, generateMipmaps: true, minFilter: LinearMipmapLinearFilter, magFilter: LinearFilter }) : null;
  const reflCam = new PerspectiveCamera();
  reflCam.matrixAutoUpdate = true;
  const reflM = new Matrix4();
  const reflBias = new Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
  const reflAim = new Vector3();
  const reflClear = new Color();
  let reflOff = false;
  type HallLike = WorldObjectLike & { setFloorReflection?(t: Texture | null, m: Matrix4 | null, k: number): void };
  const reflHidden: Object3D[] = [];
  const reflKeep = new Set<Object3D>();
  let hallMount: Mounted | undefined;
  function renderReflection() {
    const hall = hallMount;
    const set = (hall?.obj as HallLike | undefined)?.setFloorReflection;
    if (!reflRT || !hall || !set) return;
    if (reflOff || stopK <= 0.01 || camera.position.y <= FLOOR + 0.2) {
      set.call(hall.obj, null, null, 0);
      return;
    }
    // The camera's mirror image in the floor: its place, what it looks at and its up, reflected.
    camera.updateMatrixWorld();
    reflCam.position.set(camera.position.x, 2 * FLOOR - camera.position.y, camera.position.z);
    reflAim.set(0, 0, -1).applyQuaternion(camera.quaternion).add(camera.position);
    reflAim.y = 2 * FLOOR - reflAim.y;
    reflCam.up.set(0, 1, 0).applyQuaternion(camera.quaternion);
    reflCam.up.y = -reflCam.up.y;
    reflCam.lookAt(reflAim);
    reflCam.updateMatrixWorld();
    reflCam.projectionMatrix.copy(camera.projectionMatrix);
    reflCam.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    reflM.multiplyMatrices(reflBias, reflCam.projectionMatrix).multiply(reflCam.matrixWorldInverse);
    // Only what stands on the floor is in the picture (not the hall, not the air's sprites).
    reflHidden.length = 0;
    for (const child of scene.children) {
      const keep = (child as { isLight?: boolean }).isLight || child === instrument?.group || reflKeep.has(child);
      if (!keep && child.visible) {
        child.visible = false;
        reflHidden.push(child);
      }
    }
    const keepTarget = renderer.getRenderTarget();
    const keepShadows = renderer.shadowMap.autoUpdate;
    const keepAlpha = renderer.getClearAlpha();
    renderer.getClearColor(reflClear);
    renderer.shadowMap.autoUpdate = false;
    renderer.setRenderTarget(reflRT);
    renderer.setClearColor(0x000000, 0);
    renderer.clear();
    renderer.render(scene, reflCam);
    renderer.setClearColor(reflClear, keepAlpha);
    renderer.setRenderTarget(keepTarget);
    renderer.shadowMap.autoUpdate = keepShadows;
    for (const x of reflHidden) x.visible = true;
    set.call(hall.obj, reflRT.texture, reflM, stopK);
  }

  /** A loaded file's size from the browser's own resource timing ("212 kB"), if it knows. */
  const sizeOf = (part: string) => {
    const e = (performance.getEntriesByType('resource') as PerformanceResourceTiming[]).find((r) => r.name.includes(part));
    const bytes = e ? e.encodedBodySize || e.transferSize : 0;
    return bytes ? `${Math.max(1, Math.round(bytes / 1000))} kB` : undefined;
  };
  /** Modules that load a Blender model, and the model's name: their boot line names the file. */
  const MODELS: Record<string, string> = { hall: 'hall', terminal: 'terminal', oncall: 'oncall', chains: 'chains', speedTunnel: 'speed', timeline: 'timeline' };

  // The opening: the canvas stays dark until the hero's objects stand in it, then fades in
  // and the console powers on. A failed or slow object never holds the page back.
  let opened = false;
  let openedAt = -1;
  let warming = 0;
  const waiting = new Set(OPENING);
  let ensureObjectsFor = (_posV: number) => {};
  let onOpenedResolve: (() => void) | null = null;
  const openedPromise = new Promise<void>((r) => {
    onOpenedResolve = r;
  });
  function open() {
    if (opened || disposed) return;
    opened = true;
    openedAt = clock;
    // Fallback if open() fired from the safety timeout before probes were built.
    if (probeOn && hallMount && !probes.has('hero')) buildProbe('hero');
    renderFrame(0);
    bench();
    markConsole();
    o.onFirstFrame();
    publishBoot({ label: 'world', status: 'ok' });
    onOpenedResolve?.();
    wake();
  }
  // The entrance belongs to the moment the entry screen leaves (src/entry.ts), not to the
  // moment loading ended behind it: the console warms up, the hall's light comes up and the
  // camera pulls back from the console, all in view. A page that loads scrolled skips it.
  let enteredAt = -1;
  const ENTRANCE = 2.8;
  const onEntered = () => {
    if (enteredAt >= 0) return;
    enteredAt = clock;
    openedAt = clock - 0.5; // the console starts warming at once
    wake();
  };
  if (document.documentElement.classList.contains('entered')) enteredAt = -2;
  else window.addEventListener('workbench:entered', onEntered, { once: true });
  /** Where the console's screen is on the page (CSS px), for the entry screen's switch-off. */
  function markConsole() {
    if (window.scrollY > 4) return;
    tmp.copy(SPOT.hero);
    tmp.y += CONSOLE.mid;
    tmp.project(camera);
    document.documentElement.style.setProperty('--console-x', `${(((tmp.x + 1) / 2) * 100).toFixed(2)}%`);
    document.documentElement.style.setProperty('--console-y', `${(((1 - tmp.y) / 2) * 100).toFixed(2)}%`);
  }
  const openTimer = window.setTimeout(open, 9000);

  // The console's screen shows what the shell prints (lines that arrive before it is built wait).
  interface TerminalLike {
    print(text: string, tone?: string): void;
    setInput(text: string): void;
    clear(): void;
    setPower(p: number): void;
  }
  let terminal: (WorldObjectLike & TerminalLike) | null = null;
  let termPower = -1;
  let termQuietSince = 0;
  const backlog: TermDetail[] = [];
  function feed(d: TermDetail) {
    if (!terminal) return;
    // Someone is using the shell: the console stops demonstrating itself at once.
    if (demoAt >= 0) {
      demoAt = -1;
      terminal.setInput('');
    }
    // Typing is a person at the shell (boot lines are not): leave them the console for a while.
    if (d.kind === 'input' && d.text) demoNext = clock + 45;
    if (d.kind === 'line') terminal.print(d.text, d.tone);
    else if (d.kind === 'input') terminal.setInput(d.text);
    else terminal.clear();
    termQuietSince = clock;
    wake();
  }

  /**
   * Left alone on the hero, the console shows what it is for: it types a few of the shell's
   * own commands and prints what they print (the stations, as `ls` lists them), then says how
   * to take over. Each step is [seconds from the start, what happens].
   */
  const DEMO: [number, 'type' | 'line' | 'clear', string, string?][] = [
    [0, 'type', 'whoami'],
    [1.1, 'line', 'Madhur Mongia', 'text'],
    [1.1, 'line', 'senior software engineer', 'dim'],
    [2.4, 'type', 'ls'],
    [3.1, 'line', 'pepsico/   kleros/   ringover/', 'live'],
    [3.1, 'line', 'experience/   about/   contact/', 'live'],
    [4.6, 'type', 'cut'],
    [5.5, 'line', 'cuts the loyalty service: watch', 'dim'],
    [5.5, 'line', 'the outbox hold and drain.', 'dim'],
    [7.2, 'type', ''],
    [7.2, 'line', 'press / to take this console', 'live'],
  ];
  const TYPING = 11; // characters a second
  let demoAt = -1; // clock time the demonstration started, or -1
  let demoStep = 0;
  let demoNext = 0; // clock time of the next demonstration
  let demoTyped = '';
  let demoRan = false;
  function runDemo() {
    if (!terminal) return;
    const t = clock - demoAt;
    // Type the current command, a character at a time; when its output is due it is entered
    // (echoed as a line, the prompt emptied), as at a real terminal.
    let typing = '';
    for (let i = 0; i < DEMO.length; i++) {
      const [at, kind, text] = DEMO[i];
      if (t < at) break;
      typing = kind === 'type' ? text.slice(0, Math.max(0, Math.floor((t - at) * TYPING) + 1)) : '';
    }
    while (demoStep < DEMO.length && t >= DEMO[demoStep][0]) {
      const [, kind, text, tone] = DEMO[demoStep++];
      if (kind !== 'line') continue;
      const entered = DEMO[demoStep - 2];
      if (entered && entered[1] === 'type' && entered[2]) terminal.print(`~$ ${entered[2]}`, 'dim');
      terminal.print(text, tone);
    }
    if (typing !== demoTyped) {
      demoTyped = typing;
      terminal.setInput(typing);
    }
    if (demoStep >= DEMO.length) {
      demoAt = -1;
      demoNext = clock + 38;
      termQuietSince = clock;
    }
  }
  const onTerm = (e: Event) => {
    const d = (e as CustomEvent<TermDetail>).detail;
    if (!d) return;
    if (terminal) return feed(d);
    backlog.push(d);
    if (backlog.length > 48) backlog.shift();
  };
  window.addEventListener(TERM_EVENT, onTerm);

  async function loadObjects() {
    let mod: Record<string, unknown>;
    try {
      mod = (await import('./objects/index')) as unknown as Record<string, unknown>;
    } catch (err) {
      if (disposed) return;
      console.warn('World objects unavailable.', err);
      publishBoot({ label: 'objects', status: 'fail' });
      open();
      return;
    }
    if (disposed) return;
    const entries = normalizeRegistry(mod);
    const entryMap = new Map(entries);
    const started = new Set<string>();
    const settled = new Set<string>();
    let openingFinishing = false;

    const wantAt = (posV: number) => {
      const set = new Set<string>(['hall', 'eventField']);
      for (const [name] of entries) {
        const range = PLACE[name]?.range;
        if (range && posV >= range[0] && posV <= range[1]) set.add(name);
      }
      return set;
    };

    const maybeFinishOpening = () => {
      if (opened || openingFinishing || disposed || waiting.size > 0) return;
      openingFinishing = true;
      void buildOpeningProbesAsync().then(() => {
        if (!disposed) open();
      });
    };

    const buildOpts = () => ({
      quality: o.quality,
      // The calm version has no travel, but it is not a still: modules run as at rest.
      reduced: false,
      seed: 2026,
      recoveryZ: SPOT.recovery.z,
      path: rig.path,
      stations: Object.fromEntries(SEQUENCE.map((n) => [n, SPOT[n].clone()])),
    });

    const finalizeObject = async (name: string, obj: WorldObjectLike, label: string, began: number, waitLate: boolean) => {
      if (disposed) {
        obj.dispose();
        return null;
      }
      if (high && SHADOWS.has(name)) {
        // Solid, lit parts only: glass, glows and shader-drawn parts neither cast nor take.
        obj.group.traverse((x) => {
          const m = x as Mesh;
          const mat = m.material as Material & { isMeshStandardMaterial?: boolean };
          if (!m.isMesh || Array.isArray(mat) || !mat.isMeshStandardMaterial || mat.transparent || !mat.depthWrite) return;
          m.castShadow = !m.userData.noShadow && (name !== 'chains' || chainsCast);
          m.receiveShadow = true;
          if (name === 'chains') chainCasters.push(m);
        });
      }
      if (!high) {
        // No finish pass on this tier: the materials dither themselves, or the dark petrol
        // gradients band on a phone's screen.
        obj.group.traverse((x) => {
          const mats = (x as Mesh).material;
          for (const m of Array.isArray(mats) ? mats : mats ? [mats] : []) m.dithering = true;
        });
      }
      mountObject(name, obj);
      const entry = mounted[mounted.length - 1];
      if (name === 'hall') {
        placeGantries();
        // The floor takes the shadows of what stands on it.
        const floor = obj.group.getObjectByName('hall-floor');
        if (floor && high) floor.receiveShadow = true;
      }
      if (name === 'terminal') {
        terminal = obj as WorldObjectLike & TerminalLike;
        for (const d of backlog.splice(0)) feed(d);
      }
      if (waitLate) {
        const late = (obj as { ready?: Promise<void> }).ready;
        if (late) await Promise.race([late, new Promise((r) => setTimeout(r, 1500))]);
      }
      if (disposed) return null;
      publishBoot({ label, status: 'ok', detail: (MODELS[name] && sizeOf(`models/${MODELS[name]}.`)) || `${Math.round(performance.now() - began)} ms` });
      return entry;
    };

    // Shared GPU preparation queue so texture uploads & precompiles never interleave across objects.
    let prepQueue: Promise<void> = Promise.resolve();
    const prepareEntry = (
      name: string,
      obj: WorldObjectLike,
      label: string,
      began: number,
      waitLate: boolean,
      isOpening: boolean,
    ) => {
      prepQueue = prepQueue.then(async () => {
        if (disposed) {
          obj.dispose();
          return;
        }
        if (!isOpening) warming++;
        try {
          const entry = await finalizeObject(name, obj, label, began, waitLate);
          if (entry && !disposed) {
            entry.mount.visible = v >= entry.range[0] && v <= entry.range[1];
            releaseStaticGeometry(entry.mount);
            await initObjectTextures(entry.mount);
            if (!disposed) {
              await yieldTask();
              if (!disposed) await precompile(entry.mount);
            }
          }
        } catch (err) {
          if (!disposed) {
            console.warn(`World object "${name}" failed to prepare.`, err);
            publishBoot({ label, status: 'fail' });
          }
        } finally {
          if (!isOpening) warming--;
        }
        if (!disposed) {
          wake();
          await yieldTask();
        }
      });
      return prepQueue;
    };

    const launch = (name: string, factory: Factory, waitLate: boolean, isOpening: boolean): Promise<void> => {
      if (started.has(name) || disposed) return Promise.resolve();
      started.add(name);
      const label = MODELS[name] ? `models/${MODELS[name]}.glb` : `objects/${name}`;
      const began = performance.now();
      publishBoot({ label, status: 'start' });
      return Promise.resolve()
        .then(() => factory(buildOpts()))
        .then(
          (obj) => {
            if (disposed) {
              obj?.dispose();
              return;
            }
            if (!obj || !obj.group) {
              console.warn(`World object "${name}" failed to build.`, 'no object');
              publishBoot({ label, status: 'fail' });
              return;
            }
            return prepareEntry(name, obj, label, began, waitLate, isOpening);
          },
          (err) => {
            if (disposed) return;
            console.warn(`World object "${name}" failed to build.`, err);
            publishBoot({ label, status: 'fail' });
          },
        )
        .finally(() => {
          settled.add(name);
          waiting.delete(name);
          maybeFinishOpening();
        });
    };

    // Dynamically prioritize & gate on whatever station is currently targeted if the reader
    // navigates during boot before the initial station finishes loading.
    let lastEnsuredV = NaN;
    ensureObjectsFor = (posV: number) => {
      if (disposed || Math.abs(posV - lastEnsuredV) < 0.05) return;
      lastEnsuredV = posV;
      const want = wantAt(posV);
      for (const name of want) {
        const factory = entryMap.get(name);
        if (factory && !started.has(name)) void launch(name, factory, !opened, !opened);
      }
      if (!opened) {
        waiting.clear();
        for (const name of want) {
          if (!settled.has(name) && entryMap.has(name)) waiting.add(name);
        }
        maybeFinishOpening();
      }
    };

    // Phase 2 runs as soon as the opening frame is live (whether from Phase 1 completing or from
    // the safety timer), launching every remaining asset not yet started.
    let laterStarted = false;
    const startLater = () => {
      if (laterStarted || disposed) return;
      laterStarted = true;
      const currentStation = SEQUENCE[Math.max(0, Math.min(SEQUENCE.length - 1, Math.round(v)))];
      const remaining = entries
        .filter(([name]) => !started.has(name))
        .sort(([a], [b]) => {
          const aHit = PLACE[a]?.at === currentStation ? 0 : 1;
          const bHit = PLACE[b]?.at === currentStation ? 0 : 1;
          return aHit - bHit;
        });
      const laterTasks = remaining.map(([name, factory]) => launch(name, factory, false, false));
      void Promise.all(laterTasks).then(() => {
        if (!disposed) void warmRemainingProbes();
      });
    };
    void openedPromise.then(startLater);

    // Phase 1: Fetch all objects visible at the initial journey position concurrently.
    ensureObjectsFor(v);
  }

  // ---------------------------------------------------------------- instrument
  let sim: SimDetail = null;
  let simShown: SimDetail | undefined;
  let hot: LayerName | null = null;
  let loadArc = 0;
  let loadDoneAt = -1;

  async function loadInstrument() {
    publishBoot({ label: 'models/instrument.glb', status: 'start' });
    try {
      const inst = await createInstrument({
        url: o.modelUrl,
        callouts: o.callouts,
        lowPower: !high,
        shadows: high,
        posterExplode: 0,
        onProgress: (p) => {
          loadArc = p * 0.9;
          o.onProgress?.(p * 0.9);
        },
      });
      if (disposed) return inst.dispose();
      instrument = inst;
      wearProbe('pipeline');
      inst.group.scale.setScalar(S);
      // Bead halos are sized in world units by their shader, so they scale with the instrument here.
      const halos = inst.group.getObjectByName('event-halos') as Points | undefined;
      if (halos) (halos.material as unknown as { size: number }).size *= S;
      scene.add(inst.group);
      markGtaoDirty();
      inst.setHot(hot);
      placeInstrument(v);
      inst.update({ dt: 0, reduced: false, pointerX: 0, beadScale: 1 });
      releaseStaticGeometry(inst.group);
      // Wait until the opening frame is live before compiling the pipeline instrument so boot opens fast.
      await openedPromise;
      if (disposed) return;
      warming++;
      try {
        await initObjectTextures(inst.group);
        if (!disposed) await precompile(inst.group);
      } finally {
        warming--;
      }
      if (disposed) return;
      o.onProgress?.(1);
      loadArc = 1;
      loadDoneAt = clock;
      publishBoot({ label: 'models/instrument.glb', status: 'ok', detail: sizeOf('models/instrument.') });
      renderFrame(0);
      o.onInstrument();
      inst.start(false);
      wake();
    } catch (err) {
      if (!disposed) {
        publishBoot({ label: 'models/instrument.glb', status: 'fail' });
        document.documentElement.classList.remove('has-speed-tunnel');
        o.onFail(err);
      }
    }
  }

  /** The instrument stands at the pipeline and turns a little between its two chapters. */
  function placeInstrument(at: number) {
    if (!instrument) return;
    const g = instrument.group;
    g.position.copy(SPOT.pipeline);
    g.rotation.y = lerp(YAW_PIPE, YAW_CLOSE, smooth01(at - IDX_PIPELINE));
  }

  // ---------------------------------------------------------------- loop
  let raf = 0;
  const requestFrame = o.requestFrame ?? ((cb: FrameRequestCallback) => requestAnimationFrame(cb));
  const cancelFrame = o.cancelFrame ?? ((id: number) => cancelAnimationFrame(id));
  let last = 0;
  let clock = 0;
  let v = 0;
  let vShown = -1;
  let frames = 0;
  let slow = 0;
  let fade = 1; // reduced motion: canvas opacity during a cut
  let fadeDir = 0;
  /** The calm version's change of stop: 0..1 while the new stop develops over the old picture, -1 otherwise. */
  let develop = -1;
  let devRT: WebGLRenderTarget | null = null;
  const devSize = new Vector2();
  let cutTo = -1;
  const pose = mkPose();
  const look = new Vector3();
  const right = new Vector3();
  const up = new Vector3();
  const tmp = new Vector3();
  const stationsVis: Record<string, number> = {};
  const frameInfo: Frame = {
    t: 0,
    dt: 0,
    scroll: 0,
    station: 'hero',
    local: 0,
    stations: stationsVis,
    pointer,
    reduced: false,
    quality: o.quality,
    velocity: 0,
    v: 0,
    leg: 0,
    p: 0,
    camera: camera.position,
  };
  const tanA = new Vector3();
  const tanB = new Vector3();
  let bank = 0;
  // Reading a station is not a still: the camera keeps circling its subject, and closing in a
  // little, for as long as the page moves inside that station's dwell.
  let dwellI = 0;
  let dwellD = 0;
  let orbitAng = 0;
  let orbitPush = 0;
  let idleFor = 0;
  let idleAmp = 0;
  let idlePhase = 0;
  /** Sets dwellI (the nearest stop) and dwellD: -1 arriving .. 0 at rest .. +1 about to leave. */
  function dwellAt(sy: number, jv = journey(sy, rests, wins)) {
    const i = Math.max(0, Math.min(rests.length - 1, Math.round(jv)));
    dwellI = i;
    if (i === IDX_PORTAL) {
      dwellD = 0;
      return;
    }
    // The stop's reading range: from where the flight in ends to where the flight out starts
    // (the flight rooms' windows), or 30% of the way to its neighbours where there is no room.
    const rest = rests[i];
    const d = sy - rest;
    if (d >= 0) {
      const out = wins[i]?.[0] ?? rest + (i + 1 < rests.length ? (rests[i + 1] - rest) * 0.3 : vh);
      dwellD = Math.min(1, d / Math.max(1, out - rest));
    } else {
      const into = wins[i - 1]?.[1] ?? rest - (i > 0 ? (rest - rests[i - 1]) * 0.3 : vh);
      dwellD = Math.max(-1, d / Math.max(1, rest - into));
    }
  }
  let statFrames = 0;
  let statTime = 0;
  let fps = 0;
  let velocity = 0;
  let lastScroll = window.scrollY;
  let speedSeconds = 1200;
  const onSpeed = (event: Event) => {
    const seconds = (event as CustomEvent<{ seconds?: number }>).detail?.seconds;
    if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return;
    speedSeconds = Math.max(0, seconds);
    wake();
  };
  window.addEventListener('workbench:speed', onSpeed);

  /** The station a reduced-motion frame rests on: the nearest real one (never the gate). */
  const restOn = (x: number) => {
    let i = Math.round(x);
    if (i === seqIndex('portal')) i = x < 1 ? 0 : 2;
    return Math.max(0, Math.min(SEQUENCE.length - 1, i));
  };

  let disposedLoop = false;
  function wake() {
    if (!raf && !disposed && !disposedLoop && !document.hidden) {
      last = performance.now();
      raf = requestFrame(frame);
    }
  }

  let lightKey = '';
  function renderFrame(dt: number, draw = true, syNow = window.scrollY, targetNow?: number, postDest: WebGLRenderTarget | null = null) {
    const reduced = o.reduced();
    // Camera on the path, with a little parallax from the cursor.
    rig.pose(v, pose);
    camera.position.copy(pose.pos);
    look.copy(pose.look);
    let exposure = 1;
    // The entrance: the camera starts close on the console and pulls back as the lights come up.
    // While the entry screen is still up the world already stands in the entrance's first pose
    // (close, dark), so the screen's switch-off uncovers the beginning of the move and not a
    // flash of the finished picture.
    const waitingIn = enteredAt === -1;
    if ((waitingIn || enteredAt >= 0) && !reduced) {
      const t = waitingIn ? 0 : (clock - enteredAt) / ENTRANCE;
      if (t < 1 && v < 0.3) {
        const k = Math.pow(1 - Math.max(0, t), 3) * (1 - smooth01(v / 0.3));
        tmp.subVectors(look, camera.position);
        camera.position.addScaledVector(tmp, 0.2 * k);
        camera.position.y -= 1.2 * k;
        exposure = lerp(1, 0.15, Math.pow(1 - Math.max(0, t), 2));
      }
    }
    // The dwell: swing round the subject and push in as the reader scrolls through a station.
    // It fades out as the flight to the next one begins, so the path stays one curve.
    dwellAt(syNow, targetNow);
    const hold = 1 - smooth01(Math.abs(v - dwellI) / 0.35);
    // Left alone for a moment, the camera keeps circling slowly inside the same range.
    const range = ORBIT[SEQUENCE[dwellI]] ?? 0.13;
    // Its phase is kept when the reader scrolls and only its reach fades: dropped at once, the
    // first wheel tick after a pause swung the whole scene back, unrelated to the scroll.
    idleFor = Math.abs(velocity) > 0.02 || dragFrom !== null ? 0 : idleFor + dt;
    idleAmp = approach(idleAmp, idleFor > 1.2 ? 1 : 0, idleFor > 1.2 ? 0.8 : 1.5, dt);
    idlePhase += dt * 0.22 * idleAmp;
    const idle = Math.sin(idlePhase) * range * 0.6 * idleAmp;
    const wantAng = reduced ? 0 : Math.max(-range, Math.min(range, dwellD * range + idle)) * hold;
    const wantPush = reduced ? 0 : dwellD * 0.1 * hold;
    orbitAng = dt > 0 ? approach(orbitAng, wantAng, SMOOTH, dt) : wantAng;
    orbitPush = dt > 0 ? approach(orbitPush, wantPush, SMOOTH, dt) : wantPush;
    // A drag adds its own swing on top, and springs back when released.
    drag = reduced ? 0 : dt > 0 ? approach(drag, dragTarget, dragFrom === null ? 3.2 : 14, dt) : dragTarget;
    const swing = orbitAng + drag;
    if (Math.abs(swing) > 1e-5 || Math.abs(orbitPush) > 1e-5) {
      tmp.subVectors(camera.position, look);
      const c = Math.cos(swing) * (1 - orbitPush);
      const sn = Math.sin(swing) * (1 - orbitPush);
      camera.position.set(look.x + tmp.x * c + tmp.z * sn, look.y + tmp.y * (1 - orbitPush), look.z - tmp.x * sn + tmp.z * c);
    }
    if (!reduced) {
      tmp.subVectors(look, camera.position).normalize();
      right.crossVectors(tmp, camera.up).normalize();
      up.crossVectors(right, tmp).normalize();
      // The cursor moves the camera enough to be felt: near things slide against far ones.
      camera.position.addScaledVector(right, pointer.x * 1.7).addScaledVector(up, -pointer.y * 0.95);
      look.addScaledVector(right, -pointer.x * 0.35).addScaledVector(up, pointer.y * 0.2);
      // Never a frozen frame: the camera drifts a hand's width on a slow figure, so near and
      // far things keep sliding against each other even while the reader is still.
      camera.position.addScaledVector(right, Math.sin(clock * 0.29) * 0.22).addScaledVector(up, Math.sin(clock * 0.21 + 1.3) * 0.13);
    }
    // The hand's lamp: between the camera and its subject, moved by the cursor (a mouse only).
    if (!reduced && !coarse) {
      tmp.subVectors(camera.position, look);
      const far = tmp.length();
      tmp.normalize();
      right.crossVectors(camera.up, tmp).normalize();
      up.crossVectors(tmp, right).normalize();
      handAt.copy(look).addScaledVector(tmp, Math.min(7, far * 0.35)).addScaledVector(right, pointer.x * 6.5).addScaledVector(up, -pointer.y * 4 + 1.5);
      if (dt > 0) handLight.position.lerp(handAt, 1 - Math.exp(-dt * 9));
      else handLight.position.copy(handAt);
      handLight.intensity = 34;
    } else handLight.intensity = 0;
    // The page (contact): when the last flap lands the frame takes the hit.
    const hit = v > 8.4 ? (oncallObj?.sinceLanded?.() ?? -1) : -1;
    if (hit >= 0 && hit < 1.2 && !reduced) {
      // Small: an impact reads from its first 80 ms, and the page does not shake with the
      // picture, so a large one shows the seam between them.
      const k = Math.exp(-hit * 9) * 0.12;
      camera.position.x += Math.sin(hit * 283) * k;
      camera.position.y += Math.sin(hit * 317) * k;
    }
    pageLight.intensity = hit >= 0 ? 70 + 700 * Math.exp(-hit * 4) : 0;
    // The page answers in the same instant (src/motion.ts): the hour in the question turns red.
    if (hit >= 0 !== pagedShown) {
      pagedShown = hit >= 0;
      window.dispatchEvent(new CustomEvent('workbench:paged', { detail: { on: pagedShown } }));
    }
    camera.lookAt(look);
    // Flights bank into the path's turns, like anything that flies; stations rest level.
    let roll = 0;
    if (!reduced) {
      const w = smooth01((Math.abs(v - Math.round(v)) - 0.1) / 0.25);
      if (w > 0) {
        rig.tangent(v - 0.06, tanA);
        rig.tangent(v + 0.06, tanB);
        const turn = Math.atan2(tanA.z * tanB.x - tanA.x * tanB.z, tanA.x * tanB.x + tanA.z * tanB.z);
        roll = Math.max(-0.17, Math.min(0.17, turn * 0.8)) * w * (1 - smooth01((Math.abs(velocity) - 3) / 1.5));
      }
    }
    bank = dt > 0 ? approach(bank, roll, 3.5, dt) : roll;
    // Leaving the speed lane the camera rolls into its turn toward the drum and back level:
    // a function of position, so it is the same move at any scroll speed.
    const lean = reduced || v <= 6.2 || v >= 6.8 ? 0 : 0.3 * Math.sin(Math.PI * (v - 6.2) / 0.6);
    if (Math.abs(bank + lean) > 1e-4) camera.rotateZ(bank + lean);
    camera.updateMatrixWorld();
    // Scroll speed widens the view a little (a rush), and it settles within about a second.
    const kick = Math.min(6, Math.abs(velocity) * 4) * (velocity > 0 ? 1 : 0.5);
    const zoom = Math.tan(Math.atan(pose.zoom) + rad(kick) / 2);
    applyLens(camera, W, H, zoom, pose.ax, pose.ay);
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    fog.density = pose.fog;
    dustMat.uniforms.uFog.value = pose.fog;
    dustMat.uniforms.uTime.value = clock;
    backdrop.position.copy(camera.position);

    // Station visibilities, for objects' crossfades and to bound their work.
    let best = 0;
    for (let i = 0; i < SEQUENCE.length; i++) {
      const vis = 1 - smooth01(Math.abs(v - i) / 1.1);
      stationsVis[SEQUENCE[i]] = vis;
      if (Math.abs(v - i) < Math.abs(v - best)) best = i;
    }
    const sy = syNow;
    frameInfo.t = clock;
    frameInfo.dt = dt;
    frameInfo.scroll = clamp01(sy / maxScroll);
    frameInfo.station = SEQUENCE[best];
    frameInfo.local = clamp01((sy + vh - tops[best]) / (heights[best] + vh));
    // The calm version stands still at each stop (no flight, no orbit, no pointer swing) and
    // is alive there: the objects are told they are at rest, not that they are stopped.
    frameInfo.reduced = false;
    frameInfo.velocity = velocity;
    frameInfo.v = v;
    const leg = Math.max(0, Math.min(SEQUENCE.length - 2, Math.floor(v)));
    const legP = clamp01(v - leg);
    frameInfo.leg = leg;
    frameInfo.p = legP;

    // The key light and its shadow follow the subject on stage: whichever station's object is
    // nearest on the journey (console, instrument, towers, lanes, drum, clock).
    let subjectAt = SHADOW_AT[0];
    for (const at of SHADOW_AT) if (Math.abs(v - at[0]) < Math.abs(v - subjectAt[0])) subjectAt = at;
    const subject = SPOT[subjectAt[1]];
    // The pointer swings the modelling light a little; under a fixed lamp it must not slide the shadows.
    const keySwing = spotOn ? 0.1 : 0.4;
    lights.aim(LAMP.azimuth + pointer.x * keySwing, LAMP.elevation - pointer.y * keySwing * 0.4, subject);
    if (spotOn) {
      // The pendant hangs LAMP_TOP above the floor over the station; the hall's lamps are down
      // from the about station on, and so is this one.
      spot.position.set(subject.x, LAMP_TOP, subject.z);
      spot.target.position.set(subject.x, Math.max(subject.y, FLOOR), subject.z);
      const lampsUp = 1 - 0.8 * smooth01((v - 7.1) / 0.8);
      // The lamp changes station half-way between two of them: it is out when it moves.
      let toSwitch = 9;
      for (let i = 1; i < SHADOW_AT.length; i++) {
        if (SHADOW_AT[i][1] !== SHADOW_AT[i - 1][1]) toSwitch = Math.min(toSwitch, Math.abs(v - (SHADOW_AT[i][0] + SHADOW_AT[i - 1][0]) / 2));
      }
      // It lights what stands under it: nothing, while the object has not come in or has gone.
      const under = standing[subjectAt[1]];
      const there = under ? (under.mount.visible ? under.here.value : 0) : 1;
      // The page relights the lamp over the clock: the hall has been dark since the about
      // station, and 03:00 is what switches it back on.
      const relit = hit >= 0 ? smooth01(hit / 0.6) : 0;
      spot.intensity = 0.55 * KEY_FULL * Math.max(lampsUp, relit) * smooth01(toSwitch / 0.14) * there;
      // Skip shadow map re-renders when the spotlight is dark without toggling castShadow (which recompiles shaders).
      renderer.shadowMap.autoUpdate = spot.intensity > 0.001;
      lights.key.intensity = KEY_FULL * (0.5 + 0.25 * (1 - lampsUp));
    }
    scene.environmentRotation.y = pointer.x * 0.3;
    // The towers come apart and are built in flight by their own shaders, which a shadow pass
    // does not see: they cast only while they stand.
    const towersStand = Math.abs(v - IDX_REGISTRY) < 0.3;
    if (towersStand !== chainsCast) {
      chainsCast = towersStand;
      for (const m of chainCasters) m.castShadow = towersStand;
    }
    // A station's probe is taken as the camera settles there (the hall's lamps are then in the
    // state the visitor sees them in).
    if (probeOn && Math.abs(v - Math.round(v)) < 0.06 && Math.abs(velocity) < 0.5) probeFor(v);
    {
      // Contact shade and the floor's mirror belong to the stops, where the eye inspects; in
      // flight they fade out and their passes are skipped (parts are mid-handover then, and
      // the frames are needed elsewhere).
      // The gate (position 1) is not a stop: the camera crosses its plane at the page's
      // fastest, so its "nearest stop" is the hero before the plane and the pipeline after.
      const stop = Math.round(v) === 1 ? (v < 1 ? 0 : 2) : Math.round(v);
      const away = Math.abs(v - stop);
      const x = clamp01((away - 0.03) / 0.1);
      stopK = 1 - x * x * (3 - 2 * x);
      if (post?.hasAo && !aoOff) {
        post.aoIntensity = 0.85 * stopK;
        post.aoEnabled = stopK > 0.01;
      }
    }

    // The console powers on once the world has opened, and prints the page's own telemetry
    // while nothing else is being written to it.
    if (terminal) {
      const p = reduced ? 1 : opened && enteredAt !== -1 ? clamp01((clock - openedAt - 0.5) / 1.4) : 0;
      if (p !== termPower) {
        termPower = p;
        terminal.setPower(p);
      }
      // On the hero, with nobody at the shell, it demonstrates itself; between runs it prints
      // the page's own telemetry.
      const idle = !reduced && opened && termPower >= 1 && v < 0.6;
      if (demoAt >= 0) {
        if (idle) runDemo();
        else {
          demoAt = -1;
          terminal.setInput('');
        }
      } else if (idle && clock >= demoNext && clock - termQuietSince > 2.5) {
        // The first run clears the boot log: from here the screen is the shell's.
        if (!demoRan) terminal.clear();
        demoRan = true;
        demoAt = clock;
        demoStep = 0;
        demoTyped = '';
      } else if (!reduced && opened && fps > 0 && v < 1.1 && clock - termQuietSince > 9) {
        const d = new Date();
        const two = (x: number) => String(x).padStart(2, '0');
        terminal.print(`${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}  ${fps} fps  ${renderer.info.render.calls} draw calls`, 'dim');
        termQuietSince = clock;
      }
    }

    // The instrument: openness, and the console's model while recovery is on screen.
    if (instrument) {
      placeInstrument(v);
      const near = v > INSTRUMENT_RANGE[0] && v < INSTRUMENT_RANGE[1];
      instrument.group.visible = near;
      if (near) {
        // Taken apart one layer after another on the way in (the bed first), put back together
        // cap first on the way to the recovery console; then one scan rises through it, the
        // handover from anatomy to diagnosis.
        const open = v < 2.1 ? clamp01((v - 1.05) / 0.85) : 1 - clamp01((v - 2.12) / 0.45);
        if (reduced) instrument.setExplode(smooth01(open));
        else instrument.setExplodeStaggered(open);
        const scan = reduced ? -1 : (v - 2.45) / 0.47;
        const base = instrument.group.position.y;
        instrument.setScan(scan > 0 && scan < 1 ? base - 0.3 + scan * (0.21 * S + 0.6) : null);
        instrument.setDrain(reduced ? 0 : clamp01((v - 3.03) / 0.12));
        const want = v > 2.45 && v < 3.6 ? sim : null;
        if (want !== simShown) {
          instrument.setSim(want);
          simShown = want;
        }
        instrument.update({ dt, reduced: false, pointerX: pointer.x, beadScale: coarse || W < 700 ? 1.35 : 1 });
      }
    }

    // The gate lights up as the camera nears it (0 at 30 m, 1 in its plane, and stays lit past it).
    const dz = camera.position.z - SPOT.portal.z;
    let arc = loadArc;
    if (loadDoneAt >= 0) {
      const u = clamp01((clock - loadDoneAt) / 1.2);
      arc = loadArc * (1 - u * u * u * u);
    }
    const approachGate = Math.max(clamp01(1 - Math.max(0, dz) / 30), arc);
    // The lanes carry the console's traffic while recovery is on screen, and stall when it's cut.
    const live = v > 2.45 && v < 3.6 ? sim : null;
    if (!opened) ensureObjectsFor(targetNow ?? v);
    for (const m of mounted) {
      const on = v >= m.range[0] && v <= m.range[1];
      // Parts a module added after it was mounted (a model that arrived late) are bound as
      // the object next comes into range.
      const fadeBy = PLACE[m.name]?.fade;
      if (on && !m.mount.visible && fadeBy) bindPresence(m.mount, m.here, fog.color);
      m.mount.visible = on;
      if (!on) continue;
      // Nothing switches on or off: an object comes out of the room's colour over the first
      // quarter of a position inside its range, and goes back into it over the last.
      if (fadeBy && !reduced) {
        const a = fadeBy[0] ? smooth01((v - m.range[0]) / fadeBy[0]) : 1;
        const b = fadeBy[1] ? smooth01((m.range[1] - v) / fadeBy[1]) : 1;
        m.here.value = a * b;
      } else m.here.value = 1;
      const x = m.obj as WorldObjectLike & {
        setApproach?(a: number): void;
        setActivity?(a: number): void;
        setInterrupted?(on: boolean): void;
        setVelocity?(v: number): void;
        setEmphasis?(e: number): void;
        setElapsed?(seconds: number): void;
        setArrive?(a: number): void;
      };
      // Each station's object turns on its plinth as the camera comes and goes: it shows its
      // other sides during the flight and faces the reader at rest.
      const place = PLACE[m.name];
      const turn = TURN[m.name];
      if (place && turn) {
        const d = Math.max(-1, Math.min(1, v - seqIndex(place.at)));
        m.mount.rotation.y = (place.yaw ?? 0) + (reduced ? 0 : d * turn + Math.sin(clock * 0.21 + turn * 9) * 0.02);
      }
      // (The calm version has no approach: the cascade runs once, as the stop arrives.)
      x.setArrive?.(reduced ? (v > IDX_CONTACT - 0.5 ? 1 : 0) : smooth01((v - (IDX_CONTACT - 0.62)) / 0.5));
      x.setApproach?.(approachGate);
      x.setVelocity?.(velocity);
      x.setElapsed?.(speedSeconds);
      if (x.setEmphasis) {
        // Focus on a heading keeps its own object in colour and greys the others.
        const at = PLACE[m.name]?.at;
        const want = !linkTo || at === linkTo || (!at && m.name !== 'portal') ? 1 : 0.35;
        m.emph = reduced ? want : approach(m.emph, want, 1 / 0.35, dt);
        x.setEmphasis(m.emph);
      }
      if (x.setActivity) x.setActivity(live ? clamp01(live.throughput / 12) : 0.5);
      x.setInterrupted?.(!!live && live.breaker !== 'closed');
      m.obj.update(frameInfo);
    }

    // The middle stations give their left half to the object and dock reading on the right.
    const textRight = 1 - smooth01(Math.min(Math.abs(v - 4), Math.abs(v - 5), Math.abs(v - 6), Math.abs(v - 7)) / 0.55);
    const scrimSide = wide ? lerp(-1, 1, textRight) : -1;
    const scrimW = wide ? 0.62 : 1.6;
    // About is read over the long view down the hall, so the falloff eases there.
    // At the contact stop it lifts altogether: the clock is the last object and stands in full light.
    const scrimK =
      (wide ? (v < 0.5 ? 0.68 : 0.7) : 0.34) *
      (1 - 0.55 * (1 - smooth01(Math.abs(v - IDX_ABOUT) / 0.6))) *
      smooth01((IDX_CONTACT - v) / 0.5);
    if (!finish) {
      scrimMat.uniforms.uSide.value = scrimSide;
      scrimMat.uniforms.uScrimW.value = scrimW;
      scrimMat.uniforms.uScrim.value = scrimK;
    }

    // The gate's flare while the camera crosses its plane.
    if (finish) {
      const inRing = Math.hypot(camera.position.x - SPOT.portal.x, camera.position.y - SPOT.portal.y) < 2.6 * portalScale;
      finish.uniforms.uFlash.value = reduced || !inRing ? 0 : Math.exp(-(dz * dz) / (2.2 * 2.2));
      finish.uniforms.uTime.value = clock;
      finish.uniforms.uLeg.value = leg;
      finish.uniforms.uP.value = legP;
      // Through the gate: its rim crosses the lens as a band of thick glass. The rim's place
      // and radius are the real projection, so it grows past the corners as the camera closes.
      let ringK = 0;
      if (!reduced && dz > 0.5 && dz < 26 && v < 1.2) {
        tmp.copy(SPOT.portal).project(camera);
        const cx = (tmp.x + 1) / 2;
        const cy = (tmp.y + 1) / 2;
        right.setFromMatrixColumn(camera.matrixWorld, 0);
        tmp.copy(SPOT.portal).addScaledVector(right, 2.58 * portalScale).project(camera);
        finish.uniforms.uRing.value.set(cx, cy, Math.hypot(((tmp.x + 1) / 2 - cx) * (W / H), (tmp.y + 1) / 2 - cy));
        ringK = smooth01((26 - dz) / 12);
      }
      finish.uniforms.uRingK.value = ringK;
      // The run down the speed lane smears its lights sideways; the turn into the timeline
      // cuts the frame into rows that slide apart and re-align.
      finish.uniforms.uStreak.value = reduced || leg !== 5 ? 0 : 0.6 * Math.sin(Math.PI * clamp01((legP - 0.4) / 0.5));
      finish.uniforms.uShear.value = reduced || leg !== 6 ? 0 : 0.13 * Math.sin(Math.PI * legP);
      // Lights down on the way to the about station: the eye adapts (exposure, a heavier
      // vignette, more grain) and stays that way until the page relights the hall.
      const dusk = reduced ? 0 : leg === 7 ? Math.sin(Math.PI * legP) : 0;
      finish.uniforms.uVig.value = 0.42 + 0.28 * dusk;
      finish.uniforms.uGrain.value = reduced ? 0.014 : 0.022 + 0.02 * dusk;
      // The page's ring: opens from the clock when the last flap lands.
      if (hit >= 0 && hit < 1.5 && !reduced) {
        tmp.copy(SPOT.contact);
        tmp.y += 1.8;
        tmp.project(camera);
        finish.uniforms.uPulse.value.set((tmp.x + 1) / 2, (tmp.y + 1) / 2, hit * 1.4, 0.3 * Math.exp(-hit * 5));
      } else finish.uniforms.uPulse.value.w = 0;
      // The streak belongs to the flight, not to how hard the wheel was spun: each leg has its
      // own strength, strongest mid-flight; speed only adds to it.
      finish.uniforms.uWarp.value = reduced
        ? 0
        : Math.min(1.3, WARP[leg] * Math.sin(Math.PI * legP) + 0.75 * smooth01((Math.abs(velocity) - 0.3) / 2.2) + finish.uniforms.uFlash.value * 0.7);
      if (post) {
        const gate = 1 - smooth01(Math.abs(v - IDX_PORTAL) / 0.8);
        const experience = 1 - smooth01(Math.abs(v - IDX_EXPERIENCE) / 0.7);
        post.bloomStrength = 0.55 - Math.max(0.15 * gate, 0.15 * experience);
      }
      finish.uniforms.uSide.value = scrimSide;
      finish.uniforms.uScrimW.value = scrimW;
      finish.uniforms.uScrim.value = scrimK;
    }

    // Light for the last stretch: down on the way to about (as low as 0.55 mid-flight), dim
    // through the long look down the hall, and back up when the page lands.
    if (!reduced && v > 7) {
      const down = v < 7.45 ? lerp(1, 0.55, (v - 7) / 0.45) : v < 8 ? lerp(0.55, 0.88, (v - 7.45) / 0.55) : 0.88;
      exposure *= hit >= 0 ? lerp(down, 1, clamp01(hit / 0.6)) : down;
    }
    if (renderer.toneMappingExposure !== exposure) renderer.toneMappingExposure = exposure;

    updateLink(dt, reduced);
    if (!draw) return;
    renderer.info.reset();
    renderReflection();
    if (post) post.render(postDest);
    else renderer.render(scene, camera);

    if (instrument) {
      const a = labels && instrument.group.visible ? smooth01((v - 1.8) / 0.12) * (1 - smooth01((v - 2.1) / 0.12)) : 0;
      instrument.callouts(camera, W, H, a);
    }
    if (o.onLight && v < 0.6) {
      tmp.subVectors(lights.key.position, lights.key.target.position).normalize().transformDirection(camera.matrixWorldInverse);
      const key = `${(-tmp.x).toFixed(2)},${tmp.y.toFixed(2)}`;
      if (key !== lightKey) {
        lightKey = key;
        o.onLight(-tmp.x, tmp.y);
      }
    }
    vShown = v;
  }

  /** The connector grows from the heading to its object in 0.4 s and fades out in 0.25 s. */
  function updateLink(dt: number, reduced: boolean) {
    const want = linkTo ? 1 : 0;
    linkAlpha = reduced ? want : approach(linkAlpha, want, linkTo ? 12 : 16, dt);
    if (linkTo) linkGrow = reduced ? 1 : Math.min(1, linkGrow + dt / 0.4);
    link.visible = linkAlpha > 0.01;
    if (!link.visible) {
      linkGrow = 0;
      return;
    }
    const name = linkTo ?? lastLink;
    if (!name) return;
    // From the page point, unprojected a few metres in front of the camera...
    const x = ((linkFrom.x - window.scrollX) / W) * 2 - 1;
    const y = -((linkFrom.y - window.scrollY) / H) * 2 + 1;
    linkA.set(x, y, 0.5).unproject(camera).sub(camera.position).normalize().multiplyScalar(6).add(camera.position);
    // ...to the object's anchor.
    if ((name === 'pipeline' || name === 'recovery') && instrument) {
      linkB.copy(instrument.group.position);
      linkB.y += instrument.top() * S * 0.62;
    } else linkB.copy(SPOT[name as SeqName] ?? SPOT.hero);
    const g = 1 - Math.pow(1 - linkGrow, 3);
    linkB.lerp(linkA, 1 - g);
    const pos = linkGeo.getAttribute('position') as BufferAttribute;
    pos.setXYZ(0, linkA.x, linkA.y, linkA.z);
    pos.setXYZ(1, linkB.x, linkB.y, linkB.z);
    pos.needsUpdate = true;
    linkMat.opacity = 0.7 * linkAlpha;
  }

  let pagedShown = false;
  const chainCasters: Mesh[] = [];
  let chainsCast = true;
  let landing = 0;
  let landWait = 0.34;
  /** The timed landing after a cut: from, to, and the clock time it starts moving (-1: none). */
  let landFrom = 0;
  let landTo = 0;
  let landAt = -1;
  const onCut = (e: Event) => {
    const d = (e as CustomEvent<{ dir: number; wait?: number }>).detail;
    landing = d?.dir ?? 1;
    landWait = d?.wait ?? 0.34;
    lastScroll = window.scrollY;
    wake();
  };
  window.addEventListener('workbench:cut', onCut);

  /**
   * The picture on screen, kept for the calm version's develop: the current stop is drawn once
   * more, and since the composer's write buffer is then what the finish pass read, the pass
   * is run again from it into a target of our own.
   */
  function keepPicture() {
    if (!finish || !postOn) return;
    if (!devRT) {
      renderer.getDrawingBufferSize(devSize);
      devRT = new WebGLRenderTarget(devSize.x, devSize.y, { depthBuffer: false });
    }
    finish.uniforms.tPrev.value = null; // never read the target being written
    finish.uniforms.uDevelop.value = 1;
    renderFrame(0, true, window.scrollY, undefined, devRT);
    finish.uniforms.tPrev.value = devRT.texture;
  }

  function frame(now: number) {
    raf = 0;
    if (disposed || document.hidden) return;
    const rawDt = Math.max(0, (now - last) / 1000);
    const dt = Math.min(0.05, rawDt);
    last = now;
    const reduced = o.reduced();
    const sy = window.scrollY;
    const target = journey(sy, rests, wins);
    const busy = true;
    // Smoothed scroll velocity in viewports per second; it settles within about a second.
    const rawVel = dt > 0 ? (sy - lastScroll) / dt / Math.max(1, vh) : 0;
    lastScroll = sy;
    velocity = reduced ? 0 : approach(velocity, Math.max(-6, Math.min(6, rawVel)), 6, dt);
    if (Math.abs(velocity) < 1e-3) velocity = 0;

    if (reduced) {
      // The calm version: the camera stands at each stop and never travels. Changing stop is a
      // develop, not a fade: the picture on screen is kept, and the new stop comes up through
      // it from its lights. (Without the finish pass: a short dip through petrol.)
      const want = restOn(target);
      if (vShown < 0) v = want;
      else if (finish) {
        if (develop < 0 && Math.abs(want - v) > 1e-6) {
          keepPicture();
          v = want;
          develop = 0;
        } else if (develop >= 0) {
          develop += dt / 0.7;
          if (develop >= 1) develop = -1;
        }
        finish.uniforms.uDevelop.value = develop < 0 ? 1 : develop;
      } else {
        if (fadeDir === 0 && Math.abs(want - v) > 1e-6) {
          cutTo = want;
          fadeDir = -1;
        }
        if (fadeDir !== 0) {
          fade = clamp01(fade + fadeDir * dt * 6);
          if (fadeDir < 0 && fade <= 0) {
            v = cutTo;
            fadeDir = 1;
          } else if (fadeDir > 0 && fade >= 1) fadeDir = 0;
          canvas.style.opacity = fade.toFixed(3);
        }
      }
      // Half speed: what moves at a stop moves gently.
      clock += dt * 0.5;
      pointer.x = pointer.y = 0;
    } else {
      if (fade !== 1) {
        fade = 1;
        fadeDir = 0;
        canvas.style.opacity = '';
      }
      // The wheel is already eased by Lenis (the page and the world must not lag each other);
      // native touch scrolling and jumps get the rig's own ease.
      if (landing) {
        // The page has jumped under the shutter (src/motion.ts): stand on the last stretch of
        // the flight that arrives at the new place, wait until the slats are about to part,
        // and fly that stretch in a second as they open: the shutter opens on a camera that
        // is still arriving and an object that is finishing its handover, not on a still.
        landTo = target;
        landFrom = Math.max(0, Math.min(rests.length - 1, target - landing * 0.3));
        landAt = clock + landWait;
        v = landFrom;
        velocity = 0;
        landing = 0;
      }
      if (landAt >= 0 && Math.abs(target - landTo) > 0.02) landAt = -1; // the reader scrolled: theirs again
      if (landAt >= 0) {
        const t = clamp01((clock - landAt) / 1.0);
        v = landFrom + (landTo - landFrom) * (1 - Math.pow(1 - t, 3));
        if (t >= 1) landAt = -1;
      } else {
        // A scroll eased by Lenis is followed closely (the page and the world must not lag
        // each other); native scrolling and jumps (touch, a scrollbar, the browser's own
        // keyboard scroll) get the rig's own ease.
        v = approach(v, target, eased && (o.smoothed?.() ?? true) ? 18 : SMOOTH, dt);
      }
      if (Math.abs(v - target) < 1e-4) v = target;
      pointer.x = approach(pointer.x, pointerT.x, SMOOTH, dt);
      pointer.y = approach(pointer.y, pointerT.y, SMOOTH, dt);
      clock += dt;
    }

    renderFrame(reduced ? dt * 0.5 : dt, true, sy, target);
    adapt(rawDt);
    // The page's own telemetry, once a second (the shell's status line and the console show it).
    statFrames++;
    statTime += rawDt;
    if (statTime >= 1) {
      fps = Math.round(statFrames / statTime);
      statFrames = 0;
      statTime = 0;
      window.dispatchEvent(new CustomEvent('workbench:stats', { detail: { fps, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles } }));
    }
    if (busy || link.visible || (reduced && Math.abs(restOn(journey(window.scrollY, rests, wins)) - v) > 1e-6)) raf = requestFrame(frame);
  }

  /** Lower the pixel ratio (down to 1) if frames are consistently slow on this device. */
  /**
   * What this machine is spared, in the order it goes: the floor's mirror (the station's
   * objects drawn twice), the second edge pass, the contact shade (a second pass over the
   * scene), then pixels.
   */
  let shedStep = 0;
  function shed(): boolean {
    for (;;) {
      const step = shedStep++;
      if (step === 0 && reflRT && !reflOff) reflOff = true;
      else if (step === 1 && post?.smaaEnabled) post.smaaEnabled = false;
      else if (step === 2 && post?.hasAo && !aoOff) {
        aoOff = true;
        post.aoEnabled = false;
      } else if (step === 3 && dprCap > 1.25) {
        dprCap = 1.25;
        resize();
      } else if (step === 4 && dprCap > 1) {
        dprCap = 1;
        resize();
      } else if (step < 5) continue;
      else return false;
      return true;
    }
  }
  /**
   * Decided before anyone looks: behind the entry screen a few frames are drawn and waited
   * for (reading a pixel back makes the graphics card finish), and whatever does not fit in
   * a sixtieth of a second with room to spare is shed there, not during the opening.
   */
  let benched = '';
  function bench() {
    if (benched || !postOn || !finish || o.reduced() || (/[?&]qa\b/.test(location.search) && !/[?&]bench\b/.test(location.search))) return;
    const gl = renderer.getContext();
    const px = new Uint8Array(4);
    const sz = new Vector2();
    // Route the full fused post pipeline at drawing-buffer resolution into a non-MSAA offscreen
    // target so every pass runs normally without hitting the compositor-locked default framebuffer.
    const benchRT = new WebGLRenderTarget(1, 1, { depthBuffer: false });
    const cost = () => {
      renderer.getDrawingBufferSize(sz);
      benchRT.setSize(Math.max(1, sz.x), Math.max(1, sz.y));
      const t: number[] = [];
      for (let i = 0; i < 4; i++) {
        const t0 = performance.now();
        renderFrame(0, true, window.scrollY, undefined, benchRT);
        renderer.setRenderTarget(benchRT);
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        renderer.setRenderTarget(null);
        t.push(performance.now() - t0);
        if (t[i] > 60 && i) break; // far too slow to be worth measuring finely
      }
      // The quickest are the steady state; the first still uploads textures.
      t.sort((a, b) => a - b);
      return t[Math.min(1, t.length - 1)];
    };
    const began = performance.now();
    let ms = cost();
    const first = ms;
    // Synchronous readPixels drains the full GPU pipeline (~4-6 ms sync overhead on Metal),
    // so only shed behind the entry screen when a frame clearly misses 60 Hz headroom; live
    // adapt() handles borderline devices without stripping effects on fast GPUs.
    while (ms > 20 && performance.now() - began < 450) {
      if (!shed()) break;
      if (ms > 35 && !shed()) break;
      if (ms > 75) {
        while (shed());
        break;
      }
      ms = cost();
    }
    benchRT.dispose();
    renderFrame(0);
    benched = `${first.toFixed(1)} ms, then ${ms.toFixed(1)} ms at step ${shedStep}`;
  }

  function adapt(rawDt: number) {
    // Not while the page is loading/warming background stations, and not across a pause.
    if (warming > 0 || frames++ < 30 || rawDt > 0.5 || enteredAt === -1) return;
    slow = rawDt > 0.02 ? slow + 1 : Math.max(0, slow - 1);
    if (slow > 20) {
      slow = 0;
      shed();
    }
  }

  // ---------------------------------------------------------------- wiring
  const onVis = () => {
    if (!document.hidden) wake();
    else if (raf) {
      cancelFrame(raf);
      raf = 0;
    }
  };
  document.addEventListener('visibilitychange', onVis);
  // Under reduced motion the loop sleeps between cuts; scrolling wakes it.
  const onScroll = () => wake();
  window.addEventListener('scroll', onScroll, { passive: true });
  let measureT = 0;
  const remeasure = () => {
    window.clearTimeout(measureT);
    measureT = window.setTimeout(() => {
      measure();
      wake();
    }, 90);
  };
  const ro = new ResizeObserver(remeasure);
  ro.observe(canvas);
  ro.observe(document.body);
  window.addEventListener('resize', remeasure);

  measure();
  // First frame: the room and the air; the poster still holds the instrument's place.
  v = journey(window.scrollY, rests, wins);
  if (o.reduced()) v = restOn(v);
  // Start fetching opening models before the first rAF draw so network + WASM decode overlap with shader compile.
  void loadObjects();
  void loadInstrument();
  wake();

  // QA hooks: in development, or with ?qa on a build (stills on slow software GL).
  if (import.meta.env.DEV || /[?&]qa\b/.test(location.search)) {
    (window as unknown as { __world: unknown }).__world = {
      /** The calm version's change of stop, held at `t` of its develop (0..1) on the way to `to`. */
      developTo: (to: number, t: number) => {
        keepPicture();
        v = to;
        if (finish) finish.uniforms.uDevelop.value = t;
        renderFrame(0);
        if (finish) finish.uniforms.uDevelop.value = 1;
      },
      state: () => ({ v, target: journey(window.scrollY, rests, wins), rests, wins, dpr: renderer.getPixelRatio(), calls: renderer.info.render.calls, tris: renderer.info.render.triangles, objects: mounted.map((m) => m.name), instrument: !!instrument, quality: o.quality, benched, shed: shedStep, develop }),
      /** Jump straight to journey position x and draw (for stills). */
      jump(x: number) {
        v = x;
        probeFor(x);
        renderFrame(0);
      },
      /** Stop the loop (stills on slow software GL render only on jump). */
      freeze() {
        disposedLoop = true;
        cancelFrame(raf);
        raf = 0;
      },
      /** Advance the world by sec seconds in 1/30 s steps at the current position, then draw. */
      advance(sec: number) {
        for (let t = 0; t < sec; t += 1 / 30) {
          clock += 1 / 30;
          renderFrame(1 / 30, t + 1 / 30 >= sec);
        }
      },
      debug: () => ({ scene, renderer, camera, rig, mounted }),
    };
  }

  return {
    link(station, from) {
      if (station && from) {
        if (station !== linkTo) linkGrow = 0;
        linkFrom = from;
        lastLink = station;
      }
      linkTo = station && from ? station : null;
      wake();
    },
    setSim(s) {
      sim = s;
      wake();
    },
    setHot(layer) {
      hot = layer;
      instrument?.setHot(layer);
      wake();
    },
    refresh() {
      measure();
      wake();
    },
    dispose() {
      disposed = true;
      onOpenedResolve?.();
      document.documentElement.classList.remove('has-speed-tunnel');
      cancelFrame(raf);
      document.removeEventListener('visibilitychange', onVis);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', remeasure);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('workbench:cut', onCut);
      probes.forEach((t) => t.dispose());
      probeRT?.dispose();
      reflRT?.dispose();
      cleanRT?.dispose();
      cleanMat.dispose();
      pmrem?.dispose();
      window.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      window.removeEventListener('workbench:speed', onSpeed);
      window.removeEventListener(TERM_EVENT, onTerm);
      window.removeEventListener('workbench:entered', onEntered);
      window.clearTimeout(openTimer);
      document.documentElement.removeEventListener('mouseleave', onLeave);
      ro.disconnect();
      for (const m of mounted) m.obj.dispose();
      instrument?.dispose();
      dustGeo.dispose();
      dustMat.dispose();
      linkGeo.dispose();
      linkMat.dispose();
      scrim.geometry.dispose();
      scrimMat.dispose();
      grid.geometry.dispose();
      (grid.material as LineBasicMaterial).dispose();
      backdrop.geometry.dispose();
      (backdrop.material as ShaderMaterial).dispose();
      devRT?.dispose();
      post?.dispose();
      env.dispose();
      resetSharedAssetCaches();
      renderer.dispose();
      // Give the context back too: the page carries on with its posters.
      renderer.forceContextLoss();
    },
  };
}

/** Give the main thread back between heavy setup steps. */
const yieldTask = () => new Promise<void>((r) => setTimeout(r, 0));

/** The quality tier for this device: low on phones, coarse pointers and small memory. */
export function detectQuality(): Quality {
  const q = new URLSearchParams(location.search).get('quality');
  if (q === 'low' || q === 'high') return q;
  const nav = navigator as Navigator & { deviceMemory?: number; connection?: { saveData?: boolean } };
  const coarse = window.matchMedia('(pointer: coarse)').matches;
  const small = Math.min(window.innerWidth, window.innerHeight) < 600;
  if (coarse || small || (nav.deviceMemory ?? 8) <= 4 || !!nav.connection?.saveData) return 'low';
  return 'high';
}
