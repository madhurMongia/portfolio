import {
  AdditiveBlending,
  Box3,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  Color,
  Group,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  Points,
  PointsMaterial,
  SRGBColorSpace,
  Vector2,
  Vector3,
  Vector4,
  type Camera,
  type IUniform,
  type Material,
  type Object3D,
  type Scene,
  type Texture,
  type WebGLRenderer,
} from 'three';
import { Beads, type BeadRig } from './three-beads';
import { Simulation } from './sim';
import type { SimDetail } from './dom';
import { getSharedDetail, getSharedGLTFLoader, loadBitmapTexture } from './world/objects/surface';

/**
 * The bench instrument as a world object: the Blender GLB with the
 * posters' finish, its telescoping explode, the simulation-driven lamp, pucks and rotor, and
 * brass beads that are real `Simulation` events riding the GLB's event_paths. The world owns
 * the renderer, the camera and the loop; it places `group`, drives `update`, and asks for the
 * DOM callouts to be placed through its camera.
 */

export const LAYERS = ['base', 'ingress', 'queue', 'worker', 'store'] as const;
export type LayerName = (typeof LAYERS)[number];

export interface InstrumentOptions {
  url: string;
  callouts: HTMLElement | null;
  lowPower: boolean;
  shadows: boolean;
  /** The pose the hero poster shows (1 = exploded), so the first frame can match it. */
  posterExplode: number;
  /** Download progress of the model, 0..1, as bytes arrive. */
  onProgress?(p: number): void;
}

export interface InstrumentTick {
  dt: number;
  reduced: boolean;
  /** Smoothed pointer (-1..1); the instrument turns a touch toward it once powered. */
  pointerX: number;
  /** Bead size multiplier (larger on small screens). */
  beadScale: number;
}

export interface Instrument {
  /** Place and turn this group; everything in it is at real size (metres). */
  group: Group;
  /** The poster camera in the group's frame when the group is turned by POSTER.yaw. */
  poster: { target: Vector3; dist: number };
  /** Top of the stack (group-local y) at the current openness. */
  top(): number;
  /** Scroll-driven openness 0..1 (already smoothed by the world). */
  setExplode(e: number): void;
  /**
   * Openness 0..1 with the layers one after another: opening, the stack lifts off the bed first
   * and each gap above follows a tenth later; closing, the cap comes down first. Each gap lands
   * with a small overshoot. Replaces `setExplode`'s single ramp until that is called again.
   */
  setExplodeStaggered(t: number): void;
  /**
   * A horizontal scan band through the instrument at world height `y` (metres), or null for
   * off: a thin brass plane (0.012 x the instrument's size) with a fine grid in it on the high
   * tier; above it the machine is dark and rim-lit (not yet examined), below it in full colour.
   */
  setScan(y: number | null): void;
  /** The outbox emptying as the camera leaves for the registry: 0 = as it is, 1 = every puck dark. */
  setDrain(d: number): void;
  setHot(layer: LayerName | null): void;
  setSim(s: SimDetail): void;
  /** Hold the poster's pose, then (if asked) play the opening; otherwise start assembled and live. */
  start(playIntro: boolean): void;
  /** Hold fully open and unpowered (the closing reprise waits in this pose). */
  hold(): void;
  /** Play the assembly again from fully open (the closing reprise). */
  replay(): void;
  /** Advance by dt. Returns whether anything is still changing. */
  update(t: InstrumentTick): boolean;
  /** Place the DOM callouts through the world camera (viewport CSS px); alpha 0 hides them. */
  callouts(camera: Camera, w: number, h: number, alpha: number): void;
  /** Compile the instrument's programs a layer at a time, yielding between. */
  compile(renderer: WebGLRenderer, camera: Camera, scene: Scene): Promise<void>;
  /** On-screen box (viewport px) of the stack's rotation-proof bound, for hit areas. */
  dispose(): void;
}

// ------------------------------------------------------------------ constants

// The poster camera, from blender/render_posters.py: yaw -31.5° (from the left), pitch 21°,
// 28° vertical field, assembled width filling 76% of the frame, centre 4% low.
export const POSTER = { yaw: (31.5 * Math.PI) / 180, pitch: (21 * Math.PI) / 180, vfov: 28, margin: 0.12, bias: -0.04, aspect: 0.8 };

// Opening timeline (s). The poster's pose holds while it crossfades to the live frame, then the
// gaps close top-down: cover onto dispatch, those onto the outbox, then onto ingest, then the bed.
const HOLD = 0.3;
const DROP = 0.42;
const LAND = [0, 1.66, 1.38, 1.08, HOLD + DROP + 0.04]; // landing time per gap (index = upper layer)
const POWER_AT = LAND[1] + 0.16;
const INTRO_END = LAND[1] + 0.62;
/** The camera's move from the poster's framing to rest ends as the stack lands. */
const CAM_END = LAND[1] + 0.37;

// Status lamp, per the art direction: brass means live, red means interrupted. A healthy
// dispatcher glows brass; the half-open probe flashes porcelain; an open breaker breathes red.
const LAMP_OK = new Color('#c8ad71').multiplyScalar(2.3);
const LAMP_PROBE = new Color('#edf1e8').multiplyScalar(2.2);
const LAMP_DOWN = new Color('#af6358').multiplyScalar(2.8);
const LAMP_OFF = new Color('#000000');
/** How much of the lens's light spills into the air around it (the glow point). */
const GLOW = 0.26;
const BRASS = new Color('#c8ad71');

/**
 * How each material is surfaced over the GLB's factors (blender/README.md, "Surfacing").
 *
 * The model ships one baked mask (R occlusion assembled, G curvature, B occlusion with the
 * layers apart) in its only UV set, and one small tiling detail map. Every finish reads the
 * mask: occlusion seats the layers and darkens recesses, convex edges wear (anodising thins to
 * bright aluminium, brass and silver polish), concave corners hold a little dust or pooled
 * glaze. The detail map then breaks the highlight the way the real finish does:
 *   grain  isotropic micro-normal (bead-blast anodise; magnified, the orange peel of a glaze)
 *   brush  streaks along each face's horizontal run (linished silver, satin brass)
 *   turn   the same streaks round an axis (lathe-turned parts only: rotor, bezels, bore)
 */
type Kind = 'grain' | 'brush' | 'turn' | 'flat';
interface Finish {
  kind: Kind;
  /** Clear coat amount and roughness (glaze, sealed oxide, lacquer). */
  coat?: [number, number];
  /** How far the coat follows the micro-normal (1 = the glaze itself is the peel). */
  coatFollow?: number;
  rough?: number;
  metal?: number;
  /** Base colour multiplier. */
  lift?: number;
  env: number;
  /** Convex edges: the colour they wear toward, how far, roughness shift, metalness shift. */
  edge: [string, number, number, number];
  /** Concave corners: darkening, roughness shift. */
  cav: [number, number];
  /** Micro-normal strength, tile size in metres, roughness mottle. */
  detail: [number, number, number];
}
const FINISH: Record<string, Finish> = {
  // Dyed anodised aluminium: mostly metal under a sealed oxide, so its highlight is tinted and a
  // little soft, and edges that are handled show the bright metal underneath.
  petrol: { kind: 'grain', coat: [0.3, 0.32], metal: 0.72, rough: 0.46, lift: 2.1, env: 1.15, edge: ['#b9c6c0', 0.5, -0.12, 0.3], cav: [0.3, 0.18], detail: [0.2, 0.032, 0.07] },
  teal: { kind: 'grain', coat: [0.25, 0.34], metal: 0.66, rough: 0.48, lift: 1.25, env: 0.9, edge: ['#c4d0ca', 0.45, -0.1, 0.3], cav: [0.3, 0.18], detail: [0.2, 0.032, 0.07] },
  // Glazed ceramic: a glassy coat with a faint orange peel, thin (paler) over edges and pooled
  // (deeper) in corners.
  porcelain: { kind: 'grain', coat: [0.85, 0.07], coatFollow: 1, env: 0.75, edge: ['#ffffff', 0.25, -0.02, 0], cav: [0.2, 0.04], detail: [0.05, 0.13, 0.03] },
  msg: { kind: 'grain', coat: [0.7, 0.1], coatFollow: 1, env: 0.8, edge: ['#ffffff', 0.2, -0.02, 0], cav: [0.2, 0.04], detail: [0.05, 0.13, 0.03] },
  silver: { kind: 'brush', rough: 0.36, env: 0.85, edge: ['#f2f5f2', 0.45, -0.14, 0], cav: [0.4, 0.14], detail: [0.42, 0.022, 0.06] },
  // Satin, lacquered: never a mirror.
  brass: { kind: 'brush', coat: [0.22, 0.3], coatFollow: 0.4, rough: 0.42, env: 1.0, edge: ['#f0dfae', 0.4, -0.1, 0], cav: [0.45, 0.12], detail: [0.45, 0.022, 0.05] },
  rubber: { kind: 'flat', rough: 0.85, env: 0.3, edge: ['#2a3a3a', 0.2, 0, 0], cav: [0.3, 0], detail: [0, 1, 0] },
};

/**
 * How much of the environment lights diffuse surfaces. The room the metal mirrors (the bounce
 * cards, the lamp's pool and spill) only shapes reflections in the posters' studio; it lights
 * nothing. three.js lights diffuse surfaces with the same map, so most of that is taken out.
 */
const DIFFUSE_IBL = 0.42;

interface SurfaceUniforms {
  [name: string]: IUniform;
}

const FRAG_PARS = /* glsl */ `
uniform sampler2D uDetail;
uniform mat3 normalMatrix;
uniform vec2 uOpen;
uniform vec2 uSpan;
uniform vec4 uEdge;
uniform vec2 uEdgeRM;
uniform vec2 uCav;
uniform vec3 uDetailK;
uniform vec2 uAxis;
uniform float uCoatFollow;
uniform vec4 uScan;
uniform vec4 uScanCol;
uniform float uEdgeGlow;
varying vec3 vObjPos;
varying vec3 vObjN;
varying vec3 vWPos;
float iAo = 1.0;
`;

/**
 * The scan band (setScan): uScan = world height, half thickness, amount, grid cells per metre;
 * uScanCol = brass, and whether the grid is drawn.
 */
const FRAG_SCAN = /* glsl */ `
#ifdef USE_AOMAP
	// A layer lit from the list glows along its machined edges, not as a flat tint.
	totalEmissiveRadiance *= mix( 1.0, 0.1 + 1.9 * clamp( iMask.g * 2.0 - 1.0, 0.0, 1.0 ), uEdgeGlow );
#endif
	if ( uScan.z > 0.0 ) {
		// A diagnosis, not a highlight: what the plane has not reached yet is unexamined (dark,
		// drawn by its rim alone); below the plane the machine is back in full colour.
		float iAbove = smoothstep( 0.0, uScan.y * 0.5, vWPos.y - uScan.x ) * uScan.z;
		diffuseColor.rgb *= 1.0 - 0.72 * iAbove;
		float iRim = pow( 1.0 - clamp( dot( normal, normalize( vViewPosition ) ), 0.0, 1.0 ), 3.0 );
		totalEmissiveRadiance += vec3( 0.14, 0.5, 0.46 ) * 0.5 * iRim * iAbove;
		float iBand = 1.0 - smoothstep( 0.0, uScan.y, abs( vWPos.y - uScan.x ) );
		iBand *= iBand;
		vec2 iGr = abs( fract( vWPos.xz * uScan.w ) - 0.5 );
		// The plane itself: a thin fill under the bloom, a hairline at its centre and the grid's
		// lines are what light up.
		totalEmissiveRadiance += uScanCol.rgb * uScan.z * ( iBand * 0.5 + 2.2 * smoothstep( 0.8, 1.0, iBand ) + 1.6 * iBand * uScanCol.a * step( 0.46, max( iGr.x, iGr.y ) ) );
	}
`;

/** After the roughness and metalness factors: read the mask once and let it shape the surface. */
const FRAG_SURFACE = /* glsl */ `
#ifdef USE_AOMAP
	vec3 iMask = texture2D( aoMap, vAoMapUv ).rgb;
	// The layer's lower half answers to the gap under it, its upper half to the gap over it.
	float iLift = mix( uOpen.x, uOpen.y, smoothstep( 0.35, 0.65, ( vObjPos.y - uSpan.x ) / max( 1e-5, uSpan.y - uSpan.x ) ) );
	iAo = mix( iMask.r, iMask.b, iLift );
	float iEdge = clamp( iMask.g * 2.0 - 1.0, 0.0, 1.0 );
	float iCav = clamp( 1.0 - iMask.g * 2.0, 0.0, 1.0 );
	diffuseColor.rgb = mix( diffuseColor.rgb, uEdge.rgb, iEdge * uEdge.a );
	diffuseColor.rgb *= 1.0 - uCav.x * iCav;
	roughnessFactor += iEdge * uEdgeRM.x + iCav * uCav.y;
	metalnessFactor = mix( metalnessFactor, 1.0, iEdge * uEdgeRM.y );
	#ifdef I_DETAIL
		// A slow mottle in the finish, so no face holds one roughness.
		vec2 iMo = texture2D( uDetail, vAoMapUv * 2.3 ).rg - 0.5;
		roughnessFactor += ( iMo.x + iMo.y ) * uDetailK.z;
	#endif
	roughnessFactor = clamp( roughnessFactor, 0.05, 1.0 );
#endif
`;

const FRAG_TRIPLANAR = /* glsl */ `
	vec3 iN = normalize( vObjN );
	vec3 iW = pow( abs( iN ), vec3( 6.0 ) );
	iW /= ( iW.x + iW.y + iW.z );
	vec3 iP = vObjPos * uDetailK.y;
`;

/** After the normal is set up: tilt it by the finish's micro-surface, in the mesh's own frame. */
const FRAG_NORMAL: Record<Kind, string> = {
  flat: '',
  grain: /* glsl */ `
#ifdef I_DETAIL
{
	${FRAG_TRIPLANAR}
	vec2 gX = texture2D( uDetail, iP.zy ).rg - 0.5;
	vec2 gY = texture2D( uDetail, iP.xz ).rg - 0.5;
	vec2 gZ = texture2D( uDetail, iP.xy ).rg - 0.5;
	vec3 iG = iW.x * vec3( 0.0, gX.y, gX.x ) + iW.y * vec3( gY.x, 0.0, gY.y ) + iW.z * vec3( gZ.x, gZ.y, 0.0 );
	iG -= dot( iG, iN ) * iN;
	normal = normalize( normalMatrix * normalize( iN - uDetailK.x * iG ) );
}
#endif
`,
  brush: /* glsl */ `
#ifdef I_DETAIL
{
	${FRAG_TRIPLANAR}
	// Streaks run along x on the top and the front, along z on the sides; fine across.
	float sX = texture2D( uDetail, vec2( iP.z * 0.11, iP.y ) ).b - 0.5;
	float sY = texture2D( uDetail, vec2( iP.x * 0.11, iP.z ) ).b - 0.5;
	float sZ = texture2D( uDetail, vec2( iP.x * 0.11, iP.y ) ).b - 0.5;
	vec3 iG = iW.x * vec3( 0.0, sX, 0.0 ) + iW.y * vec3( 0.0, 0.0, sY ) + iW.z * vec3( 0.0, sZ, 0.0 );
	iG -= dot( iG, iN ) * iN;
	normal = normalize( normalMatrix * normalize( iN - uDetailK.x * iG ) );
}
#endif
`,
  turn: /* glsl */ `
#ifdef I_DETAIL
{
	${FRAG_TRIPLANAR}
	// Lathe marks: streaks round the part's own axis (uAxis, mesh-local x/z). The angle's seam
	// is at the back; its derivatives come from whichever branch is away from its seam, so the
	// seam never picks a wrong mip.
	vec2 q = vObjPos.xz - uAxis;
	float rr = max( length( q ), 1e-5 );
	float th = atan( q.x, q.y ) / 6.2831853;
	float th2 = atan( -q.x, -q.y ) / 6.2831853;
	vec2 dth = abs( th ) < 0.25 ? vec2( dFdx( th ), dFdy( th ) ) : vec2( dFdx( th2 ), dFdy( th2 ) );
	vec2 uvT = vec2( th * 3.0, rr * uDetailK.y );
	vec2 uvS = vec2( th * 3.0, iP.y );
	float sT = textureGrad( uDetail, uvT, vec2( dth.x * 3.0, dFdx( uvT.y ) ), vec2( dth.y * 3.0, dFdy( uvT.y ) ) ).b - 0.5;
	float sS = textureGrad( uDetail, uvS, vec2( dth.x * 3.0, dFdx( uvS.y ) ), vec2( dth.y * 3.0, dFdy( uvS.y ) ) ).b - 0.5;
	vec3 iG = iW.y * sT * vec3( q.x / rr, 0.0, q.y / rr ) + ( 1.0 - iW.y ) * sS * vec3( 0.0, 1.0, 0.0 );
	iG -= dot( iG, iN ) * iN;
	normal = normalize( normalMatrix * normalize( iN - uDetailK.x * iG ) );
}
#endif
`,
};

/** three's occlusion step, with the baked value also reaching direct light and reflections. */
const FRAG_AO = /* glsl */ `
#ifdef USE_AOMAP
	float ambientOcclusion = ( iAo - 1.0 ) * aoMapIntensity + 1.0;
	reflectedLight.indirectDiffuse *= ambientOcclusion;
	// One key light: without this a recess is as bright as an open face.
	reflectedLight.directDiffuse *= mix( 1.0, ambientOcclusion, 0.5 );
	reflectedLight.directSpecular *= mix( 1.0, ambientOcclusion, 0.7 );
	#if defined( USE_CLEARCOAT )
		clearcoatSpecularIndirect *= ambientOcclusion;
		clearcoatSpecularDirect *= mix( 1.0, ambientOcclusion, 0.7 );
	#endif
	#if defined( USE_ENVMAP ) && defined( STANDARD )
		float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		// A mirror inside a bore must not show the open room.
		reflectedLight.indirectSpecular *= mix( computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness ), ambientOcclusion, 0.65 );
	#endif
#endif
`;

/** The instrument's shader touches: the mask, the micro-surface, and the diffuse IBL trim. */
function patchShading(m: MeshStandardMaterial, kind: Kind, detail: boolean, uniforms: SurfaceUniforms) {
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vObjPos;\nvarying vec3 vObjN;\nvarying vec3 vWPos;')
      .replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\n\tvObjPos = position;\n\tvObjN = normal;\n\tvWPos = ( modelMatrix * vec4( position, 1.0 ) ).xyz;',
      );
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${detail ? '#define I_DETAIL\n' : ''}${FRAG_PARS}`)
      .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>\n${FRAG_SURFACE}`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>\n${FRAG_NORMAL[kind]}`)
      .replace(
        '#include <clearcoat_normal_fragment_maps>',
        '#include <clearcoat_normal_fragment_maps>\n#ifdef USE_CLEARCOAT\n\tclearcoatNormal = normalize( mix( clearcoatNormal, normal, uCoatFollow ) );\n#endif',
      )
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>\n${FRAG_SCAN}`)
      .replace('#include <lights_fragment_maps>', `#include <lights_fragment_maps>\n\tiblIrradiance *= ${DIFFUSE_IBL.toFixed(3)};`)
      .replace('#include <aomap_fragment>', FRAG_AO);
  };
  m.customProgramCacheKey = () => `instrument-${kind}-${detail ? 1 : 0}`;
}

/** The world's one smoothing rate (1/s), shared by camera, light, parts and lamp (world/camera.ts). */
const SMOOTH = 6.5;

/** Give the main thread back between heavy setup steps. */
const yieldTask = () => new Promise<void>((r) => setTimeout(r, 0));

/** Exponential approach: frame-rate independent smoothing. */
const approach = (from: number, to: number, rate: number, dt: number) => to + (from - to) * Math.exp(-rate * dt);
const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (x: number) => {
  const t = clamp01(x);
  return t * t * (3 - 2 * t);
};
const easeInOut = (x: number) => {
  const t = clamp01(x);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
};

/**
 * Contact shadow on the petrol bench: a tight occlusion core right under the base's edges
 * plus a soft falloff, in a deeper petrol (never black). Drawn once into a canvas texture.
 */
function contactShadow(w: number, d: number): Mesh {
  const S = 512;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const g = c.getContext('2d')!;
  // The footprint occupies the middle 64% of the texture; the rest is falloff room.
  const fw = S * 0.64;
  const fh = S * 0.64;
  const x = (S - fw) / 2;
  const y = (S - fh) / 2;
  const r = S * 0.05;
  const layer = (blur: number, alpha: number, inset: number) => {
    g.filter = `blur(${blur}px)`;
    g.fillStyle = `rgba(4,13,14,${alpha})`;
    g.beginPath();
    g.roundRect(x + inset, y + inset, fw - 2 * inset, fh - 2 * inset, Math.max(2, r - inset));
    g.fill();
  };
  layer(36, 0.28, -8);
  layer(14, 0.34, 2);
  layer(4, 0.46, 6);
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  const mat = new MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false });
  const m = new Mesh(new PlaneGeometry(1, 1), mat);
  m.rotation.x = -Math.PI / 2;
  m.scale.set((w * 1.02 * S) / fw, (d * 1.02 * S) / fh, 1);
  m.position.y = 0.0004;
  m.renderOrder = -1;
  return m;
}

/** A soft round falloff for the lamp's glow: a hot core and a wide, fast-fading skirt. */
function glowTexture() {
  const S = 64;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const g = c.getContext('2d')!;
  const r = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  r.addColorStop(0, 'rgba(255,255,255,1)');
  r.addColorStop(0.18, 'rgba(255,255,255,0.55)');
  r.addColorStop(0.45, 'rgba(255,255,255,0.12)');
  r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r;
  g.fillRect(0, 0, S, S);
  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  return tex;
}

function parsePaths(raw: unknown): Vector3[][] {
  let v = raw;
  if (typeof v === 'string') {
    try {
      v = JSON.parse(v);
    } catch {
      return [];
    }
  }
  if (!Array.isArray(v)) return [];
  return v
    .map((line: unknown) => {
      if (!Array.isArray(line)) return [];
      if (typeof line[0] === 'number') {
        const pts: Vector3[] = [];
        for (let i = 0; i + 2 < line.length; i += 3) pts.push(new Vector3(line[i], line[i + 1], line[i + 2]));
        return pts;
      }
      return (line as number[][]).filter((p) => Array.isArray(p) && p.length >= 3).map((p) => new Vector3(p[0], p[1], p[2]));
    })
    .filter((l) => l.length >= 2);
}

interface Layer {
  name: LayerName;
  obj: Object3D;
  baseY: number;
  /** Cumulative explode offset (m) from extras. */
  offset: number;
  /** Local-space bounds (incl. children), used for fitting and callouts. */
  box: Box3;
  callout: HTMLElement | null;
  glow: MeshStandardMaterial[];
  /** Shaped openness of the gap under and over this layer (the mask's two occlusion bakes). */
  open: Vector2;
}

// ------------------------------------------------------------------ factory

export async function createInstrument(o: InstrumentOptions): Promise<Instrument> {
  const shadows = o.shadows;
  const gltf = getSharedGLTFLoader().loadAsync(o.url, (e) => {
    if (e.lengthComputable && e.total) o.onProgress?.(e.loaded / e.total);
  });
  gltf.catch(() => {});
  // The baked mask and the tiling detail sit beside the model (models/instrument/). Both are
  // optional at run time: without them the instrument still draws, with flat factors.
  const baseUrl = o.url.replace(/models\/[^/]*$/, '');
  const texDir = `${o.url.replace(/[^/]*$/, '')}instrument/`;
  const maskLoad = loadBitmapTexture(`${texDir}${o.lowPower ? 'mask-1k.webp' : 'mask-2k.webp'}`, {
    flipY: false,
    aniso: o.lowPower ? 1 : 4,
  });
  const detailLoad = getSharedDetail(baseUrl, !o.lowPower);
  await yieldTask();

  // ---------------------------------------------------------------- model
  const root: Object3D = (await gltf).scene;
  const [mask, detail] = await Promise.all([maskLoad, detailLoad]);
  await yieldTask();
  const group = new Group(); // the world places and turns this
  group.name = 'instrument';
  const model = new Group(); // live drift turns this, inside the world's yaw
  model.add(root);
  group.add(model);

  // Centre on x/z, base on y = 0.
  const box0 = new Box3().setFromObject(root);
  const c0 = box0.getCenter(new Vector3());
  root.position.set(-c0.x, -box0.min.y, -c0.z);
  root.updateMatrixWorld(true);

  // ---------------------------------------------------------------- finish
  // Every mesh gets its own material, built from the GLB's factors and the finish for its name
  // (a name's suffix after "_" picks a variant: "silver_turned" is silver with lathe marks round
  // the axis in the material's `turn` extra). Low-power devices keep the standard model, the
  // half-size mask and no micro-surface.
  const WEAR = new Color();
  // One scan band for every material: world height, half thickness, amount, grid cells per metre.
  const scan = { value: new Vector4(0, 1, 0, 6) };
  const scanCol = { value: new Vector4(BRASS.r, BRASS.g, BRASS.b, o.lowPower ? 0 : 1) };
  const surface = (mesh: Mesh, open: Vector2, span: Vector2, edgeGlow: boolean): MeshStandardMaterial => {
    const src = mesh.material as MeshStandardMaterial;
    const [base, variant] = (src.name || '').replace(/\.\d+$/, '').split('_');
    if (base === 'frost') {
      // A frosted cover as a blended sheet (no transmission pass): the pucks' own glow carries
      // through it.
      const params = { name: src.name, color: new Color('#cfdcd6'), roughness: 0.42, metalness: 0, transparent: true, opacity: 0.26, depthWrite: false };
      const m = o.lowPower ? new MeshStandardMaterial(params) : new MeshPhysicalMaterial({ ...params, clearcoat: 0.5, clearcoatRoughness: 0.3 });
      m.envMapIntensity = 0.5;
      return m;
    }
    if (base === 'glass') {
      // Clear crystal: only what it reflects is drawn, added over what is behind it.
      const m = new MeshStandardMaterial({ name: src.name, color: 0x000000, roughness: 0.04, metalness: 0, transparent: true, blending: AdditiveBlending, depthWrite: false });
      m.envMapIntensity = 0.55;
      return m;
    }
    const f = FINISH[base];
    if (!f || !src.isMeshStandardMaterial) {
      // Prints (ink, laser marks) sit a hair above their face.
      if (base === 'ink' || base === 'mark') {
        src.polygonOffset = true;
        src.polygonOffsetFactor = -2;
        src.polygonOffsetUnits = -2;
      }
      return src.clone();
    }
    const params = {
      name: src.name,
      color: src.color.clone().multiplyScalar(f.lift ?? 1),
      metalness: f.metal ?? src.metalness,
      roughness: f.rough ?? src.roughness,
      emissive: src.emissive.clone(),
      emissiveIntensity: src.emissiveIntensity,
      side: src.side,
    };
    const m =
      f.coat && !o.lowPower
        ? new MeshPhysicalMaterial({ ...params, clearcoat: f.coat[0], clearcoatRoughness: f.coat[1] })
        : new MeshStandardMaterial(params);
    m.envMapIntensity = f.env;
    if (mask) {
      m.aoMap = mask;
      m.aoMapIntensity = 1;
    }
    const turn = variant === 'turned' ? (src.userData.turn as number[] | undefined) : undefined;
    const kind: Kind = !detail || f.kind === 'flat' ? 'flat' : variant === 'turned' ? 'turn' : f.kind;
    WEAR.set(f.edge[0]);
    patchShading(m, kind, !!detail && kind !== 'flat', {
      uDetail: { value: detail },
      uOpen: { value: open },
      uSpan: { value: span },
      uEdge: { value: [WEAR.r, WEAR.g, WEAR.b, f.edge[1]] },
      uEdgeRM: { value: new Vector2(f.edge[2], f.edge[3]) },
      uCav: { value: new Vector2(f.cav[0], f.cav[1]) },
      uDetailK: { value: new Vector3(f.detail[0], 1 / f.detail[1], f.detail[2]) },
      uAxis: { value: new Vector2(turn?.[0] ?? 0, turn?.[1] ?? 0) },
      uCoatFollow: { value: f.coatFollow ?? 0 },
      uScan: scan,
      uScanCol: scanCol,
      uEdgeGlow: { value: edgeGlow ? 1 : 0 },
    });
    return m;
  };

  const layers: Layer[] = [];
  const madeMats = new Set<Material>();
  for (const name of LAYERS) {
    const obj = root.getObjectByName(name);
    if (!obj) continue;
    obj.updateMatrixWorld(true);
    // Bounds in the layer's parent space at rest, then made local.
    const b = new Box3().setFromObject(obj);
    b.min.sub(root.position).sub(obj.position);
    b.max.sub(root.position).sub(obj.position);
    const open = new Vector2(0, 0);
    const glow: MeshStandardMaterial[] = [];
    const layerMats = new Map<string, MeshStandardMaterial>();
    obj.traverse((n) => {
      const mesh = n as Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = shadows;
      mesh.receiveShadow = shadows;
      // The layer's seat and top in this mesh's own frame (children only translate, or spin
      // about the vertical).
      let dy = 0;
      for (let q: Object3D | null = mesh; q && q !== obj; q = q.parent) dy += q.position.y;
      const isPuckOrLamp = /^msg_\d+$/.test(mesh.name) || mesh.name === 'status_lamp' || mesh.parent?.name === 'status_lamp';
      const srcMat = mesh.material as MeshStandardMaterial;
      const matKey = isPuckOrLamp ? '' : `${srcMat.uuid}|${Math.round(dy * 10000)}`;
      let own = matKey ? layerMats.get(matKey) : undefined;
      if (!own) {
        own = surface(mesh, open, new Vector2(b.min.y - dy, b.max.y - dy), !/^msg_\d+$/.test(mesh.name));
        madeMats.add(own);
        if (matKey) layerMats.set(matKey, own);
        if (!isPuckOrLamp && own.isMeshStandardMaterial && !own.transparent) {
          own.emissive.copy(BRASS);
          own.emissiveIntensity = 0;
          glow.push(own);
        }
      }
      mesh.material = own;
      if (own.transparent) {
        mesh.castShadow = false;
        mesh.renderOrder = 2;
      }
    });
    layers.push({
      name,
      obj,
      baseY: obj.position.y,
      offset: typeof obj.userData.explode === 'number' ? obj.userData.explode : 0,
      box: b,
      callout: o.callouts?.querySelector<HTMLElement>(`[data-callout="${name}"]`) ?? null,
      glow,
      open,
    });
  }
  if (layers.length < 2) throw new Error('Instrument model is missing its layers.');
  await yieldTask();

  if (layers.every((l) => l.offset === 0)) {
    const h = box0.max.y - box0.min.y;
    layers.forEach((l, i) => (l.offset = (i * h) / 3.2));
  }
  // Gaps between consecutive layers when fully open (telescoping explode).
  const gaps = layers.map((l, i) => (i === 0 ? 0 : l.offset - layers[i - 1].offset));

  // Pucks and lamp get their own materials.
  const pucks: MeshStandardMaterial[] = [];
  for (let i = 0; ; i++) {
    const m = root.getObjectByName(`msg_${i}`) as Mesh | undefined;
    if (!m) break;
    const target = m.isMesh ? m : (m.children.find((c) => (c as Mesh).isMesh) as Mesh | undefined);
    if (!target) continue;
    const mat = target.material as MeshStandardMaterial;
    mat.emissive.copy(BRASS);
    mat.emissiveIntensity = 0;
    pucks.push(mat);
  }
  const rotor = root.getObjectByName('rotor') ?? null;
  // The gauge reads the delivered rate (events per second) and the breaker lever follows the
  // circuit breaker; both carry their travel in the GLB's extras.
  const needle = root.getObjectByName('needle') ?? null;
  const needleSweep = typeof needle?.userData.sweep === 'number' ? needle.userData.sweep : (Math.PI * 3) / 2;
  const needleFull = typeof needle?.userData.full_scale === 'number' ? needle.userData.full_scale : 15;
  const breaker = root.getObjectByName('breaker') ?? null;
  const breakerThrow = typeof breaker?.userData.throw === 'number' ? breaker.userData.throw : 0.42;
  const lampObj = root.getObjectByName('status_lamp');
  let lamp: MeshStandardMaterial | null = null;
  let glow: Points<BufferGeometry, PointsMaterial> | null = null;
  let glowSize = 0; // the glow's diameter in the lamp's own metres
  const setGlow = (v: number) => {
    if (!glow) return;
    glow.material.opacity = v;
    glow.visible = v > 0.004;
  };
  if (lampObj) {
    const t = (lampObj as Mesh).isMesh ? (lampObj as Mesh) : (lampObj.children.find((c) => (c as Mesh).isMesh) as Mesh | undefined);
    if (t) {
      lamp = t.material as MeshStandardMaterial;
      // A dark glass lens: unlit it reads as off (not red), and emission carries the state.
      lamp.color.set('#1b2e2e');
      lamp.roughness = 0.18;
      lamp.emissive.set(0, 0, 0);
      lamp.emissiveIntensity = 1;
      // A lit lens glows into the air around it. One small additive point, not a bloom pass.
      t.geometry.computeBoundingBox();
      const lb = t.geometry.boundingBox!;
      const c = lb.getCenter(new Vector3());
      // It is one camera-facing point, not a sprite: screen-space passes that redraw the scene's
      // solids (the world's contact shade) leave points out, and a sprite would shadow there.
      const geo = new BufferGeometry();
      geo.setAttribute('position', new BufferAttribute(new Float32Array(3), 3));
      const mat = new PointsMaterial({ map: glowTexture(), blending: AdditiveBlending, depthWrite: false, depthTest: false, transparent: true, toneMapped: false });
      // World-sized under any projection (as the bead halos are).
      mat.onBeforeCompile = (sh) => {
        sh.vertexShader = sh.vertexShader
          .replace('gl_PointSize = size;', 'gl_PointSize = size * projectionMatrix[1][1] * scale / max(1e-4, -mvPosition.z);')
          .replace('if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );', '');
      };
      glow = new Points(geo, mat);
      glowSize = Math.max(lb.max.x - lb.min.x, lb.max.z - lb.min.z) * 2.6;
      glow.position.set(c.x, lb.max.y * 0.6 + c.y * 0.4, c.z);
      glow.frustumCulled = false;
      glow.renderOrder = 10;
      glow.visible = false;
      t.add(glow);
    }
  }

  const byName = (n: LayerName) => layers.find((l) => l.name === n);
  const base = byName('base')!;
  const footprint = base.box.getSize(new Vector3());
  const shadow = contactShadow(footprint.x, footprint.z);
  model.add(shadow);

  // ---------------------------------------------------------------- beads
  let beads: Beads | null = null;
  {
    const ingress = byName('ingress');
    const worker = byName('worker');
    const lanes = parsePaths(base.obj.userData.event_paths);
    const risers = ingress ? parsePaths(ingress.obj.userData.event_paths) : [];
    if (ingress && worker && lanes.length && risers.length) {
      const rotorPos = rotor ? rotor.position.clone() : new Vector3(0, 0.0075, 0);
      const rig: BeadRig = {
        base: base.obj,
        ingress: ingress.obj,
        worker: worker.obj,
        lanes,
        risers,
        rotorCenter: new Vector3(rotorPos.x, rotorPos.y + 0.0125, rotorPos.z),
        rotorRide: 0.034,
        rotorOut: 0.054,
        frontZ: worker.box.max.z,
      };
      const coarse = window.matchMedia('(pointer: coarse)').matches;
      // Transport time from a lane's terminal pad to its ingest port, in seconds.
      beads = new Beads(rig, o.lowPower || coarse ? 22 : 44, 2.3);
      root.add(beads.mesh, beads.halo);
    }
  }


  // ---------------------------------------------------------------- state
  let explodeTarget = 0;
  /** Staggered openness (setExplodeStaggered), or null while setExplode's single ramp drives. */
  let stagger: number | null = null;
  let scanY: number | null = null;
  let drain = 0;
  let scanAmp = 0;
  let hot: LayerName | null = null;
  let sim: SimDetail = null;

  // Opening: -1 = holding the poster's pose, then seconds since start; null = finished/skipped.
  let introT: number | null = -1;
  let introFrom = o.posterExplode; // openness the opening starts from
  let power = 0; // lamp/rotor/beads come alive 0 → 1
  let clock = 0;

  let rotorAngle = 0;
  let rotorSpeed = 0;
  let needleRate = 0;
  let breakerAt = -1; // -1 closed, 0 half-open, 1 open
  const lampColor = LAMP_OFF.clone();
  let lastReceived = -1;
  let lastProcessed = -1;
  const puckGlow = new Float32Array(pucks.length);

  // ---------------------------------------------------------------- explode
  /** Per-gap openness for a scroll explode amount: the top gap opens first. */
  function scrollOpen(e: number, g: number) {
    const n = layers.length - 1;
    const order = n - g; // top gap (g = n) → 0
    const start = (order / n) * 0.42;
    return easeInOut((e - start) / 0.58);
  }

  /** Staggered openness per gap: gap g starts a tenth after the one under it and overshoots. */
  function staggerOpen(t: number, g: number) {
    const x = clamp01((t - g * 0.1) / 0.6) - 1;
    return 1 + 2.4 * x * x * x + 1.4 * x * x; // backOut, overshoot 1.4
  }

  /**
   * The opening, as openness per gap. It starts fully open (the poster's pose) and
   * telescopes shut top-down: the cover drops onto dispatch, those two onto the
   * outbox, and so on, each landing with a short latch settle.
   */
  function introOpen(t: number, g: number) {
    if (g === 0) return 0;
    const land = LAND[Math.min(g, LAND.length - 1)];
    const t0 = land - DROP;
    if (t < t0) return introFrom;
    if (t < land) {
      const u = (t - t0) / DROP;
      return introFrom * (1 - u * u * (1.6 - 0.6 * u));
    }
    const tau = t - land;
    // Latch: a 0.6 mm dip past the seat, gone in ~150 ms.
    return (-0.0006 / Math.max(1e-6, gaps[g])) * Math.exp(-tau / 0.045) * Math.sin(Math.min(Math.PI, (tau / 0.16) * Math.PI));
  }

  /** Shaped openness per gap: occlusion lets go quickly once a layer lifts off its seat. */
  const lifted = new Float32Array(layers.length + 1);
  function applyLayers(t: number | null, e: number) {
    let acc = 0;
    for (let i = 0; i < layers.length; i++) {
      const l = layers[i];
      if (i > 0) {
        const so = stagger === null ? scrollOpen(e, i) : staggerOpen(stagger, i);
        const io = t === null ? 0 : t < 0 ? introFrom : introOpen(t, i);
        const f = t === null ? so : Math.abs(io) > so ? io : so;
        acc += gaps[i] * f;
        const c = 1 - clamp01(f);
        lifted[i] = 1 - c * c * c;
      }
      l.obj.position.y = l.baseY + acc;
    }
    const n = layers.length;
    for (let i = 0; i < n; i++) {
      // The bed has nothing under it and the cap nothing over it: both answer to their one gap.
      const under = i > 0 ? lifted[i] : lifted[1];
      const over = i < n - 1 ? lifted[i + 1] : lifted[i];
      layers[i].open.set(under, over);
    }
  }

  function stackTop() {
    let top = 0;
    for (const l of layers) top = Math.max(top, l.obj.position.y + l.box.max.y + root.position.y);
    return top;
  }

  /**
   * Re-derive the poster camera the way render_posters.py places it: look along the poster's
   * yaw/pitch, then iterate target and distance until the assembled instrument's width fills
   * 1 - 2 * margin of the frame with its centre biased low. Same mesh, same answer. Solved
   * once, with the group at the origin, in the frame where the model is turned by POSTER.yaw.
   */
  function solvePoster(aspect: number) {
    const pts: Vector3[] = [];
    const cy = Math.cos(POSTER.yaw);
    const sy = Math.sin(POSTER.yaw);
    // Preserve live transforms so lazy access after mounting never mutates the live pose.
    const savedPos = group.position.clone();
    const savedRot = group.rotation.clone();
    const savedScale = group.scale.clone();
    const savedY = layers.map((l) => l.obj.position.y);
    try {
      group.position.set(0, 0, 0);
      group.rotation.set(0, 0, 0);
      group.scale.set(1, 1, 1);
      for (const l of layers) l.obj.position.y = l.baseY;
      group.updateMatrixWorld(true);
      root.traverse((n) => {
        const mesh = n as Mesh;
        if (!mesh.isMesh || mesh === shadow || (beads && mesh === beads.mesh)) return;
        const pos = mesh.geometry.attributes.position;
        for (let i = 0; i < pos.count; i += 2) {
          const v = new Vector3().fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
          pts.push(new Vector3(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy));
        }
      });
    } finally {
      group.position.copy(savedPos);
      group.rotation.copy(savedRot);
      group.scale.copy(savedScale);
      for (let i = 0; i < layers.length; i++) layers[i].obj.position.y = savedY[i];
      group.updateMatrixWorld(true);
    }
    const sp = Math.sin(POSTER.pitch);
    const cp = Math.cos(POSTER.pitch);
    const T = Math.tan((POSTER.vfov * Math.PI) / 360);
    const bb = new Box3().setFromPoints(pts);
    const target = bb.getCenter(new Vector3());
    let dist = 1.2;
    for (let it = 0; it < 12; it++) {
      const C = new Vector3(target.x, target.y + sp * dist, target.z + cp * dist);
      let x0 = Infinity;
      let x1 = -Infinity;
      let y0 = Infinity;
      let y1 = -Infinity;
      for (const p of pts) {
        const vx = p.x - C.x;
        const vy = p.y - C.y;
        const vz = p.z - C.z;
        const yv = vy * cp - vz * sp;
        const zv = -vy * sp - vz * cp;
        const nx = vx / (zv * T * aspect);
        const ny = yv / (zv * T);
        if (nx < x0) x0 = nx;
        if (nx > x1) x1 = nx;
        if (ny < y0) y0 = ny;
        if (ny > y1) y1 = ny;
      }
      const halfH = dist * T;
      const halfW = halfH * aspect;
      const cx = (x0 + x1) / 2;
      const cyy = (y0 + y1) / 2 - POSTER.bias * 2;
      target.x += cx * halfW;
      target.y += cyy * halfH * cp;
      target.z += -cyy * halfH * sp;
      dist *= (x1 - x0) / 2 / (1 - 2 * POSTER.margin);
    }
    return { target, dist };
  }
  let cachedPoster: { target: Vector3; dist: number } | null = null;
  applyLayers(-1, 0);

  // ---------------------------------------------------------------- traffic
  /**
   * The hero's traffic is a real Simulation (healthy, never cut). Each event id becomes one
   * bead: `arrive` starts it on a lane, and its `dispatch` and `deliver` are replayed one
   * transport delay later, so on-screen order and spacing are exactly the model's.
   */
  const heroSim = new Simulation({ arrivalRate: 2.6, serviceMs: 650, jitter: 0.4, workers: 4, seed: 2026 });
  let heroSeq = heroSim.lastSeq;
  const pending: { due: number; kind: 'dispatch' | 'deliver'; id: number }[] = [];
  let snapshotMode = false;
  let heroClock = 0;
  let heroRate = 0;
  let heroRateAt = -1;
  function heroTraffic(dt: number) {
    if (!beads) return;
    heroSim.step(dt * 1000);
    heroClock += dt;
    const now = heroClock;
    for (const ev of heroSim.eventsSince(heroSeq)) {
      heroSeq = ev.seq;
      if (ev.kind === 'arrive') beads.arrive(ev.id);
      else if (ev.kind === 'dispatch' || ev.kind === 'deliver') pending.push({ due: ev.t / 1000 + beads.transit, kind: ev.kind, id: ev.id });
    }
    while (pending.length && pending[0].due <= now) {
      const p = pending.shift()!;
      if (p.kind === 'dispatch') beads.dispatch(p.id, rotorAngle);
      else beads.deliver(p.id, rotorAngle);
    }
  }

  // ---------------------------------------------------------------- step
  function update(f: InstrumentTick) {
    const dt = f.dt;
    const still = f.reduced;
    clock += dt;
    let busy = !still;
    const k = (from: number, to: number) => (still ? to : approach(from, to, SMOOTH, dt));

    // Opening timeline; scrolling into the journey fast-forwards it.
    if (introT !== null && introT >= 0) {
      introT += dt * (explodeTarget > 0.05 ? 3 : 1);
      if (introT > INTRO_END) introT = null;
      busy = true;
    }
    if (still && introT !== null && introT >= 0) introT = null;
    const tIntro = introT;
    const powerTarget = tIntro === null ? 1 : tIntro < 0 ? 0 : clamp01((tIntro - POWER_AT) / 0.3);
    power = k(power, powerTarget);
    applyLayers(still ? null : tIntro, explodeTarget);

    // Which model drives the parts: the console's (recovery chapter) or the hero's own.
    const s = sim;
    if (!s && clock - heroRateAt > 0.25) {
      heroRate = heroSim.snapshot().throughput;
      heroRateAt = clock;
    }
    const spinTarget = s ? (s.breaker === 'open' ? 0 : s.breaker === 'half-open' ? 0.9 : 1.4 + s.throughput * 0.5) : 1.4 + heroRate * 0.5;
    rotorSpeed = still ? 0 : k(rotorSpeed, spinTarget * power);
    rotorAngle += rotorSpeed * dt;
    if (rotor) rotor.rotation.y = rotorAngle;
    if (needle) {
      needleRate = k(needleRate, (s ? s.throughput : heroRate) * power);
      needle.rotation.y = -clamp01(needleRate / needleFull) * needleSweep;
    }
    if (breaker) {
      const to = !s || s.breaker === 'closed' ? -1 : s.breaker === 'open' ? 1 : 0;
      breakerAt = still ? to : approach(breakerAt, to, SMOOTH * 2.5, dt);
      breaker.rotation.y = breakerAt * breakerThrow;
    }

    const lampTarget = !s ? LAMP_OK : s.breaker === 'open' ? LAMP_DOWN : s.breaker === 'half-open' ? LAMP_PROBE : LAMP_OK;
    if (lamp) {
      lampColor.lerp(lampTarget, still ? 1 : 1 - Math.exp(-SMOOTH * 1.6 * dt));
      // Power-on: two short blinks before the lamp holds.
      let on = power;
      if (tIntro !== null && tIntro >= 0) {
        const tl = tIntro - POWER_AT;
        on = tl < 0 ? 0 : tl < 0.1 ? 1 : tl < 0.18 ? 0.15 : tl < 0.28 ? 1 : tl < 0.34 ? 0.3 : 1;
      }
      // While the breaker is open the lamp breathes with the probe countdown.
      const pulse = s && s.breaker === 'open' && !still ? 0.72 + 0.28 * Math.cos((s.probeCountdown / 1000) * Math.PI * 2) : 1;
      lamp.emissive.copy(lampColor).multiplyScalar(on * pulse);
      if (glow) {
        glow.material.color.copy(lampColor).multiplyScalar(GLOW);
        glow.material.size = glowSize * group.matrixWorld.getMaxScaleOnAxis();
        setGlow(on * pulse);
      }
      if (s && s.breaker === 'open' && !still) busy = true;
    }

    // Tokens.
    if (beads) {
      if (still) {
        beads.clear();
        pending.length = 0;
      } else if (s) {
        if (!snapshotMode) {
          snapshotMode = true;
          beads.clear();
          pending.length = 0;
          lastReceived = lastProcessed = -1;
        }
        if (lastReceived < 0 || s.received < lastReceived) lastReceived = s.received;
        if (lastProcessed < 0 || s.processed < lastProcessed) lastProcessed = s.processed;
        for (let n = Math.min(3, s.received - lastReceived); n > 0; n--) beads.receive();
        for (let n = Math.min(3, s.processed - lastProcessed); n > 0; n--) beads.send(rotorAngle);
        lastReceived = s.received;
        lastProcessed = s.processed;
      } else {
        if (snapshotMode) {
          snapshotMode = false;
          beads.clear();
          pending.length = 0;
          heroSeq = heroSim.lastSeq;
        }
        if (power > 0.5) heroTraffic(dt);
      }
      beads.update(dt, f.beadScale, rotorAngle);
    }

    // Outbox pucks: in the hero one per waiting event; in the console's run one per ten.
    const retained = !!s && s.breaker !== 'closed';
    const fill = s ? s.queued / 10 : beads ? beads.held : 0;
    for (let i = 0; i < pucks.length; i++) {
      // Leaving for the registry the outbox empties: its pucks go dark one after another
      // (the far one first), as the beads they held set off down the floor's lane.
      const on = clamp01(fill - i) * (1 - clamp01(drain * pucks.length - (pucks.length - 1 - i)));
      puckGlow[i] = k(puckGlow[i], on);
      // A lit puck is an event in the outbox: brass, brighter while the breaker holds them.
      pucks[i].emissiveIntensity = puckGlow[i] * (retained ? 1.7 : 1.1);
    }

    // Scan band: follows the world's height at once, fades in and out over a few frames.
    const scanTo = scanY === null ? 0 : 1;
    if (scanAmp !== scanTo) {
      scanAmp = still ? scanTo : approach(scanAmp, scanTo, SMOOTH * 2.5, dt);
      if (Math.abs(scanAmp - scanTo) < 1e-3) scanAmp = scanTo;
      else busy = true;
    }
    if (scanAmp > 0) {
      const size = group.matrixWorld.getMaxScaleOnAxis();
      scan.value.set(scanY ?? scan.value.x, 0.012 * size, scanAmp, 144 / size);
    } else scan.value.z = 0;

    // A layer hovered in the list glows faintly brass.
    for (const l of layers) {
      const g = hot === l.name ? 0.3 : 0;
      for (const m of l.glow) {
        if (m.emissiveIntensity !== g) {
          m.emissiveIntensity = k(m.emissiveIntensity, g);
          if (Math.abs(m.emissiveIntensity - g) < 1e-3) m.emissiveIntensity = g;
          else busy = true;
        }
      }
    }

    // A slow drift and a touch of turn toward the cursor, only once the instrument is powered.
    const live = still ? 0 : power;
    model.rotation.y = live * (f.pointerX * 0.09 + 0.06 * Math.sin((clock * Math.PI * 2) / 14));
    return busy || !!sim;
  }

  // ---------------------------------------------------------------- DOM callouts
  const anchor = new Vector3();
  const tmp = new Vector3();
  const pts: { l: Layer; x: number; y: number }[] = [];
  let shown = -1;
  function callouts(camera: Camera, width: number, height: number, alpha: number) {
    const list = o.callouts;
    if (!list) return;
    const a = alpha > 0.001 ? alpha : 0;
    if (a !== shown) {
      list.style.opacity = a.toFixed(3);
      shown = a;
    }
    if (!a) return;
    let col = 0;
    pts.length = 0;
    for (const l of layers) {
      if (!l.callout) continue;
      // Right-front corner at the layer's mid-height.
      anchor.set(l.box.max.x, (l.box.min.y + l.box.max.y) / 2, l.box.max.z * 0.92);
      anchor.add(l.obj.position).add(root.position);
      anchor.applyMatrix4(model.matrixWorld);
      tmp.copy(anchor).project(camera);
      const x = (tmp.x * 0.5 + 0.5) * width;
      const y = (-tmp.y * 0.5 + 0.5) * height;
      col = Math.max(col, x);
      pts.push({ l, x, y });
    }
    col = Math.min(col + 28, width - 190);
    pts.forEach(({ l, x, y }, i) => {
      const el = l.callout!;
      const lag = (pts.length - 1 - i) * 0.08;
      const v = clamp01((a - lag) / (1 - lag * 0.5));
      el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
      el.style.setProperty('--len', `${Math.max(12, col - x).toFixed(1)}px`);
      el.style.setProperty('--a', v.toFixed(3));
      el.classList.toggle('is-hot', hot === l.name);
    });
  }

  // ---------------------------------------------------------------- api
  const api: Instrument = {
    group,
    get poster() {
      return (cachedPoster ??= solvePoster(POSTER.aspect));
    },
    top: stackTop,
    setExplode(e) {
      explodeTarget = clamp01(e);
      stagger = null;
    },
    setExplodeStaggered(t) {
      stagger = clamp01(t);
      explodeTarget = stagger; // what the opening's fast-forward and the callers' reads see
    },
    setScan(y) {
      scanY = y;
    },
    setDrain(d) {
      drain = d;
    },
    setHot(layer) {
      hot = layer;
    },
    setSim(s) {
      if (!s) lastReceived = lastProcessed = -1;
      sim = s;
    },
    start(playIntro) {
      introT = playIntro ? 0 : null;
      power = playIntro ? 0 : 1;
      if (!playIntro) applyLayers(null, explodeTarget);
    },
    hold() {
      introFrom = 1;
      introT = -1;
      power = 0;
      rotorSpeed = 0;
      beads?.clear();
      pending.length = 0;
    },
    replay() {
      introFrom = 1;
      introT = 0;
      power = 0;
      rotorSpeed = 0;
      beads?.clear();
      pending.length = 0;
      heroSeq = heroSim.lastSeq;
    },
    update,
    callouts,
    async compile(renderer, camera, scene) {
      for (const l of layers) {
        renderer.compile(l.obj, camera, scene);
        await yieldTask();
      }
    },
    dispose() {
      beads?.dispose();
      const geos = new Set<BufferGeometry>();
      root.traverse((n) => {
        const mesh = n as Mesh;
        if (!mesh.isMesh) return;
        geos.add(mesh.geometry);
        madeMats.add(mesh.material as Material);
      });
      geos.forEach((g) => g.dispose());
      madeMats.forEach((m) => m.dispose());
      mask?.dispose();
      // detail is shared and cached across all models.
    },
  };
  // With ?qa the capture scripts can pose the instrument directly (as the world exposes __world).
  if (new URLSearchParams(location.search).has('qa')) (window as unknown as { __instrument: Instrument }).__instrument = api;
  return api;
}
