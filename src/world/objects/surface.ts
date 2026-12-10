import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { EMPH_GLSL, registerPresence } from './common';

/*
 * Baked surfacing for the Blender-built objects (the console, the flip clock), the same recipe the
 * bench instrument uses in src/scene.ts (blender/README.md, "Surfacing"):
 *
 *   - one baked mask per model in its only UV set: R ambient occlusion, G curvature (0.5 flat,
 *     toward 1 on convex edges, toward 0 in concave corners);
 *   - one small tiling detail map shared by every model (models/instrument/detail.webp), projected
 *     in each mesh's own space: R,G the slope of an isotropic grain, B the slope across brushed
 *     streaks.
 *
 * A GLB material is surfaced by its name: the part before "_" is the finish, "_turned..." asks
 * for lathe marks round the axis in the material's `turn` extra (mesh-local x, z), "_ribbed" for
 * strong straight ribs. The low tier keeps the standard material, the half-size mask and no
 * detail map.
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
  /** Micro-normal strength, tile size in real metres, roughness mottle. */
  detail: [number, number, number];
}

const FINISH: Record<string, Finish> = {
  // Dyed anodised aluminium: mostly metal under a sealed oxide; handled edges show bare metal.
  petrol: { kind: 'grain', coat: [0.3, 0.32], metal: 0.72, rough: 0.46, lift: 2.1, env: 1.15, edge: ['#b9c6c0', 0.5, -0.12, 0.3], cav: [0.3, 0.18], detail: [0.2, 0.032, 0.07] },
  teal: { kind: 'grain', coat: [0.25, 0.34], metal: 0.66, rough: 0.48, lift: 1.25, env: 0.9, edge: ['#c4d0ca', 0.45, -0.1, 0.3], cav: [0.3, 0.18], detail: [0.2, 0.032, 0.07] },
  // Glazed ceramic: a glassy coat with a faint orange peel, pale over edges, pooled in corners.
  porcelain: { kind: 'grain', coat: [0.85, 0.07], coatFollow: 1, env: 0.75, edge: ['#ffffff', 0.25, -0.02, 0], cav: [0.2, 0.04], detail: [0.05, 0.13, 0.03] },
  silver: { kind: 'brush', rough: 0.36, env: 0.85, edge: ['#f2f5f2', 0.45, -0.14, 0], cav: [0.4, 0.14], detail: [0.42, 0.022, 0.06] },
  // Satin, lacquered: never a mirror.
  brass: { kind: 'brush', coat: [0.22, 0.3], coatFollow: 0.4, rough: 0.42, env: 1.0, edge: ['#f0dfae', 0.4, -0.1, 0], cav: [0.45, 0.12], detail: [0.45, 0.022, 0.05] },
  rubber: { kind: 'flat', rough: 0.85, env: 0.3, edge: ['#2a3a3a', 0.2, 0, 0], cav: [0.3, 0], detail: [0, 1, 0] },
};
/** Variants that are not "turned": the finish they start from and what changes. */
const VARIANT: Record<string, Partial<Finish>> = {
  // An anti-slip mat: matt rubber with moulded ribs.
  rubber_ribbed: { kind: 'brush', rough: 0.8, env: 0.35, detail: [0.9, 0.05, 0.04] },
};

const FRAG_PARS = /* glsl */ `
uniform sampler2D uDetail;
uniform mat3 normalMatrix;
uniform vec4 uEdge;
uniform vec2 uEdgeRM;
uniform vec2 uCav;
uniform vec3 uDetailK;
uniform vec2 uAxis;
uniform float uCoatFollow;
uniform float uHold;
uniform float uHere;
uniform vec3 uHereRoom;
varying vec3 vObjPos;
varying vec3 vObjN;
float iAo = 1.0;
`;

/** After the roughness and metalness factors: read the mask once and let it shape the surface. */
const FRAG_SURFACE = /* glsl */ `
#ifdef USE_AOMAP
	vec3 iMask = texture2D( aoMap, vAoMapUv ).rgb;
	iAo = iMask.r;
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
	// is at the back; its derivatives come from whichever branch is away from its seam.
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
		reflectedLight.indirectSpecular *= mix( computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness ), ambientOcclusion, 0.65 );
	#endif
#endif
`;

export interface SurfaceOptions {
  /** Site base ('/' or import.meta.env.BASE_URL). */
  base: string;
  /** The model's name: models/<asset>.glb and models/<asset>/mask-2k.webp, mask-1k.webp. */
  asset: string;
  quality: 'low' | 'high';
  /** Model units per real metre (the console is built ten times real size). */
  scale: number;
  /** Grey-to-colour emphasis shared by the object's materials. */
  emphasis?: { value: number };
  /** Hold a finish's radiance at this level (hue kept), so only lights bloom beside it. */
  hold?(finish: string): number | undefined;
  /** Base colour multiplier per finish, on top of the finish's own. */
  tint?: Record<string, number>;
}

export interface Surface {
  /** The model, already wearing its finishes. Materials without one (screens, lamps) keep the GLB's. */
  scene: THREE.Group;
  /** Every material and texture this made (the caller's own are its own). */
  dispose(): void;
}

let sharedGltfLoader: GLTFLoader | null = null;
let meshoptWorkersActive = false;
const sharedTexLoader = new THREE.TextureLoader();
const detailCache = new Map<string, Promise<THREE.Texture | null>>();

export function getSharedGLTFLoader(): GLTFLoader {
  if (!meshoptWorkersActive && typeof Worker === 'function') {
    try {
      const threads = Math.min(2, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
      MeshoptDecoder.useWorkers(threads);
      meshoptWorkersActive = true;
    } catch {
      // Fall back to main-thread WASM if blob workers are blocked by environment/CSP.
    }
  }
  if (!sharedGltfLoader) sharedGltfLoader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  return sharedGltfLoader;
}

export interface BitmapTextureOptions {
  flipY?: boolean;
  tile?: boolean;
  clamp?: boolean;
  aniso?: number;
}

/**
 * Decodes a data texture off the main thread via createImageBitmap() and immediately closes the
 * CPU ImageBitmap backing store once WebGL finishes uploading it to VRAM.
 */
export async function loadBitmapTexture(url: string, opts: BitmapTextureOptions = {}): Promise<THREE.Texture | null> {
  const { flipY = false, tile = false, clamp = false, aniso = 1 } = opts;
  if (typeof createImageBitmap === 'function' && typeof fetch === 'function') {
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      const blob = await res.blob();
      const bitmap = await createImageBitmap(blob, {
        imageOrientation: flipY ? 'flipY' : 'none',
        premultiplyAlpha: 'none',
        colorSpaceConversion: 'none',
      });
      let closed = false;
      const closeBitmap = () => {
        if (closed) return;
        closed = true;
        bitmap.close();
      };
      const t = new THREE.Texture(bitmap);
      t.flipY = false; // orientation already baked into the ImageBitmap
      t.colorSpace = THREE.NoColorSpace;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.anisotropy = aniso;
      if (tile) t.wrapS = t.wrapT = THREE.RepeatWrapping;
      else if (clamp) t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      t.needsUpdate = true;
      t.onUpdate = () => {
        t.onUpdate = null;
        closeBitmap();
      };
      t.addEventListener('dispose', closeBitmap);
      return t;
    } catch {
      // Fall through to TextureLoader if createImageBitmap rejects or is unavailable.
    }
  }
  return sharedTexLoader
    .loadAsync(url)
    .then((t) => {
      t.flipY = flipY;
      t.colorSpace = THREE.NoColorSpace;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.anisotropy = aniso;
      if (tile) t.wrapS = t.wrapT = THREE.RepeatWrapping;
      else if (clamp) t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      return t as THREE.Texture;
    })
    .catch(() => null);
}

const loadData = (url: string, tile: boolean, aniso: number) => loadBitmapTexture(url, { flipY: false, tile, aniso });

/** Disposes cached shared detail textures and stops Meshopt decoder workers on world teardown. */
export function resetSharedAssetCaches(): void {
  const entries = [...detailCache.values()];
  detailCache.clear();
  for (const p of entries) {
    void p.then((t) => t?.dispose());
  }
  if (meshoptWorkersActive) {
    meshoptWorkersActive = false;
    try {
      MeshoptDecoder.useWorkers(0);
    } catch {
      // ignore
    }
  }
}

/** Loads and caches the shared tiling detail texture once across all models. */
export function getSharedDetail(base: string, high: boolean): Promise<THREE.Texture | null> {
  if (!high) return Promise.resolve(null);
  const url = `${base}models/instrument/detail.webp`;
  let p = detailCache.get(url);
  if (!p) {
    p = loadData(url, true, 4).then((t) => {
      if (!t && detailCache.get(url) === p) detailCache.delete(url);
      return t;
    });
    detailCache.set(url, p);
  }
  return p;
}

const DEFAULT_ROOM = new THREE.Color('#0b1f20');
const END_BRACE = /\}\s*$/;

/**
 * Load a Blender-built model (meshopt-compressed) with its mask and the shared detail map, and
 * replace every GLB material that names a finish. Without the textures the model still draws,
 * with flat factors.
 */
export async function loadSurfaced(o: SurfaceOptions): Promise<Surface> {
  const high = o.quality === 'high';
  const dir = `${o.base}models/`;
  const [gltf, mask, detail] = await Promise.all([
    getSharedGLTFLoader().loadAsync(`${dir}${o.asset}.glb`),
    loadData(`${dir}${o.asset}/${high ? 'mask-2k' : 'mask-1k'}.webp`, false, high ? 4 : 1),
    getSharedDetail(o.base, high),
  ]);

  const made: THREE.Material[] = [];
  const wear = new THREE.Color();
  const finish = (src: THREE.MeshStandardMaterial): THREE.Material | null => {
    const name = (src.name || '').replace(/\.\d+$/, '');
    const [base, variant] = name.split('_');
    if (base === 'glass') {
      // Clear glass: only what it reflects is drawn, added over what is behind it.
      const m = new THREE.MeshStandardMaterial({ name, color: 0x000000, roughness: 0.05, metalness: 0, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false });
      m.envMapIntensity = 0.32;
      return m;
    }
    if (base === 'ink' || base === 'mark') {
      // Prints sit a hair above their face (a constant bias: a slope-scaled one would pull an
      // edge-on face through whatever is in front of it).
      const m = new THREE.MeshStandardMaterial({ name, color: src.color.clone(), roughness: src.roughness, metalness: src.metalness, polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: -4 });
      if (mask) m.aoMap = mask; // the neutral texel: keeps them in the same shader family
      shade(m, 'flat', false, { ...FINISH.rubber, edge: ['#000000', 0, 0, 0], cav: [0, 0] }, base);
      return m;
    }
    const f0 = FINISH[base];
    if (!f0) return null;
    const f: Finish = { ...f0, ...(VARIANT[name] ?? {}) };
    const params = {
      name,
      color: src.color.clone().multiplyScalar((f.lift ?? 1) * (o.tint?.[base] ?? 1)),
      metalness: f.metal ?? src.metalness,
      roughness: f.rough ?? src.roughness,
    };
    const m = f.coat && high ? new THREE.MeshPhysicalMaterial({ ...params, clearcoat: f.coat[0], clearcoatRoughness: f.coat[1] }) : new THREE.MeshStandardMaterial(params);
    m.envMapIntensity = f.env;
    if (mask) m.aoMap = mask;
    const turned = !!variant && variant.startsWith('turned');
    const kind: Kind = !detail || f.kind === 'flat' ? 'flat' : turned ? 'turn' : f.kind;
    shade(m, kind, !!detail && kind !== 'flat', f, base, turned ? (src.userData.turn as number[] | undefined) : undefined);
    return m;
  };

  /** One onBeforeCompile per material: mask, micro-surface, emphasis, radiance hold, presence. */
  const defaultEmphasis = { value: 1 };
  function shade(m: THREE.MeshStandardMaterial, kind: Kind, micro: boolean, f: Finish, base: string, turn?: number[]) {
    const limit = o.hold?.(base);
    wear.set(f.edge[0]);
    const uniforms: Record<string, THREE.IUniform> = {
      uDetail: { value: detail },
      uEdge: { value: [wear.r, wear.g, wear.b, f.edge[1]] },
      uEdgeRM: { value: new THREE.Vector2(f.edge[2], f.edge[3]) },
      uCav: { value: new THREE.Vector2(f.cav[0], f.cav[1]) },
      // The tile is a real size; the model may be built larger than life.
      uDetailK: { value: new THREE.Vector3(f.detail[0], 1 / (f.detail[1] * o.scale), f.detail[2]) },
      uAxis: { value: new THREE.Vector2(turn?.[0] ?? 0, turn?.[1] ?? 0) },
      uCoatFollow: { value: f.coatFollow ?? 0 },
      uHold: { value: limit === undefined ? 1e6 : limit },
      uMix: o.emphasis ?? defaultEmphasis,
      uHere: { value: 1 },
      uHereRoom: { value: DEFAULT_ROOM },
    };
    const slot = registerPresence(m, uniforms);
    m.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, uniforms);
      slot.shaders.push(sh);
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vObjPos;\nvarying vec3 vObjN;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\n\tvObjPos = position;\n\tvObjN = normal;');
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>\n${micro ? '#define I_DETAIL\n' : ''}${FRAG_PARS}${EMPH_GLSL}`)
        .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>\n${FRAG_SURFACE}`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>\n${FRAG_NORMAL[kind]}`)
        .replace(
          '#include <clearcoat_normal_fragment_maps>',
          '#include <clearcoat_normal_fragment_maps>\n#ifdef USE_CLEARCOAT\n\tclearcoatNormal = normalize( mix( clearcoatNormal, normal, uCoatFollow ) );\n#endif',
        )
        .replace('#include <aomap_fragment>', FRAG_AO)
        .replace(
          '#include <tonemapping_fragment>',
          'gl_FragColor.rgb *= uHold / max(uHold, max(gl_FragColor.r, max(gl_FragColor.g, gl_FragColor.b)));\ngl_FragColor.rgb = emph(gl_FragColor.rgb);\n#include <tonemapping_fragment>',
        )
        .replace(END_BRACE, '\tgl_FragColor.rgb = mix(uHereRoom, gl_FragColor.rgb, uHere);\n}\n');
    };
    m.customProgramCacheKey = () => `surface-${kind}-${micro ? 1 : 0}`;
  }

  const bySource = new Map<THREE.Material, THREE.Material | null>();
  gltf.scene.traverse((n) => {
    const mesh = n as THREE.Mesh;
    if (!mesh.isMesh) return;
    const src = mesh.material as THREE.MeshStandardMaterial;
    if (!bySource.has(src)) {
      const m = finish(src);
      bySource.set(src, m);
      if (m) made.push(m);
    }
    const now = bySource.get(src);
    if (!now) return;
    mesh.material = now;
    if (now.transparent) mesh.renderOrder = 2;
  });
  bySource.forEach((now, src) => now && src.dispose());

  return {
    scene: gltf.scene,
    dispose() {
      made.forEach((m) => m.dispose());
      mask?.dispose();
      // detail is shared across all models and cached for the lifetime of the page.
    },
  };
}
