import * as THREE from 'three';
import { mergeGeometries, toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { getSharedGLTFLoader, loadBitmapTexture } from './surface';
import {
  FOG_GLSL,
  PALETTE,
  additive,
  clamp01,
  damp,
  disposeTree,
  latheRing,
  lerp,
  lin,
  machined,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';

/*
 * The machine hall: the place the journey flies through. A satin petrol raised floor with inlaid
 * routing traces, rows of server racks either side of a clear nave, portal gantries the camera
 * passes under, a low base under each station object (each its own), and a soft lamp shaft
 * over each.
 *
 * Mounted at the WORLD ORIGIN, unscaled and always on: local coordinates are world coordinates
 * (metres, Y up, the journey runs toward -Z, the floor is at FLOOR_Y).
 *
 * Where things stand (keep the camera clear of them):
 * - Pods: contained-aisle pods at real size (two rows of twelve 600 x 1200 x 2200 mm racks either
 *   side of a glazed, roofed aisle: 3.6 m across, 7.2 m long, 2.5 m high: tops at y = -5.0), in
 *   six banks either side of the nave at x = +-17.5 .. 21.1, +-23.5 .. 27.1 ... +-47.5 .. 51.1,
 *   every 9 m from z = -4.9 to -255.1. Nothing of theirs is inside |x| < 17.5.
 * - Scale: a 0.9 m bollard at each corner of every gantry foot (x = 13.2 +- 1.75, z +- 2.0), a
 *   few rolling platform ladders (2.35 m) at |x| = 16.2 .. 16.3 in cross-aisles, a painted
 *   line at |x| = 16.9.
 * - Gantries: wide-flange columns 12.0 .. 13.8 m either side of the hall's axis (base plates
 *   11.55 .. 14.25, bollards at 11.45 and 14.95), clear height 22.5 m (beam underside y = +15.0,
 *   light bar underside y = +14.55, top chord y = +17.6, handrail to +18.74). A caged ladder
 *   stands 0.84 m off the nave face of the -x column (to x = -11.16), from 0.4 m up. A
 *   maintenance carriage runs under the beam of the gantry at z = -198 with a lamp on a mast:
 *   the lamp hangs at y = -1.6 and is drawn up to y = +2.6 while the camera is within 6 m of
 *   that gantry's plane (z = -197).
 * - Bases: nothing taller than 0.35 m (tops at y = -7.15); the timeline's cradle is its own.
 *   Console dais 8.6 x 6.4 m, instrument plate r 4.65, two chain plates r 2.95, projector ring
 *   r 3.5, timeline plate 3.5 x 8.9, clock plate 8.8 x 6.0; cables on the floor reach out to x = +-6.3.
 * - Lamps: a pendant over each of the seven stations (underside y = +12, stem up to the ridge)
 *   and an additive shaft from it down to the floor.
 * - Cable drops: thin verticals from the roof to floor boxes at x = +-16.4, 6.5 m before and
 *   after each station (z = station z +- 6.5).
 * - The room: walls at x = +-60 and z = +62 / -292, eaves y = +19, ridge y = +24.5, a roof truss
 *   every 12 m (bottom chord y = +18.4 .. 18.8). Nothing of the roof is below y = +18.4.
 *
 * Signals: teal = idle, brass = live (share follows setActivity), red = interrupted. Reduced
 * motion holds a composed still: nothing blinks, travels or flashes.
 */

export const FLOOR_Y = -7.5;

export interface Hall extends WorldObject {
  /** `pos`: a point on the camera path (its y is ignored); `dir`: the path direction (yaw only). */
  setGantries(list: { pos: THREE.Vector3; dir: THREE.Vector3 }[]): void;
  /** 0..1 share of live (brass) LEDs and trace pulses. */
  setActivity(a: number): void;
  /** Outage: pulses stall, a share of LEDs and pulses go red. */
  setInterrupted(on: boolean): void;
  /** Scroll speed, viewports/s: traffic on the traces runs a little faster with it. */
  setVelocity(v: number): void;
  /**
   * The floor's mirror image of what stands on it: a texture drawn from under the floor, the
   * matrix that takes a world position to its place in that texture, and a strength (0 = off).
   */
  setFloorReflection(texture: THREE.Texture | null, matrix: THREE.Matrix4 | null, strength: number): void;
}

/** The frame as the world sends it: the contract's frame plus the camera's world position. */
type HallFrame = WorldFrame & { camera?: { x: number; y: number; z: number }; probe?: boolean | 'restore' };

const MAX_GANTRIES = 10;
const NAVE = 24; // half-width the gantries' legs stay inside
const POD_NAVE = 17.5; // half-width kept clear of pods
const GANTRY_HALF = 12; // half the clear width between a gantry's legs
const GANTRY_REACH = 14.25; // half-span of its footprint (base plates)
const GANTRY_CLEAR = 22.5; // beam underside above the floor
const DEFAULT_GANTRY_Z = [-31, -78.5, -108.5, -135, -161, -198, -247]; // as the world places them
const CARRIAGE_Z = -198; // the gantry the maintenance carriage runs on (the nearest to the about station)
const CARRIAGE_LAMP_Y = -1.6; // its lamp hangs this high (5.9 m above the floor) ...
const CARRIAGE_LAMP_UP = 2.6; // ... and is drawn up to here while the camera passes under the beam
const LAMP_Y = 12; // underside of the pendant lamps (the camera stays below +7)
/* The room: side walls, a shallow gabled roof, a truss on every bay line. */
const WALL_X = 60;
const EAVE_Y = 19;
const RIDGE_Y = 24.5;
const HALL_Z0 = 62;
const HALL_Z1 = -292;
const BAY = 12;
const DROP_X = 16.4; // cable drops from the roof stand this far either side of the centre line

/* Stations: where bases, pools of light and trace branches go (world metres). */
const STAND = FLOOR_Y + 0.35; // what the floor-standing objects stand on
const HERO = { x: 0, z: 0, yaw: -0.42 };
const INSTRUMENT = { x: 0, z: -62 };
const CHAINS = { x: 0, z: -95, yaw: -0.2 };
const EMBEDDING = { x: 0, z: -122 };
const SPEED = { x: 0, z: -148 };
const TIMELINE = { x: 0, y: -4.5, z: -174, yaw: 0.15 }; // y: the hoops' axis
const ONCALL = { x: 0, z: -222, yaw: -0.25 };

/** Trace bundles: three lines either side of the nave's centre line. */
const BUS_X = 7.6;
const BUS_PITCH = 0.34;

/* ------------------------------------------------------------------------------------------ */
/* Shaders                                                                                     */
/* ------------------------------------------------------------------------------------------ */

/*
 * Lights down (the flight to the about station): the hall switches off row by row, a roof bay
 * at a time, from the far end toward the camera. `uDusk` is the journey position past the
 * experience station (0 at v <= 7, 1 at v >= 8): a pure function of it, so scrolling back
 * relights the hall the same way. A row's lamps stutter for a moment as they go (never in the
 * calm version: `uStut` is 0 there). The rack LEDs are not lamps: they stay on.
 */
const LAMP_LOW = 0.08;
const lampOff = (row: number) => 0.1 + 0.72 * clamp01((HALL_Z1 + (row + 0.5) * BAY + 262) / 100);
/** The lamp level of the row over `z` (1 lit .. 0.08 dark): the twin of hallLamp() in GLSL. */
function lampLevel(z: number, dusk: number, t: number, stutter: boolean) {
  const row = Math.floor((z - HALL_Z1) / BAY);
  const off = lampOff(row);
  if (dusk >= off) return LAMP_LOW;
  if (stutter && dusk >= off - 0.022 && (t * 31 + row * 0.37) % 1 >= 0.5) return 1 - (1 - LAMP_LOW) * 0.8;
  return 1;
}
const LAMP_GLSL = /* glsl */ `
uniform float uDusk;
uniform float uStut;
uniform float uFlick;
uniform vec3 uCarP;
uniform vec3 uCarC;
float hallLamp(float z) {
  float row = floor((z - (${HALL_Z1.toFixed(1)})) / ${BAY.toFixed(1)});
  float zr = ${HALL_Z1.toFixed(1)} + (row + 0.5) * ${BAY.toFixed(1)};
  float off = 0.1 + 0.72 * clamp((zr + 262.0) / 100.0, 0.0, 1.0);
  float gone = step(off, uDusk);
  float stut = uStut * step(off - 0.022, uDusk) * (1.0 - gone) * step(0.5, fract(uFlick * 31.0 + row * 0.37));
  return 1.0 - ${(1 - LAMP_LOW).toFixed(2)} * max(gone, 0.8 * stut);
}
// The maintenance carriage's lamp: a small down-light that lights whatever it passes.
vec3 hallCar(vec3 wp, vec3 wn) {
  vec3 L = uCarP - wp;
  float d2 = dot(L, L);
  L *= inversesqrt(max(d2, 1e-4));
  float cone = smoothstep(0.8, 0.96, L.y);
  return uCarC * (max(dot(wn, L), 0.0) * cone / (1.0 + 0.03 * d2));
}
`;
/** three's light loop with a marker after the point lights (the world's alarm lamp is one). */
const LIGHTS_MARK = '#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )';
const LIGHTS_BEGIN = THREE.ShaderChunk.lights_fragment_begin.includes(LIGHTS_MARK)
  ? THREE.ShaderChunk.lights_fragment_begin.replace(
      LIGHTS_MARK,
      `vec3 hallPtD = reflectedLight.directDiffuse;\nvec3 hallPtS = reflectedLight.directSpecular;\n${LIGHTS_MARK}`,
    )
  : `vec3 hallPtD = vec3(0.0);\nvec3 hallPtS = vec3(0.0);\n${THREE.ShaderChunk.lights_fragment_begin}`;
/**
 * With the lamps down a surface loses the room's light (the environment and the key, which
 * stand in for the hall's own lamps) but keeps point lights: the alarm lamp relights it.
 */
const lampEnd = (level: string, car: string | null, dim = 0.22) => /* glsl */ `
  {
    float hallK = mix(${dim.toFixed(2)}, 1.0, clamp(${level}, 0.0, 1.0));
    reflectedLight.directDiffuse = hallPtD + (reflectedLight.directDiffuse - hallPtD) * hallK;
    reflectedLight.directSpecular = hallPtS + (reflectedLight.directSpecular - hallPtS) * hallK;
    reflectedLight.indirectDiffuse *= hallK;
    reflectedLight.indirectSpecular *= hallK;
    #ifdef USE_CLEARCOAT
    clearcoatSpecularIndirect *= hallK;
    #endif
    ${car ? `reflectedLight.directDiffuse += hallCar(${car}, normalize((vec4(normal, 0.0) * viewMatrix).xyz)) * material.diffuseContribution;` : ''}
  }
`;
type Shader = { uniforms: Record<string, THREE.IUniform>; vertexShader: string; fragmentShader: string };
/**
 * Gives a lit material the hall's lamp level (varying vHallLamp, by vertex or, for instanced
 * things that switch as one, by the instance's origin) and the carriage's light.
 */
function lampPatch(s: Shader, U: Record<string, THREE.IUniform>, origin = false) {
  Object.assign(s.uniforms, U);
  const pars = `#include <common>\n${LAMP_GLSL}\nvarying float vHallLamp;\nvarying vec3 vHallWp;`;
  s.vertexShader = s.vertexShader.replace('#include <common>', pars).replace(
    '#include <project_vertex>',
    `#include <project_vertex>
  {
    vec4 hallWp = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
    hallWp = instanceMatrix * hallWp;
    #endif
    hallWp = modelMatrix * hallWp;
    vHallWp = hallWp.xyz;
    #ifdef USE_INSTANCING
    vHallLamp = hallLamp(${origin ? '(modelMatrix * instanceMatrix[3]).z' : 'hallWp.z'});
    #else
    vHallLamp = hallLamp(hallWp.z);
    #endif
  }`,
  );
  s.fragmentShader = s.fragmentShader
    .replace('#include <common>', pars)
    .replace('#include <lights_fragment_begin>', LIGHTS_BEGIN)
    .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>\n${lampEnd('vHallLamp', 'vHallWp')}`);
}
/** The same for an unlit (basic) material: its colour is its light. */
function lampPatchBasic(m: THREE.Material, U: Record<string, THREE.IUniform>, key: string, origin = false) {
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, U);
    s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>\n${LAMP_GLSL}\nvarying float vHallLamp;`).replace(
      '#include <project_vertex>',
      `#include <project_vertex>
  {
    vec4 hallWp = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
    hallWp = instanceMatrix * hallWp;
    vHallLamp = hallLamp(${origin ? '(modelMatrix * instanceMatrix[3]).z' : '(modelMatrix * hallWp).z'});
    #else
    vHallLamp = hallLamp((modelMatrix * hallWp).z);
    #endif
  }`,
    );
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vHallLamp;')
      .replace('#include <color_fragment>', '#include <color_fragment>\ndiffuseColor.rgb *= vHallLamp;');
  };
  m.customProgramCacheKey = () => key;
}

const NB = 7; // trace branches
const NL = 7; // lamp pools

const FLOOR_PARS = /* glsl */ `
varying vec3 vHallW;
uniform float uClock;
uniform float uLive;
uniform float uCut;
uniform vec3 uTraceTeal;
uniform vec3 uTraceBrass;
uniform vec3 uPulse;
uniform vec3 uPulseCut;
uniform vec3 uLampCol;
uniform vec3 uRowCol;
uniform vec3 uMarkCol;
uniform vec3 uSkyCol;
uniform sampler2D uFloorMap;
uniform sampler2D uRefl;
uniform mat4 uReflM;
uniform float uReflK;
uniform sampler2D uTileN;
uniform sampler2D uTileM;
uniform vec4 uFloorMapR; // x0, z0, 1 / (x1 - x0), 1 / (z0 - z1)
uniform vec4 uBr[${NB}];
uniform vec4 uPool[${NL}];
uniform vec4 uGanA[${MAX_GANTRIES}];
uniform vec4 uGanB[${MAX_GANTRIES}];
${LAMP_GLSL}
// Box-filtered coverage of a line of half-width w at distance d, for a pixel footprint fw.
float hCov(float d, float w, float fw) {
  fw = max(fw, 1e-4);
  return clamp((min(d + w, 0.5 * fw) - max(d - w, -0.5 * fw)) / fw, 0.0, 1.0);
}
float hHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float hNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hHash(i), hHash(i + vec2(1.0, 0.0)), f.x), mix(hHash(i + vec2(0.0, 1.0)), hHash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float hSeg(vec2 p, vec2 a, vec2 b, out float t) {
  vec2 pa = p - a;
  vec2 ba = b - a;
  t = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
  return length(pa - ba * t);
}
// An event travelling along a trace: a sharp head and a short tail, in cells of 'period' metres.
float hPulse(float s, float lane, float speed, float period, float tail, out float cut) {
  float ph = (s - uClock * speed) / period + lane * 0.37;
  float cell = floor(ph);
  float f = fract(ph);
  float present = step(hHash(vec2(cell, lane * 7.0 + 1.0)), 0.1 + 0.62 * uLive);
  cut = step(hHash(vec2(cell + 31.0, lane * 3.0 + 5.0)), 0.55) * uCut;
  return present * exp(-(1.0 - f) * period / tail) * (1.0 - smoothstep(0.992, 1.0, f));
}
`;

/** Everything the floor draws, evaluated once after the base colour is known. */
const floorBody = (high: boolean) => /* glsl */ `
  vec2 hp = vHallW.xz;
  vec2 hfw = vec2(fwidth(vHallW.x), fwidth(vHallW.z));
  float hfm = max(hfw.x, hfw.y);
  float ax = abs(hp.x);
  // The floor is lit by its own row's lamps and, toward the row's edge, half by the next row's.
  float hallRowF = fract((hp.y - (${HALL_Z1.toFixed(1)})) / ${BAY.toFixed(1)});
  float hallLampK = mix(hallLamp(hp.y), hallLamp(hp.y + (hallRowF < 0.5 ? -${BAY.toFixed(1)} : ${BAY.toFixed(1)})), 0.5 * smoothstep(0.12, 0.5, abs(hallRowF - 0.5)));

  // Raised-floor tiles, 600 mm (the baked set tiles every 2.4 m): chamfered joints, each tile a
  // hair higher or lower and tilted its own way, pedestal screws, scuffs, and a finish that
  // differs from tile to tile (the set's own sixteen, and a hash beyond them).
  vec2 tuv = hp / 2.4;
  vec3 tileN = texture2D(uTileN, tuv).xyz * 2.0 - 1.0;
  vec3 tileM = texture2D(uTileM, tuv).xyz;
  vec2 tp = hp / 0.6;
  float tileFade = 1.0 - smoothstep(0.09, 0.4, hfm);
  vec2 th = vec2(hHash(floor(tp)), hHash(floor(tp) + 37.0)) - 0.5;
  float tv = th.x * tileFade;
  float seam = 1.0 - tileM.r;
  diffuseColor.rgb *= (1.0 + 0.09 * tv) * (0.78 + 0.44 * tileM.b) * (1.0 - 0.5 * seam);
  float hallRough = 0.05 * tv + (tileM.g - 0.5) * 0.22;
  // The floor's normal in the world: the set's (U along x, V along z) plus the tile's own lean.
  vec3 hallN = normalize(vec3(tileN.x * 1.3 + th.y * 0.0016 * tileFade, tileN.z, tileN.y * 1.3 - th.x * 0.0016 * tileFade));
  // Wear: years of trolleys have left the finish uneven, and polished the middle of the nave.
  float wear = 0.62 * hNoise(hp / 11.0) + 0.38 * hNoise(hp / 3.1 + 7.3);
  ${high ? 'wear = mix(wear, hNoise(hp / 0.7 + 3.1), 0.14 * tileFade);' : ''}
  float worn = wear - 0.5;
  diffuseColor.rgb *= 1.0 + 0.22 * worn;
  hallRough += 0.2 * worn - 0.07 * exp(-ax * ax / 40.0) * wear;

  // The routing bus: three inlaid lines either side of the nave; the inner one is brass.
  float bk = clamp(floor((ax - ${BUS_X.toFixed(2)}) / ${BUS_PITCH.toFixed(2)} + 0.5), -1.0, 1.0);
  float bd = abs(ax - ${BUS_X.toFixed(2)} - bk * ${BUS_PITCH.toFixed(2)});
  float zr = smoothstep(-268.0, -256.0, hp.y) * (1.0 - smoothstep(44.0, 54.0, hp.y));
  float line = hCov(bd, 0.035, hfw.x) * zr;
  float lane = bk + 1.0 + step(hp.x, 0.0) * 3.0;
  float brassy = step(bk, -0.5);
  float cutA;
  float pulse = hPulse(-hp.y, lane, 5.5 + 3.0 * hHash(vec2(lane, 3.0)), 31.0 + lane * 4.0, 2.6, cutA) * line;
  float cutShare = cutA;
${high ? /* glsl */ `
  // Branches: the brass line leaves the bus at 45 degrees and runs into each base, upstream
  // and downstream of it.
  float bline = 0.0;
  float xi = ${(BUS_X - BUS_PITCH).toFixed(2)};
  for (int i = 0; i < ${NB}; i++) {
    float dz = hp.y - uBr[i].x;
    float q = abs(dz);
    if (q < 4.6 && ax < xi + 0.2) {
      float h = hp.x < 0.0 ? uBr[i].z : uBr[i].y; // how far in the branch runs, +x side / -x side
      float dg = clamp(xi - h - 0.2, 0.3, 1.6);
      vec2 P = vec2(ax, q);
      vec2 A = vec2(xi, 1.2 + dg);
      vec2 B = vec2(xi - dg, 1.2);
      vec2 C = vec2(min(h, xi - dg), 1.2);
      float t1;
      float t2;
      float d1 = hSeg(P, A, B, t1);
      float d2 = hSeg(P, B, C, t2);
      float c = hCov(min(d1, d2), 0.035, hfm);
      float s = d1 < d2 ? t1 * dg * 1.414 : dg * 1.414 + t2 * (B.x - C.x);
      float dir = dz > 0.0 ? 1.0 : -1.0;
      float cutB;
      float pl = hPulse(s * dir, 20.0 + float(i) * 2.0 + dir + step(hp.x, 0.0) * 5.0, 2.6, 9.0, 1.1, cutB) * c;
      if (pl > pulse) { pulse = pl; cutShare = cutB; }
      bline = max(bline, c);
    }
  }
  brassy = bline > line ? 1.0 : brassy;
  line = max(line, bline);
` : ''}
  // The bus lines are flat bar let into the floor: a shadow groove either side, a butt joint
  // every 3 m, a countersunk screw every 600 mm.
  float inlayFade = (1.0 - smoothstep(0.012, 0.05, hfm)) * zr;
  float groove = hCov(abs(bd - 0.041), 0.006, hfw.x) * inlayFade;
  float butt = hCov(abs(fract(hp.y / 3.0 + 0.5) - 0.5) * 3.0, 0.004, hfw.y) * step(bd, 0.035) * inlayFade;
  vec2 sq = vec2(bd, (fract(hp.y / 0.6) - 0.5) * 0.6);
  float screwHead = (1.0 - smoothstep(0.009 - hfm, 0.009 + hfm, length(sq))) * inlayFade;
  diffuseColor.rgb = mix(diffuseColor.rgb, mix(uTraceTeal, uTraceBrass, brassy), line);
  diffuseColor.rgb *= (1.0 - 0.75 * groove) * (1.0 - 0.6 * butt) * (1.0 - 0.45 * screwHead);
  float hallMetal = line;
  // Painted marks, worn by years of trolleys: the line the pods' doors swing to, either side of
  // the nave, and a tick at every cross-aisle.
  {
    float zin = step(-257.5, hp.y) * step(hp.y, -3.5);
    float cz = abs(fract((hp.y + 13.0) / 9.0 + 0.5) - 0.5) * 9.0;
    float mark = max(hCov(abs(ax - 16.9), 0.045, hfw.x), hCov(cz, 0.045, hfw.y) * step(16.9, ax) * step(ax, 17.42)) * zin;
    mark *= 0.45 + 0.55 * smoothstep(0.25, 0.6, hNoise(hp * 2.3 + 11.0));
    diffuseColor.rgb = mix(diffuseColor.rgb, uMarkCol, 0.85 * mark);
    hallRough += 0.25 * mark;
  }
  hallRough = mix(hallRough, -0.04, line);
  vec3 hallEmit = mix(uPulse, uPulseCut, cutShare) * pulse;

  // Baked occlusion (blender/build_hall.py --bake): what the racks, gantry feet, bases and walls
  // keep from the floor around them. Texels under a thing are black; the shade is its contact.
  vec4 hallMap = texture2D(uFloorMap, vec2((hp.x - uFloorMapR.x) * uFloorMapR.z, (uFloorMapR.y - hp.y) * uFloorMapR.w));
  float hallAO = mix(1.0, hallMap.r, 0.92);
  // The luminaires over the rack rows light their aisles.
  // The light the pods' glazed end doors spill on the floor (baked; stored as its square root).
  vec3 hallLight = uRowCol * (hallMap.g * hallMap.g * hallLampK);
  // The maintenance carriage's lamp, wherever it is.
  vec3 hallCarL = hallCar(vHallW, vec3(0.0, 1.0, 0.0));
  // A pool of light under each station's lamp.
  for (int i = 0; i < ${NL}; i++) {
    vec2 d = hp - uPool[i].xy;
    hallLight += uLampCol * (uPool[i].w * exp(-dot(d, d) / (uPool[i].z * uPool[i].z)));
  }
${high ? /* glsl */ `
  // A band of light under each gantry bar, and what the satin floor mirrors.
  vec3 hallMirror = vec3(0.0);
  vec3 hallV = normalize(cameraPosition - vHallW);
  vec3 hallR = reflect(-hallV, hallN);
  hallR.y = max(hallR.y, 0.02);
  for (int i = 0; i < ${MAX_GANTRIES}; i++) {
    vec2 d = hp - uGanA[i].xy;
    float dn = dot(d, uGanA[i].zw);
    float dl = dot(d, vec2(-uGanA[i].w, uGanA[i].z));
    hallLight += uGanB[i].rgb * (exp(-dn * dn / 70.0) * (1.0 - smoothstep(7.0, 15.0, abs(dl))));
    // The bar's reflection in the satin floor: follow the mirrored view ray up to the bar's
    // height and see how near the bar it passes (the blur grows with the distance travelled).
    float rt = ${(22.1).toFixed(1)} / max(hallR.y, 0.02);
    vec2 rq = hp + hallR.xz * rt - uGanA[i].xy;
    float rn = dot(rq, uGanA[i].zw);
    float rl = max(abs(dot(rq, vec2(-uGanA[i].w, uGanA[i].z))) - 10.4, 0.0);
    float blur = 0.5 + 0.06 * rt;
    hallMirror += uGanB[i].rgb * (exp(-(rn * rn + rl * rl) / (blur * blur)) * 0.5 / blur);
  }
  // The roof's light strips, mirrored the same way (ridge and two rows a side, broken at
  // every truss), dimmed by the haze the reflected ray crosses.
  {
    float rt = 29.0 / max(hallR.y, 0.03);
    vec2 rq = hp + hallR.xz * rt;
    float qa = abs(rq.x);
    float w0 = 1.3 + 0.05 * rt;
    float w1 = 0.9 + 0.05 * rt;
    float sk = exp(-qa * qa / (w0 * w0)) * 1.3 / w0 + (exp(-(qa - 21.0) * (qa - 21.0) / (w1 * w1)) + exp(-(qa - 42.0) * (qa - 42.0) / (w1 * w1))) * 0.9 / w1;
    float gap = mix(smoothstep(0.03, 0.09, abs(fract(rq.y / ${BAY.toFixed(1)}) - 0.5) - 0.38) , 0.12, clamp(0.02 * rt, 0.0, 1.0));
    sk *= 1.0 - gap;
    sk *= step(rq.y, ${HALL_Z0.toFixed(1)}) * step(${HALL_Z1.toFixed(1)}, rq.y) * hallLamp(rq.y);
    #ifdef FOG_EXP2
    sk *= exp(-fogDensity * fogDensity * rt * rt);
    #endif
    hallMirror += uSkyCol * sk;
  }
  // The carriage's lamp in the satin floor: a warm blur that travels with it.
  {
    vec3 cq = uCarP - vHallW;
    float ct = cq.y / max(hallR.y, 0.03);
    vec3 cm = hallR * ct - cq;
    float cb = 0.5 + 0.07 * ct;
    hallMirror += uCarC * (exp(-dot(cm, cm) / (cb * cb)) * 0.035 / (cb * cb));
  }
  hallEmit += (diffuseColor.rgb * hallLight + (diffuseColor.rgb * 0.7 + vec3(0.0075, 0.0062, 0.0042)) * hallCarL) * hallAO;
  // What stands on the floor is mirrored in it for real: the world draws the station's objects
  // from under the floor (setFloorReflection), and where their image is, it takes the place of
  // the analytic one above (an object stands in front of the lights it hides). The satin
  // finish blurs it, more on the rougher tiles; the tiles' lean breaks it up.
  if (uReflK > 0.0) {
    vec4 hallRc = uReflM * vec4(vHallW, 1.0);
    vec2 hallRuv = hallRc.xy / hallRc.w + hallN.xz * 0.035;
    vec4 hallPlanar = textureLod(uRefl, hallRuv, 0.9 + 3.5 * clamp(hallRough + 0.15, 0.0, 1.0));
    hallMirror = mix(hallMirror, hallPlanar.rgb * (uReflK / 2.6), clamp(hallPlanar.a, 0.0, 1.0));
  }
  float hallFres = 0.05 + 0.95 * pow(1.0 - clamp(hallV.y, 0.0, 1.0), 4.0);
  hallEmit += hallMirror * hallFres * (1.0 - 0.7 * seam) * (1.0 - 0.5 * clamp(worn * 2.0, 0.0, 1.0)) * hallAO * 2.6;
` : /* glsl */ `
  hallEmit += (diffuseColor.rgb * hallLight + (diffuseColor.rgb * 0.7 + vec3(0.0075, 0.0062, 0.0042)) * hallCarL) * hallAO;
`}
`;

/*
 * The kit's one material (pods, their fronts in relief, bollards, ladders). Geometry comes from
 * blender/build_hall.py with a glTF material per part and ambient occlusion per vertex; on load
 * the parts are merged and carry their surface as attributes (colour; metalness, roughness,
 * occlusion). TEXCOORD_0 names what the shader draws on a face: U is free, floor(1 - V) is the
 * zone (see build_pod), its fraction the second coordinate.
 */
const KIT_VERT_PARS = /* glsl */ `
varying vec3 vKitN;
attribute vec3 aSurf;
attribute float aSeed;
attribute float aCode;
varying vec2 vKitUv;
varying vec3 vSurf;
varying vec3 vPodP;
varying vec3 vPodV;
varying float vSeed;
varying float vCode;
`;
const KIT_PARS = /* glsl */ `
varying vec3 vKitN;
uniform vec3 uUp;
uniform vec3 uKPaint;
varying vec2 vKitUv;
varying vec3 vSurf;
varying vec3 vPodP;
varying vec3 vPodV;
varying float vSeed;
varying float vCode;
uniform float uTime;
uniform float uLive;
uniform float uCut;
uniform float uBlink;
uniform vec3 uLedTeal;
uniform vec3 uLedBrass;
uniform vec3 uLedRed;
uniform vec3 uKInk;
uniform vec3 uKSilver;
uniform vec3 uKBrass;
uniform vec3 uAisle;
uniform vec3 uAisleStrip;
uniform sampler2D uGlyphs;
// Stable for the small whole numbers it is fed (seeds, unit and rack numbers, a salt).
float rh(float n) {
  n = fract(n * 0.1031);
  n *= n + 33.33;
  n *= n + n;
  return fract(n);
}
`;

const KIT_HEAD = /* glsl */ `
  // (Clamped: under multisampling a varying is extrapolated at the edge of a sliver triangle,
  // and an occlusion of 300 on one sample is a flare once the bloom finds it.)
  float kMetal = clamp(vSurf.x, 0.0, 1.0);
  float kRough = clamp(vSurf.y, 0.05, 1.0);
  float kAO = clamp(vSurf.z, 0.0, 1.0);
  float kLamp = clamp(vHallLamp, 0.0, 1.0);
  vec3 kGlow = vec3(0.0);
  float kvv = 1.0 - vKitUv.y;
  float kzone = floor(kvv + 1e-3);
  float kt = clamp((kvv - kzone - 0.02) / 0.96, 0.0, 1.0);
`;
/** The gantry: its bay number painted on the web, the light of its up-lights and light bar. */
const GANTRY_BODY = /* glsl */ `
${KIT_HEAD}
  if (kzone > 7.5) {
    // Bay number: two numerals in porcelain paint, a little worn.
    float gi = floor(vKitUv.x);
    float code = floor(vCode + 0.5);
    float g = gi < 0.5 ? floor(code / 100.0) : mod(code, 100.0);
    float ink = texture2D(uGlyphs, vec2((g + fract(vKitUv.x)) / 32.0, kt)).r * step(0.02, kt) * step(kt, 0.98);
    float worn = 0.72 + 0.28 * step(0.35, rh(floor(vPodP.y * 40.0) + floor(vPodP.x * 37.0) * 53.0));
    diffuseColor.rgb = mix(diffuseColor.rgb, uKPaint, ink * worn);
    kRough = mix(kRough, 0.7, ink);
    kMetal *= 1.0 - ink;
  }
  // Painted steel: the roller leaves the sheen a little uneven.
  kRough += 0.07 * (rh(floor(vPodP.y * 3.0) + floor(vPodP.x * 5.0) * 19.0 + floor(vPodP.z * 5.0) * 7.0) - 0.5);
  kAO = mix(0.25, 1.0, kAO) * mix(0.6, 1.0, smoothstep(0.0, 0.22, vPodP.y));
  diffuseColor.rgb *= mix(0.75, 1.0, kAO);
  {
    // Washed from below by the up-light in each web channel and by the light bar under the beam.
    float colm = step(11.9, abs(vPodP.x));
    float up = colm * exp(-max(vPodP.y - 0.5, 0.0) / 3.4) * (0.16 + 0.84 * min(abs(vKitN.z), 1.0));
    float under = (1.0 - colm) * exp(-abs(vPodP.y - 22.4) / 0.9) * (0.4 + 0.6 * clamp(-vKitN.y, 0.0, 1.0));
    kGlow = uUp * ((up + 0.6 * under) * kLamp * (0.35 + 0.65 * kAO));
  }
`;
/** What the kit's shader draws on pods and props, after the vertex colour is in diffuseColor. */
const kitBody = (high: boolean) => /* glsl */ `
${KIT_HEAD}
  if (kzone > 6.5) {
    // Aisle number: ink numerals on a porcelain plate, softly lit from its edge.
    vec2 pm = vec2(vKitUv.x * 0.72, kt * 0.17);
    float gh = 0.118;
    float gw = gh * 0.5;
    float gx = (pm.x - (0.36 - 1.5 * gw)) / gw;
    float gi = floor(gx);
    float ink = 0.0;
    if (gi > -0.5 && gi < 2.5 && abs(pm.y - 0.085) < gh * 0.5) {
      float code = floor(vCode + 0.5);
      float g = gi < 0.5 ? floor(code / 10000.0) : gi < 1.5 ? mod(floor(code / 100.0), 100.0) : mod(code, 100.0);
      ink = texture2D(uGlyphs, vec2((g + fract(gx)) / 32.0, (pm.y - 0.085) / gh + 0.5)).r;
    }
    diffuseColor.rgb = mix(diffuseColor.rgb, uKInk * 0.5, ink);
    kGlow = diffuseColor.rgb * (0.32 * mix(0.35, 1.0, kLamp));
  } else if (kzone > 4.5) {
    // Glass: the lit aisle behind it. The view ray is followed into the aisle (a box 1.2 m
    // wide, the pod long) to whatever it meets: perforated floor tiles, the racks' rear doors,
    // the far door, the underside of the roof with its luminaire.
    vec3 rd = -normalize(vPodV);
    rd = mix(rd, vec3(1e-4), step(abs(rd), vec3(1e-4)));
    vec3 ro = vPodP;
    float tx = ((rd.x > 0.0 ? 0.6 : -0.6) - ro.x) / rd.x;
    float ty = ((rd.y > 0.0 ? 2.42 : 0.1) - ro.y) / rd.y;
    float tz = ((rd.z > 0.0 ? 3.6 : -3.6) - ro.z) / rd.z;
    float tm = max(min(tx, min(ty, tz)), 0.0);
    vec3 q = ro + rd * tm;
    // Light from the luminaire: a line along the aisle under the roof.
    vec2 lv = vec2(-q.x, 2.36 - q.y);
    float ll = length(lv);
    vec3 col;
    vec3 leds = vec3(0.0);
    float fwq = fwidth(q.z) + fwidth(q.y) + fwidth(q.x);
    if (ty <= tx && ty <= tz) {
      if (rd.y < 0.0) {
        // Floor: 600 mm airflow tiles.
        vec2 tq = vec2(q.x + 0.6, q.z + 3.6) / 0.6;
        vec2 td = (0.5 - abs(fract(tq) - 0.5)) * 0.6;
        float seam = 1.0 - smoothstep(0.006, 0.006 + fwq, min(td.x, td.y));
        vec2 hq = fract(tq * 12.0) - 0.5;
        float holes = (1.0 - smoothstep(0.22, 0.34, length(hq))) * (1.0 - smoothstep(0.004, 0.02, fwq));
        col = vec3(0.34, 0.4, 0.39) * (1.0 - 0.6 * seam) * (1.0 - 0.45 * mix(holes, 0.3, smoothstep(0.004, 0.02, fwq)));
        col *= (lv.y / ll) / (0.35 + ll) * 2.6;
      } else {
        // The roof from below: dark, with the luminaire.
        col = vec3(0.02, 0.035, 0.035) + uAisleStrip * (1.0 - smoothstep(0.03, 0.05 + fwq, abs(q.x)));
      }
    } else if (tx <= tz) {
      // A row's rear doors: a seam per rack, perforated sheet, a few status lights.
      float rs = (q.z + 3.6) / 0.6;
      float seam = 1.0 - smoothstep(0.012, 0.012 + fwq, (0.5 - abs(fract(rs) - 0.5)) * 0.6);
      float rim = smoothstep(0.03, 0.06, (0.5 - abs(fract(rs) - 0.5)) * 0.6);
      col = vec3(0.07, 0.115, 0.115) * (1.0 - 0.7 * seam) * (1.0 - 0.35 * rim);
      col *= (abs(lv.x) / ll) / (0.35 + ll) * 2.6 + 0.12;
      float seed2 = floor(vSeed + 0.5) + floor(rs) * 17.0 + (q.x > 0.0 ? 211.0 : 0.0);
      float un = floor((q.y - 0.2) / 0.0889);
      vec2 lq = vec2(fract(rs) * 0.6 - 0.09, (fract((q.y - 0.2) / 0.0889) - 0.5) * 0.0889);
      float on = step(0.55, rh(seed2 + un * 13.0));
      float live = step(rh(seed2 + un * 13.0 + 3.0), uLive * 0.6);
      float tw = 1.0 - 0.6 * uBlink * live * step(0.5, fract(uTime * (1.5 + 4.0 * rh(seed2 + un)) + un * 0.37));
      leds = mix(uLedTeal, uLedBrass, live) * (on * tw * (1.0 - smoothstep(0.004, 0.004 + fwq, length(lq))) * min(1.0, 0.00005 / (fwq * fwq)) * 0.6);
    } else {
      // The far door, looking out into the hall.
      float mull = 1.0 - smoothstep(0.02, 0.02 + fwq, abs(q.x));
      col = vec3(0.012, 0.03, 0.03) * (1.0 - 0.6 * mull) + vec3(0.03, 0.05, 0.05) * smoothstep(1.9, 2.4, q.y);
    }
    vec3 inside = (col * uAisle + (rd.y < 0.0 || ty > min(tx, tz) ? vec3(0.0) : vec3(0.0))) * kLamp + leds;
    // The luminaire itself, seen through the roof panels right under them.
    if (kzone < 5.5) {
      float lx = ro.x + rd.x * (0.07 / max(-rd.y, 0.12));
      inside += uAisleStrip * ((1.0 - smoothstep(0.03, 0.045 + fwq, abs(lx))) * kLamp);
    }
    diffuseColor.rgb = vec3(0.004, 0.012, 0.012);
    kGlow = inside;
    kMetal = 0.0;
    kRough = 0.07;
    kAO = 1.0;
  } else if (kzone > 3.5) {
    // Cable ladder from above: rungs every 300 mm, the cable bundles lying on them.
    float rung = (0.5 - abs(fract(vKitUv.x / 0.3) - 0.5)) * 0.3;
    float fws = fwidth(vKitUv.x) + 1e-5;
    float fade = 1.0 - smoothstep(0.03, 0.15, fws);
    float isRung = (1.0 - smoothstep(0.012, 0.012 + fws, rung)) * fade;
    float cab = abs(fract(kt * 5.0 + 0.5) - 0.5);
    float cables = (1.0 - smoothstep(0.3, 0.42, cab)) * fade;
    vec3 under = mix(uKInk * 0.5, uKInk * (0.9 + 1.4 * (0.5 - cab)), cables);
    diffuseColor.rgb = mix(mix(under, diffuseColor.rgb * 0.45, 1.0 - fade), diffuseColor.rgb, isRung);
    kMetal = mix(mix(0.0, kMetal * 0.4, 1.0 - fade), kMetal, isRung);
    kRough = mix(0.7, kRough, isRung);
    kAO *= mix(0.6, 1.0, isRung);
  } else if (kzone > 2.5) {
    // The racks' roofs: a seam between racks, the brush strip where cables enter.
    float su = vKitUv.x;
    float fws = fwidth(su) * 0.6 + 1e-5;
    float fade = 1.0 - smoothstep(0.02, 0.12, fws);
    float seam = (1.0 - smoothstep(0.004, 0.004 + fws, (0.5 - abs(fract(su) - 0.5)) * 0.6)) * fade;
    float brush = step(0.62, kt) * step(kt, 0.72) * step(0.12, fract(su)) * step(fract(su), 0.88);
    diffuseColor.rgb *= (1.0 - 0.6 * seam) * (1.0 - 0.7 * brush);
    kRough += 0.35 * brush;
    // The roof's light strips reach the tops; the fronts are lit by nothing but their own LEDs.
    kGlow = vec3(0.012, 0.03, 0.03) * kLamp;
  } else if (kzone > 0.5) {
    // Rack fronts. A 600 x 2200 mm door per rack: the slab with a gap either side, its frame,
    // the perforated panel with the equipment behind it, the status strip at eye height.
    float su = vKitUv.x;
    float rack = floor(su);
    vec2 m = vec2(fract(su) * 0.6, kt * 2.2);
    vec2 fwm = vec2(fwidth(su) * 0.6, fwidth(kvv) / 0.96 * 2.2) + 1e-5;
    float fw = max(fwm.x, fwm.y);
    float rseed = floor(vSeed + 0.5) + rack * 31.0 + (kzone > 1.5 ? 7.0 : 0.0);
    vec2 dq = min(m - vec2(0.012, 0.04), vec2(0.588, 2.188) - m);
    float slab = smoothstep(-fw, fw, min(dq.x, dq.y));
    vec2 pq = min(m - vec2(0.05, 0.085), vec2(0.55, 2.15) - m);
    float pd = min(pq.x, pq.y);
    float panel = smoothstep(-fw, fw, pd);
    float zs = 1.415;
    float strip = smoothstep(-fw, fw, min(min(m.x - 0.045, 0.555 - m.x), min(m.y - zs, zs + 0.045 - m.y)));
    panel *= 1.0 - strip;

    // Behind the sheet (64 % open), 60 mm in: the equipment. 2U modules, each its own shade.
    vec3 vd = normalize(vPodV);
    float nx = kzone > 1.5 ? -1.0 : 1.0;
    vec2 e = m - vec2(-nx * vd.z, vd.y) * (0.06 / max(nx * vd.x, 0.2));
    float uy = (e.y - 0.1) / 0.0889;
    float unit = floor(uy);
    float h = rh(rseed + unit * 13.0);
    float eqFade = 1.0 - smoothstep(0.015, 0.08, fwm.y);
    float bezel = (1.0 - smoothstep(0.005, 0.005 + fwm.y, (0.5 - abs(fract(uy) - 0.5)) * 0.0889)) * eqFade;
    float filled = step(0.2, h);
    vec3 eq = uKInk * mix(0.5, mix(0.28, 1.15, h) * (1.0 - 0.65 * bezel), eqFade);
    eq = mix(eq, uKSilver * 0.16, eqFade * filled * step(e.x, 0.075) * step(0.055, e.x));   // rack ears
    // One status light on most modules, another on some.
    float rank = rh(rseed + unit * 13.0 + 171.0);
    float cut = step(rh(rseed + unit * 13.0 + 353.0), 0.3) * uCut;
    float live = step(rank, uLive * 0.55) * (1.0 - cut);
    float flick = step(0.5, fract(uTime * (1.5 + 5.0 * rank) + rank * 10.0));
    float dip = step(0.94, fract(uTime * 0.11 + rank * 7.0));
    float beat = step(0.5, fract(uTime * 0.8 + rseed * 0.37));
    float b = mix(1.0 - 0.7 * dip * uBlink, 1.0 - 0.65 * flick * uBlink, live);
    b = mix(b, 1.0 - 0.6 * beat * uBlink, cut);
    vec2 lq = vec2(e.x - 0.105, (fract(uy) - 0.5) * 0.0889);
    float r = 0.0045;
    float led = (1.0 - smoothstep(r - fw, r + fw, length(lq))) * min(1.0, r * r / (fw * fw));
    led += (1.0 - smoothstep(r - fw, r + fw, length(lq - vec2(0.024, 0.0)))) * min(1.0, r * r / (fw * fw)) * step(0.6, rank);
    vec3 unitGlow = mix(mix(uLedTeal, uLedBrass, live), uLedRed, cut) * (led * b * filled * 0.64 * panel);
${high ? /* glsl */ `
    // The perforation itself, near enough to resolve.
    vec2 g = m / 0.009;
    g.x += 0.5 * mod(floor(g.y), 2.0);
    float hole = 1.0 - smoothstep(0.36 - fw / 0.009, 0.36 + fw / 0.009, length(fract(g) - 0.5));
    float open = mix(hole, 0.64, smoothstep(0.15, 0.6, fw / 0.009));
` : /* glsl */ `
    float open = 0.64;
`}
    vec3 sheet = diffuseColor.rgb;
    // The panel sits 6 mm back in its frame: a shade line under the top and left edges.
    float lip = (1.0 - smoothstep(0.0, 0.012 + fw, pd)) * panel;
    diffuseColor.rgb = mix(sheet, mix(sheet * 0.8, eq, open), panel) * (1.0 - 0.45 * lip);
    kRough = mix(kRough, 0.62, panel * open);
    kMetal = mix(kMetal, 0.1, panel * open);
    // The gap between doors shows the dark of the frame.
    diffuseColor.rgb *= mix(0.22, 1.0, slab);
    kAO *= mix(0.5, 1.0, slab);
    // Swing handle (a hint: the near pods have the real one over it).
    float esc = smoothstep(-fw, fw, min(min(m.x - 0.534, 0.570 - m.x), min(m.y - 0.92, 1.10 - m.y))) * (1.0 - smoothstep(0.004, 0.02, fw));
    float lever = smoothstep(-fw, fw, min(min(m.x - 0.543, 0.563 - m.x), min(m.y - 0.965, 1.085 - m.y)));
    diffuseColor.rgb = mix(diffuseColor.rgb, mix(uKSilver, uKBrass, lever), esc);
    kMetal = mix(kMetal, 1.0, esc);
    // The status strip: a dark bar with eight light pipes; their light spills on the bar.
    diffuseColor.rgb = mix(diffuseColor.rgb, uKInk * 0.6, strip);
    kRough = mix(kRough, 0.35, strip);
    float lx = (m.x - 0.059) / 0.022;
    float li = floor(lx);
    float inRow = step(-0.5, li) * step(li, 7.5);
    vec2 pb = abs(vec2((fract(lx) - 0.5) * 0.022, m.y - zs - 0.0225)) - vec2(0.0035, 0.008);
    float pdist = length(max(pb, 0.0)) - 0.002;
    float pipe = (1.0 - smoothstep(-fw, fw, pdist)) * min(1.0, 0.00018 / (fw * fw)) * inRow;
    float prank = rh(rseed + li * 17.0 + 5.0);
    float pcut = step(rh(rseed + li * 29.0 + 3.0), 0.34) * uCut;
    float plive = step(prank, 0.08 + uLive * 0.7) * (1.0 - pcut) * step(0.5, li);
    float pon = max(step(prank, 0.78), step(li, 0.5));
    float pflick = step(0.5, fract(uTime * (1.2 + 4.0 * prank) + prank * 10.0));
    float pb2 = mix(1.0, 1.0 - 0.6 * pflick * uBlink, plive);
    pb2 = mix(pb2, 1.0 - 0.6 * beat * uBlink, pcut);
    vec3 pcol = mix(mix(uLedTeal, uLedBrass, plive), uLedRed, pcut) * (pon * pb2);
    // Far away the eight pipes are one short line of light: keep its energy.
    float far = smoothstep(0.012, 0.05, fw);
    float line = strip * step(0.055, m.x) * step(m.x, 0.24) * 0.2 * min(1.0, 0.045 / fwm.y);
    vec3 avg = mix(uLedTeal, uLedBrass, 0.08 + uLive * 0.5) * 0.75;
    avg = mix(avg, uLedRed, 0.3 * uCut);
    kGlow = unitGlow + mix(pcol * pipe, avg * line, far);
    kGlow += avg * (0.012 * strip * (1.0 - far));
  }
  // Contact: whatever stands on the floor sees little but the floor at its foot.
  kAO *= mix(0.5, 1.0, smoothstep(0.0, 0.32, vPodP.y));
  diffuseColor.rgb *= mix(0.72, 1.0, kAO);
`;

const SHAFT_VERT = /* glsl */ `
${FOG_GLSL}
varying float vT;
varying float vNV;
varying float vK;
varying float vLamp;
${LAMP_GLSL}
#ifdef USE_INSTANCING
attribute float aOn; // above 0: not one of the hall's lamps (the carriage's): never switched off
#endif
void main() {
  vT = position.y;
  vec4 lp = vec4(position, 1.0);
  #ifdef USE_INSTANCING
  lp = instanceMatrix * lp;
  vLamp = aOn > 0.0 ? aOn : hallLamp((modelMatrix * instanceMatrix[3]).z);
  #else
  vLamp = hallLamp(modelMatrix[3].z);
  #endif
  vec4 mv = modelViewMatrix * lp;
  // The cone is nearly a cylinder: its normal is radial whatever the instance's scale.
  // (A vertex on the axis has no radial direction: it must give 0, not the NaN of normalising
  // nothing, which an additive pass would spread through the bloom.)
  vec3 vr = normalMatrix * vec3(position.x, 0.0, position.z);
  float vrl = length(vr);
  vNV = vrl > 1e-6 ? abs(dot(vr / vrl, normalize(-mv.xyz))) : 0.0;
  vK = fogKeep(-mv.z) * smoothstep(1.5, 9.0, length(mv.xyz));
  gl_Position = projectionMatrix * mv;
}`;

const SHAFT_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform vec4 uProf; // fade-in end, fade-out start, brightness at the base, at the top
varying float vT;
varying float vNV;
varying float vK;
varying float vLamp;
void main() {
  float a = vLamp * pow(max(vNV, 0.0), 1.7) * smoothstep(0.0, uProf.x, vT) * (1.0 - smoothstep(uProf.y, 1.0, vT)) * mix(uProf.z, uProf.w, vT) * vK;
  // A little noise below one 8-bit step keeps the long gradient from banding.
  float n = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
  gl_FragColor = vec4(max(uColor * a + n * 0.0004, 0.0), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const ROOM_VERT = /* glsl */ `
#include <common>
#include <fog_pars_vertex>
varying vec3 vRoomW;
varying vec3 vRoomN;
void main() {
  vRoomW = (modelMatrix * vec4(position, 1.0)).xyz;
  vRoomN = normal;
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

/**
 * The room's shell, unlit: what shows is the light that reaches it. The roof carries three
 * rows of soft light strips (ridge and two a side, broken at every truss) and their spill on the
 * decking; the walls are panelled between pilasters and washed by a line of light at +4 m.
 */
const ROOM_FRAG = /* glsl */ `
#include <common>
#include <fog_pars_fragment>
uniform vec3 uBase;
uniform vec3 uStrip;
uniform vec3 uWash;
${LAMP_GLSL}
varying vec3 vRoomW;
varying vec3 vRoomN;
float rLine(float d, float w, float fw) { return 1.0 - smoothstep(w - fw, w + fw, d); }
void main() {
  vec3 col;
  float bay = ${BAY.toFixed(1)};
  float lampK = hallLamp(vRoomW.z);
  float roomK = mix(0.3, 1.0, lampK);
  if (abs(vRoomN.y) > 0.5) {
    float ax = abs(vRoomW.x);
    float fwx = fwidth(vRoomW.x);
    float fwz = fwidth(vRoomW.z);
    float dz = (0.5 - abs(fract(vRoomW.z / bay) - 0.5)) * bay; // metres to the nearest truss
    float seg = smoothstep(0.7 - fwz, 0.7 + fwz, dz);
    float d1 = min(abs(ax - 21.0), abs(ax - 42.0));
    float core = max(rLine(ax, 1.3, fwx), rLine(d1, 0.9, fwx)) * seg;
    float spill = exp(-ax / 6.0) + 0.8 * exp(-d1 / 5.0);
    float rib = 0.82 + 0.18 * smoothstep(0.35, 0.65, abs(fract(ax / 1.2) - 0.5) * 2.0) * (1.0 - smoothstep(0.1, 0.5, fwx));
    // Where the roof comes down to the eaves and the end walls it sees less of the hall.
    float edge = min(${WALL_X.toFixed(1)} - ax, min(${HALL_Z0.toFixed(1)} - vRoomW.z, vRoomW.z - (${HALL_Z1.toFixed(1)})));
    float occ = 1.0 - 0.5 * exp(-max(edge, 0.0) / 1.6);
    col = uBase * rib * occ * (0.45 * roomK + 3.2 * spill * lampK) + uStrip * core * lampK;
  } else {
    float u = abs(vRoomN.x) > 0.5 ? vRoomW.z : vRoomW.x;
    float h = vRoomW.y;
    float fwu = fwidth(u);
    float fwh = fwidth(h);
    float du = (0.5 - abs(fract(u / bay) - 0.5)) * bay;         // metres to the nearest pilaster line
    float pil = rLine(du, 0.55, fwu);
    float dp = (0.5 - abs(fract(u / 3.0) - 0.5)) * 3.0;          // panel joints every 3 m
    float joint = max(rLine(dp, 0.03, fwu), rLine((0.5 - abs(fract(h / 4.5) - 0.5)) * 4.5, 0.03, fwh)) * (1.0 - smoothstep(0.04, 0.2, max(fwu, fwh)));
    float lamp = rLine(abs(h - 4.0), 0.14, fwh + 0.05) * (1.0 - pil);
    float wash = h > 4.0 ? exp(-(h - 4.0) / 6.5) : exp(-(4.0 - h) / 3.2);
    float eave = exp(-max(${EAVE_Y.toFixed(1)} - h, 0.0) / 5.0);
    float tone = (1.0 + 0.28 * pil) * (1.0 - 0.4 * joint * (1.0 - pil));
    // The end walls each have a goods door: a darker slatted leaf in a lit frame.
    float door = 0.0;
    if (abs(vRoomN.z) > 0.5) {
      vec2 dq = vec2(abs(u) - 9.0, h - ${(FLOOR_Y + 13).toFixed(1)});
      float inside = step(dq.x, 0.0) * step(dq.y, 0.0);
      float frame = rLine(abs(max(dq.x, dq.y)), 0.22, max(fwu, fwh)) * step(dq.x, 0.25) * step(dq.y, 0.25);
      float slat = 0.75 + 0.25 * step(0.5, fract(h / 0.6));
      tone = mix(tone, 0.45 * slat, inside * (1.0 - frame));
      lamp *= 1.0 - inside;
      door = frame;
    }
    // What gives the walls their size: a personnel door (1.0 x 2.1 m) with a lit sign over it in
    // every second bay of the side walls and beside each goods door, a cable tray at 3.2 m with
    // drops to the doors' switches, a skirting.
    float hf = h - (${FLOOR_Y.toFixed(1)});
    float du2 = abs(vRoomN.x) > 0.5 ? abs(fract(u / (2.0 * bay) + 0.25) - 0.5) * 2.0 * bay - 3.0 : abs(abs(u) - 12.5);
    float fwd = max(fwu, fwh);
    float pdoor = (1.0 - smoothstep(0.5 - fwd, 0.5 + fwd, abs(du2))) * (1.0 - smoothstep(2.1 - fwd, 2.1 + fwd, hf));
    float pframe = (1.0 - smoothstep(0.58 - fwd, 0.58 + fwd, abs(du2))) * (1.0 - smoothstep(2.18 - fwd, 2.18 + fwd, hf)) - pdoor;
    float psign = (1.0 - smoothstep(0.3 - fwd, 0.3 + fwd, abs(du2))) * (1.0 - smoothstep(0.07 - fwd, 0.07 + fwd, abs(hf - 2.42))) * min(1.0, 0.14 / fwd);
    float tray = (1.0 - smoothstep(0.14 - fwh, 0.14 + fwh, abs(hf - 3.2))) * (1.0 - smoothstep(0.1, 0.5, fwh));
    float skirt = 1.0 - smoothstep(0.3 - fwh, 0.3 + fwh, hf);
    tone *= (1.0 - 0.45 * pdoor) * (1.0 + 0.5 * pframe) * (1.0 - 0.4 * tray) * (1.0 - 0.3 * skirt);
    lamp += psign * 0.9;
    // Occlusion where the wall meets the floor, the roof and the next wall.
    float span = abs(vRoomN.x) > 0.5 ? min(${HALL_Z0.toFixed(1)} - u, u - (${HALL_Z1.toFixed(1)})) : ${WALL_X.toFixed(1)} - abs(u);
    float top = abs(vRoomN.x) > 0.5 ? ${EAVE_Y.toFixed(1)} : ${EAVE_Y.toFixed(1)} + ${(RIDGE_Y - EAVE_Y).toFixed(1)} * (1.0 - abs(u) / ${WALL_X.toFixed(1)});
    float occ = (1.0 - 0.62 * exp(-max(h - (${FLOOR_Y.toFixed(1)}), 0.0) / 0.9)) * (1.0 - 0.45 * exp(-max(top - h, 0.0) / 1.1)) * (1.0 - 0.45 * exp(-max(span, 0.0) / 1.5));
    col = uBase * tone * occ * (0.35 * roomK + (2.3 * wash + 0.9 * eave) * lampK) + uWash * (lamp + 0.5 * door) * lampK * mix(0.6, 1.0, occ);
  }
  // A wall seen exactly square-on (a probe camera does that; a visitor's might) can give a
  // screen-space derivative of nothing, and a line drawn with it divides nothing by nothing.
  // Such a texel takes the wall's plain tone instead of poisoning the bloom.
  if (isnan(col.r) || isnan(col.g) || isnan(col.b) || isinf(col.r) || isinf(col.g) || isinf(col.b)) col = uBase * 0.35 * roomK;
  gl_FragColor = vec4(col, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}`;

/* ------------------------------------------------------------------------------------------ */
/* Geometry helpers                                                                            */
/* ------------------------------------------------------------------------------------------ */

/** Non-indexed, position + normal only, so everything merges. */
function plain(g: THREE.BufferGeometry) {
  const n = g.index ? g.toNonIndexed() : g;
  if (n !== g) g.dispose();
  n.deleteAttribute('uv');
  return n;
}

/** Rounded rectangle outline, counter-clockwise, centred. */
function rrect(w: number, d: number, r: number, seg = 6) {
  const pts: THREE.Vector2[] = [];
  const hx = w / 2 - r;
  const hy = d / 2 - r;
  const corners: [number, number, number][] = [
    [hx, -hy, -Math.PI / 2],
    [hx, hy, 0],
    [-hx, hy, Math.PI / 2],
    [-hx, -hy, Math.PI],
  ];
  for (const [cx, cy, a0] of corners) {
    for (let i = 0; i <= seg; i++) {
      const a = a0 + (i / seg) * (Math.PI / 2);
      pts.push(new THREE.Vector2(cx + Math.cos(a) * r, cy + Math.sin(a) * r));
    }
  }
  return pts;
}

/** Extrude an outline (in x, z) from y0 to y1 with a small two-facet bevel top and bottom. */
function extrudeY(outline: THREE.Vector2[], y0: number, y1: number, bevel: number, holes: THREE.Vector2[][] = []) {
  const shape = new THREE.Shape(outline);
  for (const h of holes) shape.holes.push(new THREE.Path(h));
  const b = Math.min(bevel, (y1 - y0) * 0.45);
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: y1 - y0 - 2 * b,
    steps: 1,
    bevelEnabled: b > 0,
    bevelThickness: b,
    bevelSize: b,
    bevelOffset: -b,
    bevelSegments: 2,
  });
  g.rotateX(-Math.PI / 2);
  g.translate(0, y0 + b, 0);
  // Round corners shade smooth; faces and bevel facets stay flat.
  return plain(toCreasedNormals(g, 0.33));
}

/** A machined slab: rounded rectangle w x d (x, z), centred at (cx, cz). */
function slab(w: number, d: number, y0: number, y1: number, r: number, cx = 0, cz = 0, bevel = 0.05) {
  return extrudeY(rrect(w, d, r), y0, y1, bevel).translate(cx, 0, cz);
}

/** A turned drum of radius r from y0 to y1 with filleted edges (flat faces stay flat). */
function drum(r: number, y0: number, y1: number, f = 0.06, inner = 0, seg = 72) {
  const pts: THREE.Vector2[] = [];
  const e = 0.004;
  const arc = (cx: number, cy: number, a0: number) => {
    for (let i = 0; i <= 3; i++) {
      const a = a0 + (i / 3) * (Math.PI / 2);
      pts.push(new THREE.Vector2(cx + Math.cos(a) * f, cy + Math.sin(a) * f));
    }
  };
  pts.push(new THREE.Vector2(Math.max(inner, r - 0.6), y0));
  pts.push(new THREE.Vector2(r - f - e, y0));
  arc(r - f, y0 + f, -Math.PI / 2);
  pts.push(new THREE.Vector2(r, y0 + f + e), new THREE.Vector2(r, y1 - f - e));
  arc(r - f, y1 - f, 0);
  pts.push(new THREE.Vector2(r - f - e, y1), new THREE.Vector2(inner, y1));
  return plain(new THREE.LatheGeometry(pts, seg));
}

/** A flat inlay strip lying on a surface at height y (it stands 4 mm proud). */
function strip(w: number, d: number, y: number, cx = 0, cz = 0) {
  return plain(new THREE.BoxGeometry(w, 0.012, d)).translate(cx, y - 0.002, cz);
}

/** Rectangle with 45-degree chamfered corners, counter-clockwise, centred. */
function chamfered(w: number, d: number, c: number) {
  const hx = w / 2;
  const hy = d / 2;
  return [
    [hx - c, -hy], [hx, -hy + c], [hx, hy - c], [hx - c, hy],
    [-hx + c, hy], [-hx, hy - c], [-hx, -hy + c], [-hx + c, -hy],
  ].map(([x, y]) => new THREE.Vector2(x, y));
}

/** A cable lying on the floor through the given (x, z) points; it dips into the floor at its end. */
function cable(points: [number, number][], y: number, radius: number) {
  const pts = points.map(([x, z], i) => new THREE.Vector3(x, i === points.length - 1 ? y - radius * 1.6 : y + radius * 0.9, z));
  return plain(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, false, 'centripetal'), points.length * 8, radius, 6, false));
}

/* ------------------------------------------------------------------------------------------ */
/* The hall                                                                                    */
/* ------------------------------------------------------------------------------------------ */

export async function create(opts: ObjectOptions & { base?: string }): Promise<Hall> {
  const high = opts.quality === 'high';
  const group = new THREE.Group();
  group.name = 'hall';
  group.userData.extent = 350;
  group.userData.worldSize = true;

  const base = opts.base ?? import.meta.env.BASE_URL;
  const [gltf, floorMap, tileN, tileM] = await Promise.all([
    getSharedGLTFLoader().loadAsync(`${base}models/hall.glb`),
    loadBitmapTexture(high ? `${base}models/hall/floor.webp` : `${base}models/hall/floor-low.webp`, { flipY: true, clamp: true, aniso: high ? 4 : 1 }),
    loadBitmapTexture(high ? `${base}models/hall/tile-n.webp` : `${base}models/hall/tile-n-low.webp`, { flipY: true, tile: true, aniso: high ? 8 : 2 }),
    loadBitmapTexture(high ? `${base}models/hall/tile-m.webp` : `${base}models/hall/tile-m-low.webp`, { flipY: true, tile: true, aniso: high ? 8 : 2 }),
  ]);
  if (!floorMap || !tileN || !tileM) throw new Error('hall textures failed to load');
  gltf.scene.updateMatrixWorld(true);
  /** The hall's plan, as blender/build_hall.py laid it out (and baked the floor map from). */
  const plan = JSON.parse(String(gltf.scene.getObjectByName('layout')?.userData.layout ?? 'null')) as {
    pods: [number, number, number, number, number][]; // x, z, seed, aisle number glyphs, on the low tier
    glyphs: string;
    bollards: [number, number][]; // x, z
    ladders: [number, number, number][]; // x, z, yaw
    floorMap: { x0: number; x1: number; z0: number; z1: number };
  } | null;
  if (!plan) throw new Error('hall.glb has no layout');
  const FM = plan.floorMap;
  // The kit's surfaces by glTF material name: colour (linear), metalness, roughness.
  const SURF: Record<string, [THREE.Color, number, number]> = {
    petrol: [lin(PALETTE.petrol, 1.25), 0.45, 0.46],
    ink: [lin(PALETTE.ink, 0.75), 0, 0.62],
    silver: [lin(PALETTE.silver, 0.5), 1, 0.42],
    brass: [lin(PALETTE.brass, 0.72), 1, 0.4],
    porcelain: [lin(PALETTE.porcelain, 0.78), 0, 0.42],
    glass: [lin(PALETTE.petrol, 0.4), 0, 0.08],
    teal: [lin(PALETTE.teal, 1), 0.35, 0.45],
  };
  /**
   * A kit node as one geometry: position, normal, uv, colour and aSurf (metalness, roughness,
   * occlusion). `pick` chooses among its glTF materials; `surf` overrides their surfaces.
   */
  const kit = (node: string, pick: (material: string) => boolean = () => true, surf: typeof SURF = SURF) => {
    const parts: THREE.BufferGeometry[] = [];
    const root = gltf.scene.getObjectByName(node);
    if (!root) throw new Error(`hall.glb has no node "${node}"`);
    root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      const name = (m.material as THREE.Material).name;
      if (!pick(name)) return;
      const [c, metal, rough] = surf[name] ?? SURF[name] ?? SURF.petrol;
      const src = m.geometry;
      const P = src.getAttribute('position');
      const N = src.getAttribute('normal');
      const U = src.getAttribute('uv');
      const ao = src.getAttribute('color');
      const n = P.count;
      // The file stores normals and occlusion as bytes: unpack to plain floats, so parts merge.
      const position = new Float32Array(n * 3);
      const normal = new Float32Array(n * 3);
      const uv = new Float32Array(n * 2);
      const col = new Float32Array(n * 3);
      const srf = new Float32Array(n * 3);
      const pArr = !(P as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute && P.array instanceof Float32Array ? P.array : null;
      const uArr = U && !(U as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute && U.array instanceof Float32Array ? U.array : null;
      if (pArr) position.set(pArr.subarray(0, n * 3));
      if (uArr) uv.set(uArr.subarray(0, n * 2));
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        const i2 = i * 2;
        if (!pArr) {
          position[i3] = P.getX(i);
          position[i3 + 1] = P.getY(i);
          position[i3 + 2] = P.getZ(i);
        }
        const nx = N.getX(i);
        const ny = N.getY(i);
        const nz = N.getZ(i);
        const l = Math.hypot(nx, ny, nz) || 1;
        normal[i3] = nx / l;
        normal[i3 + 1] = ny / l;
        normal[i3 + 2] = nz / l;
        if (!uArr) {
          uv[i2] = U ? U.getX(i) : 0.5;
          uv[i2 + 1] = U ? U.getY(i) : 0.5;
        }
        col[i3] = c.r;
        col[i3 + 1] = c.g;
        col[i3 + 2] = c.b;
        srf[i3] = metal;
        srf[i3 + 1] = rough;
        srf[i3 + 2] = ao ? ao.getX(i) : 1;
      }
      const g = new THREE.BufferGeometry();
      g.setIndex(new THREE.BufferAttribute(Uint32Array.from(src.getIndex()!.array), 1));
      g.setAttribute('position', new THREE.BufferAttribute(position, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
      g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
      g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      g.setAttribute('aSurf', new THREE.BufferAttribute(srf, 3));
      parts.push(g);
    });
    const merged = mergeGeometries(parts);
    parts.forEach((g) => g.dispose());
    return merged;
  };
  /** `count` copies of a kit geometry, each `dz` further along z and one unit further in U. */
  const repeat = (geo: THREE.BufferGeometry, count: number, dz: number) => {
    const copies = Array.from({ length: count }, (_, i) => {
      const g = geo.clone().translate(0, 0, dz * i);
      const uv = g.getAttribute('uv');
      for (let j = 0; j < uv.count; j++) uv.setX(j, uv.getX(j) + i);
      return g;
    });
    const merged = mergeGeometries(copies);
    copies.forEach((g) => g.dispose());
    geo.dispose();
    return merged;
  };
  /** A kit geometry and its mirror image in x, as one (lettering in zone 8 still reads forward). */
  const mirrored = (geo: THREE.BufferGeometry) => {
    const m = geo.clone();
    const P = m.getAttribute('position');
    const N = m.getAttribute('normal');
    const U = m.getAttribute('uv');
    for (let i = 0; i < P.count; i++) {
      P.setX(i, -P.getX(i));
      N.setX(i, -N.getX(i));
      if (Math.floor(1 - U.getY(i) + 1e-3) === 8) U.setX(i, 2 - U.getX(i));
    }
    const idx = m.getIndex()!;
    for (let i = 0; i < idx.count; i += 3) {
      const a = idx.getX(i);
      idx.setX(i, idx.getX(i + 1));
      idx.setX(i + 1, a);
    }
    const merged = mergeGeometries([geo, m]);
    geo.dispose();
    m.dispose();
    return merged;
  };

  /* State shared by the shaders ---------------------------------------------------------------- */
  const uTime = { value: 0 };
  const uClock = { value: 61 };
  const uLive = { value: 0.3 };
  const uCut = { value: 0 };
  const uBlink = { value: opts.reduced ? 0 : 1 };
  /** Lights down (see LAMP_GLSL) and the carriage's lamp: position, colour. */
  const uDusk = { value: 0 };
  const uCarP = { value: new THREE.Vector3(0, 100, 0) };
  const uCarC = { value: lin('#f6e7c8', 0) };
  const LU: Record<string, THREE.IUniform> = { uDusk, uStut: uBlink, uFlick: uTime, uCarP, uCarC };

  const M = machined(opts.quality);
  const disposables: { dispose(): void }[] = [...M.all, floorMap, tileN, tileM];
  // Architecture is satin, not polished: the same petrol with a broader, quieter highlight.
  const satin = M.petrol.clone();
  satin.roughness = 0.5;
  satin.envMapIntensity = 0.6;
  if ((satin as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) {
    (satin as THREE.MeshPhysicalMaterial).clearcoat = 0.12;
    (satin as THREE.MeshPhysicalMaterial).clearcoatRoughness = 0.55;
  }
  disposables.push(satin);
  // The scene's key and rim are aimed at the station objects. On big flat architecture their
  // mirror highlights flare and bloom, so these surfaces keep only a fraction of them.
  // Keep is a uniform so hall-satin, hall-ink, and hall-inlay share one compiled shader program.
  const calm = (m: THREE.Material, _key: string, keep = 0.3, emissive = false) => {
    const uCalmKeep = { value: keep };
    m.onBeforeCompile = (s) => {
      lampPatch(s, LU);
      s.uniforms.uCalmKeep = uCalmKeep;
      s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform float uCalmKeep;');
      if (emissive) s.fragmentShader = s.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance *= mix(0.12, 1.0, vHallLamp);');
      s.fragmentShader = s.fragmentShader.replace(
        '#include <lights_fragment_end>',
        '#include <lights_fragment_end>\nreflectedLight.directSpecular *= uCalmKeep;\n#ifdef USE_CLEARCOAT\nclearcoatSpecularDirect *= uCalmKeep;\n#endif',
      );
    };
    m.customProgramCacheKey = () => (emissive ? 'hall-calm-e' : 'hall-calm');
  };
  calm(satin, 'hall-satin');
  calm(M.ink, 'hall-ink', 0.1);
  // Inlays are satin too: a line of brass, not a mirror for the lamps.
  const inlay = new THREE.MeshStandardMaterial({ color: PALETTE.brass, metalness: 1, roughness: 0.5, envMapIntensity: 0.9 });
  calm(inlay, 'hall-inlay', 0.12);
  disposables.push(inlay);


  /* Floor -------------------------------------------------------------------------------------- */
  const v4 = (x = 0, y = 0, z = 0, w = 0) => new THREE.Vector4(x, y, z, w);
  // Branches: z, then how near the centre line the brass runs on the +x and on the -x side. The
  // speed station's track owns its floor (x -4.74 .. 4.1, z -145 .. -172): branches stop short.
  const uBr = [
    v4(HERO.z, 4.2, 4.2),
    v4(INSTRUMENT.z, 4.5, 4.5),
    v4(CHAINS.z, 6.2, 6.2),
    v4(EMBEDDING.z, 3.4, 3.4),
    v4(SPEED.z - 3.2, 5.3, 5.3),
    v4(TIMELINE.z, 1.5, 5.0),
    v4(ONCALL.z, 4.3, 4.3),
  ];
  // Lamps: where each hangs, the height its shaft comes down to and the shaft's radius there.
  const lamps: { x: number; z: number; y: number; r: number }[] = [
    { x: HERO.x, z: HERO.z, y: FLOOR_Y, r: 6.4 },
    { x: INSTRUMENT.x, z: INSTRUMENT.z, y: FLOOR_Y, r: 6.0 },
    { x: CHAINS.x, z: CHAINS.z, y: FLOOR_Y, r: 7.0 },
    { x: EMBEDDING.x, z: EMBEDDING.z, y: FLOOR_Y, r: 5.4 },
    { x: SPEED.x, z: SPEED.z - 3.2, y: FLOOR_Y, r: 5.6 },
    { x: TIMELINE.x, z: TIMELINE.z, y: FLOOR_Y, r: 5.6 },
    { x: ONCALL.x, z: ONCALL.z, y: FLOOR_Y, r: 6.6 },
  ];
  const uPool = lamps.map((l) => v4(l.x, l.z, l.r * 1.15, 2.1));
  const uGanA = Array.from({ length: MAX_GANTRIES }, () => v4(0, 9999, 0, -1));
  const uGanB = Array.from({ length: MAX_GANTRIES }, () => v4());

  // The planar reflection (setFloorReflection): off until the world supplies one.
  const uRefl = { value: null as THREE.Texture | null };
  const uReflM = { value: new THREE.Matrix4() };
  const uReflK = { value: 0 };
  const floorMat = new THREE.MeshStandardMaterial({
    color: '#0c2223',
    metalness: 0.55,
    roughness: high ? 0.34 : 0.42,
    envMapIntensity: 0.9,
  });
  floorMat.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, {
      uClock,
      uLive,
      uCut,
      uTraceTeal: { value: lin(PALETTE.teal, 1.0) },
      uTraceBrass: { value: lin(PALETTE.brass, 0.42) },
      uPulse: { value: lin(PALETTE.brass, 2.5) },
      uPulseCut: { value: lin(PALETTE.red, 3.0) },
      uLampCol: { value: lin('#f4efe2', 4.5) },
      uRowCol: { value: lin(PALETTE.teal, 13).add(lin(PALETTE.porcelain, 1.0)) },
      uMarkCol: { value: lin(PALETTE.porcelain, 0.42) },
      uSkyCol: { value: lin(PALETTE.porcelain, 0.5).add(lin(PALETTE.teal, 1.6)) },
      uFloorMap: { value: floorMap },
      uRefl,
      uReflM,
      uReflK,
      uTileN: { value: tileN },
      uTileM: { value: tileM },
      uFloorMapR: { value: v4(FM.x0, FM.z0, 1 / (FM.x1 - FM.x0), 1 / (FM.z0 - FM.z1)) },
      uBr: { value: uBr },
      uPool: { value: uPool },
      uGanA: { value: uGanA },
      uGanB: { value: uGanB },
      ...LU,
    });
    s.vertexShader = s.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vHallW;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvHallW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', `#include <common>\n${FLOOR_PARS}`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${floorBody(high)}`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = clamp(roughnessFactor + hallRough, 0.08, 1.0);')
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\nnormal = normalize((viewMatrix * vec4(hallN, 0.0)).xyz);')
      .replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\nmetalnessFactor = mix(metalnessFactor, 1.0, hallMetal);')
      // The key and rim are suns: their mirror image on a satin floor would be a glare that
      // follows the camera. The floor keeps their diffuse light and the room's reflection.
      .replace('#include <lights_fragment_begin>', LIGHTS_BEGIN)
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>\nreflectedLight.directSpecular *= 0.0;\n${lampEnd('hallLampK', null)}`)
      .replace('#include <opaque_fragment>', 'outgoingLight = outgoingLight * hallAO + hallEmit;\n#include <opaque_fragment>');
  };
  floorMat.customProgramCacheKey = () => `hall-floor-${high ? 'h' : 'l'}`;
  const floorGeo = new THREE.PlaneGeometry(2 * WALL_X, HALL_Z0 - HALL_Z1).rotateX(-Math.PI / 2).translate(0, FLOOR_Y, (HALL_Z0 + HALL_Z1) / 2);
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.name = 'hall-floor';
  // Drawn after the things that stand on it, so its (costly) shader skips what they cover.
  floor.renderOrder = 1;
  group.add(floor);
  disposables.push(floorMat);

  /* Pods --------------------------------------------------------------------------------------- */
  // Contained-aisle pods at real size (24 racks each, 3.6 x 7.2 x 2.5 m), six banks either side
  // of the nave. Every pod is one instance of a shell; the banks away from the nave use a
  // plainer shell; the pods nearest the camera on the nave also get their fronts in relief.
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const pos = new THREE.Vector3();
  const scl = new THREE.Vector3();
  const yAxis = new THREE.Vector3(0, 1, 0);
  const one = new THREE.Vector3(1, 1, 1);

  // Aisle numbers: the layout's glyphs in one row of 32 x 64 px cells (white on black).
  const glyphCanvas = document.createElement('canvas');
  glyphCanvas.width = 1024;
  glyphCanvas.height = 64;
  const glyphTex = new THREE.CanvasTexture(glyphCanvas);
  glyphTex.colorSpace = THREE.NoColorSpace;
  glyphTex.wrapS = glyphTex.wrapT = THREE.ClampToEdgeWrapping;
  glyphTex.generateMipmaps = false;
  glyphTex.minFilter = THREE.LinearFilter;
  disposables.push(glyphTex);
  const paintGlyphs = () => {
    const ctx = glyphCanvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, 1024, 64);
    ctx.fillStyle = '#fff';
    ctx.font = '600 50px "IBM Plex Sans", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < plan.glyphs.length; i++) ctx.fillText(plan.glyphs[i], i * 32 + 16, 34, 30);
    glyphTex.needsUpdate = true;
  };
  paintGlyphs();
  // The page loads IBM Plex Sans; where it lands late (or never) the fallback is already drawn.
  if (typeof document !== 'undefined' && document.fonts) void document.fonts.load('600 50px "IBM Plex Sans"', plan.glyphs).then(paintGlyphs, () => undefined);

  /** A material for kit geometry: `body` is what it draws (kitBody for pods and props, GANTRY_BODY). */
  const kitMaterial = (body: string, key: string) => {
  const kitMat = new THREE.MeshStandardMaterial({ color: '#ffffff', vertexColors: true, envMapIntensity: 0.7 });
  kitMat.onBeforeCompile = (s) => {
    lampPatch(s, LU, true);
    Object.assign(s.uniforms, {
      uTime,
      uLive,
      uCut,
      uBlink,
      uLedTeal: { value: lin(PALETTE.teal, 11) },
      uLedBrass: { value: lin(PALETTE.brass, 4.2) },
      uLedRed: { value: lin(PALETTE.red, 4.2) },
      uKInk: { value: lin(PALETTE.ink, 0.75) },
      uKSilver: { value: lin(PALETTE.silver, 0.5) },
      uKBrass: { value: lin(PALETTE.brass, 0.72) },
      uAisle: { value: lin(PALETTE.teal, 4.4).add(lin(PALETTE.porcelain, 0.7)) },
      uAisleStrip: { value: lin(PALETTE.porcelain, 0.9).add(lin(PALETTE.teal, 6.5)) },
      uGlyphs: { value: glyphTex },
      uUp: { value: lin(PALETTE.teal, 1.25).add(lin(PALETTE.porcelain, 0.08)) },
      uKPaint: { value: lin(PALETTE.porcelain, 0.5) },
    });
    s.vertexShader = s.vertexShader
      .replace('#include <common>', `#include <common>\n${KIT_VERT_PARS}`)
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvKitUv = uv;\nvSurf = aSurf;\nvPodP = position;\nvKitN = normal;\nvSeed = aSeed;\nvCode = aCode;')
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
  {
    // The way to the camera in the instance's own space (its matrix is a rotation and a move).
    vec4 kw = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
    kw = instanceMatrix * kw;
    #endif
    vec3 kd = cameraPosition - (modelMatrix * kw).xyz;
    #ifdef USE_INSTANCING
    kd = kd * mat3(instanceMatrix);
    #endif
    vPodV = kd;
  }`,
      );
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', `#include <common>\n${KIT_PARS}`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${body}`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = clamp(kRough, 0.05, 1.0);')
      .replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\nmetalnessFactor = clamp(kMetal, 0.0, 1.0);')
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += clamp(kGlow, 0.0, 14.0);')
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
  // Baked occlusion: all of the room's light, most of the direct light.
  reflectedLight.indirectDiffuse *= kAO;
  reflectedLight.indirectSpecular *= kAO;
  reflectedLight.directDiffuse *= mix(1.0, kAO, 0.7);
  reflectedLight.directSpecular *= 0.3 * kAO;
  // Lit metal stays under the bloom threshold: only lamps and LEDs glow.
  reflectedLight.indirectSpecular = min(reflectedLight.indirectSpecular, vec3(0.55));
  reflectedLight.directSpecular = min(reflectedLight.directSpecular, vec3(0.45));`,
      );
  };
  kitMat.customProgramCacheKey = () => key;
  disposables.push(kitMat);
  return kitMat;
  };
  const kitMat = kitMaterial(kitBody(high), `hall-kit-${high ? 'h' : 'l'}`);

  const pods = plan.pods.filter((p) => high || p[4]);
  /**
   * Stands a kit node at each of `list` (x, z, yaw), bucketed into ~60m Z-slices with exact
   * bounding spheres and frustum culling so pods/props behind the camera are skipped in both
   * the main pass and the GTAO pass.
   */
  const standSliced = (name: string, list: { x: number; z: number; yaw?: number; seed?: number; code?: number }[], geo: THREE.BufferGeometry, noGtao = false) => {
    const SLICE = 60;
    const buckets = new Map<number, typeof list>();
    for (const item of list) {
      const bi = Math.floor((HALL_Z0 - item.z) / SLICE);
      let b = buckets.get(bi);
      if (!b) buckets.set(bi, (b = []));
      b.push(item);
    }
    let first = true;
    for (const [bi, sub] of buckets) {
      const n = sub.length;
      const g = first ? geo : new THREE.BufferGeometry();
      if (!first) {
        g.index = geo.index;
        g.setAttribute('position', geo.getAttribute('position'));
        g.setAttribute('normal', geo.getAttribute('normal'));
        g.setAttribute('uv', geo.getAttribute('uv'));
        g.setAttribute('color', geo.getAttribute('color'));
        g.setAttribute('aSurf', geo.getAttribute('aSurf'));
      }
      first = false;
      const seed = new Float32Array(n);
      const code = new Float32Array(n);
      const mesh = new THREE.InstancedMesh(g, kitMat, n);
      sub.forEach((p, i) => {
        m4.compose(pos.set(p.x, FLOOR_Y, p.z), q.setFromAxisAngle(yAxis, p.yaw ?? 0), one);
        mesh.setMatrixAt(i, m4);
        seed[i] = p.seed ?? 0;
        code[i] = p.code ?? 0;
      });
      g.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seed, 1));
      g.setAttribute('aCode', new THREE.InstancedBufferAttribute(code, 1));
      mesh.count = n;
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingSphere();
      mesh.frustumCulled = true;
      if (noGtao) mesh.userData.noGtao = true;
      mesh.name = `hall-${name}-${bi}`;
      group.add(mesh);
    }
    if (first) geo.dispose();
  };
  /** Stands a kit node as one dynamic InstancedMesh (used for pod-fronts that move with the camera). */
  const stand = (name: string, list: { x: number; z: number; yaw?: number; seed?: number; code?: number }[], geo: THREE.BufferGeometry) => {
    const n = Math.max(1, list.length);
    const mesh = new THREE.InstancedMesh(geo, kitMat, n);
    const seed = new Float32Array(n);
    const code = new Float32Array(n);
    list.forEach((p, i) => {
      m4.compose(pos.set(p.x, FLOOR_Y, p.z), q.setFromAxisAngle(yAxis, p.yaw ?? 0), one);
      mesh.setMatrixAt(i, m4);
      seed[i] = p.seed ?? 0;
      code[i] = p.code ?? 0;
    });
    geo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seed, 1));
    geo.setAttribute('aCode', new THREE.InstancedBufferAttribute(code, 1));
    mesh.count = list.length;
    mesh.instanceMatrix.needsUpdate = true;
    mesh.name = `hall-${name}`;
    mesh.frustumCulled = false;
    group.add(mesh);
    return mesh;
  };
  const FAR_X = 22; // beyond the bank on the nave
  const asPod = (p: (typeof pods)[number]) => ({ x: p[0], z: p[1], seed: p[2], code: p[3] });
  standSliced('pods', pods.filter((p) => high && Math.abs(p[0]) < FAR_X).map(asPod), kit('pod'));
  // Distant outer-aisle racks, bollards, and wall ladders sit outside 1.2m contact-AO range.
  standSliced('pods-far', pods.filter((p) => !high || Math.abs(p[0]) >= FAR_X).map(asPod), kit('podfar'), true);
  standSliced('bollards', plan.bollards.map(([x, z]) => ({ x, z })), kit('bollard'), true);
  if (high) standSliced('ladders', plan.ladders.map(([x, z, yaw]) => ({ x, z, yaw })), kit('ladder'), true);

  // Fronts in relief for the pods on the nave nearest the camera: nine a side, re-chosen when
  // the camera has moved a pod's length (the change happens some 40 m off, in the haze).
  const NEAR = high ? 9 : 0;
  const front = [-1, 1].map((side) => pods.filter((p) => Math.abs(p[0]) < POD_NAVE + 4 && Math.sign(p[0]) === side).sort((a, b) => b[1] - a[1]));
  // (The file holds one rack's front: twelve make a row, each 0.6 m further along -z.)
  const sides = NEAR ? stand('pod-fronts', Array.from({ length: NEAR * 2 }, () => ({ x: 0, z: 0 })), repeat(kit('rackfront'), 12, -0.6)) : null;
  if (sides) sides.userData.noGtao = true;
  let nearAt = NaN;
  function chooseNear(camZ: number) {
    if (!sides) return;
    const at = Math.round(camZ / 9);
    if (at === nearAt) return;
    nearAt = at;
    const seed = sides.geometry.getAttribute('aSeed') as THREE.InstancedBufferAttribute;
    let k = 0;
    front.forEach((row, si) => {
      // The pod abreast of the camera and four either side of it.
      let mid = 0;
      for (let i = 1; i < row.length; i++) if (Math.abs(row[i][1] - camZ) < Math.abs(row[mid][1] - camZ)) mid = i;
      const first = Math.max(0, Math.min(row.length - NEAR, mid - 4));
      for (let i = first; i < Math.min(row.length, first + NEAR); i++, k++) {
        const p = row[i];
        // The relief is built on the pod's +X side: on the right of the nave it is turned round
        // (where the shell's own face is zone 2, seed + 7).
        m4.compose(pos.set(p[0], FLOOR_Y, p[1]), q.setFromAxisAngle(yAxis, si === 0 ? 0 : Math.PI), one);
        sides.setMatrixAt(k, m4);
        seed.setX(k, p[2] + (si === 0 ? 0 : 7));
      }
    });
    sides.count = k;
    sides.instanceMatrix.needsUpdate = true;
    seed.needsUpdate = true;
  }
  chooseNear(0);
  // Yield between heavy kit mesh builds so the entry curtain keeps painting smoothly during boot.
  await new Promise<void>((r) => setTimeout(r, 0));

  /* Gantries ----------------------------------------------------------------------------------- */
  const barIdle = lin(PALETTE.teal, 3.2).add(lin(PALETTE.porcelain, 0.1));
  const barFlash = lin(PALETTE.brass, 2.7);
  const barMat = new THREE.MeshBasicMaterial({ color: '#ffffff' });
  disposables.push(barMat);
  // Steelwork: painted steel from the kit (the file holds half a portal and the ladder: the
  // half is mirrored here), washed from below by the up-light in each column's web channel and
  // from the light bar under the beam. The lit parts (bar diffuser, up-light lenses) are a
  // second mesh whose colour is the light.
  const STEEL: typeof SURF = { petrol: [lin(PALETTE.petrol, 1.15), 0.25, 0.52], silver: [lin(PALETTE.silver, 0.42), 1, 0.45], ink: [lin(PALETTE.ink, 0.7), 0, 0.6] };
  const frameHalf = mirrored(kit('gantry', (m) => m !== 'teal', STEEL));
  const ladderGeo = kit('gantryladder', undefined, STEEL);
  const frameGeo = mergeGeometries([frameHalf, ladderGeo]);
  frameHalf.dispose();
  ladderGeo.dispose();
  const ganCode = new Float32Array(MAX_GANTRIES);
  frameGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(MAX_GANTRIES), 1));
  frameGeo.setAttribute('aCode', new THREE.InstancedBufferAttribute(ganCode, 1));
  const steelwork = kitMaterial(GANTRY_BODY, 'hall-gantry');
  const gantryFrame = new THREE.InstancedMesh(frameGeo, steelwork, MAX_GANTRIES);
  const barGeo = mirrored(kit('gantry', (m) => m === 'teal'));
  barGeo.deleteAttribute('color');
  const gantryBars = new THREE.InstancedMesh(barGeo, barMat, MAX_GANTRIES);
  gantryFrame.name = 'hall-gantries';
  // Gantries sit between stations (never beside a subject), so skipping them in GTAO saves 70k tris/frame.
  gantryFrame.userData.noGtao = true;
  gantryBars.name = 'hall-gantry-bars';
  group.add(gantryFrame, gantryBars);
  const gantryMeshes = [gantryFrame, gantryBars];
  const barColor = new THREE.Color();
  for (let i = 0; i < MAX_GANTRIES; i++) gantryBars.setColorAt(i, barIdle);

  // Per gantry: centre x, z, unit normal (the direction of travel), flash level, last signed
  // distance of the camera to its plane.
  const gan = new Float32Array(MAX_GANTRIES * 6);
  let ganCount = 0;
  let flashing = false;
  let carGantry = -1;
  let barsDirty = true;
  function placeGantry(i: number, x: number, z: number, dx: number, dz: number) {
    const len = Math.hypot(dx, dz) || 1;
    const nx = dx / len;
    const nz = dz / len;
    // Legs stay inside the nave whatever the path does.
    const cx = Math.max(-(NAVE - GANTRY_REACH), Math.min(NAVE - GANTRY_REACH, x));
    gan.set([cx, z, nx, nz, 0, NaN], i * 6);
    ganCode[i] = i + 1; // its bay number: 01, 02 ...
    m4.compose(pos.set(cx, FLOOR_Y, z), q.setFromAxisAngle(yAxis, Math.atan2(-nx, -nz)), scl.set(1, 1, 1));
    for (const mesh of gantryMeshes) mesh.setMatrixAt(i, m4);
    gantryBars.setColorAt(i, barIdle);
    uGanA[i].set(cx, z, nx, nz);
    uGanB[i].set(barIdle.r, barIdle.g, barIdle.b, 0).multiplyScalar(0.55);
  }
  function commitGantries(n: number) {
    ganCount = Math.min(n, MAX_GANTRIES);
    for (let i = ganCount; i < MAX_GANTRIES; i++) {
      uGanA[i].set(0, 9999, 0, -1);
      uGanB[i].set(0, 0, 0, 0);
    }
    for (const mesh of gantryMeshes) {
      mesh.count = ganCount;
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingSphere();
    }
    if (gantryBars.instanceColor) gantryBars.instanceColor.needsUpdate = true;
    frameGeo.getAttribute('aCode').needsUpdate = true;
    // The maintenance carriage runs on the gantry nearest the about station, if one is there.
    carGantry = -1;
    for (let i = 0; i < ganCount; i++) if (Math.abs(gan[i * 6 + 1] - CARRIAGE_Z) < 6 && Math.abs(gan[i * 6 + 3]) > 0.99) carGantry = i;
    barsDirty = true;
  }
  DEFAULT_GANTRY_Z.forEach((z, i) => placeGantry(i, 0, z, 0, -1));
  commitGantries(DEFAULT_GANTRY_Z.length);
  await new Promise<void>((r) => setTimeout(r, 0));

  /* Bases -------------------------------------------------------------------------------------- */
  // Every station object stands on the hall floor, on a low base of its own: never a pedestal.
  type Mat = 'base' | 'brass' | 'ink';
  type Add = (mat: Mat, g: THREE.BufferGeometry) => void;
  const parts: Record<Mat, THREE.BufferGeometry[]> = { base: [], brass: [], ink: [] };
  /** Collects a station's parts, turning and moving them from station-local to world space. */
  const at = (x: number, z: number, yaw = 0): Add => (mat, g) => {
    if (yaw) g.rotateY(yaw);
    parts[mat].push(g.translate(x, 0, z));
  };
  const F = FLOOR_Y;
  const REVEAL = 0.06; // each base stands on a dark, set-back foot: a shadow line lifts it off the tiles
  /** A floor box: where a cable goes below the raised floor. */
  const floorBox = (add: Add, x: number, z: number, w = 1.0, d = 0.7) => {
    add('base', slab(w, d, F, F + 0.07, 0.08, x, z, 0.02));
    add('ink', strip(w - 0.3, d - 0.3, F + 0.075, x, z));
  };

  // Console: a low dais the width of the desk, a cable grating along its front edge and two
  // bundles of cable running off across the floor to their floor boxes.
  {
    const add = at(HERO.x, HERO.z, HERO.yaw);
    add('ink', slab(8.52, 6.32, F, F + REVEAL, 0.51, 0, 0, 0));
    add('base', slab(8.6, 6.4, F + REVEAL, F + 0.16, 0.55, 0, 0, 0.03));
    add('base', slab(7.8, 5.6, F + 0.16, STAND, 0.4, 0, 0, 0.04));
    add('ink', strip(5.6, 0.36, STAND, 0, 2.5));
    for (let i = 0; i < 28; i++) add('base', plain(new THREE.BoxGeometry(0.07, 0.02, 0.36)).translate(-2.7 + i * 0.2, STAND + 0.012, 2.5));
    for (let i = 0; i < 3; i++) {
      const o = i * 0.17;
      add('base', cable([[3.6, -2.0 - o], [4.6, -2.2 - o], [5.3, -1.2 - o * 0.6], [6.0, -1.5 - o * 0.3], [6.25, -1.5 - o * 0.3]], F, 0.055));
    }
    floorBox(add, 6.3, -1.66, 0.7, 1.0);
    for (let i = 0; i < 2; i++) {
      const o = i * 0.17;
      add('base', cable([[-3.6, -1.6 - o], [-4.5, -1.3 - o], [-5.2, -2.3 - o * 0.6], [-5.9, -2.1 - o * 0.3], [-6.15, -2.1 - o * 0.3]], F, 0.055));
    }
    floorBox(add, -6.2, -2.18, 0.7, 0.9);
  }
  // Instrument: a turned round plate with a brass ring let into it.
  {
    const add = at(INSTRUMENT.x, INSTRUMENT.z);
    add('ink', drum(4.61, F, F + REVEAL, 0.01, 4.0));
    add('base', drum(4.65, F + REVEAL, F + 0.15, 0.03, 3.9));
    add('base', drum(4.35, F + 0.15, STAND, 0.04));
    add('brass', plain(new THREE.RingGeometry(4.02, 4.09, 128).rotateX(-Math.PI / 2)).translate(0, STAND + 0.004, 0));
  }
  // Chains: a round plate under each tower, joined by a brass line let into the floor.
  {
    const add = at(CHAINS.x, CHAINS.z, CHAINS.yaw);
    for (const sx of [-1, 1]) {
      add('ink', drum(2.91, F, F + REVEAL, 0.01, 2.4).translate(sx * 3.4, 0, 0));
      add('base', drum(2.95, F + REVEAL, F + 0.15, 0.03, 2.3).translate(sx * 3.4, 0, 0));
      add('base', drum(2.72, F + 0.15, STAND, 0.04).translate(sx * 3.4, 0, 0));
      add('brass', strip(1.0, 0.07, STAND, sx * 1.22, 0));
    }
    add('brass', strip(0.94, 0.07, F + 0.004));
  }
  // Embedding: a projector ring on the floor (the cloud floats in its beam).
  {
    const add = at(EMBEDDING.x, EMBEDDING.z);
    add('base', plain(latheRing(2.42, 3.5, F, F + 0.3, 0.05, 96, false)));
    add('base', plain(latheRing(3.02, 3.36, F + 0.28, F + 0.35, 0.03, 96, false)));
    add('brass', plain(latheRing(2.5, 2.58, F + 0.28, F + 0.345, 0.02, 96, false, 2)));
    add('ink', plain(new THREE.CircleGeometry(2.44, 64).rotateX(-Math.PI / 2)).translate(0, F + 0.05, 0));
  }
  // Timeline: the drum's cast cradle is the object's own (blender/build_timeline.py); the hall
  // gives it a long low plate to stand its four levelling feet on, a brass line down its middle.
  {
    const add = at(TIMELINE.x, TIMELINE.z, TIMELINE.yaw);
    add('ink', slab(3.42, 8.82, F, F + REVEAL, 0.41, 0, 0, 0));
    add('base', slab(3.5, 8.9, F + REVEAL, F + 0.15, 0.45, 0, 0, 0.03));
    add('base', slab(3.1, 8.5, F + 0.15, STAND, 0.3, 0, 0, 0.04));
    add('brass', strip(0.07, 7.6, STAND));
  }
  // On call: a plate with cut corners and one cable duct to a floor box.
  {
    const add = at(ONCALL.x, ONCALL.z, ONCALL.yaw);
    add('ink', extrudeY(chamfered(8.72, 5.92, 0.68), F, F + REVEAL, 0));
    add('base', extrudeY(chamfered(8.8, 6.0, 0.7), F + REVEAL, F + 0.12, 0.02));
    add('base', extrudeY(chamfered(8.3, 5.5, 0.55), F + 0.12, STAND, 0.04));
    add('base', slab(2.3, 0.34, F, F + 0.08, 0.04, 5.35, 1.2, 0.02));
    floorBox(add, 6.6, 1.2, 0.8, 0.8);
  }

  // Pendant lamps: a turned housing on a stem; the lit face is drawn with the projector's lens.
  const glowParts: THREE.BufferGeometry[] = [];
  const tint = (g: THREE.BufferGeometry, c: THREE.Color) => {
    const n = g.getAttribute('position').count;
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) col.set([c.r, c.g, c.b], i * 3);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.deleteAttribute('normal');
    return g;
  };
  const lampGlow = lin('#f1eee2', 1.2);
  for (const l of lamps) {
    const add = at(l.x, l.z);
    add('base', drum(1.3, LAMP_Y, LAMP_Y + 0.5, 0.06, 0.9, 32));
    add('base', drum(1.0, LAMP_Y + 0.5, LAMP_Y + 0.66, 0.04, 0, 32));
    add('base', slab(0.2, 0.2, LAMP_Y + 0.6, RIDGE_Y - 0.1, 0.04, 0, 0, 0));
    glowParts.push(tint(plain(new THREE.CircleGeometry(1.2, 48).rotateX(Math.PI / 2)), lampGlow).translate(l.x, LAMP_Y + 0.03, l.z));
  }

  // Tops read at petrol-2 whatever the lamps are doing: the colour is half lit, half its own.
  const baseMat = new THREE.MeshStandardMaterial({
    color: PALETTE.petrol2,
    emissive: lin(PALETTE.petrol2, 0.34),
    metalness: 0.3,
    roughness: 0.5,
    envMapIntensity: 0.6,
  });
  calm(baseMat, 'hall-base', 0.1, true);
  disposables.push(baseMat);
  const baseMats: Record<Mat, THREE.Material> = { base: baseMat, brass: inlay, ink: M.ink };
  (Object.keys(parts) as Mat[]).forEach((name) => {
    const geo = mergeGeometries(parts[name]);
    parts[name].forEach((g) => g.dispose());
    const mesh = new THREE.Mesh(geo, baseMats[name]);
    mesh.name = `hall-bases-${name}`;
    mesh.receiveShadow = name !== 'ink';
    group.add(mesh);
  });

  // The projector's lens: a ring of light in the floor ring.
  const glowMat = new THREE.MeshBasicMaterial({ color: '#ffffff', vertexColors: true });
  lampPatchBasic(glowMat, LU, 'hall-glow');
  glowParts.push(
    tint(plain(new THREE.RingGeometry(2.62, 2.98, 96).rotateX(-Math.PI / 2)), lin(PALETTE.teal, 4.4).add(lin(PALETTE.porcelain, 0.14))).translate(
      EMBEDDING.x,
      F + 0.425,
      EMBEDDING.z,
    ),
  );
  const glow = new THREE.Mesh(mergeGeometries(glowParts), glowMat);
  glowParts.forEach((g) => g.dispose());
  glow.name = 'hall-lights';
  group.add(glow);
  disposables.push(glowMat);

  /* The room ----------------------------------------------------------------------------------- */
  // Walls and a shallow gabled roof: one unlit shell (see ROOM_FRAG).
  {
    const zc = (HALL_Z0 + HALL_Z1) / 2;
    const len = HALL_Z0 - HALL_Z1;
    const wallH = RIDGE_Y - FLOOR_Y;
    const slope = Math.atan2(RIDGE_Y - EAVE_Y, WALL_X);
    const run = Math.hypot(WALL_X, RIDGE_Y - EAVE_Y);
    const shell = [
      new THREE.PlaneGeometry(len, EAVE_Y - FLOOR_Y).rotateY(Math.PI / 2).translate(-WALL_X, (EAVE_Y + FLOOR_Y) / 2, zc),
      new THREE.PlaneGeometry(len, EAVE_Y - FLOOR_Y).rotateY(-Math.PI / 2).translate(WALL_X, (EAVE_Y + FLOOR_Y) / 2, zc),
      new THREE.PlaneGeometry(2 * WALL_X, wallH).translate(0, FLOOR_Y + wallH / 2, HALL_Z1),
      new THREE.PlaneGeometry(2 * WALL_X, wallH).rotateY(Math.PI).translate(0, FLOOR_Y + wallH / 2, HALL_Z0),
      new THREE.PlaneGeometry(run, len).rotateX(Math.PI / 2).rotateZ(slope).translate(-WALL_X / 2, (EAVE_Y + RIDGE_Y) / 2, zc),
      new THREE.PlaneGeometry(run, len).rotateX(Math.PI / 2).rotateZ(-slope).translate(WALL_X / 2, (EAVE_Y + RIDGE_Y) / 2, zc),
    ].map(plain);
    const roomMat = new THREE.ShaderMaterial({
      vertexShader: ROOM_VERT,
      fragmentShader: ROOM_FRAG,
      fog: true,
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uBase: { value: lin(PALETTE.petrol2, 0.5) },
          uStrip: { value: lin(PALETTE.porcelain, 0.5).add(lin(PALETTE.teal, 1.6)) },
          uWash: { value: lin(PALETTE.porcelain, 0.16).add(lin(PALETTE.teal, 1.5)) },
        },
      ]),
    });
    Object.assign(roomMat.uniforms, LU);
    const room = new THREE.Mesh(mergeGeometries(shell), roomMat);
    shell.forEach((g) => g.dispose());
    room.name = 'hall-room';
    room.renderOrder = 2;
    group.add(room);
    disposables.push(roomMat);
  }

  // Roof trusses on every bay line, each carrying the purlins of the bay behind it.
  if (high) {
    const tp: THREE.BufferGeometry[] = [];
    const bar = (x0: number, y0: number, x1: number, y1: number, t: number, d = 0.3) => {
      const g = new THREE.BoxGeometry(Math.hypot(x1 - x0, y1 - y0), t, d);
      g.rotateZ(Math.atan2(y1 - y0, x1 - x0));
      tp.push(plain(g.translate((x0 + x1) / 2, (y0 + y1) / 2, 0)));
    };
    const roofY = (x: number) => EAVE_Y + (RIDGE_Y - EAVE_Y) * (1 - Math.abs(x) / WALL_X);
    const bottom = EAVE_Y - 0.4;
    bar(-WALL_X, bottom, WALL_X, bottom, 0.4, 0.34);
    bar(-WALL_X, roofY(-WALL_X) - 0.3, 0, roofY(0) - 0.3, 0.34, 0.34);
    bar(0, roofY(0) - 0.3, WALL_X, roofY(WALL_X) - 0.3, 0.34, 0.34);
    for (let x = -50; x <= 50; x += 10) {
      bar(x, bottom, x, roofY(x) - 0.3, 0.22);
      if (x !== 0) {
        const inner = x - Math.sign(x) * 10;
        bar(x, bottom, inner, roofY(inner) - 0.3, 0.2);
      }
    }
    for (const x of [5, 13, 29, 35, 50]) {
      for (const sx of [-1, 1]) tp.push(plain(new THREE.BoxGeometry(0.24, 0.28, BAY)).translate(sx * x, roofY(x) - 0.16, -BAY / 2));
    }
    const trussGeo = mergeGeometries(tp);
    tp.forEach((g) => g.dispose());
    const n = Math.floor((HALL_Z0 - 2 - (HALL_Z1 + 4)) / BAY) + 1;
    // Slice trusses into 5 Z-buckets with frustum culling so roof bays behind the camera are skipped.
    const perSlice = 6;
    for (let s0 = 0; s0 < n; s0 += perSlice) {
      const cnt = Math.min(perSlice, n - s0);
      const trusses = new THREE.InstancedMesh(trussGeo, satin, cnt);
      for (let j = 0; j < cnt; j++) trusses.setMatrixAt(j, m4.makeTranslation(0, 0, HALL_Z0 - 2 - (s0 + j) * BAY));
      trusses.instanceMatrix.needsUpdate = true;
      trusses.computeBoundingSphere();
      trusses.frustumCulled = true;
      trusses.userData.noGtao = true;
      trusses.name = `hall-trusses-${s0}`;
      group.add(trusses);
    }
  }

  // Cable drops: a pair of cables from the roof to a floor box, before and after each station
  // on both sides: the verticals that pass in the foreground as the camera rounds a subject.
  {
    const dp: THREE.BufferGeometry[] = [];
    for (const l of lamps) {
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const x = l.x + sx * DROP_X;
          const z = l.z + sz * 6.5;
          const top = EAVE_Y + (RIDGE_Y - EAVE_Y) * (1 - Math.abs(x) / WALL_X) - 0.2;
          dp.push(plain(new THREE.CylinderGeometry(0.075, 0.075, top - FLOOR_Y, 8, 1, true)).translate(x - 0.1, (top + FLOOR_Y) / 2, z));
          dp.push(plain(new THREE.CylinderGeometry(0.055, 0.055, top - FLOOR_Y, 8, 1, true)).translate(x + 0.09, (top + FLOOR_Y) / 2, z + 0.05));
          dp.push(plain(new THREE.BoxGeometry(0.5, 0.16, 0.34)).translate(x, FLOOR_Y + 3.2, z));
          dp.push(plain(new THREE.BoxGeometry(0.5, 0.16, 0.34)).translate(x, FLOOR_Y + 9.6, z));
          dp.push(plain(new THREE.BoxGeometry(0.9, 0.12, 0.7)).translate(x, FLOOR_Y + 0.06, z));
        }
      }
    }
    // (Satin petrol, not the bases' half-lit tone: cables are not something to look at.)
    const drops = new THREE.Mesh(mergeGeometries(dp), satin);
    dp.forEach((g) => g.dispose());
    drops.name = 'hall-cable-drops';
    group.add(drops);
  }

  /* Light in the air --------------------------------------------------------------------------- */
  let shafts: THREE.InstancedMesh | null = null;
  if (high) {
    const coneGeo = new THREE.CylinderGeometry(0.19, 1, 1, 48, 6, true).translate(0, 0.5, 0);
    const shaftMat = additive({
      vertexShader: SHAFT_VERT,
      fragmentShader: SHAFT_FRAG,
      side: THREE.DoubleSide,
      fogSoft: 0.7,
      uniforms: { uColor: { value: lin(PALETTE.porcelain, 0.045) }, uProf: { value: v4(0.05, 0.985, 0.16, 1) }, ...LU },
    });
    // One more than the lamps: the last is the carriage's (placed every frame, never switched off).
    shafts = new THREE.InstancedMesh(coneGeo, shaftMat, lamps.length + 1);
    const on = new Float32Array(lamps.length + 1);
    on[lamps.length] = 0.55;
    coneGeo.setAttribute('aOn', new THREE.InstancedBufferAttribute(on, 1));
    lamps.forEach((l, i) => {
      m4.compose(pos.set(l.x, l.y, l.z), q.identity(), scl.set(l.r, LAMP_Y - l.y, l.r));
      shafts!.setMatrixAt(i, m4);
    });
    shafts.setMatrixAt(lamps.length, m4.makeScale(0, 0, 0));
    shafts.name = 'hall-lamp-shafts';
    shafts.frustumCulled = false;
    shafts.renderOrder = 3;
    group.add(shafts);

    const beamGeo = new THREE.CylinderGeometry(1.42, 1, 1, 48, 6, true).translate(0, 0.5, 0);
    const beam = new THREE.Mesh(
      beamGeo,
      additive({
        vertexShader: SHAFT_VERT,
        fragmentShader: SHAFT_FRAG,
        side: THREE.DoubleSide,
        fogSoft: 0.7,
        uniforms: { uColor: { value: lin(PALETTE.teal, 0.4) }, uProf: { value: v4(0.02, 0.22, 1, 0.2) }, ...LU },
      }),
    );
    beam.position.set(EMBEDDING.x, F + 0.43, EMBEDDING.z);
    beam.scale.set(2.8, 8.5, 2.8);
    beam.name = 'hall-projector-beam';
    beam.frustumCulled = false;
    beam.renderOrder = 3;
    group.add(beam);
  }

  /* The maintenance carriage ------------------------------------------------------------------- */
  // A trolley on the bottom chord of one gantry's beam, a mast down from it and a small warm
  // work lamp at its foot: it crosses the nave every fourteen seconds. With the hall's lamps
  // down, its pool on the floor is what moves at the about station.
  const carMat = new THREE.MeshBasicMaterial({ color: '#ffffff', vertexColors: true });
  disposables.push(carMat);
  const carriage = new THREE.Group();
  carriage.name = 'hall-carriage';
  carriage.visible = false;
  group.add(carriage);
  /** The lamp head on the mast's inner tube: it telescopes (its origin is the lamp's underside). */
  const carLamp = (() => {
    const body = lin(PALETTE.petrol2, 0.55);
    const metal = lin(PALETTE.silver, 0.1);
    const top = FLOOR_Y + GANTRY_CLEAR; // the chord's underside
    const reach = top - 0.46 - CARRIAGE_LAMP_UP; // the outer tube ends where the lamp head stops when drawn up
    const cp: THREE.BufferGeometry[] = [
      tint(plain(new THREE.BoxGeometry(1.5, 0.42, 0.72)), body).translate(0, top - 0.25, 0),
      tint(plain(new THREE.BoxGeometry(0.22, reach - 0.5, 0.22)), body).translate(0, top - 0.46 - (reach - 0.5) / 2, 0),
      tint(plain(new THREE.BoxGeometry(0.3, 0.12, 0.3)), metal).translate(0, CARRIAGE_LAMP_UP + 0.56, 0),
    ];
    for (const sx of [-0.52, 0.52]) cp.push(tint(plain(new THREE.CylinderGeometry(0.16, 0.16, 0.8, 12).rotateX(Math.PI / 2)), metal).translate(sx, top - 0.02, 0));
    const trolley = new THREE.Mesh(mergeGeometries(cp), carMat);
    cp.forEach((g) => g.dispose());
    const lp: THREE.BufferGeometry[] = [
      tint(plain(new THREE.BoxGeometry(0.12, CARRIAGE_LAMP_UP - CARRIAGE_LAMP_Y + 0.6, 0.12)), metal).translate(0, 0.36 + (CARRIAGE_LAMP_UP - CARRIAGE_LAMP_Y + 0.6) / 2, 0),
      tint(plain(new THREE.CylinderGeometry(0.3, 0.52, 0.34, 20)), body).translate(0, 0.2, 0),
      tint(plain(new THREE.TorusGeometry(0.53, 0.035, 6, 24).rotateX(Math.PI / 2)), metal).translate(0, 0.04, 0),
      tint(plain(new THREE.CircleGeometry(0.34, 24).rotateX(Math.PI / 2)), lin('#f6e7c8', 2.2)).translate(0, 0.02, 0),
    ];
    const lamp = new THREE.Mesh(mergeGeometries(lp), carMat);
    lp.forEach((g) => g.dispose());
    carriage.add(trolley, lamp);
    return lamp;
  })();
  // A working lamp, not a floodlight: in the dark hall of the last two stations its pool must
  // stay well under the clock it shares the frame with.
  const CAR_COLOR = lin('#f6e7c8', 13);
  /** Where the carriage is at time t: across in ten seconds, four at the leg, and back. */
  const carX = (t: number) => {
    const k = t / 14;
    const n = Math.floor(k);
    const u = clamp01((k - n) / 0.72);
    return (n % 2 === 0 ? 1 : -1) * lerp(-8.2, 8.2, u * u * (3 - 2 * u));
  };
  let carLastHidden = false;
  function placeCarriage(t: number, cam?: { x: number; y: number; z: number }) {
    const on = carGantry >= 0;
    const z = on ? gan[carGantry * 6 + 1] + 1 : CARRIAGE_Z;
    // Skip per-frame carriage matrix & shaft uploads when the camera is >120m away in solid fog.
    const far = on && cam && Math.abs(cam.z - z) > 120;
    carriage.visible = on && !far;
    if (!on) {
      uCarC.value.setScalar(0);
      if (!carLastHidden) {
        shafts?.setMatrixAt(lamps.length, m4.makeScale(0, 0, 0));
        if (shafts) shafts.instanceMatrix.needsUpdate = true;
        carLastHidden = true;
      }
      return;
    }
    if (far) {
      if (!carLastHidden) {
        uCarC.value.setScalar(0);
        shafts?.setMatrixAt(lamps.length, m4.makeScale(0, 0, 0));
        if (shafts) shafts.instanceMatrix.needsUpdate = true;
        carLastHidden = true;
      }
      return;
    }
    carLastHidden = false;
    // Fade the carriage lamp and shaft smoothly to zero over 105..120 m before skipping updates.
    const dist = cam ? Math.abs(cam.z - z) : 0;
    const carFade = 1 - clamp01((dist - 105) / 15);
    // The beam's chord on the side the camera comes from (the gantry is square to the hall).
    const x = gan[carGantry * 6] + carX(t);
    // The mast draws the lamp up out of the way while the camera is near the beam's plane.
    const near = cam ? Math.abs(cam.z - z) : 99;
    const up = 1 - clamp01((near - 6) / 5);
    const y = lerp(CARRIAGE_LAMP_Y, CARRIAGE_LAMP_UP, up * up * (3 - 2 * up));
    carriage.position.set(x, 0, z);
    carLamp.position.y = y;
    uCarP.value.set(x, y, z);
    uCarC.value.copy(CAR_COLOR).multiplyScalar(carFade);
    const sw = 2.6 * carFade;
    shafts?.setMatrixAt(lamps.length, m4.compose(pos.set(x, FLOOR_Y, z), q.identity(), scl.set(sw, (y - FLOOR_Y) * carFade, sw)));
    if (shafts) shafts.instanceMatrix.needsUpdate = true;
  }

  /* State -------------------------------------------------------------------------------------- */
  let dusk = -1;
  /** Lamp pools and gantry bars follow the lamp level of their own row. */
  function setLamps(v: number, t: number, stutter: boolean, ignoreFlash = false) {
    const d = clamp01(v - 7);
    uDusk.value = d;
    // Nothing to do while the hall is fully lit or fully dark and nothing changed.
    if (!ignoreFlash && d === dusk && (d <= 0 || d >= 1) && !barsDirty) return;
    dusk = d;
    for (let i = 0; i < lamps.length; i++) uPool[i].w = 2.1 * lampLevel(lamps[i].z, d, t, stutter);
    for (let i = 0; i < ganCount; i++) {
      if (!ignoreFlash && gan[i * 6 + 4] > 0) continue; // flashing: updateFlashes owns it
      const k = lampLevel(gan[i * 6 + 1], d, t, stutter);
      barColor.copy(barIdle).multiplyScalar(k);
      gantryBars.setColorAt(i, barColor);
      uGanB[i].set(barColor.r, barColor.g, barColor.b, 0).multiplyScalar(0.55);
    }
    if (gantryBars.instanceColor) gantryBars.instanceColor.needsUpdate = true;
    // Probe captures override flashing bars to steady idle; leave barsDirty set so live restore repaints them.
    barsDirty = ignoreFlash;
  }
  function restoreFlashingBars() {
    let any = false;
    for (let i = 0; i < ganCount; i++) {
      const o = i * 6;
      const flash = gan[o + 4];
      if (flash <= 0.002) continue;
      any = true;
      barColor.copy(barIdle).lerp(barFlash, flash).multiplyScalar(lampLevel(gan[o + 1], uDusk.value, 0, false));
      gantryBars.setColorAt(i, barColor);
      uGanB[i].set(barColor.r, barColor.g, barColor.b, 0).multiplyScalar(0.55 + 0.5 * flash);
    }
    if (any && gantryBars.instanceColor) gantryBars.instanceColor.needsUpdate = true;
  }
  let activity = 0.5;
  let cutTarget = 0;
  let velocity = 0;
  let still = false;
  const settle = (dt: number) => {
    uLive.value = damp(uLive.value, activity, 3.5, dt);
    uCut.value = damp(uCut.value, cutTarget, 1.6, dt);
  };
  settle(10);

  function updateFlashes(f: HallFrame, dt: number) {
    const cam = f.camera;
    let any = false;
    for (let i = 0; i < ganCount; i++) {
      const o = i * 6;
      let flash = gan[o + 4];
      if (cam) {
        const rx = cam.x - gan[o];
        const rz = cam.z - gan[o + 1];
        const dn = rx * gan[o + 2] + rz * gan[o + 3];
        const dl = Math.abs(-rx * gan[o + 3] + rz * gan[o + 2]);
        const last = gan[o + 5];
        if (last === last && dn * last < 0 && dl < GANTRY_HALF && cam.y < FLOOR_Y + GANTRY_CLEAR) flash = 1;
        gan[o + 5] = dn;
      }
      if (flash > 0.002) {
        any = true;
        flash *= Math.exp(-dt * 2.2);
        barColor.copy(barIdle).lerp(barFlash, flash).multiplyScalar(lampLevel(gan[o + 1], uDusk.value, 0, false));
        gantryBars.setColorAt(i, barColor);
        uGanB[i].set(barColor.r, barColor.g, barColor.b, 0).multiplyScalar(0.55 + 0.5 * flash);
      } else if (flash > 0) {
        any = true;
        flash = 0;
        barsDirty = true;
      }
      gan[o + 4] = flash;
    }
    if ((any || flashing) && gantryBars.instanceColor) gantryBars.instanceColor.needsUpdate = true;
    flashing = any;
  }

  return {
    group,
    setGantries(list) {
      const n = Math.min(list.length, MAX_GANTRIES);
      for (let i = 0; i < n; i++) placeGantry(i, list[i].pos.x, list[i].pos.z, list[i].dir.x, list[i].dir.z);
      commitGantries(n);
    },
    setActivity(a) {
      activity = clamp01(a);
    },
    setInterrupted(on) {
      cutTarget = on ? 1 : 0;
    },
    setVelocity(v) {
      velocity = Math.max(-4, Math.min(4, v));
    },
    setFloorReflection(texture, matrix, strength) {
      uRefl.value = texture;
      if (matrix) uReflM.value.copy(matrix);
      uReflK.value = texture ? strength : 0;
    },
    update(f: WorldFrame) {
      const dt = Math.min(f.dt, 0.1);
      if (f.reduced) {
        // A composed still: settle straight to the target state; nothing blinks, runs or flashes.
        // The lights-down state still follows the journey (without the stutter), and the
        // carriage stands parked with its lamp on.
        settle(10);
        uBlink.value = 0;
        if (!still) {
          // Entering it mid-flash: bars back to idle, and no stale crossing to fire on return.
          for (let i = 0; i < ganCount; i++) {
            gan[i * 6 + 4] = 0;
            gan[i * 6 + 5] = NaN;
          }
          barsDirty = true;
          flashing = false;
          still = true;
        }
        placeCarriage(3.2, (f as HallFrame).camera);
        chooseNear((f as HallFrame).camera?.z ?? 0);
        setLamps(f.v ?? 0, 0, false);
        return;
      }
      still = false;
      uBlink.value = 1;
      settle(dt);
      uTime.value = f.t;
      const probe = (f as HallFrame).probe;
      setLamps(f.v ?? 0, f.t, true, probe === true);
      if (probe === 'restore') restoreFlashingBars();
      placeCarriage(f.t, (f as HallFrame).camera);
      chooseNear((f as HallFrame).camera?.z ?? 0);
      // Traffic runs with activity, a little faster while the page is moving, and stalls when cut.
      uClock.value += dt * lerp(0.4, 1, activity) * (1 + 0.5 * Math.abs(velocity)) * (1 - 0.94 * uCut.value);
      // Probe captures reposition the camera instantaneously; preserve live gantry crossing state.
      if (!probe) updateFlashes(f as HallFrame, dt);
    },
    dispose() {
      disposeTree(group, disposables);
    },
  };
}
