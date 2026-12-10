import * as THREE from 'three';
import { BUILD } from './chains';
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
  gauss,
  lerp,
  lin,
  rng,
  smooth,
  trackViewport,
  type ObjectOptions,
  type WorldFrame,
  type WorldObject,
} from './common';

/*
 * The world's atmosphere: events streaming along long routing lanes that wind round the whole
 * camera path, a deep field of drifting motes, and a near layer of soft out-of-focus bokeh.
 * Lanes are baked on framing refresh into a float texture (position + transport frame per sample);
 * every particle is placed on the GPU from (lane, phase, offset), so the CPU cost per frame is a
 * handful of uniforms.
 *
 * - Teal = idle traffic, brass = live events (a share that follows `setActivity`), plus packets:
 *   brass heads with short trails, a bead of events moving down a route.
 * - `setInterrupted(true)`: lanes near the recovery station turn red and stall; flow queues up
 *   just before the break, as an outbox backlog does, and drains when it is cleared.
 * - `setVelocity(v)`: scroll velocity bends the lanes (y += sin(x*0.6 + t*2) * v * 0.12).
 * - `setEmphasis(0..1)`: grey-to-colour mix.
 * - Reduced motion: a composed still (no streaming, no twinkle).
 * - Scene fog is honoured (softened: lights cut through haze further than surfaces).
 *
 * Scale: pass the world's camera path (`path`, world space) and the field wraps it: lanes run
 * from 3 m behind its start to 8 m past its end at radii scaled to the path's length (about
 * 1-2.5 m round a 25 m journey). Without a path it uses its design scale: z +40 .. -270 around
 * the z axis, radii 8-20 m. Mount at the origin, unscaled; always on.
 */

export interface EventFieldOptions extends ObjectOptions {
  /** The camera path in world space; the lanes are built round it. */
  path?: THREE.Curve<THREE.Vector3> | null;
  /** Station positions in world space (uses `recovery` for the stall point). */
  stations?: Record<string, THREE.Vector3>;
  /** World z of the recovery station, where an interruption stalls the lanes. */
  recoveryZ?: number;
}

export interface EventField extends WorldObject {
  setActivity(a: number): void;
  setInterrupted(on: boolean): void;
  setRecoveryZ(z: number): void;
  setVelocity(v: number): void;
  setEmphasis(e: number): void;
  /** Refresh baked routes after a measured camera reframe; never call from the render loop. */
  setArrival(portal: THREE.Vector3, pipeline: THREE.Vector3, path: THREE.Curve<THREE.Vector3> | null): void;
}

const SAMPLES = 512;
const MAX_LANES = 10;

/** The flight from recovery to the registry on the journey (frame.v), and the registry's yaw. */
const HANDOVER_FROM = 3;
const REGISTRY_YAW = -0.2;
const ROUTE_SAMPLES = 256;

/*
 * The handover route: beads leave the instrument's outbox, drop to the floor, follow the hall's
 * brass trace down the nave and run round the registry towers' feet. Everything is a function of
 * uHead (x: how far the front has run, metres; y: where the tail has got to; z: brightness).
 */
const ROUTE_GLSL = /* glsl */ `
uniform sampler2D uRoute;
uniform float uRouteLen;
uniform vec3 uHead;
vec3 routeAt(float s) {
  float x = clamp(s / uRouteLen, 0.0, 1.0) * float(${ROUTE_SAMPLES - 1});
  int i = int(floor(x));
  return mix(texelFetch(uRoute, ivec2(i, 0), 0).xyz, texelFetch(uRoute, ivec2(min(i + 1, ${ROUTE_SAMPLES - 1}), 0), 0).xyz, x - float(i));
}`;

const beadVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
${ROUTE_GLSL}
uniform float uClock;
uniform vec3 uBrass;
attribute vec4 aBead; // phase, speed (m/s), lateral offset (m), metres behind the front (< 0: in the stream)
attribute vec2 aSeed;
varying vec3 vColor;
varying float vHard;
void main() {
  float lead = step(0.0, aBead.w);
  float s = lead > 0.5
    ? uHead.x - aBead.w * (0.7 + 0.3 * sin(uClock * aBead.y * 0.35 + aSeed.x * 40.0))
    : fract(aBead.x + uClock * aBead.y / uRouteLen) * uRouteLen;
  float show = step(uHead.y, s) * step(s, uHead.x) * step(0.0, s) * uHead.z;
  vec3 P = routeAt(s);
  vec3 T = routeAt(s + 0.3) - routeAt(s - 0.3);
  vec3 side = normalize(vec3(T.z, 0.0, -T.x) + 1e-5);
  vec4 mv = modelViewMatrix * vec4(P + side * aBead.z + vec3(0.0, aSeed.y * 0.09, 0.0), 1.0);
  float depth = -mv.z;
  gl_Position = projectionMatrix * mv;
  // The front is the brightest part: the queue arriving.
  float front = exp(-(uHead.x - s) / 2.4);
  float px = spritePx(0.08 + 0.035 * front + 0.02 * lead, depth);
  float e = spriteEnergy(px);
  gl_PointSize = min(px, 22.0);
  vColor = uBrass * (0.5 + 0.55 * front) * e * smoothstep(0.4, 1.6, depth) * fogKeep(depth) * show;
  vHard = 9.0;
  if (show <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`;

/** The trace itself: lit from the outbox to the front, brightest just behind the front. */
const traceVert = /* glsl */ `
${FOG_GLSL}
attribute float aS;
varying float vS;
varying float vAcross;
varying float vFog;
void main() {
  vS = aS;
  vAcross = uv.y;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vFog = fogKeep(-mv.z);
  gl_Position = projectionMatrix * mv;
}`;

const traceFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uHead;
uniform vec3 uBrass;
uniform float uClock;
varying float vS;
varying float vAcross;
varying float vFog;
void main() {
  float lit = step(uHead.y, vS) * step(vS, uHead.x) * uHead.z;
  if (lit <= 0.0) discard;
  float d = uHead.x - vS;
  float x = fract((vS - uClock * 7.0) / 4.5);
  float pulse = smoothstep(0.0, 0.04, x) * exp(-x * 9.0);
  float core = 1.0 - abs(vAcross * 2.0 - 1.0);
  vec3 col = uBrass * (0.16 + 0.45 * exp(-d / 2.2) + 0.22 * pulse) * (0.35 + 0.65 * core);
  gl_FragColor = vec4(emph(col * lit * vFog), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const laneVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
${WAVE_GLSL}
uniform sampler2D uPath;
uniform float uClock;
uniform float uTime;
uniform float uLive;
uniform float uPackets;
uniform float uInterrupt;
uniform float uRecoveryZ;
uniform float uStall[${MAX_LANES}];
uniform float uFar;
uniform float uS;
uniform float uTwinkle;
uniform vec3 uTeal;
uniform vec3 uBrass;
uniform vec3 uRed;
attribute float aLane;
attribute float aPhase;
attribute vec2 aOffset;
attribute float aSpeed;
attribute float aSize;
attribute vec3 aSeed;   // x: live rank, y: twinkle, z: swirl
attribute float aTrail; // -1 stream particle, 0..1 position in a packet (0 = head)
varying vec3 vColor;
varying float vHard;

vec4 row(int r, float u) {
  float x = u * float(${SAMPLES - 1});
  int i = int(floor(x));
  float f = x - float(i);
  vec4 a = texelFetch(uPath, ivec2(i, r), 0);
  vec4 b = texelFetch(uPath, ivec2(min(i + 1, ${SAMPLES - 1}), r), 0);
  return mix(a, b, f);
}

void main() {
  int lane = int(aLane + 0.5);
  float L = texelFetch(uPath, ivec2(0, lane * 3), 0).w;
  float s = fract(aPhase + uClock * aSpeed * uS / L) * L;
  // Interruption: a monotone warp of arc length that compresses flow towards the break point,
  // so particles queue up before it (density ~ 1 / warp') and the lane downstream thins out.
  float s0 = uStall[lane] * L;
  float k = uInterrupt;
  float w = 9.0 * uS;
  s = s - k * 0.93 * w * atan((s - s0) / w);
  float u = clamp(s / L, 0.0, 1.0);
  vec3 P = row(lane * 3, u).xyz;
  // Conservative early-out before fetching N/B and computing swirl/wave for particles behind camera or past uFar.
  float roughDepth = -(viewMatrix * (modelMatrix * vec4(P, 1.0))).z;
  float roughMargin = length(aOffset) * uS + 4.0 * uS;
  if (roughDepth < -roughMargin || roughDepth > uFar + roughMargin) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vColor = vec3(0.0);
    vHard = 5.0;
    return;
  }
  vec3 N = normalize(row(lane * 3 + 1, u).xyz);
  vec3 B = normalize(row(lane * 3 + 2, u).xyz);
  // The stream slowly twists round its lane.
  float sw = uClock * (aSeed.z - 0.5) * 0.08;
  float cs = cos(sw), sn = sin(sw);
  vec2 off = vec2(cs * aOffset.x - sn * aOffset.y, sn * aOffset.x + cs * aOffset.y) * uS;
  vec4 wp = modelMatrix * vec4(P + N * off.x + B * off.y, 1.0);
  wp.y += waveY(wp.xyz);
  vec4 mv = viewMatrix * wp;
  float depth = -mv.z;
  gl_Position = projectionMatrix * mv;

  bool packet = aTrail >= 0.0;
  float live = packet ? step(aSeed.x, uPackets) : 1.0 - smoothstep(uLive - 0.015, uLive + 0.015, aSeed.x);
  float tw = 1.0 + uTwinkle * 0.35 * sin(uTime * (1.3 + aSeed.y * 3.7) + aSeed.y * 61.0);
  float near = smoothstep(0.8 * uS, 3.2 * uS, depth);
  float far = 1.0 - smoothstep(uFar * 0.25, uFar, depth);
  float stall = k * (1.0 - smoothstep(6.0 * uS, 42.0 * uS, abs(P.z - uRecoveryZ)));

  float size = aSize * uS;
  float bright;
  vec3 col;
  if (packet) {
    float tail = 1.0 - aTrail;
    size *= mix(0.45, 1.0, tail * tail);
    bright = (0.35 + 1.65 * pow(tail, 2.2)) * live;
    col = uBrass;
    vHard = 10.0;
  } else {
    col = mix(uTeal, uBrass, live);
    bright = mix(0.75, 1.15, live);
    size *= mix(1.0, 1.35, live);
    vHard = mix(5.0, 8.0, live);
  }
  col = mix(col, uRed * 1.25, stall);
  bright *= mix(1.0, 1.4, stall);

  float px = spritePx(size, depth);
  float e = spriteEnergy(px);
  gl_PointSize = min(px, mix(6.0, 18.0, 1.0 - smoothstep(3.0 * uS, 24.0 * uS, depth)));
  vColor = col * bright * tw * near * far * e * fogKeep(depth);
  if (vColor.r + vColor.g + vColor.b < 0.002) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}
`;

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
}
`;

const dustVert = /* glsl */ `
${SPRITE_VERT}
${FOG_GLSL}
uniform float uTime;
uniform float uFar;
uniform float uS;
uniform float uTwinkle;
uniform vec3 uA;
uniform vec3 uB;
attribute vec4 aSeed;
attribute float aSize;
varying vec3 vColor;
varying float vHard;
void main() {
  vec3 p = position;
  float t = uTime * 0.06;
  p += vec3(sin(t + aSeed.x * 40.0), cos(t * 0.8 + aSeed.y * 40.0), sin(t * 0.6 + aSeed.z * 40.0)) * 0.6 * uS;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  float depth = -mv.z;
  gl_Position = projectionMatrix * mv;
  float tw = 1.0 + uTwinkle * 0.5 * sin(uTime * (0.7 + aSeed.w * 2.3) + aSeed.w * 37.0);
  float fade = smoothstep(uS, 4.0 * uS, depth) * (1.0 - smoothstep(uFar * 0.2, uFar, depth));
  float px = spritePx(aSize * uS, depth);
  float e = spriteEnergy(px);
  gl_PointSize = min(px, 5.0);
  vColor = mix(uA, uB, aSeed.w) * tw * fade * e * fogKeep(depth);
  vHard = 6.0;
}
`;

/** Sparse lens highlights: depth-dependent radius, faint six-blade aperture rim. */
const bokehVert = /* glsl */ `
${FOG_GLSL}
uniform float uViewH;
uniform float uTime;
uniform float uS;
attribute vec4 aB; // xyz drift seed, w: radius
attribute vec3 aCol;
varying vec2 vQ;
varying vec3 vColor;
void main() {
  vec3 c = (instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
  float t = uTime * 0.08;
  c += vec3(sin(t + aB.x * 30.0), cos(t * 0.7 + aB.y * 30.0), sin(t * 0.5 + aB.z * 30.0)) * 0.5 * uS;
  vec4 mv = modelViewMatrix * vec4(c, 1.0);
  float depth = -mv.z;
  // Cap radius in drawing-buffer pixels; foreground highlights cannot become full-screen
  // uniform discs. Depth controls the cap while each seed controls its physical radius.
  float radiusPx = aB.w * projectionMatrix[1][1] * 0.5 * uViewH / max(depth, 0.05);
  float capPx = mix(11.0, 5.0, smoothstep(8.0 * uS, 70.0 * uS, depth));
  radiusPx = min(radiusPx, capPx);
  float radiusWorld = radiusPx * 2.0 * max(depth, 0.05) / (projectionMatrix[1][1] * uViewH);
  mv.xy += position.xy * radiusWorld;
  vQ = position.xy;
  gl_Position = projectionMatrix * mv;
  // Present only close to the lens.
  float keep = smoothstep(4.0 * uS, 12.0 * uS, depth) * (1.0 - smoothstep(40.0 * uS, 90.0 * uS, depth));
  vColor = aCol * keep * fogKeep(depth);
}
`;

const bokehFrag = /* glsl */ `
${EMPH_GLSL}
uniform float uOpacity;
varying vec2 vQ;
varying vec3 vColor;
void main() {
  float angle = atan(vQ.y, vQ.x);
  float blade = 0.8660254 / cos(mod(angle + 0.5235988, 1.0471976) - 0.5235988);
  float r = length(vQ) / mix(1.0, blade, 0.55);
  if (r > 1.0) discard;
  float disc = 1.0 - smoothstep(0.2, 1.0, r);
  float rim = smoothstep(0.8, 0.93, r) * (1.0 - smoothstep(0.93, 1.0, r));
  vec3 col = vColor * (disc * 0.55 + rim * 0.08) * uOpacity;
  gl_FragColor = vec4(emph(col), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

const tubeVert = /* glsl */ `
${FOG_GLSL}
${WAVE_GLSL}
uniform float uLen[${MAX_LANES}];
attribute float aLane;
varying float vS;
varying float vZ;
varying float vDepth;
varying float vRim;
varying float vLane;
varying float vFog;
void main() {
  int lane = int(aLane + 0.5);
  vS = uv.x * uLen[lane];
  vLane = aLane;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  wp.y += waveY(wp.xyz);
  vZ = wp.z;
  vec4 mv = viewMatrix * wp;
  vDepth = -mv.z;
  vec3 n = normalize(normalMatrix * normal);
  vRim = 1.0 - abs(dot(n, normalize(-mv.xyz)));
  vFog = fogKeep(vDepth);
  gl_Position = projectionMatrix * mv;
}
`;

const tubeFrag = /* glsl */ `
${EMPH_GLSL}
uniform float uClock;
uniform float uLive;
uniform float uInterrupt;
uniform float uRecoveryZ;
uniform float uFar;
uniform float uS;
uniform vec3 uTeal;
uniform vec3 uBrass;
uniform vec3 uRed;
varying float vS;
varying float vZ;
varying float vDepth;
varying float vRim;
varying float vLane;
varying float vFog;
void main() {
  float fade = (1.0 - smoothstep(uFar * 0.15, uFar * 1.1, vDepth)) * smoothstep(0.5 * uS, 6.0 * uS, vDepth) * vFog;
  // Engraved line: a faint teal core that brightens at the silhouette.
  vec3 col = uTeal * (0.22 + 0.5 * vRim);
  // Pulses travel the route: sharp brass fronts with a decaying tail.
  float x = fract((vS / uS - uClock * 1.6 - vLane * 13.0) / 31.0);
  float pulse = smoothstep(0.0, 0.01, x) * exp(-x * 14.0);
  col += uBrass * pulse * (0.4 + 1.6 * uLive);
  float stall = uInterrupt * (1.0 - smoothstep(6.0 * uS, 42.0 * uS, abs(vZ - uRecoveryZ)));
  col = mix(col, uRed * (0.45 + 0.6 * vRim), stall);
  gl_FragColor = vec4(emph(col * fade), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

const gateVert = /* glsl */ `
${FOG_GLSL}
${WAVE_GLSL}
varying float vDepth;
varying float vA;
varying float vFog;
void main() {
  vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
  wp.y += waveY(wp.xyz);
  vec4 mv = viewMatrix * wp;
  vDepth = -mv.z;
  vA = atan(position.y, position.x);
  vFog = fogKeep(vDepth);
  gl_Position = projectionMatrix * mv;
}`;

const gateFrag = /* glsl */ `
${EMPH_GLSL}
uniform vec3 uTeal;
uniform float uFar;
uniform float uS;
varying float vDepth;
varying float vA;
varying float vFog;
void main() {
  float fade = (1.0 - smoothstep(uFar * 0.2, uFar, vDepth)) * smoothstep(uS, 5.0 * uS, vDepth) * vFog;
  // A coupling ring with eight milled notches.
  float notch = smoothstep(0.9, 0.99, cos(vA * 8.0));
  vec3 col = uTeal * (0.4 + 0.5 * notch);
  gl_FragColor = vec4(emph(col * fade), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

export function create(opts: EventFieldOptions): EventField {
  const high = opts.quality === 'high';
  const R = rng(opts.seed ?? 20220201);
  const group = new THREE.Group();
  group.name = 'eventField';
  // Keep any fit-to-station logic away from the atmosphere: it carries its own scale.
  group.userData.worldSize = true;

  /* Scale and centre line -------------------------------------------------------------------- */
  // Design units: a 230 m journey. With a path, everything scales to the path's length.
  let path = opts.path ?? null;
  let pathPts = path ? path.getSpacedPoints(240) : [];
  const S = path ? Math.max(0.03, path.getLength() / 230) : 1;
  let zFrom = 40;
  let zTo = -270;
  if (path) {
    const zs = pathPts.map((p) => p.z);
    zFrom = Math.max(...zs) + 3;
    zTo = Math.min(...zs) - 8;
  }
  /** The path's (x, y) at depth z, smoothed (the camera's orbits are averaged out). */
  const centre = (z: number, out: THREE.Vector2) => {
    if (!path) return out.set(0, 0);
    let wx = 0;
    let wy = 0;
    let ws = 0;
    // Smoothing band ~12 m at design scale, so the camera's orbits round a station don't bend lanes.
    const band2 = (12 * S) * (12 * S);
    for (const p of pathPts) {
      const w = Math.exp(-((p.z - z) * (p.z - z)) / band2);
      wx += p.x * w;
      wy += p.y * w;
      ws += w;
    }
    if (ws < 1e-6) {
      const p = z > pathPts[0].z ? pathPts[0] : pathPts[pathPts.length - 1];
      return out.set(p.x, p.y);
    }
    return out.set(wx / ws, wy / ws);
  };
  let recoveryZ = opts.recoveryZ ?? opts.stations?.recovery?.z ?? (path ? lerp(zFrom, zTo, 0.22) : -55);

  /* Lanes ------------------------------------------------------------------------------------ */
  const laneCount = high ? 8 : 6;
  const curves: THREE.CatmullRomCurve3[] = [];
  const c2 = new THREE.Vector2();
  const n = 18;
  // The first two event buses meet just beyond the portal, giving the flight a destination.
  // Keep this attached to supplied station coordinates so hero/portal reframing stays valid.
  const arrival = opts.stations?.portal && opts.stations?.pipeline
    ? opts.stations.portal.clone().lerp(opts.stations.pipeline, 0.3)
    : null;
  if (arrival) {
    centre(arrival.z, c2);
    arrival.x = c2.x;
    arrival.y = c2.y - 1.4 * S;
  }
  for (let l = 0; l < laneCount; l++) {
    const pts: THREE.Vector3[] = [];
    if (l < 2) {
      // Two runway lanes under the flight path: data rushing beneath the camera.
      const side = l === 0 ? -1 : 1;
      for (let i = 0; i <= n; i++) {
        const z = lerp(zFrom, zTo, i / n);
        centre(z, c2);
        const p = new THREE.Vector3(c2.x + side * (4.2 + Math.sin(i * 0.9 + l) * 1.6) * S, c2.y + (-5.2 + Math.sin(i * 0.55 + l * 2) * 1.1) * S, z);
        if (arrival) {
          const join = Math.exp(-Math.pow((z - arrival.z) / (11 * S), 2));
          p.x = lerp(p.x, arrival.x + side * 0.2 * S, join);
          p.y = lerp(p.y, arrival.y, join);
        }
        pts.push(p);
      }
      if (arrival) {
        pts.push(new THREE.Vector3(arrival.x + side * 0.2 * S, arrival.y, arrival.z));
        pts.sort((a, b) => b.z - a.z);
      }
      curves.push(new THREE.CatmullRomCurve3(pts, false, 'centripetal'));
      continue;
    }
    const a0 = (l / laneCount) * TAU + (R() - 0.5) * 0.5;
    const r0 = 7.5 + R() * 13;
    const twist = (R() - 0.5) * 0.022;
    for (let i = 0; i <= n; i++) {
      const z = lerp(zFrom, zTo, i / n);
      centre(z, c2);
      const a = a0 + (twist * (z - zFrom)) / S + Math.sin(i * 0.8 + l * 1.7) * 0.32;
      const r = Math.max(6.5, r0 + Math.sin(i * 0.63 + l * 2.1) * 4.5 + (R() - 0.5) * 2.5) * S;
      // Wider than tall: the lanes frame a landscape viewport.
      pts.push(new THREE.Vector3(c2.x + Math.cos(a) * r * 1.2, c2.y + Math.sin(a) * r * 0.85, z));
    }
    curves.push(new THREE.CatmullRomCurve3(pts, false, 'centripetal'));
  }
  // Keep the authored offsets while the camera path changes with the viewport. These values
  // are sampled once: a resize must not randomize the world's routing or allocate GPU assets.
  const routeOffsets = curves.map((curve, lane) => lane < 2 ? [] : curve.points.map((p) => {
    centre(p.z, c2);
    return new THREE.Vector2(p.x - c2.x, p.y - c2.y);
  }));
  const runwayControls = curves.slice(0, 2).map(() => Array.from({ length: n + 1 }, () => new THREE.Vector3()));
  const runwayJoins = [new THREE.Vector3(), new THREE.Vector3()];

  // Bake: per lane three rows (position + length in w, normal, binormal), arc-length sampled.
  const data = new Float32Array(SAMPLES * laneCount * 3 * 4);
  const lengths: number[] = [];
  const pointsCache: THREE.Vector3[][] = [];
  function bakeRoutes() {
    curves.forEach((c, l) => {
      c.updateArcLengths();
      const L = c.getLength();
      lengths[l] = L;
      const pts = c.getSpacedPoints(SAMPLES - 1);
      pointsCache[l] = pts;
      const frames = c.computeFrenetFrames(SAMPLES - 1, false);
      for (let i = 0; i < SAMPLES; i++) {
        const nn = frames.normals[i];
        const bb = frames.binormals[i];
        data.set([pts[i].x, pts[i].y, pts[i].z, L], ((l * 3 + 0) * SAMPLES + i) * 4);
        data.set([nn.x, nn.y, nn.z, 0], ((l * 3 + 1) * SAMPLES + i) * 4);
        data.set([bb.x, bb.y, bb.z, 0], ((l * 3 + 2) * SAMPLES + i) * 4);
      }
    });
  }
  bakeRoutes();
  const pathTex = new THREE.DataTexture(data, SAMPLES, laneCount * 3, THREE.RGBAFormat, THREE.FloatType);
  pathTex.minFilter = THREE.NearestFilter;
  pathTex.magFilter = THREE.NearestFilter;
  pathTex.needsUpdate = true;

  const stallFor = (z: number) =>
    pointsCache.map((pts) => {
      let best = 0;
      let bd = Infinity;
      for (let i = 0; i < pts.length; i++) {
        const d = Math.abs(pts[i].z - z);
        if (d < bd) {
          bd = d;
          best = i;
        }
      }
      return best / (SAMPLES - 1);
    });
  const pad = (a: number[]) => [...a, ...new Array(MAX_LANES - a.length).fill(0)];

  /* Lane particles --------------------------------------------------------------------------- */
  const total = high ? 40000 : 8000;
  // Motes are dust in the lamps, not lights of their own: few, and never more than a few pixels.
  const dustCount = high ? 2200 : 700;
  const packetLen = 8;
  const packets = high ? 520 : 110;
  const streamCount = total - dustCount - packets * packetLen;
  const N = streamCount + packets * packetLen;
  const aLane = new Float32Array(N);
  const aPhase = new Float32Array(N);
  const aOffset = new Float32Array(N * 2);
  const aSpeed = new Float32Array(N);
  const aSize = new Float32Array(N);
  const aSeed = new Float32Array(N * 3);
  const aTrail = new Float32Array(N);
  const strandOffsets = curves.map(() => {
    const cnt = 3 + Math.floor(R() * 4);
    const out: [number, number, number][] = [];
    for (let i = 0; i < cnt; i++) {
      const a = (i / cnt) * TAU + R() * 0.4;
      const r = 0.35 + R() * 0.75;
      out.push([Math.cos(a) * r, Math.sin(a) * r, 5 + R() * 3.5]);
    }
    return out;
  });
  let k = 0;
  for (let i = 0; i < streamCount; i++, k++) {
    const lane = Math.floor(R() * laneCount);
    aLane[k] = lane;
    aPhase[k] = R();
    // Most traffic rides tight parallel strands (a routed bundle); some fills a soft core and a
    // few wander in a wide shoulder.
    const kind = R();
    let ox: number;
    let oy: number;
    let sp = 5.2 + R() * 2.6;
    if (kind < 0.62) {
      const st = strandOffsets[lane][Math.floor(R() * strandOffsets[lane].length)];
      ox = st[0] + gauss(R) * 0.05;
      oy = st[1] + gauss(R) * 0.05;
      sp = st[2] + R() * 0.4;
    } else if (kind < 0.88) {
      ox = gauss(R) * 0.45;
      oy = gauss(R) * 0.38;
    } else {
      ox = gauss(R) * 1.7;
      oy = gauss(R) * 1.4;
      sp *= 0.7;
    }
    aOffset[k * 2] = ox;
    aOffset[k * 2 + 1] = oy;
    aSpeed[k] = sp;
    aSize[k] = (0.07 + R() * 0.08) * (kind < 0.62 ? 0.85 : 1);
    aSeed.set([R(), R(), R()], k * 3);
    aTrail[k] = -1;
  }
  for (let p = 0; p < packets; p++) {
    const lane = Math.floor(R() * laneCount);
    const ph = R();
    const ox = gauss(R) * 0.35;
    const oy = gauss(R) * 0.3;
    const sp = 9 + R() * 4;
    const rank = (p + 0.5) / packets;
    const s1 = R();
    const s2 = R();
    for (let t = 0; t < packetLen; t++, k++) {
      aLane[k] = lane;
      aPhase[k] = ph - (t * 0.32 * S) / lengths[lane];
      aOffset[k * 2] = ox;
      aOffset[k * 2 + 1] = oy;
      aSpeed[k] = sp;
      aSize[k] = 0.2;
      aSeed.set([rank, s1, s2], k * 3);
      aTrail[k] = t / (packetLen - 1);
    }
  }
  const laneGeo = new THREE.BufferGeometry();
  // three needs a position attribute for the draw count; the shader ignores it.
  laneGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
  laneGeo.setAttribute('aLane', new THREE.BufferAttribute(aLane, 1));
  laneGeo.setAttribute('aPhase', new THREE.BufferAttribute(aPhase, 1));
  laneGeo.setAttribute('aOffset', new THREE.BufferAttribute(aOffset, 2));
  laneGeo.setAttribute('aSpeed', new THREE.BufferAttribute(aSpeed, 1));
  laneGeo.setAttribute('aSize', new THREE.BufferAttribute(aSize, 1));
  laneGeo.setAttribute('aSeed', new THREE.BufferAttribute(aSeed, 3));
  laneGeo.setAttribute('aTrail', new THREE.BufferAttribute(aTrail, 1));

  const viewH = { value: 1000 };
  const emphasis = { value: 1 };
  const velocity = { value: 0 };
  const shared = {
    uViewH: viewH,
    uS: { value: S },
    uClock: { value: 37 },
    uTime: { value: 0 },
    uWaveTime: { value: 0 },
    uVelocity: velocity,
    uLive: { value: 0.12 },
    uPackets: { value: 0.5 },
    uInterrupt: { value: 0 },
    uRecoveryZ: { value: recoveryZ },
    uFar: { value: (high ? 120 : 95) * S },
    uTwinkle: { value: opts.reduced ? 0 : 1 },
    uTeal: { value: lin(PALETTE.teal, 4.2) },
    uBrass: { value: lin(PALETTE.brass, 2.1) },
    uRed: { value: lin(PALETTE.red, 2.2) },
  };
  const laneMat = additive({
    vertexShader: laneVert,
    fragmentShader: pointFrag,
    emphasis,
    uniforms: { ...shared, uPath: { value: pathTex }, uStall: { value: pad(stallFor(recoveryZ)) } },
  });
  const lanePoints = new THREE.Points(laneGeo, laneMat);
  lanePoints.frustumCulled = false;
  lanePoints.renderOrder = 2;
  trackViewport(lanePoints, viewH);
  group.add(lanePoints);

  /* Engraved lane lines ---------------------------------------------------------------------- */
  const tubeSegments = high ? 450 : 280;
  const tubes: THREE.BufferGeometry[] = [];
  curves.forEach((c, l) => {
    const g = new THREE.TubeGeometry(c, tubeSegments, 0.03 * S, 5, false);
    const count = g.getAttribute('position').count;
    g.setAttribute('aLane', new THREE.BufferAttribute(new Float32Array(count).fill(l), 1));
    tubes.push(g);
  });
  const tubeGeo = mergeSimple(tubes);
  tubeGeo.userData.dynamicCpu = true;
  tubes.forEach((g) => g.dispose());
  const tubeMesh = new THREE.Mesh(
    tubeGeo,
    additive({
      vertexShader: tubeVert,
      fragmentShader: tubeFrag,
      emphasis,
      uniforms: {
        uClock: shared.uClock,
        uLive: shared.uLive,
        uInterrupt: shared.uInterrupt,
        uRecoveryZ: shared.uRecoveryZ,
        uFar: shared.uFar,
        uS: shared.uS,
        uVelocity: velocity,
        uWaveTime: shared.uWaveTime,
        uTeal: { value: lin(PALETTE.teal, 1.6) },
        uBrass: shared.uBrass,
        uRed: shared.uRed,
        uLen: { value: pad(lengths) },
      },
    }),
  );
  tubeMesh.frustumCulled = false;
  tubeMesh.renderOrder = 1;
  group.add(tubeMesh);

  /* Junction collars: where two lanes pass close, each wears a machined coupling ring ------- */
  // Routing, not decoration: a collar marks the closest approach of a pair of lanes (one per
  // lane, aligned to its tangent), and only where they come within a few metres.
  const junctions: { lane: number; i: number }[] = [];
  const maxCollars = high ? 16 : 8;
  function findJunctions() {
    junctions.length = 0;
    const near2 = (3.6 * S) * (3.6 * S);
    for (let a = 0; a < laneCount; a++) {
      for (let b = a + 1; b < laneCount; b++) {
        let best = Infinity;
        let ia = 0;
        let ib = 0;
        const A = pointsCache[a];
        const Bp = pointsCache[b];
        for (let i = 8; i < SAMPLES - 8; i += 3) {
          for (let j = 8; j < SAMPLES - 8; j += 3) {
            const d = A[i].distanceToSquared(Bp[j]);
            if (d < best) {
              best = d;
              ia = i;
              ib = j;
            }
          }
        }
        if (best < near2) junctions.push({ lane: a, i: ia }, { lane: b, i: ib });
      }
    }
    junctions.splice(maxCollars);
  }
  findJunctions();
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const zAxis = new THREE.Vector3(0, 0, 1);
  const sc = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const gates = new THREE.InstancedMesh(
    new THREE.TorusGeometry(0.75 * S, 0.03 * S, 6, 48),
    additive({
      vertexShader: gateVert,
      fragmentShader: gateFrag,
      emphasis,
      uniforms: {
        uTeal: { value: lin(PALETTE.teal, 2.2) },
        uFar: shared.uFar,
        uS: shared.uS,
        uVelocity: velocity,
        uWaveTime: shared.uWaveTime,
      },
    }),
    maxCollars + (arrival ? 1 : 0),
  );
  function placeGates() {
    gates.count = junctions.length + (arrival ? 1 : 0);
    junctions.forEach((jn, gi) => {
      const pts = pointsCache[jn.lane];
      tan.subVectors(pts[jn.i + 1], pts[jn.i - 1]).normalize();
      q.setFromUnitVectors(zAxis, tan);
      m4.compose(pts[jn.i], q, sc.set(1, 1, 1));
      gates.setMatrixAt(gi, m4);
    });
    if (arrival) {
      m4.compose(arrival, q.identity(), sc.set(1, 1, 1));
      gates.setMatrixAt(junctions.length, m4);
    }
    gates.instanceMatrix.needsUpdate = true;
  }
  placeGates();
  gates.frustumCulled = false;
  group.add(gates);

  /* Deep field of motes ---------------------------------------------------------------------- */
  const dPos = new Float32Array(dustCount * 3);
  const dSeed = new Float32Array(dustCount * 4);
  const dSize = new Float32Array(dustCount);
  for (let i = 0; i < dustCount; i++) {
    // A thick shell round the path: never inside the flight corridor.
    const z = lerp(zFrom + 20 * S, zTo - 40 * S, R());
    centre(z, c2);
    const a = R() * TAU;
    const r = (5 + Math.pow(R(), 0.7) * 70) * S;
    dPos.set([c2.x + Math.cos(a) * r * 1.3, c2.y + Math.sin(a) * r * 0.8, z], i * 3);
    dSeed.set([R(), R(), R(), R()], i * 4);
    dSize[i] = 0.06 + R() * R() * 0.2;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dPos, 3));
  dustGeo.setAttribute('aSeed', new THREE.BufferAttribute(dSeed, 4));
  dustGeo.setAttribute('aSize', new THREE.BufferAttribute(dSize, 1));
  const dust = new THREE.Points(
    dustGeo,
    additive({
      vertexShader: dustVert,
      fragmentShader: pointFrag,
      emphasis,
      fogSoft: 0.5,
      uniforms: {
        uViewH: viewH,
        uTime: shared.uTime,
        uS: shared.uS,
        uFar: { value: (high ? 140 : 100) * S },
        uTwinkle: shared.uTwinkle,
        uA: { value: lin(PALETTE.teal, 2.6) },
        uB: { value: lin(PALETTE.silver, 0.6) },
      },
    }),
  );
  dust.frustumCulled = false;
  trackViewport(dust, viewH);
  group.add(dust);

  /* Near bokeh ------------------------------------------------------------------------------- */
  const bokehN = high ? 70 : 20;
  const quad = new THREE.PlaneGeometry(2, 2);
  const aB = new Float32Array(bokehN * 4);
  const aCol = new Float32Array(bokehN * 3);
  const bokehOpacity = { value: 0.04 };
  const bokeh = new THREE.InstancedMesh(
    quad,
    additive({
      vertexShader: bokehVert,
      fragmentShader: bokehFrag,
      emphasis,
      fogSoft: 0.35,
      uniforms: { uViewH: viewH, uTime: shared.uTime, uS: shared.uS, uOpacity: bokehOpacity },
    }),
    bokehN,
  );
  // Teal and silver only: brass means live, and out-of-focus discs are not events.
  const teal = lin(PALETTE.teal, 1.6);
  const silver = lin(PALETTE.silver, 0.3);
  const v3 = new THREE.Vector3();
  for (let i = 0; i < bokehN; i++) {
    const z = lerp(zFrom, zTo, (i + R()) / bokehN);
    centre(z, c2);
    const a = R() * TAU;
    const r = (5 + R() * 10) * S;
    m4.makeTranslation(v3.set(c2.x + Math.cos(a) * r * 1.3, c2.y + Math.sin(a) * r * 0.8, z));
    bokeh.setMatrixAt(i, m4);
    aB.set([R(), R(), R(), (0.1 + R() * R() * 0.55) * S], i * 4);
    const c = R() < 0.3 ? silver : teal;
    aCol.set([c.r, c.g, c.b], i * 3);
  }
  quad.setAttribute('aB', new THREE.InstancedBufferAttribute(aB, 4));
  quad.setAttribute('aCol', new THREE.InstancedBufferAttribute(aCol, 3));
  bokeh.frustumCulled = false;
  trackViewport(bokeh, viewH);
  bokeh.renderOrder = 5;
  group.add(bokeh);

  /* Handover route: recovery's outbox to the registry's feet ---------------------------------- */
  // World metres, like the hall it runs on: this part ignores the path scale.
  const inst = opts.stations?.recovery ?? new THREE.Vector3(0, -7.15, -62);
  const reg = opts.stations?.registry ?? new THREE.Vector3(0, -4.38, -95);
  const onPlate = inst.y + 0.07; // base plates stand 0.35 m proud of the floor
  const onFloor = inst.y - 0.35 + 0.07;
  const BUS = 7.26; // the hall's inner (brass) bus line, and where its branches turn in
  const route: THREE.Vector3[] = [];
  const to = (x: number, y: number, z: number) => route.push(new THREE.Vector3(x, y, z));
  // Out of the outbox on the instrument's front face, down to its plate and round to the branch.
  to(inst.x + 1.95, inst.y + 1.85, inst.z + 1.5);
  to(inst.x + 2.2, inst.y + 1.2, inst.z + 1.95);
  to(inst.x + 2.5, inst.y + 0.45, inst.z + 2.3);
  to(inst.x + 2.9, onPlate, inst.z + 2.55);
  to(inst.x + 3.7, onPlate, inst.z + 1.9);
  to(inst.x + 4.2, onPlate, inst.z + 0.6);
  to(inst.x + 4.4, onPlate, inst.z - 0.7);
  to(inst.x + 4.62, onPlate, inst.z - 1.2);
  to(inst.x + 4.9, onFloor, inst.z - 1.2);
  to(BUS - 1.6, onFloor, inst.z - 1.2);
  to(BUS, onFloor, inst.z - 2.8);
  to(BUS, onFloor, reg.z + 2.06);
  to(BUS - 0.86, onFloor, reg.z + 1.2);
  // Onto the first tower's plate, half round its plinth by the front, across to the second
  // tower's plate and most of the way round that. (The trace comes in on the +x bus, so the
  // first tower is the +x one: BUILD.first follows the floor, not the other way round.)
  const first = BUILD.first;
  const cy = Math.cos(REGISTRY_YAW);
  const sy = Math.sin(REGISTRY_YAW);
  const foot = (side: number) => new THREE.Vector2(reg.x + side * 3.4 * cy, reg.z - side * 3.4 * sy);
  const ring = (c: THREE.Vector2, a0: number, a1: number, r0: number, r1: number) => {
    const steps = Math.max(2, Math.ceil(Math.abs(a1 - a0) / 0.2));
    for (let i = 0; i <= steps; i++) {
      const a = lerp(a0, a1, i / steps);
      const r = lerp(r0, r1, Math.min(1, (i / steps) * 3));
      to(c.x + Math.cos(a) * r, onPlate, c.y + Math.sin(a) * r);
    }
  };
  const footA = foot(first);
  const footB = foot(-first);
  const enter = Math.atan2(reg.z + 1.2 - footA.y, BUS - 0.86 - 0.1 - footA.x);
  const across = Math.atan2(footB.y - footA.y, footB.x - footA.x);
  const marks = { first: 0, second: 0 };
  const lengthSoFar = () => {
    let d = 0;
    for (let i = 1; i < route.length; i++) d += route[i].distanceTo(route[i - 1]);
    return d;
  };
  marks.first = lengthSoFar();
  ring(footA, enter, across + (across < enter ? TAU : 0), 2.75, 2.05);
  marks.second = lengthSoFar() + 1;
  ring(footB, across + Math.PI - TAU, across + Math.PI - TAU + 4.6, 2.75, 2.05);
  const routeLen = lengthSoFar();
  // Resample by arc length into a one-row texture (and keep the samples for the trace).
  const routeData = new Float32Array(ROUTE_SAMPLES * 4);
  const routePts: THREE.Vector3[] = [];
  {
    let seg = 1;
    let done = 0;
    for (let i = 0; i < ROUTE_SAMPLES; i++) {
      const want = (i / (ROUTE_SAMPLES - 1)) * routeLen;
      let len = route[seg].distanceTo(route[seg - 1]);
      while (seg < route.length - 1 && done + len < want) {
        done += len;
        seg++;
        len = route[seg].distanceTo(route[seg - 1]);
      }
      const pt = route[seg - 1].clone().lerp(route[seg], clamp01((want - done) / Math.max(len, 1e-6)));
      routePts.push(pt);
      routeData.set([pt.x, pt.y, pt.z, 0], i * 4);
    }
  }
  const routeTex = new THREE.DataTexture(routeData, ROUTE_SAMPLES, 1, THREE.RGBAFormat, THREE.FloatType);
  routeTex.minFilter = THREE.NearestFilter;
  routeTex.magFilter = THREE.NearestFilter;
  routeTex.needsUpdate = true;
  const uHead = { value: new THREE.Vector3(0, 0, 0) };
  const routeUniforms = { uRoute: { value: routeTex }, uRouteLen: { value: routeLen }, uHead, uClock: shared.uClock, uBrass: shared.uBrass };

  const beadN = high ? 300 : 80;
  const leadN = Math.round(beadN * 0.22);
  const aBead = new Float32Array(beadN * 4);
  const aBeadSeed = new Float32Array(beadN * 2);
  for (let i = 0; i < beadN; i++) {
    // About a fifth ride in the front itself; the rest stream along the whole route behind it.
    aBead.set([R(), 5.5 + R() * 4, gauss(R) * 0.055, i < leadN ? -Math.log(1 - R() * 0.95) * 2.6 : -1], i * 4);
    aBeadSeed.set([R(), R()], i * 2);
  }
  const beadGeo = new THREE.BufferGeometry();
  beadGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(beadN * 3), 3));
  beadGeo.setAttribute('aBead', new THREE.BufferAttribute(aBead, 4));
  beadGeo.setAttribute('aSeed', new THREE.BufferAttribute(aBeadSeed, 2));
  const beads = new THREE.Points(beadGeo, additive({ vertexShader: beadVert, fragmentShader: pointFrag, emphasis, uniforms: { uViewH: viewH, ...routeUniforms } }));
  beads.frustumCulled = false;
  beads.renderOrder = 3;
  beads.visible = false;
  group.add(beads);

  // The trace: a 7 cm strip lying on whatever the route runs over.
  const tracePos = new Float32Array(ROUTE_SAMPLES * 2 * 3);
  const traceS = new Float32Array(ROUTE_SAMPLES * 2);
  const traceUv = new Float32Array(ROUTE_SAMPLES * 2 * 2);
  const traceIdx: number[] = [];
  for (let i = 0; i < ROUTE_SAMPLES; i++) {
    const a = routePts[Math.max(0, i - 1)];
    const b = routePts[Math.min(ROUTE_SAMPLES - 1, i + 1)];
    const sx = b.z - a.z;
    const sz = a.x - b.x;
    const sl = Math.hypot(sx, sz) || 1;
    const pt = routePts[i];
    for (let k = 0; k < 2; k++) {
      const w = (k ? 0.035 : -0.035) / sl;
      tracePos.set([pt.x + sx * w, pt.y - 0.045, pt.z + sz * w], (i * 2 + k) * 3);
      traceS[i * 2 + k] = (i / (ROUTE_SAMPLES - 1)) * routeLen;
      traceUv.set([i / (ROUTE_SAMPLES - 1), k], (i * 2 + k) * 2);
    }
    if (i < ROUTE_SAMPLES - 1) traceIdx.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
  }
  const traceGeo = new THREE.BufferGeometry();
  traceGeo.setAttribute('position', new THREE.BufferAttribute(tracePos, 3));
  traceGeo.setAttribute('aS', new THREE.BufferAttribute(traceS, 1));
  traceGeo.setAttribute('uv', new THREE.BufferAttribute(traceUv, 2));
  traceGeo.setIndex(traceIdx);
  const trace = new THREE.Mesh(traceGeo, additive({ vertexShader: traceVert, fragmentShader: traceFrag, emphasis, side: THREE.DoubleSide, uniforms: { uHead, uBrass: shared.uBrass, uClock: shared.uClock } }));
  trace.frustumCulled = false;
  trace.renderOrder = 3;
  trace.visible = false;
  group.add(trace);

  /** The front's place on the route for flight position p: at each tower's foot as it starts to build. */
  const handover = (f: WorldFrame) => {
    const p = f.v === undefined || f.reduced ? -1 : f.v - HANDOVER_FROM;
    const on = p > 0.02 && p < 0.97;
    beads.visible = trace.visible = on;
    if (!on) return;
    const t1 = BUILD.t0 - 0.015;
    const t2 = BUILD.t0 + BUILD.second - 0.015;
    const head = p < t1
      ? lerp(0, marks.first, Math.pow(clamp01((p - 0.03) / (t1 - 0.03)), 1.15))
      : p < t2
        ? lerp(marks.first, marks.second, (p - t1) / (t2 - t1))
        : lerp(marks.second, routeLen, clamp01((p - t2) / 0.07));
    // Once both towers are fed the tail runs in after the front, and the trace goes dark.
    uHead.value.set(head, routeLen * smooth(BUILD.t0 + 0.1, 0.93, p), smooth(0.02, 0.06, p) * (1 - smooth(0.9, 0.97, p)));
  };

  /* State ------------------------------------------------------------------------------------ */
  let activity = 0.5;
  let interruptTarget = 0;
  let velTarget = 0;
  let clock = 37;
  const apply = (dt: number) => {
    // Live share and packets ease over ~0.8 s.
    shared.uLive.value = damp(shared.uLive.value, 0.04 + activity * 0.26, 3.5, dt);
    shared.uPackets.value = damp(shared.uPackets.value, 0.15 + activity * 0.85, 3.5, dt);
    shared.uInterrupt.value = damp(shared.uInterrupt.value, interruptTarget, 1.4, dt);
  };
  apply(10);

  const tubePoint = new THREE.Vector3();
  const tubeNormal = new THREE.Vector3();
  function reframeRoutes(portal: THREE.Vector3, pipeline: THREE.Vector3, nextPath: THREE.Curve<THREE.Vector3> | null) {
    if (!arrival) return;
    path = nextPath;
    pathPts = path ? path.getSpacedPoints(240) : [];
    if (path) {
      zFrom = Math.max(...pathPts.map((p) => p.z)) + 3;
      zTo = Math.min(...pathPts.map((p) => p.z)) - 8;
    }
    arrival.copy(portal).lerp(pipeline, 0.3);
    centre(arrival.z, c2);
    arrival.x = c2.x;
    arrival.y = c2.y - 1.4 * S;
    curves.forEach((curve, lane) => {
      const controls = lane < 2 ? runwayControls[lane] : curve.points;
      const side = lane === 0 ? -1 : 1;
      for (let i = 0; i <= n; i++) {
        const z = lerp(zFrom, zTo, i / n);
        centre(z, c2);
        const x = lane < 2 ? side * (4.2 + Math.sin(i * 0.9 + lane) * 1.6) * S : routeOffsets[lane][i].x;
        const y = lane < 2 ? (-5.2 + Math.sin(i * 0.55 + lane * 2) * 1.1) * S : routeOffsets[lane][i].y;
        const p = controls[i].set(c2.x + x, c2.y + y, z);
        if (lane < 2) {
          const join = Math.exp(-Math.pow((z - arrival.z) / (11 * S), 2));
          p.x = lerp(p.x, arrival.x + side * 0.2 * S, join);
          p.y = lerp(p.y, arrival.y, join);
        }
      }
      if (lane < 2) {
        runwayJoins[lane].copy(arrival).x += side * 0.2 * S;
        curve.points = [...controls, runwayJoins[lane]].sort((a, b) => b.z - a.z);
      }
    });
    bakeRoutes();
    pathTex.needsUpdate = true;
    laneMat.uniforms.uStall.value = pad(stallFor(recoveryZ));
    tubeMesh.material.uniforms.uLen.value = pad(lengths);
    // Retessellate into the existing merged buffers. Indices, UVs, materials and texture stay
    // allocated; all route-dependent surfaces now agree with the GPU particle lookup.
    const position = tubeGeo.getAttribute('position') as THREE.BufferAttribute;
    const normal = tubeGeo.getAttribute('normal') as THREE.BufferAttribute;
    let vertex = 0;
    for (const curve of curves) {
      const frames = curve.computeFrenetFrames(tubeSegments, false);
      for (let i = 0; i <= tubeSegments; i++) {
        curve.getPointAt(i / tubeSegments, tubePoint);
        for (let j = 0; j <= 5; j++, vertex++) {
          const angle = j / 5 * TAU;
          tubeNormal.copy(frames.normals[i]).multiplyScalar(-Math.cos(angle))
            .addScaledVector(frames.binormals[i], Math.sin(angle)).normalize();
          normal.setXYZ(vertex, tubeNormal.x, tubeNormal.y, tubeNormal.z);
          position.setXYZ(vertex, tubePoint.x + 0.03 * S * tubeNormal.x,
            tubePoint.y + 0.03 * S * tubeNormal.y, tubePoint.z + 0.03 * S * tubeNormal.z);
        }
      }
    }
    position.needsUpdate = true;
    normal.needsUpdate = true;
    findJunctions();
    placeGates();
  }

  return {
    group,
    setArrival: reframeRoutes,
    setActivity(a) {
      activity = clamp01(a);
    },
    setInterrupted(on) {
      interruptTarget = on ? 1 : 0;
    },
    setRecoveryZ(z) {
      recoveryZ = z;
      shared.uRecoveryZ.value = z;
      laneMat.uniforms.uStall.value = pad(stallFor(z));
    },
    setVelocity(v) {
      velTarget = Math.max(-4, Math.min(4, v));
    },
    setEmphasis(e) {
      emphasis.value = clamp01(e);
    },
    update(f: WorldFrame) {
      const dt = Math.min(f.dt, 0.1);
      handover(f);
      bokehOpacity.value = 0.04 * (1 - 0.5 * (f.stations.portal ?? 0));
      if (f.reduced) {
        // A composed still: settle straight to the target state, no flow.
        apply(10);
        shared.uTwinkle.value = 0;
        velocity.value = 0;
        return;
      }
      shared.uTwinkle.value = 1;
      apply(dt);
      velocity.value = damp(velocity.value, velTarget, 6, dt);
      // Flow slows when traffic is light and stalls further while interrupted.
      clock += dt * lerp(0.35, 1.0, activity) * (1 - 0.25 * shared.uInterrupt.value);
      shared.uClock.value = clock;
      shared.uTime.value = f.t;
      shared.uWaveTime.value = f.t;
    },
    dispose() {
      disposeTree(group, [pathTex, routeTex]);
    },
  };
}

/** Concatenates indexed or non-indexed geometries with identical attribute layouts. */
export function mergeSimple(geos: THREE.BufferGeometry[]) {
  const out = new THREE.BufferGeometry();
  const names = Object.keys(geos[0].attributes);
  let vCount = 0;
  let iCount = 0;
  geos.forEach((g) => {
    vCount += g.getAttribute('position').count;
    iCount += g.index ? g.index.count : g.getAttribute('position').count;
  });
  names.forEach((nm) => {
    const size = geos[0].getAttribute(nm).itemSize;
    const arr = new Float32Array(vCount * size);
    let o = 0;
    geos.forEach((g) => {
      const a = g.getAttribute(nm) as THREE.BufferAttribute;
      arr.set(a.array as Float32Array, o);
      o += a.count * size;
    });
    out.setAttribute(nm, new THREE.BufferAttribute(arr, size));
  });
  const idx = new Uint32Array(iCount);
  let io = 0;
  let base = 0;
  geos.forEach((g) => {
    const c = g.getAttribute('position').count;
    if (g.index) {
      const src = g.index.array;
      for (let i = 0; i < src.length; i++) idx[io++] = src[i] + base;
    } else for (let i = 0; i < c; i++) idx[io++] = base + i;
    base += c;
  });
  out.setIndex(new THREE.BufferAttribute(idx, 1));
  return out;
}
