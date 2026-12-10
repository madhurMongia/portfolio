import { Vector2, Vector3, Vector4 } from 'three';

/*
 * The finish pass: the last full-screen pass on the high tier (after bloom and tone mapping).
 * It carries the lens: vignette toward the bench, the reading column's falloff, the gate's
 * flare, the flight streak, fine grain. Per-leg screen effects belong here too, keyed off
 * `uLeg` and `uP` (the world sets every uniform each frame, src/world/world.ts).
 */

/** After tone mapping: vignette toward the bench, the gate's flare, fine grain. */
export const FINISH = {
  uniforms: {
    tDiffuse: { value: null },
    uRes: { value: new Vector2(1, 1) },
    uTime: { value: 0 },
    uGrain: { value: 0.022 },
    uVig: { value: 0.42 },
    uFlash: { value: 0 },
    uBench: { value: new Vector3(10 / 255, 29 / 255, 30 / 255) },
    uFlare: { value: new Vector3(0.86, 0.82, 0.68) },
    uSide: { value: -1 },
    uScrim: { value: 0.55 },
    uScrimW: { value: 0.46 },
    uWarp: { value: 0 },
    // The flight being flown: leg 0 = hero to gate ... 8 = about to contact, and how far
    // along it (0..1). Per-leg screen effects key off these.
    uLeg: { value: 0 },
    uP: { value: 0 },
    // The gate as thick glass: its centre on screen (uv), its rim's radius (in screen heights)
    // and how strongly it bends the picture (0 = off).
    uRing: { value: new Vector3(0.5, 0.5, 1) },
    uRingK: { value: 0 },
    // A horizontal lens streak on the brightest things (the run down the speed lane).
    uStreak: { value: 0 },
    // The picture cut into rows that slide apart and re-align (speed to experience).
    uShear: { value: 0 },
    // An impact ring: centre (uv), radius (screen heights), strength (the 03:00 page).
    uPulse: { value: new Vector4(0.5, 0.5, 0, 0) },
    uRed: { value: new Vector3(0.69, 0.39, 0.35) },
    // The calm version's change of stop: the picture that was on screen, and how far the new
    // one has developed over it (1 = done; its lights come up first, its shadows last).
    tPrev: { value: null },
    uDevelop: { value: 1 },
    // Inline SMAA neighborhood blend (Pass 3) when no multi-tap flight warp/shear/ring/streak is active,
    // avoiding a full-resolution intermediate buffer write + read on stationary and reading frames.
    tSmaaWeights: { value: null },
    uSmaaInline: { value: 0 },
  },
  vertexShader: /* glsl */ `
uniform vec2 uRes;
varying vec2 vUv;
varying vec4 vSmaaOff;
void main() {
  vUv = uv;
  vec2 inv = 1.0 / max(uRes, vec2(1.0));
  vSmaaOff = uv.xyxy + inv.xyxy * vec4(1.0, 0.0, 0.0, -1.0);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`,
  fragmentShader: /* glsl */ `
uniform sampler2D tDiffuse;
uniform sampler2D tSmaaWeights;
uniform float uSmaaInline;
uniform vec2 uRes;
uniform float uTime;
uniform float uGrain;
uniform float uVig;
uniform float uFlash;
uniform vec3 uBench;
uniform vec3 uFlare;
uniform float uSide;
uniform float uScrim;
uniform float uScrimW;
uniform float uWarp;
uniform float uLeg;
uniform float uP;
uniform vec3 uRing;
uniform float uRingK;
uniform float uStreak;
uniform float uShear;
uniform vec4 uPulse;
uniform vec3 uRed;
uniform sampler2D tPrev;
uniform float uDevelop;
varying vec2 vUv;
varying vec4 vSmaaOff;
vec4 smaaBlend(vec2 texcoord) {
  vec4 a;
  a.xz = texture2D(tSmaaWeights, texcoord).xz;
  a.y = texture2D(tSmaaWeights, vSmaaOff.zw).g;
  a.w = texture2D(tSmaaWeights, vSmaaOff.xy).a;
  if (dot(a, vec4(1.0)) < 1e-5) {
    return texture2D(tDiffuse, texcoord);
  }
  vec2 off;
  off.x = a.a > a.b ? a.a : -a.b;
  off.y = a.g > a.r ? -a.g : a.r;
  if (abs(off.x) > abs(off.y)) off.y = 0.0;
  else off.x = 0.0;
  vec4 C = texture2D(tDiffuse, texcoord);
  vec2 inv = 1.0 / max(uRes, vec2(1.0));
  vec4 Cop = texture2D(tDiffuse, texcoord + sign(off) * inv);
  float s = max(abs(off.x), abs(off.y));
  C.xyz = pow(max(C.xyz, vec3(0.0)), vec3(2.2));
  Cop.xyz = pow(max(Cop.xyz, vec3(0.0)), vec3(2.2));
  vec4 mixed = mix(C, Cop, s);
  mixed.xyz = pow(max(mixed.xyz, vec3(0.0)), vec3(1.0 / 2.2));
  return mixed;
}
float hash(vec2 p) {
  p = fract(p * vec2(443.897, 441.423));
  p += dot(p, p.yx + 19.19);
  return fract((p.x + p.y) * p.x);
}
void main() {
  float aspect = uRes.x / uRes.y;
  // Where each colour is read from: the picture's own place, moved by whichever lens effect
  // the flight calls for. The three colours part a little wherever the picture bends.
  vec2 uvR = vUv;
  vec2 uvG = vUv;
  vec2 uvB = vUv;
  // Rows: the frame is cut into fourteen bands that slide apart sideways and come back.
  if (uShear > 0.002) {
    float band = floor(vUv.y * 14.0);
    float off = (hash(vec2(band, 3.0)) - 0.5) * uShear;
    uvR.x += off * 1.04;
    uvG.x += off;
    uvB.x += off * 0.96;
  }
  // The gate's rim as a band of thick glass sweeping outward over the lens.
  float ringGlow = 0.0;
  if (uRingK > 0.002) {
    vec2 rq = (vUv - uRing.xy) * vec2(aspect, 1.0);
    float rd = length(rq) - uRing.z;
    float rw = 0.05;
    float rg = max(0.0, rw - abs(rd)) / rw;
    vec2 rn = normalize(rq + 1e-5) * rg * 0.035 * uRingK / vec2(aspect, 1.0);
    uvR -= rn * 0.8;
    uvG -= rn;
    uvB -= rn * 1.2;
    ringGlow = exp(-rd * rd / (rw * rw * 0.2)) * uRingK;
  }
  vec4 c = (uShear > 0.002 || uRingK > 0.002)
    ? vec4(texture2D(tDiffuse, uvR).r, texture2D(tDiffuse, uvG).g, texture2D(tDiffuse, uvB).b, 1.0)
    : (uSmaaInline > 0.5 ? smaaBlend(vUv) : texture2D(tDiffuse, vUv));
  // Speed: the frame streaks outward from its centre, more toward the edges.
  if (uWarp > 0.002) {
    vec2 d = vUv - 0.5;
    vec2 o = d * dot(d, d) * uWarp * 0.34;
    vec3 acc = vec3(0.0);
    for (int i = 0; i < 6; i++) {
      float t = float(i) / 5.0;
      acc.r += texture2D(tDiffuse, uvR - o * t * 1.3).r;
      acc.g += texture2D(tDiffuse, uvG - o * t).g;
      acc.b += texture2D(tDiffuse, uvB - o * t * 0.7).b;
    }
    c.rgb = acc / 6.0;
  }
  // A lens streak: the brightest things smear sideways, as through an anamorphic lens.
  if (uStreak > 0.002) {
    vec3 st = vec3(0.0);
    for (int i = -4; i <= 4; i++) {
      float fi = float(i);
      st += max(texture2D(tDiffuse, vUv + vec2(fi * 7.0 / uRes.x, 0.0)).rgb - 0.72, 0.0) * (1.0 - abs(fi) / 5.0);
    }
    c.rgb += st * 0.45 * uStreak;
  }
  c.rgb += uFlare * ringGlow * 0.4;
  vec2 q = vUv - 0.5;
  q.x *= aspect;
  float r = length(q * vec2(0.82, 1.0));
  float v = smoothstep(0.32, 0.95, r);
  c.rgb = mix(c.rgb, uBench, v * uVig);
  // Behind the reading column: darker toward its side of the frame.
  float side = uSide < 0.0 ? vUv.x : 1.0 - vUv.x;
  float col = (1.0 - smoothstep(0.0, uScrimW, side)) * abs(uSide);
  c.rgb = mix(c.rgb, uBench, col * uScrim);
  // The gate: a soft brass flare from the centre while the camera crosses its plane.
  float f = uFlash * (1.0 - smoothstep(0.0, 0.9, r));
  c.rgb += uFlare * f * 0.3;
  // The page: a red ring opens from the clock when the last flap lands.
  if (uPulse.w > 0.002) {
    vec2 pq = (vUv - uPulse.xy) * vec2(aspect, 1.0);
    float pd = length(pq) - uPulse.z;
    c.rgb += uRed * uPulse.w * exp(-pd * pd / 0.0012);
  }
  if (uDevelop < 1.0) {
    vec3 was = texture2D(tPrev, vUv).rgb;
    float lit = sqrt(clamp(dot(c.rgb, vec3(0.299, 0.587, 0.114)), 0.0, 1.0));
    c.rgb = mix(was, c.rgb, smoothstep(0.0, 0.6, uDevelop * 1.4 - 0.4 * (1.0 - lit)));
  }
  float g = hash(vUv * uRes + fract(uTime * 7.31) * 913.0) - 0.5;
  // Grain sits in the shadows and mid-tones and thins out toward the lights.
  c.rgb += g * uGrain * (1.0 - 0.65 * smoothstep(0.25, 0.9, dot(c.rgb, vec3(0.299, 0.587, 0.114))));
  gl_FragColor = c;
}`,
};
