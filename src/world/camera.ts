import { CatmullRomCurve3, Vector3, type PerspectiveCamera } from 'three';

/**
 * The camera rig: one continuous path through the stations, driven by scroll.
 *
 * Scroll maps to a position `v` along the journey in station units (0 = hero, 1 = the portal,
 * 2 = pipeline, ...). Each station has a rest scroll (its section centred in the viewport);
 * between two rests `v` moves on a Hermite curve that slows into stations (dwell) and keeps
 * full speed through the portal. The world smooths `v` with its one smoothing rate, then the
 * rig evaluates position and aim on centripetal Catmull-Rom curves through authored keys, so
 * every frame is a pure function of `v`: fully reversible, and resize-safe (keys are rebuilt
 * from cached rects, never read per frame).
 *
 * Framing uses a shift lens: the camera keeps looking at its subject while the frustum is
 * moved so the subject lands beside the reading column, with no keystoning.
 */

export const STATIONS = ['hero', 'pipeline', 'recovery', 'registry', 'duplicates', 'speed', 'experience', 'about', 'contact'] as const;
export type StationName = (typeof STATIONS)[number];

/** The journey's sequence: the stations plus the portal between hero and pipeline. */
export const SEQUENCE = ['hero', 'portal', ...STATIONS.slice(1)] as const;
export type SeqName = (typeof SEQUENCE)[number];
export const seqIndex = (name: SeqName) => SEQUENCE.indexOf(name);

export interface Key {
  /** Position along the journey, in sequence units. */
  at: number;
  pos: Vector3;
  look: Vector3;
  /** Half-height of the view at unit depth (tan of half the vertical field of view). */
  zoom: number;
  /** Where the camera axis lands on screen (fractions of the viewport, from the top left). */
  ax: number;
  ay: number;
  /** FogExp2 density at this key. */
  fog: number;
}

export interface Pose {
  pos: Vector3;
  look: Vector3;
  zoom: number;
  ax: number;
  ay: number;
  fog: number;
}

export const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smooth01 = (x: number) => {
  const t = clamp01(x);
  return t * t * (3 - 2 * t);
};
/** Frame-rate independent exponential approach. */
export const approach = (from: number, to: number, rate: number, dt: number) => to + (from - to) * Math.exp(-rate * dt);

/** The world's one smoothing rate (1/s): camera, light, parts and lamp all share it. */
export const SMOOTH = 6.5;

/**
 * Cubic Hermite from 0 to 1 with end slopes m0, m1: a station dwells (slope < 1), the portal
 * keeps its speed (slope > 1 on both sides, so the gate goes by fast).
 */
export function hermite(f: number, m0: number, m1: number) {
  const t = clamp01(f);
  const t2 = t * t;
  const t3 = t2 * t;
  return (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) + (t3 - t2) * m1;
}

/**
 * Scroll (px) → journey position v, given each sequence point's rest scroll. Where the page has
 * a flight room for a leg (src/flight.ts) the camera flies exactly while that room crosses
 * the screen (`windows[i]` = [start, end] scroll of the flight that leaves stop i) and dwells
 * for the whole of the sections either side. Without a room it dwells for the first and last
 * 30% of the scroll between two rests and flies in the middle 40%. Into and out of the portal
 * it keeps its speed: the gate goes by in one continuous move.
 */
export function journey(scroll: number, rests: number[], windows: (readonly [number, number] | null)[] = []) {
  const n = rests.length;
  if (!n) return 0;
  if (scroll <= rests[0]) return 0;
  const gate = SEQUENCE.indexOf('portal');
  for (let i = 0; i < n - 1; i++) {
    const a = rests[i];
    const b = rests[i + 1];
    if (scroll < b) {
      const f = b > a ? (scroll - a) / (b - a) : 1;
      if (i + 1 === gate) return i + hermite((f - 0.2) / 0.8, 0, 1.6);
      if (i === gate) return i + hermite(f / 0.8, 1.6, 0);
      const win = windows[i];
      if (win && win[1] > win[0]) return i + hermite((scroll - win[0]) / (win[1] - win[0]), 0, 0);
      return i + hermite((f - 0.3) / 0.4, 0, 0);
    }
  }
  return n - 1;
}

/** Inverse of `journey` for whole stations: the scroll at which station i rests. */
export const restScroll = (i: number, rests: number[]) => rests[Math.max(0, Math.min(rests.length - 1, i))] ?? 0;

export class Rig {
  keys: Key[] = [];
  private posCurve: CatmullRomCurve3 | null = null;
  private lookCurve: CatmullRomCurve3 | null = null;
  private readonly tmp = new Vector3();

  setKeys(keys: Key[]) {
    this.keys = [...keys].sort((a, b) => a.at - b.at);
    this.posCurve = new CatmullRomCurve3(
      this.keys.map((k) => k.pos.clone()),
      false,
      'centripetal',
    );
    this.lookCurve = new CatmullRomCurve3(
      this.keys.map((k) => k.look.clone()),
      false,
      'centripetal',
    );
  }

  /** The path as a curve (world space), for objects that follow it. */
  get path() {
    return this.posCurve;
  }

  /** Evaluate the pose at journey position v. */
  pose(v: number, out: Pose) {
    const keys = this.keys;
    const n = keys.length;
    if (!n || !this.posCurve || !this.lookCurve) return out;
    let j = 0;
    while (j < n - 2 && v >= keys[j + 1].at) j++;
    const a = keys[j];
    const b = keys[Math.min(n - 1, j + 1)];
    const t = b.at > a.at ? clamp01((v - a.at) / (b.at - a.at)) : 0;
    const u = n > 1 ? (j + t) / (n - 1) : 0;
    this.posCurve.getPoint(u, out.pos);
    this.lookCurve.getPoint(u, out.look);
    const s = smooth01(t);
    out.zoom = lerp(a.zoom, b.zoom, s);
    out.ax = lerp(a.ax, b.ax, s);
    out.ay = lerp(a.ay, b.ay, s);
    out.fog = lerp(a.fog, b.fog, s);
    return out;
  }

  /** Direction of travel at v (unit vector), for effects keyed to the flight. */
  tangent(v: number, out: Vector3) {
    const keys = this.keys;
    const n = keys.length;
    if (!this.posCurve || n < 2) return out.set(0, 0, -1);
    let j = 0;
    while (j < n - 2 && v >= keys[j + 1].at) j++;
    const a = keys[j];
    const b = keys[j + 1];
    const t = b.at > a.at ? clamp01((v - a.at) / (b.at - a.at)) : 0;
    return this.posCurve.getTangent((j + t) / (n - 1), out);
  }
}

export const mkPose = (): Pose => ({ pos: new Vector3(), look: new Vector3(), zoom: 0.25, ax: 0.5, ay: 0.5, fog: 0.3 });

/**
 * An off-axis perspective projection: `zoom` is the half-height of the view at unit depth, and
 * the camera axis lands at (ax, ay) of a w×h viewport.
 */
export function applyLens(cam: PerspectiveCamera, w: number, h: number, zoom: number, ax: number, ay: number) {
  const n = cam.near;
  const s = h / (2 * zoom); // pixels per unit at unit depth
  const l = (-ax * w) / s;
  const r = ((1 - ax) * w) / s;
  const t = (ay * h) / s;
  const b = (-(1 - ay) * h) / s;
  cam.projectionMatrix.makePerspective(l * n, r * n, t * n, b * n, n, cam.far);
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
}

/** A camera position at `dist` from `center`, seen from azimuth/pitch (radians; az 0 = from +Z). */
export function orbit(center: Vector3, dist: number, az: number, pitch: number) {
  return new Vector3(
    center.x + Math.sin(az) * Math.cos(pitch) * dist,
    center.y + Math.sin(pitch) * dist,
    center.z + Math.cos(az) * Math.cos(pitch) * dist,
  );
}
