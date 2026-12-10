import { Simulation, type SimSnapshot, type SimVisualEvent } from './sim';
import { $, publishSim, reducedMotion } from './dom';

// ---------------------------------------------------------- recovery console
//
// One rAF loop steps the simulation, reads what it did (its outbox order,
// calls in flight and a log of events) and draws exactly that. Every token on
// the schematic is a real event id from the model; nothing moves on a timer of
// its own. The page also publishes each snapshot for the 3D instrument.

/** The 3D instrument scales its outbox pucks against this. */
const CAPACITY = 160;

const sim = new Simulation();
const consoleEl = $('[data-console]')!;
const toggleBtn = $<HTMLButtonElement>('[data-sim-toggle]')!;
const toggleLabel = $('[data-sim-toggle-label]')!;
const resetBtn = $<HTMLButtonElement>('[data-sim-reset]')!;
const rateInput = $<HTMLInputElement>('[data-sim-rate]')!;
const rateOut = $<HTMLOutputElement>('[data-sim-rate-out]')!;
const schematic = $('[data-schematic]')!;
const canvas = $<HTMLCanvasElement>('[data-schematic-canvas]')!;
const ctx = canvas.getContext('2d')!;
const traceEl = $('[data-trace]')!;
const statusEl = $('[data-sim-status]')!;
const metric = (k: string) => $(`[data-m="${k}"]`)!;
const stationEl = (k: string) => $(`[data-node="${k}"]`)!;
const stateEl = (k: string) => $(`[data-station-state="${k}"]`)!;
const stations = { source: stationEl('source'), outbox: stationEl('outbox'), breaker: stationEl('breaker'), service: stationEl('service') };
const states = { source: stateEl('source'), outbox: stateEl('outbox'), breaker: stateEl('breaker'), service: stateEl('service') };
const breakerSub = $('[data-station-sub="breaker"]')!;

const setText = (el: Element, text: string) => {
  if (el.textContent !== text) el.textContent = text;
};
const setFlag = (el: Element, name: string, on: boolean) => {
  if (el.classList.contains(name) !== on) el.classList.toggle(name, on);
};
const still = () => reducedMotion.matches;

/** A state phrase whose figure is set apart: "oldest" + "7.8 s". Words stay Plex Sans,
 *  the figure takes the console's readout face (.fig). Returns a setter. */
function phrase(el: Element) {
  const word = document.createTextNode('');
  const fig = document.createElement('span');
  fig.className = 'fig';
  el.replaceChildren(word, fig);
  return (w: string, f = '') => {
    const lead = f && w ? `${w} ` : w;
    if (word.data !== lead) word.data = lead;
    if (fig.textContent !== f) fig.textContent = f;
  };
}

// The plate is always dark, whatever the page theme is doing around it.
const INK = {
  porcelain: [237, 241, 232],
  silver: [191, 201, 194],
  brass: [200, 173, 113],
  red: [217, 138, 128],
  teal: [127, 176, 170],
  bench: [10, 29, 30],
  shade: [4, 14, 15],
} as const;
type Rgb = readonly [number, number, number];
const rgba = (c: Rgb, a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const mix = (a: Rgb, b: Rgb, t: number, alpha = 1) =>
  `rgba(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)},${alpha})`;
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
/** Frame-rate independent approach: covers ~63% of the gap every 1/k seconds. */
const approach = (from: number, to: number, k: number, dt: number) => to + (from - to) * Math.exp(-k * dt);

// ------------------------------------------------------------------ geometry

interface Path {
  xs: Float32Array;
  ys: Float32Array;
  cum: Float32Array;
  len: number;
  /** Arc length where the breaker's gap starts and ends. */
  gapFrom: number;
  gapTo: number;
}

interface Layout {
  w: number;
  h: number;
  bus: number;
  srcX: number;
  tray: { l: number; r: number; t: number; b: number };
  inner: { l: number; r: number; t: number; b: number };
  pivotX: number;
  contactX: number;
  blade: number;
  svcX: number;
  svcR: number;
  token: number;
  lanes: Path[];
}

type Pt = [number, number];

function cubic(a: Pt, b: Pt, c: Pt, d: Pt, n = 18): Pt[] {
  const out: Pt[] = [];
  for (let i = 1; i <= n; i++) {
    const t = i / n;
    const u = 1 - t;
    out.push([
      u * u * u * a[0] + 3 * u * u * t * b[0] + 3 * u * t * t * c[0] + t * t * t * d[0],
      u * u * u * a[1] + 3 * u * u * t * b[1] + 3 * u * t * t * c[1] + t * t * t * d[1],
    ]);
  }
  return out;
}

function makePath(pts: Pt[], gapStart: number, gapEnd: number): Path {
  const xs = new Float32Array(pts.length);
  const ys = new Float32Array(pts.length);
  const cum = new Float32Array(pts.length);
  let gapFrom = 0;
  let gapTo = 0;
  pts.forEach(([x, y], i) => {
    xs[i] = x;
    ys[i] = y;
    if (i) cum[i] = cum[i - 1] + Math.hypot(x - xs[i - 1], y - ys[i - 1]);
    if (i === gapStart) gapFrom = cum[i];
    if (i === gapEnd) gapTo = cum[i];
  });
  return { xs, ys, cum, len: cum[pts.length - 1], gapFrom, gapTo };
}

/** Point at fraction `u` of a path's length. */
function along(p: Path, u: number, out: { x: number; y: number }) {
  const d = clamp01(u) * p.len;
  let lo = 0;
  let hi = p.cum.length - 1;
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (p.cum[m] < d) lo = m;
    else hi = m;
  }
  const span = p.cum[hi] - p.cum[lo] || 1;
  const t = (d - p.cum[lo]) / span;
  out.x = p.xs[lo] + (p.xs[hi] - p.xs[lo]) * t;
  out.y = p.ys[lo] + (p.ys[hi] - p.ys[lo]) * t;
  return out;
}

let L: Layout;
let dpr = 1;

function layout(w: number): Layout {
  const narrow = w < 440;
  const h = narrow ? 136 : 156;
  const tray = { l: narrow ? 26 : 34, r: Math.round(w * (narrow ? 0.58 : 0.54)), t: 4, b: h - 4 };
  const pad = 7;
  // The top of the well carries its label; events stack below it.
  const inner = { l: tray.l + pad, r: tray.r - pad, t: tray.t + (narrow ? 28 : 30), b: tray.b - pad };
  const bus = tray.b - (narrow ? 20 : 22);
  const svcR = narrow ? 12 : 14;
  const svcX = w - svcR - 4;
  const blade = narrow ? 24 : 30;
  const mid = tray.r + (svcX - svcR - tray.r) * (narrow ? 0.42 : 0.48);
  const pivotX = Math.round(mid - blade / 2);
  const contactX = pivotX + blade;
  const gap = narrow ? 5 : 6;
  const n = sim.config.workers;
  const lanes: Path[] = [];
  for (let k = 0; k < n; k++) {
    const o = (k - (n - 1) / 2) * gap;
    const a: Pt = [tray.r + 1, bus + o];
    const b: Pt = [tray.r + 8, bus + o];
    const c: Pt = [pivotX - 6, bus + o * 0.15];
    const d: Pt = [contactX + 6, bus + o * 0.15];
    const e: Pt = [svcX - svcR - 10, bus + o * 0.5];
    const f: Pt = [svcX - svcR - 2, bus + o * 0.5];
    const midBC = (b[0] + c[0]) / 2;
    const midDE = (d[0] + e[0]) / 2;
    const pts: Pt[] = [a, b, ...cubic(b, [midBC, b[1]], [midBC, c[1]], c)];
    const gapStart = pts.length - 1;
    pts.push(d);
    const gapEnd = pts.length - 1;
    pts.push(...cubic(d, [midDE, d[1]], [midDE, e[1]], e), f);
    lanes.push(makePath(pts, gapStart, gapEnd));
  }
  return { w, h, bus, srcX: narrow ? 6 : 8, tray, inner, pivotX, contactX, blade, svcX, svcR, token: narrow ? 6 : 7, lanes };
}

function resize() {
  // The drawing's width is the canvas's own box, inside the plate's padding.
  const w = Math.max(240, Math.round(canvas.getBoundingClientRect().width));
  L = layout(w);
  dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(L.h * dpr);
  canvas.style.height = `${L.h}px`;
  // Station names sit under their part of the drawing.
  const place = (el: HTMLElement, x: number) => el.style.setProperty('--x', `${Math.round(x)}px`);
  place(stations.source, 0);
  place(stations.breaker, (L.pivotX + L.contactX) / 2);
  place(stations.service, L.w);
  // The outbox label is engraved in the top of the well itself.
  stations.outbox.style.setProperty('--x', `${Math.round(canvas.offsetLeft + L.tray.l + 9)}px`);
  stations.outbox.style.setProperty('--y', `${Math.round(canvas.offsetTop + L.tray.t + 7)}px`);
  draw(performance.now(), 0);
}

// ------------------------------------------------------------------- tokens

type Mode = 'queued' | 'call' | 'return' | 'deliver';

interface Token {
  id: number;
  x: number;
  y: number;
  size: number;
  mode: Mode;
  attempts: number;
  lane: number;
  probe: boolean;
  /** 0..1, how far along a call is towards timing out at a dead service. */
  doom: number;
  /** Start of a timed move (return or delivery), performance.now() ms. */
  t0: number;
  fx: number;
  fy: number;
  /** Where the model says it is: its outbox slot or its point on a lane. */
  tx: number;
  ty: number;
  seen: number;
  alpha: number;
}

interface Ripple {
  t0: number;
  probe: boolean;
}
interface Ghost {
  x: number;
  y: number;
  size: number;
}

const tokens = new Map<number, Token>();
const ripples: Ripple[] = [];
let ghosts: Ghost[] = [];
let ghostT0 = 0;
let frame = 0;
let lastSeq = sim.lastSeq;
let pitch = 12;
let pitchTarget = 12;
let bladeAngle = 0;
let srcFlash = 0;
let hitFlash = 0;
let ackT0 = -1;
// Motion vocabulary. Three kinds of movement, all caused by the model:
//  - transport: an event travelling to where the model says it is (rates are
//    the `approach` constant: higher is tighter);
//  - latch: the breaker blade settling into the state the model reports;
//  - timed moves for one-off happenings (a failed call returning, a delivery
//    landing, the ring it leaves).
const MOTION = {
  call: 34, // a token riding its call along a lane
  line: 18, // the outbox line shuffling forward or a token taking its place
  grow: 10, // token size and fade-in
  pack: 5, // the outbox re-packing as it fills or empties
  latch: 16, // breaker blade
  flash: 8, // a port or service lighting briefly when an event touches it
  returnMs: 320,
  deliverMs: 170,
  rippleMs: 560,
  ackMs: 260,
  resetMs: 280,
  /** On-screen crossing time for a call to a dead service; it then waits there until it times out. */
  reachMs: 170,
} as const;
const ANGLE = { closed: 0, 'half-open': -0.3, open: -0.92 } as const;
const PITCHES = [12, 9.5, 7.5, 6, 4.8, 3.8];

const pos = { x: 0, y: 0 };

function slot(i: number, out: { x: number; y: number }) {
  const { inner } = L;
  const cols = Math.max(1, Math.floor((inner.r - inner.l) / pitch));
  const row = Math.floor(i / cols);
  const j = i % cols;
  // A serpentine line, head at the bottom right next to the exit: removing the
  // head moves every event one step along the line.
  const jj = row % 2 === 0 ? j : cols - 1 - j;
  out.x = inner.r - pitch * (jj + 0.5);
  out.y = inner.b - pitch * (row + 0.5);
  return out;
}

function capacityAt(p: number) {
  const { inner } = L;
  return Math.max(1, Math.floor((inner.r - inner.l) / p)) * Math.max(1, Math.floor((inner.b - inner.t) / p));
}

function choosePitch(queued: number) {
  const fit = PITCHES.find((p) => capacityAt(p) >= queued + 2) ?? PITCHES[PITCHES.length - 1];
  // Grow back only with room to spare, so a hovering queue doesn't flap.
  if (fit > pitchTarget && capacityAt(fit) < queued * 1.25 + 6) return;
  pitchTarget = fit;
}

function spawn(id: number, x: number, y: number, size: number): Token {
  const t: Token = { id, x, y, size, mode: 'queued', attempts: 0, lane: 0, probe: false, doom: 0, t0: 0, fx: x, fy: y, tx: x, ty: y, seen: frame, alpha: 1 };
  tokens.set(id, t);
  return t;
}

/** Fold the model's new events into the drawing and the trace. */
function absorb(events: SimVisualEvent[], s: SimSnapshot, now: number) {
  for (const e of events) {
    narrate(e, s);
    if (e.kind === 'arrive') {
      srcFlash = 1;
      if (!tokens.has(e.id)) spawn(e.id, L.srcX + 6, L.bus, L.token * 0.8);
    } else if (e.kind === 'deliver') {
      const t = tokens.get(e.id);
      if (t) {
        t.mode = 'deliver';
        t.t0 = now;
        t.fx = t.x;
        t.fy = t.y;
      }
      if (ripples.length < 9) ripples.push({ t0: now, probe: !!t?.probe });
    } else if (e.kind === 'retry') {
      hitFlash = 1;
      const t = tokens.get(e.id);
      if (t) {
        t.mode = 'return';
        t.lane = Math.max(0, e.worker);
        t.t0 = now;
      }
    } else if (e.kind === 'close') {
      ackT0 = now;
    }
  }
}

function place(s: SimSnapshot, now: number, dt: number) {
  const v = sim.visual();
  const calm = still();
  choosePitch(v.queue.length);
  pitch = calm ? pitchTarget : approach(pitch, pitchTarget, MOTION.pack, dt);
  const cap = capacityAt(pitch);
  const qSize = Math.max(2.2, pitch * 0.66);
  frame++;

  // Calls in flight sit on their worker's lane, as far along as the call is.
  for (const c of v.calls) {
    let t = tokens.get(c.id);
    if (!t) t = spawn(c.id, L.lanes[c.worker].xs[0], L.lanes[c.worker].ys[0], L.token);
    if (t.mode !== 'call') {
      t.mode = 'call';
      t.lane = c.worker;
    }
    t.seen = frame;
    t.probe = c.probe;
    t.attempts = c.attempts;
    // A healthy call crosses the wire in the time it takes. A call to a dead
    // service reaches it, then sits there until it times out.
    const p = s.downstreamUp ? c.elapsedMs / c.durationMs : Math.min(1, c.elapsedMs / MOTION.reachMs);
    t.doom = s.downstreamUp ? 0 : clamp01(c.elapsedMs / c.durationMs);
    along(L.lanes[c.worker], calm ? (p < 1 ? 0.62 : 1) : p, pos);
    if (calm) {
      t.x = pos.x;
      t.y = pos.y;
    } else {
      t.x = approach(t.x, pos.x, MOTION.call, dt);
      t.y = approach(t.y, pos.y, MOTION.call, dt);
    }
    t.size = approach(t.size, L.token, MOTION.grow, dt);
  }

  // The outbox, head first.
  const shown = Math.min(v.queue.length, cap);
  for (let i = 0; i < shown; i++) {
    const ev = v.queue[i];
    slot(i, pos);
    let t = tokens.get(ev.id);
    if (!t) {
      t = spawn(ev.id, pos.x, pos.y, qSize);
      t.alpha = calm ? 1 : 0;
    }
    t.seen = frame;
    t.tx = pos.x;
    t.ty = pos.y;
    t.attempts = ev.attempts;
    t.probe = false;
    t.doom = 0;
    if (t.mode === 'call' || t.mode === 'deliver') t.mode = 'queued';
    if (t.mode === 'return') {
      // Back along the lane it went out on, then into its place at the head.
      const k = calm ? 1 : (now - t.t0) / MOTION.returnMs;
      if (k < 1) {
        along(L.lanes[t.lane], 1 - easeInOut(k), pos);
        t.x = pos.x;
        t.y = pos.y;
        continue;
      }
      t.mode = 'queued';
    }
    if (calm) {
      t.x = pos.x;
      t.y = pos.y;
      t.size = qSize;
    } else {
      t.x = approach(t.x, pos.x, MOTION.line, dt);
      t.y = approach(t.y, pos.y, MOTION.line, dt);
      t.size = approach(t.size, qSize, MOTION.grow, dt);
      t.alpha = approach(t.alpha, 1, MOTION.grow, dt);
    }
  }

  for (const [id, t] of tokens) {
    if (t.mode === 'deliver') {
      if (calm || now - t.t0 > MOTION.deliverMs) tokens.delete(id);
    } else if (t.seen !== frame) tokens.delete(id);
  }
}

// ------------------------------------------------------------------ drawing

function roundRect(x: number, y: number, w: number, h: number, r: number) {
  if (w < 5) ctx.rect(x, y, w, h);
  else ctx.roundRect(x, y, w, h, r);
}

function strokePath(p: Path, from: number, to: number) {
  ctx.beginPath();
  along(p, from / p.len, pos);
  ctx.moveTo(pos.x, pos.y);
  for (let i = 0; i < p.cum.length; i++) {
    if (p.cum[i] <= from || p.cum[i] >= to) continue;
    ctx.lineTo(p.xs[i], p.ys[i]);
  }
  along(p, to / p.len, pos);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
}

let snap: SimSnapshot = sim.snapshot();

function draw(now: number, dt: number) {
  if (!L) return;
  const s = snap;
  const calm = still();
  const { w, h, bus, tray, pivotX, contactX, blade, svcX, svcR } = L;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Webhooks: a terminal block that brightens as events arrive.
  srcFlash = calm ? 0 : approach(srcFlash, 0, MOTION.flash, dt);
  ctx.fillStyle = mix(INK.silver, INK.brass, srcFlash, 0.26 + srcFlash * 0.5);
  ctx.fillRect(L.srcX - 2, bus - 11, 4, 22);
  ctx.strokeStyle = rgba(INK.brass, 0.42);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(L.srcX + 5, bus);
  ctx.lineTo(tray.l - 1, bus);
  ctx.stroke();

  // Outbox: a deeper pocket milled into the plate, lit like the plate itself. The lamp
  // is upper left, so the top and left walls are in shade and the bottom and right
  // walls catch a line of light. Square corners, no outline.
  {
    const { l, r, t, b } = tray;
    ctx.fillStyle = rgba(INK.bench, 0.42);
    ctx.fillRect(l, t, r - l, b - t);
    ctx.fillStyle = rgba(INK.shade, 0.7);
    ctx.fillRect(l, t, r - l, 1);
    ctx.fillRect(l, t + 1, 1, b - t - 1);
    ctx.fillStyle = rgba(INK.shade, 0.22);
    ctx.fillRect(l + 1, t + 1, r - l - 1, 3);
    ctx.fillStyle = rgba(INK.porcelain, 0.1);
    ctx.fillRect(l + 1, b - 1, r - l - 1, 1);
    ctx.fillRect(r - 1, t + 1, 1, b - t - 2);
  }

  // Lanes. One per worker; brass while that worker has a call out.
  const busy = new Set<number>();
  for (const t of tokens.values()) if (t.mode === 'call') busy.add(t.lane);
  ctx.lineWidth = 1;
  L.lanes.forEach((p, k) => {
    const on = busy.has(k);
    ctx.strokeStyle = on ? rgba(INK.brass, 0.5) : rgba(INK.silver, 0.14);
    strokePath(p, 0, p.gapFrom);
    ctx.strokeStyle = on && s.downstreamUp ? rgba(INK.brass, 0.5) : on ? rgba(INK.red, 0.4) : rgba(INK.silver, 0.14);
    strokePath(p, p.gapTo, p.len);
  });

  // Breaker: a knife switch on a three-position dial.
  const target = ANGLE[s.breaker];
  bladeAngle = calm ? target : approach(bladeAngle, target, MOTION.latch, dt);
  const dialR = blade + 10;
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgba(INK.silver, 0.22);
  ctx.beginPath();
  ctx.arc(pivotX, bus, dialR, ANGLE.open, ANGLE['half-open'] + 0.12);
  ctx.stroke();
  if (s.breaker === 'open') {
    // Time to the next probe, swept along the dial from open towards half-open,
    // where the blade will drop to let one probe through.
    const done = clamp01(1 - s.probeCountdown / sim.config.cooldownMs);
    const head = ANGLE.open + (ANGLE['half-open'] - ANGLE.open) * done;
    ctx.lineWidth = 3;
    ctx.strokeStyle = rgba(INK.red, 0.2);
    ctx.beginPath();
    ctx.arc(pivotX, bus, dialR, ANGLE.open, ANGLE['half-open']);
    ctx.stroke();
    ctx.strokeStyle = rgba(INK.red, 0.95);
    ctx.beginPath();
    ctx.arc(pivotX, bus, dialR, ANGLE.open, head);
    ctx.stroke();
    ctx.fillStyle = rgba(INK.porcelain, 0.95);
    ctx.beginPath();
    ctx.arc(pivotX + Math.cos(head) * dialR, bus + Math.sin(head) * dialR, 2, 0, Math.PI * 2);
    ctx.fill();
  }
  // Ticks for the two raised positions; closed is the blade on its contact.
  for (const name of ['open', 'half-open'] as const) {
    const a = ANGLE[name];
    const here = name === s.breaker;
    ctx.strokeStyle = here ? rgba(INK.porcelain, 0.9) : rgba(INK.silver, 0.42);
    ctx.lineWidth = here ? 1.75 : 1;
    ctx.beginPath();
    ctx.moveTo(pivotX + Math.cos(a) * (dialR - 4), bus + Math.sin(a) * (dialR - 4));
    ctx.lineTo(pivotX + Math.cos(a) * (dialR + 4), bus + Math.sin(a) * (dialR + 4));
    ctx.stroke();
  }
  const bladeInk = s.breaker === 'open' ? rgba(INK.red, 1) : s.breaker === 'half-open' || busy.size ? rgba(INK.brass, 1) : rgba(INK.silver, 0.9);
  ctx.strokeStyle = bladeInk;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(pivotX, bus);
  ctx.lineTo(pivotX + Math.cos(bladeAngle) * (blade + 1), bus + Math.sin(bladeAngle) * (blade + 1));
  ctx.stroke();
  ctx.fillStyle = rgba(INK.silver, 0.95);
  for (const x of [pivotX, contactX]) {
    ctx.beginPath();
    ctx.arc(x, bus, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Loyalty: a solid ring when up; broken and struck through when down.
  hitFlash = calm ? 0 : approach(hitFlash, 0, MOTION.flash, dt);
  if (s.downstreamUp) {
    ctx.strokeStyle = rgba(INK.porcelain, 0.9);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(svcX, bus, svcR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = rgba(INK.teal, 0.95);
    ctx.beginPath();
    ctx.arc(svcX, bus, svcR * 0.42, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.strokeStyle = rgba(INK.red, 0.95);
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 3.2]);
    ctx.beginPath();
    ctx.arc(svcX, bus, svcR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    const r = svcR * 0.5;
    ctx.beginPath();
    ctx.moveTo(svcX - r, bus - r);
    ctx.lineTo(svcX + r, bus + r);
    ctx.moveTo(svcX + r, bus - r);
    ctx.lineTo(svcX - r, bus + r);
    ctx.stroke();
    if (hitFlash > 0.02) {
      ctx.strokeStyle = rgba(INK.red, hitFlash * 0.7);
      ctx.beginPath();
      ctx.arc(svcX, bus, svcR + 3 + (1 - hitFlash) * 5, Math.PI * 0.72, Math.PI * 1.28);
      ctx.stroke();
    }
  }

  // Each delivery lands as a ring at the service: the drain is audible to the eye.
  for (let i = ripples.length - 1; i >= 0; i--) {
    const k = (now - ripples[i].t0) / MOTION.rippleMs;
    if (k >= 1 || calm) {
      ripples.splice(i, 1);
      continue;
    }
    const e = 1 - Math.pow(1 - k, 3);
    ctx.strokeStyle = rgba(INK.brass, (1 - k) * (ripples[i].probe ? 0.9 : 0.34));
    ctx.lineWidth = ripples[i].probe ? 1.5 : 1;
    ctx.beginPath();
    ctx.arc(svcX, bus, svcR + 2 + e * 9, 0, Math.PI * 2);
    ctx.stroke();
  }

  // A successful probe's answer runs back to the breaker as it closes.
  if (ackT0 >= 0 && !calm) {
    const k = (now - ackT0) / MOTION.ackMs;
    if (k >= 1) ackT0 = -1;
    else {
      const lane = L.lanes[1];
      along(lane, 1 - easeInOut(k) * (1 - lane.gapFrom / lane.len), pos);
      ctx.fillStyle = rgba(INK.brass, 1 - k * 0.6);
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  } else ackT0 = -1;

  // Reset: the old run's events fade out where they were.
  if (ghosts.length) {
    const k = calm ? 1 : (now - ghostT0) / MOTION.resetMs;
    if (k >= 1) ghosts = [];
    else {
      ctx.fillStyle = rgba(INK.silver, 0.8 * (1 - k));
      ctx.beginPath();
      for (const g of ghosts) roundRect(g.x - g.size / 2, g.y - g.size / 2 + k * 6, g.size, g.size, 1.5);
      ctx.fill();
    }
  }

  // Waiting events: settled ones in silver, or red once a call for them has
  // failed. While they move along the line (arriving, or shuffling forward as
  // the head is dispatched) they warm towards brass, the colour of work moving.
  const buckets: Token[][] = [[], [], [], [], []];
  const failed: Token[] = [];
  const moving: Token[] = [];
  for (const t of tokens.values()) {
    if (t.mode !== 'queued' || t.alpha < 0.98) {
      moving.push(t);
      continue;
    }
    if (t.attempts > 0) {
      failed.push(t);
      continue;
    }
    const travel = Math.hypot(t.tx - t.x, t.ty - t.y);
    buckets[Math.round(clamp01(travel / 24) * 4)].push(t);
  }
  buckets.forEach((list, b) => {
    if (!list.length) return;
    ctx.fillStyle = mix(INK.silver, INK.brass, b / 4, 0.88 + b * 0.03);
    ctx.beginPath();
    for (const t of list) roundRect(t.x - t.size / 2, t.y - t.size / 2, t.size, t.size, 1.5);
    ctx.fill();
  });
  ctx.fillStyle = rgba(INK.red, 0.95);
  ctx.beginPath();
  for (const t of failed) roundRect(t.x - t.size / 2, t.y - t.size / 2, t.size, t.size, 1.5);
  ctx.fill();

  for (const t of moving) {
    let size = t.size;
    let alpha = t.alpha;
    let x = t.x;
    let y = t.y;
    let ink: string;
    if (t.mode === 'deliver') {
      const k = clamp01((now - t.t0) / MOTION.deliverMs);
      x = t.fx + (svcX - t.fx) * k;
      y = t.fy + (bus - t.fy) * k;
      size *= 1 - k * 0.6;
      alpha *= 1 - k;
      ink = rgba(INK.brass, alpha);
    } else if (t.mode === 'return') {
      ink = rgba(INK.red, alpha);
    } else if (t.mode === 'call') {
      ink = mix(INK.brass, INK.red, t.doom, alpha);
    } else {
      // Fading into a slot that has just come into view.
      ink = rgba(t.attempts > 0 ? INK.red : INK.silver, alpha * 0.88);
    }
    ctx.fillStyle = ink;
    ctx.beginPath();
    if (t.probe) {
      // The probe is a real event, drawn as a ring so it reads as the one test call.
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.75;
      ctx.arc(x, y, size * 0.75, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = rgba(INK.brass, 0.18);
      ctx.beginPath();
      ctx.arc(x, y, size * 1.6, 0, Math.PI * 2);
      ctx.fill();
    } else {
      roundRect(x - size / 2, y - size / 2, size, size, 1.5);
      ctx.fill();
    }
  }

  // More waiting than the well can show: say how many, in numbers.
  const cap = capacityAt(pitch);
  if (s.queued > cap) {
    ctx.font = '600 12px "IBM Plex Sans", sans-serif';
    ctx.fillStyle = rgba(INK.porcelain, 0.9);
    ctx.textBaseline = 'top';
    ctx.textAlign = 'right';
    ctx.fillText(`+${(s.queued - cap).toLocaleString('en')} more`, L.tray.r - 9, L.tray.t + 9);
    ctx.textAlign = 'left';
  }
}

// -------------------------------------------------------------------- trace

const fmtClock = (ms: number) => {
  const s = Math.floor(ms / 1000);
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}.${Math.floor((ms % 1000) / 100)}`;
};
const fmtSec = (ms: number) => `${(ms / 1000).toFixed(1)}\u00a0s`; // never orphan the unit
const TRACE_LINES = 7;

type Level = 'info' | 'warn' | 'error';
function trace(clock: number, level: Level, text: string) {
  const li = document.createElement('li');
  li.className = `is-${level}`;
  if (!still()) li.classList.add('is-new');
  const t = document.createElement('time');
  t.textContent = fmtClock(clock);
  // Only warnings and errors carry a level; routine lines leave the column empty.
  const lv = document.createElement('b');
  lv.textContent = level === 'info' ? '' : level;
  const span = document.createElement('span');
  span.textContent = text;
  li.append(t, lv, span);
  traceEl.append(li);
  while (traceEl.children.length > TRACE_LINES) traceEl.firstElementChild!.remove();
}

// Screen readers hear state changes, not the log: one short sentence, settled.
let announceTimer = 0;
function announce(text: string) {
  window.clearTimeout(announceTimer);
  announceTimer = window.setTimeout(() => setText(statusEl, text), 450);
}

let outageAt = -1; // sim clock when the service went down
let probes = 0; // probes sent during this outage
let drainFrom = -1;
let backlog = 0;
let lastProbe = -1; // id of the probe in flight, if any

function seedTrace() {
  traceEl.replaceChildren();
  outageAt = -1;
  probes = 0;
  drainFrom = -1;
  backlog = 0;
  trace(0, 'info', `outbox empty, breaker closed, loyalty up`);
}

function narrate(e: SimVisualEvent, s: SimSnapshot) {
  switch (e.kind) {
    case 'retry':
      // A failed probe is reported with the breaker reopening, just after.
      if (e.id !== lastProbe) trace(e.t, 'warn', `event ${e.id} timed out after ${sim.config.timeoutMs} ms, requeued`);
      break;
    case 'open':
      if (lastProbe >= 0) trace(e.t, 'warn', `probe ${probes} timed out, open for ${fmtSec(sim.config.cooldownMs)}`);
      else {
        trace(e.t, 'error', `breaker open after ${sim.config.tripAfter} timeouts, calls stopped`);
        announce('Breaker open. New events wait in the outbox.');
      }
      lastProbe = -1;
      break;
    case 'probe':
      // Probes are numbered per outage, so one line per window is enough: the send is
      // logged once, and every probe after it shows up only as its result.
      probes++;
      lastProbe = e.id;
      if (probes === 1) trace(e.t, 'info', `half-open, probe 1 sends event ${e.id}`);
      break;
    case 'close':
      backlog = s.queued;
      drainFrom = e.t;
      trace(e.t, 'info', lastProbe >= 0 ? `probe ${probes} delivered, breaker closed` : 'breaker closed');
      lastProbe = -1;
      if (backlog) trace(e.t, 'info', `draining ${backlog} waiting events`);
      announce(`Breaker closed. Draining ${backlog} waiting events.`);
      probes = 0;
      break;
  }
}
function watchDrain(s: SimSnapshot) {
  if (drainFrom < 0 || s.breaker !== 'closed' || s.queued > 2) return;
  const lost = s.received - s.processed - s.queued - s.inFlight;
  const secs = fmtSec(s.clock - drainFrom);
  trace(s.clock, 'info', `drained ${backlog} in ${secs}: ${lost} lost, ${sim.duplicates} duplicates`);
  announce(`Backlog of ${backlog} drained in ${secs}. Nothing lost.`);
  drainFrom = -1;
}

// ----------------------------------------------------------------- readouts

function render(s: SimSnapshot) {
  // The ledger: accepted = delivered + in outbox + in flight + lost.
  setText(metric('received'), s.received.toLocaleString('en'));
  setText(metric('inflight'), String(s.inFlight));
  setText(metric('queued'), s.queued.toLocaleString('en'));
  setText(metric('rate'), `${Math.round(s.throughput)}/s`);
  setText(metric('processed'), s.processed.toLocaleString('en'));
  setText(metric('retried'), s.retried.toLocaleString('en'));
  // Lost is derived from the conservation invariant, not hard-coded.
  const lost = s.received - s.processed - s.queued - s.inFlight;
  setText(metric('dropped'), lost.toLocaleString('en'));
  setFlag(metric('dropped'), 'is-bad', lost !== 0);
  setText(metric('p95'), s.p95 ? `${(s.p95 / 1000).toFixed(2)}\u00a0s` : '–');

  setText(states.source, `${sim.config.arrivalRate}/s`);
  const head = sim.visual().queue[0];
  if (head) setOutbox('oldest', fmtSec(s.clock - head.enqueuedAt));
  else setOutbox('empty');
  setText(states.breaker, s.breaker);
  if (s.breaker === 'open') setBreakerSub('probe in', fmtSec(s.probeCountdown));
  else setBreakerSub(s.breaker === 'half-open' ? 'one probe out' : '');
  setFlag(stations.breaker, 'is-bad', s.breaker === 'open');
  setFlag(stations.breaker, 'is-warn', s.breaker === 'half-open');
  setText(states.service, s.downstreamUp ? 'up' : 'down');
  setFlag(stations.service, 'is-bad', !s.downstreamUp);

  const down = !s.downstreamUp;
  if (toggleBtn.dataset.down !== String(down)) {
    toggleBtn.dataset.down = String(down);
    setText(toggleLabel, down ? 'Restore the service' : 'Cut the service');
  }
}

const setOutbox = phrase(states.outbox);
const setBreakerSub = phrase(breakerSub);

// --------------------------------------------------------------------- loop

let simRaf = 0;
let simLast = 0;
let lastRender = -1e9;
let consoleVisible = false;
/** Readouts are text: refreshing them ten times a second is plenty, and keeps the
 *  per-frame work to stepping the model and painting one canvas. */
const READOUT_MS = 100;

function simLoop(now: number) {
  simRaf = 0;
  const dtMs = simLast ? Math.min(250, now - simLast) : 16;
  simLast = now;
  sim.step(dtMs);
  snap = sim.snapshot();
  const events = sim.eventsSince(lastSeq);
  lastSeq = sim.lastSeq;
  absorb(events, snap, now);
  watchDrain(snap);
  place(snap, now, dtMs / 1000);
  draw(now, dtMs / 1000);
  if (now - lastRender >= READOUT_MS) {
    lastRender = now;
    render(snap);
  }
  publishSim({ ...snap, capacity: CAPACITY });
  if (consoleVisible && !document.hidden) simRaf = requestAnimationFrame(simLoop);
}

function startSim() {
  if (simRaf) return;
  simLast = 0;
  simRaf = requestAnimationFrame(simLoop);
}

new IntersectionObserver(([e]) => {
  consoleVisible = e.isIntersecting;
  if (consoleVisible) startSim();
}).observe(consoleEl);
document.addEventListener('visibilitychange', () => consoleVisible && !document.hidden && startSim());
new ResizeObserver(() => resize()).observe(schematic);

// ----------------------------------------------------------------- controls

toggleBtn.addEventListener('click', () => {
  const down = sim.toggleOutage();
  const s = sim.snapshot();
  if (down) {
    outageAt = s.clock;
    trace(s.clock, 'warn', 'loyalty stopped answering');
    announce('Loyalty service down. Events are kept in the outbox.');
  } else {
    const wait = s.breaker === 'open' && s.probeCountdown >= 100 ? `, probe in ${fmtSec(s.probeCountdown)}` : '';
    trace(s.clock, 'info', `loyalty back${outageAt >= 0 ? ` after ${fmtSec(s.clock - outageAt)}` : ''}${wait}`);
    announce(s.breaker === 'closed' ? 'Loyalty service restored.' : 'Loyalty service restored. The breaker closes after the next probe succeeds.');
    outageAt = -1;
  }
  snap = s;
  render(s);
  startSim();
});

resetBtn.addEventListener('click', () => {
  // Reset is synchronous and the loop keeps running: no race to lose.
  ghosts = [...tokens.values()].map((t) => ({ x: t.x, y: t.y, size: t.size }));
  ghostT0 = performance.now();
  tokens.clear();
  ripples.length = 0;
  ackT0 = -1;
  lastProbe = -1;
  sim.reset();
  sim.setArrivalRate(Number(rateInput.value));
  lastSeq = sim.lastSeq;
  snap = sim.snapshot();
  seedTrace();
  announce('Simulation reset. Loyalty up, outbox empty.');
  render(snap);
  draw(performance.now(), 0);
  startSim();
});

function syncRate() {
  const r = Number(rateInput.value);
  sim.setArrivalRate(r);
  rateOut.textContent = `${r} events/s`;
  rateInput.setAttribute('aria-valuetext', `${r} events per second`);
}
rateInput.addEventListener('input', syncRate);
// Arrow keys fire a change per step; log the setting once it has settled.
let rateLogTimer = 0;
rateInput.addEventListener('change', () => {
  window.clearTimeout(rateLogTimer);
  rateLogTimer = window.setTimeout(() => trace(sim.snapshot().clock, 'info', `traffic set to ${rateInput.value} events/s`), 600);
});

// The fader's scale has one graduation per step.
rateInput.style.setProperty('--steps', String((Number(rateInput.max) - Number(rateInput.min)) / Number(rateInput.step || 1)));
syncRate();
seedTrace();
resize();
render(snap);
