// The page's own clock, tweens and scroll triggers (src/motion.ts and src/stage.ts use nothing
// else to move things). One requestAnimationFrame loop runs the tweens and then every listener,
// in the order they were added. Tweens write x, y, rotation, skew and scale through one pose per
// element, so two of them on the same element compose into one transform instead of replacing
// each other. Scroll triggers are measured together, in one pass that only reads, and are then
// a comparison of two numbers per trigger for every scroll.

// ------------------------------------------------------------------ eases

type Curve = (p: number) => number;
export type Ease = 'none' | `power${1 | 2 | 3 | 4}.${'in' | 'out' | 'inOut'}`;

const curves: Record<string, Curve> = { none: (p) => p };
/** `powerN` is the polynomial of degree N + 1: power2.out is 1 - (1 - p)^3. */
function curve(name: Ease): Curve {
  let fn = curves[name];
  if (!fn) {
    const [base, kind] = name.split('.');
    const n = Number(base.slice(5)) + 1;
    fn = curves[name] =
      kind === 'in' ? (p) => p ** n : kind === 'out' ? (p) => 1 - (1 - p) ** n : (p) => (p < 0.5 ? (p * 2) ** n / 2 : 1 - ((1 - p) * 2) ** n / 2);
  }
  return fn;
}

export const clamp = (min: number, max: number, value: number) => (value < min ? min : value > max ? max : value);

// ------------------------------------------------------------------ the clock

/** Anything the clock plays: it starts at `start` (seconds on the clock) and lasts `dur`. */
interface Anim {
  start: number;
  dur: number;
  /** In the running list. */
  on: boolean;
  killed: boolean;
  /** `t` is the time since `start`, never more than `dur`. */
  render(t: number): void;
}

/** Times to a tenth of a microsecond: a frame that lands on a start or an end has reached it. */
const precise = (seconds: number) => Math.round(seconds * 1e7) / 1e7;

type Tick = (time: number) => void;
const ticks: Tick[] = [];
const running: Anim[] = [];
let frameId = 0;
let tickAt = 0;
/** The time of the last frame, in seconds. What starts between two frames starts from it. */
let now = 0;

function runTweens() {
  const count = running.length;
  let keep = 0;
  for (let i = 0; i < count; i++) {
    const anim = running[i];
    if (anim.killed) {
      anim.on = false;
      continue;
    }
    const t = precise(now - anim.start);
    if (t >= anim.dur) {
      // Off the list first: its last frame may start it again, at the end of the list.
      anim.on = false;
      anim.render(anim.dur);
      continue;
    }
    if (t >= 0) anim.render(t);
    running[keep++] = anim;
  }
  // What a callback started during this pass plays from the next frame.
  for (let i = count; i < running.length; i++) running[keep++] = running[i];
  running.length = keep;
}

// Real time, never smoothed: after a hidden tab comes back, everything is where the clock says.
function frame() {
  frameId = requestAnimationFrame(frame);
  now = performance.now() / 1000;
  runTweens();
  for (tickAt = 0; tickAt < ticks.length; tickAt++) ticks[tickAt](now);
  if (!ticks.length && !running.length) {
    cancelAnimationFrame(frameId);
    frameId = 0;
  }
}

function wake() {
  if (frameId) return;
  now = performance.now() / 1000;
  frameId = requestAnimationFrame(frame);
}

function launch(anim: Anim, delay = 0) {
  wake();
  anim.start = now + delay;
  anim.killed = false;
  if (anim.on) return;
  anim.on = true;
  running.push(anim);
}

export const ticker = {
  /** Calls `fn` on every frame, after the tweens and after the listeners added before it. */
  add(fn: Tick) {
    ticks.push(fn);
    wake();
  },
  remove(fn: Tick) {
    const i = ticks.indexOf(fn);
    if (i < 0) return;
    ticks.splice(i, 1);
    if (i <= tickAt) tickAt--;
  },
};

// ------------------------------------------------------------------ poses

/**
 * What the engine has written to an element's transform. A pose starts at rest: a transform
 * from the stylesheet is not read, and the inline one replaces it.
 */
interface Pose {
  x: number;
  y: number;
  xPercent: number;
  yPercent: number;
  rotate: number;
  skewY: number;
  scaleX: number;
  scaleY: number;
}
type PoseKey = keyof Pose;

const poses = new WeakMap<HTMLElement, Pose>();
function poseOf(el: HTMLElement): Pose {
  let pose = poses.get(el);
  if (!pose) poses.set(el, (pose = { x: 0, y: 0, xPercent: 0, yPercent: 0, rotate: 0, skewY: 0, scaleX: 1, scaleY: 1 }));
  return pose;
}

/** One transform from a pose. `moving` asks for a layer of its own while a tween is under way. */
function compose(pose: Pose, moving: boolean): string {
  let out = '';
  if (pose.xPercent || pose.yPercent) out += `translate(${pose.xPercent}%, ${pose.yPercent}%) `;
  if (moving) out += `translate3d(${pose.x}px, ${pose.y}px, 0px) `;
  else if (pose.x || pose.y) out += `translate(${pose.x}px, ${pose.y}px) `;
  if (pose.rotate) out += `rotate(${pose.rotate}deg) `;
  if (pose.skewY) out += `skew(0deg, ${pose.skewY}deg) `;
  if (pose.scaleX !== 1 || pose.scaleY !== 1) out += `scale(${pose.scaleX}, ${pose.scaleY}) `;
  // Never empty: at rest the inline transform still stands in for the stylesheet's.
  return out || 'translate(0, 0)';
}

const MOVES = ['x', 'y', 'xPercent', 'yPercent', 'rotate', 'skewY', 'scale', 'scaleY'] as const;

/** What can be set or tweened on an element. */
export interface Props {
  x?: number;
  y?: number;
  xPercent?: number;
  yPercent?: number;
  rotate?: number;
  skewY?: number;
  scale?: number;
  scaleY?: number;
  opacity?: number;
  clipPath?: string;
  /** Not tweened: the new origin holds for as long as the tween has moved at all. */
  transformOrigin?: string;
}

export type Targets = HTMLElement | readonly HTMLElement[];
const list = (targets: Targets): readonly HTMLElement[] => (targets instanceof HTMLElement ? [targets] : targets);

const opacityOf = (el: HTMLElement) => parseFloat(el.style.opacity || getComputedStyle(el).opacity);

function put(el: HTMLElement, props: Props) {
  const pose = poseOf(el);
  let moved = false;
  for (const key of MOVES) {
    const value = props[key];
    if (value === undefined) continue;
    moved = true;
    if (key === 'scale') pose.scaleX = pose.scaleY = value;
    else pose[key] = value;
  }
  if (moved) el.style.transform = compose(pose, false);
  if (props.opacity !== undefined) el.style.opacity = String(props.opacity);
  if (props.clipPath !== undefined) el.style.clipPath = props.clipPath;
  if (props.transformOrigin !== undefined) el.style.transformOrigin = props.transformOrigin;
}

/** Puts the targets where `props` says, now. */
export function set(targets: Targets, props: Props) {
  for (const el of list(targets)) put(el, props);
}

/** One part of an element's pose, now (for a value written on every frame). */
export function quickSet(el: HTMLElement, key: PoseKey, value: number) {
  const pose = poseOf(el);
  pose[key] = value;
  el.style.transform = compose(pose, false);
}

// ------------------------------------------------------------------ tweens

export interface TweenVars extends Props {
  /** Seconds (0.5 when left out). A tween scrubbed by a scroll trigger has no time of its own. */
  duration?: number;
  ease?: Ease;
  /** Seconds, or a function of the target's index. */
  delay?: number | ((index: number) => number);
  /** Seconds between one target's start and the next one's. */
  stagger?: number;
  /** Stops every running tween of the targets first. */
  overwrite?: true;
  /** Removes the inline value when the tween has finished. */
  clearProps?: 'clipPath';
  onComplete?: () => void;
  /** The scroll position plays the tween instead of the clock, both ways. */
  scrollTrigger?: TriggerVars;
}

const NUMBER = /-?\d*\.?\d+/g;
const mix = (from: number, to: number, ratio: number) => (ratio === 1 ? to : Math.round((from + (to - from) * ratio) * 1e4) / 1e4);

class Tween implements Anim {
  start = 0;
  on = false;
  killed = false;
  /** Finished, as a child of a timeline. */
  done = false;
  private ready = false;
  private pose: Pose | null = null;
  private readonly keys: PoseKey[] = [];
  private readonly from: number[] = [];
  private readonly to: number[] = [];
  private fade: [number, number] | null = null;
  private origin: [string, string] | null = null;
  private clip: { from: string; to: string; text: string[]; a: number[]; b: number[] } | null = null;

  constructor(
    readonly el: HTMLElement,
    private readonly begin: Props | null,
    private readonly end: Props,
    readonly dur: number,
    private readonly ease: Curve,
    private readonly vars: TweenVars,
  ) {}

  /** Reads where the tween starts from, the first time it plays (not when it was made). */
  private init() {
    this.ready = true;
    const { el, begin, end } = this;
    const pose = poseOf(el);
    const move = (key: PoseKey, from: number | undefined, to: number) => {
      this.pose = pose;
      this.keys.push(key);
      this.from.push(from ?? pose[key]);
      this.to.push(to);
    };
    for (const key of MOVES) {
      const to = end[key];
      if (to === undefined) continue;
      if (key === 'scale') {
        move('scaleX', begin?.scale, to);
        move('scaleY', begin?.scale, to);
      } else move(key, begin?.[key], to);
    }
    if (end.opacity !== undefined) this.fade = [begin?.opacity ?? opacityOf(el), end.opacity];
    if (end.transformOrigin !== undefined) this.origin = [el.style.transformOrigin, end.transformOrigin];
    if (end.clipPath !== undefined) {
      const from = begin?.clipPath ?? (el.style.clipPath || getComputedStyle(el).clipPath);
      const to = end.clipPath;
      const a = (from.match(NUMBER) ?? []).map(Number);
      const b = (to.match(NUMBER) ?? []).map(Number);
      // Shapes that do not line up number for number are not tweened: they change at the end.
      this.clip = { from, to, text: to.split(NUMBER), a: a.length === b.length ? a : b, b };
    }
  }

  /** Writes the tween at `ratio` of its way (after the ease). */
  private apply(ratio: number) {
    const { el, pose, keys, fade, origin, clip } = this;
    if (pose) {
      for (let i = 0; i < keys.length; i++) pose[keys[i]] = mix(this.from[i], this.to[i], ratio);
      el.style.transform = compose(pose, ratio > 0 && ratio < 1);
    }
    if (fade) el.style.opacity = String(mix(fade[0], fade[1], ratio));
    if (origin) el.style.transformOrigin = origin[ratio ? 1 : 0];
    if (clip) {
      let shape = ratio === 0 ? clip.from : clip.to;
      if (ratio > 0 && ratio < 1) {
        shape = clip.text[0];
        for (let i = 0; i < clip.b.length; i++) shape += mix(clip.a[i], clip.b[i], ratio) + clip.text[i + 1];
      }
      el.style.clipPath = shape;
    }
  }

  render(t: number) {
    if (!this.ready) this.init();
    this.apply(this.ease(t / this.dur));
    if (t < this.dur) return;
    if (this.vars.clearProps) this.el.style[this.vars.clearProps] = '';
    this.vars.onComplete?.();
  }

  /** Scrubbing: `progress` of the way, 0 to 1, before the ease. */
  seek(progress: number) {
    if (!this.ready) this.init();
    this.apply(this.ease(progress));
  }
}

/** The current value of everything `props` names (where a tween from `props` ends). */
function settled(el: HTMLElement, props: Props): Props {
  const pose = poseOf(el);
  const out: Props = {};
  for (const key of MOVES) if (props[key] !== undefined) out[key] = key === 'scale' ? pose.scaleX : pose[key];
  if (props.opacity !== undefined) out.opacity = opacityOf(el);
  return out;
}

/**
 * One tween for each target, each with its own start (delay and stagger; a timeline or the
 * clock adds its own time to it). `backwards` tweens from `vars` to where the target is now,
 * and puts the target at `vars` at once.
 */
function build(targets: Targets, from: Props | null, vars: TweenVars, fallback: Ease = 'power1.out', backwards = false): Tween[] {
  const ease = curve(vars.ease ?? fallback);
  const dur = vars.duration ?? 0.5;
  const { delay = 0, stagger = 0 } = vars;
  return list(targets).map((el, i) => {
    const tween = backwards ? new Tween(el, vars, settled(el, vars), dur, ease, vars) : new Tween(el, from, vars, dur, ease, vars);
    if (backwards) put(el, vars);
    tween.start = (typeof delay === 'function' ? delay(i) : delay) + i * stagger;
    return tween;
  });
}

function startTweens(tweens: Tween[], vars: TweenVars) {
  if (vars.scrollTrigger) {
    // A scrubbed tween takes its starting values now and shows its first frame.
    for (const tween of tweens) tween.seek(0);
    create(vars.scrollTrigger, tweens);
    return;
  }
  if (vars.overwrite) {
    for (const anim of running) if (anim instanceof Tween && tweens.some((tween) => tween.el === anim.el)) anim.killed = true;
  }
  for (const tween of tweens) launch(tween, tween.start);
}

/** Tweens the targets from where they are to `vars`. */
export function to(targets: Targets, vars: TweenVars) {
  startTweens(build(targets, null, vars), vars);
}

/** Puts the targets at `from` now, and tweens them from there to `vars`. */
export function fromTo(targets: Targets, from: Props, vars: TweenVars) {
  set(targets, from);
  startTweens(build(targets, from, vars), vars);
}

/** A bare tween: `onUpdate` gets the eased ratio (0 to 1) on every frame, the last one included. */
export function run(duration: number, ease: Ease, onUpdate: (ratio: number) => void, onComplete?: () => void) {
  const fn = curve(ease);
  launch({
    start: 0,
    dur: duration,
    on: false,
    killed: false,
    render(t) {
      onUpdate(fn(t / duration));
      if (t >= duration) onComplete?.();
    },
  });
}

/**
 * A follower for one part of an element's pose. Every call sends it from where it is now to
 * the new value over `duration`; calls on every pointer move allocate nothing.
 */
export function quickTo(el: HTMLElement, key: 'x' | 'y', duration: number, ease: Ease) {
  const fn = curve(ease);
  const pose = poseOf(el);
  let from = 0;
  let goal = 0;
  const anim: Anim = {
    start: 0,
    dur: duration,
    on: false,
    killed: false,
    render(t) {
      const ratio = fn(t / duration);
      pose[key] = mix(from, goal, ratio);
      el.style.transform = compose(pose, ratio > 0 && ratio < 1);
    },
  };
  return (value: number) => {
    wake();
    // Where the follower is on the clock's last frame (the frame that is on screen).
    from = !anim.on ? pose[key] : from + fn(clamp(0, duration, precise(now - anim.start)) / duration) * (goal - from);
    goal = value;
    launch(anim);
    anim.render(0);
  };
}

// ------------------------------------------------------------------ timelines

/** A child of a timeline: a tween, or something done once when the playhead reaches it. */
interface Kid {
  start: number;
  dur: number;
  done: boolean;
  render(t: number): void;
}

/** Where a child goes: seconds from the start, or '+=n' / '-=n' from the timeline's end (the default). */
type Position = number | `${'+' | '-'}=${number}`;

interface TimelineVars {
  /** Waits for play(). */
  paused?: boolean;
  defaults?: { ease?: Ease };
  onComplete?: () => void;
}

class Timeline implements Anim {
  start = 0;
  dur = 0;
  on = false;
  killed = false;
  private readonly kids: Kid[] = [];

  constructor(private readonly vars: TimelineVars) {
    if (!vars.paused) this.play();
  }

  play() {
    launch(this);
    return this;
  }

  private at(position?: Position) {
    return position === undefined ? this.dur : typeof position === 'number' ? position : this.dur + parseFloat(position.replace('=', ''));
  }

  /** Children play in the order of their start; those that start together, in the order they were added. */
  private insert(kid: Kid) {
    let i = this.kids.length;
    while (i > 0 && this.kids[i - 1].start > kid.start) i--;
    this.kids.splice(i, 0, kid);
    this.dur = Math.max(this.dur, kid.start + kid.dur);
  }

  private tweens(tweens: Tween[], position?: Position) {
    const at = this.at(position);
    for (const tween of tweens) {
      tween.start += at;
      this.insert(tween);
    }
    return this;
  }

  /** Calls `fn` when the playhead reaches `position`. */
  add(fn: () => void, position?: Position) {
    this.insert({ start: this.at(position), dur: 0, done: false, render: fn });
    return this;
  }

  set(targets: Targets, props: Props, position?: Position) {
    return this.add(() => set(targets, props), position);
  }

  to(targets: Targets, vars: TweenVars, position?: Position) {
    return this.tweens(build(targets, null, vars, this.vars.defaults?.ease), position);
  }

  /** The targets are put at `vars` at once, and come back from there when the playhead reaches them. */
  from(targets: Targets, vars: TweenVars, position?: Position) {
    return this.tweens(build(targets, null, vars, this.vars.defaults?.ease, true), position);
  }

  /** The targets are put at `from` at once, whether the timeline is playing or not. */
  fromTo(targets: Targets, from: Props, vars: TweenVars, position?: Position) {
    set(targets, from);
    return this.tweens(build(targets, from, vars, this.vars.defaults?.ease), position);
  }

  render(t: number) {
    const { kids } = this;
    for (let i = 0; i < kids.length; i++) {
      const kid = kids[i];
      const local = precise(t - kid.start);
      if (kid.done || local < 0) continue;
      if (local >= kid.dur) {
        kid.done = true;
        kid.render(kid.dur);
      } else kid.render(local);
    }
    if (t >= this.dur) this.vars.onComplete?.();
  }
}

export const timeline = (vars: TimelineVars = {}) => new Timeline(vars);

// ------------------------------------------------------------------ scroll triggers

/** What a callback is given: where the scroll is between the trigger's start and end. */
export interface TriggerState {
  /** 0 before the start, 1 after the end. */
  readonly progress: number;
  /** The way the last change went: 1 down the page, -1 back up. */
  readonly direction: 1 | -1;
  /** Between start and end. */
  readonly isActive: boolean;
}
type Callback = (self: TriggerState) => void;

/**
 * 'top 88%': the scroll position at which the trigger's top edge is 88% of the way down the
 * viewport. The first word places a line on the trigger (top, center, bottom, a percentage of
 * its height or pixels), the second one on the viewport. An end may also be '+=n': n pixels (or
 * a percentage of the viewport) of scroll after the start. A function is asked on every refresh.
 */
type Place = string | (() => string);

export interface TriggerVars {
  trigger: HTMLElement;
  /** 'top bottom' when left out: the trigger comes over the fold. */
  start?: Place;
  /** 'bottom top' when left out: the trigger has left the screen. */
  end?: Place;
  /** onEnter is called once only, and the trigger is dropped when its end has been passed. */
  once?: boolean;
  onEnter?: Callback;
  onLeave?: Callback;
  onEnterBack?: Callback;
  onLeaveBack?: Callback;
  /** Called when the trigger becomes active or stops being active. */
  onToggle?: Callback;
}

interface Trigger extends TriggerState {
  progress: number;
  direction: 1 | -1;
  isActive: boolean;
  vars: TriggerVars;
  /** Enter, leave, enter back, leave back. */
  calls: (Callback | undefined)[];
  tweens: Tween[] | null;
  start: number;
  /** Pixels of scroll from start to end; 0 until the trigger has been measured. */
  span: number;
  dead: boolean;
}

const triggers: Trigger[] = [];
const hooks: Record<'refreshInit' | 'refresh', (() => void)[]> = { refreshInit: [], refresh: [] };
let refreshing = false;
let lastScroll = 0;
let lastScrollAt = 0;
let anyDead = false;
let measureQueued = false;
let resizeTimer = 0;

const LINES: Record<string, number> = { top: 0, center: 0.5, bottom: 1 };
const offset = (value: string, size: number) =>
  value in LINES ? LINES[value] * size : value.includes('%') ? (parseFloat(value) * size) / 100 : parseFloat(value) || 0;

// The viewport's height as the page's scrolling has it (100vh): unlike innerHeight it does not
// change when a phone's address bar comes and goes.
const probe = document.createElement('div');
probe.style.cssText = 'position:fixed;top:0;width:0;height:100vh;visibility:hidden;pointer-events:none';

/** Works out where a trigger starts and ends. Reads layout, writes nothing. */
function measure(trigger: Trigger, scroll: number, vh: number) {
  const { vars } = trigger;
  const from = (typeof vars.start === 'function' ? vars.start() : vars.start) ?? 'top bottom';
  const till = (typeof vars.end === 'function' ? vars.end() : vars.end) ?? 'bottom top';
  const box = vars.trigger.getBoundingClientRect();
  const place = (position: string) => {
    const [line, at = '0'] = position.split(' ');
    return box.top + scroll + offset(line, box.height) - offset(at, vh);
  };
  const first = place(from);
  let start = Math.round(first);
  const end = Math.max(start, Math.round(till.startsWith('+=') ? first + offset(till.slice(2), vh) : place(till))) || -0.001;
  let span = end - start;
  if (!span) {
    start -= 0.01;
    span = 0.001;
  }
  trigger.start = start;
  trigger.span = span;
}

/** Moves one trigger to where the scroll is now: scrubs its tweens, fires what was crossed. */
function step(trigger: Trigger, scroll: number) {
  if (!trigger.span || trigger.dead) return;
  const p = (scroll - trigger.start) / trigger.span;
  const progress = p < 0 ? 0 : p > 1 ? 1 : p || 0;
  const before = trigger.progress;
  if (progress === before) return;
  const active = progress > 0 && progress < 1;
  const toggled = active !== (before > 0 && before < 1);
  trigger.isActive = active;
  trigger.direction = progress > before ? 1 : -1;
  trigger.progress = progress;
  if (trigger.tweens) for (const tween of trigger.tweens) tween.seek(progress);
  // From before the start to past the end in one go changes sides without toggling.
  if (!toggled && progress > 0 === before > 0) return;
  const { calls, vars } = trigger;
  const crossed = progress && !before ? 0 : progress === 1 ? 1 : before === 1 ? 2 : 3;
  if (toggled) vars.onToggle?.(trigger);
  calls[crossed]?.(trigger);
  if (vars.once) {
    if (progress === 1) {
      trigger.dead = true;
      anyDead = true;
    } else calls[crossed] = undefined;
  }
  // Right through: it entered and it left, in that order.
  if (!toggled) calls[progress === 1 ? 1 : 3]?.(trigger);
}

function pruneDead() {
  if (!anyDead) return;
  anyDead = false;
  let keep = 0;
  for (const trigger of triggers) if (!trigger.dead) triggers[keep++] = trigger;
  triggers.length = keep;
}

/** Brings every trigger up to the scroll position. Going back up, the last trigger goes first. */
function update() {
  if (refreshing) return;
  const scroll = window.scrollY;
  const count = triggers.length;
  if (scroll < lastScroll) for (let i = count - 1; i >= 0; i--) step(triggers[i], scroll);
  else for (let i = 0; i < count; i++) step(triggers[i], scroll);
  lastScroll = scroll;
  pruneDead();
}

function viewport() {
  document.body.appendChild(probe);
  return probe.offsetHeight || window.innerHeight;
}

/**
 * Measures every trigger again. 'refreshInit' listeners run first (to read what start and end
 * functions will need), then one pass reads every position, then the triggers are brought up to
 * the scroll position, then 'refresh' listeners run.
 */
function refresh() {
  if (refreshing) return;
  window.clearTimeout(resizeTimer);
  refreshing = true;
  for (const fn of hooks.refreshInit) fn();
  const scroll = window.scrollY;
  const vh = viewport();
  for (const trigger of triggers) measure(trigger, scroll, vh);
  probe.remove();
  refreshing = false;
  update();
  for (const fn of hooks.refresh) fn();
}

/** New triggers are measured together once the code that made them has run, and then catch up. */
function measureNew() {
  measureQueued = false;
  const fresh = triggers.filter((trigger) => !trigger.span);
  if (!fresh.length) return;
  const scroll = window.scrollY;
  const vh = viewport();
  for (const trigger of fresh) measure(trigger, scroll, vh);
  probe.remove();
  for (const trigger of fresh) step(trigger, scroll);
  lastScroll = scroll;
  pruneDead();
}

function create(vars: TriggerVars, tweens: Tween[] | null = null): TriggerState {
  const trigger: Trigger = {
    progress: 0,
    direction: 1,
    isActive: false,
    vars,
    calls: [vars.onEnter, vars.onLeave, vars.onEnterBack, vars.onLeaveBack],
    tweens,
    start: 0,
    span: 0,
    dead: false,
  };
  triggers.push(trigger);
  if (!measureQueued) {
    measureQueued = true;
    queueMicrotask(measureNew);
  }
  return trigger;
}

export const scrollTrigger = {
  create: (vars: TriggerVars) => create(vars),
  refresh,
  /** Safe to hand to anything that reports scrolling: it takes no arguments. */
  update: () => update(),
  addEventListener(type: 'refreshInit' | 'refresh', fn: () => void) {
    hooks[type].push(fn);
  },
};

// Every scroll, whatever moved the page (the wheel, a finger, the scrollbar, a script).
document.addEventListener(
  'scroll',
  () => {
    lastScrollAt = performance.now();
    update();
  },
  { passive: true },
);

// The layout is whole when the document has been parsed, and again when its images are in.
document.addEventListener('DOMContentLoaded', refresh);
window.addEventListener('load', refresh);

// A resized window is measured again once it has stopped changing and the page has stopped
// scrolling. A phone whose address bar comes and goes has not been resized.
const touchOnly = window.matchMedia('(hover: none), (pointer: coarse)').matches;
let baseWidth = window.innerWidth;
let baseHeight = window.innerHeight;
window.matchMedia('(orientation: portrait)').addEventListener('change', () => {
  baseWidth = window.innerWidth;
  baseHeight = window.innerHeight;
});
function settle() {
  if (performance.now() - lastScrollAt < 200) resizeTimer = window.setTimeout(settle, 250);
  else refresh();
}
function resized() {
  if (document.fullscreenElement) return;
  if (touchOnly && baseWidth === window.innerWidth && Math.abs(window.innerHeight - baseHeight) <= window.innerHeight * 0.25) return;
  window.clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(settle, 200);
}
window.addEventListener('resize', resized);

// A window resized while its tab was hidden.
let hiddenWidth = 0;
let hiddenHeight = 0;
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    hiddenWidth = window.innerWidth;
    hiddenHeight = window.innerHeight;
  } else if (hiddenWidth !== window.innerWidth || hiddenHeight !== window.innerHeight) resized();
});
