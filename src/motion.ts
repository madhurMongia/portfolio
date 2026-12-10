// Scroll choreography for the DOM layer over the 3D machine hall.
//
// Lenis smooths wheel scrolling on top of native scroll (window.scrollY stays the truth), and
// drives the scroll triggers from the same ticker. Scrolling is travel, so the page moves
// with the camera: every block of content arrives in the way of its kind (running copy rises
// line by line through masks, working surfaces are switched in inside a drawn frame, rows
// follow a drawn rule), rests while it is read, and passes the lens on its way out (a little
// larger, gone). All of that is scrubbed by the scroll itself: it stops when the reader stops
// and runs backwards when they do. Headings rise word by word through masks and lean with
// scroll velocity, the name flies past as the camera lifts off, figures count up, and a ruler
// rail with station keys (clickable, arrow keys) marks the way. Reduced motion keeps native
// scrolling, shows everything at rest (headings come up in light as they enter), and keeps
// the rail.
import Lenis from 'lenis';
import { $, $$, reducedMotion, scrollState } from './dom';
import { STATION_ORDER, isStation, registerTravel, reportStation } from './nav';
import { flightWindows, type FlightWindow } from './flight';
import { clamp, fromTo, quickSet, quickTo, run, scrollTrigger, set, ticker, timeline, to, type Ease } from './scroll-engine';

const EASE: Ease = 'power3.out';
const reduced = reducedMotion.matches;
const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
const stations = $$<HTMLElement>('[data-station]').filter((el) => el.tagName === 'SECTION');

// ------------------------------------------------------------------ smooth scroll

let lenis: Lenis | null = null;
if (!reduced) {
  lenis = new Lenis({
    lerp: 0.1,
    smoothWheel: true,
    // Touch keeps the platform's own scrolling and momentum.
    syncTouch: false,
    // Let nested scrollers (the event log, wide figures) keep their own wheel.
    allowNestedScroll: true,
    // Motion is the visitor's choice here (src/dom.ts), not the system's alone: left on, a
    // visitor whose system asks for reduced motion and who chose the full version would get
    // an unsmoothed wheel and every glide as a jump.
    respectReducedMotion: false,
  });
  lenis.on('scroll', scrollTrigger.update);
  scrollState.driven = true;
  ticker.add((time) => {
    lenis?.raf(time * 1000);
    // The world's frame, after the scroll it reads (src/dom.ts, nextFrame).
    const draw = scrollState.pending;
    if (draw) {
      scrollState.pending = null;
      draw(performance.now());
    }
  });

  // In-page links (#work, #experience, ...) glide instead of jumping. Lenis's own anchor
  // option leaves the browser's jump in place too, and the two fight; this takes the click
  // over completely. Lenis honours scroll-padding-top, so the masthead never covers a
  // heading. The skip link keeps its native behaviour (it moves focus).
  document.addEventListener('click', (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = (e.target as Element | null)?.closest?.<HTMLAnchorElement>('a[href^="#"]');
    if (!a || a.classList.contains('skip')) return;
    const id = decodeURIComponent(a.hash.slice(1));
    const target = id ? document.getElementById(id) : null;
    if (!target || !lenis) return;
    e.preventDefault();
    glide(target);
    history.pushState(null, '', `#${id}`);
  });
  if (import.meta.env.DEV) (window as unknown as { __lenis: Lenis }).__lenis = lenis;
}

/**
 * Glides to an element. The target is measured against the real scroll position, and Lenis is
 * re-seated there first: a native scroll it hasn't heard about yet (keyboard, focus, a script)
 * would otherwise offset the landing by that much.
 */
function glide(el: HTMLElement, quick = false) {
  if (!lenis) {
    el.scrollIntoView();
    return;
  }
  const root = getComputedStyle(document.documentElement);
  const pad = parseFloat(root.scrollPaddingTop) || 0;
  const margin = parseFloat(getComputedStyle(el).scrollMarginTop) || 0;
  const y = el.getBoundingClientRect().top + window.scrollY - pad - margin;
  // More than two stations away, flying through every flight on the way is noise: cut.
  const to = stations.findIndex((s) => s === el || s.contains(el));
  const from = Math.max(0, activeStation);
  if (to >= 0 && Math.abs(to - from) > 2) return cut(Math.max(0, y), to, to > from ? 1 : -1, quick);
  if (!lenis.isScrolling) lenis.scrollTo(window.scrollY, { immediate: true, force: true });
  lenis.scrollTo(Math.max(0, y), { duration: 1.4, easing: (x) => 1 - Math.pow(1 - x, 4), force: true });
}

/** Fired when the page has jumped under the shutter; the world lands its camera to match. */
export const CUT_EVENT = 'workbench:cut';

// A long jump is a cut, and the cut is a shutter: nine slats (one per station) close across
// the screen in the direction of travel, the destination is named on them, the page jumps
// behind, and they open on the last stretch of the arriving flight.
let shutter: HTMLElement | null = null;
let cutting = false;
function cut(y: number, to: number, dir: 1 | -1, quick = false) {
  if (cutting || !lenis) return;
  const smooth = lenis;
  cutting = true;
  if (!shutter) {
    shutter = document.createElement('div');
    shutter.className = 'cut';
    shutter.setAttribute('aria-hidden', 'true');
    for (let i = 0; i < stations.length; i++) shutter.append(document.createElement('i'));
    const label = document.createElement('p');
    label.className = 'cut__label';
    label.append(document.createElement('span'), document.createElement('b'));
    shutter.append(label);
    document.body.append(shutter);
  }
  const el = shutter;
  const slats = [...el.querySelectorAll<HTMLElement>('i')];
  if (dir < 0) slats.reverse();
  const label = el.querySelector<HTMLElement>('.cut__label')!;
  const name = stations[to].dataset.station ?? '';
  label.children[0].textContent = `${to + 1}/${stations.length}`;
  label.children[1].textContent = NAMES[name] ?? name;
  slats.forEach((s, i) => s.classList.toggle('is-to', (dir < 0 ? slats.length - 1 - i : i) === to));
  el.hidden = false;
  // Slats close in the direction of travel and open the same way: down the screen going on,
  // up it going back. From the keyboard the shutter is brief and says nothing: a key is an
  // action, not a moment.
  const [shut, away] = dir > 0 ? ['50% 0%', '50% 100%'] : ['50% 100%', '50% 0%'];
  const tl = timeline({
    onComplete: () => {
      el.hidden = true;
      cutting = false;
    },
  });
  const jump = () => {
    smooth.scrollTo(y, { immediate: true, force: true });
    scrollTrigger.update();
    window.dispatchEvent(new CustomEvent(CUT_EVENT, { detail: { dir, wait: quick ? 0.04 : 0.34 } }));
  };
  tl.set(slats, { scaleY: 0, transformOrigin: shut }).set(label, { opacity: 0, y: 14 });
  if (quick) {
    tl.to(slats, { scaleY: 1, duration: 0.16, ease: 'power2.out', stagger: 0.008 })
      .add(jump)
      .set(slats, { transformOrigin: away })
      .to(slats, { scaleY: 0, duration: 0.2, ease: 'power2.out', stagger: 0.008 }, '+=0.04');
  } else {
    tl.to(slats, { scaleY: 1, duration: 0.32, ease: 'power2.inOut', stagger: 0.02 })
      .to(label, { opacity: 1, y: 0, duration: 0.18, ease: 'power2.out' }, '-=0.1')
      .add(jump)
      .to(label, { opacity: 0, y: -10, duration: 0.14, ease: 'power2.in' }, '+=0.24')
      .set(slats, { transformOrigin: away })
      .to(slats, { scaleY: 0, duration: 0.4, ease: 'power3.out', stagger: 0.02 });
  }
}

// Nobody comes to rest in mid-flight. A flight is one move, like turning a page: when the wheel
// stops asking and what it asked for lies inside a flight room's window (src/flight.ts), the
// glide that is still running is given the window's far end (or its start, going back) as its
// new destination. It is decided from where the wheel asked to go, not from where the page
// came to rest, so the page never stops, waits and starts again. Scrolling that Lenis does not
// carry (a scrollbar, touch momentum) is caught once it rests, and eased in as well as out.
if (lenis) {
  const smooth = lenis;
  let windows: FlightWindow[] = flightWindows();
  scrollTrigger.addEventListener('refresh', () => (windows = flightWindows()));
  let touching = false;
  let lastTouch = -1e9;
  window.addEventListener('touchstart', () => ((touching = true), (lastTouch = performance.now())), { passive: true });
  const lift = () => ((touching = false), (lastTouch = performance.now()));
  window.addEventListener('touchend', lift, { passive: true });
  window.addEventListener('touchcancel', lift, { passive: true });
  let wheelTimer = 0;
  let restTimer = 0;
  let snapping = false;
  let dir = 1;
  let lastY = window.scrollY;
  // (Captures hold the page mid-flight on purpose: `window.__holdFlights = true`.)
  const held = () => cutting || (window as unknown as { __holdFlights?: boolean }).__holdFlights === true;
  /** Where a flight entered at y, travelling in `dir`, should end; null outside a flight. */
  const destination = (y: number) => {
    const w = windows.find((x) => y > x.start + 2 && y < x.end - 2);
    if (!w) return null;
    const f = (y - w.start) / (w.end - w.start);
    // Any real step into a flight commits to it (a single wheel notch is under a fifth of a
    // window: with a higher bar a reader who scrolls a notch at a time never leaves a station).
    return dir >= 0 ? (f > 0.08 ? w.end : w.start) : f < 0.92 ? w.start : w.end;
  };
  const release = () => (snapping = false);
  smooth.on('virtual-scroll', ({ deltaY }) => {
    if (deltaY) dir = Math.sign(deltaY);
    snapping = false;
    window.clearTimeout(wheelTimer);
    wheelTimer = window.setTimeout(() => {
      if (held() || touching) return;
      const to = destination(smooth.targetScroll);
      if (to === null) return;
      snapping = true;
      // Lenis's own glide, retargeted: the speed changes, it never passes through zero.
      smooth.scrollTo(to, { lerp: 0.075, onComplete: release });
      window.setTimeout(release, 1800);
    }, 80);
  });
  smooth.on('scroll', () => {
    const y = window.scrollY;
    if (!snapping && Math.abs(y - lastY) > 0.5) dir = Math.sign(y - lastY);
    lastY = y;
    window.clearTimeout(restTimer);
    restTimer = window.setTimeout(() => {
      // A finger still on the glass is still deciding; its momentum afterwards is not.
      if (snapping || held() || touching || performance.now() - lastTouch < 120) return;
      const to = destination(window.scrollY);
      if (to === null) return;
      const far = Math.abs(to - window.scrollY) / window.innerHeight;
      snapping = true;
      smooth.scrollTo(to, {
        duration: Math.min(1.4, 0.7 + 0.9 * far),
        easing: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
        onComplete: release,
      });
      window.setTimeout(release, 1800);
    }, 160);
  });

  // Space, Page Up/Down, Home and End are native jumps otherwise (the browser's own animation
  // is about 150 ms, and the camera would fly a whole flight in it): they glide like the wheel.
  window.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || held()) return;
    if (document.documentElement.classList.contains('booting')) return;
    const t = e.target as Element | null;
    if (t?.closest?.('input, textarea, select, button, a, summary, [contenteditable], [role="tab"], [tabindex]:not(body)')) return;
    const page = window.innerHeight * 0.85;
    const from = smooth.targetScroll;
    let to: number;
    if (e.key === ' ') to = from + (e.shiftKey ? -page : page);
    else if (e.key === 'PageDown') to = from + page;
    else if (e.key === 'PageUp') to = from - page;
    else if (e.key === 'Home') to = 0;
    else if (e.key === 'End') to = smooth.limit;
    else return;
    e.preventDefault();
    to = Math.max(0, Math.min(smooth.limit, to));
    dir = Math.sign(to - from) || dir;
    // A page that ends inside a flight goes to the flight's end: one press, one move.
    to = destination(to) ?? to;
    smooth.scrollTo(to, { lerp: 0.09 });
  });

  // The world follows a smoothed scroll closely and gives anything else its own ease.
  smooth.on('scroll', () => (scrollState.smooth = smooth.isScrolling === 'smooth'));
}

// The world and anything else can ask for the current smoothed velocity (px per frame).
const velocity = () => (lenis ? lenis.velocity : 0);

// ------------------------------------------------------------------ split headings

/** Wraps every word of el in a mask, keeping inline markup (nowrap spans, strong) intact. */
function splitWords(el: HTMLElement) {
  const skew = document.createElement('span');
  skew.className = 'h-skew';
  while (el.firstChild) skew.appendChild(el.firstChild);
  el.appendChild(skew);

  const walker = document.createTreeWalker(skew, NodeFilter.SHOW_TEXT);
  const texts: Text[] = [];
  while (walker.nextNode()) texts.push(walker.currentNode as Text);
  const words: HTMLElement[] = [];
  for (const t of texts) {
    // Break only at ordinary spaces: a no-break space keeps "3 a.m." in one mask.
    const parts = t.data.split(/([ \t\n\r]+)/);
    if (parts.every((p) => !p.trim())) continue;
    const frag = document.createDocumentFragment();
    for (const part of parts) {
      if (!part) continue;
      if (!part.trim()) {
        frag.appendChild(document.createTextNode(' '));
        continue;
      }
      const mask = document.createElement('span');
      mask.className = 'wm';
      const inner = document.createElement('span');
      inner.className = 'wi';
      inner.textContent = part;
      mask.appendChild(inner);
      frag.appendChild(mask);
      words.push(inner);
    }
    t.replaceWith(frag);
  }
  return { skew, words };
}

/** Line index of each word, from layout. Words on one line share a top. */
function lineOf(words: HTMLElement[]) {
  const tops = words.map((w) => Math.round((w.parentElement as HTMLElement).offsetTop));
  const uniq = [...new Set(tops)].sort((a, b) => a - b);
  return tops.map((t) => uniq.indexOf(t));
}

/**
 * Upright tablets: the station's object keeps the top band of the screen and the reading has
 * the rest. Copy and headings leave before they reach the band instead of printing across the
 * object (src/css/track.css gives each station the matching room at its top).
 */
const band = () =>
  document.documentElement.classList.contains('has-world') && window.innerWidth >= 720 && window.innerWidth < 1100 && window.innerHeight > window.innerWidth;
const BAND_FROM = 0.42;
const BAND_TO = 0.32;

const headings = $$<HTMLElement>('main h2');
const skews: HTMLElement[] = [];
// The calm version: nothing travels, but a heading still arrives. It comes up in light, once,
// as it enters (src/css/motion.css, .h-calm).
const calmIn = reduced
  ? new IntersectionObserver(
      (entries, io) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          entry.target.classList.add('is-in');
          io.unobserve(entry.target);
        }
      },
      { rootMargin: '0px 0px -8% 0px' },
    )
  : null;

const mastheadEl = document.querySelector<HTMLElement>('.masthead');
let cachedScrollPad = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
let cachedMastH = mastheadEl?.offsetHeight ?? 64;
let cachedScrollMax = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
scrollTrigger.addEventListener('refreshInit', () => {
  cachedScrollPad = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
  cachedMastH = mastheadEl?.offsetHeight ?? 64;
  cachedScrollMax = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
});

for (const h of headings) {
  const { skew, words } = splitWords(h);
  skews.push(skew);
  if (calmIn) {
    h.classList.add('h-calm');
    calmIn.observe(h);
  }
  if (reduced || !words.length) continue;
  // A heading is fully gone by the masthead, in both scroll directions. The previous
  // viewport-long dim left pale lettering under the navigation for a whole station. The dim
  // starts above the place where a link or the rail docks the heading (scroll-padding plus
  // the station's own padding), above the reading band and above where the heading stops at
  // the end of the page, so a heading at rest is never pale.
  const dimFrom = () => {
    const station = h.closest<HTMLElement>('section');
    const box = h.getBoundingClientRect();
    const docked = station ? cachedScrollPad + box.top - station.getBoundingClientRect().top : Infinity;
    // The last heading stops short of the masthead when the page runs out: no dim above that.
    const atEnd = box.top + window.scrollY - cachedScrollMax;
    if (band()) return Math.min(window.innerHeight * BAND_FROM, docked - 2);
    return Math.min(cachedMastH + 120, docked - 2, window.innerHeight * 0.2, atEnd > cachedMastH ? atEnd - 2 : Infinity);
  };
  // The closing question is the end of the page: on a short window it cannot rest below the
  // masthead, and it must not be dimmed there with the visitor looking at it.
  if (h.id !== 'contact-title') {
    fromTo(h, { opacity: 1 }, {
      opacity: 0,
      ease: 'none',
      scrollTrigger: {
        trigger: h,
        start: () => `top ${dimFrom()}px`,
        end: () => `top ${Math.min(band() ? window.innerHeight * BAND_TO : cachedMastH, dimFrom() - 1)}px`,
      },
    });
  }
  let lines = lineOf(words);
  scrollTrigger.addEventListener('refreshInit', () => {
    lines = lineOf(words);
  });
  set(words, { yPercent: 110, rotate: 3 });
  const play = () =>
    to(words, {
      yPercent: 0,
      rotate: 0,
      duration: 0.9,
      ease: EASE,
      overwrite: true,
      // Every word of a line rises together; lines follow each other.
      delay: (i) => lines[i] * 0.07,
    });
  // Going back up, the words are under their masks at once: an ease-in would hold the part
  // being watched.
  const hide = () => to(words, { yPercent: 110, rotate: 3, duration: 0.3, ease: 'power2.out', overwrite: true });
  scrollTrigger.create({ trigger: h, start: 'top 88%', onEnter: play, onLeaveBack: hide });
  // The heading also grows into place from a slightly smaller, lower pose as it comes up from
  // the fold; it is at rest before it reaches the part of the screen where it is read.
  fromTo(
    skew,
    { scale: 0.94, y: 36, transformOrigin: '0% 100%' },
    { scale: 1, y: 0, ease: 'none', scrollTrigger: { trigger: h, start: 'top bottom', end: 'top 80%' } },
  );
}

// Velocity lean: headings on screen skew a touch with the scroll and spring back when it
// stops. skewY goes through the element's pose (src/scroll-engine.ts), so it composes with the
// scrubbed scale.
if (!reduced && skews.length) {
  const visible = new Set<HTMLElement>();
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      const el = (e.target as HTMLElement).firstElementChild as HTMLElement;
      if (e.isIntersecting) visible.add(el);
      else {
        visible.delete(el);
        quickSet(el, 'skewY', 0);
      }
    }
  });
  headings.forEach((h) => io.observe(h));
  let lean = 0;
  let shown = 0;
  ticker.add(() => {
    const target = clamp(-1, 1, velocity() / 45);
    lean += (target - lean) * 0.12;
    if (Math.abs(lean) < 0.002) lean = 0;
    if (lean === shown) return;
    shown = lean;
    for (const el of visible) quickSet(el, 'skewY', lean * -2.4);
  });
}

// ------------------------------------------------------------------ hero intro

const hero = $('[data-station="hero"]');
if (hero && !reduced) {
  const name = $$('.hero__name > span', hero);
  const body = $$('.hero__body > *', hero);
  // The opening: the name is cut into the dark from the left, one word after the other, as
  // the world comes up behind it; the reading column follows.
  const intro = timeline({ defaults: { ease: EASE }, paused: true });
  // It plays when the entry screen has gone (src/entry.ts), not behind it.
  if (document.documentElement.classList.contains('entered')) intro.play();
  else window.addEventListener('workbench:entered', () => intro.play(), { once: true });
  intro
    .fromTo(
      name,
      { clipPath: 'inset(-10% 100% -10% 0%)', x: -24 },
      { clipPath: 'inset(-10% -4% -10% 0%)', x: 0, duration: 1.5, stagger: 0.16, ease: 'power4.out', clearProps: 'clipPath' },
      0.15,
    )
    .from(body, { y: 28, opacity: 0, duration: 1.2, stagger: 0.09 }, 0.7);
  // Lift-off: the camera rises over the console and heads for the gate, so the name comes at
  // the lens and passes it, each word at its own pace. The reading column leaves with the
  // rest of the copy (below), by its own place on screen: on a phone it starts under the fold.
  const liftEnd = (k: number) => () => '+=' + Math.round(window.innerHeight * k);
  name.forEach((word, i) => {
    to(word, {
      scale: 1.5 + i * 0.35,
      xPercent: -6 - i * 5,
      yPercent: -40 - i * 30,
      opacity: 0,
      transformOrigin: '0% 50%',
      ease: 'power2.in',
      scrollTrigger: { trigger: hero, start: 'top top', end: liftEnd(0.62) },
    });
  });
}

// ------------------------------------------------------------------ copy and figures

// Three kinds of content, three ways of arriving, one way of leaving (exits are quiet).
// Running copy rises line by line through masks; working surfaces are switched in (a brass
// frame is drawn round them, then they light); rows get a rule drawn, then their text. What
// fits none of the three keeps the plain pose: a short rise out of the dim.
const LINES = [
  '.chapter > p',
  '.registry__intro',
  '.story__lede',
  '.story__coda > p:first-child',
  '.speed__lede',
  '.about__lead',
  '.about__rules > span',
  '.contact__lede',
].join(',');
const FRAMES = '.console, .sys, .field, .race';
/** Rows. `rule` is where the drawn rule comes from; `text` and `fade` pick what follows it. */
interface RowSpec {
  /**
   * 'border': the row's own top or bottom border, drawn in place of itself and left standing.
   * 'above': a rule of its own just above the row's first line, which goes out as the text lands.
   * Anything else: a selector for an element of the row that is its rule already.
   */
  rule: string;
  /** The row's text, as a selector for children (default: every child). */
  text?: string;
  /** Children that come up with the text without moving. */
  fade?: string;
}
const ROWS: [string, RowSpec][] = [
  ['.layers > div', { rule: 'border' }],
  // The tabs sit on a ruler: the ruler is drawn, then the labels come up to it. The brass
  // index keeps its own transform (it slides between tabs), so it only comes up in light.
  ['.seg', { rule: 'border', text: 'button', fade: '.seg__ind' }],
  ['.seg__panels', { rule: 'above' }],
  ['.step', { rule: 'above' }],
  // Each sentence stands on its dimension line: the line is drawn, then the sentence.
  ['.share__row', { rule: '.share__rail', text: 'p' }],
  ['.ledger li', { rule: 'above' }],
  ['.roles > li', { rule: 'above' }],
  ['.facts > div', { rule: 'above' }],
];
// Two rows of buttons fit none of the three and keep the plain pose.
const PLAIN = '.story__coda > p:last-child, .contact__links';
const lifts = $$<HTMLElement>([LINES, FRAMES, ...ROWS.map(([sel]) => sel), PLAIN].join(','));

// Working surfaces (canvases, live diagrams, controls) keep their size: scaling them would
// blur their drawing and move their hit targets. They leave by light only.
const SURFACE = `${FRAMES}, .seg, .seg__panels`;

// Where a block arrives and leaves, as fractions of the viewport height. Arriving is measured
// at the block's top edge and is over before the block reaches the reading band; leaving is
// measured at its bottom edge, so a block taller than the screen rests for as long as any of
// it is being read. Surfaces dim later: their controls are lit while usable.
const ARRIVE_FROM = 0.99;
const ARRIVE_TO = 0.8;
const LEAVE_FROM = 0.17;
const LEAVE_FROM_SURFACE = 0.12;
const LEAVE_TO = 0.03;
// The hero's reading column is gone before it reaches the masthead: nothing of it is left
// hanging over the first station.
const LEAVE_FROM_HERO = 0.26;
const LEAVE_TO_HERO = 0.12;
// Running copy: a line starts to rise when its own top edge crosses LINE_FROM and is home
// LINE_SPAN of the viewport later; lines follow each other at least LINE_GAP apart.
const LINE_FROM = 0.97;
const LINE_SPAN = 0.12;
const LINE_GAP = 0.03;
// Working surfaces: the frame is drawn while the top edge crosses the first half of this
// stretch of the viewport, and the surface lights over the second half.
const FRAME_FROM = 0.98;
const FRAME_TO = 0.78;
// Rows: the rule starts when it crosses ROW_FROM, and the row is home ROW_SPAN of the viewport
// later; rows that stand side by side follow each other ROW_GAP apart.
const ROW_FROM = 0.97;
const ROW_SPAN = 0.2;
const ROW_GAP = 0.04;
/** How far above a row's first line its own rule is drawn (px). */
const RULE_ABOVE = 14;

const clamp01 = (x: number) => clamp(0, 1, x);
const easeOut = (x: number) => 1 - (1 - x) * (1 - x) * (1 - x);

/**
 * How a block arrives, as a pure function of where its top edge is on screen.
 * `lit` is 0 normally, 1 when a pointer has put focus inside the block (it is lit where it
 * stands: moving it between pointerdown and pointerup would cancel the click) and 2 when the
 * keyboard has (everything is home at once: what is tabbed to is never masked).
 */
interface Arrival {
  /** Reads what depends on layout (line breaks, where a rule sits). Never writes. */
  measure(): void;
  /** Poses the block; returns 0 while nothing of it has arrived yet (the block is then hidden whole). */
  pose(top: number, vh: number, lit: 0 | 1 | 2): number;
}

/** Elements that are one word to the line breaker when running copy is split. */
const WHOLE = '.nowrap, .fig, .btn, svg, img';

/**
 * Wraps every word of a paragraph in a mask (the heading walker's idea, for running copy).
 * Inline markup stays what it is: links, emphasis and no-wrap phrases keep their element,
 * there is one copy of the text, and it selects and reads as before. Words break where they
 * broke before: at ordinary spaces and after a hyphen inside a compound.
 */
function splitCopy(el: HTMLElement) {
  const masks: HTMLElement[] = [];
  const inners: HTMLElement[] = [];
  const space = /^[ \t\n\r]+$/;
  const walk = (parent: Element) => {
    const out = document.createDocumentFragment();
    let run: Node[] = [];
    const flush = () => {
      if (!run.length) return;
      const mask = document.createElement('span');
      mask.className = 'lm';
      const inner = document.createElement('span');
      inner.className = 'li';
      inner.append(...run);
      mask.append(inner);
      out.append(mask);
      masks.push(mask);
      inners.push(inner);
      run = [];
    };
    const nodes = [...parent.childNodes];
    nodes.forEach((node, n) => {
      if (node instanceof Text) {
        for (const part of node.data.split(/([ \t\n\r]+)/)) {
          if (!part) continue;
          if (space.test(part)) {
            flush();
            out.append(' ');
            continue;
          }
          part
            .replace(/(\p{L}-)(?=\p{L})/gu, '$1\u0000')
            .split('\u0000')
            .forEach((piece, i) => {
              if (i) flush();
              run.push(document.createTextNode(piece));
            });
        }
      } else if (node instanceof HTMLElement) {
        if (node.tagName === 'BR') {
          flush();
          out.append(node);
          return;
        }
        // An element with text hard against it (a figure and its full stop) stays in one mask
        // with that text: two masks side by side would let a line break between them.
        const next = nodes[n + 1];
        const glued = run.length > 0 || (!!next && !(next instanceof Text && /^[ \t\n\r]/.test(next.data)));
        if (glued || node.matches(WHOLE) || getComputedStyle(node).display !== 'inline') run.push(node);
        else {
          flush();
          walk(node);
          out.append(node);
        }
      } else out.append(node);
    });
    flush();
    parent.replaceChildren(out);
  };
  walk(el);
  return { masks, inners };
}

/** Running copy: each line rises through its own mask as it comes over the fold. */
function byLines(el: HTMLElement): Arrival {
  const { masks, inners } = splitCopy(el);
  /** The words of each line, and how far each line's top is below the first one's. */
  let lines: HTMLElement[][] = [];
  let offsets: number[] = [];
  let shown: string[] = [];
  let rising = false;
  return {
    measure() {
      const next: HTMLElement[][] = [];
      offsets = [];
      let first = 0;
      let bottom = -Infinity;
      masks.forEach((mask, i) => {
        const top = mask.offsetTop;
        const end = top + mask.offsetHeight;
        // Words on one line overlap in height; the next line starts where this one ends.
        if (top >= bottom - 2) {
          if (!next.length) first = top;
          next.push([]);
          offsets.push(top - first);
          bottom = end;
        } else bottom = Math.max(bottom, end);
        next[next.length - 1].push(inners[i]);
      });
      // Words have changed lines: every line is written afresh.
      if (next.length !== lines.length || next.some((line, i) => line.length !== lines[i].length)) shown = next.map(() => '?');
      lines = next;
    },
    pose(top, vh, lit) {
      const from = vh * LINE_FROM;
      const first = lit === 2 ? 1 : clamp01((from - top) / (vh * LINE_SPAN));
      // Nothing has started: the block is hidden whole (the caller's job), so its words need
      // no transform and no layer of their own while they wait under the fold.
      const waiting = first <= 0;
      let busy = false;
      for (let i = 0; i < lines.length; i++) {
        const p = lit === 2 ? 1 : clamp01((from - top - Math.max(offsets[i], i * LINE_GAP * vh)) / (vh * LINE_SPAN));
        if (p < 1 && !waiting) busy = true;
        const t = p >= 1 || waiting ? '' : `translate3d(0,${((1 - easeOut(p)) * 108).toFixed(2)}%,0)`;
        if (t === shown[i]) continue;
        shown[i] = t;
        for (const word of lines[i]) word.style.transform = t;
      }
      if (busy !== rising) el.classList.toggle('is-rising', (rising = busy));
      return waiting && lines.length ? 0 : 1;
    },
  };
}

/**
 * Working surfaces: an instrument being switched in. A brass frame is drawn round the surface
 * from the corner nearest the station's object (four hairlines, scaled from nothing), then the
 * surface comes up from a quarter of its light and the frame goes out. The frame is a child
 * that takes no room and no pointer; the surface itself is never moved or resized.
 */
function byFrame(el: HTMLElement): Arrival {
  const parts = [...el.children] as HTMLElement[];
  const frame = document.createElement('span');
  frame.className = 'frame';
  frame.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < 4; i++) frame.append(document.createElement('i'));
  el.append(frame);
  // Over the top, down the near side, down the far side, along the bottom.
  const strokes = [...frame.children] as HTMLElement[];
  const station = el.closest<HTMLElement>('[data-station]');
  let to = FRAME_TO;
  let from = '';
  const drawn = ['', '', '', ''];
  let glow = '';
  let light = '';
  return {
    measure() {
      const vh = window.innerHeight;
      const box = el.getBoundingClientRect();
      // The object stands across the screen from the reading column. The duplicate finder's
      // field is the exception: it is laid over its own object, on the left.
      const mid = box.left + box.width / 2;
      const side = station?.dataset.station === 'duplicates' || mid > window.innerWidth / 2 + 8 ? 'l' : 'r';
      if (side !== from) frame.dataset.from = from = side;
      // Where the surface stands when a link or the rail has docked its station: it is fully
      // lit there, however short the window.
      const pad = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
      const docked = station ? (pad + box.top - station.getBoundingClientRect().top) / vh + 0.02 : 0;
      to = docked > 0.9 ? FRAME_TO : Math.max(FRAME_TO, docked);
    },
    pose(top, vh, lit) {
      const a = lit ? 1 : clamp01((vh * FRAME_FROM - top) / (vh * (FRAME_FROM - to)));
      const draw = clamp01(a / 0.5);
      const lighting = clamp01((a - 0.5) / 0.5);
      // Two strokes leave the corner together; the other two finish the frame.
      const d1 = easeOut(clamp01(draw / 0.6)).toFixed(4);
      const d2 = easeOut(clamp01((draw - 0.4) / 0.6)).toFixed(4);
      const next = a >= 1 ? ['', '', '', ''] : [`scaleX(${d1})`, `scaleY(${d1})`, `scaleY(${d2})`, `scaleX(${d2})`];
      next.forEach((t, i) => {
        if (t !== drawn[i]) strokes[i].style.transform = drawn[i] = t;
      });
      // At rest the stylesheet has the frame out and the surface as it was written.
      const g = a >= 1 ? '' : (1 - lighting).toFixed(3);
      if (g !== glow) frame.style.opacity = glow = g;
      const o = a >= 1 ? '' : (0.25 + 0.75 * lighting).toFixed(3);
      if (o !== light) {
        light = o;
        for (const part of parts) part.style.opacity = o;
      }
      return 1;
    },
  };
}

/**
 * Rows: a rule is drawn from the left, then the row's text comes up 12px into place. A row
 * that has a rule of its own (a border, a dimension line) has that one drawn and keeps it;
 * a row without gets a fine brass one above its first line, which goes out as the text lands.
 */
function byRule(el: HTMLElement, spec: RowSpec): Arrival {
  // A row of bare text (a list item that is one sentence) gets one block to move.
  if ([...el.childNodes].some((n) => n instanceof Text && n.data.trim())) {
    const inner = document.createElement('span');
    inner.className = 'row__in';
    inner.append(...el.childNodes);
    el.append(inner);
  }
  const kids = [...el.children] as HTMLElement[];
  const text = spec.text ? kids.filter((k) => k.matches(spec.text!)) : spec.fade ? kids.filter((k) => !k.matches(spec.fade!)) : kids;
  const fade = spec.fade ? kids.filter((k) => k.matches(spec.fade!)) : [];
  const border = spec.rule === 'border';
  const own = spec.rule === 'above';
  const rules: HTMLElement[] = [];
  const rule = (at: string, colour = '') => {
    const i = document.createElement('i');
    i.className = 'rule';
    i.dataset.at = at;
    i.setAttribute('aria-hidden', 'true');
    if (colour) i.style.background = colour;
    el.append(i);
    rules.push(i);
  };
  if (border) {
    // Drawn exactly where the border is and in its colour; the border is hidden meanwhile.
    const style = getComputedStyle(el);
    if (parseFloat(style.borderTopWidth)) rule('top', style.borderTopColor);
    if (parseFloat(style.borderBottomWidth)) rule('bottom', style.borderBottomColor);
  } else if (own) rule('above');
  else rules.push(...kids.filter((k) => k.matches(spec.rule)));
  if (border || own) el.classList.add('has-rule');
  const first = text[0] ?? kids[0];
  /** Where the rule is, below the row's top edge; how many rows stand to this one's left. */
  let ruleY = 0;
  let lag = 0;
  let ruling = false;
  let drawn = '';
  let glow = '';
  let pose = '';
  let light = '';
  return {
    measure() {
      ruleY = border ? 0 : own ? (first?.offsetTop ?? 0) - RULE_ABOVE : rules[0]?.offsetTop ?? 0;
      lag = 0;
      for (let prev = el.previousElementSibling as HTMLElement | null; prev; prev = prev.previousElementSibling as HTMLElement | null) {
        if (Math.abs(prev.offsetTop - el.offsetTop) < 2) lag++;
      }
    },
    pose(top, vh, lit) {
      // The row is timed from where its rule is drawn. A rule that is an element of the row
      // (a dimension line under its sentence) is drawn as it comes over the fold itself, and
      // the sentence above it is timed from the row's top: it is never held back, blank, in
      // the middle of the screen.
      const near = vh * ROW_FROM - top - lag * ROW_GAP * vh;
      const a = lit === 2 ? 1 : clamp01((near - (own ? Math.max(0, ruleY) : 0)) / (vh * ROW_SPAN));
      const d = lit === 2 ? 1 : easeOut(border || own ? clamp01(a / 0.55) : clamp01((near - ruleY) / (vh * ROW_SPAN * 0.55)));
      const home = a >= 1;
      const ruled = border || own ? home : d >= 1;
      if (border && ruling === home) el.classList.toggle('is-ruling', (ruling = !home));
      const t = lit === 1 ? 1 : easeOut(clamp01((a - 0.35) / 0.65));
      const line = ruled ? '' : own ? `translate3d(0,${ruleY}px,0) scaleX(${d.toFixed(4)})` : `scaleX(${d.toFixed(4)})`;
      if (line !== drawn) {
        drawn = line;
        for (const r of rules) r.style.transform = line;
      }
      // A rule of the row's own stays (the stylesheet has it); a drawn one goes out at the end.
      if (border || own) {
        const g = home ? '' : own ? (1 - clamp01((a - 0.6) / 0.4)).toFixed(3) : '1';
        if (g !== glow) {
          glow = g;
          for (const r of rules) r.style.opacity = g;
        }
      }
      // A pointer's focus lights the text where it stands (a move would cancel the click).
      const shift = home || lit === 1 ? '' : `translate3d(0,${((1 - t) * 12).toFixed(2)}px,0)`;
      if (shift !== pose) {
        pose = shift;
        for (const k of text) k.style.transform = shift;
      }
      const o = home || t >= 1 ? '' : t.toFixed(3);
      if (o !== light) {
        light = o;
        for (const k of text) k.style.opacity = o;
        for (const k of fade) k.style.opacity = o;
      }
      return 1;
    },
  };
}

interface Lift {
  el: HTMLElement;
  kind: 'copy' | 'surface' | 'hero';
  /** Its own way of arriving; without one it takes the plain pose. */
  arrival: Arrival | null;
  /** What was last written, to measure the block's own place and to skip repeat writes. */
  y: number;
  scale: number;
  transform: string;
  opacity: string;
  /** Cached document-relative layout bounds (refreshed only on stale/layout change). */
  docTop: number;
  docHeight: number;
  sticky: boolean;
  stickyMinY: number;
  stickyMaxY: number;
  /** Tracks whether this block has already settled into its off-screen state to skip work. */
  settled: '' | 'below' | 'above';
  /** This frame's measurement. */
  top: number;
  bottom: number;
}

function isInsideSticky(el: HTMLElement): boolean {
  for (let p: HTMLElement | null = el; p && p !== document.body; p = p.parentElement) {
    if (getComputedStyle(p).position === 'sticky') return true;
  }
  return false;
}

/** Marks the depth pass dirty: something other than scrolling moved the blocks. */
let liftsMoved = () => {};

if (!reduced) {
  const row = (el: HTMLElement) => {
    const spec = ROWS.find(([sel]) => el.matches(sel))?.[1];
    return spec ? byRule(el, spec) : null;
  };
  const heroBody = hero ? $('.hero__body', hero) : null;
  const items: Lift[] = [...lifts, ...(heroBody ? [heroBody] : [])].map((el) => ({
    el,
    kind: el === heroBody ? 'hero' : el.matches(SURFACE) ? 'surface' : 'copy',
    arrival: el.matches(LINES) ? byLines(el) : el.matches(FRAMES) ? byFrame(el) : row(el),
    y: 0,
    scale: 1,
    transform: '',
    opacity: '',
    docTop: 0,
    docHeight: 0,
    sticky: false,
    stickyMinY: 0,
    stickyMaxY: 0,
    settled: '',
    top: 0,
    bottom: 0,
  }));
  for (const item of items) item.el.style.transformOrigin = '0 0';

  // Focus can land on a control that is still on its way in or out: its block is lit at once
  // (see Arrival, above).
  let held: Lift | null = null;
  let heldBy: 1 | 2 = 1;
  let lastScroll = -1;
  let dirty = true;
  // Line breaks and rule positions are read again when the layout may have changed.
  let stale = true;
  /** The last scroll position of the page (read with the layout, not every frame). */
  let limit = Infinity;
  let cachedVh = window.innerHeight;
  let cachedBand = band();
  liftsMoved = () => {
    dirty = true;
    stale = true;
    for (const item of items) item.settled = '';
  };

  // The pose of every block is a function of where it is on screen now, and of nothing else:
  // arriving in its own way from under the fold, at rest while it is read, past the lens on
  // its way out (a little larger, gone). Scroll history, a reload in the middle of the page, a
  // resize or a sticky figure cannot leave anything dim, masked or displaced.
  const place = () => {
    const scroll = window.scrollY;
    if (scroll === lastScroll && !dirty) return;
    lastScroll = scroll;
    dirty = false;
    // Measure first, then write: cache document-relative positions when layout is stale so
    // ordinary scroll frames require zero getBoundingClientRect() forced layouts on flow items.
    if (stale) {
      stale = false;
      cachedVh = window.innerHeight;
      cachedBand = band();
      for (const item of items) item.arrival?.measure();
      limit = document.documentElement.scrollHeight - cachedVh;
      for (const item of items) {
        const r = item.el.getBoundingClientRect();
        item.top = r.top - item.y;
        item.docHeight = r.height / item.scale;
        item.docTop = item.top + scroll;
        item.bottom = item.top + item.docHeight;
        item.sticky = isInsideSticky(item.el);
        if (item.sticky) {
          const sec = item.el.closest<HTMLElement>('[data-station]') ?? item.el.parentElement;
          const sr = sec ? sec.getBoundingClientRect() : r;
          item.stickyMinY = sr.top + scroll - cachedVh;
          item.stickyMaxY = sr.bottom + scroll + cachedVh;
        }
      }
    } else {
      for (const item of items) {
        if (item.sticky && scroll >= item.stickyMinY && scroll <= item.stickyMaxY) {
          const r = item.el.getBoundingClientRect();
          item.top = r.top - item.y;
          item.bottom = item.top + r.height / item.scale;
        } else {
          item.top = item.docTop - scroll;
          item.bottom = item.top + item.docHeight;
        }
      }
    }
    const vh = cachedVh;
    const inBand = cachedBand;
    // The page runs out before its last blocks reach the place where they would be home: over
    // the last quarter of a screen of scroll every arrival is brought forward, so at the end
    // of the page nothing that can be seen is still on its way in.
    const hurry = vh * clamp01(1 - (limit - scroll) / (vh * 0.25));
    for (const item of items) {
      const lit = item === held ? heldBy : 0;
      const farBelow = !lit && item.kind !== 'hero' && item.top - hurry > vh * 1.15;
      const farAbove = !lit && item.kind !== 'hero' && item.bottom < -vh * 0.15;
      if (farBelow && item.settled === 'below') continue;
      if (farAbove && item.settled === 'above') continue;

      const surface = item.kind === 'surface';
      const from = vh * ARRIVE_FROM;
      const to = vh * ARRIVE_TO;
      // A block with its own arrival is never dimmed or moved by this pass on the way in.
      const veil = item.arrival ? item.arrival.pose(item.top - hurry, vh, lit) : 1;
      const a = item.kind === 'hero' || item.arrival ? 1 : clamp01((from - item.top + hurry) / (from - to));
      const arrived = 1 - (1 - a) * (1 - a);
      const banded = item.kind === 'copy' && inBand && !item.el.closest('.contact');
      const out = vh * (item.kind === 'hero' ? LEAVE_FROM_HERO : surface ? LEAVE_FROM_SURFACE : banded ? BAND_FROM : LEAVE_FROM);
      const gone = vh * (item.kind === 'hero' ? LEAVE_TO_HERO : banded ? BAND_TO : LEAVE_TO);
      let l = clamp01((out - item.bottom) / (out - gone));
      // Where the hero's reading column is on the first screen (wide layouts), it leaves with
      // the lift-off itself, over the first third of a screen of scroll, so the flight to the
      // gate has the frame. Where it starts under the fold (phones) it leaves by its place.
      if (item.kind === 'hero' && item.top + scroll + (item.bottom - item.top) * 0.6 < vh) {
        l = Math.max(l, clamp01((scroll - vh * 0.03) / (vh * 0.3)));
      }
      const left = l * l;

      let y = 64 * (1 - arrived);
      let scale = 1;
      if (item.kind === 'copy') {
        y -= 24 * left;
        scale = 0.93 + 0.07 * arrived + 0.04 * left;
      } else if (item.kind === 'hero') {
        // The reading column lifts away with the name as the camera takes off.
        y = -60 * left;
      }
      const opacity = lit ? 1 : veil * arrived * (1 - left);

      const moved = Math.abs(y) > 0.01 || Math.abs(scale - 1) > 0.0001;
      item.y = moved ? y : 0;
      item.scale = moved ? scale : 1;
      const transform = moved ? `translate3d(0,${y.toFixed(2)}px,0) scale(${scale.toFixed(4)})` : '';
      if (transform !== item.transform) item.el.style.transform = item.transform = transform;
      // At rest nothing is left inline, so the stylesheet's own states (hover dims) apply.
      const shown = opacity > 0.999 ? '' : opacity.toFixed(3);
      if (shown !== item.opacity) item.el.style.opacity = item.opacity = shown;
      item.settled = farBelow ? 'below' : farAbove ? 'above' : '';
    }
  };
  place();
  ticker.add(place);
  scrollTrigger.addEventListener('refresh', liftsMoved);
  window.addEventListener('resize', liftsMoved);
  document.fonts?.ready.then(liftsMoved);
  document.addEventListener('focusin', (e) => {
    held = items.find((item) => item.el.contains(e.target as Node)) ?? null;
    heldBy = (e.target as Element | null)?.matches?.(':focus-visible') ? 2 : 1;
    dirty = true;
  });
  document.addEventListener('focusout', () => {
    held = null;
    dirty = true;
  });
}

// Figures that are the point of their sentence count up to their value once, as they arrive.
if (!reduced) {
  for (const el of $$<HTMLElement>('.speed .fig')) {
    const m = /^(\d[\d,]*)(?![.\d])([\s\S]*)$/.exec(el.textContent ?? '');
    if (!m) continue;
    const end = Number(m[1].replace(/,/g, ''));
    const comma = m[1].includes(',');
    const rest = m[2];
    const show = (v: number) => {
      el.textContent = (comma ? Math.round(v).toLocaleString('en-US') : String(Math.round(v))) + rest;
    };
    scrollTrigger.create({
      trigger: el,
      start: 'top 85%',
      once: true,
      onEnter: () => {
        // Hold the figure's final width while it counts, so the sentence never rewraps.
        el.style.display = 'inline-block';
        el.style.minWidth = `${el.getBoundingClientRect().width}px`;
        run(
          1.2,
          'power3.out',
          (ratio) => show(end * ratio),
          () => {
            show(end);
            el.style.removeProperty('display');
            el.style.removeProperty('min-width');
          },
        );
      },
    });
  }
}

// ------------------------------------------------------------------ rail

/** Takes the reader to station i; a click also moves keyboard focus to its heading. */
function go(i: number, focusHeading: boolean) {
  const s = stations[i];
  glide(s, !focusHeading);
  if (!focusHeading) return;
  const heading = s.querySelector<HTMLElement>('h1, h2');
  heading?.setAttribute('tabindex', '-1');
  heading?.focus({ preventScroll: true });
}

registerTravel((name, focusHeading) => {
  const i = stations.findIndex((s) => s.dataset.station === name);
  if (i >= 0) go(i, focusHeading);
});

// The rail is also a way around: each tick is a key that takes you to its station.
const NAMES: Record<string, string> = {
  hero: 'Start',
  pipeline: 'Loyalty pipeline',
  recovery: 'Recovery console',
  registry: 'Proof of Humanity',
  duplicates: 'Duplicate finder',
  speed: 'Twenty minutes to seven seconds',
  experience: 'Experience',
  about: 'About',
  contact: 'Contact',
};
const rail = document.createElement('nav');
rail.className = 'rail';
rail.setAttribute('aria-label', 'Stations');
const ticks = stations.map((s) => {
  const t = document.createElement('button');
  t.type = 'button';
  t.className = 'rail__tick';
  const label = document.createElement('span');
  label.className = 'rail__label';
  label.textContent = NAMES[s.dataset.station ?? ''] ?? s.dataset.station ?? '';
  t.appendChild(label);
  t.addEventListener('click', () => go(stations.indexOf(s), true));
  rail.appendChild(t);
  return t;
});
document.body.appendChild(rail);

// Arrow keys move between stations once a key has focus (a roving tab stop: Tab enters the
// rail once, on the current station).
rail.addEventListener('keydown', (e) => {
  const i = ticks.indexOf(document.activeElement as HTMLButtonElement);
  if (i < 0) return;
  const k = e.key;
  let next = -1;
  if (k === 'ArrowDown' || k === 'ArrowRight') next = Math.min(ticks.length - 1, i + 1);
  else if (k === 'ArrowUp' || k === 'ArrowLeft') next = Math.max(0, i - 1);
  else if (k === 'Home') next = 0;
  else if (k === 'End') next = ticks.length - 1;
  if (next < 0) return;
  e.preventDefault();
  go(next, false);
  ticks[next].focus();
});

let activeStation = -1;
const markTicks = () => {
  ticks.forEach((t, j) => {
    t.classList.toggle('is-on', j === activeStation);
    t.classList.toggle('is-past', j < activeStation);
    t.tabIndex = j === Math.max(0, activeStation) ? 0 : -1;
    if (j === activeStation) t.setAttribute('aria-current', 'true');
    else t.removeAttribute('aria-current');
  });
  const name = stations[Math.max(0, Math.min(stations.length - 1, activeStation))]?.dataset.station ?? STATION_ORDER[0];
  if (isStation(name)) reportStation(name);
};
markTicks();

const placeTicks = () => {
  const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  stations.forEach((s, i) => {
    const top = s.getBoundingClientRect().top + window.scrollY;
    ticks[i].style.setProperty('--at', String(Math.min(1, Math.max(0, top / max))));
  });
};
scrollTrigger.addEventListener('refresh', placeTicks);

stations.forEach((s, i) => {
  scrollTrigger.create({
    trigger: s,
    start: 'top 55%',
    end: 'bottom 55%',
    onToggle: (self) => {
      if (self.isActive) activeStation = i;
      else if (activeStation === i) activeStation = self.direction > 0 ? i + 1 : i - 1;
      markTicks();
    },
  });
});

// ------------------------------------------------------------------ cursor

// What a key opens does not animate; what a pointer opens does (src/css/shell.css reads this).
{
  const root = document.documentElement;
  const by = (how: string) => () => {
    if (root.dataset.input !== how) root.dataset.input = how;
  };
  window.addEventListener('keydown', by('key'), true);
  window.addEventListener('pointerdown', by('pointer'), true);
}

if (finePointer && !reduced) {
  const dot = document.createElement('div');
  dot.className = 'cursor';
  dot.setAttribute('aria-hidden', 'true');
  document.body.appendChild(dot);
  // As quick as the keys it lands on: a longer follow reads as a dot trailing the pointer.
  const xTo = quickTo(dot, 'x', 0.12, 'power3.out');
  const yTo = quickTo(dot, 'y', 0.12, 'power3.out');
  const usable = 'a, button, input, select, textarea, label, [role="tab"], [data-field-canvas]';
  let placed = false;
  window.addEventListener(
    'pointermove',
    (e) => {
      if (e.pointerType !== 'mouse') return;
      if (!placed) {
        set(dot, { x: e.clientX, y: e.clientY });
        placed = true;
      }
      xTo(e.clientX);
      yTo(e.clientY);
      const over = (e.target as Element | null)?.closest?.(usable);
      dot.classList.toggle('is-on', !!over);
    },
    { passive: true },
  );
  window.addEventListener('pointerdown', () => dot.classList.add('is-down'), { passive: true });
  window.addEventListener('pointerup', () => dot.classList.remove('is-down'), { passive: true });
  document.documentElement.addEventListener('pointerleave', () => dot.classList.remove('is-on'));
}

// Fallback posters, the collapsed gate and narrow-screen panel switches change the
// page height after boot. Refresh their reading bounds when the layout actually changes.
const readingSurface = $('main');
let surfaceWidth = -1;
let surfaceHeight = -1;
let refreshFrame = 0;
if (readingSurface) {
  new ResizeObserver(([entry]) => {
    const { width, height } = entry.contentRect;
    if (width === surfaceWidth && height === surfaceHeight) return;
    surfaceWidth = width;
    surfaceHeight = height;
    liftsMoved();
    if (refreshFrame) return;
    refreshFrame = requestAnimationFrame(() => {
      refreshFrame = 0;
      scrollTrigger.refresh();
    });
  }).observe(readingSurface);
}

// Fonts change line breaks and section heights; re-measure once they land.
document.fonts?.ready.then(() => scrollTrigger.refresh());
placeTicks();

export { lenis };

// ------------------------------------------------------------------ the page

// When the on-call clock's last flap lands on 03:00 (src/world/world.ts), the page takes the
// hit too: the hour in the question turns red and the way to reach me is lit once.
window.addEventListener('workbench:paged', (e) => {
  const on = !!(e as CustomEvent<{ on: boolean }>).detail?.on;
  document.querySelector('.contact')?.classList.toggle('is-paged', on);
});
