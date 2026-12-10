import type { LayerName } from './scene';
import type { World } from './world/world';
import { $, $$, SIM_EVENT, publishBoot, cancelFrame, nextFrame, reducedMotion, scrollState, type SimDetail } from './dom';
import { scrollTrigger } from './scroll-engine';

/**
 * DOM side of the world (src/world/world.ts): one fixed WebGL canvas behind all content.
 * This module boots it after first paint, hands it the hero's slot (where the console is
 * framed), the callouts, the layer hovers and the console's simulation snapshots, reports the
 * real loading steps to the shell's boot log, and keeps the page whole without WebGL: posters
 * then stand in for the console and the instrument.
 */

const track = $('[data-track]');
const canvas = (() => {
  let c = $<HTMLCanvasElement>('canvas[data-world]');
  if (!c) {
    c = document.createElement('canvas');
    c.className = 'world';
    c.setAttribute('data-world', '');
    c.setAttribute('aria-hidden', 'true');
    document.body.prepend(c);
  }
  return c;
})();
const heroName = $('.hero__name');
const heroSlot = $('[data-slot="hero"]');
const calloutList = $('[data-callouts]');

let world: World | null = null;
let hot: LayerName | null = null;
let sim: SimDetail = null;

// ------------------------------------------------------------------ DOM hooks

/**
 * The layer being read lights on the instrument: the row crossing the middle of the viewport
 * (so scrolling, the keyboard and touch all get it), and a hovered or tapped row takes over.
 */
const rows = $$('[data-layer]');
let reading: LayerName | null = null;
let pointed: LayerName | null = null;
function emphasise() {
  const next = pointed ?? reading;
  if (next === hot) return;
  hot = next;
  for (const r of rows) r.classList.toggle('is-hot', r.dataset.layer === hot);
  world?.setHot(hot);
}
for (const row of rows) {
  const name = row.dataset.layer as LayerName;
  row.addEventListener('pointerenter', (e) => {
    if (e.pointerType !== 'mouse') return;
    pointed = name;
    emphasise();
  });
  row.addEventListener('pointerleave', (e) => {
    if (e.pointerType !== 'mouse') return;
    pointed = null;
    emphasise();
  });
  // A tap pins the row until it is tapped again or the list scrolls away.
  row.addEventListener('click', () => {
    pointed = pointed === name ? null : name;
    emphasise();
  });
}
const readingWatch = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      const name = (e.target as HTMLElement).dataset.layer as LayerName;
      if (e.isIntersecting) reading = name;
      else if (reading === name) reading = null;
    }
    if (!reading) pointed = null;
    emphasise();
  },
  { rootMargin: '-45% 0px -45% 0px' },
);
for (const r of rows) readingWatch.observe(r);

/**
 * A hovered heading, or focus inside its station, draws a brass connector from the end of the
 * heading's last line to the station's object in the world.
 */
const LINKED = new Set(['pipeline', 'recovery', 'registry', 'duplicates', 'speed', 'experience', 'contact']);
for (const sec of $$('section[data-station]')) {
  const name = sec.dataset.station ?? '';
  const h = sec.querySelector<HTMLElement>('h2');
  if (!LINKED.has(name) || !h) continue;
  const on = () => {
    const range = document.createRange();
    range.selectNodeContents(h);
    const lines = range.getClientRects();
    const r = lines.length ? lines[lines.length - 1] : h.getBoundingClientRect();
    world?.link(name, { x: r.right + window.scrollX + 14, y: r.top + window.scrollY + r.height * 0.55 });
  };
  const off = () => world?.link(null);
  h.addEventListener('pointerenter', (e) => {
    if (e.pointerType === 'mouse') on();
  });
  h.addEventListener('pointerleave', (e) => {
    if (e.pointerType === 'mouse') off();
  });
  sec.addEventListener('focusin', on);
  sec.addEventListener('focusout', (e) => {
    if (!sec.contains(e.relatedTarget as Node | null)) off();
  });
}

// Snapshots from the recovery console drive the lamp, the pucks and the rotor.
window.addEventListener(SIM_EVENT, (e) => {
  sim = (e as CustomEvent<SimDetail>).detail;
  world?.setSim(sim);
});

// A poster that fails to load hides itself rather than showing a broken-image glyph.
for (const img of $$<HTMLImageElement>('img[data-poster], img[data-chapter-poster]')) {
  const failed = () => img.setAttribute('data-failed', '');
  if (img.complete && img.getAttribute('src') && !img.naturalWidth) failed();
  img.addEventListener('error', failed);
  img.addEventListener('load', () => img.removeAttribute('data-failed'));
}

/**
 * The name and the instrument share the bench lamp. The world reports where the key light
 * falls on screen; the name's shadow layer (track.css) is offset away from it.
 */
function setLight(x: number, y: number) {
  if (!heroName) return;
  heroName.style.setProperty('--lx', x.toFixed(2));
  heroName.style.setProperty('--ly', y.toFixed(2));
}

// ------------------------------------------------------------------ fallback

/** Without WebGL the page keeps its posters: assembled in the hero, exploded in the pipeline. */
let failed = false;
function fail(reason: unknown) {
  if (failed) return;
  failed = true;
  if (reason) console.warn('World unavailable, showing the posters.', reason);
  const w = world;
  world = null;
  w?.dispose();
  document.documentElement.classList.remove('has-world');
  document.documentElement.classList.add('no-world');
  track?.classList.remove('is-loading');
  track?.classList.remove('has-3d');
  track?.classList.add('no-3d');
  // The posters are only fetched here: with the world running nobody needs them.
  for (const img of $$<HTMLImageElement>('img[data-poster], img[data-chapter-poster]')) if (!img.getAttribute('src') && img.dataset.src) img.src = img.dataset.src;
  // Said plainly, once, in the shell's status line: the page is whole, only the world is still.
  publishBoot({ label: reason ? 'world stopped: stills shown' : 'no webgl: stills shown', status: 'ok' });
}

// ------------------------------------------------------------------ boot

async function boot() {
  let gl: WebGL2RenderingContext | null = null;
  let mod: typeof import('./world/world');
  publishBoot({ label: 'three.js', status: 'start' });
  try {
    mod = await import('./world/world');
  } catch (err) {
    publishBoot({ label: 'three.js', status: 'fail' });
    return fail(err);
  }
  // The renderer's real weight on the wire: the three.js chunk plus the world's own.
  const bytes = (performance.getEntriesByType('resource') as PerformanceResourceTiming[])
    .filter((r) => /\/(three\.module|world)-[\w-]+\.js/.test(r.name))
    .reduce((sum, r) => sum + (r.encodedBodySize || r.transferSize || 0), 0);
  publishBoot({ label: 'three.js', status: 'ok', detail: bytes ? `${Math.round(bytes / 1000)} kB` : undefined });
  const quality = mod.detectQuality();
  try {
    gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: quality === 'low',
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
      stencil: false,
    });
  } catch {
    gl = null;
  }
  if (!gl) return fail(null);
  track?.classList.add('is-loading');
  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    fail('WebGL context lost');
  });

  try {
    const { createWorld } = mod;
    world = await createWorld({
      canvas,
      context: gl,
      quality,
      reduced: () => reducedMotion.matches,
      smoothed: () => scrollState.smooth,
      requestFrame: nextFrame,
      cancelFrame,
      modelUrl: `${import.meta.env.BASE_URL}models/instrument.glb`,
      callouts: calloutList,
      heroSlot,
      onFirstFrame: () => {
        canvas.classList.add('is-on');
        document.documentElement.classList.add('has-world');
      },
      onInstrument: () => {
        track?.classList.add('has-3d');
        track?.classList.remove('is-loading');
      },
      onLight: setLight,
      onFail: (reason) => fail(reason),
    });
    if (failed) {
      world.dispose();
      world = null;
      return;
    }
    world.setHot(hot);
    world.setSim(sim);
    // Pinned sections and late layout (fonts, the console building itself) move every station.
    scrollTrigger.addEventListener('refresh', () => world?.refresh());
    document.fonts?.ready.then(() => world?.refresh());
  } catch (err) {
    fail(err);
  }
}

// three.js loads right after first paint, so the entry screen paints immediately without waiting on idle timers.
const go = () => requestAnimationFrame(() => void boot());
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', go, { once: true });
else go();
