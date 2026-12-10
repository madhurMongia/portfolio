import { $, chooseMotion, reducedMotion } from './dom';

/**
 * Invitations. Everything on this page that can be operated says so: when a working part
 * comes to rest on screen, a brass tag beside it names the thing to do ("Cut the service"),
 * and the part itself pulses once or twice. The tag goes for good the first time the part is
 * used. Tags are decoration for sighted pointer and touch users; the controls keep their own
 * accessible names, so the tags are hidden from assistive technology.
 */

interface Invite {
  /** The control or surface being pointed at. */
  anchor: string;
  text: string;
  /** Which side of the anchor the tag stands on. */
  side: 'right' | 'left' | 'top' | 'bottom';
  /** What counts as having used it: an event on the anchor (or on `on`, if given). */
  event: 'click' | 'pointerdown' | 'pointerenter' | 'input';
  on?: string;
  /** Narrow screens: put the tag here instead (most have no room beside things). */
  narrow?: 'top' | 'bottom' | 'none';
  /** Stacked layouts (phones, upright tablets), tag above: how far down the anchor it points (0 top edge, 1 bottom). */
  narrowAt?: number;
  /** Wording for touch screens, where it differs by more than "tap". */
  touch?: string;
  /** Only while the page is at its very top (the hero's part flies away with the first scroll). */
  atTop?: boolean;
}

const INVITES: Invite[] = [
  { anchor: '[data-slot="hero"]', text: 'Click the console, or press /', touch: 'Tap the console for a shell', side: 'top', event: 'click', narrow: 'top', narrowAt: 0.3, atTop: true },
  { anchor: '[data-layers] > div', text: 'Point at a layer to light it on the machine', side: 'right', event: 'pointerenter', on: '[data-layers] > div', narrow: 'none' },
  { anchor: '[data-sim-toggle]', text: 'Break it. Nothing gets lost', side: 'top', event: 'click', narrow: 'top' },
  { anchor: '[data-seg]', text: 'Pick a layer', side: 'top', event: 'click', on: '[data-seg] [role="tab"]', narrow: 'top' },
  { anchor: '[data-submit="eth"]', text: 'Submit one and follow it across', side: 'top', event: 'click', narrow: 'none' },
  { anchor: '[data-field-canvas]', text: 'Click anywhere in the field to search', side: 'top', event: 'pointerdown', narrow: 'top' },
  { anchor: '[data-race-replay]', text: 'Watch twenty minutes at 500×', side: 'right', event: 'click', narrow: 'bottom' },
];

const layer = document.createElement('div');
layer.className = 'invites';
layer.setAttribute('aria-hidden', 'true');
const main = $('main');

if (main) {
  main.append(layer);
  const narrow = () => window.innerWidth < 720;
  const touch = window.matchMedia('(pointer: coarse)').matches;
  let mast = document.querySelector<HTMLElement>('.masthead')?.offsetHeight ?? 64;
  interface LiveItem {
    invite: Invite;
    el: HTMLElement;
    tag: HTMLElement;
    shown: boolean;
    /** Cached document-relative Y used to clear the masthead on scroll without forced layouts. */
    docClearY: number;
    positioned: boolean;
    sticky: boolean;
  }
  const live: LiveItem[] = [];

  const updateClearance = () => {
    const sy = window.scrollY;
    const vh = window.innerHeight;
    let needsStickyPlace = false;
    for (const item of live) {
      if (!item.shown) continue;
      if (item.sticky) {
        needsStickyPlace = true;
        continue;
      }
      if (!item.positioned) continue;
      const clear = item.docClearY - sy;
      item.tag.classList.toggle('is-on', clear > mast && !(item.invite.atTop && sy > vh * 0.12));
    }
    if (needsStickyPlace) place();
  };

  const place = () => {
    let anyShown = false;
    for (const item of live) if (item.shown) { anyShown = true; break; }
    if (!anyShown) return;
    mast = document.querySelector<HTMLElement>('.masthead')?.offsetHeight ?? 64;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const sy = window.scrollY;
    const small = narrow();
    // The hero is stacked (console under the gate) on anything but a wide landscape screen.
    const stacked = small || vw < 900 || vw / vh < 1.25;
    const base = main.getBoundingClientRect();
    let consoleMid: number | null = null;
    // Batch all layout reads before any DOM writes to avoid layout thrashing.
    const reads: { item: LiveItem; r: DOMRect; tw: number }[] = [];
    for (const item of live) {
      if (!item.shown) continue;
      const r = item.el.getBoundingClientRect();
      const tw = item.tag.offsetWidth;
      if (item.invite.atTop && !stacked && consoleMid === null) {
        const parsed = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--console-y'));
        consoleMid = Number.isFinite(parsed) ? parsed : NaN;
      }
      reads.push({ item, r, tw });
    }
    for (const { item, r, tw } of reads) {
      const want = small ? item.invite.narrow ?? item.invite.side : item.invite.side;
      // No room for this one on a narrow screen: its key speaks for itself there.
      if (want === 'none') {
        item.positioned = false;
        item.tag.classList.remove('is-on');
        continue;
      }
      let side = want;
      // A tag that does not fit beside its part stands above it.
      if ((side === 'right' && r.right + tw + 14 > vw - 12) || (side === 'left' && r.left - tw - 14 < 12)) {
        // No room beside the part: the tag takes its narrow-screen place, or steps out.
        const fallback = item.invite.narrow ?? 'top';
        if (fallback === 'none') {
          item.positioned = false;
          item.tag.classList.remove('is-on');
          continue;
        }
        side = fallback;
      }
      item.tag.dataset.side = side;
      let x = side === 'right' ? r.right : side === 'left' ? r.left : r.left + Math.min(r.width / 2, 160);
      let y = side === 'top' ? r.top + (stacked ? (item.invite.narrowAt ?? 0) * r.height : 0) : side === 'bottom' ? r.bottom : r.top + r.height / 2;
      // The hero's tag stands above the console's screen (the world reports where its middle
      // is), never on the lines being typed there.
      if (item.invite.atTop && !stacked && consoleMid !== null && Number.isFinite(consoleMid)) {
        y = Math.min(y, (consoleMid / 100 - 0.2) * vh);
      }
      // A tag above or below its part stays whole on screen; its notch keeps pointing at the part.
      if (side === 'top' || side === 'bottom') {
        const kept = Math.max(12, Math.min(x, vw - tw - 20));
        item.tag.style.setProperty('--notch', `${Math.round(Math.min(tw - 28, x - kept))}px`);
        x = kept;
      }
      item.tag.style.left = `${Math.round(x - base.left)}px`;
      item.tag.style.top = `${Math.round(y - base.top)}px`;
      // A tag never slides under the masthead: it steps out while its part is that high.
      const clear = side === 'top' ? y - 44 : y - 16;
      item.docClearY = clear + sy;
      item.positioned = true;
      item.tag.classList.toggle('is-on', clear > mast && !(item.invite.atTop && sy > vh * 0.12));
    }
  };

  let scrollRaf = 0;
  const onScroll = () => {
    if (scrollRaf) return;
    let anyShown = false;
    for (const item of live) if (item.shown) { anyShown = true; break; }
    if (!anyShown) return;
    scrollRaf = requestAnimationFrame(() => {
      scrollRaf = 0;
      updateClearance();
    });
  };

  // A part is invited while it rests in the middle of the screen: not while it is still
  // travelling in (the depth pass moves it), and not once it has gone past.
  const watch = new IntersectionObserver(
    (entries) => {
      let needsPlace = false;
      for (const entry of entries) {
        const item = live.find((x) => x.el === entry.target);
        if (!item) continue;
        item.shown = entry.isIntersecting;
        if (item.shown) needsPlace = true;
        else item.positioned = false;
        item.tag.classList.toggle('is-on', item.shown);
        item.el.classList.toggle('is-invited', item.shown);
      }
      if (needsPlace) place();
    },
    { rootMargin: '-14% 0px -18% 0px', threshold: 0.35 },
  );

  for (const invite of INVITES) {
    const el = $(invite.anchor);
    if (!el) continue;
    const tag = document.createElement('span');
    tag.className = 'invite';
    tag.textContent = touch ? invite.touch ?? invite.text.replace(/^Click/, 'Tap').replace(/^Point at/, 'Tap') : invite.text;
    layer.append(tag);
    let sticky = false;
    for (let p: HTMLElement | null = el; p && p !== main; p = p.parentElement) {
      if (getComputedStyle(p).position === 'sticky') {
        sticky = true;
        break;
      }
    }
    const item: LiveItem = { invite, el, tag, shown: false, docClearY: 0, positioned: false, sticky };
    live.push(item);
    watch.observe(el);
    const used = () => {
      watch.unobserve(el);
      tag.remove();
      el.classList.remove('is-invited');
      live.splice(live.indexOf(item), 1);
    };
    const targets = invite.on ? document.querySelectorAll(invite.on) : [el];
    targets.forEach((t) => t.addEventListener(invite.event, used, { once: true, passive: true }));
  }

  window.addEventListener('resize', place);
  window.addEventListener('scroll', onScroll, { passive: true });
  // The world reports where the console's screen is once its entrance has settled.
  window.addEventListener('workbench:entered', () => [600, 1800, 3400, 5200].forEach((ms) => window.setTimeout(place, ms)), { once: true });
  new ResizeObserver(place).observe(main);
}

// The scroll cue has done its job at the first scroll: it goes, and stays gone.
const cue = $('.hero__cue');
if (cue) {
  const done = () => {
    if (window.scrollY < 12) return;
    cue.classList.add('is-done');
    window.removeEventListener('scroll', done);
  };
  window.addEventListener('scroll', done, { passive: true });
}

// The console in the hero opens the shell.
for (const el of document.querySelectorAll('[data-shell-open]')) {
  el.addEventListener('click', () => {
    // Releasing a look-around drag over the console is not a request for the shell.
    if (performance.now() - Number(document.documentElement.dataset.looked ?? -1e9) < 300) return;
    window.dispatchEvent(new CustomEvent('workbench:shell', { detail: {} }));
  });
}

// The motion switches (masthead and footer): each says what is on, and changes it.
for (const motionSwitch of document.querySelectorAll<HTMLButtonElement>('[data-motion-switch]')) {
  const calm = reducedMotion.matches;
  const short = motionSwitch.dataset.motionSwitch === 'short';
  motionSwitch.textContent = short ? (calm ? 'Motion off' : 'Motion on') : calm ? 'Motion is reduced: turn it on' : 'Motion is on: reduce it';
  motionSwitch.setAttribute('aria-label', calm ? 'Motion is reduced. Turn full motion on' : 'Motion is on. Switch to reduced motion');
  motionSwitch.addEventListener('click', () => chooseMotion(calm ? 'full' : 'reduced'));
}
