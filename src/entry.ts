import { $, BOOT_EVENT, chooseMotion, motionUndecided, reducedMotion, type BootDetail } from './dom';

/**
 * The entry screen: what the visitor sees while the world loads. Everything on it is real:
 * the log is the page's own loading steps with their measured sizes and times, the figure is
 * the share of those steps that are done, the readouts are this browser's. When the world is
 * up the screen switches off like a display (a line, then nothing) and the hero begins.
 *
 * It is also where motion is chosen: if the system asks for reduced motion, the visitor is
 * told what this site is and offered both versions before anything moves.
 */

/** Dispatched on window once the entry screen has gone and the page is on stage. */
export const ENTERED_EVENT = 'workbench:entered';

const root = document.documentElement;
const boot = $('[data-boot]');
const calm = reducedMotion.matches;

/** The page behind the entry screen cannot be reached while a choice is being asked for. */
const behind = () => document.querySelectorAll<HTMLElement>('.masthead, main, .foot, .skip');
let chose = false;

function entered() {
  root.classList.remove('booting');
  root.classList.add('entered');
  boot?.remove();
  behind().forEach((el) => (el.inert = false));
  // After a choice made on the entry screen, focus goes to the page's first heading.
  if (chose) {
    const h1 = document.querySelector<HTMLElement>('h1');
    h1?.setAttribute('tabindex', '-1');
    h1?.focus({ preventScroll: true });
  }
  window.dispatchEvent(new CustomEvent(ENTERED_EVENT));
}

// Back from a motion change (src/dom.ts chooseMotion): return to where the visitor was.
try {
  const back = sessionStorage.getItem('return-to');
  if (back !== null) {
    sessionStorage.removeItem('return-to');
    const y = Number(back) || 0;
    const restore = () => window.scrollTo(0, y);
    if (document.readyState === 'complete') restore();
    else window.addEventListener('load', () => window.setTimeout(restore, 60), { once: true });
  }
} catch {
  // No session storage.
}

// A choice made on the entry screen arrives as ?motion=…; keep the address clean.
if (new URLSearchParams(location.search).has('motion')) {
  const url = new URL(location.href);
  url.searchParams.delete('motion');
  history.replaceState(null, '', url);
}

if (!boot || !root.classList.contains('booting')) {
  entered();
} else {
  const pct = $('[data-boot-pct]', boot);
  const bar = $('[data-boot-bar]', boot);
  const log = $('[data-boot-log]', boot);
  const facts = $('[data-boot-facts]', boot);
  const choice = $('[data-boot-choice]', boot);
  const field = $<HTMLCanvasElement>('[data-boot-field]', boot);
  const started = performance.now();

  // ---------------------------------------------------------------- readouts
  const fact = (name: string, value: string) => {
    if (!facts) return;
    const row = document.createElement('div');
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = name;
    dd.textContent = value;
    row.append(dt, dd);
    facts.append(row);
  };
  // What was actually obtained, not what the browser advertises: set when the world reports.
  fact('renderer', 'checking');
  const rendererFact = facts?.lastElementChild?.querySelector('dd') ?? null;
  fact('viewport', `${window.innerWidth} × ${window.innerHeight} @${(window.devicePixelRatio || 1).toFixed(window.devicePixelRatio % 1 ? 1 : 0)}x`);
  fact('motion', calm ? 'reduced' : 'full');
  fact('threads', String(navigator.hardwareConcurrency || 1));
  // A running clock: how long this boot has taken so far.
  fact('elapsed', '0.0 s');
  const elapsed = facts?.lastElementChild?.querySelector('dd') ?? null;

  // ---------------------------------------------------------------- the meter
  // The site's own ruler (the one the speed figure and the share rails are drawn on): a mark
  // every 2%, a longer one every 10, and a brass bar that grows along it.
  if (bar) {
    for (let i = 0; i <= 50; i++) {
      const tick = document.createElement('i');
      tick.style.setProperty('--at', String(i / 50));
      if (i % 5 === 0) tick.className = 'is-major';
      bar.append(tick);
    }
    bar.append(document.createElement('b'));
  }
  /** The steps the opening frame waits for (src/world/world.ts OPENING, plus the renderer). */
  const NEEDED = ['three.js', 'models/hall.glb', 'models/terminal.glb', 'objects/portal', 'objects/eventField'];
  const done = new Set<string>();
  let ready = false;
  let target = 0.04;
  let shown = 0;
  const paint = () => {
    const whole = Math.round(shown * 100);
    if (pct) pct.textContent = String(whole).padStart(3, '0');
    pct?.closest('[role="progressbar"]')?.setAttribute('aria-valuenow', String(whole));
    boot.style.setProperty('--boot', shown.toFixed(3));
  };

  // ---------------------------------------------------------------- the log
  const rows = new Map<string, HTMLElement>();
  function line(step: BootDetail) {
    if (!log) return;
    let row = rows.get(step.label);
    if (!row) {
      row = document.createElement('li');
      row.append(document.createElement('span'), document.createElement('span'), document.createElement('span'));
      (row.children[0] as HTMLElement).textContent = step.label;
      rows.set(step.label, row);
      log.append(row);
      while (log.children.length > 9) log.firstElementChild?.remove();
    }
    (row.children[1] as HTMLElement).textContent = step.detail ?? '';
    (row.children[2] as HTMLElement).textContent = step.status === 'start' ? '' : step.status;
    row.dataset.status = step.status;
  }

  window.addEventListener(BOOT_EVENT, (e) => {
    const step = (e as CustomEvent<BootDetail>).detail;
    if (!step) return;
    line(step);
    if (step.status === 'start') return;
    if (NEEDED.includes(step.label)) done.add(step.label);
    if (rendererFact) {
      if (/^(no webgl|world stopped)/.test(step.label)) rendererFact.textContent = 'stills';
      else if (step.status === 'ok' && /^(models\/|objects\/|world$)/.test(step.label)) rendererFact.textContent = 'WebGL 2';
    }
    // "world" closes the sequence either way: up, or stopped and showing stills.
    if (step.label === 'world' || /stills shown$/.test(step.label)) ready = true;
    target = ready ? 1 : Math.max(target, 0.06 + 0.9 * (done.size / NEEDED.length));
  });
  // Nothing may keep the page behind this screen: after 14 s it opens regardless.
  window.setTimeout(() => {
    ready = true;
    target = 1;
    // Still waiting for a choice: make sure its keys are on screen.
    if (undecided) choice?.querySelector('[data-motion-choose]')?.scrollIntoView({ block: 'nearest' });
  }, 14000);

  // ---------------------------------------------------------------- the choice
  let undecided = motionUndecided();
  if (undecided && choice) {
    choice.hidden = false;
    boot.classList.add('has-choice');
    behind().forEach((el) => (el.inert = true));
    for (const button of choice.querySelectorAll<HTMLButtonElement>('[data-motion-choose]')) {
      button.addEventListener('click', () => {
        if (button.dataset.motionChoose === 'full') return chooseMotion('full');
        // Calm is how the page is already running: remember it and carry on.
        try {
          localStorage.setItem('motion', 'reduced');
        } catch {
          // Private windows: asked again next time.
        }
        root.dataset.motion = 'reduced';
        chose = true;
        undecided = false;
        choice.hidden = true;
        boot.classList.remove('has-choice');
      });
    }
    const first = choice.querySelector<HTMLButtonElement>('[data-motion-choose="full"]');
    first?.focus({ preventScroll: true });
    // Wherever the frame ended up, the keys are brought into view.
    requestAnimationFrame(() => first?.scrollIntoView({ block: 'nearest' }));
  }

  // ---------------------------------------------------------------- the backdrop
  // Routing traces: runners cross a grid from the left, turning at nodes, each leaving a line
  // that fades. A still drawing under reduced motion.
  let stopField = () => {};
  const ctx = field?.getContext('2d');
  if (field && ctx) {
    const CELL = 34;
    let w = 0;
    let h = 0;
    let dpr = 1;
    interface Runner { x: number; y: number; dx: number; dy: number; left: number; hot: boolean; speed: number }
    const runners: Runner[] = [];
    const spawn = (r: Runner) => {
      r.x = -CELL * (1 + Math.floor(Math.random() * 6));
      r.y = CELL * (1 + Math.floor(Math.random() * Math.max(1, h / CELL - 1)));
      r.dx = 1;
      r.dy = 0;
      r.left = CELL * (2 + Math.floor(Math.random() * 6));
      r.hot = Math.random() < 0.3;
      r.speed = 90 + Math.random() * 150;
    };
    const size = () => {
      dpr = Math.min(2, window.devicePixelRatio || 1);
      w = field.clientWidth;
      h = field.clientHeight;
      field.width = Math.round(w * dpr);
      field.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#0a1d1e';
      ctx.fillRect(0, 0, w, h);
    };
    size();
    window.addEventListener('resize', size);
    const count = Math.max(12, Math.min(44, Math.round((w * h) / 30000)));
    for (let i = 0; i < count; i++) {
      const r = { x: 0, y: 0, dx: 1, dy: 0, left: 0, hot: false, speed: 100 };
      spawn(r);
      r.x = Math.random() * w;
      runners.push(r);
    }
    const step = (dt: number) => {
      // Old lines sink back into the ground colour.
      ctx.fillStyle = 'rgba(10, 29, 30, 0.022)';
      ctx.fillRect(0, 0, w, h);
      const segCool: number[] = [];
      const segHot: number[] = [];
      const padsHot: number[] = [];
      const padsCool: number[] = [];
      // Advance each runner once and batch strokes into two paths (cool vs hot) by its initial color.
      for (const r of runners) {
        const wasHot = r.hot;
        const d = Math.min(r.left, r.speed * dt);
        const x1 = r.x + r.dx * d;
        const y1 = r.y + r.dy * d;
        (wasHot ? segHot : segCool).push(r.x, r.y, x1, y1);
        r.x = x1;
        r.y = y1;
        r.left -= d;
        if (r.left <= 0.001) {
          (wasHot ? padsHot : padsCool).push(r.x, r.y);
          const turn = Math.random();
          if (r.dx !== 0 && turn < 0.4) {
            r.dy = r.y < CELL * 2 ? 1 : r.y > h - CELL * 2 ? -1 : Math.random() < 0.5 ? 1 : -1;
            r.dx = 0;
            r.left = CELL * (1 + Math.floor(Math.random() * 3));
          } else {
            r.dx = 1;
            r.dy = 0;
            r.left = CELL * (2 + Math.floor(Math.random() * 7));
          }
        }
        if (r.x > w + CELL) spawn(r);
      }
      if (segCool.length) {
        ctx.strokeStyle = 'rgba(74, 128, 124, 1)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = 0; i < segCool.length; i += 4) {
          ctx.moveTo(segCool[i], segCool[i + 1]);
          ctx.lineTo(segCool[i + 2], segCool[i + 3]);
        }
        ctx.stroke();
      }
      if (segHot.length) {
        ctx.strokeStyle = 'rgba(214, 186, 122, 1)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = 0; i < segHot.length; i += 4) {
          ctx.moveTo(segHot[i], segHot[i + 1]);
          ctx.lineTo(segHot[i + 2], segHot[i + 3]);
        }
        ctx.stroke();
      }
      if (padsCool.length) {
        ctx.fillStyle = 'rgba(95, 143, 138, 0.9)';
        for (let i = 0; i < padsCool.length; i += 2) ctx.fillRect(padsCool[i] - 1.5, padsCool[i + 1] - 1.5, 3, 3);
      }
      if (padsHot.length) {
        ctx.fillStyle = 'rgba(200, 173, 113, 0.95)';
        for (let i = 0; i < padsHot.length; i += 2) ctx.fillRect(padsHot[i] - 1.5, padsHot[i + 1] - 1.5, 3, 3);
      }
    };
    if (calm) {
      for (let i = 0; i < 240; i++) step(1 / 30);
    } else {
      let raf = 0;
      let last = performance.now();
      const tick = (now: number) => {
        step(Math.min(0.05, (now - last) / 1000));
        last = now;
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
      stopField = () => {
        cancelAnimationFrame(raf);
        window.removeEventListener('resize', size);
      };
    }
  }

  // ---------------------------------------------------------------- the run
  const MIN_MS = calm ? 0 : 1700;
  let leaving = false;
  function leave() {
    if (leaving) return;
    leaving = true;
    stopField();
    if (calm) return entered();
    boot?.classList.add('is-leaving');
    // The switch-off: the picture collapses to a line, then the line to a point.
    window.setTimeout(entered, 760);
  }
  let lastTick = performance.now();
  const loop = () => {
    // The figure runs toward what is really done, by the clock (a slow machine draws fewer
    // frames, not a slower count), and creeps a little while a step is taking its time.
    const now = performance.now();
    const dt = Math.min(0.25, (now - lastTick) / 1000);
    lastTick = now;
    const ceiling = ready ? 1 : Math.min(0.97, target + 0.07);
    const gap = Math.max(target, shown) - shown;
    shown = Math.min(ceiling, shown + gap * (1 - Math.exp(-dt * 6)) + dt * (shown < target ? 0.5 : 0.03));
    if (calm) shown = target;
    paint();
    if (elapsed) elapsed.textContent = `${((performance.now() - started) / 1000).toFixed(1)} s`;
    if (ready && !undecided && shown >= 0.999 && performance.now() - started >= MIN_MS) return leave();
    requestAnimationFrame(loop);
  };
  paint();
  requestAnimationFrame(loop);
}
