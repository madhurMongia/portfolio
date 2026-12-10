import { $, $$, reducedMotion } from './dom';
import { whenNear } from './sections-util';

/*
 * The duplicate finder, drawn as a search over 5,740 abstract points: one per
 * face in the index at the time. Positions are made up; the search is real.
 * A query ring grows until it holds the five nearest points, and they are
 * ranked by distance.
 *
 * Scroll picks the story beat; clicks and the button run searches. Rendering
 * only happens while something is changing and the field is on screen.
 */

const N = 5740;
const K = 5;

type Step = 'none' | 'past' | 'index' | 'rank' | 'try';
type Kind = 0 | 1 | 2; // in the registry, expired, rejected
const KIND_NAME = ['in the registry', 'an expired request', 'a rejected request'];

const root = $('[data-story]');
// Nothing is generated or drawn until the station is about a screen away.
if (root) whenNear(root, () => initStory(root));

function initStory(root: HTMLElement) {
  const frame = $('.field__frame', root)!;
  const canvas = $<HTMLCanvasElement>('[data-field-canvas]', root)!;
  const out = $('[data-field-out]', root)!;
  const button = $<HTMLButtonElement>('[data-field-query]', root)!;
  const steps = $$('[data-step]', root);
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // ------------------------------------------------------------- the data
  const rand = mulberry(20240611);
  const gauss = () => {
    let u = 0;
    while (!u) u = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  };
  const px = new Float32Array(N);
  const py = new Float32Array(N);
  const kind = new Uint8Array(N);
  const clusters = Array.from({ length: 22 }, () => ({
    x: 0.1 + rand() * 0.8,
    y: 0.1 + rand() * 0.8,
    s: 0.018 + rand() * 0.05,
    w: 0.4 + rand(),
  }));
  const wsum = clusters.reduce((a, c) => a + c.w, 0);
  for (let i = 0; i < N; i++) {
    let x: number;
    let y: number;
    if (rand() < 0.16) {
      x = rand();
      y = rand();
    } else {
      let r = rand() * wsum;
      let c = clusters[0];
      for (const cc of clusters) {
        r -= cc.w;
        if (r <= 0) {
          c = cc;
          break;
        }
      }
      x = c.x + gauss() * c.s;
      y = c.y + gauss() * c.s * (0.7 + rand() * 0.6);
    }
    px[i] = Math.min(0.985, Math.max(0.015, x));
    py[i] = Math.min(0.985, Math.max(0.015, y));
    const r = rand();
    kind[i] = r < 0.62 ? 0 : r < 0.86 ? 1 : 2;
  }

  // The scripted search lands on an expired request with room around it, so
  // it really is the nearest and the five ranks stay legible (precomputed from mulberry(20240611)).
  const scripted = { x: 0.236052800655365, y: 0.5729431381225586 };

  // ------------------------------------------------------------ the state
  let W = 0;
  let H = 0;
  let dpr = 1;
  let reduce = reducedMotion.matches;
  let step: Step = 'none';
  let past = 0; // 0: only today's registry is lit; 1: every face ever submitted
  let pastTarget = 0;
  let sweep = -1; // scan line position, -1 when idle
  let sweepClock = 0;
  let query: { x: number; y: number; r: number; rk: number; t: number; ranks: number[]; user: boolean } | null = null;
  let queryAlpha = 0;
  let queryTarget = 0;

  const colors = {
    now: 'rgba(237, 241, 232, 0.86)',
    past: [127, 176, 170] as const,
    brass: '#C8AD71',
    label: '#EDF1E8',
  };

  function resize() {
    const r = frame.getBoundingClientRect();
    W = Math.max(1, Math.round(r.width));
    H = Math.max(1, Math.round(r.height));
    dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    if (query) rankAt(query.x, query.y, query.user, false);
    kick();
  }

  // Brute force over 5,740 points is well under a millisecond; no index needed.
  function rankAt(x: number, y: number, user: boolean, animate = true) {
    const best: { i: number; d: number }[] = [];
    for (let i = 0; i < N; i++) {
      const d = Math.hypot((px[i] - x) * W, (py[i] - y) * H);
      if (best.length < K || d < best[best.length - 1].d) {
        best.push({ i, d });
        best.sort((a, b) => a.d - b.d);
        if (best.length > K) best.pop();
      }
    }
    const rk = best[best.length - 1].d + 6;
    query = { x, y, r: animate && !reduce ? 0 : rk, rk, t: 0, ranks: best.map((b) => b.i), user };
    queryTarget = 1;
    if (user) {
      const counts = [0, 0, 0];
      for (const i of query.ranks) counts[kind[i]]++;
      const parts = [
        counts[0] && `${counts[0]} in the registry`,
        counts[1] && `${counts[1]} expired`,
        counts[2] && `${counts[2]} rejected`,
      ].filter(Boolean);
      out.textContent = `Nearest five: ${parts.join(', ')}. The closest is ${KIND_NAME[kind[query.ranks[0]]]}.`;
    }
    kick();
  }

  function setStep(s: Step) {
    if (s === step) return;
    step = s;
    root!.dataset.beat = s;
    pastTarget = s === 'none' ? 0 : 1;
    if (s === 'index') {
      sweepClock = 0;
      sweep = reduce ? -1 : 0;
    } else sweep = -1;
    if (s === 'rank') {
      // The beat's copy describes the scripted search, so it always comes back here.
      if (query?.user) out.textContent = '';
      rankAt(scripted.x, scripted.y, false, !query || query.user);
    } else if (s === 'try') {
      if (!query || !query.user) rankAt(scripted.x, scripted.y, false);
      else queryTarget = 1;
    } else if (query && !query.user) queryTarget = 0;
    else if (query) queryTarget = s === 'none' ? 0 : 1;
    kick();
  }

  // ------------------------------------------------------------- drawing
  function draw() {
    ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx!.clearRect(0, 0, W, H);

    const r = W < 480 ? 1.05 : 1.25;
    const dim = query ? 1 - 0.45 * queryAlpha : 1;
    // Batch by colour: one path per group.
    const now = new Path2D();
    const old = new Path2D();
    const glint = new Path2D();
    const sx = sweep >= 0 ? sweep * W : -1e9;
    for (let i = 0; i < N; i++) {
      const x = px[i] * W;
      const y = py[i] * H;
      const p = Math.abs(x - sx) < 10 ? glint : kind[i] === 0 ? now : old;
      p.moveTo(x + r, y);
      p.arc(x, y, r, 0, Math.PI * 2);
    }
    ctx!.globalAlpha = dim;
    ctx!.fillStyle = colors.now;
    ctx!.fill(now);
    const [pr, pg, pb] = colors.past;
    ctx!.fillStyle = `rgba(${pr}, ${pg}, ${pb}, ${(0.12 + 0.72 * past).toFixed(3)})`;
    ctx!.fill(old);
    ctx!.globalAlpha = 1;
    ctx!.fillStyle = colors.brass;
    ctx!.fill(glint);
    if (sweep >= 0) {
      ctx!.strokeStyle = 'rgba(200, 173, 113, 0.55)';
      ctx!.beginPath();
      ctx!.moveTo(Math.round(sx) + 0.5, 0);
      ctx!.lineTo(Math.round(sx) + 0.5, H);
      ctx!.stroke();
    }

    if (query && queryAlpha > 0.01) {
      const qx = query.x * W;
      const qy = query.y * H;
      ctx!.globalAlpha = queryAlpha;
      // The search ring.
      ctx!.strokeStyle = colors.brass;
      ctx!.lineWidth = 1.25;
      ctx!.beginPath();
      ctx!.arc(qx, qy, Math.max(0.1, query.r), 0, Math.PI * 2);
      ctx!.stroke();
      // Found so far, ranked.
      ctx!.font = `500 ${W < 480 ? 12 : 13}px "IBM Plex Sans", sans-serif`;
      ctx!.textBaseline = 'middle';
      query.ranks.forEach((i, k) => {
        const x = px[i] * W;
        const y = py[i] * H;
        const d = Math.hypot(x - qx, y - qy);
        if (d > query!.r) return;
        ctx!.strokeStyle = 'rgba(200, 173, 113, 0.7)';
        ctx!.lineWidth = 1;
        ctx!.beginPath();
        ctx!.moveTo(qx, qy);
        ctx!.lineTo(x, y);
        ctx!.stroke();
        ctx!.fillStyle = colors.brass;
        ctx!.beginPath();
        ctx!.arc(x, y, 3.2, 0, Math.PI * 2);
        ctx!.fill();
      });
      // Labels after lines so nothing crosses them; nudge outward on collision.
      const placed: [number, number, number, number][] = [];
      query.ranks.forEach((i, k) => {
        const x = px[i] * W;
        const y = py[i] * H;
        if (Math.hypot(x - qx, y - qy) > query!.r) return;
        // Labels sit outward from the query, along the line to their point.
        const dx = x - qx;
        const dy = y - qy;
        const len = Math.hypot(dx, dy) || 1;
        const ux = len < 2 ? (k % 2 ? 1 : -1) : dx / len;
        const uy = len < 2 ? -0.6 : dy / len;
        const right = ux < 0;
        const label = k === 0 ? `1, ${kind[i] === 0 ? 'registered' : kind[i] === 1 ? 'expired' : 'rejected'}` : String(k + 1);
        ctx!.textAlign = right ? 'right' : 'left';
        let out = Math.max(query!.r, len) + 11;
        const tw = ctx!.measureText(label).width + 6;
        let lx = 0;
        let ly = 0;
        let bx = 0;
        for (let tries = 0; tries < 6; tries++) {
          lx = qx + ux * out;
          ly = qy + uy * out + 1;
          bx = right ? lx - tw + 3 : lx - 3;
          const hit = placed.some(([x0, y0, x1, y1]) => bx < x1 && bx + tw > x0 && ly - 8 < y1 && ly + 8 > y0);
          if (!hit) break;
          out += 13;
        }
        placed.push([bx, ly - 8, bx + tw, ly + 8]);
        ctx!.fillStyle = 'rgba(16, 43, 44, 0.85)';
        ctx!.fillRect(bx, ly - 8, tw, 16);
        ctx!.fillStyle = k === 0 ? colors.brass : colors.label;
        ctx!.fillText(label, lx, ly);
      });
      // The query itself: a crosshair, not a face.
      ctx!.strokeStyle = colors.label;
      ctx!.lineWidth = 1.25;
      ctx!.beginPath();
      ctx!.moveTo(qx - 6, qy);
      ctx!.lineTo(qx + 6, qy);
      ctx!.moveTo(qx, qy - 6);
      ctx!.lineTo(qx, qy + 6);
      ctx!.stroke();
      ctx!.globalAlpha = 1;
    }
  }

  // ------------------------------------------------------------ the loop
  let raf = 0;
  let last = 0;
  let inView = false;
  const approach = (v: number, t: number, dt: number, rate: number) => (reduce ? t : v + (t - v) * (1 - Math.exp(-dt * rate)));

  function tick(now: number) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    past = approach(past, pastTarget, dt, 5);
    queryAlpha = approach(queryAlpha, queryTarget, dt, 9);
    if (query && query.r < query.rk) query.r = reduce ? query.rk : Math.min(query.rk, query.r + dt * Math.max(60, query.rk * 1.4));
    if (step === 'index' && !reduce) {
      // A sweep every few seconds: the schedule, made visible.
      sweepClock += dt;
      const period = 4.2;
      const ph = (sweepClock % period) / 2.8;
      sweep = ph <= 1 ? ph : -1;
    }
    draw();
    const settled =
      Math.abs(past - pastTarget) < 0.002 &&
      Math.abs(queryAlpha - queryTarget) < 0.002 &&
      (!query || query.r >= query.rk) &&
      !(step === 'index' && !reduce);
    if (settled) {
      past = pastTarget;
      queryAlpha = queryTarget;
      if (queryTarget === 0 && query && !query.user) query = null;
      draw();
      raf = 0;
      return;
    }
    raf = inView && !document.hidden ? requestAnimationFrame(tick) : 0;
  }

  function kick() {
    if (raf || !inView || document.hidden) {
      if (!inView) draw();
      return;
    }
    last = performance.now();
    raf = requestAnimationFrame(tick);
  }

  new IntersectionObserver(([e]) => {
    inView = e.isIntersecting;
    if (inView) kick();
    else if (raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  }).observe(frame);
  document.addEventListener('visibilitychange', kick);
  reducedMotion.addEventListener('change', () => {
    reduce = reducedMotion.matches;
    kick();
  });

  // ------------------------------------------------------------- scroll
  // The active beat is the last one whose top has passed a reading line. Observers
  // report crossings; each callback then reads the beats' tops once, so a jump scroll
  // that skips the line entirely still settles on the right beat. On phones the field
  // sits stuck above the text, so the line is lower.
  const narrow = window.matchMedia('(max-width: 959px)');
  let lineIO: IntersectionObserver | null = null;
  function watchLine() {
    lineIO?.disconnect();
    const keep = narrow.matches ? 22 : 45;
    lineIO = new IntersectionObserver(
      () => {
        const line = window.innerHeight * (1 - keep / 100);
        const box = root!.getBoundingClientRect();
        let s: Step = 'none';
        if (box.bottom > 0 && box.top < window.innerHeight)
          for (const el of steps) if (el.getBoundingClientRect().top < line) s = el.dataset.step as Step;
        for (const el of steps) el.classList.toggle('is-on', el.dataset.step === s);
        setStep(s);
      },
      { rootMargin: `0px 0px -${keep}% 0px` },
    );
    for (const el of steps) lineIO.observe(el);
    lineIO.observe(root!);
  }
  watchLine();
  narrow.addEventListener('change', watchLine);

  // ---------------------------------------------------------- searching
  // A click is a tap without movement, so a scroll that starts on the field never searches.
  canvas.addEventListener('click', (e) => {
    const r = canvas.getBoundingClientRect();
    rankAt((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, true);
    queryTarget = 1;
  });
  canvas.style.cursor = 'crosshair';
  button.addEventListener('click', () => {
    // Somewhere with neighbours: next to a random point.
    const i = Math.floor(rand() * N);
    rankAt(Math.min(0.97, Math.max(0.03, px[i] + (rand() - 0.5) * 0.04)), Math.min(0.97, Math.max(0.03, py[i] + (rand() - 0.5) * 0.04)), true);
  });

  new ResizeObserver(resize).observe(frame);
}

function mulberry(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
