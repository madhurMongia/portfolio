import { $, $$, reducedMotion } from './dom';
import { whenNear } from './sections-util';

/*
 * Proof of Humanity, on two chains.
 *
 * The board is HTML (so its labels stay real text at every width). One SVG
 * underneath carries the wires, measured from the laid-out nodes; one SVG on
 * top carries the identities and signal pulses. Identities are illustrative:
 * a dial with one mark, never a face.
 *
 * Positions are not tweened. Each identity has a target slot derived from its
 * lane and queue position, and eases toward it every frame, so any interruption
 * (resize, a new arrival, a tab switch) simply retargets.
 */

type Part = 'app' | 'indexing' | 'contracts' | 'bots';
type Chain = 0 | 1;
const SVGNS = 'http://www.w3.org/2000/svg';
const LANES = 4; // submitted, vouched, challenge, registered
const REGISTERED = 3;

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Token {
  id: number;
  chain: Chain;
  lane: number;
  at: number; // when it entered its lane (sim seconds)
  due: number; // when it leaves (lanes 0-1), or is rejected (lane 2)
  mirror: boolean;
  doomed: boolean;
  state: 'live' | 'rejected' | 'leaving' | 'crossing';
  x: number;
  y: number;
  route?: { pts: [number, number][]; t: number; dur: number };
  el: SVGGElement;
  born: number;
}

interface Pulse {
  pts: Float32Array; // x, y pairs sampled along the wire
  t: number;
  dur: number;
  el: SVGCircleElement;
  done?: () => void;
  reverse: boolean;
}

const root = $('[data-registry]');
if (root) initRegistry(root);

function initRegistry(root: HTMLElement) {
  const board = $('[data-board]', root)!;
  // The board, the PR ledger and the keeper's ruler are built only when the
  // station is about a screen away; until then the tabs work on their own.
  let sys: ReturnType<typeof createSystem> | null = null;
  let down = false;

  // ---------------------------------------------------------------- tabs
  const tabs = $$<HTMLButtonElement>('[role="tab"]', $('[data-seg]', root)!);
  const indicator = $('[data-seg-ind]', root);
  let current: Part = 'app';

  // The index mark slides along the ruler to the selected label.
  function moveIndicator(btn: HTMLButtonElement) {
    if (!indicator) return;
    indicator.style.setProperty('--x', `${btn.offsetLeft}px`);
    indicator.style.setProperty('--w', `${btn.offsetWidth}px`);
  }

  function select(btn: HTMLButtonElement, focus = false) {
    const part = btn.dataset.part as Part;
    for (const t of tabs) {
      const on = t === btn;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      const panel = $(`#${t.getAttribute('aria-controls')}`, root)!;
      panel.hidden = !on;
      panel.classList.toggle('is-entering', on && part !== current);
    }
    moveIndicator(btn);
    if (part !== current) {
      current = part;
      onPanelShown(part);
    }
    sys?.setPart(part);
    if (focus) btn.focus();
  }

  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t));
    t.addEventListener('keydown', (e) => {
      let j = -1;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') j = (i + 1) % tabs.length;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') j = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') j = 0;
      else if (e.key === 'End') j = tabs.length - 1;
      if (j >= 0) {
        e.preventDefault();
        select(tabs[j], true);
      }
    });
  });

  // Clicking a band on the board selects its layer.
  board.addEventListener('click', (e) => {
    const band = (e.target as Element).closest<HTMLElement>('[data-band]');
    const t = band && tabs.find((x) => x.dataset.part === band.dataset.band);
    if (t) select(t);
  });

  new ResizeObserver(() => {
    const on = tabs.find((t) => t.getAttribute('aria-selected') === 'true');
    if (on) moveIndicator(on);
  }).observe($('[data-seg]', root)!);

  function onPanelShown(part: Part) {
    const panel = $(`[data-panel="${part}"]`, root)!;
    // Choosing a layer replays its figure: the PR ledger fills, the 24-hour ruler sweeps.
    for (const fig of $$('[data-replay]', panel)) {
      fig.classList.remove('is-run');
      requestAnimationFrame(() => fig.classList.add('is-run'));
    }
  }

  // Indexing: take Gnosis's subgraph down and watch the fallback carry its half.
  const fail = $<HTMLButtonElement>('[data-fail]', root);
  const failStatus = $('[data-fail-status]', root);
  fail?.addEventListener('click', () => {
    // The label says what the key will do; data-on keeps the key latched down meanwhile.
    down = fail.dataset.on !== 'true';
    fail.dataset.on = String(down);
    fail.textContent = down ? 'Bring the Gnosis subgraph back' : 'Take the Gnosis subgraph down';
    if (failStatus)
      failStatus.textContent = down
        ? 'Gnosis subgraph unreachable. Its queries fall back to a public RPC; Ethereum is untouched.'
        : 'Both chains are served by their own subgraphs.';
    board.classList.toggle('is-down', down);
    sys?.setDown(down);
  });

  // Controls under the board.
  for (const b of $$<HTMLButtonElement>('[data-submit]', root)) {
    b.addEventListener('click', () => sys?.submit(b.dataset.submit === 'gno' ? 1 : 0));
  }
  const pause = $<HTMLButtonElement>('[data-sys-pause]', root);
  pause?.addEventListener('click', () => {
    const paused = pause.dataset.on !== 'true';
    pause.dataset.on = String(paused);
    pause.textContent = paused ? 'Resume' : 'Pause';
    sys?.setPaused(paused);
  });

  select(tabs[0]);

  whenNear(root, () => {
    buildPrs($('[data-prs]', root));
    buildKeeperRuler($('[data-keeper]', root));
    // The simulation's first layout read and seed wait for an idle moment.
    const start = () => {
      sys = createSystem(root, board);
      sys.setPart(current);
      sys.setDown(down);
      if (pause?.dataset.on === 'true') sys.setPaused(true);
    };
    if ('requestIdleCallback' in window) requestIdleCallback(start, { timeout: 400 });
    else setTimeout(start, 0);
  });
}

// ------------------------------------------------------------------ panels

/** 247 merged web-app PRs since December 2024; 240 of them mine. */
function buildPrs(host: HTMLElement | null) {
  if (!host) return;
  const cols = 51;
  const pitch = 9;
  const size = 7;
  const total = 247;
  const mine = 240;
  const rows = Math.ceil(total / cols);
  const svg = el('svg', { viewBox: `0 0 ${cols * pitch - 2} ${rows * pitch - 2}`, class: 'prs__svg', 'aria-hidden': 'true' });
  for (let i = 0; i < total; i++) {
    const x = (i % cols) * pitch;
    const y = Math.floor(i / cols) * pitch;
    const r = el('rect', { x: x + 0.5, y: y + 0.5, width: size - 1, height: size - 1, rx: 1, class: i < mine ? 'prs__mine' : 'prs__other' });
    (r as SVGElement).style.setProperty('--i', String(i));
    svg.append(r);
  }
  host.append(svg);
}

/** Twenty-four hours, to scale: a run every 12 h versus a run every 5 min. */
function buildKeeperRuler(host: HTMLElement | null) {
  if (!host) return;
  const W = 480;
  const H = 18;
  const mk = (cls: string) => el('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', class: `ruler__svg ${cls}`, 'aria-hidden': 'true' });

  const before = mk('ruler__before');
  for (const h of [0, 12]) {
    const x = (h / 24) * W;
    // One transaction per action, four actions.
    for (let k = 0; k < 4; k++) before.append(el('rect', { x: x + 0.5, y: H - 4 - k * 4.5, width: 3, height: 3.5 }));
  }
  const after = mk('ruler__after');
  for (let m = 0; m < 24 * 60; m += 5) {
    const x = (m / (24 * 60)) * W;
    after.append(el('rect', { x: x + 0.15, y: 1, width: 0.9, height: H - 2 }));
  }
  $('[data-ruler="before"]', host)?.append(before);
  $('[data-ruler="after"]', host)?.append(after);
}

// ------------------------------------------------------------------ system

function createSystem(root: HTMLElement, board: HTMLElement) {
  const wires = $<SVGSVGElement>('[data-wires]', board)!;
  const layer = $<SVGSVGElement>('[data-tokens]', board)!;
  const q = <T extends Element = HTMLElement>(s: string) => $<T>(s, board)!;

  const nodes = {
    app: q('[data-n="app"]'),
    loaders: $$('[data-loader]', board),
    sub: [q('[data-n="sub0"]'), q('[data-n="sub1"]')],
    rpc: q('[data-n="rpc"]'),
    reg: [q('[data-n="reg0"]'), q('[data-n="reg1"]')],
    keeper: q('[data-n="keeper"]'),
    lanes: [$$('[data-lane]', q('[data-n="reg0"]')), $$('[data-lane]', q('[data-n="reg1"]'))],
    bridge: q('[data-n="bridge"]'),
    status1: q('[data-status="1"]'),
  };

  // Wire paths, created once and re-measured on resize.
  const mkPath = (cls: string, band: Part) => {
    const p = el('path', { class: `w ${cls}`, 'data-wband': band }) as SVGPathElement;
    wires.append(p);
    return p;
  };
  const W = {
    write: [mkPath('w--write', 'app'), mkPath('w--write', 'app')],
    up: nodes.loaders.map(() => mkPath('w--up', 'indexing')),
    fan: [nodes.loaders.map(() => mkPath('w--fan', 'indexing')), nodes.loaders.map(() => mkPath('w--fan w--fan1', 'indexing'))],
    index: [mkPath('w--index', 'indexing'), mkPath('w--index w--index1', 'indexing')],
    rpcIn: mkPath('w--rpc', 'indexing'),
    rpcFan: nodes.loaders.map(() => mkPath('w--rpc', 'indexing')),
    keep: [mkPath('w--keep', 'bots'), mkPath('w--keep', 'bots')],
    bridge: mkPath('w--bridge', 'contracts'),
  };

  let base: DOMRect = board.getBoundingClientRect();
  const box = (n: Element): Box => {
    const r = n.getBoundingClientRect();
    return { x: r.left - base.left, y: r.top - base.top, w: r.width, h: r.height };
  };
  let L = measure();

  function measure() {
    base = board.getBoundingClientRect();
    const app = box(nodes.app);
    const loaders = nodes.loaders.map(box);
    const sub = nodes.sub.map(box);
    const rpc = box(nodes.rpc);
    const reg = nodes.reg.map(box);
    const keeper = box(nodes.keeper);
    const lanes = nodes.lanes.map((ls) => ls.map(box));
    const bridge = box(nodes.bridge);
    return { w: base.width, h: base.height, app, loaders, sub, rpc, reg, keeper, lanes, bridge };
  }

  // Wires are routed like a schematic: vertical drops, one shared read bus, right angles.
  const bridgeY = () => L.bridge.y - 5;

  function drawWires() {
    wires.setAttribute('viewBox', `0 0 ${L.w} ${L.h}`);
    layer.setAttribute('viewBox', `0 0 ${L.w} ${L.h}`);
    const { app, loaders, sub, rpc, reg, keeper } = L;
    const appB = app.y + app.h;
    // Writes go straight from the app to each chain's registry, down the outer edges.
    const busX = [reg[0].x + 4, reg[1].x + reg[1].w - 4];
    W.write.forEach((p, c) => p.setAttribute('d', `M${busX[c]} ${appB} V${reg[c].y}`));
    // Loaders hang off the app and read through one bus to each subgraph, or the public RPC.
    const lb = Math.max(...loaders.map((b) => b.y + b.h));
    const busY = Math.round((lb + Math.min(sub[0].y, sub[1].y)) / 2) + 0.5;
    const subX = sub.map((s) => s.x + s.w / 2);
    const rpcX = rpc.x + rpc.w / 2;
    loaders.forEach((b, i) => {
      const cx = Math.round(b.x + b.w / 2) + 0.5;
      W.up[i].setAttribute('d', `M${cx} ${b.y} V${appB}`);
      for (const c of [0, 1] as Chain[]) W.fan[c][i].setAttribute('d', `M${cx} ${b.y + b.h} V${busY} H${subX[c]} V${sub[c].y}`);
      W.rpcFan[i].setAttribute('d', `M${cx} ${b.y + b.h} V${busY} H${rpcX} V${rpc.y}`);
    });
    // Each subgraph indexes its own registry, from the inner end of its bar.
    const idxX = [sub[0].x + sub[0].w * 0.72, sub[1].x + sub[1].w * 0.28];
    sub.forEach((s, c) => W.index[c].setAttribute('d', `M${idxX[c]} ${reg[c].y} V${s.y}`));
    // The fallback reads Gnosis directly: up the inside edge, into the RPC's end.
    const rpcInX = reg[1].x + 14;
    const rpcY = rpc.y + 0.5;
    W.rpcIn.setAttribute('d', `M${rpcInX} ${reg[1].y} V${rpcY} H${rpc.x + rpc.w}`);
    // Keeper calls into both registries.
    W.keep.forEach((p, c) => {
      const x = reg[c].x + reg[c].w / 2;
      p.setAttribute('d', `M${x} ${keeper.y} V${reg[c].y + reg[c].h}`);
    });
    const by = bridgeY();
    W.bridge.setAttribute('d', `M${reg[0].x + 20} ${by} H${reg[1].x + reg[1].w - 20}`);
  }

  // ------------------------------------------------------------ the model

  let simT = 0;
  let nextId = 1;
  let spawnAt = 1.2;
  let keeperAt = 3.5;
  let down = false;
  let paused = false;
  let reduce = reducedMotion.matches;
  const tokens: Token[] = [];
  const pulses: Pulse[] = [];
  const rand = mulberry(7);
  const between = (a: number, b: number) => a + rand() * (b - a);

  const STEP = () => (L.w < 520 ? 12 : 14);
  const capOf = (c: Chain, lane: number) => {
    const b = L.lanes[c][lane];
    const fit = Math.floor((b.w - 18) / STEP());
    return Math.max(3, Math.min(fit, lane === REGISTERED ? 11 : 8));
  };

  function makeGlyph(t: Pick<Token, 'id' | 'mirror'>) {
    const g = el('g', { class: 'tk' }) as SVGGElement;
    const a = ((t.id * 137.508) % 360) * (Math.PI / 180);
    g.append(el('circle', { r: 4.5, class: 'tk__body' }));
    g.append(el('line', { x1: 0, y1: 0, x2: (Math.cos(a) * 3).toFixed(2), y2: (Math.sin(a) * 3).toFixed(2), class: 'tk__mark' }));
    if (t.mirror) g.classList.add('tk--mirror');
    layer.append(g);
    return g;
  }

  function add(chain: Chain, lane: number, opts: Partial<Token> = {}) {
    const t: Token = {
      id: opts.id ?? nextId++,
      chain,
      lane,
      at: simT,
      due: simT + between(1.8, 3.4),
      mirror: false,
      doomed: false,
      state: 'live',
      x: 0,
      y: 0,
      born: simT,
      el: null as unknown as SVGGElement,
      ...opts,
    };
    t.el = makeGlyph(t);
    const [x, y] = slotOf(t, true);
    t.x = x;
    t.y = y;
    paint(t);
    tokens.push(t);
    return t;
  }

  function laneList(c: Chain, lane: number) {
    const list = tokens.filter((t) => t.chain === c && t.lane === lane && t.state !== 'crossing');
    // Queues: oldest at the spine. Registered: newest at the spine, pushing older ones out.
    return lane === REGISTERED ? list.sort((a, b) => b.at - a.at || b.id - a.id) : list.sort((a, b) => a.at - b.at || a.id - b.id);
  }

  function slotOf(t: Token, fresh = false): [number, number] {
    const b = L.lanes[t.chain][t.lane];
    const list = laneList(t.chain, t.lane);
    let k = list.indexOf(t);
    if (k < 0) k = fresh ? list.length : 0;
    const y = b.y + b.h / 2;
    const inner = 10;
    const x = t.chain === 0 ? b.x + b.w - inner - k * STEP() : b.x + inner + k * STEP();
    return [x, y];
  }

  function paint(t: Token) {
    const g = t.el;
    g.classList.toggle('tk--reg', t.lane === REGISTERED);
    g.classList.toggle('tk--wait', t.lane === 2 && t.state === 'live');
    g.classList.toggle('tk--rejected', t.state === 'rejected');
    g.classList.toggle('tk--leaving', t.state === 'leaving');
    g.classList.toggle('tk--crossing', t.state === 'crossing');
  }

  function remove(t: Token, after = 0.45) {
    t.state = 'leaving';
    paint(t);
    t.due = simT + after;
  }

  function submit(chain: Chain) {
    if (laneList(chain, 0).length >= capOf(chain, 0)) {
      // The queue is full; flash the write path so the press still reads.
      flash(W.write[chain]);
      return;
    }
    const id = nextId++;
    send(W.write[chain], 0.55, () => add(chain, 0, { id }));
  }

  function fireKeeper() {
    nodes.keeper.classList.add('is-firing');
    schedule(0.5, () => nodes.keeper.classList.remove('is-firing'));
    for (const c of [0, 1] as Chain[]) {
      const ready = laneList(c, 2).filter((t) => t.state === 'live' && !t.doomed).slice(0, 40);
      if (!ready.length) continue;
      send(W.keep[c], 0.45, () => {
        for (const t of ready) {
          if (t.state !== 'live' || t.lane !== 2) continue;
          t.lane = REGISTERED;
          t.at = simT;
          paint(t);
          const g = t.el;
          g.classList.add('tk--new');
          schedule(0.9, () => g.classList.remove('tk--new'));
        }
        // Each registration propagates over the bridge, and gets indexed.
        ready.forEach((t, k) => schedule(0.35 + k * 0.12, () => cross(t)));
        schedule(0.25, () => index(c));
      });
    }
  }

  /** A registration is read back: registry, subgraph (or the public RPC), one loader, the app. */
  function index(c: Chain) {
    const i = c === 0 ? 2 : nodes.loaders.length - 3;
    const up = () => send(W.up[i], 0.22);
    if (c === 1 && down) {
      flash(W.index[1], 'is-refused');
      send(W.rpcIn, 0.4, () => send(W.rpcFan[i], 0.4, () => send(W.up[i], 0.22, () => blink(nodes.status1)), true));
    } else send(W.index[c], 0.32, () => send(W.fan[c][i], 0.42, up, true));
  }

  function cross(src: Token) {
    if (src.state !== 'live' || src.lane !== REGISTERED) return;
    const to = (1 - src.chain) as Chain;
    const m = add(to, REGISTERED, { id: src.id, mirror: true, at: simT });
    m.state = 'crossing';
    const by = bridgeY();
    m.x = src.x;
    m.y = src.y;
    const [dx, dy] = slotOfCrossing(m);
    m.route = { pts: [[src.x, src.y], [src.x, by], [dx, by], [dx, dy]], t: 0, dur: 1.1 };
    paint(m);
  }

  function slotOfCrossing(m: Token): [number, number] {
    m.state = 'live';
    const s = slotOf(m);
    m.state = 'crossing';
    return s;
  }

  // Wire geometry, sampled once per layout: drawing a pulse never queries the path.
  let samples = new WeakMap<SVGPathElement, Float32Array>();
  function sample(path: SVGPathElement) {
    let pts = samples.get(path);
    if (pts) return pts;
    const len = path.getTotalLength();
    const n = Math.max(2, Math.ceil(len / 4));
    pts = new Float32Array((n + 1) * 2);
    for (let i = 0; i <= n; i++) {
      const q = path.getPointAtLength((i / n) * len);
      pts[i * 2] = q.x;
      pts[i * 2 + 1] = q.y;
    }
    samples.set(path, pts);
    return pts;
  }

  // Deferred actions on the sim clock, so pausing freezes them too.
  const timers: { at: number; fn: () => void }[] = [];
  const schedule = (dt: number, fn: () => void) => timers.push({ at: simT + dt, fn });

  function send(path: SVGPathElement, dur: number, done?: () => void, reverse = false) {
    if (reduce) {
      flash(path);
      if (done) schedule(dur * 0.6, done);
      return;
    }
    const c = el('circle', { r: 2.5, class: 'pulse' }) as SVGCircleElement;
    layer.append(c);
    pulses.push({ pts: sample(path), t: 0, dur, el: c, done, reverse });
  }

  // Lit on a transition and released on the sim clock: no forced reflow.
  function flash(path: Element, cls = 'is-flash') {
    path.classList.add(cls);
    schedule(0.7, () => path.classList.remove(cls));
  }

  function blink(n: HTMLElement) {
    n.classList.add('is-blink');
    schedule(0.5, () => n.classList.remove('is-blink'));
  }

  function step(dt: number) {
    simT += dt;

    for (let i = timers.length - 1; i >= 0; i--) {
      if (timers[i].at <= simT) {
        const { fn } = timers[i];
        timers.splice(i, 1);
        fn();
      }
    }

    if (simT >= spawnAt) {
      spawnAt = simT + between(1.3, 2.4);
      submit(rand() < 0.55 ? 0 : 1);
    }
    if (simT >= keeperAt) {
      keeperAt = simT + 4.5;
      fireKeeper();
    }

    for (const t of [...tokens]) {
      if (t.state === 'leaving') {
        if (simT >= t.due) {
          t.el.remove();
          tokens.splice(tokens.indexOf(t), 1);
        }
        continue;
      }
      if (t.state === 'rejected') {
        if (simT >= t.due) remove(t, 0.5);
        continue;
      }
      if (t.state !== 'live') continue;
      if (t.lane < 2 && simT >= t.due && laneList(t.chain, t.lane + 1).length < capOf(t.chain, t.lane + 1)) {
        t.lane += 1;
        t.at = simT;
        t.due = simT + between(1.8, 3.4);
        // Some requests get challenged and rejected inside the window.
        if (t.lane === 2 && rand() < 0.14) {
          t.doomed = true;
          t.due = simT + between(0.9, 2.2);
        }
        paint(t);
      } else if (t.lane === 2 && t.doomed && simT >= t.due) {
        t.state = 'rejected';
        t.due = simT + 1.1;
        paint(t);
      }
    }

    // Registered lanes keep the newest that fit; older ones leave quietly.
    for (const c of [0, 1] as Chain[]) {
      const list = laneList(c, REGISTERED).filter((t) => t.state === 'live');
      const cap = capOf(c, REGISTERED);
      list.slice(cap).forEach((t) => remove(t, 0.4));
    }
  }

  function draw(dt: number) {
    const k = reduce ? 1 : 1 - Math.exp(-dt * 9);
    W.bridge.classList.toggle('is-live', tokens.some((t) => t.state === 'crossing'));
    for (const t of tokens) {
      if (t.state === 'crossing' && t.route) {
        const r = t.route;
        r.t = reduce ? 1 : Math.min(1, r.t + dt / r.dur);
        // Re-aim the last leg in case the destination queue shifted.
        const [dx, dy] = slotOfCrossing(t);
        r.pts[2][0] = dx;
        r.pts[3] = [dx, dy];
        [t.x, t.y] = along(r.pts, easeInOut(r.t));
        if (r.t >= 1) {
          t.state = 'live';
          t.route = undefined;
          paint(t);
        }
      } else if (t.state === 'leaving') {
        // Drift a little outward as it fades.
        t.x += (t.chain === 0 ? -1 : 1) * dt * (reduce ? 0 : 20);
      } else {
        const [x, y] = slotOf(t);
        t.x += (x - t.x) * k;
        t.y += (y - t.y) * k;
      }
      t.el.setAttribute('transform', `translate(${t.x.toFixed(2)} ${t.y.toFixed(2)})`);
    }

    for (let i = pulses.length - 1; i >= 0; i--) {
      const p = pulses[i];
      p.t = Math.min(1, p.t + dt / p.dur);
      const e = p.reverse ? 1 - p.t : p.t;
      const n = p.pts.length / 2 - 1;
      const f = e * n;
      const i0 = Math.min(n - 1, Math.floor(f));
      const u = f - i0;
      const x = p.pts[i0 * 2] + (p.pts[i0 * 2 + 2] - p.pts[i0 * 2]) * u;
      const y = p.pts[i0 * 2 + 1] + (p.pts[i0 * 2 + 3] - p.pts[i0 * 2 + 1]) * u;
      p.el.setAttribute('cx', x.toFixed(2));
      p.el.setAttribute('cy', y.toFixed(2));
      if (p.t >= 1) {
        p.el.remove();
        pulses.splice(i, 1);
        p.done?.();
      }
    }
  }

  // Seed a believable mid-flight state so the board is never empty.
  function seed() {
    const plan: [Chain, number, number][] = [
      [0, 0, 2], [1, 0, 1], [0, 1, 2], [1, 1, 2], [0, 2, 3], [1, 2, 2], [0, 3, 6], [1, 3, 5],
    ];
    for (const [c, lane, n] of plan) {
      for (let i = 0; i < n; i++) {
        const t = add(c, lane);
        t.at = -10 + i;
        t.due = simT + between(0.4, 3);
        if (lane === REGISTERED && i % 2 === 1) {
          t.mirror = true;
          t.el.classList.add('tk--mirror');
        }
        paint(t);
      }
    }
    for (const t of tokens) [t.x, t.y] = slotOf(t);
  }

  // ------------------------------------------------------------ the loop

  let raf = 0;
  let last = 0;
  let inView = false;
  const frame = (now: number) => {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    step(dt);
    draw(dt);
    raf = requestAnimationFrame(frame);
  };
  function sync() {
    const run = inView && !paused && !document.hidden;
    if (run && !raf) {
      last = performance.now();
      raf = requestAnimationFrame(frame);
    } else if (!run && raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
  }
  new IntersectionObserver(([e]) => {
    inView = e.isIntersecting;
    sync();
  }).observe(board);
  document.addEventListener('visibilitychange', sync);
  reducedMotion.addEventListener('change', () => (reduce = reducedMotion.matches));

  let resizeRaf = 0;
  new ResizeObserver(() => {
    cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      L = measure();
      drawWires();
      samples = new WeakMap();
      // Snap everything to its new slot; nothing animates across a resize.
      for (const t of tokens) {
        if (t.state === 'crossing') continue;
        [t.x, t.y] = slotOf(t);
      }
      draw(0);
    });
  }).observe(board);

  L = measure();
  drawWires();
  seed();
  draw(0);

  return {
    setPart(part: Part) {
      board.dataset.active = part;
      root.dataset.active = part;
    },
    setDown(v: boolean) {
      down = v;
      board.classList.toggle('is-down', v);
    },
    setPaused(v: boolean) {
      paused = v;
      board.classList.toggle('is-paused', v);
      sync();
    },
    submit(c: Chain) {
      submit(c);
      // Make a press visible even when the loop is paused offscreen or by the visitor.
      if (paused || !inView) {
        step(0.6);
        draw(0.6);
      }
    },
  };
}

// ------------------------------------------------------------------ utils

function el(tag: string, attrs: Record<string, string | number>) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  return n as SVGElement;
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

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

function along(pts: [number, number][], t: number): [number, number] {
  const segs: number[] = [];
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    segs.push(d);
    total += d;
  }
  let target = t * total;
  for (let i = 0; i < segs.length; i++) {
    if (target <= segs[i] || i === segs.length - 1) {
      const f = segs[i] ? Math.min(1, target / segs[i]) : 1;
      return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f];
    }
    target -= segs[i];
  }
  return pts[pts.length - 1];
}
