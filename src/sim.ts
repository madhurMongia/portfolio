/**
 * A tiny, deterministic model of a queue-backed service with a circuit
 * breaker in front of a downstream dependency.
 *
 *   producers ──▶ queue ──▶ workers ──▶ downstream
 *                              ▲
 *                        circuit breaker
 *
 * Events arrive at `arrivalRate`/s. Workers take one at a time and call the
 * downstream. If the downstream is down, the call fails after `timeoutMs`,
 * the event goes back to the head of the queue (nothing is lost), and the
 * breaker counts the failure. After `tripAfter` consecutive failures the
 * breaker opens: workers stop calling and events wait safely in the queue.
 * After `cooldownMs` it goes half-open and lets one probe through. A
 * successful probe closes it and the backlog drains. The queue is a durable
 * outbox, so no accepted event is ever dropped or completed twice. A failed
 * event is put back in id order, so the outbox always stays oldest-first.
 *
 * For drawing, `visual()` exposes the outbox order and each worker's call,
 * and `eventsSince()` returns a bounded log of what happened (arrivals,
 * dispatches, probes, deliveries, retries and breaker changes). Both are read
 * only views of the model's own state: the console draws what the model did.
 *
 * Everything is driven by `step(dtMs)` and there are no timers in here. The
 * UI owns exactly one rAF loop and calls step(). reset() replaces state in
 * place, so there is no window where a stale timer can stop a fresh run.
 */

export type BreakerState = 'closed' | 'open' | 'half-open';

export interface SimConfig {
  arrivalRate: number; // events per second
  workers: number;
  serviceMs: number; // mean downstream latency per event when healthy
  jitter: number; // 0..1, fraction of serviceMs
  timeoutMs: number; // how long a call to a dead downstream takes to fail
  tripAfter: number; // consecutive failures that open the breaker
  cooldownMs: number; // open → half-open
  seed: number;
}

export interface SimEvent {
  id: number;
  enqueuedAt: number; // sim clock ms
  attempts: number;
}

interface Worker {
  job: SimEvent | null;
  remainingMs: number;
  durationMs: number;
  probe: boolean;
}

export type SimEventKind = 'arrive' | 'dispatch' | 'probe' | 'deliver' | 'retry' | 'open' | 'half-open' | 'close';

/** One thing that happened in the model, for drawing and the trace. */
export interface SimVisualEvent {
  /** Monotonic across resets, so a reader can ask for everything after it. */
  seq: number;
  kind: SimEventKind;
  /** Event id, or -1 for breaker changes. */
  id: number;
  /** Sim clock, ms. */
  t: number;
  /** Worker index for dispatch/probe/deliver/retry, otherwise -1. */
  worker: number;
}

/** A worker's call in progress, for drawing. */
export interface SimCall {
  worker: number;
  id: number;
  attempts: number;
  probe: boolean;
  elapsedMs: number;
  durationMs: number;
}

export interface SimVisual {
  /** The outbox, head first. A read-only view of the live queue: don't keep it across steps. */
  queue: readonly Readonly<SimEvent>[];
  calls: SimCall[];
}

export interface SimSnapshot {
  clock: number;
  downstreamUp: boolean;
  breaker: BreakerState;
  /** Every accepted event. Invariant: received = processed + queued + inFlight. */
  received: number;
  queued: number;
  inFlight: number;
  processed: number;
  retried: number;
  /** Time until the next half-open probe while the breaker is open, ms. */
  probeCountdown: number;
  /** Median end-to-end latency (queue wait + service) over recent events, ms. */
  p50: number;
  /** 95th percentile of the same window, ms. */
  p95: number;
  /** Events completed per second over the recent window. */
  throughput: number;
  /** Per-worker state, for drawing. */
  workers: ('idle' | 'busy' | 'probe')[];
}

export const DEFAULT_CONFIG: SimConfig = {
  arrivalRate: 8,
  workers: 4,
  serviceMs: 120,
  jitter: 0.35,
  timeoutMs: 400,
  tripAfter: 3,
  cooldownMs: 1600,
  seed: 1218,
};

const LATENCY_WINDOW = 64;
const THROUGHPUT_WINDOW_MS = 2000;
/** How many visual events are kept. Readers that fall further behind skip ahead. */
export const EVENT_LOG_SIZE = 512;

/** mulberry32: small, fast, reproducible. */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function percentile(sorted: number[], p: number) {
  if (sorted.length === 0) return 0;
  const i = Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))));
  return sorted[i];
}

export class Simulation {
  readonly config: SimConfig;
  private rand!: () => number;
  private clock = 0;
  private nextId = 0;
  private arrivalDebt = 0;
  private queue: SimEvent[] = [];
  private workers: Worker[] = [];
  private latencies: number[] = [];
  private completions: number[] = [];
  private processed = 0;
  private retried = 0;
  private received = 0;
  private done = new Set<number>();
  /** Set if an event is ever completed twice. Tests assert it stays 0. */
  duplicates = 0;
  private downstreamUp = true;
  private breaker: BreakerState = 'closed';
  private failures = 0;
  private openedAt = 0;
  /** Bumped on every reset; lets callers detect that state was replaced. */
  generation = 0;
  private log: SimVisualEvent[] = [];
  private seq = 0;

  constructor(config: Partial<SimConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.reset();
  }

  get isDownstreamUp() {
    return this.downstreamUp;
  }

  get breakerState() {
    return this.breaker;
  }

  pause() {
    this.downstreamUp = false;
  }

  restore() {
    this.downstreamUp = true;
  }

  /** Take the downstream service down (true) or bring it back (false). */
  setOutage(down: boolean) {
    this.downstreamUp = !down;
  }

  toggleOutage() {
    this.downstreamUp = !this.downstreamUp;
    return !this.downstreamUp;
  }

  setArrivalRate(rate: number) {
    if (Number.isFinite(rate) && rate >= 0) this.config.arrivalRate = rate;
  }

  /** Synchronously replace all state, with the downstream healthy. */
  reset() {
    this.generation++;
    this.rand = rng(this.config.seed);
    this.clock = 0;
    this.nextId = 0;
    this.arrivalDebt = 0;
    this.queue = [];
    this.workers = Array.from({ length: this.config.workers }, () => ({ job: null, remainingMs: 0, durationMs: 0, probe: false }));
    this.latencies = [];
    this.completions = [];
    this.processed = 0;
    this.retried = 0;
    this.received = 0;
    this.done = new Set();
    this.duplicates = 0;
    this.downstreamUp = true;
    this.breaker = 'closed';
    this.failures = 0;
    this.openedAt = 0;
    this.log = [];
  }

  private emit(kind: SimEventKind, id = -1, worker = -1) {
    this.log.push({ seq: ++this.seq, kind, id, t: this.clock, worker });
    if (this.log.length > EVENT_LOG_SIZE) this.log.splice(0, this.log.length - EVENT_LOG_SIZE);
  }

  /** Sequence number of the newest event, or of the last one before a reset. */
  get lastSeq() {
    return this.seq;
  }

  /** Events newer than `seq`, oldest first (bounded by EVENT_LOG_SIZE). */
  eventsSince(seq: number): SimVisualEvent[] {
    const log = this.log;
    if (log.length === 0 || log[log.length - 1].seq <= seq) return [];
    let i = log.length - 1;
    while (i > 0 && log[i - 1].seq > seq) i--;
    return log.slice(i);
  }

  /** What to draw right now: the outbox order and every call in flight. */
  visual(): SimVisual {
    const calls: SimCall[] = [];
    this.workers.forEach((w, i) => {
      if (!w.job) return;
      calls.push({
        worker: i,
        id: w.job.id,
        attempts: w.job.attempts,
        probe: w.probe,
        elapsedMs: w.durationMs - Math.max(0, w.remainingMs),
        durationMs: w.durationMs,
      });
    });
    return { queue: this.queue, calls };
  }

  private serviceTime() {
    const { serviceMs, jitter } = this.config;
    return serviceMs * (1 + (this.rand() * 2 - 1) * jitter);
  }

  /**
   * Advance the model. Large dt (e.g. a backgrounded tab) is split into
   * small sub-steps so behaviour doesn't depend on frame rate, and capped so
   * a long sleep doesn't dump minutes of traffic in one frame.
   */
  step(dtMs: number) {
    if (!(dtMs > 0)) return;
    let remaining = Math.min(dtMs, 250);
    const SUB = 8;
    while (remaining > 0) {
      const dt = Math.min(SUB, remaining);
      remaining -= dt;
      this.tick(dt);
    }
  }

  private tick(dt: number) {
    this.clock += dt;

    // Arrivals. Fractional debt keeps the rate exact across sub-steps.
    this.arrivalDebt += (this.config.arrivalRate * dt) / 1000;
    while (this.arrivalDebt >= 1) {
      this.arrivalDebt -= 1;
      // The queue is a durable outbox: every arrival is accepted and kept.
      const id = this.nextId++;
      this.queue.push({ id, enqueuedAt: this.clock, attempts: 0 });
      this.received++;
      this.emit('arrive', id);
    }

    if (this.breaker === 'open' && this.clock - this.openedAt >= this.config.cooldownMs) {
      this.breaker = 'half-open';
      this.emit('half-open');
    }

    // Finish in-flight work first, so a breaker change below sees results.
    this.workers.forEach((w, i) => {
      if (!w.job) return;
      w.remainingMs -= dt;
      if (w.remainingMs > 0) return;
      this.finish(w, i);
    });

    // Dispatch.
    this.workers.forEach((w, i) => {
      if (w.job || this.queue.length === 0) return;
      if (this.breaker === 'open') return;
      if (this.breaker === 'half-open') {
        if (this.workers.some((x) => x.probe)) return; // one probe at a time
        w.probe = true;
      }
      const job = this.queue.shift()!;
      job.attempts++;
      w.job = job;
      w.remainingMs = this.downstreamUp ? this.serviceTime() : this.config.timeoutMs;
      w.durationMs = w.remainingMs;
      this.emit(w.probe ? 'probe' : 'dispatch', job.id, i);
    });
  }

  private finish(w: Worker, index: number) {
    const job = w.job!;
    const wasProbe = w.probe;
    w.job = null;
    w.probe = false;

    // The call's outcome is decided by the downstream's health at the end of
    // the call, which is when a real client would see the error.
    if (this.downstreamUp) {
      if (this.done.has(job.id)) this.duplicates++;
      this.done.add(job.id);
      this.processed++;
      this.failures = 0;
      this.emit('deliver', job.id, index);
      if (this.breaker !== 'closed') {
        this.breaker = 'closed';
        this.emit('close');
      }
      this.latencies.push(this.clock - job.enqueuedAt);
      if (this.latencies.length > LATENCY_WINDOW) this.latencies.shift();
      this.completions.push(this.clock);
      const cutoff = this.clock - THROUGHPUT_WINDOW_MS;
      while (this.completions.length && this.completions[0] < cutoff) this.completions.shift();
      return;
    }

    // Failure: the event is not lost. It goes back to the front of the line,
    // in id order with any other event that failed alongside it, so the
    // outbox stays oldest-first.
    this.retried++;
    let at = 0;
    while (at < this.queue.length && this.queue[at].id < job.id) at++;
    this.queue.splice(at, 0, job);
    this.failures++;
    this.emit('retry', job.id, index);
    if (wasProbe || (this.breaker === 'closed' && this.failures >= this.config.tripAfter)) {
      this.breaker = 'open';
      this.openedAt = this.clock;
      this.emit('open');
    }
  }

  snapshot(): SimSnapshot {
    const sorted = [...this.latencies].sort((a, b) => a - b);
    const windowMs = Math.min(THROUGHPUT_WINDOW_MS, this.clock) || 1;
    const cutoff = this.clock - THROUGHPUT_WINDOW_MS;
    const recent = this.completions.filter((t) => t >= cutoff).length;
    return {
      clock: this.clock,
      downstreamUp: this.downstreamUp,
      breaker: this.breaker,
      received: this.received,
      queued: this.queue.length,
      inFlight: this.workers.filter((w) => w.job).length,
      processed: this.processed,
      retried: this.retried,
      probeCountdown: this.breaker === 'open' ? Math.max(0, this.config.cooldownMs - (this.clock - this.openedAt)) : 0,
      p50: percentile(sorted, 0.5),
      p95: percentile(sorted, 0.95),
      throughput: (recent * 1000) / windowMs,
      workers: this.workers.map((w) => (w.probe ? 'probe' : w.job ? 'busy' : 'idle')),
    };
  }
}
