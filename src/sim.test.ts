import { describe, expect, it } from 'vitest';
import { EVENT_LOG_SIZE, Simulation, type SimSnapshot, type SimVisualEvent } from './sim';

/** Step in 16ms frames, checking the conservation invariant every frame. */
const run = (sim: Simulation, ms: number) => {
  for (let t = 0; t < ms; t += 16) {
    sim.step(16);
    conserve(sim.snapshot());
  }
};

function conserve(s: SimSnapshot) {
  expect(s.received).toBe(s.processed + s.queued + s.inFlight);
}

describe('Simulation', () => {
  it('keeps up with a short queue while the downstream is healthy', () => {
    const sim = new Simulation();
    run(sim, 20_000);
    const s = sim.snapshot();
    expect(s.breaker).toBe('closed');
    expect(s.retried).toBe(0);
    expect(s.queued).toBeLessThan(6);
    expect(s.throughput).toBeGreaterThan(6);
    expect(s.throughput).toBeLessThan(10);
  });

  it('opens the breaker during an outage and retains every event', () => {
    const sim = new Simulation();
    run(sim, 2000);
    sim.pause();
    const processedAtOutage = sim.snapshot().processed;
    run(sim, 1200);
    expect(sim.snapshot().breaker).not.toBe('closed');
    run(sim, 4000);
    const s = sim.snapshot();
    // Calls already in flight when it went down may still land.
    expect(s.processed).toBeLessThanOrEqual(processedAtOutage + 4);
    expect(s.queued).toBeGreaterThanOrEqual(35);
    expect(s.retried).toBeGreaterThan(0);
  });

  it('limits a dead downstream to one probe per cooldown window', () => {
    const sim = new Simulation();
    sim.pause();
    const seen = new Set<string>();
    for (let t = 0; t < 8000; t += 16) {
      sim.step(16);
      seen.add(sim.breakerState);
      const s = sim.snapshot();
      conserve(s);
      if (s.breaker === 'half-open') expect(s.workers.filter((w) => w !== 'idle').length).toBeLessThanOrEqual(1);
    }
    expect(seen).toEqual(new Set(['closed', 'open', 'half-open']));
    // ~3 initial timeouts, then about one probe per 1.6s + 0.4s window.
    expect(sim.snapshot().retried).toBeLessThan(12);
  });

  it('recovery drains faster than arrivals, with no loss and no duplicates', () => {
    const sim = new Simulation();
    run(sim, 1000);
    sim.pause();
    run(sim, 10_000);
    const backlog = sim.snapshot().queued;
    expect(backlog).toBeGreaterThan(60);
    sim.restore();
    let drainedAt = -1;
    for (let t = 0; t < 30_000; t += 16) {
      sim.step(16);
      conserve(sim.snapshot());
      if (drainedAt < 0 && sim.snapshot().queued <= 2 && sim.breakerState === 'closed') drainedAt = t;
    }
    // Drain time must be well under the outage that built the backlog.
    expect(drainedAt).toBeGreaterThan(0);
    expect(drainedAt).toBeLessThan(10_000);
    expect(sim.duplicates).toBe(0);
    const s = sim.snapshot();
    expect(s.breaker).toBe('closed');
    expect(s.queued).toBeLessThan(6);
  });

  it('reports a probe countdown while open', () => {
    const sim = new Simulation();
    sim.pause();
    let sawCountdown = false;
    for (let t = 0; t < 4000; t += 16) {
      sim.step(16);
      const s = sim.snapshot();
      if (s.breaker === 'open') {
        expect(s.probeCountdown).toBeGreaterThanOrEqual(0);
        expect(s.probeCountdown).toBeLessThanOrEqual(sim.config.cooldownMs);
        if (s.probeCountdown > 0) sawCountdown = true;
      } else expect(s.probeCountdown).toBe(0);
    }
    expect(sawCountdown).toBe(true);
  });

  it('reset during an outage yields a fresh, healthy simulation', () => {
    const sim = new Simulation();
    run(sim, 1000);
    sim.pause();
    run(sim, 3000);
    const gen = sim.generation;
    sim.reset();
    expect(sim.generation).toBe(gen + 1);
    expect(sim.isDownstreamUp).toBe(true);
    expect(sim.breakerState).toBe('closed');
    expect(sim.snapshot().received).toBe(0);
    run(sim, 2000);
    expect(sim.snapshot().processed).toBeGreaterThan(0);
  });

  it('survives rapid toggling and resets without breaking invariants', () => {
    const sim = new Simulation();
    for (let i = 0; i < 400; i++) {
      sim.step(7 + (i % 5) * 9);
      conserve(sim.snapshot());
      if (i % 3 === 0) sim.toggleOutage();
      if (i % 47 === 0) sim.reset();
    }
    sim.restore();
    run(sim, 20_000);
    expect(sim.duplicates).toBe(0);
    expect(sim.snapshot().queued).toBeLessThan(6);
  });

  it('is deterministic for a given seed', () => {
    const a = new Simulation();
    const b = new Simulation();
    for (const s of [a, b]) {
      run(s, 3000);
      s.pause();
      run(s, 3000);
      s.restore();
      run(s, 3000);
    }
    expect(a.snapshot()).toEqual(b.snapshot());
  });

  it('ignores bad dt and caps huge frames', () => {
    const sim = new Simulation();
    sim.step(NaN);
    sim.step(-5);
    expect(sim.snapshot().clock).toBe(0);
    sim.step(60_000);
    expect(sim.snapshot().clock).toBe(250);
  });

  it('keeps the outbox oldest-first, even after retries', () => {
    const sim = new Simulation();
    for (let t = 0; t < 16_000; t += 16) {
      sim.step(16);
      if (t === 1000) sim.pause();
      if (t === 9000) sim.restore();
      const ids = sim.visual().queue.map((e) => e.id);
      for (let i = 1; i < ids.length; i++) expect(ids[i]).toBeGreaterThan(ids[i - 1]);
    }
  });

  it('exposes the outbox and calls in flight consistently with the snapshot', () => {
    const sim = new Simulation();
    for (let t = 0; t < 12_000; t += 16) {
      sim.step(16);
      if (t === 2000) sim.pause();
      if (t === 7000) sim.restore();
      const v = sim.visual();
      const s = sim.snapshot();
      expect(v.queue.length).toBe(s.queued);
      expect(v.calls.length).toBe(s.inFlight);
      for (const c of v.calls) {
        expect(c.elapsedMs).toBeGreaterThanOrEqual(0);
        expect(c.elapsedMs).toBeLessThanOrEqual(c.durationMs);
        expect(c.probe).toBe(s.workers[c.worker] === 'probe');
        expect(v.queue.some((e) => e.id === c.id)).toBe(false);
      }
    }
  });

  it('logs every arrival, delivery and retry exactly once, in a bounded log', () => {
    const sim = new Simulation();
    let seq = 0;
    const all: SimVisualEvent[] = [];
    for (let t = 0; t < 20_000; t += 16) {
      sim.step(16);
      if (t === 2000) sim.pause();
      if (t === 9000) sim.restore();
      const fresh = sim.eventsSince(seq);
      for (const e of fresh) {
        expect(e.seq).toBeGreaterThan(seq);
        seq = e.seq;
      }
      all.push(...fresh);
      expect(sim.eventsSince(0).length).toBeLessThanOrEqual(EVENT_LOG_SIZE);
    }
    const s = sim.snapshot();
    const count = (k: string) => all.filter((e) => e.kind === k).length;
    expect(count('arrive')).toBe(s.received);
    expect(count('deliver')).toBe(s.processed);
    expect(count('retry')).toBe(s.retried);
    const delivered = all.filter((e) => e.kind === 'deliver').map((e) => e.id);
    expect(new Set(delivered).size).toBe(delivered.length);
    // Every call that started either finished once or is still in flight.
    const started = count('dispatch') + count('probe');
    expect(started).toBe(s.processed + s.retried + s.inFlight);
    expect(all.some((e) => e.kind === 'open')).toBe(true);
    expect(all.some((e) => e.kind === 'half-open')).toBe(true);
    expect(all.at(-1)!.seq).toBe(sim.lastSeq);
  });

  it('logs one probe per window during a long outage, and a close after recovery', () => {
    const sim = new Simulation();
    run(sim, 1000);
    sim.pause();
    const from = sim.lastSeq;
    // A 40 second outage, as in the real test, read back in small slices.
    const events: SimVisualEvent[] = [];
    let seq = from;
    for (let t = 0; t < 40_000; t += 16) {
      sim.step(16);
      const fresh = sim.eventsSince(seq);
      if (fresh.length) seq = fresh.at(-1)!.seq;
      events.push(...fresh);
    }
    const probes = events.filter((e) => e.kind === 'probe').length;
    const window = sim.config.cooldownMs + sim.config.timeoutMs;
    expect(probes).toBeGreaterThanOrEqual(Math.floor(40_000 / window) - 2);
    expect(probes).toBeLessThanOrEqual(Math.ceil(40_000 / window) + 1);
    sim.restore();
    const before = sim.lastSeq;
    run(sim, 4000);
    expect(sim.eventsSince(before).some((e) => e.kind === 'close')).toBe(true);
  });

  it('puts a failed event back at the head of the outbox', () => {
    const sim = new Simulation();
    run(sim, 1000);
    sim.pause();
    let seq = sim.lastSeq;
    let checked = 0;
    for (let t = 0; t < 6000; t += 16) {
      sim.step(16);
      const fresh = sim.eventsSince(seq);
      if (fresh.length) seq = fresh.at(-1)!.seq;
      const retries = fresh.filter((e) => e.kind === 'retry');
      const calls = sim.visual().calls.map((c) => c.id);
      const queue = sim.visual().queue;
      for (const r of retries) {
        // Either it was already dispatched again, or it waits ahead of every
        // event that has never been tried: only older failures are in front.
        if (calls.includes(r.id)) continue;
        const at = queue.findIndex((e) => e.id === r.id);
        expect(at).toBeGreaterThanOrEqual(0);
        for (let i = 0; i < at; i++) expect(queue[i].attempts).toBeGreaterThan(0);
        for (let i = at + 1; i < queue.length; i++) expect(queue[i].id).toBeGreaterThan(r.id);
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(3);
  });

  it('clears the visual log on reset but keeps sequence numbers increasing', () => {
    const sim = new Simulation();
    sim.pause();
    run(sim, 3000);
    const seq = sim.lastSeq;
    expect(seq).toBeGreaterThan(0);
    sim.reset();
    expect(sim.eventsSince(0)).toEqual([]);
    expect(sim.visual().queue.length).toBe(0);
    expect(sim.visual().calls.length).toBe(0);
    run(sim, 500);
    const fresh = sim.eventsSince(seq);
    expect(fresh.length).toBeGreaterThan(0);
    expect(fresh[0].seq).toBe(seq + 1);
  });

  it.each([
    [8, 20_000],
    [14, 45_000],
  ])('drains a 40 second outage at %i events/s well inside the outage (within %i ms)', (rate, limit) => {
    const sim = new Simulation({ arrivalRate: rate });
    run(sim, 1000);
    sim.pause();
    run(sim, 40_000);
    const backlog = sim.snapshot().queued;
    expect(backlog).toBeGreaterThan(rate * 35);
    sim.restore();
    let drainedAt = -1;
    for (let t = 0; t < 60_000 && drainedAt < 0; t += 16) {
      sim.step(16);
      conserve(sim.snapshot());
      if (sim.snapshot().queued <= 2 && sim.breakerState === 'closed') drainedAt = t;
    }
    expect(drainedAt).toBeGreaterThan(0);
    expect(drainedAt).toBeLessThan(limit);
    expect(sim.duplicates).toBe(0);
  });
});
