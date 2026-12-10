import { describe, expect, it, vi } from 'vitest';

// src/dom.ts reads window.matchMedia as it loads; the shell's core needs none of it.
vi.mock('./dom', () => ({ BOOT_EVENT: 'workbench:boot', SIM_EVENT: 'workbench:sim', publishTerm: () => {} }));

import {
  COLS,
  COMMANDS,
  PATHS,
  applyCompletion,
  bootLine,
  commonPrefix,
  complete,
  distance,
  execute,
  ledeOf,
  mirrorTone,
  nearest,
  parse,
  promptOf,
  resolveStation,
  suggest,
  tabStep,
  toMirror,
  wrap,
  type Env,
  type Line,
} from './shell';
import { STATION_ORDER, type Station } from './nav';
import type { SimDetail } from './dom';

const snapshot = (over: Partial<NonNullable<SimDetail>> = {}): NonNullable<SimDetail> => ({
  clock: 12_000,
  downstreamUp: true,
  breaker: 'closed',
  received: 1300,
  queued: 2,
  inFlight: 3,
  processed: 1295,
  retried: 0,
  probeCountdown: 0,
  p50: 140,
  p95: 213,
  throughput: 7.8,
  workers: ['busy', 'busy', 'busy', 'idle'],
  capacity: 60,
  ...over,
});

/** A page that records what was pressed. */
function fakeEnv(over: Partial<Env> = {}) {
  const state = {
    at: 'hero' as Station,
    previous: null as Station | null,
    down: false,
    rate: 8,
    opened: [] as string[],
    cleared: 0,
    closed: 0,
    resets: 0,
    toggles: 0,
    shown: 0,
  };
  const env: Env = {
    motion: () => 'full',
    setMotion: () => {},
    station: () => state.at,
    previous: () => state.previous,
    travel(to) {
      state.previous = state.at;
      state.at = to;
    },
    whoami: () => ({ name: 'Ada Example', role: 'Engineer', intro: 'First sentence here. Second one here. A third that is left out.' }),
    section: (s) => ({ title: `Title of ${s}`, lede: `Lede of ${s}.` }),
    roles: () => [
      { when: 'Jan 2020 – Jun 2021', since: '2020-01', company: 'Older', role: 'Engineer' },
      { when: 'Jul 2021 – now', since: '2021-07', company: 'Newer', role: 'Senior Engineer' },
    ],
    facts: () => [
      { label: 'Languages', value: 'Java, TypeScript' },
      { label: 'Systems', value: 'Kafka, PostgreSQL' },
      { label: 'Based in', value: 'Somewhere' },
    ],
    link: (name) => (name === 'source' ? null : `https://example.test/${name}`),
    open: (url) => void state.opened.push(url),
    sim: () => ({ snapshot: null, awake: false }),
    outage: () => (state.down ? 'down' : 'up'),
    showConsole() {
      if (state.at !== 'recovery') env.travel('recovery');
      state.shown++;
    },
    toggleOutage() {
      state.down = !state.down;
      state.toggles++;
    },
    rateRange: () => [3, 14],
    setRate(n) {
      state.rate = n;
      return `${n} events/s`;
    },
    resetSim() {
      state.resets++;
      return true;
    },
    clear: () => void state.cleared++,
    close: () => void state.closed++,
    ...over,
  };
  return { env, state };
}

const texts = (lines: Line[]) => lines.map((l) => (l.key ? `${l.key} | ${l.text}` : l.text));

describe('parse', () => {
  it('splits a line into a lowercased name and its arguments', () => {
    expect(parse('  CD   Registry  ')).toEqual({ name: 'cd', args: ['Registry'] });
    expect(parse('rm -rf /')).toEqual({ name: 'rm', args: ['-rf', '/'] });
    expect(parse('help')).toEqual({ name: 'help', args: [] });
  });

  it('returns null for a blank line', () => {
    expect(parse('')).toBeNull();
    expect(parse('   \t ')).toBeNull();
  });
});

describe('paths', () => {
  it('gives every station a path and a prompt', () => {
    expect(Object.keys(PATHS)).toEqual([...STATION_ORDER]);
    expect(promptOf('hero')).toBe('madhur@prod:~$');
    expect(promptOf('registry')).toBe('madhur@prod:~/kleros/proof-of-humanity$');
  });

  it('keeps every path inside the 3D console', () => {
    for (const s of STATION_ORDER) expect(PATHS[s].length).toBeLessThanOrEqual(COLS);
  });
});

describe('resolveStation', () => {
  const to = (arg: string, from: Station = 'hero', previous: Station | null = null) => {
    const r = resolveStation(arg, from, previous);
    return r.ok ? r.station : `${r.reason}:${r.matches.join(',')}`;
  };

  it('takes station names, in any case', () => {
    expect(to('registry')).toBe('registry');
    expect(to('Speed')).toBe('speed');
    expect(to('work')).toBe('pipeline');
  });

  it('takes home in its usual spellings', () => {
    for (const home of ['', '~', '/', '~/', 'top', 'home']) expect(to(home, 'about')).toBe('hero');
  });

  it('takes full paths, tails and partial paths', () => {
    expect(to('~/kleros/proof-of-humanity')).toBe('registry');
    expect(to('~/kleros/proof-of-humanity/')).toBe('registry');
    expect(to('proof-of-humanity')).toBe('registry');
    expect(to('kleros/duplicate-finder')).toBe('duplicates');
    expect(to('crm-sync')).toBe('speed');
    expect(to('./recovery', 'pipeline')).toBe('recovery');
    expect(to('~/ringover')).toBe('speed');
  });

  it('takes unambiguous prefixes', () => {
    expect(to('reg')).toBe('registry');
    expect(to('dup')).toBe('duplicates');
    expect(to('proof')).toBe('registry');
    expect(to('crm')).toBe('speed');
    expect(to('loyalty')).toBe('pipeline');
    expect(to('ring')).toBe('speed');
  });

  it('names the candidates when a prefix or a directory is ambiguous', () => {
    expect(to('re')).toBe('ambiguous:recovery,registry');
    expect(to('kleros')).toBe('ambiguous:registry,duplicates');
    expect(to('~/pepsico')).toBe('ambiguous:pipeline,recovery');
    expect(to('c')).toBe('ambiguous:speed,contact');
  });

  it('walks up the tree with ..', () => {
    expect(to('..', 'recovery')).toBe('pipeline');
    expect(to('..', 'pipeline')).toBe('hero');
    expect(to('..', 'registry')).toBe('hero');
    expect(to('../..', 'recovery')).toBe('hero');
    expect(to('..', 'hero')).toBe('root:');
  });

  it('goes back with - and stays with .', () => {
    expect(to('-', 'about', 'speed')).toBe('speed');
    expect(to('-', 'about')).toBe('no-previous:');
    expect(to('.', 'about')).toBe('about');
  });

  it('rejects what is not there', () => {
    expect(to('nowhere')).toBe('none:');
    expect(to('~/nowhere')).toBe('none:');
  });

  it('does not take names every object has for stations', () => {
    for (const name of ['constructor', '__proto__', 'toString', 'hasOwnProperty', 'valueOf']) expect(to(name)).toBe('none:');
  });
});

describe('wrap', () => {
  it('never exceeds the width', () => {
    const long =
      'I build event-driven backends, data pipelines and smart contracts, and I care most about how they behave under retries, outages and real traffic.';
    const lines = wrap(long);
    expect(lines.length).toBeGreaterThan(3);
    for (const l of lines) expect(l.length).toBeLessThanOrEqual(38);
    expect(lines.join(' ')).toBe(long);
  });

  it('leaves a short line alone and keeps blank ones', () => {
    expect(wrap('status')).toEqual(['status']);
    expect(wrap('')).toEqual(['']);
    expect(wrap('a\n\nb')).toEqual(['a', '', 'b']);
  });

  it('breaks an over-long word after a slash or a hyphen', () => {
    const lines = wrap('Opening https://github.com/someone/a-rather-long-repository-name in a new tab.');
    for (const l of lines) expect(l.length).toBeLessThanOrEqual(38);
    expect(lines.join('').replace(/\s/g, '')).toBe('Openinghttps://github.com/someone/a-rather-long-repository-nameinanewtab.');
    expect(lines.some((l) => /[/-]$/.test(l))).toBe(true);
  });

  it('breaks a word with no seams hard', () => {
    expect(wrap('x'.repeat(80), 38)).toEqual(['x'.repeat(38), 'x'.repeat(38), 'xxxx']);
  });

  it('indents continuation lines', () => {
    const lines = wrap('one two three four five six seven eight nine ten', 16, 2);
    expect(lines[0].startsWith(' ')).toBe(false);
    for (const l of lines.slice(1)) expect(l.startsWith('  ')).toBe(true);
    for (const l of lines) expect(l.length).toBeLessThanOrEqual(16);
  });
});

describe('toMirror', () => {
  it('keeps a row on one aligned line when it fits', () => {
    expect(toMirror({ key: 'breaker', pad: 12, text: 'closed', tone: 'live' })).toEqual(['breaker     closed']);
  });

  it('hangs long values beside a narrow key', () => {
    const lines = toMirror({ key: 'Systems', pad: 11, text: 'Kafka, PostgreSQL, Couchbase, Redis, AWS ECS and MSK, GraphQL', tone: 'text' });
    expect(lines[0].startsWith('Systems    Kafka,')).toBe(true);
    for (const l of lines.slice(1)) expect(l.startsWith(' '.repeat(11))).toBe(true);
    for (const l of lines) expect(l.length).toBeLessThanOrEqual(COLS);
  });

  it('puts a wide key on its own line', () => {
    const lines = toMirror({ key: 'Jun 2024 – Aug 2026', pad: 21, text: 'Kleros, Senior Full Stack Engineer', tone: 'text' });
    expect(lines).toEqual(['Jun 2024 – Aug 2026', '  Kleros, Senior Full Stack Engineer']);
  });

  it('prints help as one aligned line per entry', () => {
    const { env } = fakeEnv();
    const help = execute('help', env);
    expect(help.length).toBe(COMMANDS.filter((c) => c.help).length);
    for (const line of help) {
      expect(toMirror(line).length).toBe(1);
      expect(mirrorTone(line)).toBe('text');
    }
  });

  it('formats boot steps in columns', () => {
    const ok = bootLine({ label: 'models/terminal.glb', status: 'ok', detail: '212 kB' });
    expect(toMirror(ok)).toEqual(['models/terminal.glb     212 kB  ok']);
    expect(mirrorTone(ok)).toBe('live');
    expect(mirrorTone(bootLine({ label: 'shaders', status: 'fail' }))).toBe('alert');
    for (const l of toMirror(bootLine({ label: 'a/very/long/label/that/keeps/going/for-a-while.glb', status: 'ok', detail: '1,024 kB' }))) {
      expect(l.length).toBeLessThanOrEqual(COLS);
    }
  });
});

describe('nearest', () => {
  it('counts a swap of neighbours as one edit', () => {
    expect(distance('stauts', 'status')).toBe(1);
    expect(distance('help', 'help')).toBe(0);
    expect(distance('cat', 'cut')).toBe(1);
  });

  it('suggests near misses', () => {
    expect(nearest('stauts')).toBe('status');
    expect(nearest('hlep')).toBe('help');
    expect(nearest('histroy')).toBe('history');
    expect(nearest('whoam')).toBe('whoami');
    expect(nearest('stat')).toBe('status');
    expect(nearest('LS')).toBe('ls');
  });

  it('says nothing when nothing is close', () => {
    expect(nearest('foo')).toBeNull();
    expect(nearest('x')).toBeNull();
    expect(nearest('kubectl')).toBeNull();
  });
});

describe('complete', () => {
  const ctx = { station: 'hero' as Station };

  it('completes command names', () => {
    expect(complete('st', ctx).candidates).toEqual(['stack', 'status']);
    expect(complete('wh', ctx)).toEqual({ start: 0, command: '', candidates: ['whoami'] });
    expect(complete('zz', ctx).candidates).toEqual([]);
  });

  it('offers a starting set for an empty line, by context', () => {
    expect(complete('', ctx).candidates).toContain('cut');
    expect(complete('', ctx).candidates).toContain('next');
    const late = complete('', { station: 'contact', down: true }).candidates;
    expect(late).toContain('restore');
    expect(late).not.toContain('cut');
    expect(late).toContain('top');
    expect(late).not.toContain('next');
  });

  it('completes places for cd and goto, leaving out where you are', () => {
    expect(complete('cd ', ctx).candidates).toEqual(STATION_ORDER.filter((s) => s !== 'hero'));
    expect(complete('cd re', ctx).candidates).toEqual(['recovery', 'registry']);
    expect(complete('goto pro', ctx)).toEqual({ start: 5, command: 'goto', candidates: ['proof-of-humanity'] });
    expect(complete('cd ~/k', ctx).candidates).toEqual(['~/kleros/proof-of-humanity', '~/kleros/duplicate-finder']);
  });

  it('completes sections, links and rates', () => {
    expect(complete('cat ', ctx).candidates).toEqual(['pipeline', 'recovery', 'registry', 'duplicates', 'speed', 'about', 'contact']);
    expect(complete('open g', ctx).candidates).toEqual(['github']);
    expect(complete('rate 1', ctx).candidates).toEqual(['10', '11', '12', '13', '14']);
    expect(complete('rate ', { station: 'hero', rates: [1, 3] }).candidates).toEqual(['1', '2', '3']);
  });

  it('offers nothing where nothing belongs', () => {
    expect(complete('help ', ctx).candidates).toEqual([]);
    expect(complete('cd registry ', ctx).candidates).toEqual([]);
  });

  it('fills a candidate in, with a space when an argument follows', () => {
    expect(applyCompletion('c', complete('c', ctx), 'cd')).toBe('cd ');
    expect(applyCompletion('he', complete('he', ctx), 'help')).toBe('help');
    expect(applyCompletion('cd reg', complete('cd reg', ctx), 'registry')).toBe('cd registry');
  });

  it('finds what candidates share', () => {
    expect(commonPrefix(['recovery', 'registry'])).toBe('re');
    expect(commonPrefix(['stack', 'status'])).toBe('sta');
    expect(commonPrefix(['cut', 'cat'])).toBe('c');
    expect(commonPrefix([])).toBe('');
  });

  it('lets Tab add what it can, and lets it go when there is nothing to add', () => {
    const tab = (line: string) => tabStep(line, complete(line, ctx));
    expect(tab('he')).toEqual({ line: 'help', cycles: false });
    expect(tab('c')).toEqual({ line: 'cd ', cycles: true });
    expect(tab('st')).toEqual({ line: 'sta', cycles: false });
    expect(tab('cd re')).toEqual({ line: 'cd recovery', cycles: true });
    expect(tab('cd reg')).toEqual({ line: 'cd registry', cycles: false });
    expect(tab('cd')).toEqual({ line: 'cd ', cycles: false });
    // A finished word, an empty line and a word nothing matches: the key moves focus on.
    for (const line of ['help', 'cd registry', 'open github', '', '   ', 'zz', 'help ', 'cd registry ']) expect(tab(line)).toBeNull();
  });

  it('turns candidates into tappable lines', () => {
    const first = suggest('', ctx);
    expect(first.find((s) => s.label === 'help')).toEqual({ label: 'help', line: 'help', run: true });
    expect(first.find((s) => s.label === 'cd')).toEqual({ label: 'cd', line: 'cd ', run: false });
    expect(suggest('cd ', ctx).find((s) => s.label === 'about')).toEqual({ label: 'about', line: 'cd about', run: true });
  });
});

describe('execute', () => {
  it('ignores a blank line', () => {
    expect(execute('   ', fakeEnv().env)).toEqual([]);
  });

  it('travels with cd, goto, next, prev and top', () => {
    const { env, state } = fakeEnv();
    expect(texts(execute('cd registry', env))).toEqual(['~/kleros/proof-of-humanity']);
    expect(state.at).toBe('registry');
    execute('next', env);
    expect(state.at).toBe('duplicates');
    execute('prev', env);
    execute('prev', env);
    expect(state.at).toBe('recovery');
    execute('cd ..', env);
    expect(state.at).toBe('pipeline');
    execute('goto crm-sync', env);
    expect(state.at).toBe('speed');
    execute('cd -', env);
    expect(state.at).toBe('pipeline');
    execute('top', env);
    expect(state.at).toBe('hero');
    expect(texts(execute('pwd', env))).toEqual(['~']);
  });

  it('enters a directory that holds several stations at its first, and names the rest', () => {
    const { env, state } = fakeEnv();
    expect(texts(execute('cd kleros', env))).toEqual(['~/kleros/proof-of-humanity', 'Also in kleros: duplicates.']);
    expect(state.at).toBe('registry');
    expect(texts(execute('cd ~/pepsico', env))).toEqual(['~/pepsico/loyalty-pipeline', 'Also in pepsico: recovery.']);
    expect(state.at).toBe('pipeline');
    expect(texts(execute('contact', env))[0]).toBe('~/contact');
    expect(state.at).toBe('contact');
  });

  it('says what to type when a place does not resolve', () => {
    const { env, state } = fakeEnv();
    expect(texts(execute('cd nowhere', env))).toEqual(['cd: no such station: nowhere. Try ls.']);
    expect(texts(execute('cd re', env))).toEqual(['cd: re matches 2 stations. Try recovery or registry.']);
    expect(texts(execute('prev', env))).toEqual(['prev: ~ is the first station. Try next.']);
    expect(texts(execute('cd ..', env))).toEqual(['cd: ~ is the top. Try ls.']);
    expect(state.at).toBe('hero');
    state.at = 'contact';
    expect(execute('next', env)[0]).toMatchObject({ tone: 'alert', text: 'next: ~/contact is the last station. Try top.' });
  });

  it('lists the stations as paths and marks where you are', () => {
    const { env, state } = fakeEnv();
    state.at = 'speed';
    const lines = execute('ls', env);
    expect(lines.map((l) => l.text)).toEqual(STATION_ORDER.map((s) => PATHS[s]));
    expect(lines.filter((l) => l.tone === 'live').map((l) => l.text)).toEqual(['~/ringover/crm-sync']);
  });

  it('reads whoami, cat, history and stack from the page', () => {
    const { env } = fakeEnv();
    expect(texts(execute('whoami', env))).toEqual(['Ada Example. Engineer.', 'First sentence here. Second one here.']);
    expect(texts(execute('cat about', env))).toEqual(['Title of about', 'Lede of about.']);
    expect(texts(execute('history', env))).toEqual(['Jul 2021 – now | Newer, Senior Engineer', 'Jan 2020 – Jun 2021 | Older, Engineer']);
    expect(execute('log', env)).toEqual(execute('history', env));
    expect(texts(execute('stack', env))).toEqual(['Languages | Java, TypeScript', 'Systems | Kafka, PostgreSQL']);
    expect(texts(execute('cat', env))).toEqual(['cat: which section? Try cat about.']);
    expect(execute('cat nothing', env)[0].tone).toBe('alert');
  });

  it('operates the recovery console', () => {
    const { env, state } = fakeEnv();
    expect(execute('cut', env)[0]).toMatchObject({ tone: 'alert' });
    expect(state).toMatchObject({ down: true, toggles: 1, at: 'recovery', shown: 1 });
    expect(texts(execute('cut', env))).toEqual(['cut: loyalty is already down. Try restore.']);
    expect(state.toggles).toBe(1);
    expect(execute('restore', env)[0]).toMatchObject({ tone: 'live' });
    // Already at the station: the console is still brought into view before the switch is thrown.
    expect(state).toMatchObject({ down: false, toggles: 2, shown: 2 });
    expect(texts(execute('restore', env))).toEqual(['restore: loyalty is already up. Try cut.']);

    expect(texts(execute('rate 12', env))).toEqual(['Traffic set to 12 events/s.']);
    expect(state.rate).toBe(12);
    expect(texts(execute('rate 20', env))).toEqual(['rate: 20 is outside 3 to 14. Try rate 14.']);
    expect(texts(execute('rate fast', env))).toEqual(['rate: give a whole number from 3 to 14. Try rate 12.']);
    expect(state.rate).toBe(12);

    execute('reset', env);
    expect(state.resets).toBe(1);
  });

  it('prints live numbers, or says the console is asleep', () => {
    expect(execute('status', fakeEnv().env)[0].text).toContain('asleep');

    const live = execute('status', fakeEnv({ sim: () => ({ snapshot: snapshot(), awake: true }) }).env);
    expect(texts(live)).toEqual([
      'breaker | closed',
      'loyalty | up',
      'outbox | 2 waiting',
      'in flight | 3',
      'delivered | 1,295',
      'lost | 0',
      'p95 | 0.21 s',
      'throughput | 8/s',
    ]);
    expect(live.every((l) => l.tone === 'live')).toBe(true);
    for (const l of live) expect(toMirror(l).length).toBe(1);

    const cutOff = snapshot({ downstreamUp: false, breaker: 'open', probeCountdown: 1200, queued: 40, inFlight: 0, processed: 1260 });
    const out = execute('status', fakeEnv({ sim: () => ({ snapshot: cutOff, awake: true }) }).env);
    expect(out[0]).toMatchObject({ text: 'open, probe in 1.2 s', tone: 'alert' });
    expect(out[1]).toMatchObject({ text: 'down', tone: 'alert' });

    const stale = execute('status', fakeEnv({ sim: () => ({ snapshot: snapshot(), awake: false }) }).env);
    expect(stale[0].text).toContain('asleep');
    expect(stale.some((l) => l.tone === 'live')).toBe(false);
  });

  it('opens real links only', () => {
    const { env, state } = fakeEnv();
    execute('open github', env);
    expect(state.opened).toEqual(['https://example.test/github']);
    expect(texts(execute('open source', env))).toEqual(['open: no source link on this page.']);
    expect(texts(execute('open door', env))).toEqual(['open: no such link: door. Try linkedin, github or source.']);
    expect(state.opened.length).toBe(1);
  });

  it('clears and exits through the page', () => {
    const { env, state } = fakeEnv();
    expect(execute('clear', env)).toEqual([]);
    expect(execute('exit', env)).toEqual([]);
    expect(state).toMatchObject({ cleared: 1, closed: 1 });
  });

  it('answers unknown commands without apologising', () => {
    const { env } = fakeEnv();
    expect(execute('foo', env)).toEqual([{ text: 'command not found: foo. Try help.', tone: 'alert' }]);
    expect(texts(execute('stauts', env))).toEqual(['command not found: stauts. Did you mean status?']);
    expect(execute('sudo make me a sandwich', env)[0].text).toMatch(/^sudo: no\./);
    expect(execute('rm -rf /', env)[0].text).toMatch(/^rm: refused\./);
  });

  it('treats names every object has as unknown commands and places', () => {
    const { env, state } = fakeEnv();
    for (const name of ['constructor', 'constructor foo', '__proto__', 'toString', 'hasOwnProperty', 'valueOf']) {
      const out = execute(name, env);
      expect(out).toHaveLength(1);
      expect(out[0]).toMatchObject({ tone: 'alert' });
      expect(out[0].text).toMatch(/^command not found: /);
      for (const text of toMirror(out[0])) expect(typeof text).toBe('string');
    }
    for (const place of ['constructor', '__proto__']) {
      expect(texts(execute(`cd ${place}`, env))).toEqual([`cd: no such station: ${place}. Try ls.`]);
    }
    expect(state.at).toBe('hero');
  });

  it('takes whole numbers only as a rate', () => {
    const { env, state } = fakeEnv();
    for (const odd of ['1e1', '0x8', '12.0', '-4', '+5']) expect(execute(`rate ${odd}`, env)[0].tone).toBe('alert');
    expect(state.rate).toBe(8);
  });

  it("reads a section's own words, never a control's live readout", () => {
    const lede = 'For Proof of Humanity I built a duplicate finder. It checks a photo against every face.';
    const readout = 'Nearest five: 3 in the registry, 2 expired. The closest is an expired request.';
    expect(ledeOf([{ text: readout, skip: true }, { text: lede }])).toBe(lede);
    expect(ledeOf([{ text: '', skip: true }, { text: 'Senior software engineer' }, { text: lede }])).toBe(lede);
    expect(ledeOf([{ text: readout, skip: true }])).toBe('');
    expect(ledeOf([])).toBe('');
  });

  it('keeps whoami to two sentences without splitting a figure', () => {
    const { env } = fakeEnv({ whoami: () => ({ name: 'Ada Example', role: 'Engineer.', intro: 'It took 2.3 s before! Now 4 ms? Yes. And more.' }) });
    expect(texts(execute('whoami', env))).toEqual(['Ada Example. Engineer.', 'It took 2.3 s before! Now 4 ms?']);
  });

  it('never prints a line the 3D console cannot hold', () => {
    const { env } = fakeEnv({ sim: () => ({ snapshot: snapshot(), awake: true }) });
    const lines = ['help', 'ls', 'whoami', 'cat about', 'history', 'stack', 'status', 'cut', 'restore', 'rate 99', 'open github', 'nope', 'sudo', 'rm -rf /'].flatMap((c) => execute(c, env));
    for (const line of lines) for (const text of toMirror(line)) expect(text.length).toBeLessThanOrEqual(COLS);
  });
});
