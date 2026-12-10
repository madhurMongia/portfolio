// The shell: a working command line over the 3D world.
//
// Three parts: a status line (where you are, as a path: in the masthead on wide screens, at
// the bottom of the screen below 960px, a prompt key on phones), the boot log (real loading
// steps at the bottom left, folded away once the world is up) and the shell itself, a sheet
// that opens at the bottom left. The commands are a pure table over an `Env`, so the parser, path resolution, completion and
// wrapping are tested without a browser; `mount()` supplies the Env that reads the page and
// presses its real controls. Everything printed is mirrored to the 3D console (`publishTerm`),
// already wrapped to its 38 columns.
import { BOOT_EVENT, SIM_EVENT, publishTerm, type BootDetail, type SimDetail, type TermTone, chooseMotion } from './dom';
import { STATION_ORDER, current, goTo, isStation, onStation, type Station } from './nav';

// ------------------------------------------------------------------ paths

/** The 3D console's screen width, in characters. */
export const COLS = 38;

export const PATHS: Record<Station, string> = {
  hero: '~',
  pipeline: '~/pepsico/loyalty-pipeline',
  recovery: '~/pepsico/loyalty-pipeline/recovery',
  registry: '~/kleros/proof-of-humanity',
  duplicates: '~/kleros/duplicate-finder',
  speed: '~/ringover/crm-sync',
  experience: '~/experience',
  about: '~/about',
  contact: '~/contact',
};

/** Other names people will try: the masthead's "Work", the registry's own id. */
const ALIASES: Record<string, Station> = { home: 'hero', start: 'hero', top: 'hero', work: 'pipeline', poh: 'registry' };

export const promptOf = (station: Station) => `madhur@prod:${PATHS[station]}$`;

export type Resolved =
  | { ok: true; station: Station }
  | { ok: false; reason: 'none' | 'ambiguous' | 'root' | 'no-previous'; matches: Station[] };

const found = (station: Station): Resolved => ({ ok: true, station });
const pick = (matches: Station[]): Resolved | null =>
  matches.length === 1 ? found(matches[0]) : matches.length ? { ok: false, reason: 'ambiguous', matches } : null;

/** The nearest station above this one in the tree, or null at the root. */
function parentOf(station: Station): Station | null {
  const parts = PATHS[station].split('/');
  while (parts.length > 1) {
    parts.pop();
    const path = parts.join('/');
    const up = STATION_ORDER.find((s) => PATHS[s] === path);
    if (up) return up;
  }
  return null;
}

/**
 * What `cd` accepts: `~`, `..`, `-`, a station name, a full path, a path's tail
 * (`proof-of-humanity`, `kleros/proof-of-humanity`) or any unambiguous prefix of those.
 */
export function resolveStation(arg: string, from: Station, previous: Station | null = null): Resolved {
  let a = arg.trim().toLowerCase();
  if (a.length > 1) a = a.replace(/\/+$/, '');
  if (a.startsWith('./')) a = a.slice(2);
  if (a === '' || a === '~' || a === '/') return found('hero');
  if (a === '.') return found(from);
  if (a === '-') return previous ? found(previous) : { ok: false, reason: 'no-previous', matches: [] };
  if (/^\.\.(\/\.\.)*$/.test(a)) {
    let at: Station | null = from;
    for (let i = 0; i < a.split('/').length && at; i++) at = parentOf(at);
    return at ? found(at) : { ok: false, reason: 'root', matches: [] };
  }
  if (isStation(a)) return found(a);
  if (Object.hasOwn(ALIASES, a)) return found(ALIASES[a]);

  const all = [...STATION_ORDER];
  const segments = (s: Station) => PATHS[s].split('/').slice(1);
  const tail = (s: Station) => segments(s).at(-1) ?? '';
  const tiers: ((s: Station) => boolean)[] = a.startsWith('~')
    ? [(s) => PATHS[s] === a, (s) => PATHS[s].startsWith(`${a}/`), (s) => PATHS[s].startsWith(a)]
    : [
        (s) => PATHS[s] === `${PATHS[from]}/${a}`,
        (s) => PATHS[s].endsWith(`/${a}`),
        (s) => segments(s).includes(a),
        (s) => s.startsWith(a) || tail(s).startsWith(a),
        (s) => segments(s).some((part) => part.startsWith(a)),
      ];
  for (const tier of tiers) {
    const hit = pick(all.filter(tier));
    if (hit) return hit;
  }
  return { ok: false, reason: 'none', matches: [] };
}

// ------------------------------------------------------------------ lines

/**
 * One printed line. With `key` it is a two-column row: the key is padded to `pad` columns and
 * the text hangs beside it.
 */
export interface Line {
  text: string;
  tone: TermTone;
  key?: string;
  keyTone?: TermTone;
  pad?: number;
}

const say = (text: string, tone: TermTone = 'text'): Line => ({ text, tone });
const dim = (text: string) => say(text, 'dim');
const fail = (text: string) => say(text, 'alert');

/** Rows that share a key column. */
function table(rows: [key: string, text: string, tone?: TermTone][], keyTone: TermTone = 'dim'): Line[] {
  const pad = Math.max(...rows.map(([key]) => key.length)) + 2;
  return rows.map(([key, text, tone = 'text']) => ({ key, text, tone, keyTone, pad }));
}

/**
 * Word-wraps to `cols` columns; continuation lines are indented by `indent`. A word longer
 * than a line is broken after a `/` or `-` where it can be, otherwise hard.
 */
export function wrap(text: string, cols = COLS, indent = 0): string[] {
  const out: string[] = [];
  const lead = ' '.repeat(Math.max(0, Math.min(indent, cols - 8)));
  for (const para of text.split('\n')) {
    let line = '';
    let used = false;
    const flush = () => {
      out.push(line.trimEnd());
      line = lead;
      used = false;
    };
    for (let word of para.split(/\s+/).filter(Boolean)) {
      if (used && line.length + 1 + word.length <= cols) {
        line += ` ${word}`;
        continue;
      }
      if (used) flush();
      while (line.length + word.length > cols) {
        const room = cols - line.length;
        let cut = Math.max(word.lastIndexOf('/', room - 1), word.lastIndexOf('-', room - 1)) + 1;
        if (cut < room / 2) cut = room;
        line += word.slice(0, cut);
        word = word.slice(cut);
        flush();
      }
      line += word;
      used = true;
    }
    out.push(used ? line.trimEnd() : '');
  }
  return out;
}

/** A line as the 3D console prints it: at most 38 columns each. */
export function toMirror(line: Line): string[] {
  if (!line.key) return wrap(line.text);
  const pad = line.pad ?? line.key.length + 2;
  const head = line.key.padEnd(pad);
  if (head.length + line.text.length <= COLS) return [(head + line.text).trimEnd()];
  if (pad <= 14) return wrap(line.text, COLS - pad).map((t, i) => ((i ? ' '.repeat(pad) : head) + t).trimEnd());
  return [...wrap(line.key), ...wrap(line.text, COLS - 2).map((t) => `  ${t}`)];
}

/** The mirror has one tone per line: a dim description next to a named key reads as the key. */
export const mirrorTone = (line: Line): TermTone => (line.tone === 'dim' && line.keyTone ? line.keyTone : line.tone);

/** A boot step as a row: label, measured detail, state. */
export function bootLine({ label, status, detail = '' }: BootDetail): Line {
  const key = label.length <= 22 ? label.padEnd(22) + detail.padStart(8) : [label, detail].filter(Boolean).join('  ');
  return { key, pad: key.length + 2, keyTone: 'dim', text: status === 'start' ? '' : status, tone: status === 'fail' ? 'alert' : 'live' };
}

// ------------------------------------------------------------------ the page, as the shell sees it

export interface Role {
  when: string;
  /** ISO month the role started, for ordering. */
  since: string;
  company: string;
  role: string;
}

export type LinkName = 'linkedin' | 'github' | 'source';

/** Everything a command may read or press. `mount()` backs it with the DOM; tests fake it. */
export interface Env {
  station(): Station;
  previous(): Station | null;
  travel(to: Station): void;
  whoami(): { name: string; role: string; intro: string } | null;
  section(station: Station): { title: string; lede: string } | null;
  roles(): Role[];
  facts(): { label: string; value: string }[];
  link(name: LinkName): string | null;
  open(url: string): void;
  /** The latest simulation snapshot, and whether the console is on screen and stepping. */
  sim(): { snapshot: SimDetail; awake: boolean };
  /** Goes to the recovery console itself and brings its controls into view, clear of the shell. */
  showConsole(): void;
  /** What the real toggle would do next: 'up' means the service is up and can be cut. */
  outage(): 'up' | 'down' | null;
  toggleOutage(): void;
  rateRange(): [min: number, max: number] | null;
  /** Sets the real fader; returns its readout ("12 events/s"). */
  setRate(n: number): string | null;
  resetSim(): boolean;
  /** Whether the page is in full motion, and a way to change it (the page reloads into it). */
  motion(): 'full' | 'reduced';
  setMotion(choice: 'full' | 'reduced'): void;
  clear(): void;
  close(): void;
}

/** A paragraph as `cat` weighs it. */
export interface Para {
  text: string;
  /** A live region (a control's readout), or anything hidden: never a section's own words. */
  skip?: boolean;
}

/** A section's lede: its first paragraph of real prose, in document order. */
export function ledeOf(paras: Para[]): string {
  return paras.find((p) => !p.skip && p.text.length > 40)?.text ?? '';
}

// ------------------------------------------------------------------ commands

type ArgKind = 'place' | 'part' | 'link' | 'rate';

interface Command {
  name: string;
  aliases?: string[];
  arg?: ArgKind;
  /** How it is listed by `help`; commands that share a line leave it out. */
  help?: [usage: string, about: string];
  run(args: string[], env: Env): Line[];
}

const PARTS: Station[] = ['pipeline', 'recovery', 'registry', 'duplicates', 'speed', 'about', 'contact'];
const LINKS: LinkName[] = ['linkedin', 'github', 'source'];
const list = (names: readonly string[]) => (names.length > 1 ? `${names.slice(0, -1).join(', ')} or ${names.at(-1)}` : names[0] ?? '');
// No lookbehind: Safari before 16.4 rejects one when it parses the bundle.
const sentences = (text: string, n: number) => text.replace(/([.!?])\s+/g, '$1\n').split('\n').slice(0, n).join(' ');

function travel(env: Env, to: Station, verb: string): Line[] {
  if (to === env.station()) return [dim(`${verb}: already at ${PATHS[to]}`)];
  env.travel(to);
  return [dim(PATHS[to])];
}

function cd(args: string[], env: Env, verb: string): Line[] {
  if (args.length > 1) return [fail(`${verb}: one place at a time. Try ${verb} ${args[0]}.`)];
  const r = resolveStation(args[0] ?? '~', env.station(), env.previous());
  if (r.ok) return travel(env, r.station, verb);
  if (r.reason === 'root') return [fail(`${verb}: ~ is the top. Try ls.`)];
  if (r.reason === 'no-previous') return [fail(`${verb}: no earlier place yet. Try ls.`)];
  if (r.reason === 'ambiguous') {
    // A directory that holds several stations (cd kleros): go to the first, name the rest.
    const dir = (args[0] ?? '').toLowerCase().replace(/^~\//, '').replace(/\/+$/, '');
    if (r.matches.every((s) => PATHS[s].split('/').includes(dir))) {
      const [first, ...rest] = r.matches;
      return [...travel(env, first, verb), dim(`Also in ${dir}: ${list(rest)}.`)];
    }
    return [fail(`${verb}: ${args[0]} matches ${r.matches.length} stations. Try ${list(r.matches)}.`)];
  }
  return [fail(`${verb}: no such station: ${args[0]}. Try ls.`)];
}

function step(env: Env, by: 1 | -1, verb: string): Line[] {
  const to = STATION_ORDER[STATION_ORDER.indexOf(env.station()) + by];
  if (!to) return [fail(by > 0 ? `${verb}: ${PATHS[env.station()]} is the last station. Try top.` : `${verb}: ~ is the first station. Try next.`)];
  return travel(env, to, verb);
}

function history(env: Env): Line[] {
  const roles = [...env.roles()].sort((a, b) => b.since.localeCompare(a.since));
  if (!roles.length) return [fail('history: no roles on this page.')];
  return table(roles.map((r) => [r.when, `${r.company}, ${r.role}`]));
}

function cat(args: string[], env: Env): Line[] {
  if (!args.length) return [fail('cat: which section? Try cat about.')];
  const name = args[0].toLowerCase();
  if (!isStation(name)) return [fail(`cat: no such section: ${args[0]}. Try ${list(PARTS)}.`)];
  if (name === 'experience') return history(env);
  const part = env.section(name);
  if (!part || !(part.title || part.lede)) return [fail(`cat: nothing to read in ${name}.`)];
  return [part.title && dim(part.title), part.lede && say(part.lede)].filter((l): l is Line => !!l);
}

function status(env: Env): Line[] {
  const { snapshot: s, awake } = env.sim();
  if (!s) return [dim('status: the recovery console is asleep. It only runs while it is on screen. Try cd recovery.')];
  const tone: TermTone = awake ? 'live' : 'text';
  const lost = s.received - s.processed - s.queued - s.inFlight;
  const probe = s.breaker === 'open' && s.probeCountdown > 0 ? `, probe in ${(s.probeCountdown / 1000).toFixed(1)} s` : '';
  const rows = table([
    ['breaker', s.breaker + probe, s.breaker === 'open' ? 'alert' : tone],
    ['loyalty', s.downstreamUp ? 'up' : 'down', s.downstreamUp ? tone : 'alert'],
    ['outbox', `${s.queued.toLocaleString('en')} waiting`, tone],
    ['in flight', String(s.inFlight), tone],
    ['delivered', s.processed.toLocaleString('en'), tone],
    ['lost', lost.toLocaleString('en'), lost ? 'alert' : tone],
    ['p95', s.p95 ? `${(s.p95 / 1000).toFixed(2)} s` : 'no samples yet', tone],
    ['throughput', `${Math.round(s.throughput)}/s`, tone],
  ]);
  return awake ? rows : [dim('The console is asleep. Last reading:'), ...rows, dim('cd recovery wakes it.')];
}

function outage(env: Env, want: 'down' | 'up', verb: string): Line[] {
  const now = env.outage();
  if (!now) return [fail(`${verb}: the recovery console is not on this page.`)];
  if (now === want) return [fail(want === 'down' ? 'cut: loyalty is already down. Try restore.' : 'restore: loyalty is already up. Try cut.')];
  env.showConsole();
  env.toggleOutage();
  return want === 'down'
    ? [fail('Loyalty cut. Events wait in the outbox.'), dim('status prints the numbers. restore brings it back.')]
    : [say('Loyalty restored. The backlog drains now.', 'live'), dim('status prints the numbers.')];
}

function rate(args: string[], env: Env): Line[] {
  const range = env.rateRange();
  if (!range) return [fail('rate: the recovery console is not on this page.')];
  const [min, max] = range;
  const n = Number(args[0]);
  if (!args.length || !/^\d+$/.test(args[0])) return [fail(`rate: give a whole number from ${min} to ${max}. Try rate ${max - 2}.`)];
  if (n < min || n > max) return [fail(`rate: ${n} is outside ${min} to ${max}. Try rate ${n < min ? min : max}.`)];
  return [say(`Traffic set to ${env.setRate(n) ?? `${n} events/s`}.`, 'live')];
}

function open(args: string[], env: Env): Line[] {
  if (!args.length) return [fail(`open: which link? Try ${list(LINKS)}.`)];
  const name = args[0].toLowerCase() as LinkName;
  if (!LINKS.includes(name)) return [fail(`open: no such link: ${args[0]}. Try ${list(LINKS)}.`)];
  const url = env.link(name);
  if (!url) return [fail(`open: no ${name} link on this page.`)];
  env.open(url);
  return [dim(`Opening ${url} in a new tab.`)];
}

export const COMMANDS: Command[] = [
  { name: 'help', help: ['help', 'this list'], run: () => table(COMMANDS.flatMap((c) => (c.help ? [[c.help[0], c.help[1], 'dim'] as [string, string, TermTone]] : [])), 'text') },
  {
    name: 'ls',
    help: ['ls', 'stations, as paths'],
    run: (_, env) => STATION_ORDER.map((s) => say(PATHS[s], s === env.station() ? 'live' : 'text')),
  },
  { name: 'cd', aliases: ['goto'], arg: 'place', help: ['cd <place>', 'go there, or use goto'], run: (args, env) => cd(args, env, 'cd') },
  { name: 'next', help: ['next, prev', 'one station on, or back'], run: (_, env) => step(env, 1, 'next') },
  { name: 'prev', run: (_, env) => step(env, -1, 'prev') },
  { name: 'top', help: ['top', 'back to the start'], run: (_, env) => travel(env, 'hero', 'top') },
  { name: 'pwd', help: ['pwd', 'where you are'], run: (_, env) => [say(PATHS[env.station()])] },
  {
    name: 'whoami',
    help: ['whoami', 'who built this'],
    run: (_, env) => {
      const me = env.whoami();
      if (!me) return [fail('whoami: no introduction on this page.')];
      const head = [me.name, me.role].filter(Boolean).map((t) => t.replace(/\.$/, '')).join('. ');
      return [head && dim(`${head}.`), me.intro && say(sentences(me.intro, 2))].filter((l): l is Line => !!l);
    },
  },
  { name: 'cat', arg: 'part', help: ['cat <part>', "a section's first lines"], run: cat },
  { name: 'history', aliases: ['log'], help: ['history', 'roles, newest first'], run: (_, env) => history(env) },
  {
    name: 'stack',
    help: ['stack', 'languages and systems'],
    run: (_, env) => {
      const rows = env.facts().filter((f) => /^(languages|systems)$/i.test(f.label));
      return rows.length ? table(rows.map((f) => [f.label, f.value])) : [fail('stack: no languages or systems listed on this page.')];
    },
  },
  { name: 'status', help: ['status', 'recovery console, live'], run: (_, env) => status(env) },
  { name: 'cut', help: ['cut, restore', 'loyalty down, back up'], run: (_, env) => outage(env, 'down', 'cut') },
  { name: 'restore', run: (_, env) => outage(env, 'up', 'restore') },
  { name: 'rate', arg: 'rate', help: ['rate <3-14>', 'traffic, events a second'], run: rate },
  {
    name: 'reset',
    help: ['reset', 'restart the simulation'],
    run: (_, env) => (env.resetSim() ? [say('Simulation reset. Loyalty up, outbox empty.', 'live')] : [fail('reset: the recovery console is not on this page.')]),
  },
  { name: 'open', arg: 'link', help: ['open <link>', 'linkedin, github, source'], run: open },
  { name: 'contact', run: (_, env) => [...travel(env, 'contact', 'contact'), dim('open linkedin or open github reaches me.')] },
  {
    name: 'motion',
    help: ['motion', 'on or off: full or calm'],
    run: (args, env) => {
      const want = args[0]?.toLowerCase();
      if (!want) return [say(`Motion is ${env.motion() === 'full' ? 'on' : 'reduced'}. Type motion ${env.motion() === 'full' ? 'off' : 'on'} to change it.`)];
      if (!['on', 'off', 'full', 'reduced'].includes(want)) return [fail(`motion: "${args[0]}" is not a setting. Type motion on or motion off.`)];
      const choice = want === 'on' || want === 'full' ? 'full' : 'reduced';
      if (choice === env.motion()) return [say(`Motion is already ${choice === 'full' ? 'on' : 'reduced'}.`)];
      env.setMotion(choice);
      return [say(choice === 'full' ? 'Motion on. Reloading here.' : 'Motion reduced. Reloading here.', 'live')];
    },
  },
  {
    name: 'clear',
    help: ['clear', 'empty the scrollback'],
    run: (_, env) => {
      env.clear();
      return [];
    },
  },
  {
    name: 'exit',
    help: ['exit', 'close the shell'],
    run: (_, env) => {
      env.close();
      return [];
    },
  },
];

/** Not listed, not completed: what an engineer types to see what happens. */
const DRY: Record<string, (args: string[]) => string> = {
  sudo: () => 'sudo: no. Everything here is read-only except the breaker.',
  rm: () => 'rm: refused. The outbox is durable, and so is this page.',
};

const NAMES = COMMANDS.flatMap((c) => [c.name, ...(c.aliases ?? [])]);
const lookup = (name: string) => COMMANDS.find((c) => c.name === name || c.aliases?.includes(name));

export interface Parsed {
  name: string;
  args: string[];
}

/** Splits a line into a lowercased command name and its arguments; null for a blank line. */
export function parse(line: string): Parsed | null {
  const [name, ...args] = line.trim().split(/\s+/).filter(Boolean);
  return name ? { name: name.toLowerCase(), args } : null;
}

/** Edits between two words, counting a swap of neighbours as one. */
export function distance(a: string, b: string): number {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array<number>(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
    }
  }
  return d[a.length][b.length];
}

/** The command a mistyped name most likely meant, or null when nothing is close. */
export function nearest(name: string): string | null {
  const n = name.toLowerCase();
  if (n.length < 2) return null;
  const starts = NAMES.filter((c) => c.startsWith(n));
  if (n.length >= 3 && starts.length === 1) return starts[0];
  const limit = n.length <= 4 ? 1 : 2;
  let best: string | null = null;
  let bestD = limit + 1;
  for (const c of NAMES) {
    const d = distance(n, c);
    if (d < bestD) [best, bestD] = [c, d];
  }
  return best;
}

/** Runs one line. Side effects go through `env`; what to print comes back. */
export function execute(line: string, env: Env): Line[] {
  const p = parse(line);
  if (!p) return [];
  const command = lookup(p.name);
  if (command) return command.run(p.args, env);
  if (Object.hasOwn(DRY, p.name)) return [dim(DRY[p.name](p.args))];
  const near = nearest(p.name);
  return [fail(near ? `command not found: ${p.name}. Did you mean ${near}?` : `command not found: ${p.name}. Try help.`)];
}

// ------------------------------------------------------------------ completion

export interface Context {
  station: Station;
  /** Whether the loyalty service is cut, when the console can say. */
  down?: boolean;
  rates?: [min: number, max: number];
}

export interface Completion {
  /** Where the word being completed starts in the line. */
  start: number;
  candidates: string[];
  /** The command the candidates are arguments of; empty when they are commands. */
  command: string;
}

const takesArg = (name: string) => !!lookup(name)?.arg;

function argCandidates(kind: ArgKind, word: string, ctx: Context): string[] {
  const starts = (names: readonly string[]) => names.filter((n) => n.startsWith(word));
  switch (kind) {
    case 'place': {
      if (word.startsWith('~')) return starts(STATION_ORDER.map((s) => PATHS[s]));
      const names = STATION_ORDER.filter((s) => s !== ctx.station);
      if (!word) return names;
      const tails = names.map((s) => PATHS[s].split('/').at(-1) ?? '').filter((t) => t !== '~');
      return [...new Set([...starts(names), ...starts(tails), ...starts(['..'])])];
    }
    case 'part':
      return starts(PARTS);
    case 'link':
      return starts(LINKS);
    case 'rate': {
      const [min, max] = ctx.rates ?? [3, 14];
      return starts(Array.from({ length: max - min + 1 }, (_, i) => String(min + i)));
    }
  }
}

/** What Tab offers for a line: commands for the first word, that command's arguments after it. */
export function complete(line: string, ctx: Context): Completion {
  const lead = line.length - line.trimStart().length;
  const body = line.slice(lead).toLowerCase();
  const space = body.search(/\s/);
  if (space < 0) return { start: lead, command: '', candidates: body ? NAMES.filter((n) => n.startsWith(body)) : defaults(ctx) };
  const command = body.slice(0, space);
  const rest = body.slice(space);
  const word = rest.trimStart();
  const kind = lookup(command)?.arg;
  if (!kind || /\s/.test(word)) return { start: line.length, command, candidates: [] };
  return { start: line.length - word.length, command, candidates: argCandidates(kind, word, ctx) };
}

/** The commands offered before anything is typed. */
function defaults(ctx: Context): string[] {
  const last = ctx.station === STATION_ORDER.at(-1);
  return ['help', 'ls', 'cd', last ? 'top' : 'next', 'cat', 'whoami', 'history', 'status', ctx.down ? 'restore' : 'cut', 'open'];
}

/** The longest start every candidate shares. */
export function commonPrefix(words: string[]): string {
  if (!words.length) return '';
  let end = words[0].length;
  for (const w of words) {
    let i = 0;
    while (i < end && w[i] === words[0][i]) i++;
    end = i;
  }
  return words[0].slice(0, end);
}

/** The line with one candidate filled in; a command that wants an argument gets its space. */
export function applyCompletion(line: string, c: Completion, candidate: string): string {
  return line.slice(0, c.start) + candidate + (!c.command && takesArg(candidate) ? ' ' : '');
}

/**
 * One press of Tab on a line: the line it becomes, and whether further presses cycle through
 * the candidates. Null when Tab has nothing to add (no candidates, or the word is already
 * complete), so the key can go on to the next control.
 */
export function tabStep(line: string, c: Completion): { line: string; cycles: boolean } | null {
  if (!line.trim() || !c.candidates.length) return null;
  if (c.candidates.length === 1) {
    const filled = applyCompletion(line, c, c.candidates[0]);
    return filled === line ? null : { line: filled, cycles: false };
  }
  const shared = commonPrefix(c.candidates);
  if (shared.length > line.length - c.start) return { line: line.slice(0, c.start) + shared, cycles: false };
  return { line: applyCompletion(line, c, c.candidates[0]), cycles: true };
}

export interface Suggestion {
  label: string;
  /** The whole line this suggestion stands for. */
  line: string;
  /** Run it on tap; otherwise it is filled in and its arguments are offered next. */
  run: boolean;
}

/** The tappable row under the scrollback: the same candidates Tab would offer. */
export function suggest(line: string, ctx: Context): Suggestion[] {
  const c = complete(line, ctx);
  return c.candidates.map((label) => ({ label, line: applyCompletion(line, c, label), run: !!c.command || !takesArg(label) }));
}

// ------------------------------------------------------------------ the page side

const FOLD_MS = 200;
const BOOT_ROWS = 4;
const SCROLLBACK = 400;

function mount() {
  const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, text?: string) => {
    const node = document.createElement(tag);
    node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const read = (node: Element | null | undefined) => (node?.textContent ?? '').replace(/\s+/g, ' ').trim();
  const q = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel);
  const sectionOf = (station: Station) => q(`section[data-station="${station}"]`);

  // ---------------------------------------------------------------- structure

  const root = el('div', 'sh');
  root.dataset.shell = '';

  const panel = el('div', 'sh__panel');
  panel.id = 'sh-panel';
  panel.tabIndex = -1;
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-label', 'Shell');
  panel.dataset.lenisPrevent = '';

  const log = el('div', 'sh__log');
  log.tabIndex = 0;
  log.setAttribute('role', 'log');
  log.setAttribute('aria-live', 'polite');
  log.setAttribute('aria-label', 'Shell output');
  // Lines leaving under the top edge fade out; at the top of the scrollback nothing does. And
  // while the newest line is in view it stays in view, whatever resizes the sheet.
  let pinned = true;
  let logHeight = 0; // as the last resize left it: mid-resize, the live height says nothing about the reader
  log.addEventListener(
    'scroll',
    () => {
      pinned = log.scrollHeight - logHeight - log.scrollTop < 4;
      log.classList.toggle('is-clipped', log.scrollTop > 1);
    },
    { passive: true },
  );
  new ResizeObserver(() => {
    if (pinned) log.scrollTop = log.scrollHeight;
    logHeight = log.clientHeight;
  }).observe(log);

  const hints = el('div', 'sh__hints');
  hints.setAttribute('role', 'group');
  hints.setAttribute('aria-label', 'Commands you can tap');

  const form = el('form', 'sh__line');
  const prompt = el('span', 'sh__prompt');
  prompt.setAttribute('aria-hidden', 'true');
  const input = el('input', 'sh__input');
  input.type = 'text';
  input.id = 'sh-input';
  input.setAttribute('aria-label', 'Shell command');
  input.setAttribute('aria-description', 'Tab completes a command. Escape closes the shell.');
  input.maxLength = 240;
  input.autocomplete = 'off';
  input.autocapitalize = 'off';
  input.spellcheck = false;
  input.setAttribute('autocorrect', 'off');
  input.enterKeyHint = 'go';
  const closeKey = el('button', 'sh__close');
  closeKey.type = 'button';
  closeKey.setAttribute('aria-label', 'Close the shell');
  closeKey.append(el('span', 'sh__close-key', 'esc'), el('span', 'sh__close-word', 'close'));
  const fpsOpen = el('span', 'sh__fps');
  fpsOpen.hidden = true;
  form.append(prompt, input, closeKey);
  const tray = el('div', 'sh__tray');
  tray.append(hints, fpsOpen);
  panel.append(log, tray, form);

  const dock = el('div', 'sh__dock');
  const boot = el('div', 'sh__boot');
  boot.setAttribute('aria-hidden', 'true');
  boot.hidden = true;
  const bootRows = el('ol', 'sh__boot-rows');
  boot.append(bootRows);

  /** A resting status line: the prompt, the `/` hint and a slot for the newest boot step. */
  function statusKey(cls: string) {
    const key = el('button', cls);
    key.type = 'button';
    key.setAttribute('aria-controls', panel.id);
    key.setAttribute('aria-expanded', 'false');
    key.setAttribute('aria-keyshortcuts', '/');
    const where = el('span', 'sh__prompt');
    const tip = el('span', 'sh__tip');
    tip.append(el('span', 'sh__tip-word', 'press '), el('kbd', 'sh__slash', '/'), el('span', 'sh__tip-word', ' for a shell'));
    const now = el('span', 'sh__now');
    now.hidden = true;
    const count = el('span', 'sh__count');
    const mini = el('span', 'sh__mini', '~$');
    mini.append(el('span', 'sh__mini-word', ' shell'));
    key.append(count, where, el('span', 'sh__cursor'), mini, tip, now);
    key.addEventListener('click', (e) => open(!byTouch(e)));
    return { key, where, tip, now, count };
  }
  // At the bottom of the screen (a prompt key on phones), and on wide screens in the masthead
  // instead, beside the name, so nothing of the shell rests on the page's words.
  const bar = statusKey('sh__status');
  const top = statusKey('sh__mast');
  const lines = [bar, top];
  const fps = el('span', 'sh__fps');
  fps.hidden = true;
  bar.key.append(fps);
  dock.append(boot, bar.key);

  root.append(panel, dock);
  document.body.append(root);
  const masthead = q('header.masthead');
  if (masthead) {
    masthead.insertBefore(top.key, q('nav', masthead));
    root.dataset.mast = '';
  }

  // ---------------------------------------------------------------- where you are

  /** A deep path as its last directory, for narrow screens. */
  const shortPath = (path: string) => (path.split('/').length > 2 ? `…/${path.split('/').at(-1)}` : path);

  let cwd: Station = current();
  let previous: Station | null = null;
  let heading: Station | null = null; // a journey in progress: stations passed on the way are not arrivals
  let moved = false; // the shell has taken the reader somewhere since it was opened
  let headingTimer = 0;

  function renderPrompt() {
    const path = PATHS[cwd];
    const short = shortPath(path);
    // The company a station belongs to (the first directory of a deep path) reads in brass.
    const [, company, ...rest] = path.split('/');
    for (const target of [prompt, bar.where, top.where]) {
      const full = el('span', 'sh__cwd');
      if (rest.length) full.append('~/', el('span', 'sh__co', company), `/${rest.join('/')}`);
      else full.textContent = path;
      target.replaceChildren(el('span', 'sh__who', 'madhur@prod:'), full, el('span', 'sh__cwd-short', short), el('span', 'sh__dollar', '$'));
    }
    const at = `${STATION_ORDER.indexOf(cwd) + 1}/${STATION_ORDER.length}`;
    for (const { count } of lines) count.textContent = at;
    // Beside the line being typed, a deep path leaves no room for the host as well.
    prompt.classList.toggle('is-deep', path.length > 30);
    for (const { key } of lines) key.setAttribute('aria-label', `Open the shell. You are in ${path}, station ${STATION_ORDER.indexOf(cwd) + 1} of ${STATION_ORDER.length}`);
    root.dataset.at = cwd;
    fitMast();
    fitPanel();
  }

  /**
   * The masthead line gives way to the navigation: first the head of the path (an ellipsis
   * stands for it), then the host, then the words of the hint.
   */
  function fitMast() {
    const { key } = top;
    const steps = ['is-tight', 'is-tighter', 'is-tightest'];
    key.classList.remove(...steps);
    for (const cls of steps) {
      if (key.scrollWidth <= key.clientWidth) return; // also when it is not shown: both are 0
      key.classList.add(cls);
    }
  }
  window.addEventListener('resize', fitMast);
  document.fonts?.ready.then(fitMast);

  onStation((station) => {
    if (heading && station !== heading) return;
    heading = null;
    if (station === cwd) return;
    cwd = station;
    renderPrompt();
    if (!hints.contains(document.activeElement)) renderHints();
  });

  // ---------------------------------------------------------------- printing

  function mirror(line: Line) {
    const tone = mirrorTone(line);
    for (const text of toMirror(line)) publishTerm({ kind: 'line', text, tone });
  }

  function row(line: Line) {
    const node = el('div', 'sh__ln');
    node.dataset.tone = line.tone;
    if (line.key === undefined) {
      node.textContent = line.text;
      return node;
    }
    const pad = line.pad ?? line.key.length + 2;
    const key = el('span', 'sh__k', line.key.padEnd(pad));
    key.dataset.tone = line.keyTone ?? 'dim';
    node.style.setProperty('--pad', `${pad}ch`);
    node.classList.add('sh__ln--row');
    node.append(key, line.text);
    return node;
  }

  function print(lines: Line[]) {
    for (const line of lines) {
      log.append(row(line));
      mirror(line);
    }
    while (log.childElementCount > SCROLLBACK) log.firstElementChild?.remove();
    log.scrollTop = log.scrollHeight;
  }

  function echo(line: string) {
    const node = el('div', 'sh__ln sh__echo');
    const path = PATHS[cwd];
    const at = el('span', 'sh__echo-at');
    at.append(el('span', 'sh__cwd', path), el('span', 'sh__cwd-short', shortPath(path)), '$ ');
    node.append(at, line);
    log.append(node);
    for (const text of wrap(`$ ${line}`)) publishTerm({ kind: 'line', text, tone: 'text' });
  }

  // ---------------------------------------------------------------- the recovery console

  let snapshot: SimDetail = null;
  window.addEventListener(SIM_EVENT, (e) => {
    snapshot = (e as CustomEvent<SimDetail>).detail;
  });
  const consoleEl = q('[data-console]');
  const toggle = q<HTMLButtonElement>('[data-sim-toggle]');
  const controls = toggle?.closest<HTMLElement>('.console__controls') ?? toggle;
  const plate = consoleEl ? q('.console__plate', consoleEl) : null;
  const rateInput = q<HTMLInputElement>('[data-sim-rate]');
  const outageNow = (): 'up' | 'down' | null => {
    const label = read(toggle).toLowerCase();
    return label.startsWith('cut') ? 'up' : label.startsWith('restore') ? 'down' : null;
  };
  const rateRange = (): [number, number] | null => (rateInput ? [Number(rateInput.min), Number(rateInput.max)] : null);
  const context = (): Context => ({ station: cwd, down: outageNow() === 'down', rates: rateRange() ?? undefined });

  // ---------------------------------------------------------------- env

  /** The shell is taking the reader to a station; the page reports the arrival. */
  function depart(to: Station) {
    previous = cwd;
    cwd = to;
    heading = to;
    moved = true;
    window.clearTimeout(headingTimer);
    // If the page never reports the arrival (an interrupted glide), fall back to where it is.
    headingTimer = window.setTimeout(() => {
      heading = null;
      if (cwd !== current()) {
        cwd = current();
        renderPrompt();
        if (!hints.contains(document.activeElement)) renderHints();
      }
    }, 3000);
    renderPrompt();
  }

  const env: Env = {
    motion: () => (document.documentElement.dataset.motion === 'full' ? 'full' : 'reduced'),
    setMotion: (choice) => window.setTimeout(() => chooseMotion(choice), 350),
    station: () => cwd,
    previous: () => previous,
    travel(to) {
      depart(to);
      // Arriving at the recovery station, the page may be nudged so the switch is not under
      // the sheet (settle).
      want = to === 'recovery' ? 'controls' : null;
      goTo(to);
      capSoon();
    },
    showConsole() {
      if (cwd !== 'recovery') depart('recovery');
      want = 'console';
      raiseConsole();
      capSoon();
    },
    whoami() {
      const hero = sectionOf('hero');
      return hero ? { name: read(q('h1', hero)), role: read(q('.hero__role', hero)), intro: read(q('.hero__intro', hero)) } : null;
    },
    section(station) {
      const section = sectionOf(station);
      if (!section) return null;
      const title = q('h1, h2', section);
      const paras = [...section.querySelectorAll('p')].map((p) => ({ text: read(p), skip: !!p.closest('[aria-live], [role="status"], [aria-hidden="true"], [hidden]') }));
      return { title: read(title), lede: ledeOf(paras) };
    },
    roles: () =>
      [...document.querySelectorAll('.roles li')].map((li) => {
        const when = q('.roles__when', li)?.cloneNode(true) as HTMLElement | undefined;
        when?.querySelectorAll('span').forEach((place) => place.remove());
        return { when: read(when), since: q('time', li)?.getAttribute('datetime') ?? '', company: read(q('h3', li)), role: read(q('.roles__what', li)) };
      }),
    facts: () => [...document.querySelectorAll('.facts > div')].map((d) => ({ label: read(q('dt', d)), value: read(q('dd', d)) })),
    link(name) {
      const hrefs = [...document.querySelectorAll<HTMLAnchorElement>('main a[href^="http"]')].map((a) => a.href);
      const parts = (href: string) => new URL(href).pathname.split('/').filter(Boolean).length;
      if (name === 'linkedin') return hrefs.find((href) => /(^|\.)linkedin\.com$/.test(new URL(href).hostname)) ?? null;
      const github = hrefs.filter((href) => new URL(href).hostname === 'github.com');
      return github.find((href) => (name === 'github' ? parts(href) === 1 : parts(href) > 1)) ?? null;
    },
    open: (url) => void window.open(url, '_blank', 'noopener'),
    sim() {
      const box = consoleEl?.getBoundingClientRect();
      return { snapshot, awake: !!box && !document.hidden && box.bottom > 0 && box.top < window.innerHeight };
    },
    outage: outageNow,
    toggleOutage: () => toggle?.click(),
    rateRange,
    setRate(n) {
      if (!rateInput) return null;
      rateInput.value = String(n);
      rateInput.dispatchEvent(new Event('input', { bubbles: true }));
      rateInput.dispatchEvent(new Event('change', { bubbles: true }));
      return read(q('[data-sim-rate-out]')) || null;
    },
    resetSim() {
      const reset = q<HTMLButtonElement>('[data-sim-reset]');
      reset?.click();
      return !!reset;
    },
    clear() {
      log.replaceChildren();
      publishTerm({ kind: 'clear' });
    },
    close: () => close(),
  };

  // ---------------------------------------------------------------- input

  const past: string[] = [];
  let at = 0; // index into `past`; past.length is the line being written
  let draft = '';
  let cycle: { base: string; completion: Completion; i: number; filled: string } | null = null;

  function setInput(value: string) {
    input.value = value;
    input.setSelectionRange(value.length, value.length);
    publishTerm({ kind: 'input', text: value });
  }

  function renderHints() {
    const base = cycle ? cycle.base : input.value;
    const items = suggest(base, context());
    const only = items.length === 1 && complete(base, context()).start < base.length;
    const pinned = log.scrollHeight - log.clientHeight - log.scrollTop < 4;
    hints.replaceChildren(
      ...items.map((s, i) => {
        const b = el('button', 'sh__hint', s.label);
        b.type = 'button';
        b.dataset.line = s.line;
        if (s.run) b.dataset.run = '';
        if (cycle ? i === cycle.i : only) b.classList.add('is-active');
        return b;
      }),
    );
    // The row may change height; the newest line stays in view.
    if (pinned) log.scrollTop = log.scrollHeight;
  }

  function submit(line: string) {
    cycle = null;
    if (!line.trim()) return;
    echo(line.trim());
    if (past.at(-1) !== line.trim()) past.push(line.trim());
    at = past.length;
    draft = '';
    setInput('');
    print(execute(line, env));
    log.scrollTop = log.scrollHeight;
    renderHints();
  }

  function tab(): boolean {
    if (cycle && input.value === cycle.filled) {
      cycle.i = (cycle.i + 1) % cycle.completion.candidates.length;
      cycle.filled = applyCompletion(cycle.base, cycle.completion, cycle.completion.candidates[cycle.i]);
      setInput(cycle.filled);
      renderHints();
      return true;
    }
    cycle = null;
    const line = input.value;
    const c = complete(line, context());
    const step = tabStep(line, c);
    // Nothing to add: Tab goes on to the next control instead of being swallowed.
    if (!step) return false;
    if (step.cycles) cycle = { base: line, completion: c, i: 0, filled: step.line };
    setInput(step.line);
    renderHints();
    return true;
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    submit(input.value);
  });

  input.addEventListener('input', () => {
    cycle = null;
    at = past.length;
    publishTerm({ kind: 'input', text: input.value });
    renderHints();
  });

  input.addEventListener('keydown', (e) => {
    if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'Tab' && !e.shiftKey) {
      if (tab()) e.preventDefault();
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      const to = at + (e.key === 'ArrowUp' ? -1 : 1);
      if (to < 0 || to > past.length) return;
      e.preventDefault();
      if (at === past.length) draft = input.value;
      at = to;
      cycle = null;
      setInput(at === past.length ? draft : past[at]);
      renderHints();
    }
  });

  const byTouch = (e: Event) => (e as PointerEvent).pointerType === 'touch' || ((e as PointerEvent).pointerType === undefined && matchMedia('(pointer: coarse)').matches);

  hints.addEventListener('click', (e) => {
    const b = (e.target as Element).closest<HTMLButtonElement>('.sh__hint');
    if (!b) return;
    const line = b.dataset.line ?? '';
    if ('run' in b.dataset) submit(line);
    else {
      cycle = null;
      setInput(line);
      renderHints();
    }
    // A finger keeps the keyboard down: the next choice is on the row too. (`exit` has closed
    // the sheet by now, and put focus back where it belongs.)
    if (isOpen) (byTouch(e) ? panel : input).focus({ preventScroll: true });
  });

  // Anywhere on the sheet that is not a control or selectable text puts the caret in the line.
  form.addEventListener('click', (e) => e.target !== closeKey && !closeKey.contains(e.target as Node) && input.focus({ preventScroll: true }));

  // ---------------------------------------------------------------- open and close

  let isOpen = false;
  let opener: HTMLElement | null = null;
  let greeted = false;

  // At the recovery station the sheet and the console share the left of the screen. The sheet
  // stops short of the console: of its schematic when there is room, of its controls at least.
  // `cut` and `restore` bring the console up under the masthead first; a journey that ends at
  // the station nudges the page just enough to clear the switch.

  /** The least the sheet can be: the line, the suggestions and a few lines of scrollback. */
  const floor = () => tray.offsetHeight + form.offsetHeight + 84;
  /** Room for the sheet under a part of the console, or -1 when that part is not behind it. */
  function roomUnder(part: Element | null) {
    if (!part) return -1;
    const sheet = root.getBoundingClientRect();
    const box = part.getBoundingClientRect();
    const behind = box.bottom > 0 && box.bottom < sheet.bottom && box.left < sheet.right && box.right > sheet.left;
    return behind ? Math.round(sheet.bottom - box.bottom - 12) : -1;
  }

  function fitPanel() {
    let cap = 0;
    if (isOpen && cwd === 'recovery') {
      const least = floor();
      const room = [roomUnder(plate), roomUnder(controls)].find((r) => r >= least);
      cap = room ?? (roomUnder(controls) >= 0 ? least : 0);
    }
    if (cap) root.style.setProperty('--sh-cap', `${cap}px`);
    else root.style.removeProperty('--sh-cap');
  }

  const smooth = (): ScrollBehavior => (document.documentElement.dataset.motion !== 'full' ? 'auto' : 'smooth');
  const raiseConsole = () => consoleEl?.scrollIntoView({ block: 'start', behavior: smooth() });
  let want: 'console' | 'controls' | null = null;

  /** The page has come to rest: finish what the journey asked for, then size the sheet. */
  function settle() {
    const goal = want;
    want = null;
    if (isOpen && cwd === 'recovery' && goal && consoleEl) {
      const pad = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
      if (goal === 'console') {
        // Asked for while a glide was still running, which then won: ask again.
        if (Math.abs(consoleEl.getBoundingClientRect().top - pad) > 24) raiseConsole();
      } else {
        const room = roomUnder(controls);
        const short = floor() - room;
        if (room >= 0 && short > 0) window.scrollBy({ top: short, behavior: smooth() });
      }
    }
    fitPanel();
  }
  let capTimer = 0;
  const capSoon = () => {
    window.clearTimeout(capTimer);
    capTimer = window.setTimeout(settle, 140);
  };

  function open(focusInput = true) {
    if (!isOpen) {
      isOpen = true;
      moved = false;
      opener = document.activeElement instanceof HTMLElement && document.activeElement !== document.body ? document.activeElement : null;
      foldBoot(true);
      root.dataset.open = '';
      for (const { key } of lines) key.setAttribute('aria-expanded', 'true');
      if (!greeted) {
        greeted = true;
        print([dim('help lists the commands. Tab completes, or pick one below.')]);
      }
      renderHints();
      log.scrollTop = log.scrollHeight;
      // Narrow screens: the sheet takes the lower half, so the numbers it changes come up.
      if (cwd === 'recovery' && window.innerWidth < 960) q('.tally')?.scrollIntoView({ block: 'start', behavior: smooth() });
      fitPanel();
      window.addEventListener('scroll', capSoon, { passive: true });
      window.addEventListener('resize', capSoon);
    }
    (focusInput ? input : panel).focus({ preventScroll: true });
  }

  function close() {
    if (!isOpen) return;
    isOpen = false;
    delete root.dataset.open;
    for (const { key } of lines) key.setAttribute('aria-expanded', 'false');
    window.removeEventListener('scroll', capSoon);
    window.removeEventListener('resize', capSoon);
    window.clearTimeout(capTimer);
    want = null;
    if (root.contains(document.activeElement)) {
      // After a journey the reader is somewhere else: focus goes to that station's heading, as
      // it does from the rail, and not back to where the shell was opened.
      const section = moved ? sectionOf(cwd) : null;
      const title = section && q('h1, h2', section);
      if (title) {
        title.tabIndex = -1;
        title.focus({ preventScroll: true });
      } else if (opener?.isConnected) opener.focus({ preventScroll: true });
      // Whatever could not take focus, it does not stay in a sheet that is about to be hidden.
      if (root.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
    }
    opener = null;
    moved = false;
  }

  closeKey.addEventListener('click', close);

  let opening = ''; // the key that opened the shell, until it is let go
  window.addEventListener('keyup', () => (opening = ''));
  // The page can ask for the shell: the console in the hero opens it, and prompts on the page
  // run a command in it (`workbench:shell` with `{ run?: string }`).
  window.addEventListener('workbench:shell', (e) => {
    const run = (e as CustomEvent<{ run?: string }>).detail?.run;
    open(!run);
    if (run) submit(run);
  });

  window.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
    // A held key opens the shell once; it does not go on to type into the line.
    if (e.repeat && e.key === opening) return e.preventDefault();
    if (e.key === 'Escape') {
      if (!isOpen) return;
      e.preventDefault();
      close();
      return;
    }
    if (e.repeat || (e.key !== '/' && e.key !== '`')) return;
    const t = e.target as HTMLElement | null;
    if (t?.closest?.('input, textarea, select, [contenteditable]:not([contenteditable="false"])')) return;
    e.preventDefault();
    opening = e.key;
    open();
  });

  // ---------------------------------------------------------------- boot log

  const pending = new Map<string, HTMLElement>();
  let bootDone = false;
  let worldUp = false;
  let bootTimer = 0;
  let noticeTimer = 0;

  /** The newest step on the status lines themselves, in place of the hint. */
  function stepOnLine(on: boolean, parts?: HTMLElement[], status = '') {
    for (const line of lines) {
      if (parts) {
        line.now.dataset.status = status;
        line.now.replaceChildren(...parts.map((part) => part.cloneNode(true)));
      }
      line.now.hidden = !on;
    }
    // The masthead line keeps its hint while the rows are showing at the bottom of the screen.
    top.tip.hidden = on;
    fitMast();
  }

  /**
   * Shows as many of the newest rows as fit without covering the hero's words and keys. With
   * no room for rows, the status line carries the newest step itself; with no room for that
   * either (a phone at the top of the page), the line stays as it is.
   */
  function fitBoot() {
    if (bootDone || isOpen) return;
    const rows = [...bootRows.children] as HTMLElement[];
    const keep = (q('.hero__body') ?? q('.hero__links'))?.getBoundingClientRect();
    const clear = () => {
      if (!keep) return true;
      const box = dock.getBoundingClientRect();
      // Nothing at the bottom of the screen (wide screens, where the line is in the masthead).
      if (!box.width || !box.height) return true;
      return box.top >= keep.bottom + 8 || box.bottom <= keep.top || box.left >= keep.right || box.right <= keep.left;
    };
    bar.tip.hidden = true;
    for (let shown = rows.length; shown >= 0; shown--) {
      rows.forEach((r, i) => (r.hidden = i < rows.length - shown));
      boot.hidden = shown === 0;
      stepOnLine(shown === 0 && rows.length > 0);
      if (clear()) return;
    }
    stepOnLine(false);
    bar.tip.hidden = false;
  }

  function foldBoot(now = false) {
    window.clearTimeout(bootTimer);
    if (bootDone) return;
    bootDone = true;
    window.removeEventListener('scroll', fitBoot);
    window.removeEventListener('resize', fitBoot);
    stepOnLine(false);
    bar.tip.hidden = false;
    if (now || boot.hidden) {
      boot.hidden = true;
      return;
    }
    boot.dataset.folded = '';
    const gone = () => (boot.hidden = true);
    boot.addEventListener('transitionend', gone, { once: true });
    window.setTimeout(gone, FOLD_MS + 60);
  }

  window.addEventListener(BOOT_EVENT, (e) => {
    const step = (e as CustomEvent<BootDetail>).detail;
    if (!step?.label) return;
    // The record: every finished step goes to the scrollback and the 3D console.
    if (step.status !== 'start') print([bootLine(step)]);
    if (bootDone) {
      // After the log has folded, bad news still has to be seen: a failed step, or the world
      // stopping (src/stage.ts), is held on the status line for a while.
      if (step.status !== 'fail' && !/^(world stopped|no webgl)/.test(step.label)) return;
      const state = step.status === 'fail' ? [el('span', 'sh__boot-state', 'fail')] : [];
      stepOnLine(true, [el('span', 'sh__boot-label', step.label), ...state], step.status);
      bar.tip.hidden = true;
      window.clearTimeout(noticeTimer);
      noticeTimer = window.setTimeout(() => {
        stepOnLine(false);
        bar.tip.hidden = false;
      }, 8000);
      return;
    }

    let item = pending.get(step.label);
    if (!item) {
      item = el('li', 'sh__boot-row');
      item.append(el('span', 'sh__boot-label', step.label), el('span', 'sh__boot-detail'), el('span', 'sh__boot-state'));
      pending.set(step.label, item);
      if (!bootRows.childElementCount) {
        window.addEventListener('scroll', fitBoot, { passive: true });
        window.addEventListener('resize', fitBoot);
      }
      bootRows.append(item);
    }
    // A step that outlasted the rows above it comes back to report how it ended.
    if (!item.isConnected) bootRows.append(item);
    while (bootRows.childElementCount > BOOT_ROWS) bootRows.firstElementChild?.remove();
    item.dataset.status = step.status;
    if (step.detail) (item.children[1] as HTMLElement).textContent = step.detail;
    (item.children[2] as HTMLElement).textContent = step.status === 'start' ? '' : step.status;
    if (step.status !== 'start') pending.delete(step.label);
    stepOnLine(!top.now.hidden, ([...item.children] as HTMLElement[]).filter((part) => part.textContent), step.status);
    fitBoot();

    // The world being up ends the log a beat later, whatever else is still arriving; until
    // then, six seconds of silence does.
    if (worldUp) return;
    worldUp = step.label === 'world' && step.status === 'ok';
    window.clearTimeout(bootTimer);
    bootTimer = window.setTimeout(foldBoot, worldUp ? 900 : 6000);
  });

  // The entry screen is the loading display; once the page is on stage this log has had its
  // say, whatever the renderer turned out to be.
  window.addEventListener('workbench:entered', () => window.setTimeout(foldBoot, 1500), { once: true });

  // ---------------------------------------------------------------- frame rate

  // On the status line only when it is worth reading at a glance; always in the open shell.
  let fpsAt = 0;
  window.addEventListener('workbench:stats', (e) => {
    const detail = (e as CustomEvent<{ fps: number; calls: number; triangles: number }>).detail;
    const now = performance.now();
    if (!detail || !Number.isFinite(detail.fps) || now - fpsAt < 500) return;
    fpsAt = now;
    fps.textContent = fpsOpen.textContent = `${Math.round(detail.fps)} fps`;
    fps.hidden = detail.fps < 30;
    fpsOpen.hidden = false;
  });

  // ---------------------------------------------------------------- staying out of the way

  // Above the footer when it comes into view.
  const foot = q('.foot');
  if (foot) {
    let lastLift = -1;
    const lift = () => {
      const next = Math.max(0, Math.round(window.innerHeight - foot.getBoundingClientRect().top));
      if (next !== lastLift) {
        lastLift = next;
        root.style.setProperty('--sh-lift', `${next}px`);
      }
    };
    new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) window.addEventListener('scroll', lift, { passive: true });
      else window.removeEventListener('scroll', lift);
      lift();
    }).observe(foot);
    window.addEventListener('resize', lift);
  }

  // Above the on-screen keyboard, which covers the layout viewport instead of resizing it.
  const vv = window.visualViewport;
  if (vv) {
    const fit = () => {
      // A pinch-zoom shrinks the visual viewport too; only a keyboard should lift the sheet.
      root.style.setProperty('--sh-kb', `${vv.scale > 1.01 ? 0 : Math.max(0, window.innerHeight - vv.height - vv.offsetTop)}px`);
      root.style.setProperty('--sh-vh', `${vv.height}px`);
    };
    vv.addEventListener('resize', fit);
    vv.addEventListener('scroll', fit);
    fit();
  }

  renderPrompt();
  renderHints();
  publishTerm({ kind: 'input', text: '' });
}

if (typeof document !== 'undefined') mount();
