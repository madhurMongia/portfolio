/*
 * The world's object modules, by name. Each value is a factory:
 *   (opts: { quality: 'low' | 'high'; reduced: boolean; seed?: number; ...extras }) => WorldObject
 * Every object's local origin is its centre; `recommended` gives the intended station, the
 * object's own extent (its largest bounding-box side, metres, at scale 1) and how to drive it.
 * Optional controls (call when present): setApproach (portal), setActivity / setInterrupted /
 * setRecoveryZ (eventField), setVelocity (eventField, chains, timeline: scroll velocity bends
 * lanes, the bridge and the rails), setEmphasis (all: 0 grey .. 1 full colour, never scale).
 */
import { create as chains } from './chains';
import { create as embedding } from './embedding';
import { create as eventField } from './eventField';
import { create as portal } from './portal';
import { create as speedTunnel } from './speedTunnel';
import { create as timeline } from './timeline';
import type { ObjectOptions, WorldObject } from './common';

export type { ObjectOptions, WorldFrame, WorldObject } from './common';
export type { Chains } from './chains';
export type { Embedding } from './embedding';
export type { EventField, EventFieldOptions } from './eventField';
export type { Portal } from './portal';
export type { SpeedTunnel } from './speedTunnel';
export type { Timeline } from './timeline';

// The modules built round a Blender model load on their own, so one missing file never takes
// the rest of the world with it.
type Module = { create(o: ObjectOptions): WorldObject | Promise<WorldObject> };
const lazy = import.meta.glob<Module>('./{hall,terminal,oncall}.ts');
const model = (name: string) => async (o: ObjectOptions): Promise<WorldObject> => {
  const load = lazy[`./${name}.ts`];
  if (!load) throw new Error(`World object "${name}" is not part of this build.`);
  return (await load()).create(o);
};
const hall = model('hall');
const terminal = model('terminal');
const oncall = model('oncall');

// The hero's objects come first: the page opens when they are mounted.
export const objects = { hall, terminal, portal, eventField, chains, embedding, speedTunnel, timeline, oncall };

export const recommended = {
  eventField: {
    station: 'all',
    extent: null,
    scale: 1,
    note: 'Mount at the world origin, unscaled, always on. Pass `path` (the camera path, world space) and `stations`; it wraps the path at radii scaled to its length (path length / 230). Sets userData.worldSize so fit-to-station logic leaves it alone.',
  },
  portal: {
    station: 'portal',
    extent: 9.2,
    scale: 1,
    note: 'Faces +Z; the camera flies through along -Z. Bore 5.16 m, bezel 7.7 m, gimbals 9.2 m. setApproach(0..1): 0 at ~30 m, 1 in the ring plane; without calls it follows frame.stations.portal.',
  },
  chains: {
    station: 'registry',
    extent: 10.2,
    scale: 1,
    note: 'Ethereum tower at -x, Gnosis at +x, bridge at the registered tier. Best seen from the front, slightly above (pitch 10-20 deg). 20 s loop.',
  },
  embedding: {
    station: 'duplicates',
    extent: 8.9,
    scale: 1,
    note: 'Exactly 5,740 points; probe every 6 s. Cloud radius 3.7 m, graduated frame 4.46 m. Any view; keep the camera within ~6-10 cloud radii.',
  },
  speedTunnel: {
    station: 'speed',
    extent: 8.4,
    scale: 1,
    note: 'Two lanes on one 0-22 min axis along -Z, 500:1 playback, 6 s loop: the old path fills over 2.4 s, the new one in 14 ms. View from the near end, above and to the side.',
  },
  timeline: {
    station: 'experience',
    extent: 7.8,
    scale: 1,
    note: 'Time runs along -Z (Jan 2022 nearest), 0.13 m per month, now plane at today. View three-quarter from the near end, a little above.',
  },
} as const;
