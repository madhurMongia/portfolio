/**
 * Getting around the stations. The motion layer registers how to travel (a Lenis glide, or a
 * plain jump under reduced motion) and reports the station being read; the rail, the shell and
 * anything else go through here.
 */
export const STATION_ORDER = ['hero', 'pipeline', 'recovery', 'registry', 'duplicates', 'speed', 'experience', 'about', 'contact'] as const;
export type Station = (typeof STATION_ORDER)[number];

type Travel = (station: Station, focusHeading: boolean) => void;
let travel: Travel = (station) => document.querySelector<HTMLElement>(`section[data-station="${station}"]`)?.scrollIntoView();
let now: Station = 'hero';
const listeners = new Set<(station: Station) => void>();

export const isStation = (name: string): name is Station => (STATION_ORDER as readonly string[]).includes(name);

/** Called once by the motion layer. */
export function registerTravel(fn: Travel) {
  travel = fn;
}

/** Called by the motion layer whenever the station being read changes. */
export function reportStation(station: Station) {
  if (station === now) return;
  now = station;
  listeners.forEach((fn) => fn(station));
}

/** Travels to a station. Returns false for an unknown name. */
export function goTo(name: string, focusHeading = false) {
  if (!isStation(name)) return false;
  travel(name, focusHeading);
  return true;
}

export const current = () => now;

/** Subscribes to station changes; returns the unsubscribe. */
export function onStation(fn: (station: Station) => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
