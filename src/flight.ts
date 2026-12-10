/**
 * Flight rooms. Between every two sections there is an empty room in the page
 * (`[data-flight="<station it leaves>"]`): while it crosses the screen there is nothing to
 * read, so the flight to the next station has the whole frame. A flight runs from the moment
 * its room's top edge reaches 35% of the viewport until its bottom edge reaches 65%; the
 * sections either side are for reading, and the camera dwells there. The world maps scroll to
 * the journey with these windows and the motion layer snaps out of them, so nobody comes to
 * rest in mid-flight.
 */
export interface FlightWindow {
  /** The station the flight leaves. */
  from: string;
  /** Scroll positions (px) where the flight starts and ends. */
  start: number;
  end: number;
}

/** Measures every flight room now (call on load and whenever the layout changes). */
export function flightWindows(): FlightWindow[] {
  const vh = window.innerHeight;
  const sy = window.scrollY;
  const out: FlightWindow[] = [];
  for (const room of document.querySelectorAll<HTMLElement>('[data-flight]')) {
    const r = room.getBoundingClientRect();
    // A collapsed room (the calm version, or no world) is no window at all.
    if (r.height < vh * 0.4) continue;
    const start = r.top + sy - vh * 0.35;
    const end = r.bottom + sy - vh * 0.65;
    if (end - start > 40) out.push({ from: room.dataset.flight ?? '', start, end });
  }
  return out;
}
