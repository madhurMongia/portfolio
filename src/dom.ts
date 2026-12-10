export const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector<T>(sel);
export const $$ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll<T>(sel)];
/**
 * Motion. The page moves in full unless the visitor has chosen the calm version: the entry
 * screen offers that choice whenever the system asks for reduced motion (which many people
 * have switched on without meaning "no animation"), and the switch in the footer and the
 * shell's `motion` command change it later. `data-motion` on the root element is set before
 * first paint (index.html): 'full', 'reduced' (chosen) or 'ask' (the system asks for reduced
 * motion and no choice has been made yet: calm until they choose). Stylesheets read the same
 * attribute, so scripts and styles always agree.
 */
export type MotionChoice = 'full' | 'reduced';
const motionState = () => document.documentElement.dataset.motion ?? 'full';
export const reducedMotion = {
  get matches() {
    return motionState() !== 'full';
  },
  /** The choice is applied by reloading, so nothing changes while the page is open. */
  addEventListener(_type: 'change', _listener: () => void) {},
};
/** True while the page's scroll is being eased by Lenis (the wheel, a glide), false for native scrolling. */
export const scrollState = { smooth: false, driven: false, pending: null as FrameRequestCallback | null };
/**
 * The next frame, in one order: when the page's scroll is eased (src/motion.ts), the world is
 * drawn right after the scroll has been advanced for that frame, from the same tick; drawn
 * from a callback of its own it could run first and show the page's last position for a frame.
 */
export function nextFrame(cb: FrameRequestCallback): number {
  if (!scrollState.driven) return requestAnimationFrame(cb);
  scrollState.pending = cb;
  return -1;
}
export function cancelFrame(id: number) {
  if (id === -1) scrollState.pending = null;
  else cancelAnimationFrame(id);
}
/** True when the system asks for reduced motion and the visitor has not chosen yet. */
export const motionUndecided = () => motionState() === 'ask';
/** Stores the visitor's choice and reloads into it. */
export function chooseMotion(choice: MotionChoice) {
  try {
    localStorage.setItem('motion', choice);
  } catch {
    // Private windows: the choice then lasts for this address only.
  }
  // The page comes back where the visitor was, without the entry screen a second time.
  try {
    sessionStorage.setItem('return-to', String(Math.round(window.scrollY)));
  } catch {
    // No session storage: the page comes back at the top.
  }
  const url = new URL(location.href);
  url.searchParams.set('motion', choice);
  location.replace(url);
}

/** The recovery console publishes simulation snapshots; the 3D stage listens. */
export const SIM_EVENT = 'workbench:sim';
export type SimDetail = (import('./sim').SimSnapshot & { capacity: number }) | null;
export function publishSim(detail: SimDetail) {
  window.dispatchEvent(new CustomEvent<SimDetail>(SIM_EVENT, { detail }));
}

/**
 * Real loading steps (the model's bytes, shader compiles, each world object), published by the
 * stage and the world; the shell prints them as its boot log.
 */
export const BOOT_EVENT = 'workbench:boot';
export interface BootDetail {
  /** What is loading, as a short lowercase label ("models/terminal.glb", "shaders"). */
  label: string;
  status: 'start' | 'ok' | 'fail';
  /** Optional measured detail ("281 kB", "412 ms"). */
  detail?: string;
}
export function publishBoot(detail: BootDetail) {
  window.dispatchEvent(new CustomEvent<BootDetail>(BOOT_EVENT, { detail }));
}

/**
 * Lines the shell writes are mirrored to the 3D terminal's screen in the world.
 * `input` replaces the screen's prompt line (what is being typed); `clear` empties it.
 */
export const TERM_EVENT = 'workbench:term';
export type TermTone = 'dim' | 'text' | 'live' | 'alert';
export type TermDetail = { kind: 'line'; text: string; tone?: TermTone } | { kind: 'input'; text: string } | { kind: 'clear' };
export function publishTerm(detail: TermDetail) {
  window.dispatchEvent(new CustomEvent<TermDetail>(TERM_EVENT, { detail }));
}
