import { $, reducedMotion } from './dom';

/*
 * "Over twenty minutes" against "seven seconds", on one time axis, played back
 * at 500:1. Twenty minutes takes 2.4 s; seven seconds takes 14 ms. The point
 * is that the second bar is done before the eye finds it.
 */

const SPEED = 500;
const BEFORE_S = 20 * 60;
const AFTER_S = 7;
const DOMAIN_S = 22 * 60; // room past twenty minutes for "over"

const root = $('[data-speed]');
if (root) initSpeed(root);

function initSpeed(root: HTMLElement) {
  const race = $('[data-race]', root)!;
  const axis = $('[data-race-axis]', root)!;
  const before = $('[data-bar="before"]', root)!;
  const after = $('[data-bar="after"]', root)!;
  const over = $('[data-over]', root)!;
  const head = $('[data-head]', root)!;
  const tBefore = $('[data-time="before"]', root)!;
  const tAfter = $('[data-time="after"]', root)!;
  const replay = $<HTMLButtonElement>('[data-race-replay]', root)!;

  // Widths are the to-scale truth; the run only scales them from zero.
  const pct = (s: number) => `${((s / DOMAIN_S) * 100).toFixed(3)}%`;
  race.style.setProperty('--before', pct(BEFORE_S));
  race.style.setProperty('--after', pct(AFTER_S));

  // Minute ticks, labelled every five.
  for (let m = 0; m <= 22; m++) {
    const t = document.createElement('span');
    t.className = m % 5 === 0 ? 'race__tick race__tick--major' : 'race__tick';
    t.style.setProperty('--at', String((m * 60) / DOMAIN_S));
    if (m % 5 === 0 && m <= 20) t.textContent = m === 20 ? '20 min' : String(m);
    axis.append(t);
  }

  const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  let raf = 0;
  let t0 = 0;

  function render(simS: number) {
    window.dispatchEvent(new CustomEvent('workbench:speed', { detail: { seconds: Math.min(simS, BEFORE_S) } }));
    const b = Math.min(1, simS / BEFORE_S);
    const a = Math.min(1, simS / AFTER_S);
    before.style.transform = `scaleX(${b})`;
    after.style.transform = `scaleX(${a})`;
    head.style.transform = `translateX(${(Math.min(simS, BEFORE_S) / DOMAIN_S) * 100}cqw)`;
    race.classList.toggle('is-after-done', a >= 1);
    race.classList.toggle('is-done', b >= 1);
    tAfter.textContent = a >= 1 ? '7 s' : `${Math.floor(simS)} s`;
    tBefore.textContent = b >= 1 ? 'over 20 min' : fmt(simS);
  }

  function frame(now: number) {
    const simS = ((now - t0) / 1000) * SPEED;
    render(simS);
    raf = simS < BEFORE_S ? requestAnimationFrame(frame) : 0;
  }

  function run() {
    cancelAnimationFrame(raf);
    race.classList.add('is-running');
    if (reducedMotion.matches) {
      render(BEFORE_S);
      return;
    }
    render(0);
    t0 = performance.now();
    raf = requestAnimationFrame(frame);
  }

  // Before it runs, the chart shows its final state, so it is true without script.
  race.classList.add('is-armed');
  render(0);
  new IntersectionObserver(
    ([e], io) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      run();
    },
    { threshold: 0.6 },
  ).observe(race);
  replay.addEventListener('click', run);
}
