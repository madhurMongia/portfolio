import { $, $$ } from './dom';
import { whenNear } from './sections-util';

/*
 * The world carries the overlap timeline. Reading a role lights its name: hover
 * or focus wins, otherwise the last role whose top has passed a reading line.
 * Observers report the line crossings, so scrolling never reads layout.
 */

const root = $('[data-experience]');
if (root) whenNear(root, () => initExperience(root));

function initExperience(root: HTMLElement) {
  const roles = $$('[data-roles] > li', root);

  let hover: string | null = null;
  let reading: string | null = null;
  const apply = () => {
    const on = hover ?? reading;
    if (on) root.dataset.on = on;
    else delete root.dataset.on;
    for (const li of roles) li.classList.toggle('is-on', li.dataset.role === on);
  };

  for (const li of roles) {
    const set = (v: string | null) => () => {
      hover = v;
      apply();
    };
    li.addEventListener('pointerenter', set(li.dataset.role!));
    li.addEventListener('pointerleave', set(null));
    li.addEventListener('focusin', set(li.dataset.role!));
    li.addEventListener('focusout', set(null));
  }

  // A role is "passed" once its top crosses 60% of the viewport; scrolled off the
  // top it still counts. The list as a whole stops lighting once it leaves. Observers
  // say when something crossed; each callback then reads the roles' tops once, so a
  // jump scroll (anchor, rail, End key) that skips the line still lands on the right role.
  let listInView = false;
  const update = () => {
    let r: string | null = null;
    if (listInView) {
      const line = window.innerHeight * 0.6;
      for (const li of roles) if (li.getBoundingClientRect().top < line) r = li.dataset.role!;
    }
    if (r !== reading) {
      reading = r;
      apply();
    }
  };
  const line = new IntersectionObserver(update, { rootMargin: '0px 0px -40% 0px' });
  for (const li of roles) line.observe(li);

  new IntersectionObserver(
    ([e]) => {
      listInView = e.isIntersecting;
      update();
    },
    { rootMargin: '0px 0px 0px 0px', threshold: 0 },
  ).observe($('[data-roles]', root)!);
}
