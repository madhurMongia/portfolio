/** Runs fn once, when el comes within `margin` of the viewport. */
export function whenNear(el: Element, fn: () => void, margin = '100% 0px') {
  const io = new IntersectionObserver(
    (entries) => {
      if (!entries.some((e) => e.isIntersecting)) return;
      io.disconnect();
      fn();
    },
    { rootMargin: margin },
  );
  io.observe(el);
}
