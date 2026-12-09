// Popups anchored to a button (the media menu, the options) can run past the page's edge when the button sits near
// the other side, as on a phone. keepInView shifts an open popup sideways until it fits, and again on resize.

const MARGIN = 8;
const watched = new Set<HTMLElement>();

function place(el: HTMLElement) {
  el.style.translate = "";
  const r = el.getBoundingClientRect(), vw = document.documentElement.clientWidth;
  if (!r.width) return; // hidden
  let dx = 0;
  if (r.right > vw - MARGIN) dx = vw - MARGIN - r.right;
  if (r.left + dx < MARGIN) dx = MARGIN - r.left;
  if (dx) el.style.translate = `${Math.round(dx)}px 0`;
}

/** Shifts `el` (an open popup) to stay inside the page, now and whenever the window is resized while it's open. */
export function keepInView(el: HTMLElement) {
  watched.add(el);
  place(el);
}

addEventListener("resize", () => { for (const el of watched) place(el); });
