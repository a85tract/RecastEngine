/* SciRecast: the rail marks the plate under the reading line; on wide screens one
   wheel gesture or key moves one plate (after the NeoCESM3 site). No dependencies. */
(function () {
  const links = [...document.querySelectorAll(".rail-list a")].filter(a => a.getAttribute("href").startsWith("#"));
  const secs = links.map(a => document.getElementById(a.hash.slice(1))).filter(Boolean);
  let cur = null, queued = false;
  function set(id) {
    if (id === cur) return; cur = id;
    for (const a of links) { const on = a.hash === "#" + id; a.classList.toggle("is-current", on);
      if (on) a.setAttribute("aria-current", "location"); else a.removeAttribute("aria-current"); }
  }
  function pick() {
    queued = false; const line = innerHeight * 0.35;
    let id = null; for (const s of secs) { const r = s.getBoundingClientRect(); if (r.top <= line && r.bottom > line) { id = s.id; break; } }
    set(id);
  }
  addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(pick); } }, { passive: true });
  addEventListener("resize", pick); pick();
})();

// plate pager (wide screens): an eased scroll of about one second per plate;
// a plate taller than the window scrolls natively until its edge; reduced motion jumps
(function () {
  const wide = matchMedia("(min-width: 1100px)"), reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const stops = () => [document.getElementById("top"), ...document.querySelectorAll("section.step")].filter(Boolean);
  const DUR = 900, ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  let anim = 0, lockUntil = 0, acc = 0, accT = 0;
  function scrollToY(y) {
    y = Math.max(0, Math.min(y, document.documentElement.scrollHeight - innerHeight));
    if (anim) cancelAnimationFrame(anim);
    if (reduce.matches) { scrollTo(0, y); lockUntil = performance.now() + 200; return; }
    const y0 = scrollY, dy = y - y0, t0 = performance.now();
    lockUntil = t0 + DUR + 180;
    const step = now => { const t = Math.min(1, (now - t0) / DUR); scrollTo(0, y0 + dy * ease(t)); anim = t < 1 ? requestAnimationFrame(step) : 0; };
    anim = requestAnimationFrame(step);
  }
  function current(list) { let i = 0; list.forEach((el, k) => { if (el.getBoundingClientRect().top <= 12) i = k; }); return i; }
  function go(dir) {
    const list = stops(), i = current(list), r = list[i].getBoundingClientRect();
    if (dir > 0 && r.bottom > innerHeight + 6) return false;
    if (dir < 0 && r.top < -6) return false;
    const j = Math.max(0, Math.min(list.length - 1, i + dir));
    if (j === i) return dir < 0 ? (scrollToY(0), true) : false;
    const el = list[j], top = el.getBoundingClientRect().top + scrollY;
    scrollToY(dir < 0 && el.offsetHeight > innerHeight ? top + el.offsetHeight - innerHeight : top);
    el.focus({ preventScroll: true });
    return true;
  }
  const innerCanScroll = (t, dy) => { for (let el = t; el && el !== document.body; el = el.parentElement) {
      if (!(el instanceof Element)) continue; const st = getComputedStyle(el).overflowY;
      if ((st === "auto" || st === "scroll") && el.scrollHeight > el.clientHeight + 1)
        if (dy > 0 ? el.scrollTop + el.clientHeight < el.scrollHeight - 1 : el.scrollTop > 0) return true; }
    return false; };
  addEventListener("wheel", e => {
    if (!wide.matches || e.ctrlKey || Math.abs(e.deltaY) < Math.abs(e.deltaX)) return;
    if (innerCanScroll(e.target, e.deltaY)) return;
    const now = performance.now();
    if (now < lockUntil) { lockUntil = Math.max(lockUntil, now + 180); e.preventDefault(); return; }
    if (now - accT > 220) acc = 0;
    acc += e.deltaY; accT = now;
    if (Math.abs(acc) < 30) return;
    if (go(acc > 0 ? 1 : -1)) { e.preventDefault(); acc = 0; }
  }, { passive: false });
  addEventListener("keydown", e => {
    if (!wide.matches || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.target.closest && e.target.closest("input, select, textarea, [contenteditable]")) return;
    if (e.target.closest && e.target.closest("button, summary") && (e.key === " " || e.key === "ArrowUp" || e.key === "ArrowDown")) return;
    const k = e.key, dir = k === "PageDown" || k === "ArrowDown" || (k === " " && !e.shiftKey) ? 1
                       : k === "PageUp" || k === "ArrowUp" || (k === " " && e.shiftKey) ? -1 : 0;
    if (!dir) return;
    if (performance.now() < lockUntil) { e.preventDefault(); return; }
    if (go(dir)) e.preventDefault();
  });
  document.querySelectorAll('.rail a[href^="#"]').forEach(a => a.addEventListener("click", e => {
    const el = document.getElementById(a.hash.slice(1)); if (!el || !wide.matches) return;
    e.preventDefault(); history.replaceState(null, "", a.hash);
    scrollToY(a.hash === "#top" ? 0 : el.getBoundingClientRect().top + scrollY); el.focus({ preventScroll: true });
  }));
})();
