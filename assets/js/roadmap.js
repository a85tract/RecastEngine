// The roadmap marks the section being read: the last one whose top has scrolled past a third of the window.
(() => {
  const links = [...document.querySelectorAll('.roadmap a')];
  const targets = links.map((a) => document.querySelector(a.getAttribute('href')));
  const mark = () => {
    const line = window.innerHeight / 3;
    let at = 0;
    targets.forEach((t, k) => { if (t && t.getBoundingClientRect().top <= line) at = k; });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) at = targets.length - 1;
    if (window.scrollY < 8) at = 0;
    links.forEach((a, k) => (k === at ? a.setAttribute('aria-current', 'location') : a.removeAttribute('aria-current')));
  };
  window.addEventListener('scroll', mark, { passive: true });
  window.addEventListener('resize', mark);
  mark();
})();
