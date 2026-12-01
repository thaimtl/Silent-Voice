// Shared helpers for every pixel-art canvas, and the one animation loop that drives them.
window.Pixel = (() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  // Design tokens never change at runtime, so read each one once.
  const tokens = new Map();
  const css = (n) => { if (!tokens.has(n)) tokens.set(n, getComputedStyle(document.documentElement).getPropertyValue(n).trim()); return tokens.get(n); };
  const canvases = [];
  function grid(cv, cols, rows) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr);
    if (!rows) rows = Math.max(1, Math.round(cols * cv.height / cv.width));
    const cell = Math.min(cv.width / cols, cv.height / rows);
    return { ctx: cv.getContext('2d'), cols, rows, cell, ox: (cv.width - cell * cols) / 2, oy: (cv.height - cell * rows) / 2 };
  }
  function px(g, x, y, color, a = 1, size = 0.74) {
    const z = g.cell * size;
    g.ctx.globalAlpha = a; g.ctx.fillStyle = color;
    g.ctx.fillRect(g.ox + x * g.cell + (g.cell - z) / 2, g.oy + y * g.cell + (g.cell - z) / 2, z, z);
    g.ctx.globalAlpha = 1;
  }
  const dot = (g, x, y, color, a) => px(g, x, y, color, a, 0.26);
  const register = (cv, setup, draw) => canvases.push({ cv, setup, draw, on: false });

  const BY = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => (v + 0.5) / 16);
  const bay = (x, y) => BY[(y & 3) * 4 + (x & 3)];

  // Art files register during their own deferred run; start once they all have.
  document.addEventListener('DOMContentLoaded', () => {
    const paint = (s, t) => { s.g.ctx.clearRect(0, 0, s.cv.width, s.cv.height); s.draw(s.g, t); };
    // Skip canvases whose box did not change, so mobile URL-bar resizes don't rebuild everything mid-scroll.
    const fit = (force) => canvases.forEach((s) => {
      const key = s.cv.clientWidth + 'x' + s.cv.clientHeight;
      if (force !== true && s.key === key) return;
      s.key = key; s.g = s.setup(); paint(s, reduce ? 6000 : 1800);
    });
    fit(true); addEventListener('resize', fit);
    document.fonts?.ready.then(() => fit(true));
    if (reduce) return;
    const io = new IntersectionObserver((es) => es.forEach((e) => { canvases.find((s) => s.cv === e.target).on = e.isIntersecting; }));
    canvases.forEach((s) => io.observe(s.cv));
    const loop = (t) => { canvases.forEach((s) => s.on && paint(s, t)); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  });

  return { reduce, css, grid, px, dot, register, bay };
})();
