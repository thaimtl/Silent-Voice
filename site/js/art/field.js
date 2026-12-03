// Hero background: a quiet field of dots. Rings rise from the bottom of the section with the rhythm of speech,
// strong and soft syllables and short pauses, warming toward coral near the source and fading as they spread.
// The dots also lift softly around the cursor.
(() => {
  const { reduce, css, register } = window.Pixel;
  const cv = document.querySelector('.hero-field');
  if (!cv) return;
  const PERIOD = 20, SPEED = 6.5; // cells between rings, cells per second
  const hash = (n) => { const s = Math.sin(n * 91.345 + 47.853) * 43758.5453; return s - Math.floor(s); };
  // How loud each ring is: words of two to four syllables, then a short pause.
  const loud = (k) => {
    const w = Math.floor(k / 5), i = ((k % 5) + 5) % 5, len = 2 + Math.floor(hash(w) * 3);
    return i >= len ? 0.08 : 0.45 + 0.55 * hash(k * 7.1);
  };

  const pointer = { x: -1e4, y: -1e4, at: -1e4 };
  if (!reduce && matchMedia('(hover: hover)').matches) {
    cv.parentElement.addEventListener('pointermove', (e) => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
      pointer.x = (e.clientX - r.left) * dpr; pointer.y = (e.clientY - r.top) * dpr; pointer.at = performance.now();
    });
  }

  register(cv, () => {
    const dpr = Math.min(devicePixelRatio || 1, 2), step = (cv.clientWidth < 700 ? 11 : 14) * dpr;
    const W = cv.width = Math.round(cv.clientWidth * dpr), H = cv.height = Math.round(cv.clientHeight * dpr);
    const cols = Math.ceil(W / step) + 1, rows = Math.ceil(H / step) + 1, ox = (W - (cols - 1) * step) / 2, oy = (H - (rows - 1) * step) / 2;
    const cx = (cols - 1) / 2, cy = (rows - 1) * 1.06, reach = Math.hypot(cx, cy) * 1.02;
    const dots = [];
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const d = Math.hypot(x - cx, (y - cy) * 1.15);
      dots.push([ox + x * step, oy + y * step, d, Math.max(0, 1 - d / reach)]);
    }
    // Eight steps from grey to coral, so the rings blend instead of switching colour.
    const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)), a = hex('#9a9ca4'), b = hex(css('--accent'));
    const ramp = Array.from({ length: 8 }, (_, i) => `rgb(${a.map((v, j) => Math.round(v + (b[j] - v) * i / 7)).join(',')})`);
    return { ctx: cv.getContext('2d'), dots, step, ramp, dpr };
  }, (g) => {
    const { ctx, dots, step, ramp, dpr } = g, now = reduce ? 4200 : performance.now(), travel = now / 1000 * SPEED;
    const size = step * 0.16, near = Math.max(0, 1 - (now - pointer.at) / 1400), R = 120 * dpr;
    for (const [x, y, d, fall] of dots) {
      const p = (travel - d) / PERIOD, k = Math.floor(p), ph = p - k;
      const ring = Math.pow(Math.max(0, Math.cos(ph * Math.PI * 2)), 10) * fall * loud(k);
      const touch = near && Math.abs(x - pointer.x) < R && Math.abs(y - pointer.y) < R ? near * Math.exp(-((x - pointer.x) ** 2 + (y - pointer.y) ** 2) / (R * R / 3)) : 0;
      const al = 0.12 * fall + 0.55 * ring + 0.35 * touch;
      if (al < 0.02) continue;
      ctx.globalAlpha = Math.min(1, al);
      ctx.fillStyle = ramp[Math.min(7, Math.round(7 * Math.min(1, ring * Math.max(0, 1.4 - d / 30) + touch * 0.6)))];
      const z = size * (1 + 1.2 * ring + 0.8 * touch);
      ctx.fillRect(x - z / 2, y - z / 2, z, z);
    }
    ctx.globalAlpha = 1;
  });
})();
