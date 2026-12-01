(() => {
  const { reduce, css, grid, px, dot, register, bay } = Pixel;

  // Real-time timeline: one sentence across four lanes, with a playhead.
  const WORDS = [['Can', 2], ['we', 1], ['move', 2], ['lunch', 2], ['to', 1], ['Friday', 3]];
  const plan = (() => { let t = 0.4; return WORDS.map(([w, s]) => { const d = 0.22 + s * 0.17, o = { w, s, a: t, b: t + d }; t += d + 0.08; return o; }); })();
  const SPAN = 6.4, LAG = 0.3, TYPED_SHIFT = plan.at(-1).b + 1.4 - plan[0].a;
  document.querySelectorAll('[data-lane]').forEach((cv) => register(cv, () => grid(cv, Math.floor(cv.clientWidth / (cv.clientHeight / 10)), 10), (g, ms) => {
    const lane = cv.dataset.lane, { cols, rows, ctx } = g;
    const C = { hot: css('--accent'), warm: css('--accent-2'), cool: css('--cool'), ink: css('--ink'), dim: '#e1e2e5' };
    const now = (ms / 1000) % (SPAN + 1.4);
    const toX = (s) => Math.round((s / SPAN) * cols);
    const head = Math.min(toX(now), cols - 1);
    for (let x = 0; x < cols; x++) {
      const s = (x + 0.5) / cols * SPAN, past = x <= head;
      for (let y = 0; y < rows; y++) {
        let on = false, color = C.ink;
        const mid = Math.abs(y + 0.5 - rows / 2);
        if (lane === 'lips') {
          const it = plan.find((p) => s >= p.a && s < p.b);
          if (it) { const p = (s - it.a) / (it.b - it.a); on = mid < 1 + 3.5 * Math.abs(Math.sin(Math.PI * p * it.s)); color = C.warm; }
        } else if (lane === 'voice' || lane === 'typed') {
          const shift = lane === 'voice' ? LAG : TYPED_SHIFT;
          const it = plan.find((p) => s >= p.a + shift && s < p.b + shift);
          if (it) { const n = Math.abs(Math.sin(x * 1.3) * Math.sin(x * 0.37 + 1)); on = mid < 0.8 + 4 * n; color = lane === 'voice' ? C.hot : '#9a9ca3'; }
        }
        if (on) px(g, x, y, past ? color : C.dim);
      }
    }
    if (lane === 'words') {
      const fs = Math.round(Math.min(15 * Math.min(devicePixelRatio || 1, 2), g.cell * 3.4));
      let prevRight = -Infinity;
      ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      plan.forEach((p) => {
        const lockAt = p.b + 0.05;
        ctx.fillStyle = now < lockAt ? C.dim : now < lockAt + 0.3 ? C.cool : C.ink;
        const x = g.ox + toX(p.a) * g.cell;
        if (x < prevRight + g.cell) return;
        ctx.fillText(p.w, x, g.oy + rows * g.cell / 2);
        prevRight = x + ctx.measureText(p.w).width;
      });
    }
    for (let y = 0; y < rows; y++) px(g, head, y, C.cool, 0.9, 0.3);
  }));
})();
