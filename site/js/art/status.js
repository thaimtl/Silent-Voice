(() => {
  const { reduce, css, grid, px, dot, register, bay } = Pixel;

  // Status tiles: training curve, clinical checklist, waitlist queue.
  document.querySelectorAll('canvas.st-art').forEach((cv) => register(cv, () => grid(cv, 56), (g, t) => {
    const { cols, rows } = g, art = cv.dataset.art;
    const ink = css('--ink'), hot = css('--accent'), cool = css('--cool'), soft = '#c9cace';
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) if ((x + y) % 2 === 0) dot(g, x, y, '#dcdde1', 1);
    if (art === 'train') {
      const x0 = 5, x1 = cols - 4, y0 = 3, y1 = rows - 4, span = x1 - x0;
      for (let y = y0; y <= y1; y++) px(g, x0 - 1, y, soft, 1, 0.86);
      for (let x = x0 - 1; x <= x1; x++) px(g, x, y1 + 1, soft, 1, 0.86);
      const prog = reduce ? span : Math.floor(((t % 5200) / 4200) * span);
      let prev = null;
      for (let k = 0; k <= Math.min(prog, span); k++) {
        const v = Math.exp(-k / (span * 0.28)) * 0.86 + 0.08 + 0.04 * Math.sin(k * 1.7);
        const y = Math.round(y0 + (1 - v) * (y1 - y0));
        if (prev !== null) for (let yy = Math.min(prev, y); yy <= Math.max(prev, y); yy++) px(g, x0 + k, yy, hot, 1, 0.86);
        prev = y;
        if (k === Math.min(prog, span)) { px(g, x0 + k, y, cool, 1, 1); px(g, x0 + k, y - 1, cool, 1, 0.6); }
      }
    } else if (art === 'pilot') {
      const w = 22, x0 = Math.round(cols / 2 - w / 2), y0 = 2, y1 = rows - 2;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x0 + w; x++) {
        const edge = y === y0 || y === y1 || x === x0 || x === x0 + w;
        px(g, x, y, edge ? ink : '#ffffff', 1, edge ? 0.86 : 1);
      }
      for (let x = x0 + 7; x <= x0 + w - 7; x++) { px(g, x, y0 - 1, ink, 1, 0.86); px(g, x, y0, '#8e9098', 1, 0.86); }
      const done = reduce ? 4 : Math.floor((t % 5600) / 1100);
      for (let r = 0; r < 4; r++) {
        const y = y0 + 4 + r * Math.max(3, Math.floor((y1 - y0 - 6) / 4));
        for (let x = x0 + 3; x <= x0 + 5; x++) for (let yy = y - 1; yy <= y + 1; yy++) px(g, x, yy, r < done ? hot : soft, 1, 0.86);
        for (let x = x0 + 8; x <= x0 + w - 3 - (r % 2) * 4; x++) px(g, x, y, soft, 1, 0.86);
      }
      const cx = x0 + w + 6, cy = y0 + 4;
      for (let k = -2; k <= 2; k++) { px(g, cx + k, cy, cool, 1, 0.86); px(g, cx, cy + k, cool, 1, 0.86); }
    } else {
      const phoneX = cols - 14, py0 = 2, py1 = rows - 3;
      for (let y = py0; y <= py1; y++) for (let x = phoneX; x <= phoneX + 8; x++) {
        const edge = y === py0 || y === py1 || x === phoneX || x === phoneX + 8;
        px(g, x, y, edge ? ink : '#ffffff', 1, edge ? 0.86 : 1);
      }
      for (let x = phoneX + 3; x <= phoneX + 5; x++) px(g, x, py0 + 1, ink, 1, 0.86);
      const step = reduce ? 0 : (t % 1400) / 1400, base = rows - 3;
      for (let i = 0; i < 5; i++) {
        const x = Math.round(4 + i * 7 + step * 7), front = i === 4;
        if (x + 3 >= phoneX) continue;
        const c = front ? hot : ink;
        for (let y = base - 7; y <= base - 5; y++) for (let xx = x; xx <= x + 2; xx++) px(g, xx, y, c, 1, 0.86);
        for (let y = base - 4; y <= base; y++) for (let xx = x - (y < base - 1 ? 1 : 0); xx <= x + 2 + (y < base - 1 ? 1 : 0); xx++) px(g, xx, y, front ? hot : '#8e9098', 1, 0.86);
      }
      const ping = !reduce && step > 0.7;
      px(g, phoneX + 4, Math.round((py0 + py1) / 2), ping ? hot : cool, 1, 1);
      if (ping) for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) px(g, phoneX + 4 + dx, Math.round((py0 + py1) / 2) + dy, hot, 0.7, 0.86);
    }
  }));
})();
