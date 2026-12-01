(() => {
  const { reduce, css, grid, px, register, bay } = Pixel;

  // Proof of concept: hour 35 at Cal Hacks. Four teammates at one table. One mouths silently,
  // the camera tracks their lips, and the phone on the table speaks the words in their own voice.
  const LINES = ['Hi, can you hear me okay?', "I'd love a coffee, thanks.", "Yes, it's really my voice."];
  const lines = (() => {
    let t = 600;
    return LINES.map((text) => {
      const words = text.split(' ').map((w) => { const d = 200 + w.length * 55, o = { w, a: t, b: t + d }; t += d + 70; return o; });
      const line = { words, a: words[0].a, b: t, hold: t + 1600 };
      t = line.hold + 500;
      return line;
    });
  })();
  const END = lines.at(-1).hold + 600;

  document.querySelectorAll('canvas.hack').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 84 : 160, 44), (g, ms) => {
    const { cols, rows, ctx } = g;
    const narrow = cols < 160, offX = narrow ? 38 : 0, t = ms % END;
    const P = {
      ink: '#2a2a30', hot: css('--accent'), cool: css('--cool'), white: '#ffffff', frame: '#cfd0d5',
      desk: '#e3e4e8', deskEdge: '#c4c5cb', floor: '#ececef', base: '#dcdde1', lap: '#d4d5da', lapEdge: '#aeb0b7',
    };
    const buf = new Array(cols * rows);
    const set = (x, y, c) => { x = Math.round(x) - offX; y = Math.round(y); if (x >= 0 && x < cols && y >= 0 && y < rows) buf[y * cols + x] = c; };
    const rect = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) set(x, y, c); };

    const cur = lines.find((l) => t >= l.a && t < l.hold);
    const word = cur && cur.words.find((w) => t >= w.a && t < w.b);
    const open = !!word && Math.sin(Math.PI * (t - word.a) / (word.b - word.a)) > 0.35;
    const cheer = !reduce && cur && t > cur.b && t < cur.b + 900;

    rect(offX, 40, cols - 1 + offX, rows - 1, P.floor);
    rect(offX, 39, cols - 1 + offX, 39, P.base);

    // A front-facing teammate seated behind the table.
    function person(cx, o) {
      const cy = 18, shade = (x, y, base, dark) => (x - cx > 1 && bay(x, y) < (x - cx - 1) / 6 ? dark : base);
      for (let y = cy + 7; y <= 33; y++) {
        const hw = y < cy + 9 ? 4 + (y - cy - 7) * 2.5 : 9;
        for (let x = cx - hw; x <= cx + hw; x++) set(x, y, shade(x, y, o.shirt, o.shirtD));
      }
      if (o.cheer) { rect(cx - 11, cy - 6, cx - 9, cy + 9, o.shirt); rect(cx + 9, cy - 6, cx + 11, cy + 9, o.shirtD); rect(cx - 11, cy - 8, cx - 9, cy - 7, o.skin); rect(cx + 9, cy - 8, cx + 11, cy - 7, o.skinD); }
      else { rect(cx - 10, 32, cx - 5, 33, o.shirt); rect(cx + 5, 32, cx + 10, 33, o.shirtD); }
      rect(cx - 2, cy + 5, cx + 2, cy + 7, o.skinD);
      rect(cx - 6, cy - 1, cx - 6, cy + 1, o.skin); rect(cx + 6, cy - 1, cx + 6, cy + 1, o.skinD);
      for (let y = cy - 6; y <= cy + 6; y++) for (let x = cx - 5; x <= cx + 5; x++)
        if (((x - cx) / 5.4) ** 2 + ((y - cy) / 6.4) ** 2 <= 1) set(x, y, shade(x, y, o.skin, o.skinD));
      for (let y = cy - 8; y <= cy - 2; y++) for (let x = cx - 6; x <= cx + 6; x++) {
        const cap = ((x - cx) / 5.9) ** 2 + ((y - cy + 0.5) / 7) ** 2 <= 1;
        if (cap && (y <= cy - 4 || Math.abs(x - cx) >= 5)) set(x, y, o.hair);
      }
      if (o.cap) { rect(cx - 6, cy - 6, cx + 6, cy - 5, o.cap); rect(cx - 2, cy - 4, cx + 7, cy - 4, o.cap); }
      rect(cx - 3, cy - 2, cx - 2, cy - 2, o.hair); rect(cx + 2, cy - 2, cx + 3, cy - 2, o.hair);
      if (o.glasses) { rect(cx - 4, cy - 1, cx - 1, cy + 1, P.ink); rect(cx + 1, cy - 1, cx + 4, cy + 1, P.ink); rect(cx - 3, cy, cx - 2, cy, o.skin); rect(cx + 2, cy, cx + 3, cy, o.skin); set(cx, cy - 1, P.ink); }
      const blink = (ms + o.seed) % 4100 < 130;
      if (blink) { rect(cx - 3, cy, cx - 2, cy, o.skinD); rect(cx + 2, cy, cx + 3, cy, o.skinD); }
      else { set(cx - 2, cy, P.ink); set(cx + 2, cy, P.ink); }
      set(cx, cy + 2, o.skinD);
      if (o.talk && o.open) { rect(cx - 1, cy + 3, cx + 1, cy + 3, P.hot); rect(cx - 1, cy + 4, cx + 1, cy + 4, P.ink); rect(cx - 1, cy + 5, cx + 1, cy + 5, P.hot); }
      else if (o.talk) rect(cx - 1, cy + 4, cx + 1, cy + 4, P.hot);
      else if (o.cheer) { rect(cx - 2, cy + 3, cx + 2, cy + 3, o.lip); rect(cx - 1, cy + 4, cx + 1, cy + 4, P.ink); }
      else rect(cx - 1, cy + 4, cx + 1, cy + 4, o.lip);
    }
    const laptop = (cx) => {
      rect(cx - 7, 27, cx + 7, 33, P.lap);
      rect(cx - 7, 27, cx + 7, 27, P.lapEdge); rect(cx - 7, 27, cx - 7, 33, P.lapEdge); rect(cx + 7, 27, cx + 7, 33, P.lapEdge);
      rect(cx - 1, 30, cx + 1, 30, P.white);
    };

    const team = [
      { x: 44, skin: '#f0d9c8', skinD: '#e0c3ae', hair: '#1d1a19', shirt: '#5b6b5e', shirtD: '#4e5d51', lip: '#c98f80', seed: 300 },
      { x: 68, skin: '#ecd6c6', skinD: '#dcc0ad', hair: '#2a2320', shirt: '#2f2f36', shirtD: '#26262c', lip: '#c98f80', talk: true, glasses: true, seed: 0 },
      { x: 92, skin: '#e6c9b3', skinD: '#d4b19a', hair: '#1a1a1d', shirt: '#4a4f66', shirtD: '#3f4459', lip: '#b98273', cap: '#2a2a30', seed: 1500 },
      { x: 116, skin: '#efd4c0', skinD: '#dfbda7', hair: '#2b2421', shirt: '#cfc6b8', shirtD: '#bdb4a6', lip: '#c98f80', seed: 2600 },
    ];
    team.forEach((m) => { person(m.x, { ...m, open, cheer: m.x === 116 && cheer }); laptop(m.x); });

    // Table, phone on the call, a pizza box and cans.
    rect(20, 34, 140, 34, P.desk); rect(20, 35, 140, 35, P.deskEdge);
    rect(24, 36, 25, 38, P.deskEdge); rect(135, 36, 136, 38, P.deskEdge);
    rect(77, 31, 83, 33, P.ink); rect(78, 32, 82, 32, cur ? '#3ddc84' : '#3a3a42');
    rect(26, 32, 36, 33, '#c9a77f'); rect(26, 31, 36, 31, '#b8946b');
    rect(126, 30, 127, 33, P.hot); rect(130, 30, 131, 33, '#6f8cff'); set(126, 30, P.frame); set(130, 30, P.frame);

    // Tracking box on the silent speaker's lips.
    if (cur && (open || Math.floor(ms / 220) % 2)) {
      for (const [x, y, dx, dy] of [[64, 20, 1, 1], [72, 20, -1, 1], [64, 25, 1, -1], [72, 25, -1, -1]]) { set(x, y, P.cool); set(x + dx, y, P.cool); set(x, y + dy, P.cool); }
    }

    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) { const c = buf[y * cols + x]; if (c) px(g, x, y, c, 1, 0.9); }

    // Wall sign and the hackathon clock.
    const fs = Math.max(10, Math.round(g.cell * 2));
    ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
    const box = (x0, y0, text, fill, stroke, color) => {
      const w = Math.ceil(ctx.measureText(text).width / g.cell) + 4;
      for (let y = y0; y < y0 + 5; y++) for (let x = x0; x < x0 + w; x++) px(g, x, y, y === y0 || y === y0 + 4 || x === x0 || x === x0 + w - 1 ? stroke : fill, 1, 1);
      ctx.fillStyle = color; ctx.fillText(text, g.ox + (x0 + 2) * g.cell, g.oy + (y0 + 2.5) * g.cell);
      return w;
    };
    if (!narrow) box(6, 2, 'CAL HACKS 13.0', P.white, '#c4c5cb', P.ink);
    const secs = 35 * 3600 + 12 * 60 + Math.floor(ms / 1000) % 60;
    const clock = `${String(Math.floor(secs / 3600)).padStart(2, '0')}:${String(Math.floor(secs / 60) % 60).padStart(2, '0')}:${String(secs % 60).padStart(2, '0')}`;
    ctx.font = `600 ${fs}px Geist, system-ui, sans-serif`;
    box(narrow ? 2 : 6, narrow ? 2 : 8, clock, '#1b1b21', '#1b1b21', P.hot);

    // What the phone speaks, in the teammate's own voice.
    if (cur) {
      const shown = cur.words.filter((w) => t >= w.a).map((w) => w.w).join(' ');
      const bf = Math.max(11, Math.round(g.cell * 2.1));
      ctx.font = `500 ${bf}px Geist, system-ui, sans-serif`;
      const full = ctx.measureText(cur.words.map((w) => w.w).join(' ')).width;
      const wC = Math.ceil(full / g.cell) + 9, hC = Math.ceil(bf / g.cell) + 3;
      const bx = Math.max(1, Math.min(cols - wC - 1, 84 - offX)), by = 2;
      for (let y = by; y < by + hC; y++) for (let x = bx; x < bx + wC; x++) {
        const edge = y === by || y === by + hC - 1 || x === bx || x === bx + wC - 1;
        const corner = (y === by || y === by + hC - 1) && (x === bx || x === bx + wC - 1);
        if (!corner) px(g, x, y, edge ? P.ink : P.white, 1, 1);
      }
      const tailX = 81 - offX;
      for (let y = by + hC; y < 30; y += 2) px(g, tailX, y, P.ink, 0.5, 0.5);
      const mid = by + Math.floor(hC / 2), lvl = word ? 1 : 0;
      [[2, 1], [3, 2], [4, 1]].forEach(([dx, h]) => { for (let k = -h * lvl; k <= h * lvl; k++) px(g, bx + dx, mid + k, P.hot, 1, 0.8); });
      ctx.fillStyle = P.ink;
      ctx.fillText(shown, g.ox + (bx + 6) * g.cell, g.oy + (by + hC / 2) * g.cell);
    }
  }));
})();
