(() => {
  const { reduce, css, grid, px, register, bay } = Pixel;

  // Vision scene: an open-plan office. The middle worker takes a call by mouthing into their laptop,
  // the camera tracks their lips, and the coworkers around them keep working in peace.
  const LINES = ['Can we move the review to 3pm?', "I'll send the deck right after this.", 'Sounds good. Talk soon.'];
  const lines = (() => {
    let t = 500;
    return LINES.map((text) => {
      const words = text.split(' ').map((w) => { const d = 200 + w.length * 55, o = { w, a: t, b: t + d }; t += d + 70; return o; });
      const line = { words, a: words[0].a, b: t, hold: t + 1500 };
      t = line.hold + 500;
      return line;
    });
  })();
  const SCENE_END = lines.at(-1).hold + 700;

  // Heads are 13 wide, centre column 6, top row at cy - 8.
  // H hair, h hair light, S skin, s skin shade, B brow, E eye, N nose, M mouth, W earbud, O earbud stem.
  const HEADS = {
    beard: [
      '.............',
      '...HHhhHHH...',
      '..HHHHHHHHH..',
      '.HHHHHHHHHHH.',
      '.HHHHHHHHHHH.',
      '.HSSSSSSSSSH.',
      '.SSBBSSSBBSs.',
      'SSSSSSSSSSSsS',
      'SSSSESSSESSss',
      '.SSSSSSSSSSs.',
      '.HSSSSNSSSsH.',
      '.HHSSSSSSsHH.',
      '..HHSMMMSHH..',
      '...HHHHHHH...',
      '....HHHHH....',
      '.....sss.....',
    ],
    part: [
      '....hhhHH....',
      '..HHHHhhHHH..',
      '.HHHHHHHHHHH.',
      '.HHHHHHHHHHH.',
      '.HHSSSSSHHHH.',
      '.HSSSSSSSSHH.',
      '.SSBBSSSBBSs.',
      'SSSSSSSSSSSsS',
      'SSSSESSSESSsW',
      '.SSSSSSSSSSsO',
      '.SSSSSNSSSSs.',
      '..SSSSSSSSs..',
      '..SSSMMMSSs..',
      '...SSSSSSs...',
      '....sSSSs....',
      '.....sss.....',
    ],
    long: [
      '....hhhHH....',
      '..HHhhHHHHH..',
      '.HHHHHHHHHHH.',
      'HHHHHHHHHHHHH',
      'HHHHSSSSSHHHH',
      'HHHSSSSSSSHHH',
      'HHSBBSSSBBsHH',
      'HHSSSSSSSSsHH',
      'HHSSESSSESsHH',
      'HHSSSSSSSSsHH',
      'HHSSSSNSSSsHH',
      'HHHSSSSSSsHHH',
      'HHHSSMMMSsHHH',
      'HHHHSSSSsHHHH',
      'HHHH.sSs.HHHH',
      'HHHH.sss.HHHH',
      'HHH.......HHH',
      'HHH.......HHH',
    ],
  };
  const hash = (n) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };
  // Skyline per window, built once: far towers, then near buildings with a few lit windows.
  const skyline = (x0, x1) => {
    const out = [];
    for (let x = x0 + 1, i = x0; x < x1; i++) { const w = 4 + Math.floor(hash(i) * 4); out.push({ x, w, h: 7 + Math.floor(hash(i + 50) * 7), far: true }); x += w; }
    for (let x = x0 + 2, i = x0 + 9; x < x1 - 1; i++) { const w = 3 + Math.floor(hash(i) * 4); out.push({ x, w, h: 3 + Math.floor(hash(i + 90) * 7), far: false, seed: i }); x += w + 1 + Math.floor(hash(i + 7) * 3); }
    return out;
  };
  const SKY = [[4, 60], [100, 156]].map(([a, b]) => ({ a, b, blocks: skyline(a, b) }));

  document.querySelectorAll('canvas.scene').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 84 : 160, 44), (g, ms) => {
    const { cols, rows, ctx } = g;
    const narrow = cols < 160, offX = narrow ? 38 : 0;
    const t = reduce ? lines[0].b + 300 : ms % SCENE_END;
    const buf = new Array(cols * rows), over = [];
    const set = (x, y, c) => { x = Math.round(x) - offX; y = Math.round(y); if (x >= 0 && x < cols && y >= 0 && y < rows) buf[y * cols + x] = c; };
    const rect = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) set(x, y, typeof c === 'function' ? c(x, y) : c); };
    const glow = (x, y, c, a) => over.push([x - offX, y, c, a]);
    const P = {
      ink: '#2a2a30', frame: '#d4d5da', sky1: '#eef3fc', sky2: '#e6edfa', far: '#dfe6f5', city: '#cdd6ec', cityL: '#d9e0f1', lit: '#fbf1d2',
      floor: '#ececef', base: '#dcdde1', desk: '#e4e5e9', deskEdge: '#c6c7cd', deskUnder: '#d7d8dd', leg: '#c4c5cb',
      mon: '#7d7e87', monRim: '#92939b', monD: '#6e6f78', stand: '#a3a4ac', kb: '#cfd0d6', lap: '#d6d7dc', lapEdge: '#b3b5bc',
      chair: '#4a4b53', chairLeg: '#9a9ba3', shoe: '#2f3036', shade: '#3a3b42',
      leaf: '#8fb39a', leaf2: '#74997f', leafL: '#a9c8b2', pot: '#c9ab98', potD: '#b39684',
      hot: css('--accent'), amber: css('--accent-2'), cool: css('--cool'), white: '#ffffff', steam: '#b4b5bc', warm: '#ffd38a',
    };

    // Floor and baseboard.
    rect(offX, 40, cols - 1 + offX, rows - 1, P.floor);
    rect(offX, 39, cols - 1 + offX, 39, P.base);

    // Windows: a clean two-tone sky, far towers, nearer buildings with a few lit windows.
    for (const { a, b, blocks } of SKY) {
      rect(a, 3, b, 22, P.frame);
      rect(a + 1, 4, b - 1, 21, (x, y) => (y < 10 ? P.sky1 : y === 10 && bay(x, y) < 0.5 ? P.sky1 : P.sky2));
      for (const k of blocks) {
        const x1 = Math.min(k.x + k.w - 1, b - 1), top = 22 - k.h;
        if (k.far) { rect(k.x, top, x1, 21, P.far); continue; }
        rect(k.x, top, x1, 21, (x, y) => (y === top ? P.cityL : (x - k.x) % 2 === 1 && y % 2 === 0 && y < 20 && hash(x * 13 + y + k.seed) < 0.3 ? P.lit : P.city));
      }
      for (let mx = a + 14; mx < b - 2; mx += 14) rect(mx, 4, mx, 21, P.frame);
      rect(a + 1, 12, b - 1, 12, P.frame);
      rect(a - 1, 22, b + 1, 22, P.leg);
    }

    // Pendant lamps with a soft pool of light.
    if (!narrow) for (const lx of [14, 146]) {
      rect(lx, 0, lx, 3, P.shade);
      rect(lx - 2, 4, lx + 2, 4, P.shade); rect(lx - 3, 5, lx + 3, 5, P.shade);
      rect(lx - 1, 6, lx + 1, 6, P.warm);
      for (let y = 7; y < 21; y++) { const hw = 2 + Math.floor((y - 7) * 0.55), a = 0.3 * (1 - (y - 7) / 14); for (let x = lx - hw; x <= lx + hw; x++) glow(x, y, P.warm, Math.abs(x - lx) === hw ? a / 2 : a); }
    }

    // People, seated behind the bench desk.
    const blink = (seed) => (ms + seed) % 3900 < 130;
    function body(cx, cy, o) {
      const top = cy + 8;
      for (let y = top; y <= 33; y++) {
        const k = y - top, hw = [5, 8, 9][k] ?? 10;
        for (let x = cx - hw; x <= cx + hw; x++) set(x, y, Math.abs(x - cx) >= 8 && k >= 2 ? o.shirtD : o.shirt);
      }
      if (o.collar) { rect(cx - 2, top, cx + 2, top, o.collar); set(cx, top, o.skinD); set(cx - 1, top + 1, o.collar); set(cx + 1, top + 1, o.collar); }
    }
    function head(cx, cy, o) {
      const spr = HEADS[o.head], map = { H: o.hair, h: o.hairL, S: o.skin, s: o.skinD, B: o.hair, N: o.skinD, M: o.lip, W: P.white, O: '#b9bac1', E: blink(o.seed) ? o.skinD : P.ink };
      for (let r = 0; r < spr.length; r++) for (let c = 0; c < 13; c++) { const ch = spr[r][c]; if (ch !== '.') set(cx - 6 + c, cy - 8 + r, map[ch]); }
      if (o.phones) {
        const c = '#8b8c95';
        rect(cx - 3, cy - 8, cx + 3, cy - 8, c);
        for (const s of [-1, 1]) { set(cx + 4 * s, cy - 7, c); set(cx + 5 * s, cy - 6, c); rect(cx + 6 * s, cy - 5, cx + 6 * s, cy - 3, c); rect(Math.min(cx + 6 * s, cx + 7 * s), cy - 2, Math.max(cx + 6 * s, cx + 7 * s), cy + 1, P.shade); set(cx + 7 * s, cy - 1, P.amber); set(cx + 7 * s, cy, P.amber); }
      }
    }
    function mouth(cx, cy, level, lip) {
      const y = cy + 4;
      if (level < 0) return;
      if (level === 0) rect(cx - 1, y, cx + 1, y, lip);
      else if (level === 1) { set(cx - 1, y, P.hot); set(cx, y, P.ink); set(cx + 1, y, P.hot); set(cx, y + 1, P.hot); }
      else { rect(cx - 1, y - 1, cx + 1, y - 1, P.hot); rect(cx - 1, y, cx + 1, y, P.ink); rect(cx - 1, y + 1, cx + 1, y + 1, P.hot); }
    }
    function underDesk(cx, o) {
      rect(cx - 6, 37, cx + 6, 37, P.chair);
      rect(cx, 38, cx, 41, P.chairLeg); rect(cx - 6, 42, cx + 6, 42, P.chairLeg);
      set(cx - 6, 43, P.shoe); set(cx + 6, 43, P.shoe);
      rect(cx - 4, 37, cx - 2, 42, o.pants); rect(cx + 2, 37, cx + 4, 42, o.pants);
      rect(cx - 5, 43, cx - 2, 43, P.shoe); rect(cx + 2, 43, cx + 5, 43, P.shoe);
    }
    function monitor(cx) {
      rect(cx - 8, 24, cx + 8, 31, P.mon);
      rect(cx - 8, 24, cx + 8, 24, P.monRim);
      rect(cx - 8, 31, cx + 8, 31, P.monD);
      set(cx, 27, P.monRim);
      rect(cx - 1, 32, cx + 1, 33, P.stand); rect(cx - 2, 34, cx + 2, 34, P.stand);
    }
    // Forearms reach under the monitor to the keyboard; one hand lifts now and then while typing.
    function arms(cx, o, lift) {
      for (const s of [-1, 1]) {
        rect(Math.min(cx + 7 * s, cx + 9 * s), 32, Math.max(cx + 7 * s, cx + 9 * s), 32, o.shirtD);
        rect(Math.min(cx + 5 * s, cx + 7 * s), 33, Math.max(cx + 5 * s, cx + 7 * s), 33, o.shirtD);
        const hy = lift === s ? 33 : 34;
        set(cx + 3 * s, hy, o.skin); set(cx + 4 * s, hy, o.skinD);
      }
      rect(cx - 6, 35, cx + 6, 35, P.kb);
    }
    const typing = (seed, every) => { const k = Math.floor((ms + seed) / every); return (ms + seed) % 6000 < 4200 ? (hash(k + seed) < 0.5 ? -1 : 1) : 0; };

    const cur = lines.find((l) => t >= l.a && t < l.hold);
    const word = cur && cur.words.find((w) => t >= w.a && t < w.b);
    let level = cur ? 0 : -1;
    if (word) { const s = Math.sin(Math.PI * (t - word.a) / (word.b - word.a)); level = s > 0.75 && word.w.length > 3 ? 2 : s > 0.3 ? 1 : 0; }

    const A = narrow ? 50 : 36, B = narrow ? 110 : 124, S = 80;
    const a = { head: 'beard', skin: '#c99f84', skinD: '#b28770', hair: '#2b2a2f', hairL: '#45444b', shirt: '#8fa3c8', shirtD: '#7a8fb6', lip: '#a26e60', pants: '#5b6478', phones: true, seed: 700 };
    const b = { head: 'long', skin: '#8d6450', skinD: '#77513f', hair: '#211d1e', hairL: '#3d3436', shirt: '#f0c88a', shirtD: '#e0b273', lip: '#6d4a3c', pants: '#3f4150', seed: 2100 };
    const s = { head: 'part', skin: '#efd9c9', skinD: '#dcc0ad', hair: '#5a4335', hairL: '#77594a', shirt: '#4b4f5c', shirtD: '#3f424d', collar: '#ffffff', lip: '#c98f80', pants: '#2f3240', seed: 0 };
    const bob = reduce ? 0 : Math.floor(ms / 430) % 2;

    for (const [cx, o, cy] of [[A, a, 17 - bob], [B, b, 17], [S, s, 16]]) { underDesk(cx, o); body(cx, o === s ? 16 : 17, o); head(cx, cy, o); }
    mouth(A, 17 - bob, 0, a.lip); mouth(B, 17, 0, b.lip); mouth(S, 16, Math.max(level, 0), cur ? P.hot : s.lip);

    // Bench desk with legs, then what sits on it.
    rect(2, 34, 157, 35, P.desk);
    rect(2, 36, 157, 36, P.deskEdge);
    for (const lx of [6, 58, 102, 152]) rect(lx, 37, lx + 1, 42, P.leg);
    monitor(A); monitor(B);
    arms(A, a, typing(700, 260)); arms(B, b, typing(2100, 150));
    rect(S - 8, 26, S + 8, 33, P.lap);
    rect(S - 8, 26, S + 8, 26, P.lapEdge); rect(S - 8, 27, S - 8, 33, P.lapEdge); rect(S + 8, 27, S + 8, 33, P.lapEdge);
    rect(S - 1, 29, S + 1, 30, P.white);
    rect(S - 10, 34, S + 10, 34, P.lapEdge);
    // Mug with rising steam.
    rect(93, 31, 96, 34, P.white); rect(93, 32, 96, 32, P.amber); rect(96, 31, 96, 34, P.frame);
    set(97, 32, P.frame); set(97, 33, P.frame);
    if (!reduce) for (let i = 0; i < 3; i++) { const p = ((ms / 1800) + i / 3) % 1; glow(94.5 + Math.sin(p * 7 + i * 2), 30 - p * 6, P.steam, 0.9 * (1 - p)); }
    // Books under the left lamp, a plant under the right one.
    if (!narrow) {
      rect(11, 32, 20, 33, '#9fb0d8'); rect(11, 33, 19, 33, P.white);
      rect(12, 30, 19, 31, P.amber); rect(13, 31, 19, 31, P.white);
      rect(11, 28, 18, 29, '#c9cad0'); rect(11, 29, 17, 29, P.white);
      rect(141, 30, 146, 33, P.pot); rect(145, 30, 146, 33, P.potD); rect(140, 29, 147, 29, P.potD);
      const leaves = [[139.5, 24, 3.2, 2.8], [147.5, 23.5, 3.2, 3], [143.5, 21, 3, 3.4], [143.5, 26.5, 4.6, 2.2], [143.5, 24.5, 3, 2.5]];
      for (let y = 17; y <= 28; y++) for (let x = 135; x <= 152; x++) if (leaves.some(([lx, ly, rx, ry]) => ((x - lx) / rx) ** 2 + ((y - ly) / ry) ** 2 <= 1)) {
        const d = (x - 143.5) * 0.5 + (y - 23) * 0.8;
        set(x, y, d > 2.4 ? P.leaf2 : d < -2.6 ? P.leafL : P.leaf);
      }
    }

    // While speaking: a tracking box closes in and locks onto the lips.
    if (cur) {
      const lt = t - cur.a, pad = lt < 360 ? Math.ceil((360 - lt) / 120) : 0, my = 16 + 4;
      const x0 = S - 6 - pad, x1 = S + 6 + pad, y0 = my - 2 - pad, y1 = my + 3 + pad;
      for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) { set(x, y, P.cool); set(x + dx, y, P.cool); set(x, y + dy, P.cool); }
    }

    // Paint the buffer, then the light and steam on top.
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) { const c = buf[y * cols + x]; if (c) px(g, x, y, c, 1, 0.9); }
    for (const [x, y, c, al] of over) if (x >= 0 && x < cols) px(g, Math.round(x), Math.round(y), c, al, 0.9);

    // Quiet zone sign hanging from the ceiling (wide layouts only, phones crop to the speaker).
    if (!narrow) {
      const fs = Math.max(Math.round(12 * Math.min(devicePixelRatio || 1, 2)), Math.round(g.cell * 2));
      ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      const sign = 'Quiet zone', sw = Math.ceil(ctx.measureText(sign).width / g.cell) + 4, sx = 62, sy = 2;
      for (const cx of [sx + 2, sx + sw - 3]) for (let y = 0; y < sy; y++) px(g, cx, y, P.leg, 1, 0.9);
      for (let y = sy; y < sy + 5; y++) for (let x = sx; x < sx + sw; x++) px(g, x, y, y === sy || y === sy + 4 || x === sx || x === sx + sw - 1 ? P.leg : P.white, 1, 1);
      ctx.fillStyle = css('--ink'); ctx.fillText(sign, g.ox + (sx + 2) * g.cell, g.oy + (sy + 2.5) * g.cell);
    }

    // What the other person on the call hears, in the speaker's own voice.
    if (cur) {
      const shown = cur.words.filter((w) => t >= w.a).map((w) => w.w).join(' ');
      const bf = Math.max(Math.round(12 * Math.min(devicePixelRatio || 1, 2)), Math.round(g.cell * 2.1));
      ctx.font = `500 ${bf}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      const full = ctx.measureText(cur.words.map((w) => w.w).join(' ')).width;
      const wC = Math.ceil(full / g.cell) + 9, hC = Math.ceil(bf / g.cell) + 3;
      const bx = Math.max(1, Math.min(cols - wC - 1, 87 - offX)), by = 2;
      for (let y = by; y < by + hC; y++) for (let x = bx; x < bx + wC; x++) {
        const edge = y === by || y === by + hC - 1 || x === bx || x === bx + wC - 1;
        const corner = (y === by || y === by + hC - 1) && (x === bx || x === bx + wC - 1);
        if (!corner) px(g, x, y, edge ? P.ink : P.white, 1, 1);
      }
      const tx = Math.max(bx + 2, Math.min(bx + wC - 3, 88 - offX));
      px(g, tx, by + hC, P.ink, 1, 1); px(g, tx - 1, by + hC, P.ink, 1, 1); px(g, tx - 1, by + hC + 1, P.ink, 1, 1);
      const mid = by + Math.floor(hC / 2), lvl = word ? 1 : 0;
      [[2, 1], [3, 2], [4, 1]].forEach(([dx, h]) => { for (let k = -h * lvl; k <= h * lvl; k++) px(g, bx + dx, mid + k, P.hot, 1, 0.8); });
      ctx.fillStyle = P.ink;
      ctx.fillText(shown, g.ox + (bx + 6) * g.cell, g.oy + (by + hC / 2) * g.cell);
    }
  }));
})();
