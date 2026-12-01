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

  // Heads are 13 wide, centre column 6, top row at cy - 8, eyes on row 8.
  // H hair, h hair light, K hat, k hat fold, S skin, s skin shade, B brow (the glasses frame stands in), E eye, N nose, M mouth.
  const HEADS = {
    crop: [
      '.............',
      '...HhHhHhH...',
      '..HHHHHHHHH..',
      '.HHHHHHHHHHH.',
      '.HHHHHHHHHHH.',
      '.HSSSSSSSSSH.',
      '.SSBBSSSBBSs.',
      'SSSSSSSSSSSsS',
      'SSSSESSSESSsS',
      '.SSSSSSSSSSs.',
      '.SSSSSNSSSSs.',
      '..SSSSSSSSs..',
      '..SSSMMMSSs..',
      '...SSSSSSs...',
      '....sSSSs....',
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
      'SSSSESSSESSsS',
      '.SSSSSSSSSSs.',
      '.SSSSSNSSSSs.',
      '..SSSSSSSSs..',
      '..SSSMMMSSs..',
      '...SSSSSSs...',
      '....sSSSs....',
      '.....sss.....',
    ],
    beanie: [
      '....KKKKK....',
      '..KKKKKKKKK..',
      '.KKKKKKKKKKK.',
      '.KKKKKKKKKKK.',
      '.kkkkkkkkkkk.',
      '.HSSSSSSSSSH.',
      '.SSBBSSSBBSs.',
      'SSSSSSSSSSSsS',
      'SSSSESSSESSsS',
      '.SSSSSSSSSSs.',
      '.SSSSSNSSSSs.',
      '..SSSSSSSSs..',
      '..SSSMMMSSs..',
      '...SSSSSSs...',
      '....sSSSs....',
      '.....sss.....',
    ],
    long: [
      '....hhHHH....',
      '..HHhhHHHHH..',
      '.HHHHHHHHHHH.',
      'HHHHHHHHHHHHH',
      'HHHHSSSSHHHHH',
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
      '.HHH.sss.HHH.',
      '.HH.......HH.',
      '.HH.......HH.',
    ],
  };
  const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const mix = (a, b, k) => '#' + hex(a).map((v, i) => Math.round(v + (hex(b)[i] - v) * k).toString(16).padStart(2, '0')).join('');

  document.querySelectorAll('canvas.hack').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 84 : 160, 44), (g, ms) => {
    const { cols, rows, ctx } = g;
    const narrow = cols < 160, offX = narrow ? 38 : 0;
    const t = reduce ? lines[0].b + 300 : ms % END;
    const P = {
      ink: '#2a2a30', hot: css('--accent'), amber: css('--accent-2'), cool: css('--cool'), white: '#ffffff',
      frame: '#d4d5da', sill: '#c4c5cb', sky1: '#eef3fc', sky2: '#e6edfa', water: '#cbd7ee', waterL: '#dde6f6', waterD: '#bccbe6',
      hillFar: '#c6d1c3', hill: '#acbca8', hillD: '#9cad98',
      desk: '#e4e5e9', deskEdge: '#c6c7cd', leg: '#c4c5cb', floor: '#ececef', base: '#dcdde1',
      lap: '#d6d7dc', lapEdge: '#b3b5bc', chair: '#4a4b53', chairLeg: '#9a9ba3', shoe: '#2f3036',
      gg: '#c8472b', ggD: '#a83b25', ggL: '#d9694c',
    };
    const buf = new Array(cols * rows);
    const set = (x, y, c) => { x = Math.round(x) - offX; y = Math.round(y); if (x >= 0 && x < cols && y >= 0 && y < rows) buf[y * cols + x] = c; };
    const rect = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) set(x, y, typeof c === 'function' ? c(x, y) : c); };

    const cur = lines.find((l) => t >= l.a && t < l.hold);
    const word = cur && cur.words.find((w) => t >= w.a && t < w.b);
    let level = cur ? 0 : -1;
    if (word) { const s = Math.sin(Math.PI * (t - word.a) / (word.b - word.a)); level = s > 0.75 && word.w.length > 3 ? 2 : s > 0.3 ? 1 : 0; }
    const cheer = !reduce && cur && t > cur.b && t < cur.b + 900;

    rect(offX, 40, cols - 1 + offX, rows - 1, P.floor);
    rect(offX, 39, cols - 1 + offX, 39, P.base);

    // Window behind the table: the Golden Gate over the bay, Marin on the left, the city on the right.
    const W0 = 4, W1 = 155, WT = 2, WB = 25, water = 23, deck = 19, TOP = 4, T1 = 56, T2 = 104;
    rect(W0, WT, W1, WB, (x, y) => (y >= water ? (y === water ? P.waterD : P.water) : y < 11 || (y === 11 && bay(x, y) < 0.5) ? P.sky1 : P.sky2));
    if (!reduce) for (let i = 0; i < 9; i++) {
      const y = water + 1 + (i % 2), x = W0 + 6 + ((i * 37 + Math.floor(ms / 900) * (i % 2 ? 1 : -1)) % 140 + 140) % 140;
      rect(x, y, x + 2, y, P.waterL);
    }
    // Main cable: 2:1 steps down to the anchorages, a smooth sag across the main span.
    const cableY = (x) => {
      if (x <= T1) return TOP + Math.floor((T1 - x) / 2);
      if (x >= T2) return TOP + Math.floor((x - T2) / 2);
      const u = (x - (T1 + T2) / 2) / ((T2 - T1) / 2);
      return Math.round(TOP + (deck - 2 - TOP) * (1 - u * u));
    };
    const hang = mix(P.sky2, P.gg, 0.35);
    for (let x = T1 - 30; x <= T2 + 30; x++) {
      const y = cableY(x), yn = cableY(x + 1);
      if (y < deck) for (let k = y + 2; k < deck; k++) if (x % 3 === 0 && x !== T1 && x !== T2) set(x, k, hang);
      for (let k = Math.min(y, yn); k <= Math.max(y, yn); k++) if (k < deck) set(x + (k === y ? 0 : yn > y ? 1 : 0), k, P.ggL);
      set(x, y, P.gg);
    }
    rect(T1 - 32, deck, T2 + 32, deck, P.gg); rect(T1 - 32, deck + 1, T2 + 32, deck + 1, P.ggD);
    for (const tx of [T1, T2]) {
      rect(tx - 1, TOP - 1, tx - 1, water, P.gg); rect(tx + 1, TOP - 1, tx + 1, water, P.ggD);
      for (const y of [TOP, TOP + 5, TOP + 10, deck + 2]) set(tx, y, P.gg);
      rect(tx - 2, water - 1, tx + 2, water - 1, P.ggD);
    }
    // Hills after the bridge, so the deck runs into the land.
    for (let x = W0; x <= W1; x++) {
      const far = 9 * Math.exp(-(((x - 14) / 15) ** 2)) + 3 * Math.exp(-(((x - 150) / 9) ** 2));
      const near = 6 * Math.exp(-(((x - 8) / 14) ** 2)) + 5 * Math.exp(-(((x - 144) / 12) ** 2)) + 2 * Math.exp(-(((x - 28) / 6) ** 2));
      for (let y = Math.round(water - far); y < water; y++) set(x, y, P.hillFar);
      for (let y = Math.round(water - near); y < water; y++) set(x, y, y === water - 1 ? P.hillD : P.hill);
    }
    // City blocks on the right shore.
    for (const [x, w, h] of [[131, 2, 3], [134, 3, 5], [138, 2, 4], [141, 3, 2]]) rect(x, water - h, x + w - 1, water - 1, '#d5dbe8');
    rect(W0 - 1, WT - 1, W1 + 1, WT - 1, P.frame); rect(W0 - 1, WT - 1, W0 - 1, WB, P.frame); rect(W1 + 1, WT - 1, W1 + 1, WB, P.frame);
    rect(W0 - 2, WB + 1, W1 + 2, WB + 1, P.sill);

    // A front-facing teammate seated behind the table.
    const blink = (seed) => (ms + seed) % 4100 < 130;
    function under(cx, o) {
      rect(cx - 6, 37, cx + 6, 37, P.chair);
      rect(cx, 38, cx, 41, P.chairLeg); rect(cx - 6, 42, cx + 6, 42, P.chairLeg);
      set(cx - 6, 43, P.shoe); set(cx + 6, 43, P.shoe);
      rect(cx - 4, 37, cx - 2, 42, o.pants); rect(cx + 2, 37, cx + 4, 42, o.pants);
      rect(cx - 5, 43, cx - 2, 43, P.shoe); rect(cx + 2, 43, cx + 5, 43, P.shoe);
    }
    function person(cx, o) {
      const cy = 17, top = cy + 8;
      for (let y = top; y <= 33; y++) {
        const k = y - top, hw = [5, 8, 9][k] ?? 10;
        for (let x = cx - hw; x <= cx + hw; x++) set(x, y, Math.abs(x - cx) >= 8 && k >= 2 ? o.shirtD : o.shirt);
      }
      if (o.collar) { rect(cx - 2, top, cx + 2, top, o.collar); set(cx, top, o.skinD); set(cx - 1, top + 1, o.collar); set(cx + 1, top + 1, o.collar); }
      if (o.cheer) for (const s of [-1, 1]) { rect(Math.min(cx + 8 * s, cx + 10 * s), cy - 3, Math.max(cx + 8 * s, cx + 10 * s), top + 2, o.shirtD); rect(Math.min(cx + 8 * s, cx + 10 * s), cy - 6, Math.max(cx + 8 * s, cx + 10 * s), cy - 4, o.skin); }
      const spr = HEADS[o.head], map = { H: o.hair, h: o.hairL, K: o.hat, k: o.hatD, S: o.skin, s: o.skinD, B: o.skin, N: o.skinD, M: o.lip, E: blink(o.seed) ? o.skinD : P.ink };
      for (let r = 0; r < spr.length; r++) for (let c = 0; c < 13; c++) { const ch = spr[r][c]; if (ch !== '.') set(cx - 6 + c, cy - 8 + r, map[ch]); }
      // Thin frames: a rim around each eye, a bridge, temples back to the ears.
      const gc = o.glasses, lo = o.browline ? mix(o.skin, gc, 0.35) : mix(gc, o.skin, 0.35), lens = mix(o.skin, '#ffffff', 0.45), ey = cy;
      for (const s of [-1, 1]) {
        const ex = cx + 2 * s;
        rect(ex - 1, ey - 1, ex + 1, ey - 1, gc);
        set(ex - 1, ey, lens); set(ex + 1, ey, lens);
        rect(ex - 1, ey + 1, ex + 1, ey + 1, lo);
        set(cx + 4 * s, ey, gc); set(cx + 5 * s, ey - 1, gc);
      }
      set(cx, ey - 1, gc);
      const my = cy + 4;
      if (o.cheer) { rect(cx - 2, my - 1, cx + 2, my - 1, o.lip); rect(cx - 1, my, cx + 1, my, P.ink); }
      else if (o.talk && level === 1) { set(cx - 1, my, P.hot); set(cx, my, P.ink); set(cx + 1, my, P.hot); set(cx, my + 1, P.hot); }
      else if (o.talk && level === 2) { rect(cx - 1, my - 1, cx + 1, my - 1, P.hot); rect(cx - 1, my, cx + 1, my, P.ink); rect(cx - 1, my + 1, cx + 1, my + 1, P.hot); }
      else if (o.talk && cur) rect(cx - 1, my, cx + 1, my, P.hot);
    }
    const laptop = (cx) => {
      rect(cx - 7, 27, cx + 7, 33, P.lap);
      rect(cx - 7, 27, cx + 7, 27, P.lapEdge); rect(cx - 7, 28, cx - 7, 33, P.lapEdge); rect(cx + 7, 28, cx + 7, 33, P.lapEdge);
      rect(cx - 1, 30, cx + 1, 31, P.white);
      rect(cx - 9, 34, cx + 9, 34, P.lapEdge);
    };

    const xs = narrow ? [45, 68, 92, 115] : [44, 68, 92, 116];
    const team = [
      { head: 'crop', skin: '#f0d9c8', skinD: '#e0c3ae', hair: '#1d1a19', hairL: '#3a3433', shirt: '#6f8073', shirtD: '#5f6f63', lip: '#c98f80', pants: '#3f4150', glasses: '#3a3b42', seed: 300 },
      { head: 'part', skin: '#ecd6c6', skinD: '#dcc0ad', hair: '#3a2c25', hairL: '#5a463b', shirt: '#4b4f5c', shirtD: '#3f424d', collar: '#ffffff', lip: '#c98f80', pants: '#2f3240', glasses: '#2a2a30', browline: true, talk: true, seed: 0 },
      { head: 'beanie', skin: '#d9b496', skinD: '#c49d80', hair: '#2b2321', hat: '#8fa3c8', hatD: '#7a8fb6', shirt: '#2f3036', shirtD: '#26272c', lip: '#a87866', pants: '#5b6478', glasses: '#7a5236', seed: 1500 },
      { head: 'long', skin: '#efd4c0', skinD: '#dfbda7', hair: '#6b3f2a', hairL: '#87543a', shirt: '#cfc6b8', shirtD: '#bdb4a6', lip: '#c98f80', pants: '#3f4150', glasses: '#8b8c95', seed: 2600 },
    ];
    team.forEach((m, i) => under(xs[i], m));
    team.forEach((m, i) => person(xs[i], { ...m, cheer: i === 3 && cheer }));

    // Table, laptops, the phone on the call, a pizza box and cans.
    rect(20, 34, 140, 35, P.desk); rect(20, 36, 140, 36, P.deskEdge);
    rect(24, 37, 25, 42, P.leg); rect(135, 37, 136, 42, P.leg);
    xs.forEach(laptop);
    rect(77, 35, 83, 35, '#2f3036'); rect(78, 34, 82, 34, cur ? '#4a5a8c' : '#3a3b42'); if (cur) set(80, 34, P.hot);
    rect(22, 32, 34, 33, '#dcc099'); rect(22, 31, 34, 31, '#c9a77f'); rect(22, 33, 34, 33, '#cdb08a');
    rect(23, 29, 33, 30, '#e3c9a4'); rect(23, 29, 33, 29, '#cfae86');
    for (const [x, c, d] of [[129, '#8fa3c8', '#7a8fb6'], [133, P.amber, '#e09a26']]) { rect(x, 29, x + 2, 33, c); rect(x + 2, 29, x + 2, 33, d); rect(x, 30, x, 32, mix(c, '#ffffff', 0.4)); rect(x, 28, x + 2, 28, '#c9cad0'); rect(x, 31, x + 2, 31, mix(c, '#ffffff', 0.7)); }

    // Tracking box closes in on the silent speaker's lips.
    if (cur) {
      const S = xs[1], my = 21, lt = t - cur.a, pad = lt < 360 ? Math.ceil((360 - lt) / 120) : 0;
      const x0 = S - 6 - pad, x1 = S + 6 + pad, y0 = my - 2 - pad, y1 = my + 3 + pad;
      for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) { set(x, y, P.cool); set(x + dx, y, P.cool); set(x, y + dy, P.cool); }
    }

    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) { const c = buf[y * cols + x]; if (c) px(g, x, y, c, 1, 0.9); }

    ctx.textBaseline = 'middle';

    // What the phone speaks, in the teammate's own voice. The dotted tail rises from the phone.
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
      const tailX = 80 - offX, phase = reduce ? 0 : Math.floor(ms / 160) % 3;
      for (let y = 32; y >= by + hC; y--) if ((32 - y + 3 - phase) % 3 === 0) px(g, tailX, y, P.ink, 0.55, 0.45);
      const mid = by + Math.floor(hC / 2), lvl = word ? 1 : 0;
      [[2, 1], [3, 2], [4, 1]].forEach(([dx, h]) => { for (let k = -h * lvl; k <= h * lvl; k++) px(g, bx + dx, mid + k, P.hot, 1, 0.8); });
      ctx.fillStyle = P.ink;
      ctx.fillText(shown, g.ox + (bx + 6) * g.cell, g.oy + (by + hC / 2) * g.cell);
    }
  }));
})();
