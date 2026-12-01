(() => {
  const { reduce, css, grid, px, register, bay } = Pixel;

  // Proof of concept: hour 35 at Cal Hacks. Four students at one table. The asker talks out loud,
  // Austin answers silently, the camera tracks his lips, and the phone speaks his words in his own voice.
  const DIALOGUE = [
    ['ask', 'Hey Austin, how do you feel about this hackathon?'],
    ['austin', 'Honestly? Best weekend of my life.'],
    ['ask', 'Wait, is that really your voice?'],
    ['austin', "Yep. I didn't make a sound."],
  ];
  const lines = (() => {
    let t = 600;
    return DIALOGUE.map(([who, text]) => {
      const words = text.split(' ').map((w) => { const d = 200 + w.length * 55, o = { w, a: t, b: t + d }; t += d + 70; return o; });
      const line = { who, words, a: words[0].a, b: t, hold: t + (who === 'ask' ? 1100 : 1700) };
      t = line.hold + 450;
      return line;
    });
  })();
  const END = lines.at(-1).hold + 600;

  // Heads, centre column 6, top row at cy - 8, eyes on row 8. Rows may run past column 12 (the asker's brim).
  // H hair, h hair light, K hat, k hat strap or band, R brim, S skin, s skin shade, B brow (the glasses frame stands in),
  // E eye, N nose, M mouth.
  const HEADS = {
    // Forward cap, head turned toward Austin on his right.
    turn: [
      '...KKKKKK......',
      '..KKKKKKKKK....',
      '.KKKKKKKKKKK...',
      '.KKKKKKKKKKK...',
      '.HkkkkkkkkkRRRR',
      '.HHsssssssss...',
      '.HHSSSSSSSSSS..',
      '.HSSSSSSSSSSS..',
      '.SsSSSESSSESS..',
      '.SsSSSSSSSSSS..',
      '..sSSSSSSSSSSN.',
      '..sSSSSSSSSSS..',
      '...sSSSSMMMS...',
      '....sSSSSSS....',
      '.....sSSSS.....',
      '....sss........',
    ],
    // Side part, swept to his left.
    part: [
      '....HHHHH....',
      '..HHHHHHHHH..',
      '.HHhhhhhHHHH.',
      '.HHHHHHHHHHH.',
      '.HHSSHHHHHHH.',
      '.HSSSSSHHHHH.',
      '.HSSSSSSSSHs.',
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
    // Full textured fringe down to the frames.
    fringe: [
      '...HHHHHHH...',
      '..HHHHHHHHH..',
      '.HHhhhhhhHHH.',
      'HHHHHHHHHHHHH',
      'HHHHHHHHHHHHH',
      '.HHSHHHSHHSH.',
      '.HSSSSSSSSSH.',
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
    // Snapback worn backwards: the opening and strap face us.
    snap: [
      '......K......',
      '...KKKKKKK...',
      '..KKKKKKKKK..',
      '.KKKKHHHKKKK.',
      '.KKKkkkkkKKK.',
      '.HSSSSSSSSSH.',
      '.HSSSSSSSSsH.',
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
  };
  const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
  const mix = (a, b, k) => '#' + hex(a).map((v, i) => Math.round(v + (hex(b)[i] - v) * k).toString(16).padStart(2, '0')).join('');
  const hash = (n) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };

  document.querySelectorAll('canvas.hack').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 84 : 160, 44), (g, ms) => {
    const { cols, rows, ctx } = g;
    const narrow = cols < 160, offX = narrow ? 38 : 0, dpr = Math.min(devicePixelRatio || 1, 2);
    const t = reduce ? lines[1].b + 300 : ms % END;
    const P = {
      ink: '#2a2a30', hot: css('--accent'), amber: css('--accent-2'), cool: css('--cool'), white: '#ffffff',
      frame: '#d4d5da', sill: '#c4c5cb', sky1: '#eef3fc', sky2: '#e6edfa', water: '#cbd7ee', waterL: '#dde6f6', waterD: '#bccbe6',
      hillFar: '#c6d1c3', hill: '#acbca8', hillD: '#9cad98',
      desk: '#e4e5e9', deskEdge: '#c6c7cd', leg: '#c4c5cb', floor: '#ececef', base: '#dcdde1',
      silver: '#d9dadf', silverL: '#eef0f3', grey: '#8e9098', greyL: '#a4a6ad', lapBase: '#b9bbc2',
      mouth: '#6b3d38', chair: '#4a4b53', chairLeg: '#9a9ba3', shoe: '#2f3036', string: '#eceef1',
      gg: '#c8472b', ggD: '#a83b25', ggL: '#d9694c',
    };
    const buf = new Array(cols * rows);
    const set = (x, y, c) => { x = Math.round(x) - offX; y = Math.round(y); if (x >= 0 && x < cols && y >= 0 && y < rows) buf[y * cols + x] = c; };
    const rect = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) set(x, y, typeof c === 'function' ? c(x, y) : c); };

    const cur = lines.find((l) => t >= l.a && t < l.hold);
    const word = cur && cur.words.find((w) => t >= w.a && t < w.b);
    let level = cur ? 0 : -1;
    if (word) { const s = Math.sin(Math.PI * (t - word.a) / (word.b - word.a)); level = s > 0.75 && word.w.length > 3 ? 2 : s > 0.3 ? 1 : 0; }
    const asking = cur?.who === 'ask', answering = cur?.who === 'austin';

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

    // Students seated behind the table.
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
      // Hoodie: the hood bunches behind the neck, drawstrings hang down the chest.
      if (o.hood) {
        rect(cx - 5, top - 1, cx - 2, top - 1, o.shirtD); rect(cx + 2, top - 1, cx + 5, top - 1, o.shirtD);
        rect(cx - 6, top, cx + 6, top, o.shirtD); rect(cx - 1, top, cx + 1, top, o.shirt);
        for (const s of [-1, 1]) { rect(cx + s, top + 1, cx + s, top + 2, P.string); }
      }
      const hx = cx + (o.lean || 0);
      const spr = HEADS[o.head], map = { H: o.hair, h: o.hairL, K: o.hat, k: o.hatD, R: o.brim, S: o.skin, s: o.skinD, B: o.skin, N: o.skinD, M: o.lip, E: blink(o.seed) ? o.skinD : P.ink };
      for (let r = 0; r < spr.length; r++) for (let c = 0; c < spr[r].length; c++) { const ch = spr[r][c]; if (ch !== '.') set(hx - 6 + c, cy - 8 + r, map[ch]); }
      // Thin frames: a rim around each eye, a bridge, temples back to the ears.
      const gc = o.glasses, lo = mix(o.skin, gc, o.browline ? 0.15 : 0.3), lens = mix(o.skin, '#ffffff', 0.45), ey = cy;
      const [e0, e1] = o.turn ? [0, 4] : [-2, 2];
      for (const e of [e0, e1]) {
        const ex = hx + e;
        rect(ex - 1, ey - 1, ex + 1, ey - 1, gc);
        set(ex - 1, ey, lens); set(ex + 1, ey, lens);
        rect(ex - 1, ey + 1, ex + 1, ey + 1, lo);
      }
      set(hx + e0 - 2, ey, gc); set(hx + e1 + 2, ey, gc); set(hx + (e0 + e1) / 2, ey - 1, gc);
      if (o.turn) rect(hx - 4, ey - 1, hx - 3, ey - 1, gc);
      else { set(hx - 5, ey - 1, gc); set(hx + 5, ey - 1, gc); }
      // Mouth: Austin mouths in coral, the asker talks out loud with an ink opening.
      const mx = hx + (o.turn ? 3 : 0), my = cy + 4, lv = o.speaking ? level : -1, open = o.silent ? P.hot : o.lip;
      if (o.silent && lv === 1) { set(mx - 1, my, open); set(mx, my, P.ink); set(mx + 1, my, open); set(mx, my + 1, open); }
      else if (o.silent && lv === 2) { rect(mx - 1, my - 1, mx + 1, my - 1, open); rect(mx - 1, my, mx + 1, my, P.ink); rect(mx - 1, my + 1, mx + 1, my + 1, open); }
      else if (o.silent && lv === 0) rect(mx - 1, my, mx + 1, my, P.hot);
      else if (lv === 1) { set(mx - 1, my, open); set(mx, my, P.mouth); set(mx + 1, my, open); }
      else if (lv === 2) { rect(mx - 1, my, mx + 1, my, P.mouth); set(mx, my + 1, open); set(mx - 1, my + 1, o.skinD); set(mx + 1, my + 1, o.skinD); }
    }
    // Laptop lid seen from behind, with its base on the table.
    const laptop = (cx, mac) => {
      const body = mac ? P.silver : P.grey, rim = mac ? P.silverL : P.greyL;
      rect(cx - 7, 28, cx + 7, 33, body);
      rect(cx - 7, 28, cx + 7, 28, rim); rect(cx - 7, 29, cx - 7, 33, rim); rect(cx + 7, 29, cx + 7, 33, rim);
      if (mac) { set(cx, 30, P.silverL); set(cx - 1, 31, P.silverL); set(cx + 1, 31, P.silverL); set(cx, 32, P.silverL); }
      else set(cx, 30, P.greyL);
      rect(cx - 9, 34, cx + 9, 34, P.lapBase);
    };
    // Typing: hands at the keyboard on both sides of the lid, lifting at their own rhythm, with pauses.
    const typeHands = (cx, o, every, seed) => {
      const k = Math.floor((ms + seed) / every), busy = !reduce && (ms + seed) % 5600 < 4000;
      const lift = busy ? (hash(k + seed) < 0.5 ? -1 : 1) : 0;
      for (const s of [-1, 1]) {
        const y = lift === s ? 32 : 33;
        set(cx + 8 * s, y, o.skinD); set(cx + 7 * s, y, o.skin);
        if (y === 32) set(cx + 7 * s, 33, P.silver);
      }
    };

    const xs = narrow ? [45, 68, 92, 115] : [44, 68, 92, 116];
    const [A, S, T, U] = xs;
    const hair = { hair: '#18171a', hairL: '#403f48' };
    const lipOf = (skin) => mix(skin, '#b86e5e', 0.5);
    const asker = { head: 'turn', turn: true, lean: 1, skin: '#e8c8ae', skinD: '#d4b096', ...hair, hair: '#141416', hat: '#3f4a6b', hatD: '#343d5a', brim: '#2c3450', shirt: '#b7bac3', shirtD: '#a3a6b0', lip: lipOf('#e8c8ae'), pants: '#3f4150', glasses: '#2a2a30', speaking: asking, seed: 300 };
    const austin = { head: 'part', skin: '#f2d7c3', skinD: '#e0c0aa', ...hair, shirt: '#6a7894', shirtD: '#5a6884', hood: true, lip: '#c98f80', pants: '#2f3240', glasses: '#2a2a30', browline: true, silent: answering, speaking: answering, seed: 0 };
    const typer1 = { head: 'fringe', skin: '#edd0b9', skinD: '#dab9a0', ...hair, hair: '#1f1b1a', hairL: '#45403f', shirt: '#7f9483', shirtD: '#6f8473', hood: true, lip: lipOf('#edd0b9'), pants: '#3f4150', glasses: '#8b8c95', seed: 2600 };
    const typer2 = { head: 'snap', skin: '#f0d3bd', skinD: '#dcbba3', ...hair, hat: '#8fa3c8', hatD: '#d6d7dc', shirt: '#e8c48c', shirtD: '#d8b077', lip: lipOf('#f0d3bd'), pants: '#5b6478', glasses: '#7a5236', seed: 1500 };
    [[A, asker], [S, austin], [T, typer1], [U, typer2]].forEach(([x, o]) => under(x, o));
    [[A, asker], [S, austin], [T, typer1], [U, typer2]].forEach(([x, o]) => person(x, o));

    // Table, laptops, the phone on the call, a pizza box and cans.
    rect(20, 34, 140, 35, P.desk); rect(20, 36, 140, 36, P.deskEdge);
    rect(24, 37, 25, 42, P.leg); rect(135, 37, 136, 42, P.leg);
    // The asker has no laptop: forearms rest on the table, one hand lifts as he talks.
    const gesture = asking && level > 0;
    for (const s of [-1, 1]) rect(Math.min(A + 5 * s, A + 9 * s), 33, Math.max(A + 5 * s, A + 9 * s), 33, asker.shirtD);
    set(A - 4, 33, asker.skin); set(A - 3, 33, asker.skinD);
    if (gesture) { rect(A + 5, 32, A + 6, 32, asker.shirtD); set(A + 4, 31, asker.skin); set(A + 5, 31, asker.skinD); }
    else { set(A + 4, 33, asker.skin); set(A + 3, 33, asker.skinD); }
    laptop(S, false); laptop(T, true); laptop(U, true);
    typeHands(T, typer1, 130, 2600); typeHands(U, typer2, 190, 1500);
    rect(77, 35, 83, 35, '#2f3036'); rect(78, 34, 82, 34, answering ? '#4a5a8c' : '#3a3b42'); if (answering) set(80, 34, P.hot);
    rect(21, 32, 32, 33, '#dcc099'); rect(21, 31, 32, 31, '#c9a77f'); rect(21, 33, 32, 33, '#cdb08a');
    rect(22, 29, 31, 30, '#e3c9a4'); rect(22, 29, 31, 29, '#cfae86');
    for (const [x, c, d] of [[129, '#8fa3c8', '#7a8fb6'], [133, P.amber, '#e09a26']]) { rect(x, 29, x + 2, 33, c); rect(x + 2, 29, x + 2, 33, d); rect(x, 30, x, 32, mix(c, '#ffffff', 0.4)); rect(x, 28, x + 2, 28, '#c9cad0'); rect(x, 31, x + 2, 31, mix(c, '#ffffff', 0.7)); }

    // Tracking box closes in on Austin's lips while he mouths.
    if (answering) {
      const my = 21, lt = t - cur.a, pad = lt < 360 ? Math.ceil((360 - lt) / 120) : 0;
      const x0 = S - 6 - pad, x1 = S + 6 + pad, y0 = my - 2 - pad, y1 = my + 3 + pad;
      for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) { set(x, y, P.cool); set(x + dx, y, P.cool); set(x, y + dy, P.cool); }
    }

    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) { const c = buf[y * cols + x]; if (c) px(g, x, y, c, 1, 0.9); }

    // Speech: a plain bubble from the asker, who talks out loud, and a voice bubble from the phone,
    // which speaks Austin's silent words. Both sit above the heads and stay inside the crop.
    if (cur) {
      const phone = cur.who === 'austin';
      const shown = cur.words.filter((w) => t >= w.a).map((w) => w.w).join(' ');
      const bf = Math.max(Math.round(12 * dpr), Math.round(g.cell * 2.1));
      ctx.font = `500 ${bf}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      const full = ctx.measureText(cur.words.map((w) => w.w).join(' ')).width;
      const inset = phone ? 6 : 3, wC = Math.min(cols - 2, Math.ceil(full / g.cell) + inset + 3), hC = Math.ceil(bf / g.cell) + 3;
      const bx = Math.max(1, Math.min(cols - wC - 1, (phone ? 76 : 24) - offX)), by = 2;
      for (let y = by; y < by + hC; y++) for (let x = bx; x < bx + wC; x++) {
        const edge = y === by || y === by + hC - 1 || x === bx || x === bx + wC - 1;
        const corner = (y === by || y === by + hC - 1) && (x === bx || x === bx + wC - 1);
        if (!corner) px(g, x, y, edge ? P.ink : P.white, 1, 1);
      }
      if (phone) {
        const tailX = 80 - offX, phase = reduce ? 0 : Math.floor(ms / 160) % 3;
        for (let y = 32; y >= by + hC; y--) if ((32 - y + 3 - phase) % 3 === 0) px(g, tailX, y, P.ink, 0.55, 0.45);
        const mid = by + Math.floor(hC / 2), lvl = word ? 1 : 0;
        [[2, 1], [3, 2], [4, 1]].forEach(([dx, h]) => { for (let k = -h * lvl; k <= h * lvl; k++) px(g, bx + dx, mid + k, P.hot, 1, 0.8); });
      } else {
        const tx = Math.max(bx + 2, Math.min(bx + wC - 3, A + 8 - offX));
        px(g, tx, by + hC, P.ink, 1, 1); px(g, tx - 1, by + hC, P.ink, 1, 1); px(g, tx - 1, by + hC + 1, P.ink, 1, 1);
        px(g, tx, by + hC - 1, P.white, 1, 1);
      }
      ctx.fillStyle = P.ink;
      ctx.fillText(shown, g.ox + (bx + inset) * g.cell, g.oy + (by + hC / 2) * g.cell);
    }
  }));
})();
