(() => {
  const { reduce, css, grid, register } = Pixel;

  // Pipeline icons: 12x12 sprites on a 14x14 grid, so a 56px tile gets whole 4px cells.
  // # ink is the device, o coral is the person's words, + cool is the machine, * faint cool, - faint ink.
  const SPRITES = {
    camera: ['...######...', '..#..++..#..', '..#......#..', '..#......#..', '..#......#..', '..#.oooo.#..', '..#..oo..#..', '..#......#..', '..#......#..', '..#......#..', '..#..--..#..', '...######...'],
    lipsShut: ['............', '............', '............', '...oo..oo...', '..oooooooo..', '.oooooooooo.', 'o..........o', '.oooooooooo.', '..oooooooo..', '....oooo....', '............', '............'],
    lipsOpen: ['............', '............', '............', '...oo..oo...', '..oooooooo..', '.oooooooooo.', 'oo########oo', '..########..', '.oooooooooo.', '..oooooooo..', '....oooo....', '............'],
    context: ['.#####....+.', '#.....#..+++', '#.###.#...+.', '#.....#.....', '.#####......', '.#..........', '......ooooo.', '.....o.....o', '.....o.ooo.o', '.....o.....o', '......ooooo.', '..........o.'],
    out: ['........o...', '....#....o..', '...##.o...o.', '.####..o..o.', '.####..o..o.', '...##.o...o.', '....#....o..', '........o...', '............', '.----.---...', '............', '.ooo.oooo...'],
  };
  const ALPHA = { '*': 0.4 };

  const pipe = document.querySelector('.pipe');
  const arts = [...document.querySelectorAll('canvas.node-art')];
  let lit = -1, litAt = -1;
  // Read the packet's animated position so the lit step matches it in both the row and the stacked layout.
  function active(t) {
    if (reduce || !pipe) return -1;
    if (t === litAt) return lit;
    litAt = t;
    const s = getComputedStyle(pipe, '::after'), box = pipe.getBoundingClientRect(), down = s.animationName === 'packet-v';
    const p = parseFloat(down ? s.top : s.left) + 3.5;
    lit = -1;
    arts.forEach((cv, i) => { const b = cv.getBoundingClientRect(); if ((down ? b.top - box.top : b.left - box.left) <= p) lit = i; });
    return lit;
  }

  // Whole device pixels per cell, so edges stay crisp at 1x and 2x.
  function cell(g, x, y, c, a) {
    const s = g.cell;
    g.ctx.globalAlpha = a; g.ctx.fillStyle = c;
    g.ctx.fillRect(Math.round(g.ox + (x + 1) * s), Math.round(g.oy + (y + 1) * s), Math.max(1, Math.round(s * 0.86)), Math.max(1, Math.round(s * 0.86)));
  }
  const draw = (g, rows, a, dx = 0) => rows.forEach((row, y) => [...row].forEach((ch, x) => { if (g.C[ch]) cell(g, x + dx, y, g.C[ch], a * (ALPHA[ch] || 1)); }));
  const put = (rows, x, y, ch) => { rows[y] = rows[y].slice(0, x) + ch + rows[y].slice(x + 1); };
  const tick = (t, ms) => Math.floor(t / ms);

  // Each returns the frame's rows. t is null under reduced motion, which gets the resting frame.
  const FRAMES = {
    camera(t, on) {
      const rows = SPRITES.camera.slice();
      if (t === null) return rows;
      // A scan line sweeps the screen looking for the mouth.
      const y = 2 + (tick(t, on ? 90 : 200) % 12);
      if (y <= 9) for (let x = 3; x <= 8; x++) if (rows[y][x] === '.') put(rows, x, y, on ? '+' : '*');
      return rows;
    },
    lips(t, on) {
      const open = t !== null && [0, 1, 1, 0, 1, 0, 0, 1][tick(t, on ? 150 : 400) % 8];
      const rows = (open ? SPRITES.lipsOpen : SPRITES.lipsShut).slice();
      // Tracking landmarks on the mouth corners; the centre ones float above and below and follow the jaw.
      put(rows, 0, 6, '+'); put(rows, 11, 6, '+');
      rows.marks = [[5.5, 1.5], [5.5, open ? 11.5 : 10.5]];
      return rows;
    },
    context(t, on) {
      const rows = SPRITES.context.slice();
      if (t === null) return rows;
      // The reply's first letter flickers between look-alikes while the model thinks, then settles in coral.
      const ph = tick(t, on ? 110 : 240) % 14;
      if (ph < 6) {
        put(rows, 7, 8, ph % 2 ? '-' : '+');
        if (ph % 2) { put(rows, 10, 0, '.'); put(rows, 9, 1, '.'); put(rows, 11, 1, '.'); put(rows, 10, 2, '.'); }
      }
      return rows;
    },
    voice(t, on) {
      const rows = Array(12).fill('............');
      [4, 8, 10, 8, 10, 6].forEach((h0, i) => {
        let h = h0;
        if (t !== null) h = 2 * Math.round((h0 / 2) * (0.4 + 0.65 * Math.abs(Math.sin(t / (on ? 140 : 520) + i * 1.9) * Math.cos(t / (on ? 330 : 1100) + i))));
        h = Math.max(2, Math.min(10, h));
        for (let y = 6 - h / 2; y < 6 + h / 2; y++) put(rows, i * 2, y, 'o');
      });
      return rows;
    },
    out(t, on) {
      const rows = SPRITES.out.slice();
      if (t === null) return rows;
      // The outer sound ring pulses and the caption types itself out.
      if (tick(t, on ? 200 : 500) % 3 === 0) for (let y = 0; y < 8; y++) for (let x = 8; x < 12; x++) if (rows[y][x] === 'o') put(rows, x, y, '.');
      const typed = 1 + (tick(t, on ? 110 : 260) % 16);
      for (let x = typed; x < 12; x++) if (rows[11][x] === 'o') put(rows, x, 11, '.');
      if (typed < 9 && tick(t, 220) % 2) put(rows, typed, 11, '+');
      return rows;
    },
  };

  arts.forEach((cv, i) => register(cv, () => {
    const g = grid(cv, 14, 14);
    g.C = { '#': css('--ink'), o: css('--accent'), '+': css('--cool'), '*': css('--cool'), '-': '#c9cace' };
    return g;
  }, (g, t) => {
    const on = active(t) === i, frame = FRAMES[cv.dataset.icon];
    if (on) { g.ctx.globalAlpha = 0.08; g.ctx.fillStyle = g.C.o; g.ctx.fillRect(0, 0, cv.width, cv.height); }
    // Voice bars sit half a cell right so the six of them centre in the tile.
    const rows = frame && frame(reduce ? null : t, on), a = on ? 1 : 0.86;
    if (rows) draw(g, rows, a, cv.dataset.icon === 'voice' ? 0.5 : 0);
    rows?.marks?.forEach(([x, y]) => cell(g, x, y, g.C['+'], a));
    g.ctx.globalAlpha = 1;
  }));
})();
