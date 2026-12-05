(() => {
  const { reduce, css, grid, px, dot, register, bay } = Pixel;

  // Status tiles, one 6 s loop each: training the lip reader, a clinic pilot, an early-access invite.
  const LOOP = 6000, STILL = { train: 5400, pilot: 5600, access: 4300 };
  const ease = (a) => { a = Math.max(0, Math.min(1, a)); return a * a * (3 - 2 * a); };
  const TRAIN_WORDS = ['yellow', 'jello', 'hollow', 'hello', 'hello'], TRAIN_ACC = [0.18, 0.4, 0.58, 0.72, 0.8];
  const PILOT_WORDS = ['water', 'thank you', 'bat', 'hello', 'coffee'], PILOT_OK = [1, 1, 0, 1, 1];
  const PATIENT = { skin: '#ecd6c6', skinD: '#dcc0ad', hairC: '#b9bac0', hair: 'short', shirt: '#8fa3c8', shirtD: '#7d91b6', lip: '#c98f80', scarf: '#e3e4e8' };
  const CLINICIAN = { skin: '#8d6450', skinD: '#7a5443', hairC: '#1f1d1d', hair: 'long', shirt: '#ffffff', shirtD: '#e8e9ec', lip: '#6d4a3c', coat: true };

  document.querySelectorAll('canvas.st-art').forEach((cv) => register(cv, () => grid(cv, 80, 28), (g, ms) => {
    const { cols, rows, ctx, cell } = g, art = cv.dataset.art;
    const t = reduce ? STILL[art] : ms % LOOP, s = reduce ? 0 : ms;
    const P = {
      ink: css('--ink'), hot: css('--accent'), cool: css('--cool'), white: '#ffffff', muted: '#8e9098',
      line: '#d6d6da', faint: '#e3e4e8', edge: '#c4c5cb', node: '#9a9ba3', wire: '#55555f', glass: '#eaf0fb', mouth: '#5b2b2b',
    };
    const buf = new Array(cols * rows), texts = [];
    const set = (x, y, c) => { x = Math.round(x); y = Math.round(y); if (x >= 0 && x < cols && y >= 0 && y < rows) buf[y * cols + x] = c; };
    const rect = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) set(x, y, c); };
    const box = (x0, y0, x1, y1, fill, edge) => {
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const e = y === y0 || y === y1 || x === x0 || x === x1, corner = (y === y0 || y === y1) && (x === x0 || x === x1);
        if (!corner) set(x, y, e ? edge : fill);
      }
    };
    const fs = Math.max(Math.round(cell * 2.6), Math.round(11 * Math.min(devicePixelRatio || 1, 2)));
    ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`;
    const textW = (str) => Math.ceil(ctx.measureText(str).width / cell);
    const text = (str, x, y, color, align = 'left') => texts.push({ str, x, y, color, align });
    const tick = (x, y, c) => [[0, 0], [1, 1], [2, 2], [3, 1], [4, 0], [5, -1], [6, -2]].forEach(([dx, dy]) => set(x + dx, y + dy, c));
    const cross = (x, y, c) => { for (let k = -1; k <= 1; k++) { set(x + k, y + k, c); set(x + k, y - k, c); } };

    function person(cx, cy, o, talk, open, bottom = rows - 1) {
      const shade = (x, y, base, dark, k) => (x - cx > k && bay(x, y) < (x - cx - k) / 5 ? dark : base);
      // torso: shoulders widen under the neck
      for (let y = cy + 6; y <= bottom; y++) {
        const hw = y === cy + 6 ? 4 : y === cy + 7 ? 6 : 7;
        for (let x = cx - hw; x <= cx + hw; x++) {
          const rim = o.coat && (Math.abs(x - cx) === hw || y === cy + 6);
          set(x, y, rim ? P.edge : shade(x, y, o.shirt, o.shirtD, 2));
        }
      }
      if (o.coat) {
        for (let y = cy + 6; y <= cy + 9; y++) {
          const w = cy + 8 - y;
          if (w >= 0) rect(cx - w, y, cx + w, y, P.cool);
          set(cx - w - 1, y, P.edge); set(cx + w + 1, y, P.edge);
        }
        // stethoscope around the neck
        [[-3, 6], [-3, 7], [-3, 8], [-2, 9], [3, 6], [3, 7], [3, 8], [3, 9]].forEach(([dx, dy]) => set(cx + dx, cy + dy, P.ink));
        rect(cx + 2, cy + 10, cx + 4, cy + 10, P.ink);
      }
      rect(cx - 1, cy + 5, cx + 1, cy + 5, o.skinD);
      if (o.scarf) rect(cx - 2, cy + 5, cx + 2, cy + 6, o.scarf);
      for (let y = cy - 5; y <= cy + 5; y++) for (let x = cx - 5; x <= cx + 5; x++)
        if (((x - cx) / 4.4) ** 2 + ((y - cy) / 4.7) ** 2 <= 1) set(x, y, shade(x, y, o.skin, o.skinD, 1));
      if (o.hair === 'long') { rect(cx - 5, cy - 2, cx - 5, cy + 4, o.hairC); rect(cx + 5, cy - 2, cx + 5, cy + 4, o.hairC); }
      for (let y = cy - 6; y <= cy; y++) for (let x = cx - 5; x <= cx + 5; x++) {
        const cap = ((x - cx) / 4.9) ** 2 + ((y - cy + 0.5) / 5.4) ** 2 <= 1;
        if (cap && (y <= cy - 3 || Math.abs(x - cx) >= 4)) set(x, y, o.hairC);
      }
      const blink = !reduce && (s + cx * 97) % 4100 < 120;
      set(cx - 2, cy, blink ? o.skinD : P.ink); set(cx + 2, cy, blink ? o.skinD : P.ink);
      set(cx, cy + 1, o.skinD);
      if (talk && open) { rect(cx - 1, cy + 2, cx + 1, cy + 2, P.mouth); rect(cx - 1, cy + 3, cx + 1, cy + 3, talk); }
      else rect(cx - 1, cy + 3, cx + 1, cy + 3, talk || o.lip);
    }

    if (art === 'train') {
      // Lip crops from video stream into the model, frame after frame.
      const SK = '#e9c9b3', SKD = '#d9b39b', LIP = '#c97a6a';
      const step = s / 70, off = step % 11, first = Math.floor(step / 11);
      for (let j = 0; j < 4; j++) {
        const fx = Math.round(-10 + off + j * 11), fy = 3, shape = (j - first + 400) % 4;
        box(fx, fy, fx + 8, fy + 8, SK, P.ink);
        set(fx + 4, fy + 2, SKD);
        const cy = fy + 5;
        if (shape === 0) { rect(fx + 2, cy, fx + 6, cy, LIP); rect(fx + 3, cy + 1, fx + 5, cy + 1, LIP); }
        else if (shape === 2) { set(fx + 4, cy - 1, LIP); rect(fx + 3, cy, fx + 5, cy, LIP); set(fx + 3, cy, LIP); set(fx + 4, cy, P.mouth); set(fx + 5, cy, LIP); rect(fx + 3, cy + 1, fx + 5, cy + 1, LIP); }
        else { rect(fx + 3, cy - 1, fx + 5, cy - 1, LIP); set(fx + 2, cy, LIP); rect(fx + 3, cy, fx + 5, cy, shape === 1 ? P.mouth : P.white); set(fx + 6, cy, LIP); rect(fx + 3, cy + 1, fx + 5, cy + 1, LIP); }
      }
      // The model: a small network, a wave of activation sweeping through it.
      const mx0 = 31, mx1 = 46, my0 = 1, my1 = 14;
      box(mx0, my0, mx1, my1, P.ink, P.ink);
      const layers = [[34, [3, 5, 7, 9, 11]], [38, [4, 6, 8, 10]], [42, [5, 7, 9]], [44, [7]]];
      for (let l = 0; l < layers.length - 2; l++) for (const ya of layers[l][1]) for (const yb of layers[l + 1][1]) {
        const xa = layers[l][0], xb = layers[l + 1][0];
        for (let x = xa + 1; x < xb; x++) set(x, Math.round(ya + (yb - ya) * (x - xa) / (xb - xa)), P.wire);
      }
      const wave = (s / 90) % 8;
      layers.forEach(([x, ys], l) => ys.forEach((y) => set(x, y, Math.abs(wave - l * 1.4) < 0.9 ? P.cool : P.node)));
      // Output: the model's guess for the same clip, wrong look-alikes early, "hello" once it has learned.
      const e = Math.min(4, Math.floor(t / 1000)), u = t - e * 1000, ok = e >= 3, shown = u > 300 || t >= 5000;
      for (let x = 48; x <= 50; x += 2) set(x, 8, P.line);
      if (u > 150 && u < 330) set(49, 8, P.hot);
      const cx0 = 52, cx1 = 78, cy0 = 3, cy1 = 13;
      box(cx0, cy0, cx1, cy1, P.white, shown && ok ? P.ink : P.line);
      if (shown) {
        text(TRAIN_WORDS[e], cx0 + 3, (cy0 + cy1 + 1) / 2, ok ? P.ink : P.muted);
        if (ok) tick(cx1 - 9, (cy0 + cy1) / 2 + 1, P.hot); else cross(cx1 - 5, (cy0 + cy1) / 2, P.edge);
      } else for (let k = 0; k < 3; k++) if (Math.floor(u / 90) % 3 >= k) set(cx0 + 4 + k * 2, (cy0 + cy1) / 2, P.edge);
      text('mouthing', 15, 16.8, P.muted, 'center'); text('engine', 38.5, 16.8, P.muted, 'center'); text('the words', 65.5, 16.8, P.muted, 'center');
      // Word accuracy climbs a step each epoch, then drains for the next run.
      text('word accuracy', 2, 22.6, P.ink);
      const bx0 = 23, bx1 = 77, prev = e ? TRAIN_ACC[e - 1] : 0;
      let lvl = t >= 5000 ? TRAIN_ACC[4] : prev + (TRAIN_ACC[e] - prev) * ease((u - 350) / 450);
      if (!reduce && t > 5650) lvl *= 1 - ease((t - 5650) / 330);
      const fill = bx0 + Math.round((bx1 - bx0) * lvl);
      rect(bx0, 21, bx1, 23, P.faint);
      if (lvl > 0.01) rect(bx0, 21, fill, 23, P.hot);
    } else if (art === 'pilot') {
      // A clinic: patient and clinician at a table, the phone between them captioning what the patient mouths.
      const i = Math.min(4, Math.floor(t / 1000)), u = t - i * 1000, live = t < 5000;
      const talking = live && u < 520, open = talking && Math.floor(u / 110) % 2 === 0;
      const marked = !live || u > 700, done = PILOT_OK.filter((v, k) => v && (k < i || (k === i && marked))).length;
      rect(5, 2, 7, 8, P.cool); rect(3, 4, 9, 6, P.cool);
      person(16, 13, PATIENT, talking ? P.hot : null, open, 22);
      person(66, 13, CLINICIAN, null, false, 22);
      // Patient's arm on the table; the clinician's pen taps the clipboard to mark each word.
      rect(24, 22, 27, 22, PATIENT.shirt); rect(28, 22, 29, 22, PATIENT.skin);
      const pen = live && u > 600 && u < 820 ? 1 : 0;
      box(49, 15, 56, 22, P.white, P.edge); rect(51, 15, 54, 15, P.ink); rect(51, 19, 54, 19, P.line); rect(51, 21, 53, 21, P.line);
      for (let k = 0; k < 5; k++) set(51 + k, 17, k < i + (marked ? 1 : 0) ? (PILOT_OK[k] ? P.hot : P.edge) : P.line);
      rect(57, 21 - pen, 58, 21 - pen, CLINICIAN.skin); set(56, 20 - pen, P.ink); set(55, 19 - pen, P.ink);
      // Table and phone.
      rect(3, 23, 77, 23, P.faint); rect(3, 24, 77, 24, P.edge);
      for (const lx of [6, 74]) rect(lx, 25, lx, 27, P.edge);
      box(36, 13, 44, 22, P.glass, P.ink); set(40, 14, P.ink);
      if (talking) { rect(39, 18, 41, 18, P.hot); if (open) { set(38, 18, P.hot); set(42, 18, P.hot); rect(39, 19, 41, 19, P.hot); } }
      else rect(38, 18, 42, 18, P.edge);
      // Caption from the phone, then the clinician's mark.
      for (let y = 9; y <= 11; y += 2) set(40, y, P.line);
      const word = PILOT_WORDS[i], ww = textW(word), bw = ww + 14, bx0 = 40 - Math.floor(bw / 2);
      if (!live || u > 380) {
        box(bx0, 1, bx0 + bw, 8, P.white, P.ink);
        text(word, bx0 + 3, 4.9, P.ink);
        if (marked) PILOT_OK[i] ? tick(bx0 + bw - 9, 4, P.hot) : cross(bx0 + bw - 6, 4.5, P.edge);
      }
      // Words correct meter: one slot per word, filled when the clinician marks it right.
      text('words correct', 79, 2.6, P.ink, 'right');
      for (let k = 0; k < 5; k++) rect(63 + k * 3, 5, 64 + k * 3, 6, k < done ? P.hot : P.line);
    } else {
      // Early access: the waitlist moves up, your row says you're in, the phone gets the invite, the app opens and speaks.
      box(1, 1, 31, 26, P.white, P.line);
      text('Waitlist', 4, 4, P.muted);
      const slide = reduce ? 0 : 5 * (1 - ease(t / 700)), inv = t > 1000 && t < 5700;
      const bars = [11, 14, 9, 12, 10];
      for (let r = 0; r < 5; r++) {
        const y = Math.round(7 + (r - 1) * 5 + slide), you = r === 1;
        for (let yy = y; yy <= y + 2; yy++) for (let x = 4; x <= 6; x++) if (yy >= 7 && yy <= 24) set(x, yy, you ? (inv ? P.hot : P.ink) : P.edge);
        if (you && inv) { text("You're in", 9, y + 1.6, P.ink); tick(9 + textW("You're in") + 1, y, P.hot); }
        else if (y + 1 >= 7 && y + 1 <= 24) rect(9, y + 1, 9 + bars[r], y + 1, you ? P.muted : P.line);
      }
      // The same patient as the pilot, phone in hand.
      const app = t > 2600 && t < 5700, word = app && t > 3000 && t < 5300, open = word && Math.floor((t - 3000) / 130) % 2 === 0;
      person(50, 12, PATIENT, word ? P.hot : null, open);
      const buzz = !reduce && t > 1500 && t < 2300 ? (Math.floor(t / 60) % 2 ? 1 : -1) : 0, px0 = 62 + buzz;
      rect(56, 21, 61 + buzz, 22, PATIENT.shirt);
      box(px0, 6, px0 + 10, 25, P.glass, P.ink); rect(px0 + 4, 7, px0 + 6, 7, P.ink);
      if (buzz) for (const [dx, dy] of [[-2, 9], [-2, 12], [12, 9], [12, 12]]) set(px0 + dx, dy, P.edge);
      if (t > 1500 && !app && t < 5700) { box(px0 + 1, 9, px0 + 9, 13, P.white, P.edge); rect(px0 + 2, 10, px0 + 3, 11, P.hot); rect(px0 + 5, 10, px0 + 8, 10, P.ink); rect(px0 + 5, 12, px0 + 7, 12, P.line); }
      if (app) {
        const wipe = Math.min(24, 8 + Math.floor((t - 2600) / 18));
        rect(px0 + 1, 8, px0 + 9, wipe, P.white);
        if (t > 2900) {
          // camera finds the lips, captions build underneath
          for (const [x, y, dx, dy] of [[px0 + 2, 9, 1, 1], [px0 + 8, 9, -1, 1], [px0 + 2, 15, 1, -1], [px0 + 8, 15, -1, -1]]) { set(x, y, P.cool); set(x + dx, y, P.cool); set(x, y + dy, P.cool); }
          rect(px0 + 4, 12, px0 + 6, 12, P.hot); if (open) { rect(px0 + 4, 13, px0 + 6, 13, P.hot); set(px0 + 5, 12, P.mouth); }
          const n = reduce ? 3 : Math.min(3, Math.floor((t - 3000) / 600) + 1);
          [[2, 5], [2, 7], [2, 4]].slice(0, n).forEach(([x, w], k) => rect(px0 + x, 18 + k * 2, px0 + x + w - 1, 18 + k * 2, P.ink));
        }
      }
      rect(px0 - 1, 20, px0 + 1, 22, PATIENT.skin);
      // Spoken out loud, in their own voice.
      if (word) {
        const ph = reduce ? 1 : Math.floor((t - 3000) / 180) % 3;
        for (let k = 0; k <= Math.min(ph, 1); k++) { const x = px0 + 12 + k * 3, h = 1 + k * 2; set(x, 15 - h, P.hot); set(x, 15 + h, P.hot); rect(x + 1, 15 - h + 1, x + 1, 15 + h - 1, P.hot); }
      }
    }

    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const c = buf[y * cols + x];
      if (c) px(g, x, y, c, 1, 0.9); else if ((x + y) % 2 === 0) dot(g, x, y, '#dcdde1', 1);
    }
    ctx.textBaseline = 'middle';
    for (const { str, x, y, color, align } of texts) {
      ctx.fillStyle = color; ctx.textAlign = align;
      ctx.fillText(str, g.ox + x * cell, g.oy + y * cell);
    }
    ctx.textAlign = 'left';
  }));
})();
