// Pixel-art hero: lips mouth a phrase viseme by viseme, words lock into the caption, and the cloned voice follows as a scrolling pixel waveform.
(() => {
  const lipsCanvas = document.getElementById('lips');
  const waveCanvas = document.getElementById('wave');
  const caption = document.getElementById('caption');
  if (!lipsCanvas || !waveCanvas || !caption) return;

  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => (v + 0.5) / 16);
  const bay = (x, y) => BAYER[(y & 3) * 4 + (x & 3)];
  const hash = (k) => { const s = Math.sin(k * 12.9898) * 43758.5453; return s - Math.floor(s); };

  // Visemes: M pressed (m b p), F lip under teeth (f v), T teeth (t d n s k), L tongue tip (l th),
  // H neutral, A open, E wide, O round, U pursed (oo w r).
  const V = (open, wide, teeth, tongue, tip, press, tuck, loud) => ({ open, wide, teeth, tongue, tip, press, tuck, loud });
  const VIS = {
    _: V(0.02, 0, 0, 0, 0, 0, 0, 0),
    M: V(0, 0, 0, 0, 0, 1, 0, 0.3),
    F: V(0.12, 0.25, 1, 0, 0, 0, 1, 0.25),
    T: V(0.2, 0.35, 0.9, 0.2, 0, 0, 0, 0.35),
    L: V(0.34, 0.2, 0.8, 1, 1, 0, 0, 0.5),
    H: V(0.45, 0.05, 0.6, 0.5, 0, 0, 0, 0.75),
    A: V(0.85, 0.15, 0.6, 0.6, 0, 0, 0, 1),
    E: V(0.36, 1, 1, 0.4, 0, 0, 0, 0.85),
    O: V(0.62, -0.75, 0.25, 0.5, 0, 0, 0, 0.95),
    U: V(0.22, -1, 0, 0, 0, 0, 0, 0.6),
  };
  const KEYS = Object.keys(VIS._);
  const VOWEL = /[HAEOU]/;

  const PHRASES = [
    ["I'd love a coffee", 'AET LHF H TOFE'],
    ['Can you hear me okay', 'TAT EU HEH ME OUTE'],
    ['Tell her happy birthday', 'TEL HU HAME MULTE'],
    ["I'll call you right back", 'AEL TOL EU UAET MAT'],
    ['Thank you so much', 'LAT EU TOU MHT'],
  ];

  const COLS = 65, WROWS = 11, SLICE = 40, VOICE_DELAY = 320;
  let ROWS = 40, WCOLS = 72, CY = 22.5;
  let L, W, colors, lipRamp, waveRamp, face = [];

  const hex = (c) => { const m = /^#?([\da-f]{6})$/i.exec(c); const n = parseInt(m ? m[1] : '808080', 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
  const mix = (a, b, t) => { const p = hex(a), q = hex(b); return `rgb(${p.map((v, i) => Math.round(v + (q[i] - v) * t)).join(',')})`; };
  const readColors = () => {
    colors = { hot: css('--accent') || '#ff5a36', warm: css('--accent-2') || '#ffb02e', cool: css('--cool') || '#6f8cff', bg: css('--hero-bg') || '#0d0d10' };
    const { hot, warm, bg } = colors;
    lipRamp = [mix(hot, bg, 0.7), mix(hot, bg, 0.45), mix(hot, bg, 0.2), hot, mix(hot, warm, 0.55), mix(warm, '#ffffff', 0.25)];
    waveRamp = [hot, hot, mix(hot, warm, 0.35), mix(hot, warm, 0.7), warm, warm];
    Object.assign(colors, { cavity: '#060607', throat: mix(hot, '#060607', 0.82), tongue: mix(hot, bg, 0.42), tongueLo: mix(hot, bg, 0.62), tooth: '#e6e6ec', toothMid: '#a9a9b2', toothLo: '#6e6e78', seam: mix(hot, bg, 0.82) });
  };

  function fit(canvas, cols, rows) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * dpr);
    canvas.height = Math.round(canvas.clientHeight * dpr);
    const cell = Math.min(canvas.width / cols, canvas.height / rows);
    return { ctx: canvas.getContext('2d'), cell, ox: (canvas.width - cell * cols) / 2, oy: (canvas.height - cell * rows) / 2 };
  }
  function px(g, x, y, color, a = 1, size = 0.74) {
    const z = g.cell * size;
    g.ctx.globalAlpha = a; g.ctx.fillStyle = color;
    g.ctx.fillRect(g.ox + x * g.cell + (g.cell - z) / 2, g.oy + y * g.cell + (g.cell - z) / 2, z, z);
  }

  const NOSE = [
    '..#...........#..',
    '.#.............#.',
    '#...##.....##...#',
    '.#.#..#...#..#.#.',
    '..#....###....#..',
  ];
  // Static face context around the mouth: nostrils, alar creases, philtrum, nasolabial folds.
  function buildFace() {
    const seen = new Map(), cx = COLS / 2;
    const put = (X, Y, a) => {
      const x = Math.round(X + cx - 0.5), y = Math.floor(CY + Y);
      if (y >= 0 && y < ROWS) seen.set(y * COLS + x, Math.max(a, seen.get(y * COLS + x) || 0));
    };
    NOSE.forEach((row, r) => [...row].forEach((c, i) => c === '#' && put(i - 8, r - 22, 0.11)));
    for (const side of [-1, 1]) {
      for (let s = 0; s <= 1; s += 0.02) {
        put(side * (10.5 + 13 * s + 2.5 * Math.sin(Math.PI * s)), -17 + 18 * s, 0.065 * Math.sin(Math.PI * (0.08 + 0.84 * s)));
        if (s > 0.1 && s < 0.8) put(side * (1.8 + 2.4 * s), -16 + 8 * s, 0.05);
      }
    }
    face = [...seen].map(([k, a]) => [k % COLS, Math.floor(k / COLS), a]);
  }

  let heights;
  const resize = () => {
    readColors();
    ROWS = Math.max(30, Math.round(COLS * lipsCanvas.clientHeight / Math.max(1, lipsCanvas.clientWidth)));
    CY = Math.round(ROWS * 0.54) + 0.5;
    L = fit(lipsCanvas, COLS, ROWS);
    WCOLS = Math.max(24, Math.floor(waveCanvas.clientWidth / (waveCanvas.clientHeight / WROWS)));
    W = fit(waveCanvas, WCOLS, WROWS);
    buildFace();
  };

  // Timeline: one keyframe per viseme, vowels held longer than consonants.
  function plan([text, vis]) {
    const keys = [{ t: 300, v: VIS._ }];
    let t = 500;
    const words = text.split(' ').map((w, i) => {
      const start = t;
      for (const ch of vis.split(' ')[i]) {
        const d = VOWEL.test(ch) ? 170 : 110;
        keys.push({ t: t + d / 2, v: VIS[ch] });
        t += d;
      }
      const word = { w, start, end: t };
      t += 70;
      return word;
    });
    keys.push({ t: t + 120, v: VIS._ });
    return { keys, words, end: t + 2400 };
  }
  const ease = (p) => p * p * (3 - 2 * p);
  function shape(p, el) {
    const k = p.keys;
    if (el <= k[0].t || el >= k[k.length - 1].t) return { ...VIS._ };
    let i = 0;
    while (k[i + 1].t <= el) i++;
    const f = ease((el - k[i].t) / (k[i + 1].t - k[i].t)), out = {};
    for (const n of KEYS) out[n] = k[i].v[n] + (k[i + 1].v[n] - k[i].v[n]) * f;
    return out;
  }
  const gate = (p, t) => p.words.reduce((m, w) => Math.max(m, Math.min(1, (t - w.start) / 50, (w.end + 40 - t) / 50)), 0);

  let phraseIdx = 0, cur = plan(PHRASES[0]), prev = null, t0 = performance.now() - 900, spans = [];

  // Voice loudness at lip-time t; negative t reaches back into the previous phrase so the wave scrolls on.
  function voice(t, p = cur) {
    if (t < 0) return prev && p === cur ? voice(t + prev.end, prev) : 0;
    return Math.max(0, shape(p, t).loud * gate(p, t));
  }

  function buildCaption() {
    caption.textContent = '';
    spans = cur.words.map((w, i) => {
      const s = document.createElement('span');
      s.className = 'w hidden'; s.textContent = w.w;
      if (i) caption.append(' ');
      caption.append(s);
      return s;
    });
  }
  function renderCaption(el) {
    cur.words.forEach((w, i) => {
      const cls = 'w ' + (el > w.end + 120 ? 'locked' : el > w.start + (w.end - w.start) * 0.35 ? 'reading' : 'hidden');
      if (spans[i].className !== cls) spans[i].className = cls;
    });
  }

  function derive(s) {
    const rnd = Math.max(0, -s.wide), spr = Math.max(0, s.wide);
    return {
      s, rnd, spr,
      hw: 20 * (1 + 0.1 * spr - 0.3 * rnd) * (1 - 0.06 * s.open),
      Tu: 4.4 + 1.6 * rnd - 2 * s.press,
      Tl: 6.2 + 1.6 * rnd - 2.8 * s.press - 2.2 * s.tuck,
      G: s.open * 13,
      iw: 0.9 - 0.4 * rnd,
      k: 0.6 - 0.3 * spr - 0.1 * rnd,
    };
  }
  // Lip contour at column offset X from the centre (cells; y grows down from the mouth line).
  function edges(X, P) {
    const nx = X / P.hw, a = Math.abs(nx);
    if (a >= 1) return null;
    const u = nx / P.iw, g = Math.abs(u) < 1 ? P.G * Math.pow(1 - u * u, P.k) : 0;
    const c = (0.4 * (1 - P.spr) - 1.3 * P.spr) * nx * nx + 0.6 * Math.exp(-((nx * 3.5) ** 2)) * Math.max(0, 1 - P.s.open * 3);
    const iu = c - 0.38 * g, il = c + 0.62 * g;
    const bow = 1.2 * Math.exp(-(((a - 0.22) * 4.5) ** 2)) * (1 - 0.5 * P.rnd) - 0.7 * Math.exp(-((nx * 10) ** 2));
    return { a, u, g, iu, il, top: iu - P.Tu * Math.sqrt(1 - a * a) - bow, bot: il + P.Tl * Math.pow(1 - a * a, 0.62) };
  }

  function drawLips(el) {
    const { ctx } = L, s = shape(cur, el), P = derive(s), cx = COLS / 2;
    ctx.clearRect(0, 0, lipsCanvas.width, lipsCanvas.height);

    for (const [x, y, a] of face) px(L, x, y, '#ffffff', a);
    const e0 = edges(0, P), j = 0.62 * P.G;
    for (let X = -13; X <= 13; X++) {
      const put = (Y, a) => { const y = Math.floor(CY + Y); if (y >= 0 && y < ROWS) px(L, X + cx - 0.5, y, '#ffffff', a); };
      if (Math.abs(X) <= 7) put(e0.bot + 3 - 0.045 * X * X, 0.07 * (1 - Math.abs(X) / 9));
      put(21 + j - 0.05 * X * X, 0.06 * (1 - Math.abs(X) / 16));
    }

    for (let x = 0; x < COLS; x++) {
      const X = x + 0.5 - cx, E = edges(X, P);
      if (!E) continue;
      const { a, u, g, iu, il, top, bot } = E, au = Math.abs(u);
      for (let y = Math.max(0, Math.floor(CY + top)); y <= Math.min(ROWS - 1, Math.ceil(CY + bot)); y++) {
        const Y = y + 0.5 - CY;
        if (Y < top || Y > bot) continue;
        const th = bay(x, y);
        let col;
        if (g < 1.2 && Math.abs(Y - (iu + il) / 2) < 0.5 + g / 2) col = colors.seam;
        else if (Y < iu || g < 1.2 && Y < (iu + il) / 2) {
          const t = Math.min(1, (Y - top) / Math.max(0.5, iu - top));
          let v = 3.3 - 2 * t - 1.1 * a * a + (t < 0.3 ? 0.8 : 0) * Math.exp(-(((a - 0.22) * 4) ** 2));
          if (a > 0.9) v = Math.min(v, 0.6);
          col = lipRamp[Math.max(0, Math.min(5, Math.floor(v) + (v % 1 > th ? 1 : 0)))];
        } else if (Y > il || g < 1.2) {
          const t = Math.min(1, (Y - il) / Math.max(0.5, bot - il));
          let v = 2.3 + 2.6 * Math.exp(-(((t - 0.42) / 0.26) ** 2)) * (1 - 0.8 * a * a) - 1.5 * a * a - Math.max(0, 0.22 - t) * 6 - Math.max(0, t - 0.8) * 4;
          if (a > 0.9) v = Math.min(v, 0.6);
          col = lipRamp[Math.max(0, Math.min(5, Math.floor(v) + (v % 1 > th ? 1 : 0)))];
        } else {
          const yy = Y - iu, tUp = s.teeth * Math.min(3.4, 0.45 * g + 0.8);
          const tLo = s.teeth * (0.3 + 0.9 * P.spr) * Math.min(1.6, g * 0.25);
          const tg = s.tongue * g * 0.3 * (1 - u * u) + s.tip * g * 0.55 * Math.exp(-((u * 2.6) ** 2));
          if (au < 0.8 && yy < tUp) col = X === 0 && yy > 0.8 ? colors.toothMid : yy > tUp - 1 || au > 0.55 ? colors.toothMid : colors.tooth;
          else if (au < 0.6 && yy > g - tLo) col = colors.toothLo;
          else if (yy > g - tg) col = yy < g - tg + 1 ? colors.tongue : colors.tongueLo;
          else col = (yy / g) * 0.9 > th + 0.25 ? colors.throat : colors.cavity;
        }
        px(L, x, y, col);
      }
    }

    // Tracking: outer and inner lip landmarks, plus a fixed region-of-interest bracket.
    const mark = (X, Y) => px(L, Math.round(X + cx - 0.5), Math.floor(CY + Y), colors.cool, 0.95, 0.55);
    const hw = Math.floor(P.hw - 0.5);
    for (const sx of [-1, 1]) {
      const ec = edges(sx * hw, P); mark(sx * (hw + 1), (ec.iu + ec.il) / 2);
      for (const f of [0.22, 0.62]) { const X = sx * Math.round(f * P.hw), e = edges(X, P); mark(X, e.top - 0.6); }
      const X = sx * Math.round(0.5 * P.hw), e = edges(X, P); mark(X, e.bot + 0.6);
    }
    mark(0, e0.top - 0.6); mark(0, e0.bot + 0.6);
    if (e0.g > 2.2) { mark(0, e0.iu + 0.5); mark(0, e0.il - 0.5); }
    const bx = [cx - 27, cx + 26], by = [Math.floor(CY - 10), Math.floor(CY + 17)];
    for (const [x0, dx] of [[bx[0], 1], [bx[1], -1]]) for (const [y0, dy] of [[by[0], 1], [by[1], -1]]) {
      for (let i = 0; i < 3; i++) { px(L, x0 + dx * i, y0, colors.cool, 0.45, 0.5); if (i) px(L, x0, y0 + dy * i, colors.cool, 0.45, 0.5); }
    }
    ctx.globalAlpha = 1;
  }

  // Scrolling voice: one column per 40 ms of the cloned voice, newest at the right.
  function drawWave(el) {
    const { ctx } = W, mid = (WROWS - 1) / 2, k0 = Math.floor((el - VOICE_DELAY) / SLICE);
    ctx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
    for (let x = 0; x < WCOLS; x++) {
      const k = k0 - (WCOLS - 1 - x), fade = Math.min(1, (x + 1) / 8);
      const amp = voice(k * SLICE) * (0.3 + 0.7 * hash(k));
      if (amp < 0.05) { px(W, x, mid, colors.hot, 0.3 * fade, 0.45); continue; }
      const n = Math.round(amp ** 1.3 * (mid + 0.4));
      for (let dy = -n; dy <= n; dy++) px(W, x, mid + dy, waveRamp[Math.abs(dy)], fade, 0.72);
    }
    ctx.globalAlpha = 1;
  }

  let visible = true;
  function frame(now) {
    if (now - t0 > cur.end) {
      prev = cur;
      phraseIdx = (phraseIdx + 1) % PHRASES.length;
      cur = plan(PHRASES[phraseIdx]);
      t0 = now;
      buildCaption();
    }
    const el = now - t0;
    drawLips(el); drawWave(el); renderCaption(el);
    if (visible) requestAnimationFrame(frame);
  }

  resize();
  buildCaption();
  const refit = () => { resize(); if (reduce) still(); };
  addEventListener('resize', refit);
  matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', refit);
  function still() {
    const el = cur.keys.find((k) => k.v === VIS.O).t;
    drawLips(el); drawWave(el + 500);
    spans.forEach((s) => { s.className = 'w locked'; });
  }
  if (reduce) return still();
  new IntersectionObserver(([e]) => {
    const was = visible; visible = e.isIntersecting;
    if (visible && !was) requestAnimationFrame(frame);
  }).observe(lipsCanvas);
  requestAnimationFrame(frame);
})();
