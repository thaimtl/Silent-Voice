(() => {
  const { reduce, css, grid, px, register, bay } = Pixel;

  // Real-time timeline: one sentence across four lanes, with a playhead.
  // Each word: mouthed duration (s) and one loudness per syllable.
  const WORDS = [['Can', 0.42, [1]], ['we', 0.34, [0.6]], ['move', 0.5, [0.85]], ['lunch', 0.52, [0.95]], ['to', 0.3, [0.55]], ['Friday', 0.7, [1, 0.7]]];
  const LAG = 0.3, PACE = 0.6, SPAN = 7.4, LOOP = SPAN + 1.8;
  let t = 0.4;
  const lips = WORDS.map(([w, d, syl]) => { const o = { w, a: t, b: t + d, syl, lock: t + LAG }; t += d + 0.1; return o; });
  const END = lips.at(-1).b;
  const voice = lips.map((p) => ({ ...p, a: p.a + LAG, b: p.b + LAG }));
  const TEXT = lips.map((p) => p.w).join(' ');
  const keys = []; t = 0.45;
  for (let i = 0; i < TEXT.length; i++) { keys.push(t); t += TEXT[i + 1] === ' ' ? 0.26 : 0.13 + ((i * 37) % 5) * 0.012; }
  const TTS = keys.at(-1) + 0.3;
  const tts = lips.map((p) => ({ ...p, a: TTS + (p.a - lips[0].a) * PACE, b: TTS + (p.b - lips[0].a) * PACE }));
  const VOICE_END = voice.at(-1).b;

  // Syllable envelope of a track at time s, 0 outside words.
  const amp = (track, s) => {
    const p = track.find((w) => s >= w.a && s < w.b);
    if (!p) return 0;
    const f = (s - p.a) / (p.b - p.a) * p.syl.length, k = Math.floor(f);
    return p.syl[k] * (0.15 + 0.85 * Math.sin(Math.PI * (f - k)) ** 0.6);
  };
  const grain = (x) => { const v = Math.sin(x * 12.9898) * 43758.5453; return 0.62 + 0.38 * (v - Math.floor(v)); };

  document.querySelectorAll('[data-lane]').forEach((cv) => register(cv, () => grid(cv, Math.floor(cv.clientWidth / (cv.clientHeight / 10)), 10), (g, ms) => {
    const lane = cv.dataset.lane, { cols, rows, ctx, cell } = g, c = rows / 2;
    const C = { hot: css('--accent'), warm: css('--accent-2'), cool: css('--cool'), ink: css('--ink'), muted: css('--muted'), red: css('--accent-text'), gray: '#9a9ca3', dim: '#e1e2e5' };
    const now = reduce ? SPAN : (ms / 1000) % LOOP;
    const fade = Math.min(1, Math.max(0, (now - LOOP + 0.5) / 0.5));
    const toX = (s) => Math.floor((s / SPAN) * cols);
    const dpr = cv.width / cv.clientWidth, mobile = cv.clientWidth < 500;
    // Played pixels dissolve back to the ghost score at the end of each loop.
    const P = (x, y, color, played, a, size) => px(g, x, y, played && bay(x, y) >= fade ? color : C.dim, a, size);

    for (let x = 0; x < cols; x++) {
      const s = (x + 0.5) / cols * SPAN, played = s <= now;
      if (lane === 'lips' && s >= lips[0].a - 0.05 && s < END + 0.05) {
        const open = Math.round(amp(lips, s) * (c - 1.5));
        P(x, c - 1 - open, C.warm, played); P(x, c + open, C.warm, played);
        for (let y = c - open; y < c + open; y++) P(x, y, C.warm, played, 1, 0.26);
      } else if (lane === 'voice' || lane === 'typed') {
        const v = amp(lane === 'voice' ? voice : tts, s);
        if (v) { const h = Math.max(0.6, v * grain(x) * c); for (let y = 0; y < rows; y++) if (Math.abs(y + 0.5 - c) < h) P(x, y, lane === 'voice' ? C.hot : C.gray, played); }
      }
    }
    if (lane === 'typed') keys.forEach((k, i) => { if (TEXT[i] !== ' ') { const x = toX(k); P(x, c - 1, C.gray, k <= now); P(x, c, C.gray, k <= now); } });

    const mx = toX(END);
    for (let y = 0; y < rows; y += 2) px(g, mx, y, C.ink, 0.35, 0.3);

    const label = (text, s, color, from) => {
      if (now < from) return;
      ctx.globalAlpha = 1 - fade; ctx.fillStyle = color;
      ctx.font = `500 ${Math.round((mobile ? 11 : 12) * dpr)}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      ctx.fillText(text, g.ox + (toX(s) + 2) * cell, g.oy + 2 * cell);
      ctx.globalAlpha = 1;
    };
    if (lane === 'lips') label('sentence ends', END, C.muted, END);
    if (lane === 'voice') label('voice done', VOICE_END, C.red, VOICE_END);
    if (lane === 'typed') label('still typing', END, C.muted, END);

    if (lane === 'words') {
      ctx.font = `500 ${Math.round((mobile ? 13 : 15) * dpr)}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      let right = -Infinity;
      lips.forEach((p) => {
        const x = Math.max(g.ox + toX(p.a) * cell, right + ctx.measureText(' ').width), w = ctx.measureText(p.w).width, y = g.oy + c * cell;
        const reading = now >= p.a && now < p.lock, locked = now >= p.lock;
        ctx.globalAlpha = locked ? 1 - fade : 1;
        ctx.fillStyle = reading ? C.cool : locked ? C.ink : C.dim;
        ctx.fillText(p.w, x, y);
        ctx.globalAlpha = 1;
        if (reading) for (let u = 0; u < w; u += 4 * dpr) { ctx.fillStyle = C.cool; ctx.fillRect(x + u, y + 9 * dpr, 2 * dpr, 1.5 * dpr); }
        if (locked && fade) { ctx.globalAlpha = fade; ctx.fillStyle = C.dim; ctx.fillText(p.w, x, y); ctx.globalAlpha = 1; }
        right = x + w;
      });
    }

    if (!reduce && now <= SPAN) { ctx.fillStyle = C.ink; ctx.fillRect(g.ox + Math.min(toX(now), cols - 1) * cell + cell / 2 - dpr, 0, 2 * dpr, cv.height); }
  }));
})();
