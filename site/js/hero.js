// Pixel-art hero: lips mouth a phrase silently, words lock into the caption, then the voice plays as a pixel waveform.
(() => {
  const lipsCanvas = document.getElementById('lips');
  const waveCanvas = document.getElementById('wave');
  const caption = document.getElementById('caption');
  if (!lipsCanvas || !waveCanvas || !caption) return;

  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => (v + 0.5) / 16);

  const PHRASES = [
    "I'd love a coffee",
    'Can you hear me okay',
    'Tell her happy birthday',
    "I'll call you right back",
    'Thank you so much',
  ];

  const COLS = 64, ROWS = 34;
  let WCOLS = 72; const WROWS = 11;
  let colors = {};
  const readColors = () => {
    colors = { hot: css('--accent'), warm: css('--accent-2'), cool: css('--cool'), dim: css('--pixel-dim'), bg: css('--hero-bg') };
  };

  function fit(canvas, cols, rows) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const cell = Math.min(canvas.width / cols, canvas.height / rows);
    return { ctx: canvas.getContext('2d'), cell, ox: (canvas.width - cell * cols) / 2, oy: (canvas.height - cell * rows) / 2 };
  }
  let L, W;
  const resize = () => {
    readColors(); L = fit(lipsCanvas, COLS, ROWS);
    WCOLS = Math.max(24, Math.floor(waveCanvas.clientWidth / (waveCanvas.clientHeight / WROWS)));
    heights = new Float32Array(WCOLS); W = fit(waveCanvas, WCOLS, WROWS);
  };

  // Mouth shape for one frame: open = 0..1, round = 0..1 (o/u/w purse the lips).
  function lipShape(nx, open, round) {
    const edge = Math.max(0, 1 - nx * nx);
    const gap = open * 9.5 * Math.pow(edge, 0.75);
    const bow = 1.3 * Math.exp(-((nx * 9) ** 2)) - 1.1 * Math.exp(-(((Math.abs(nx) - 0.24) * 7) ** 2));
    const up = (6 + 1.6 * round) * Math.pow(edge, 0.6);
    const lo = (7.8 + 1.6 * round) * Math.pow(edge, 0.5);
    return { gap, upperTop: -gap / 2 - up + bow * (1 - open * 0.5), upperBot: -gap / 2, lowerTop: gap / 2, lowerBot: gap / 2 + lo };
  }
  const CY = () => ROWS / 2 + 1;
  const halfWidth = (open, round) => 27 - round * 8 + open * 1.5;
  function lipField(x, y, open, round) {
    const nx = (x + 0.5 - COLS / 2) / halfWidth(open, round);
    if (Math.abs(nx) > 1.04) return 0;
    const yy = y + 0.5 - CY();
    const s = lipShape(nx, open, round);
    const edge = Math.max(0, 1 - nx * nx);
    if (yy >= s.upperTop && yy <= s.upperBot) return 2 + (0.5 + 0.5 * (yy - s.upperTop) / Math.max(1, s.upperBot - s.upperTop)) * (0.6 + 0.4 * edge);
    if (yy >= s.lowerTop && yy <= s.lowerBot) return (1 - 0.5 * (yy - s.lowerTop) / Math.max(1, s.lowerBot - s.lowerTop)) * (0.6 + 0.4 * edge);
    if (yy > s.upperBot && yy < s.lowerTop) return open > 0.35 && yy - s.upperBot < 1.1 && Math.abs(nx) < 0.55 ? -2 : -1;
    return 0;
  }
  // Tracking landmarks on the outer lip contour, like a face-mesh overlay.
  function landmarks(open, round) {
    const pts = [], hw = halfWidth(open, round);
    const cx = COLS / 2, at = (nx) => lipShape(nx, open, round);
    pts.push([cx - hw - 1, CY()], [cx + hw + 0.4, CY()]);
    pts.push([cx, CY() + at(0).upperTop - 1.4], [cx, CY() + at(0).lowerBot + 1.2]);
    for (const nx of [-0.26, 0.26]) pts.push([cx + nx * hw, CY() + at(nx).upperTop - 1.4]);
    pts.push([cx, CY() - at(0).gap / 2], [cx, CY() + at(0).gap / 2 - 0.6]);
    return pts;
  }

  // Build a timeline from a phrase: one bump per syllable, lips round on o/u/w.
  function plan(phrase) {
    const words = phrase.split(' ');
    let t = 600;
    const items = words.map((w) => {
      const syl = Math.max(1, (w.toLowerCase().match(/[aeiouy]+/g) || []).length);
      const dur = 230 + syl * 190;
      const it = { w, start: t, dur, syl, round: /[ouw]/i.test(w) ? 0.8 : 0.1 };
      t += dur + 90;
      return it;
    });
    return { items, end: t + 2600 };
  }

  let phraseIdx = 0, cur = plan(PHRASES[0]), t0 = performance.now() - 900;
  const VOICE_DELAY = 320;

  function renderCaption(now) {
    const el = now - t0;
    caption.innerHTML = cur.items.map((it) => {
      const state = el > it.start + it.dur ? 'locked' : el > it.start + it.dur * 0.35 ? 'reading' : 'hidden';
      return `<span class="w ${state}">${it.w}</span>`;
    }).join(' ');
  }

  function mouth(el) {
    for (const it of cur.items) {
      if (el >= it.start && el < it.start + it.dur) {
        const p = (el - it.start) / it.dur;
        const open = Math.pow(Math.sin(Math.PI * p * it.syl) ** 2, 0.8) * (0.55 + 0.45 * Math.sin(Math.PI * p));
        return { open, round: it.round };
      }
    }
    return { open: 0.03, round: 0.1 };
  }

  function voiceLevel(el) {
    const v = el - VOICE_DELAY;
    for (const it of cur.items) if (v >= it.start && v < it.start + it.dur) return 0.35 + 0.65 * Math.sin(Math.PI * (v - it.start) / it.dur);
    return 0;
  }

  function drawLips(now) {
    const { ctx, cell, ox, oy } = L;
    const el = now - t0;
    const { open, round } = mouth(el);
    ctx.clearRect(0, 0, lipsCanvas.width, lipsCanvas.height);
    const s = cell * 0.74;
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        const f = lipField(x, y, open, round);
        const th = BAYER[(y & 3) * 4 + (x & 3)];
        const px = ox + x * cell + (cell - s) / 2, py = oy + y * cell + (cell - s) / 2;
        if (f === -2) { ctx.fillStyle = '#8a8a92'; ctx.globalAlpha = 0.6; ctx.fillRect(px, py, s, s); ctx.globalAlpha = 1; continue; }
        if (f === -1) { ctx.fillStyle = colors.dim; ctx.globalAlpha = 0.9; ctx.fillRect(px, py, s, s); ctx.globalAlpha = 1; continue; }
        const upper = f >= 2, v = upper ? f - 2 : f;
        if (v > th * 0.65) {
          ctx.fillStyle = upper ? colors.hot : colors.warm;
          ctx.globalAlpha = 0.65 + 0.35 * v;
          ctx.fillRect(px, py, s, s);
        } else if ((x + y) % 2 === 0) {
          ctx.fillStyle = colors.dim;
          ctx.globalAlpha = 0.45;
          ctx.fillRect(px + s * 0.32, py + s * 0.32, s * 0.36, s * 0.36);
        }
        ctx.globalAlpha = 1;
      }
    }
    ctx.fillStyle = colors.cool;
    const blink = 0.55 + 0.45 * Math.sin(now / 300);
    for (const [x, y] of landmarks(open, round)) {
      ctx.globalAlpha = blink;
      ctx.fillRect(ox + Math.round(x) * cell + cell * 0.25, oy + Math.round(y) * cell + cell * 0.25, cell * 0.5, cell * 0.5);
    }
    ctx.globalAlpha = 1;
  }

  let heights = new Float32Array(WCOLS);
  function drawWave(now) {
    const { ctx, cell, ox, oy } = W;
    const el = now - t0;
    const lvl = voiceLevel(el);
    ctx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
    const s = cell * 0.7;
    for (let x = 0; x < WCOLS; x++) {
      const env = Math.sin(Math.PI * (x + 0.5) / WCOLS);
      const n = 0.5 + 0.5 * Math.sin(x * 1.7 + now / 90) * Math.sin(x * 0.53 - now / 160);
      const target = lvl * env * (0.25 + 0.75 * n) * WROWS;
      heights[x] += (target - heights[x]) * 0.25;
      const h = Math.round(heights[x]);
      for (let y = 0; y < WROWS; y++) {
        const on = Math.abs(y - (WROWS - 1) / 2) < h / 2;
        ctx.fillStyle = on ? colors.hot : colors.dim;
        ctx.globalAlpha = on ? 1 : 0.35;
        const px = ox + x * cell + (cell - s) / 2, py = oy + y * cell + (cell - s) / 2;
        on ? ctx.fillRect(px, py, s, s) : ctx.fillRect(px + s * 0.35, py + s * 0.35, s * 0.3, s * 0.3);
      }
    }
    ctx.globalAlpha = 1;
  }

  let visible = true;
  function frame(now) {
    if (now - t0 > cur.end) {
      phraseIdx = (phraseIdx + 1) % PHRASES.length;
      cur = plan(PHRASES[phraseIdx]);
      t0 = now;
    }
    drawLips(now); drawWave(now); renderCaption(now);
    if (visible) requestAnimationFrame(frame);
  }

  resize();
  addEventListener('resize', resize);
  matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', resize);
  if (reduce) {
    t0 = performance.now() - 2100;
    const still = t0 + 2100;
    drawLips(still); drawWave(still);
    caption.innerHTML = cur.items.map((it) => `<span class="w locked">${it.w}</span>`).join(' ');
    return;
  }
  new IntersectionObserver(([e]) => {
    const was = visible; visible = e.isIntersecting;
    if (visible && !was) requestAnimationFrame(frame);
  }).observe(lipsCanvas);
  requestAnimationFrame(frame);
})();
