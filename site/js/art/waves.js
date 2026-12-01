(() => {
  const { css, grid, px, dot, register, bay } = Pixel;

  // Speech-like loudness, one value per column: syllables inside words, short gaps between words, pauses between phrases.
  let seed = 11;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const S = [];
  for (let phrase = 0; phrase < 5; phrase++) {
    for (let w = 0, words = 3 + Math.floor(rnd() * 4); w < words; w++) {
      const loud = 0.55 + 0.45 * rnd();
      for (let k = 0, n = 1 + Math.floor(rnd() * 3); k < n; k++) {
        const len = 4 + Math.floor(rnd() * 4), a = loud * (k ? 0.55 + 0.45 * rnd() : 1);
        for (let i = 0; i < len; i++) S.push(a * (0.15 + 0.85 * Math.sin(Math.PI * ((i + 0.5) / len) ** 0.7)) * (0.55 + 0.45 * rnd()));
      }
      for (let i = 0, gap = 1 + Math.floor(rnd() * 2); i < gap; i++) S.push(0);
    }
    for (let i = 0, gap = 7 + Math.floor(rnd() * 6); i < gap; i++) S.push(0);
  }
  const MS_PER_COL = 55;

  // Waveform scrolls left like a live recording, fading out at both edges, with a quiet baseline in pauses.
  document.querySelectorAll('canvas.cta-wave, canvas.mini-wave').forEach((cv) => {
    const mini = cv.classList.contains('mini-wave');
    register(cv, () => grid(cv, mini ? 52 : 112), (g, t) => {
      const { cols, rows } = g, c = rows / 2, hot = css('--accent'), dots = mini ? '#3a3a42' : '#bfc0c6';
      const off = Math.floor(t / MS_PER_COL) + (mini ? 41 : 0);
      for (let x = 0; x < cols; x++) {
        const edge = Math.min(1, Math.min(x + 0.5, cols - x - 0.5) / (cols * 0.14));
        const a = S[(x + off) % S.length], h = a ? Math.max(2, Math.round(a * rows / 2) * 2) : 0;
        for (let y = 0; y < rows; y++) {
          const on = Math.abs(y + 0.5 - c) < h / 2 && bay(x, y) < edge;
          if (on) px(g, x, y, hot);
          else if (!a && Math.abs(y + 0.5 - c) < 1 && bay(x, y) < edge) px(g, x, y, hot, 0.45, 0.3);
          else if ((x + y) % 2 === 0) dot(g, x, y, dots, 0.9);
        }
      }
    });
  });
})();
