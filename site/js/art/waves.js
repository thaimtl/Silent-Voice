(() => {
  const { reduce, css, grid, px, dot, register, bay } = Pixel;

  // CTA waveform.
  document.querySelectorAll('canvas.cta-wave, canvas.mini-wave').forEach((cv) => register(cv, () => grid(cv, cv.classList.contains('mini-wave') ? 40 : 96), (g, t) => {
    const { cols, rows } = g, hot = css('--accent');
    for (let x = 0; x < cols; x++) {
      const env = Math.sin(Math.PI * (x + 0.5) / cols);
      const h = env * (0.2 + 0.8 * Math.abs(Math.sin(x * 0.7 + t / 260) * Math.sin(x * 0.23 - t / 410))) * rows;
      for (let y = 0; y < rows; y++) {
        if (Math.abs(y + 0.5 - rows / 2) < h / 2) px(g, x, y, hot);
        else if ((x + y) % 2 === 0) dot(g, x, y, cv.classList.contains('mini-wave') ? '#3a3a42' : '#bfc0c6', 0.9);
      }
    }
  }));
})();
