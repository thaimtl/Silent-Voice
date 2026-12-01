(() => {
  const { reduce, css, grid, px, dot, register, bay } = Pixel;

  // Pipeline icons: 12x12 sprites. # ink, o accent, + cool. The step the packet is crossing lights up.
  const SPRITES = {
    camera: ['............', '....####....', '.##########.', '.#........#.', '.#..####..#.', '.#.#++++#.#.', '.#.#+##+#.#.', '.#.#++++#.#.', '.#..####..#.', '.#........#.', '.##########.', '............'],
    lips: ['++........++', '+..........+', '............', '...oo..oo...', '..oooooooo..', '.oooooooooo.', '..########..', '.oooooooooo.', '..oooooooo..', '............', '+..........+', '++........++'],
    context: ['............', '.#########..', '.#.......#..', '.#.##.##.#..', '.#.......#..', '.#.####..#..', '.###.#####..', '...#.+++++++', '.....+.....+', '.....+.+++.+', '.....+.....+', '.....+++++++'],
    out: ['............', '.####.......', '.#..#....+..', '.#..#..+..+.', '.#..#.+.+.+.', '.#..#.+.+.+.', '.#..#..+..+.', '.#..#....+..', '.#..#.......', '.#oo#.......', '.####.......', '............'],
  };
  document.querySelectorAll('canvas.node-art').forEach((cv, i) => register(cv, () => grid(cv, 14, 14), (g, t) => {
    const icon = cv.dataset.icon, active = reduce ? false : Math.floor(((t % 3200) / 3200) * 5) === i;
    const C = { '#': css('--ink'), o: css('--accent'), '+': css('--cool') };
    if (active) for (let y = 0; y < 14; y++) for (let x = 0; x < 14; x++) if ((x + y) % 2 === 0) dot(g, x, y, css('--accent'), 0.5);
    if (icon === 'voice') {
      for (let x = 1; x < 13; x++) {
        const h = Math.max(1, Math.round((2 + 4 * Math.abs(Math.sin(x * 1.1 + t / (active ? 120 : 400)))) * Math.sin(Math.PI * x / 13)));
        for (let y = 7 - h; y <= 6 + h; y++) px(g, x, y, C.o, 1, 0.86);
      }
      return;
    }
    const spr = SPRITES[icon], talk = icon === 'lips' && Math.floor(t / 260) % 2;
    spr.forEach((row, y) => [...row].forEach((ch, x) => {
      let c = C[ch];
      if (icon === 'lips' && y === 6 && !talk) c = C.o;
      if (c) px(g, x + 1, y + 1, c, 1, 0.86);
    }));
  }));
})();
