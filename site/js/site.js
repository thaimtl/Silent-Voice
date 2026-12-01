(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  // Waitlist. Set data-endpoint on <body> to a form service URL (Formspree, Loops) to store signups.
  // ponytail: without an endpoint the form falls back to a prefilled email, so no signup is silently lost.
  const endpoint = document.body.dataset.endpoint;
  const contact = document.body.dataset.contact;
  document.querySelectorAll('[data-waitlist]').forEach((form) => {
    const status = form.parentElement.querySelector('[data-status]');
    const btn = form.querySelector('button');
    const say = (msg, ok) => { if (status) { status.textContent = msg; status.classList.toggle('ok', ok); } };
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const data = new FormData(form);
      if (!endpoint) {
        const body = `Please add me to the Silent Voice early access list.\n\nEmail: ${data.get('email')}\nI am: ${data.get('who') || 'not specified'}`;
        location.href = `mailto:${contact}?subject=${encodeURIComponent('Silent Voice early access')}&body=${encodeURIComponent(body)}`;
        return;
      }
      btn.disabled = true;
      try {
        const res = await fetch(endpoint, { method: 'POST', body: data, headers: { Accept: 'application/json' } });
        if (!res.ok) throw new Error(res.status);
        form.reset();
        say("You're on the list. We'll be in touch.", true);
      } catch {
        say(`Something went wrong. Email ${contact} and we'll add you.`, false);
      } finally {
        btn.disabled = false;
      }
    });
  });

  // Reveal blocks as they scroll in.
  if (!reduce && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
    }), { rootMargin: '0px 0px -8% 0px' });
    document.querySelectorAll('.sec-head, .compare, .tracks, .features, .evidence, .stats, .poc-links, .then-now, .status, .pipe-wrap, .vision, .bet, .cta-in').forEach((el) => {
      el.classList.add('reveal'); io.observe(el);
    });
  }

  // Statement: words fill from grey to black as it scrolls through the viewport.
  const st = document.querySelector('[data-scrub]');
  if (st) {
    st.innerHTML = st.textContent.trim().split(/\s+/).map((w) => `<span class="sw">${w}</span>`).join(' ');
    const words = [...st.querySelectorAll('.sw')];
    const update = () => {
      const r = st.getBoundingClientRect();
      const p = reduce ? 1 : Math.min(1, Math.max(0, (innerHeight * 0.85 - r.top) / (r.height + innerHeight * 0.35)));
      const n = Math.round(p * words.length);
      words.forEach((w, i) => w.classList.toggle('on', i < n));
    };
    addEventListener('scroll', update, { passive: true }); addEventListener('resize', update); update();
  }

  // Shared pixel-canvas helpers.
  const canvases = [];
  function grid(cv, cols, rows) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr);
    if (!rows) rows = Math.max(1, Math.round(cols * cv.height / cv.width));
    const cell = Math.min(cv.width / cols, cv.height / rows);
    return { ctx: cv.getContext('2d'), cols, rows, cell, ox: (cv.width - cell * cols) / 2, oy: (cv.height - cell * rows) / 2 };
  }
  function px(g, x, y, color, a = 1, size = 0.74) {
    const z = g.cell * size;
    g.ctx.globalAlpha = a; g.ctx.fillStyle = color;
    g.ctx.fillRect(g.ox + x * g.cell + (g.cell - z) / 2, g.oy + y * g.cell + (g.cell - z) / 2, z, z);
    g.ctx.globalAlpha = 1;
  }
  const dot = (g, x, y, color, a) => px(g, x, y, color, a, 0.26);
  const register = (cv, setup, draw) => canvases.push({ cv, setup, draw, on: false });

  // Real-time timeline: one sentence across four lanes, with a playhead.
  const WORDS = [['Can', 2], ['we', 1], ['move', 2], ['lunch', 2], ['to', 1], ['Friday', 3]];
  const plan = (() => { let t = 0.4; return WORDS.map(([w, s]) => { const d = 0.22 + s * 0.17, o = { w, s, a: t, b: t + d }; t += d + 0.08; return o; }); })();
  const SPAN = 6.4, LAG = 0.3, TYPED_SHIFT = plan.at(-1).b + 1.4 - plan[0].a;
  document.querySelectorAll('[data-lane]').forEach((cv) => register(cv, () => grid(cv, Math.floor(cv.clientWidth / (cv.clientHeight / 10)), 10), (g, ms) => {
    const lane = cv.dataset.lane, { cols, rows, ctx } = g;
    const C = { hot: css('--accent'), warm: css('--accent-2'), cool: css('--cool'), ink: css('--ink'), dim: '#e1e2e5' };
    const now = (ms / 1000) % (SPAN + 1.4);
    const toX = (s) => Math.round((s / SPAN) * cols);
    const head = Math.min(toX(now), cols - 1);
    for (let x = 0; x < cols; x++) {
      const s = (x + 0.5) / cols * SPAN, past = x <= head;
      for (let y = 0; y < rows; y++) {
        let on = false, color = C.ink;
        const mid = Math.abs(y + 0.5 - rows / 2);
        if (lane === 'lips') {
          const it = plan.find((p) => s >= p.a && s < p.b);
          if (it) { const p = (s - it.a) / (it.b - it.a); on = mid < 1 + 3.5 * Math.abs(Math.sin(Math.PI * p * it.s)); color = C.warm; }
        } else if (lane === 'voice' || lane === 'typed') {
          const shift = lane === 'voice' ? LAG : TYPED_SHIFT;
          const it = plan.find((p) => s >= p.a + shift && s < p.b + shift);
          if (it) { const n = Math.abs(Math.sin(x * 1.3) * Math.sin(x * 0.37 + 1)); on = mid < 0.8 + 4 * n; color = lane === 'voice' ? C.hot : '#9a9ca3'; }
        }
        if (on) px(g, x, y, past ? color : C.dim);
      }
    }
    if (lane === 'words') {
      const fs = Math.round(Math.min(15 * Math.min(devicePixelRatio || 1, 2), g.cell * 3.4));
      let prevRight = -Infinity;
      ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      plan.forEach((p) => {
        const lockAt = p.b + 0.05;
        ctx.fillStyle = now < lockAt ? C.dim : now < lockAt + 0.3 ? C.cool : C.ink;
        const x = g.ox + toX(p.a) * g.cell;
        if (x < prevRight + g.cell) return;
        ctx.fillText(p.w, x, g.oy + rows * g.cell / 2);
        prevRight = x + ctx.measureText(p.w).width;
      });
    }
    for (let y = 0; y < rows; y++) px(g, head, y, C.cool, 0.9, 0.3);
  }));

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

  // Vision scene: an open-plan office. The middle worker takes a call by mouthing into their laptop,
  // the camera tracks their lips, and the coworkers around them keep working in peace.
  const LINES = ['Can we move the review to 3pm?', "I'll send the deck right after this.", 'Sounds good. Talk soon.'];
  const lines = (() => {
    let t = 500;
    return LINES.map((text) => {
      const words = text.split(' ').map((w) => { const d = 200 + w.length * 55, o = { w, a: t, b: t + d }; t += d + 70; return o; });
      const line = { words, a: words[0].a, b: t, hold: t + 1500 };
      t = line.hold + 500;
      return line;
    });
  })();
  const SCENE_END = lines.at(-1).hold + 700;
  const BY = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((v) => (v + 0.5) / 16);
  const bay = (x, y) => BY[(y & 3) * 4 + (x & 3)];
  document.querySelectorAll('canvas.scene').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 84 : 160, 44), (g, ms) => {
    const { cols, rows, ctx } = g;
    const offX = cols < 160 ? 38 : 0, narrow = cols < 160;
    const t = ms % SCENE_END;
    const buf = new Array(cols * rows);
    const set = (x, y, c) => { x = Math.round(x) - offX; y = Math.round(y); if (x >= 0 && x < cols && y >= 0 && y < rows) buf[y * cols + x] = c; };
    const rect = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) set(x, y, typeof c === 'function' ? c(x, y) : c); };
    const P = {
      ink: '#2a2a30', frame: '#cfd0d5', glass: '#eaf0fb', glass2: '#dfe7f8', city: '#d2daee', lit: '#f6efd6',
      floor: '#ececef', base: '#dcdde1', desk: '#e3e4e8', deskEdge: '#c4c5cb', leg: '#c4c5cb', shadow: '#dedfe3',
      mon: '#2f2f35', monRim: '#45454c', lap: '#d4d5da', lapEdge: '#aeb0b7', leaf: '#8fb39a', leaf2: '#74997f', pot: '#b9a597',
      hot: css('--accent'), cool: css('--cool'), white: '#ffffff', steam: '#d3d4d9', glow: '#cfd8f6', warm: '#ffd38a',
    };

    // Floor, baseboard and windows with a skyline.
    rect(0 + offX, 40, cols - 1 + offX, rows - 1, P.floor);
    rect(0 + offX, 39, cols - 1 + offX, 39, P.base);
    const skyline = [7, 10, 5, 12, 8, 6, 11, 9, 4, 10, 7, 13, 6, 9, 5, 11];
    const windowAt = (x0, x1) => {
      rect(x0, 3, x1, 22, P.frame);
      rect(x0 + 1, 4, x1 - 1, 21, (x, y) => (bay(x, y) < (y - 4) / 26 ? P.glass2 : P.glass));
      let x = x0 + 1, i = x0;
      while (x < x1 - 1) {
        const w = 3 + (i % 3), h = skyline[i % skyline.length];
        rect(x, 22 - h, Math.min(x + w - 1, x1 - 1), 21, (px_, py_) => ((px_ + py_) % 3 === 0 && py_ % 2 === 0 && (px_ * 7 + py_ * 3) % 5 === 0 ? P.lit : P.city));
        x += w + 1; i += 7;
      }
      for (let mx = x0 + 15; mx < x1; mx += 15) rect(mx, 4, mx, 21, P.frame);
      rect(x0 + 1, 12, x1 - 1, 12, P.frame);
    };
    windowAt(4, 60);
    windowAt(100, 156);
    // Pendant lamps with a soft warm glow.
    for (const lx of [14, 146]) {
      rect(lx, 0, lx, 3, P.ink);
      rect(lx - 3, 4, lx + 3, 5, P.ink);
      for (let y = 6; y < 13; y++) for (let x = lx - 6; x <= lx + 6; x++) if (bay(x, y) < 0.32 - (y - 6) * 0.04 - Math.abs(x - lx) * 0.03) set(x, y, P.warm);
    }

    // People. Front-facing, seated behind the desk.
    const blink = (seed) => (ms + seed) % 3900 < 130;
    function person(cx, o) {
      const cy = o.cy;
      const shade = (x, y, base, dark) => (x - cx > 1 && bay(x, y) < (x - cx - 1) / 6 ? dark : base);
      if (o.hair === 'long') for (let y = cy - 7; y <= cy + 8; y++) for (let x = cx - 7; x <= cx + 7; x++) {
        const inside = ((x - cx) / 6.6) ** 2 + ((y - cy + 0.5) / 7.4) ** 2 <= 1 || (y > cy && Math.abs(x - cx) >= 4 && Math.abs(x - cx) <= 7);
        if (inside) set(x, y, o.hairC);
      }
      // torso and arms
      for (let y = cy + 7; y <= 33; y++) {
        const hw = y < cy + 9 ? 4 + (y - cy - 7) * 2.5 : 9;
        for (let x = cx - hw; x <= cx + hw; x++) set(x, y, shade(x, y, o.shirt, o.shirtD));
      }
      rect(cx - 1, cy + 7, cx + 1, cy + 8, o.collar || o.shirtD);
      rect(cx - 10, 32, cx - 5, 33, o.shirt); rect(cx + 5, 32, cx + 10, 33, o.shirtD);
      rect(cx - 5, 33, cx - 4, 33, o.skin); rect(cx + 4, 33, cx + 5, 33, o.skinD);
      // neck, ears, head
      rect(cx - 2, cy + 5, cx + 2, cy + 7, o.skinD);
      rect(cx - 6, cy - 1, cx - 6, cy + 1, o.skin); rect(cx + 6, cy - 1, cx + 6, cy + 1, o.skinD);
      for (let y = cy - 6; y <= cy + 6; y++) for (let x = cx - 5; x <= cx + 5; x++)
        if (((x - cx) / 5.4) ** 2 + ((y - cy) / 6.4) ** 2 <= 1) set(x, y, shade(x, y, o.skin, o.skinD));
      // hair on top
      for (let y = cy - 8; y <= cy - 2; y++) for (let x = cx - 6; x <= cx + 6; x++) {
        const cap = ((x - cx) / 5.9) ** 2 + ((y - cy + 0.5) / 7) ** 2 <= 1;
        if (cap && (y <= cy - 4 || Math.abs(x - cx) >= 5)) set(x, y, o.hairC);
      }
      if (o.hair === 'bun') for (let y = cy - 10; y <= cy - 7; y++) for (let x = cx - 2; x <= cx + 2; x++) if ((x - cx) ** 2 + (y - cy + 8.5) ** 2 <= 4.5) set(x, y, o.hairC);
      if (o.hair === 'part') rect(cx + 1, cy - 6, cx + 1, cy - 4, o.skinD);
      // brows, eyes, nose, mouth
      rect(cx - 3, cy - 2, cx - 2, cy - 2, o.hairC); rect(cx + 2, cy - 2, cx + 3, cy - 2, o.hairC);
      if (blink(o.seed)) { rect(cx - 3, cy, cx - 2, cy, o.skinD); rect(cx + 2, cy, cx + 3, cy, o.skinD); }
      else { set(cx - 2, cy, P.ink); set(cx + 2, cy, P.ink); }
      set(cx, cy + 2, o.skinD);
      if (o.talk) {
        if (o.open) { rect(cx - 1, cy + 3, cx + 1, cy + 3, P.hot); rect(cx - 1, cy + 4, cx + 1, cy + 4, P.ink); rect(cx - 1, cy + 5, cx + 1, cy + 5, P.hot); }
        else rect(cx - 1, cy + 4, cx + 1, cy + 4, P.hot);
      } else rect(cx - 1, cy + 4, cx + 1, cy + 4, o.lip);
      if (o.phones) {
        rect(cx - 5, cy - 9, cx + 5, cy - 9, P.ink);
        rect(cx - 6, cy - 8, cx - 6, cy - 3, P.ink); rect(cx + 6, cy - 8, cx + 6, cy - 3, P.ink);
        rect(cx - 7, cy - 2, cx - 6, cy + 2, P.ink); rect(cx + 6, cy - 2, cx + 7, cy + 2, P.ink);
      }
      if (o.earbud) set(cx + 6, cy, P.white);
    }
    function monitor(cx) {
      rect(cx - 7, 24, cx + 7, 31, P.mon);
      rect(cx - 7, 24, cx + 7, 24, P.monRim);
      rect(cx - 1, 32, cx + 1, 33, P.monRim); rect(cx - 3, 33, cx + 3, 33, P.monRim);
    }
    const bob = Math.floor(ms / 420) % 2;
    const cur = lines.find((l) => t >= l.a && t < l.hold);
    const word = cur && cur.words.find((w) => t >= w.a && t < w.b);
    const open = !!word && Math.sin(Math.PI * (t - word.a) / (word.b - word.a)) > 0.35;

    person(36, { cy: 17 + bob, skin: '#c99f84', skinD: '#b48a70', hairC: '#2a2a30', hair: 'short', shirt: '#8fa3c8', shirtD: '#7d91b6', lip: '#a9786a', phones: true, seed: 700 });
    for (let y = 20; y <= 22; y++) for (let x = 32; x <= 40; x++) if (bay(x, y) < 0.18) set(x, y + bob, P.glow);
    monitor(36);
    person(124, { cy: 17, skin: '#8d6450', skinD: '#7a5443', hairC: '#1f1d1d', hair: 'long', shirt: '#d6d6da', shirtD: '#c4c5cb', lip: '#6d4a3c', seed: 2100 });
    monitor(124);
    person(80, { cy: 18, skin: '#ecd6c6', skinD: '#dcc0ad', hairC: '#3a2f2a', hair: 'part', shirt: '#3a3a42', shirtD: '#2f2f36', collar: '#f1f1f3', lip: '#c98f80', talk: true, open, earbud: true, seed: 0 });

    // Desk, laptop, mug, plant.
    rect(2, 34, 157, 34, P.desk);
    rect(2, 35, 157, 35, P.deskEdge);
    for (const lx of [6, 153]) rect(lx, 36, lx + 1, 39, P.leg);
    rect(72, 27, 88, 33, P.lap);
    rect(72, 27, 88, 27, P.lapEdge); rect(72, 27, 72, 33, P.lapEdge); rect(88, 27, 88, 33, P.lapEdge);
    rect(79, 30, 81, 30, P.white);
    rect(92, 31, 94, 33, P.white); set(95, 32, P.frame); rect(92, 31, 94, 31, P.frame);
    for (let k = 0; k < 3; k++) { const yy = 29 - k - (Math.floor(ms / 300) % 2); set(93 + ((k + Math.floor(ms / 300)) % 2), yy, P.steam); }
    rect(140, 30, 145, 33, P.pot); rect(140, 30, 145, 30, '#a69283');
    for (let y = 22; y <= 29; y++) for (let x = 136; x <= 149; x++) {
      const d1 = ((x - 140) / 3.2) ** 2 + ((y - 25) / 3.4) ** 2, d2 = ((x - 145) / 3.2) ** 2 + ((y - 24) / 3.8) ** 2, d3 = ((x - 142.5) / 2.4) ** 2 + ((y - 28) / 2) ** 2;
      if (Math.min(d1, d2, d3) <= 1) set(x, y, bay(x, y) < 0.4 ? P.leaf2 : P.leaf);
    }

    // While speaking: a tracking box locks onto the lips and the camera scan pulses.
    if (cur) {
      const c = P.cool;
      if (open || Math.floor(ms / 220) % 2) {
        for (const [x, y, dx, dy] of [[76, 20, 1, 1], [84, 20, -1, 1], [76, 25, 1, -1], [84, 25, -1, -1]]) { set(x, y, c); set(x + dx, y, c); set(x, y + dy, c); }
        for (let y = 26; y >= 25; y--) set(80, y, c);
      }
    }

    // Paint the buffer.
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) { const c = buf[y * cols + x]; if (c) px(g, x, y, c, 1, 0.9); }

    // Quiet zone sign (wide layouts only, phones crop to the speaker).
    if (!narrow) {
    const fs = Math.max(11, Math.round(g.cell * 2));
    ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
    const sign = 'Quiet zone', sw = Math.ceil(ctx.measureText(sign).width / g.cell) + 4, sx = 63 - offX, sy = 4;
    for (let y = sy; y < sy + 5; y++) for (let x = sx; x < sx + sw; x++) px(g, x, y, y === sy || y === sy + 4 || x === sx || x === sx + sw - 1 ? '#c4c5cb' : '#ffffff', 1, 1);
    ctx.fillStyle = css('--ink'); ctx.fillText(sign, g.ox + (sx + 2) * g.cell, g.oy + (sy + 2.5) * g.cell);
    }

    // What the other person on the call hears, in the speaker's own voice.
    if (cur) {
      const shown = cur.words.filter((w) => t >= w.a).map((w) => w.w).join(' ');
      const bf = Math.max(11, Math.round(g.cell * 2.1));
      ctx.font = `500 ${bf}px Geist, system-ui, sans-serif`;
      const full = ctx.measureText(cur.words.map((w) => w.w).join(' ')).width;
      const wC = Math.ceil(full / g.cell) + 9, hC = Math.ceil(bf / g.cell) + 3;
      const bx = Math.max(1, Math.min(cols - wC - 1, 87 - offX)), by = narrow ? 2 : 6;
      for (let y = by; y < by + hC; y++) for (let x = bx; x < bx + wC; x++) {
        const edge = y === by || y === by + hC - 1 || x === bx || x === bx + wC - 1;
        const corner = (y === by || y === by + hC - 1) && (x === bx || x === bx + wC - 1);
        if (!corner) px(g, x, y, edge ? P.ink : P.white, 1, 1);
      }
      for (let i = 0; i < 2; i++) px(g, bx + 1 - i, by + hC + i, P.ink, 1, 1);
      const mid = by + Math.floor(hC / 2), lvl = word ? 1 : 0;
      [[2, 1], [3, 2], [4, 1]].forEach(([dx, h]) => { for (let k = -h * lvl; k <= h * lvl; k++) px(g, bx + dx, mid + k, P.hot, 1, 0.8); });
      ctx.fillStyle = P.ink;
      ctx.fillText(shown, g.ox + (bx + 6) * g.cell, g.oy + (by + hC / 2) * g.cell);
    }
  }));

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

  // Status tiles: training curve, clinical checklist, waitlist queue.
  document.querySelectorAll('canvas.st-art').forEach((cv) => register(cv, () => grid(cv, 56), (g, t) => {
    const { cols, rows } = g, art = cv.dataset.art;
    const ink = css('--ink'), hot = css('--accent'), cool = css('--cool'), soft = '#c9cace';
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) if ((x + y) % 2 === 0) dot(g, x, y, '#dcdde1', 1);
    if (art === 'train') {
      const x0 = 5, x1 = cols - 4, y0 = 3, y1 = rows - 4, span = x1 - x0;
      for (let y = y0; y <= y1; y++) px(g, x0 - 1, y, soft, 1, 0.86);
      for (let x = x0 - 1; x <= x1; x++) px(g, x, y1 + 1, soft, 1, 0.86);
      const prog = reduce ? span : Math.floor(((t % 5200) / 4200) * span);
      let prev = null;
      for (let k = 0; k <= Math.min(prog, span); k++) {
        const v = Math.exp(-k / (span * 0.28)) * 0.86 + 0.08 + 0.04 * Math.sin(k * 1.7);
        const y = Math.round(y0 + (1 - v) * (y1 - y0));
        if (prev !== null) for (let yy = Math.min(prev, y); yy <= Math.max(prev, y); yy++) px(g, x0 + k, yy, hot, 1, 0.86);
        prev = y;
        if (k === Math.min(prog, span)) { px(g, x0 + k, y, cool, 1, 1); px(g, x0 + k, y - 1, cool, 1, 0.6); }
      }
    } else if (art === 'pilot') {
      const w = 22, x0 = Math.round(cols / 2 - w / 2), y0 = 2, y1 = rows - 2;
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x0 + w; x++) {
        const edge = y === y0 || y === y1 || x === x0 || x === x0 + w;
        px(g, x, y, edge ? ink : '#ffffff', 1, edge ? 0.86 : 1);
      }
      for (let x = x0 + 7; x <= x0 + w - 7; x++) { px(g, x, y0 - 1, ink, 1, 0.86); px(g, x, y0, '#8e9098', 1, 0.86); }
      const done = reduce ? 4 : Math.floor((t % 5600) / 1100);
      for (let r = 0; r < 4; r++) {
        const y = y0 + 4 + r * Math.max(3, Math.floor((y1 - y0 - 6) / 4));
        for (let x = x0 + 3; x <= x0 + 5; x++) for (let yy = y - 1; yy <= y + 1; yy++) px(g, x, yy, r < done ? hot : soft, 1, 0.86);
        for (let x = x0 + 8; x <= x0 + w - 3 - (r % 2) * 4; x++) px(g, x, y, soft, 1, 0.86);
      }
      const cx = x0 + w + 6, cy = y0 + 4;
      for (let k = -2; k <= 2; k++) { px(g, cx + k, cy, cool, 1, 0.86); px(g, cx, cy + k, cool, 1, 0.86); }
    } else {
      const phoneX = cols - 14, py0 = 2, py1 = rows - 3;
      for (let y = py0; y <= py1; y++) for (let x = phoneX; x <= phoneX + 8; x++) {
        const edge = y === py0 || y === py1 || x === phoneX || x === phoneX + 8;
        px(g, x, y, edge ? ink : '#ffffff', 1, edge ? 0.86 : 1);
      }
      for (let x = phoneX + 3; x <= phoneX + 5; x++) px(g, x, py0 + 1, ink, 1, 0.86);
      const step = reduce ? 0 : (t % 1400) / 1400, base = rows - 3;
      for (let i = 0; i < 5; i++) {
        const x = Math.round(4 + i * 7 + step * 7), front = i === 4;
        if (x + 3 >= phoneX) continue;
        const c = front ? hot : ink;
        for (let y = base - 7; y <= base - 5; y++) for (let xx = x; xx <= x + 2; xx++) px(g, xx, y, c, 1, 0.86);
        for (let y = base - 4; y <= base; y++) for (let xx = x - (y < base - 1 ? 1 : 0); xx <= x + 2 + (y < base - 1 ? 1 : 0); xx++) px(g, xx, y, front ? hot : '#8e9098', 1, 0.86);
      }
      const ping = !reduce && step > 0.7;
      px(g, phoneX + 4, Math.round((py0 + py1) / 2), ping ? hot : cool, 1, 1);
      if (ping) for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) px(g, phoneX + 4 + dx, Math.round((py0 + py1) / 2) + dy, hot, 0.7, 0.86);
    }
  }));

  const paint = (s, t) => { s.g.ctx.clearRect(0, 0, s.cv.width, s.cv.height); s.draw(s.g, t); };
  const fit = () => canvases.forEach((s) => { s.g = s.setup(); paint(s, reduce ? 6000 : 1800); });
  fit(); addEventListener('resize', fit);
  document.fonts?.ready.then(fit);
  if (reduce) return;
  const io = new IntersectionObserver((es) => es.forEach((e) => { canvases.find((s) => s.cv === e.target).on = e.isIntersecting; }));
  canvases.forEach((s) => io.observe(s.cv));
  const loop = (t) => { canvases.forEach((s) => s.on && paint(s, t)); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
})();
