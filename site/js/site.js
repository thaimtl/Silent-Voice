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
    document.querySelectorAll('.sec-head, .compare, .tracks, .features, .evidence, .stats, .poc-grid, .then-now, .status, .pipe-wrap, .vision, .moat, .built, .cta-in').forEach((el) => {
      el.classList.add('reveal'); io.observe(el);
    });
  }

  // Photo deck: one card in front, the rest stacked behind. Auto-advance stops for good after any manual move.
  document.querySelectorAll('.deck').forEach((deck) => {
    const cards = [...deck.querySelectorAll('.card-photo')];
    const count = deck.querySelector('.deck-count'), cap = deck.querySelector('.deck-cap');
    let i = 0, timer, manual = false, visible = false;
    const show = () => {
      cards.forEach((c, k) => { c.dataset.pos = String((k - i + cards.length) % cards.length); c.setAttribute('aria-hidden', c.dataset.pos !== '0'); });
      count.textContent = `${i + 1} of ${cards.length}`;
      cap.textContent = cards[i].querySelector('figcaption').textContent;
    };
    const go = (d) => {
      const leaving = cards[i];
      i = (i + d + cards.length) % cards.length; show();
      if (d > 0 && !reduce) { leaving.dataset.pos = 'out'; setTimeout(show, 350); }
    };
    const stop = () => clearInterval(timer);
    const start = () => { stop(); if (!reduce && !manual && visible) timer = setInterval(() => go(1), 6000); };
    const user = (d) => { manual = true; stop(); go(d); };
    deck.querySelectorAll('[data-dir]').forEach((b) => b.addEventListener('click', () => user(+b.dataset.dir)));
    cards.forEach((c) => c.addEventListener('click', () => { if (c.dataset.pos === '0') user(1); }));
    deck.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight') user(1); if (e.key === 'ArrowLeft') user(-1); });
    let x0 = null;
    deck.addEventListener('touchstart', (e) => { x0 = e.touches[0].clientX; }, { passive: true });
    deck.addEventListener('touchend', (e) => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 40) user(dx < 0 ? 1 : -1); x0 = null; });
    deck.addEventListener('mouseenter', stop); deck.addEventListener('mouseleave', start);
    deck.addEventListener('focusin', stop); deck.addEventListener('focusout', start);
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; visible ? start() : stop(); }).observe(deck);
    show();
  });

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

  // Vision scene: two pixel people facing each other, talking with no sound. Bubbles fill in as their lips move.
  const SCRIPT = [
    [0, 'Are you free tonight?'], [1, 'After seven, yes.'], [0, 'Dinner at the usual place?'], [1, 'Perfect. See you there.'],
  ];
  const lines = (() => {
    let t = 400;
    return SCRIPT.map(([who, text]) => {
      const words = text.split(' ').map((w) => { const d = 200 + w.length * 55, o = { w, a: t, b: t + d }; t += d + 70; return o; });
      const line = { who, words, a: words[0].a, b: t, hold: t + 1300 };
      t = line.hold + 300;
      return line;
    });
  })();
  const SCENE_END = lines.at(-1).hold + 600;
  document.querySelectorAll('canvas.scene').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 72 : 128), (g, ms) => {
    const { cols, rows, ctx } = g;
    const t = ms % SCENE_END;
    const ink = css('--ink'), hot = css('--accent'), cool = css('--cool'), hair = '#2a2a30', skin = '#d3d4d9', shirt = ['#b8b9bf', '#d6d6da'];
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) if ((x + y) % 2 === 0) dot(g, x, y, '#d6d7db', 1);
    const speaking = (who) => {
      const l = lines.find((l) => l.who === who && t >= l.a && t < l.b);
      const w = l && l.words.find((w) => t >= w.a && t < w.b);
      return w ? Math.sin(Math.PI * (t - w.a) / (w.b - w.a)) > 0.35 : false;
    };
    const narrow = cols < 100, unit = rows / (narrow ? 50 : 38), cy = Math.round(rows * 0.52);
    const heads = [{ cx: Math.round(cols * (narrow ? 0.24 : 0.32)), dir: 1 }, { cx: Math.round(cols * (narrow ? 0.76 : 0.68)), dir: -1 }];
    heads.forEach(({ cx, dir }, who) => {
      const open = speaking(who);
      const R = (v) => Math.round(v * unit);
      for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
        const dx = (x - cx) * dir, dy = y - cy;
        let c = null;
        const inHead = (dx / R(8.5)) ** 2 + (dy / R(10.5)) ** 2 <= 1;
        if (inHead) c = skin;
        if (inHead && (dy < -R(4) || (dx < -R(1) && dy < R(5)))) c = hair;
        if (dx >= R(8) && dx <= R(9.5) && dy >= -R(1) && dy <= R(1.2)) c = skin;
        if (dx >= R(4) && dx < R(4) + Math.max(1, R(1.2)) && dy === -R(2)) c = ink;
        if (dx >= R(5) && dx <= R(8)) {
          const top = R(4), lip = Math.max(1, R(1));
          if (dy >= top && dy < top + lip) c = hot;
          if (open) {
            if (dy >= top + lip && dy < top + 2 * lip && dx >= R(6)) c = ink;
            if (dy >= top + 2 * lip && dy < top + 3 * lip) c = hot;
          } else if (dy >= top + lip && dy < top + 2 * lip) c = hot;
        }
        if (Math.abs(dx + R(1)) <= R(3) && dy > R(9) && dy <= R(13)) c = skin;
        if (dy > R(13) && dy <= R(22) && Math.abs(dx + R(1)) <= R(11) - Math.max(0, R(16) - dy) * 0.9) c = shirt[who];
        if (c) px(g, x, y, c, 1, 0.86);
      }
    });
    // Speech bubble for the current line.
    const cur = lines.find((l) => t >= l.a && t < l.hold);
    if (cur) {
      const shown = cur.words.filter((w) => t >= w.a).map((w) => w.w).join(' ');
      const fs = Math.max(11, Math.round(g.cell * (cols < 100 ? 2.6 : 2.2)));
      ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
      const full = ctx.measureText(cur.words.map((w) => w.w).join(' ')).width;
      const wCells = Math.ceil(full / g.cell) + 4, hCells = Math.ceil(fs / g.cell) + 3;
      const { cx, dir } = heads[cur.who];
      const bx = dir > 0 ? Math.min(cx + 4, cols - wCells - 1) : Math.max(1, cx - 4 - wCells), by = Math.max(1, cy - Math.round(unit * 10.5) - hCells - 3);
      for (let y = by; y < by + hCells; y++) for (let x = bx; x < bx + wCells; x++) {
        const edge = y === by || y === by + hCells - 1 || x === bx || x === bx + wCells - 1;
        const corner = (y === by || y === by + hCells - 1) && (x === bx || x === bx + wCells - 1);
        if (!corner) px(g, x, y, edge ? ink : '#ffffff', 1, 1);
      }
      const tx = dir > 0 ? bx + 2 : bx + wCells - 3;
      for (let k = 0; k < 2; k++) px(g, tx + (dir > 0 ? -k : k), by + hCells + k, ink, 1, 1);
      ctx.fillStyle = ink;
      ctx.fillText(shown, g.ox + (bx + 2) * g.cell, g.oy + (by + hCells / 2) * g.cell);
    }
    // A phone held up by whoever is speaking. Its camera dot scans the lips.
    const talker = lines.find((l) => t >= l.a && t < l.hold);
    if (talker) {
      const { cx, dir } = heads[talker.who];
      const R = (v) => Math.round(v * unit);
      const pw = Math.max(4, R(5)), ph = Math.max(8, R(10));
      const px0 = cx + dir * R(15) - (dir > 0 ? 0 : pw), py0 = cy + R(2);
      for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
        const edge = x === 0 || y === 0 || x === pw - 1 || y === ph - 1;
        px(g, px0 + x, py0 + y, edge ? ink : '#3a3a42', 1, 0.86);
      }
      const camX = dir > 0 ? px0 : px0 + pw - 1;
      px(g, camX, py0 + 1, cool, 1, 0.86);
      if (speaking(talker.who) || Math.floor(ms / 180) % 2) {
        const lipX = cx + dir * R(8), lipY = cy + R(5);
        const steps = Math.abs(camX - lipX);
        for (let k = 1; k < steps; k += 2) px(g, camX - dir * k, Math.round(py0 + 1 + (lipY - py0 - 1) * k / steps), cool, 0.8, 0.5);
      }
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
