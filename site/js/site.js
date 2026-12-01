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

  // Vision scene: an open-plan office. The middle worker takes a call by mouthing into their laptop camera,
  // while the coworkers around them keep working undisturbed.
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
  document.querySelectorAll('canvas.scene').forEach((cv) => register(cv, () => grid(cv, cv.clientWidth < 600 ? 72 : 128), (g, ms) => {
    const { cols, rows, ctx } = g;
    const t = ms % SCENE_END;
    const C = { ink: css('--ink'), hot: css('--accent'), cool: css('--cool'), hair: '#2a2a30', skin: '#d3d4d9', shirt: '#b8b9bf', shirt2: '#d6d6da', desk: '#9a9ca3', screen: '#3a3a42' };
    const narrow = cols < 100, u = rows / 36, R = (v) => Math.round(v * u);
    const deskY = Math.round(rows * 0.8);
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) if ((x + y) % 2 === 0) dot(g, x, y, '#d6d7db', 1);
    const cur = lines.find((l) => t >= l.a && t < l.hold);
    const word = cur && cur.words.find((w) => t >= w.a && t < w.b);
    const open = !!word && Math.sin(Math.PI * (t - word.a) / (word.b - word.a)) > 0.35;

    // A front-facing person: head, hair, eyes, lips, neck, torso down to the desk.
    function person(cx, cy, k, o) {
      const S = (v) => Math.round(v * u * k);
      for (let y = 0; y < deskY; y++) for (let x = 0; x < cols; x++) {
        const dx = x - cx, dy = y - cy;
        let c = null;
        const inHead = (dx / S(6.5)) ** 2 + (dy / S(8)) ** 2 <= 1;
        if (inHead) c = C.skin;
        if (inHead && (dy < -S(3.5) || (Math.abs(dx) > S(5) && dy < S(1)))) c = C.hair;
        if (dy === -S(1) && Math.abs(Math.abs(dx) - S(2.5)) < 0.5) c = C.ink;
        if (o.lips) {
          const top = S(3.5), lip = Math.max(1, S(1)), half = S(2.2);
          if (Math.abs(dx) <= half) {
            if (dy >= top && dy < top + lip) c = C.hot;
            if (o.open) {
              if (dy >= top + lip && dy < top + 2 * lip && Math.abs(dx) < half) c = C.ink;
              if (dy >= top + 2 * lip && dy < top + 3 * lip) c = C.hot;
            } else if (dy >= top + lip && dy < top + 2 * lip) c = C.hot;
          }
        } else if (dy === S(4) && Math.abs(dx) <= S(1.5)) c = '#a5a6ad';
        if (Math.abs(dx) <= S(2) && dy > S(7.5) && dy <= S(9.5)) c = C.skin;
        if (dy > S(9.5) && Math.abs(dx) <= Math.min(S(9), S(3) + (dy - S(9.5)) * 1.6)) c = o.shirt;
        if (o.phones) {
          if (dy === -S(8.6) && Math.abs(dx) <= S(5)) c = C.ink;
          if (Math.abs(Math.abs(dx) - S(6.8)) <= S(0.8) && Math.abs(dy) <= S(1.6)) c = C.ink;
          if (Math.abs(Math.abs(dx) - S(6.1)) < 0.6 && dy < -S(1.6) && dy > -S(8.6)) c = C.ink;
        }
        if (c) px(g, x, y, c, 1, 0.86);
      }
    }
    // Monitor seen from behind, standing on the desk.
    function monitor(cx, k) {
      const S = (v) => Math.round(v * u * k), w = S(8), h = S(7), top = deskY - S(2.5) - h;
      for (let y = top; y < top + h; y++) for (let x = cx - w; x <= cx + w; x++) px(g, x, y, C.screen, 1, 0.86);
      for (let y = top + h; y < deskY; y++) px(g, cx, y, C.screen, 1, 0.86);
    }

    const mainX = Math.round(cols / 2), mainY = Math.round(rows * 0.44);
    const side = narrow ? [0.12, 0.88] : [0.2, 0.8];
    const k2 = narrow ? 0.8 : 0.9;
    person(Math.round(cols * side[0]), Math.round(rows * 0.42), k2, { shirt: C.shirt2, phones: true });
    person(Math.round(cols * side[1]), Math.round(rows * 0.42), k2, { shirt: C.shirt2 });
    monitor(Math.round(cols * side[0]), k2);
    monitor(Math.round(cols * side[1]), k2);
    person(mainX, mainY, 1, { shirt: C.shirt, lips: true, open });

    // Laptop seen from behind, its camera reading the main person's lips.
    const lw = R(7), lh = R(6), lt = deskY - lh;
    for (let y = lt; y < deskY; y++) for (let x = mainX - lw; x <= mainX + lw; x++) {
      const edge = y === lt || x === mainX - lw || x === mainX + lw;
      px(g, x, y, edge ? C.ink : C.screen, 1, 0.86);
    }
    px(g, mainX, lt + Math.round(lh / 2), '#8e9098', 1, 0.86);
    if (cur && (open || Math.floor(ms / 200) % 2)) {
      const lipY = mainY + R(3.5);
      for (let y = lt - 1; y > lipY + R(2.5); y -= 2) px(g, mainX, y, C.cool, 0.85, 0.5);
    }
    // Desk line across the room.
    for (let x = 0; x < cols; x++) { px(g, x, deskY, C.desk, 1, 0.86); if (x % 24 === 6) for (let y = deskY + 1; y < rows; y++) px(g, x, y, C.desk, 1, 0.86); }

    // Quiet zone sign on the wall.
    const fs = Math.max(11, Math.round(g.cell * (narrow ? 2.4 : 2)));
    ctx.font = `500 ${fs}px Geist, system-ui, sans-serif`; ctx.textBaseline = 'middle';
    const sign = 'Quiet zone', sw = Math.ceil(ctx.measureText(sign).width / g.cell) + 4, sx = narrow ? 1 : 3, sy = 1;
    for (let y = sy; y < sy + 5; y++) for (let x = sx; x < sx + sw; x++) px(g, x, y, y === sy || y === sy + 4 || x === sx || x === sx + sw - 1 ? C.desk : '#ffffff', 1, 1);
    ctx.fillStyle = C.ink; ctx.fillText(sign, g.ox + (sx + 2) * g.cell, g.oy + (sy + 2.5) * g.cell);

    // What the person on the other end of the call hears.
    if (cur) {
      const shown = cur.words.filter((w) => t >= w.a).map((w) => w.w).join(' ');
      const bf = Math.max(11, Math.round(g.cell * (narrow ? 2.6 : 2.2)));
      ctx.font = `500 ${bf}px Geist, system-ui, sans-serif`;
      const full = ctx.measureText(cur.words.map((w) => w.w).join(' ')).width;
      const wC = Math.min(cols - 2, Math.ceil(full / g.cell) + 4), hC = Math.ceil(bf / g.cell) + 3;
      const bx = Math.max(1, Math.min(cols - wC - 1, mainX + R(5))), by0 = Math.max(1, mainY - R(8) - hC - 1), by = bx < sx + sw + 1 && by0 < sy + 6 ? sy + 6 : by0;
      for (let y = by; y < by + hC; y++) for (let x = bx; x < bx + wC; x++) {
        const edge = y === by || y === by + hC - 1 || x === bx || x === bx + wC - 1;
        const corner = (y === by || y === by + hC - 1) && (x === bx || x === bx + wC - 1);
        if (!corner) px(g, x, y, edge ? C.ink : '#ffffff', 1, 1);
      }
      for (let i = 0; i < 2; i++) px(g, bx + 2 - i, by + hC + i, C.ink, 1, 1);
      ctx.fillStyle = C.ink;
      ctx.fillText(shown, g.ox + (bx + 2) * g.cell, g.oy + (by + hC / 2) * g.cell);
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
