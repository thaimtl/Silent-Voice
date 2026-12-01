(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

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
        say(`Opening your email app. If nothing opens, email ${contact}.`, true);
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
    document.querySelectorAll('.sec-head, .compare, .tracks, .features, .evidence, .poc-links, .then-now, .status, .pipe-wrap, .vision, .bet, .cta-in').forEach((el) => {
      el.classList.add('reveal'); io.observe(el);
    });
  }

  // Statement: words fill from grey to black as it scrolls through the viewport.
  const st = document.querySelector('[data-scrub]');
  if (st) {
    const text = st.textContent.trim().split(/\s+/);
    st.textContent = '';
    text.forEach((w, i) => { const sp = document.createElement('span'); sp.className = 'sw'; sp.textContent = w; st.append(sp, i < text.length - 1 ? ' ' : ''); });
    const words = [...st.querySelectorAll('.sw')];
    const update = () => {
      const r = st.getBoundingClientRect();
      const p = reduce ? 1 : Math.min(1, Math.max(0, (innerHeight * 0.85 - r.top) / (r.height + innerHeight * 0.35)));
      const n = Math.round(p * words.length);
      words.forEach((w, i) => w.classList.toggle('on', i < n));
    };
    addEventListener('scroll', update, { passive: true }); addEventListener('resize', update); update();
  }
})();
