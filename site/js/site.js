(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Waitlist: both forms insert into the Supabase `waitlist` table with the public key.
  // Row-level security lets the public add rows but never read them (supabase/migrations).
  const { supabaseUrl, supabaseKey } = document.body.dataset;
  document.querySelectorAll('[data-waitlist]').forEach((form) => {
    const status = form.parentElement.querySelector('[data-status]');
    const btn = form.querySelector('button');
    const say = (msg, ok) => { if (status) { status.textContent = msg; status.classList.toggle('ok', ok); } };
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const data = new FormData(form);
      if (data.get('_gotcha')) { form.reset(); say("You're on the list. We'll be in touch.", true); return; }
      btn.disabled = true;
      try {
        const res = await fetch(`${supabaseUrl}/rest/v1/waitlist`, {
          method: 'POST',
          headers: { apikey: supabaseKey, 'Content-Type': 'application/json', Prefer: 'return=minimal' },
          body: JSON.stringify({ email: String(data.get('email')).trim(), who: data.get('who') || null, source: data.get('source') }),
        });
        if (res.status === 409) { form.reset(); say("You're already on the list. We'll be in touch.", true); return; }
        if (!res.ok) throw new Error(res.status);
        form.reset();
        say("You're on the list. We'll be in touch.", true);
      } catch {
        say('Something went wrong. Please try again in a moment.', false);
      } finally {
        btn.disabled = false;
      }
    });
  });

  // "For investors" links jump to the form with Investor selected.
  document.querySelectorAll('[data-pick]').forEach((a) => a.addEventListener('click', () => {
    const r = document.querySelector(`input[name="who"][value="${a.dataset.pick}"]`);
    if (r) { r.checked = true; setTimeout(() => document.getElementById('email-cta')?.focus({ preventScroll: true }), 400); }
  }));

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
