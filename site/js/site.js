(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Waitlist: both forms, and agents through the WebMCP tool below, insert into the Supabase `waitlist` table with
  // the public key. Row-level security lets the public add rows but never read them (supabase/migrations).
  const { supabaseUrl, supabaseKey } = document.body.dataset;
  const join = async (email, who, source) => {
    const res = await fetch(`${supabaseUrl}/rest/v1/waitlist`, {
      method: 'POST',
      headers: { apikey: supabaseKey, 'Content-Type': 'application/json', Prefer: 'return=minimal' },
      body: JSON.stringify({ email: String(email).trim(), who: who || null, source }),
    });
    if (res.status === 409) return 'already';
    if (!res.ok) throw new Error(res.status);
    return 'joined';
  };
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
        const result = await join(data.get('email'), data.get('who'), data.get('source'));
        form.reset();
        say(result === 'already' ? "You're already on the list. We'll be in touch." : "You're on the list. We'll be in touch.", true);
      } catch {
        say('Something went wrong. Please try again in a moment.', false);
      } finally {
        btn.disabled = false;
      }
    });
  });

  // WebMCP: browser agents can join the waitlist for the person they act for, through the same path as the forms.
  const mc = document.modelContext || navigator.modelContext;
  if (supabaseUrl && mc && typeof mc.registerTool === 'function') {
    mc.registerTool({
      name: 'join_waitlist',
      description: 'Add a person to the Silent Voice early access list, so they are invited to try the app when it is ready. The app is in development and not yet available. Confirm with the person before submitting their email.',
      inputSchema: {
        type: 'object',
        properties: {
          email: { type: 'string', format: 'email', description: 'The email address of the person joining the list.' },
          who: { type: 'string', enum: ['patient', 'family', 'clinician'], description: 'Optional. patient if they lost their voice, family if they are a family member or caregiver, clinician if they treat patients. Leave out for anyone else.' },
        },
        required: ['email'],
      },
      annotations: { consequentialHint: true },
      execute: async ({ email, who }) => {
        try {
          const result = await join(email, who, 'agent');
          return { content: [{ type: 'text', text: result === 'already' ? 'This email is already on the Silent Voice early access list.' : 'Added to the Silent Voice early access list. The team will email when the app is ready to try.' }] };
        } catch {
          return { isError: true, content: [{ type: 'text', text: 'The sign-up failed. Try again later, or email hello@silentvoice.io.' }] };
        }
      },
    });
  }

  // Reveal blocks as they scroll in.
  if (!reduce && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
    }), { rootMargin: '0px 0px -8% 0px' });
    document.querySelectorAll('.sec-head, .compare, .tracks, .features, .evidence, .poc-links, .status, .vision, .world, .bet, .cta-in').forEach((el) => {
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
