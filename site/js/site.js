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

  // WebMCP: browser agents can learn about Silent Voice and join the waitlist for the person they act for,
  // through the same path as the forms.
  const mc = document.modelContext || navigator.modelContext;
  if (supabaseUrl && mc && typeof mc.registerTool === 'function') {
    const text = (t) => ({ content: [{ type: 'text', text: t }] });
    mc.registerTool({
      name: 'get_overview',
      description: 'Describe Silent Voice: what it does, who it is for, and where it is today.',
      inputSchema: { type: 'object', properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => text('Silent Voice is building real-time silent speech: you mouth words without a sound and hear them spoken in your own voice, in person and on phone or video calls, through the camera in your phone or laptop. It is built first for people who have lost their voice, starting with laryngectomy patients, then everyone with voice loss, and later anyone who needs to speak without making a sound. The app is in development and not yet available. Joining the early access list is free. More: https://silentvoice.io/index.md'),
    });
    mc.registerTool({
      name: 'get_contact_options',
      description: 'List how to reach the Silent Voice team and how to join the early access list.',
      inputSchema: { type: 'object', properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => text('Email hello@silentvoice.io for anything, including patients, families, clinicians, partners, investors and press. Join the early access list at https://silentvoice.io/#join, or with the join_waitlist tool after the person agrees. Details: https://silentvoice.io/contact.md'),
    });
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
  // The story after the hero: a pinned stage plays one line at a time. Each line fades up, fills word by word in
  // reading order, holds, then lifts away as the next one rises in. With reduced motion the lines simply stack.
  const story = document.querySelector('.story');
  if (story) {
    const track = story.querySelector('.story-track'), stage = story.querySelector('.story-stage');
    const lines = [...story.querySelectorAll('[data-line]')];
    const words = lines.map((el) => {
      const text = el.textContent.trim().split(/\s+/);
      el.textContent = '';
      return text.map((w, i) => { const sp = document.createElement('span'); sp.className = 'sw'; sp.textContent = w; el.append(sp, i < text.length - 1 ? ' ' : ''); return sp; });
    });
    if (reduce) {
      story.classList.add('static');
      words.flat().forEach((w) => w.classList.add('lit'));
    } else {
      let queued = false;
      const update = () => {
        queued = false;
        const r = track.getBoundingClientRect(), run = r.height - stage.offsetHeight;
        const p = Math.min(1, Math.max(0, -r.top / run)), seg = 1 / lines.length;
        const k = Math.min(lines.length - 1, Math.floor(p / seg)), t = (p - k * seg) / seg;
        lines.forEach((el, i) => {
          const last = i === lines.length - 1;
          el.classList.toggle('on', (i === k && (last || t < 0.86)) || (i === k + 1 && t >= 0.86));
          el.classList.toggle('past', i < k || (i === k && !last && t >= 0.86));
        });
        // Fill finishes by two thirds of the line's scroll, so it holds fully lit before leaving.
        const fill = Math.min(1, Math.max(0, (t - 0.06) / 0.6));
        words.forEach((ws, i) => {
          const n = i < k ? ws.length : i > k ? 0 : Math.round(fill * ws.length);
          ws.forEach((w, j) => w.classList.toggle('lit', j < n));
        });
      };
      const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
      addEventListener('scroll', queue, { passive: true }); addEventListener('resize', queue); update();
    }
  }
})();
