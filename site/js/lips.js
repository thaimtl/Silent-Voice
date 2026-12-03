// The mouth model shared by the phone and the hero: viseme shapes, a timeline per phrase, and the lip contour.
window.Lips = (() => {
  // Visemes: M pressed (m b p), F lip under teeth (f v), T teeth (t d n s k), L tongue tip (l th),
  // H neutral, A open, E wide, O round, U pursed (oo w r).
  const V = (open, wide, teeth, tongue, tip, press, tuck, loud) => ({ open, wide, teeth, tongue, tip, press, tuck, loud });
  const VIS = {
    _: V(0.02, 0, 0, 0, 0, 0, 0, 0),
    M: V(0, 0, 0, 0, 0, 1, 0, 0.3),
    F: V(0.12, 0.25, 1, 0, 0, 0, 1, 0.25),
    T: V(0.2, 0.35, 0.9, 0.2, 0, 0, 0, 0.35),
    L: V(0.34, 0.2, 0.8, 1, 1, 0, 0, 0.5),
    H: V(0.45, 0.05, 0.6, 0.5, 0, 0, 0, 0.75),
    A: V(0.85, 0.15, 0.6, 0.6, 0, 0, 0, 1),
    E: V(0.36, 1, 1, 0.4, 0, 0, 0, 0.85),
    O: V(0.62, -0.75, 0.25, 0.5, 0, 0, 0, 0.95),
    U: V(0.22, -1, 0, 0, 0, 0, 0, 0.6),
  };
  const KEYS = Object.keys(VIS._);
  const VOWEL = /[HAEOU]/;

  // Timeline: one keyframe per viseme, vowels held longer than consonants.
  function plan([text, vis]) {
    const keys = [{ t: 300, v: VIS._ }];
    let t = 500;
    const words = text.split(' ').map((w, i) => {
      const start = t;
      for (const ch of vis.split(' ')[i]) {
        const d = VOWEL.test(ch) ? 170 : 110;
        keys.push({ t: t + d / 2, v: VIS[ch] });
        t += d;
      }
      const word = { w, start, end: t };
      t += 70;
      return word;
    });
    keys.push({ t: t + 120, v: VIS._ });
    return { keys, words, end: t + 2400 };
  }
  const ease = (p) => p * p * (3 - 2 * p);
  function shape(p, el) {
    const k = p.keys;
    if (el <= k[0].t || el >= k[k.length - 1].t) return { ...VIS._ };
    let i = 0;
    while (k[i + 1].t <= el) i++;
    const f = ease((el - k[i].t) / (k[i + 1].t - k[i].t)), out = {};
    for (const n of KEYS) out[n] = k[i].v[n] + (k[i + 1].v[n] - k[i].v[n]) * f;
    return out;
  }
  function derive(s) {
    const rnd = Math.max(0, -s.wide), spr = Math.max(0, s.wide);
    return {
      s, rnd, spr,
      hw: 20 * (1 + 0.1 * spr - 0.3 * rnd) * (1 - 0.06 * s.open),
      Tu: 4.4 + 1.6 * rnd - 2 * s.press,
      Tl: 6.2 + 1.6 * rnd - 2.8 * s.press - 2.2 * s.tuck,
      G: s.open * 13,
      iw: 0.9 - 0.4 * rnd,
      k: 0.6 - 0.3 * spr - 0.1 * rnd,
    };
  }
  // Lip contour at column offset X from the centre (cells; y grows down from the mouth line).
  function edges(X, P) {
    const nx = X / P.hw, a = Math.abs(nx);
    if (a >= 1) return null;
    const u = nx / P.iw, g = Math.abs(u) < 1 ? P.G * Math.pow(1 - u * u, P.k) : 0;
    const c = (0.4 * (1 - P.spr) - 1.3 * P.spr) * nx * nx + 0.6 * Math.exp(-((nx * 3.5) ** 2)) * Math.max(0, 1 - P.s.open * 3);
    const iu = c - 0.38 * g, il = c + 0.62 * g;
    const bow = 1.2 * Math.exp(-(((a - 0.22) * 4.5) ** 2)) * (1 - 0.5 * P.rnd) - 0.7 * Math.exp(-((nx * 10) ** 2));
    return { a, u, g, iu, il, top: iu - P.Tu * Math.sqrt(1 - a * a) - bow, bot: il + P.Tl * Math.pow(1 - a * a, 0.62) };
  }

  return { VIS, KEYS, plan, shape, derive, edges };
})();
