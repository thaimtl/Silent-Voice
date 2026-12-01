# Silent Voice website

The landing page, as plain HTML, CSS and JavaScript with no build step.
All motion is drawn on `<canvas>` as pixel art in `js/hero.js` (the phone in the hero) and `js/site.js` (everything else).

Preview it locally:

```bash
python3 -m http.server 4321 -d site
```

Before launch:

- Set `data-endpoint` on `<body>` in `index.html` to a form service URL (Formspree, Loops) so waitlist signups are stored.
  Without it, the form opens a prefilled email to `data-contact` instead.
- Replace the placeholder contact address `hello@silentvoice.ai` with the real one.
- Use an absolute URL for `og:image` once the domain is known.
