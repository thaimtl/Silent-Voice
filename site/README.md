# Silent Voice website

The landing page, as plain HTML, CSS and JavaScript with no build step.
All motion is drawn on `<canvas>` as pixel art: `js/hero.js` for the phone in the hero, `js/art/*.js` for the other scenes, and `js/pixel.js` for the shared helpers and animation loop.

Preview it locally:

```bash
python3 -m http.server 4321 -d site
```

Signups from both forms go into the `waitlist` table in Supabase, using the public key set on `<body>` in `index.html`.
The table and its insert-only security rule live in `supabase/migrations/`, applied with `supabase db push`.
Read signups in the Supabase dashboard under Table Editor, or with `select * from waitlist order by created_at desc`.
