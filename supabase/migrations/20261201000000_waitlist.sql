-- Early-access waitlist for the landing page. The public can add rows but never read, edit or delete them.
create table public.waitlist (
  id bigint generated always as identity primary key,
  email text not null check (char_length(email) <= 254 and email ~* '^[^@[:space:]]+@[^@[:space:]]+\.[^@[:space:]]+$'),
  who text check (who in ('patient', 'family', 'clinician', 'dictation', 'investor')),
  source text not null check (source in ('hero', 'cta')),
  created_at timestamptz not null default now()
);

create unique index waitlist_email_key on public.waitlist (lower(email));

alter table public.waitlist enable row level security;

create policy "Anyone can join the waitlist"
  on public.waitlist for insert
  to anon
  with check (true);

revoke select, update, delete on public.waitlist from anon, authenticated;
