-- Agents can join the waitlist through the site's WebMCP tool; tag those sign-ups separately.
alter table public.waitlist drop constraint waitlist_source_check;
alter table public.waitlist add constraint waitlist_source_check check (source in ('hero', 'cta', 'agent'));
