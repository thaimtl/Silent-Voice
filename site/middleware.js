// Agents that ask for Markdown get it: the homepage as /index.md, and unknown paths as a Markdown 404.
export const config = { matcher: ['/((?!.*\\.).*)'] };

const PAGES = new Set(['/', '/about', '/about/', '/contact', '/contact/', '/privacy', '/privacy/']);

export default async function middleware(request) {
  const url = new URL(request.url);
  if (!(request.headers.get('accept') || '').includes('text/markdown')) return;
  const known = PAGES.has(url.pathname);
  if (known && url.pathname !== '/') return;
  const file = await fetch(new URL(known ? '/index.md' : '/404.md', url));
  return new Response(file.body, {
    status: known ? 200 : 404,
    headers: { 'Content-Type': 'text/markdown; charset=utf-8', Vary: 'Accept' },
  });
}
