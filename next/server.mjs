import http from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { hubRoute, renderAirportsIndex, renderLocationHub, renderSectionalsIndex } from './pages/hub-page.mjs';
import { buildHubIndex } from './pages/hub-index.mjs';
import { chartIndex, airportIndex } from './app/stubs/manifest.js';
const root = path.resolve(fileURLToPath(new URL('./dist/', import.meta.url)));
// The hub pages (/next/sectionals/, /next/sectionals/chart/<slug>, /next/airports/), rendered the way
// next/pages/worker.mjs renders them deployed, from the stub fixtures: a breadcrumb in the panel has somewhere to land.
// The fonts, the analytics snippet and the CSP come from the build's chart-pages.json, as they do for the Worker.
async function hub(url) {
  const route = hubRoute(url.pathname);
  if (!route || route.base !== '/next/') return null;
  if (route.redirect) return { status: 301, headers: { Location: `/next/${route.redirect}${url.search}` }, body: '' };
  const config = JSON.parse(await readFile(path.join(root, 'chart-pages.json'), 'utf8').catch(() => '{}'));
  const opts = { base: '/next/', origin: url.origin, site: config.site || url.origin, image: config.image || null, fontFaces: config.fontFaces || '', analytics: config.analytics || '' };
  const html = route.kind === 'sectionals' ? renderSectionalsIndex(buildHubIndex(Object.values(chartIndex)), opts)
    : route.kind === 'airports' ? renderAirportsIndex(Object.values(airportIndex), opts)
    : chartIndex[route.slug] ? renderLocationHub(chartIndex[route.slug], opts) : null;
  if (!html) return { status: 404, headers: { 'Content-Type': 'text/plain' }, body: 'Not found' };
  return { status: 200, headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-cache', ...(config.csp ? { 'Content-Security-Policy': config.csp } : {}) }, body: html };
}
http.createServer(async (request, response) => {
  const url = new URL(request.url, 'http://127.0.0.1:4183');
  // An edition address is the shell page; deployed, next/pages/worker.mjs renders it for the chart first.
  const pathname = /^\/next\/(?:sectionals\/chart\/[a-z0-9_]+\/\d{4}-\d{2}-\d{2}|airports\/[a-z0-9]{3,4})$/.test(url.pathname) ? '/next/index.html' : url.pathname;
  const relative = decodeURIComponent(pathname).replace(/^\/next\//, '/').replace(/^\//, '') || 'index.html';
  const filename = path.resolve(root, relative);
  if (url.searchParams.has('__testOffline')) { response.writeHead(503); response.end('Injected navigation failure'); return; }
  // A per-view share card (worker.mjs, VIEW_CARDS): the shell under another head, marked x-shell-variant.
  if (url.searchParams.has('__testVariant') && url.pathname === '/next/') { const page = (await readFile(path.join(root, 'index.html'), 'utf8')).replace(/<title>[^<]*<\/title>/, '<title>Variant head</title>'); response.writeHead(200, { 'Content-Type': 'text/html', 'Cache-Control': 'no-cache', 'X-Shell-Variant': 'view' }); response.end(page); return; }
  const hubPage = await hub(url);
  if (hubPage) { response.writeHead(hubPage.status, hubPage.headers); response.end(hubPage.body); return; }
  if (filename !== root && !filename.startsWith(root + path.sep)) { response.writeHead(403); response.end(); return; }
  if (url.pathname.includes('/t/')) { response.writeHead(200, { 'Content-Type': 'image/png', 'Cache-Control': 'public, max-age=31536000, immutable' }); response.end(Buffer.from('stub worker synthesizes pixels')); return; }
  try { const data = await readFile(filename); response.writeHead(200, { 'Content-Type': ({ '.html': 'text/html', '.js': 'application/javascript', '.json': 'application/json', '.css': 'text/css', '.map': 'application/json', '.woff2': 'font/woff2' })[path.extname(filename)] || 'application/octet-stream', 'Cache-Control': 'no-cache' }); response.end(data); }
  catch { response.writeHead(404); response.end('Not found'); }
}).listen(4183, '127.0.0.1', () => console.log('Stub shell: http://127.0.0.1:4183/next/'));
