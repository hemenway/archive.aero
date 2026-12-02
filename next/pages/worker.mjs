// Edition pages for the next shell: a Cloudflare Worker in front of the shell's
// static assets that answers /<base>sectionals/chart/<slug>/<date> with the
// shell page rendered for that one chart (next/pages/chart-page.mjs). Every
// other path is left to the asset handler. All paths run through this Worker
// so a retired preview cannot serve static assets around the 410 response.
//
// At the apex (next/site/wrangler.jsonc, route archive.aero/*) the Worker runs
// first for every request, and a path the assets do not hold - /about, /atc/,
// the older static files - goes on to the zone origin (GitHub
// Pages) with a plain fetch, so the static pages keep their home. That is
// ORIGIN_FALLTHROUGH="1"; without it a missing asset is the assets' own 404.
//
// The Worker configures itself from <base>chart-pages.json, written by
// next/build.mjs beside the page it describes: where the chart index lives,
// the page's CSP, the site origin for links, and the robots policy of a
// preview host. A base with no such file is not an edition-page host.
//
// The same file names what the hub pages need (next/pages/hub-page.mjs:
// /sectionals/, /sectionals/chart/<slug>, /airports/): the hub index asset,
// the font faces and the analytics snippet. And the pin shards, for the
// per-view share cards (next/pages/view-card.mjs; VIEW_CARDS, off by default).
import { CARD_ALT, CHART_PREFIX, canonicalChartPath, chartCardAlt, describe, headTags, renderChartHtml, renderHead } from './chart-page.mjs';
import { AIRPORT_PREFIX, airportCardAlt, canonicalAirportPath, describeAirport, renderAirportHtml } from './airport-page.mjs';
import { hubRoute, renderAirportsIndex, renderLocationHub, renderSectionalsIndex } from './hub-page.mjs';
import { readHubIndex } from './hub-index.mjs';
import { UNFURLERS, resolveView, viewModel, viewRoute } from './view-card.mjs';

const CONFIG_TTL = 60_000;
// Per asset binding (one per isolate), so a test harness or a redeploy never sees another binding's config.
const configsByAssets = new WeakMap();

async function loadConfig(env, origin, base) {
  let configs = configsByAssets.get(env.ASSETS);
  if (!configs) configsByAssets.set(env.ASSETS, configs = new Map());
  const key = origin + base, hit = configs.get(key);
  // Any well-formed base reaches here (/a1/airports/x, /a2/airports/x ...): keep the map bounded.
  if (!hit && configs.size >= 16) configs.clear();
  if (hit && Date.now() - hit.at < CONFIG_TTL) return hit.config;
  let config = null;
  try {
    const response = await env.ASSETS.fetch(new Request(`${origin}${base}chart-pages.json`));
    if (response.ok) config = await response.json();
  } catch { config = null; }
  if (config && (config.version !== 1 || config.base !== base || typeof config.charts !== 'string')) config = null;
  configs.set(key, { config, at: Date.now() });
  return config;
}

const NOT_FOUND = {
  chart: ['Chart not found', 'No chart of that location starts on that date.'],
  airport: ['Airport not found', 'There is no airport page at this address.'],
  hub: ['Page not found', 'There is no chart list at this address.'],
};

async function notFound(env, origin, kind = 'chart') {
  const [title, message] = NOT_FOUND[kind];
  let body = `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="robots" content="noindex"><title>${title}</title><h1>${title}</h1><p>${message}</p><p><a href="/">Open the chart viewer</a></p>`;
  try {
    const page = await env.ASSETS.fetch(new Request(`${origin}/404.html`));
    if (page.ok) body = await page.text();
  } catch { /* the inline page stands in */ }
  return new Response(body, { status: 404, headers: { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'public, max-age=60', 'x-robots-tag': 'noindex' } });
}

// The assets, then the zone origin for what they do not hold (a 404 with
// ORIGIN_FALLTHROUGH). An assets 404 is a bare response, so nothing of it is
// kept; an origin that is itself down answers for itself.
async function assetsOrOrigin(request, env, fetcher) {
  const fallthrough = env.ORIGIN_FALLTHROUGH === '1';
  if (fallthrough && request.method !== 'GET' && request.method !== 'HEAD') return fetcher(request);
  const response = await env.ASSETS.fetch(request);
  if (fallthrough && response.status === 404) return fetcher(request);
  return response;
}

// A retired host (RETIRED="1": beta.archive.aero after the apex switch) answers
// everything with 410 Gone and a line pointing at archive.aero. The shell's
// service worker unregisters itself on a 410 (next/sw.js), so returning
// visitors are not pinned to the cached preview. Cached an hour at the edge.
export function retired(request) {
  if (request.method !== 'GET' && request.method !== 'HEAD') return new Response('Gone', { status: 410, headers: { 'cache-control': 'public, max-age=3600' } });
  const body = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><title>archive.aero preview retired</title>'
    + '<style>html,body{height:100%;margin:0;background:#0a0e12;color:#e8edf2;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:36rem;margin:0 auto;padding:4rem 1rem}a{color:#8ab4ff}</style>'
    + '<main><h1>This preview has been retired</h1><p>The viewer it previewed is live at <a href="https://archive.aero/">archive.aero</a>. Links into the preview have no equivalent here.</p></main>';
  return new Response(request.method === 'HEAD' ? null : body, { status: 410, headers: { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'public, max-age=3600', 'x-robots-tag': 'noindex' } });
}

// Airport pages (/<base>airports/<ident>), configured by the same file: `airports` is the
// record base (null = no airport pages on this host). Same shape as the edition pages.
async function airportPage(request, env, url, base, config, fetcher) {
  if (request.method !== 'GET' && request.method !== 'HEAD') return new Response('Method not allowed', { status: 405, headers: { allow: 'GET, HEAD' } });
  const route = canonicalAirportPath(url.pathname.slice(base.length));
  if (!route) return notFound(env, url.origin, 'airport');
  if (route.redirect) return Response.redirect(`${url.origin}${base}${route.redirect}${url.search}`, 301);
  const record = await fetcher(`${config.airports}${route.ident}.json`, { cf: { cacheEverything: true, cacheTtl: 86400 } });
  if (record.status === 404) return notFound(env, url.origin, 'airport');
  const data = record.ok ? await record.json().catch(() => null) : null;
  if (!data) return new Response('Airport index unavailable', { status: 502, headers: { 'cache-control': 'no-store' } });
  const model = describeAirport(data);
  if (!model) return notFound(env, url.origin, 'airport');
  const shell = await env.ASSETS.fetch(new Request(`${url.origin}${base}`));
  if (!shell.ok) return new Response('Chart viewer unavailable', { status: 502, headers: { 'cache-control': 'no-store' } });
  const canonical = `${url.origin}${base}${AIRPORT_PREFIX}${route.ident}`;
  const own = !!(model.card && config.files);
  const image = own ? new URL(model.card.og, config.files).href : (config.image || null);
  const html = renderAirportHtml(await shell.text(), model, { base, site: config.site || url.origin, canonical, image, imageAlt: own ? airportCardAlt(model) : CARD_ALT, robots: config.robots || null });
  return pageResponse(request, shell, html, config);
}

function pageResponse(request, shell, html, config, extra = {}) {
  const headers = new Headers(shell.headers);
  for (const name of ['content-length', 'etag', 'last-modified', 'content-encoding']) headers.delete(name);
  headers.set('content-type', 'text/html; charset=utf-8');
  headers.set('cache-control', 'no-cache');
  headers.set('x-content-type-options', 'nosniff');
  if (config.csp) headers.set('content-security-policy', config.csp);
  if (config.robots) headers.set('x-robots-tag', config.robots);
  for (const [name, value] of Object.entries(extra)) headers.set(name, value);
  return new Response(request.method === 'HEAD' ? null : html, { status: 200, headers });
}

const RECORD = { cf: { cacheEverything: true, cacheTtl: 86400 } };
const unavailable = what => new Response(`${what} unavailable`, { status: 502, headers: { 'cache-control': 'no-store' } });

// The hub index: a hashed asset of this build, named by the config. Null when the build has none or it is not one.
async function hubIndex(env, origin, base, config) {
  if (typeof config.hubIndex !== 'string' || !config.hubIndex) return null;
  try {
    const response = await env.ASSETS.fetch(new Request(`${origin}${base}${config.hubIndex}`));
    return response.ok ? readHubIndex(await response.json()) : null;
  } catch { return null; }
}

// Hub pages: standalone documents (no shell fetch), under the shell's CSP. A host without the config file is not
// a hub host, and the address passes to the assets as it did before the hubs existed.
async function hubPage(request, env, url, route, fetcher) {
  const config = await loadConfig(env, url.origin, route.base);
  const hasAirports = !!(config && typeof config.airports === 'string' && config.airports);
  if (!config || (route.kind === 'airports' && !hasAirports)) return assetsOrOrigin(request, env, fetcher);
  if (request.method !== 'GET' && request.method !== 'HEAD') return new Response('Method not allowed', { status: 405, headers: { allow: 'GET, HEAD' } });
  // Aliases are permanent 301s to the one canonical form (URI-POLICY rules 2, 3, 5, 6).
  if (route.redirect) return Response.redirect(`${url.origin}${route.base}${route.redirect}${url.search}`, 301);
  const dataFetch = env.DATA ? (input, init) => env.DATA.fetch(input, init) : fetcher;
  const opts = { base: route.base, origin: url.origin, site: config.site || url.origin, image: config.image || null, robots: config.robots || null, fontFaces: config.fontFaces || '', analytics: config.analytics || '', airports: hasAirports };
  let html = null;
  if (route.kind === 'sectionals') html = renderSectionalsIndex(await hubIndex(env, url.origin, route.base, config), opts);
  else {
    const source = route.kind === 'airports' ? `${config.airports}index.json` : `${config.charts}${route.slug}.json`;
    const response = await dataFetch(source, RECORD);
    if (response.status === 404) return notFound(env, url.origin, 'hub');
    const data = response.ok ? await response.json().catch(() => null) : null;
    if (!data) return unavailable(route.kind === 'airports' ? 'Airport index' : 'Chart index');
    if (route.kind === 'airports') html = renderAirportsIndex(data, opts);
    // The hub index only adds the missing-edition line; the hub stands without it.
    else if (data.slug === route.slug) html = renderLocationHub(data, { ...opts, row: (await hubIndex(env, url.origin, route.base, config))?.rows.find(r => r.slug === route.slug) || null });
  }
  if (!html) return notFound(env, url.origin, 'hub');
  const headers = { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-cache', 'x-content-type-options': 'nosniff' };
  if (config.csp) headers['content-security-policy'] = config.csp;
  if (config.robots) headers['x-robots-tag'] = config.robots;
  return new Response(request.method === 'HEAD' ? null : html, { status: 200, headers });
}

// Per-view share cards. VIEW_CARDS: "off" (default; today's behaviour), "bots" (link-preview fetchers only) or
// "all". A shared view gets the shell with the head of the chart under its centre; null means "serve the shell
// as it is", and that is the answer to every miss, slow lookup and error: this sits on the home page's path.
const viewCardsFor = (env, request) => (request.method === 'GET' || request.method === 'HEAD')
  && (env.VIEW_CARDS === 'all' || (env.VIEW_CARDS === 'bots' && UNFURLERS.test(request.headers.get('user-agent') || '')));

async function viewCard(request, env, url, route, fetcher, timeout) {
  let timer;
  try {
    const config = await loadConfig(env, url.origin, route.base);
    if (!config?.pins || !config.files) return null;
    const dataFetch = env.DATA ? (input, init) => env.DATA.fetch(input, init) : fetcher;
    // A cold shard is a fetch and a 430 KB parse; the page does not wait on it.
    const model = await Promise.race([resolveView(config, route, dataFetch), new Promise(resolve => { timer = setTimeout(resolve, timeout, null); })]);
    if (!model?.tiled || !model.og) return null;
    const shell = await env.ASSETS.fetch(new Request(`${url.origin}${route.base}`));
    if (!shell.ok) return null;
    // Canonical stays the viewer's own address, so no view is indexed; og:url is the shared view, because
    // Facebook and LinkedIn re-scrape whatever og:url names and would otherwise come back with the site card.
    const head = headTags(viewModel(model, route), { canonical: `${url.origin}${route.base}`, ogUrl: route.shared, site: config.site || url.origin, image: new URL(model.og, config.files).href, imageAlt: chartCardAlt(model), robots: config.robots || null, jsonLd: false });
    return pageResponse(request, shell, renderHead(await shell.text(), head), config, { 'x-shell-variant': 'view' });
  } catch { return null; }
  finally { clearTimeout(timer); }
}

export async function handle(request, env, ctx, { fetcher = fetch, viewTimeout = 300 } = {}) {
  if (env.RETIRED === '1') return retired(request);
  const url = new URL(request.url);
  const hub = hubRoute(url.pathname);
  if (hub) return hubPage(request, env, url, hub, fetcher);
  if (viewCardsFor(env, request)) {
    const view = viewRoute(url), card = view && await viewCard(request, env, url, view, fetcher, viewTimeout);
    if (card) return card;
  }
  let at = url.pathname.indexOf(CHART_PREFIX), airport = false;
  if (at < 0) { at = url.pathname.indexOf(AIRPORT_PREFIX); airport = at >= 0; }
  const base = at < 0 ? null : url.pathname.slice(0, at);
  if (base === null || !/^\/(?:[\w-]+\/)*$/.test(base)) return assetsOrOrigin(request, env, fetcher);
  const config = await loadConfig(env, url.origin, base);
  if (!config) return assetsOrOrigin(request, env, fetcher);
  // Same-zone fetches can bypass the tiles Worker's route and hit its R2
  // origin instead. The service binding preserves bucket routing for SSR.
  const dataFetch = env.DATA ? (input, init) => env.DATA.fetch(input, init) : fetcher;
  if (airport) return typeof config.airports === 'string' && config.airports ? airportPage(request, env, url, base, config, dataFetch) : assetsOrOrigin(request, env, fetcher);
  if (request.method !== 'GET' && request.method !== 'HEAD') return new Response('Method not allowed', { status: 405, headers: { allow: 'GET, HEAD' } });
  const route = canonicalChartPath(url.pathname.slice(at));
  if (!route) return notFound(env, url.origin);
  // Aliases are permanent 301s to the one canonical form (URI-POLICY rules 1, 5, 6).
  if (route.redirect) return Response.redirect(`${url.origin}${base}${route.redirect}${url.search}`, 301);
  const indexResponse = await dataFetch(`${config.charts}${route.slug}.json`, { cf: { cacheEverything: true, cacheTtl: 86400 } });
  if (indexResponse.status === 404) return notFound(env, url.origin);
  const index = indexResponse.ok ? await indexResponse.json().catch(() => null) : null;
  if (!index) return new Response('Chart index unavailable', { status: 502, headers: { 'cache-control': 'no-store' } });
  const model = describe(index, route.date);
  // Thin-content guard (09 B5): a date with no tiled chart is not a page.
  if (!model?.tiled) return notFound(env, url.origin);
  const shell = await env.ASSETS.fetch(new Request(`${url.origin}${base}`));
  if (!shell.ok) return new Response('Chart viewer unavailable', { status: 502, headers: { 'cache-control': 'no-store' } });
  const canonical = `${url.origin}${base}${CHART_PREFIX}${route.slug}/${route.date}`;
  // The chart's own pre-rendered card when the index names one (09 B3); the site card stands in otherwise.
  const own = !!(model.og && config.files);
  const image = own ? new URL(model.og, config.files).href : (config.image || null);
  const html = renderChartHtml(await shell.text(), model, { base, site: config.site || url.origin, canonical, image, imageAlt: own ? chartCardAlt(model) : CARD_ALT, robots: config.robots || null });
  return pageResponse(request, shell, html, config);
}

export default { fetch: (request, env, ctx) => handle(request, env, ctx) };
