import assert from 'node:assert/strict';
import { test } from 'node:test';
import { handle } from '../worker.mjs';
import { buildHubIndex } from '../hub-index.mjs';
import { shardOf } from '../view-card.mjs';
import { airport, airportList, index, indexWithCards, pinShard, shell } from './fixtures.mjs';

const ORIGIN = 'https://beta.archive.aero';
const FACES = '@font-face{font-family:"Barlow";font-weight:700;src:url("/next/fonts/barlow-700.0123456789ab.woff2") format("woff2")}\n';
const SNIPPET = '<script async src=https://plausible.io/js/pa-x.js></script><script>window.plausible=window.plausible||function(){}</script>';
// The z5 pin shard over Boston, where the fixture location's sheet is.
const SHARD = shardOf({ z: 5 }, -71, 42.36);
const config = { version: 1, base: '/next/', site: 'https://archive.aero', charts: 'https://data-beta.archive.aero/next/charts.0123456789ab/', airports: 'https://data-beta.archive.aero/next/airports.0123456789ab/', files: 'https://data-beta.archive.aero/', image: 'https://archive.aero/social-card.jpg', csp: "default-src 'self'", robots: 'noindex, nofollow',
  hubIndex: 'hub-index.0123456789ab.json', fontFaces: FACES, analytics: SNIPPET, pins: { base: 'next/pins.0123456789ab/', z: 5, shards: [SHARD] }, tiles: 'https://data-beta.archive.aero/t/' };
const UNFURLER = { headers: { 'user-agent': 'facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)' } };
const BROWSER = { headers: { 'user-agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15' } };
let harnesses = 0;

// base: where the shell lives; fallthrough: ORIGIN_FALLTHROUGH="1" (the apex deployment);
// held: asset paths the ASSETS binding answers besides the shell's own (everything else is its 404);
// hubs: the hub index asset (false: this build has none); vars: extra Worker vars (VIEW_CARDS);
// shard: what the data host answers for a pin shard; overrides: changes to chart-pages.json.
function harness({ withConfig = true, base = '/next/', fallthrough = false, held = null, chartIndex = index, hubs = buildHubIndex([index], { missing: { Boston: [30] } }), vars = {}, shard = () => Response.json(pinShard), overrides = {} } = {}) {
  const assetCalls = [], indexCalls = [], originCalls = [];
  // Built shard indexes are kept per isolate (view-card.mjs), so each harness names its own shard folder.
  const cfg = { ...config, base, pins: { ...config.pins, base: `next/pins.${String(++harnesses).padStart(12, '0')}/` }, ...overrides };
  const env = { ...vars, ORIGIN_FALLTHROUGH: fallthrough ? '1' : undefined, ASSETS: { async fetch(request) {
    const url = new URL(request.url); assetCalls.push(url.pathname);
    if (url.pathname === base + 'chart-pages.json') return withConfig ? Response.json(cfg) : new Response('', { status: 404 });
    if (url.pathname === base + config.hubIndex) return hubs ? Response.json(hubs) : new Response(null, { status: 404 });
    if (url.pathname === base) return new Response(shell, { headers: { 'content-type': 'text/html; charset=utf-8', etag: '"abc"', 'content-length': String(shell.length), 'x-asset': 'yes' } });
    if (url.pathname === '/404.html') return new Response('<title>Not found — beta</title>', { headers: { 'content-type': 'text/html' } });
    if (held && !held.includes(url.pathname)) return new Response(null, { status: 404 });
    return new Response('asset:' + url.pathname, { status: 200 });
  } } };
  const fetcher = async (input, init) => {
    if (input instanceof Request) { originCalls.push(input.method + ' ' + new URL(input.url).pathname); return new Response('origin:' + new URL(input.url).pathname, { status: 200, headers: { 'x-origin': 'pages' } }); }
    indexCalls.push(input);
    if (input.includes('/pins.')) return shard(input);
    if (input.includes('/airports.')) return input.endsWith('/kbos.json') ? Response.json(airport) : input.endsWith('/index.json') ? Response.json(airportList) : new Response('', { status: 404 });
    return input.endsWith('/boston.json') ? Response.json(chartIndex) : new Response('', { status: 404 });
  };
  const run = (path, init, options) => handle(new Request(ORIGIN + path, init), env, {}, { fetcher, ...options });
  return { run, assetCalls, indexCalls, originCalls, config: cfg };
}

test('renders an edition page with the chart in head, body and headers', async () => {
  const h = harness();
  const response = await h.run('/next/sectionals/chart/boston/1953-12-01');
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('content-type'), 'text/html; charset=utf-8');
  assert.equal(response.headers.get('cache-control'), 'no-cache');
  assert.equal(response.headers.get('content-security-policy'), config.csp);
  assert.equal(response.headers.get('x-robots-tag'), 'noindex, nofollow');
  assert.equal(response.headers.get('etag'), null); assert.equal(response.headers.get('content-length'), null);
  assert.equal(response.headers.get('x-asset'), 'yes', 'the shell response headers come through');
  const html = await response.text();
  assert.match(html, /<title>Boston sectional chart, December 1953 \(edition 32\) · archive.aero<\/title>/);
  assert.match(html, /<link rel="canonical" href="https:\/\/beta.archive.aero\/next\/sectionals\/chart\/boston\/1953-12-01">/);
  assert.match(html, /<h1 class="cv-title">Boston<\/h1>/);
  assert.match(html, /href="\/next\/sectionals\/chart\/boston\/1953-06-01"/);
  assert.match(html, /href="https:\/\/archive.aero\/sources"/);
  assert.match(html, /<meta property="og:image" content="https:\/\/archive.aero\/social-card.jpg">/, 'no card of its own: the site card');
  assert.match(html, /og:image:alt" content="A 1950 sectional chart of New York City/);
  assert.deepEqual(h.indexCalls, [config.charts + 'boston.json']);
  const head = await h.run('/next/sectionals/chart/boston/1953-12-01', { method: 'HEAD' });
  assert.equal(head.status, 200); assert.equal(await head.text(), '');
});

test('other spellings redirect once to the canonical address, with the query kept', async () => {
  const h = harness();
  for (const [path, target] of [
    ['/next/sectionals/chart/Boston/1953-12-01', '/next/sectionals/chart/boston/1953-12-01'],
    ['/next/sectionals/chart/boston/1953-12-01/', '/next/sectionals/chart/boston/1953-12-01'],
    ['/next/sectionals/chart/boston/1953-12-01-north?lat=42&lng=-71', '/next/sectionals/chart/boston/1953-12-01?lat=42&lng=-71'],
    ['/next/sectionals/chart/boston/1953-12-01.pmtiles', '/next/sectionals/chart/boston/1953-12-01']
  ]) {
    const response = await h.run(path);
    assert.equal(response.status, 301, path); assert.equal(response.headers.get('location'), ORIGIN + target, path);
  }
});

test('unknown locations, dates without a tiled chart and malformed addresses are 404 pages', async () => {
  const h = harness();
  for (const path of ['/next/sectionals/chart/atlantis/1953-12-01', '/next/sectionals/chart/boston/1954-06-01', '/next/sectionals/chart/boston/1999-01-01', '/next/sectionals/chart/boston/1953', '/next/sectionals/chart/boston/1953-12-01/extra', '/next/sectionals/chart/boston/1953-02-30']) {
    const response = await h.run(path);
    assert.equal(response.status, 404, path);
    assert.equal(response.headers.get('x-robots-tag'), 'noindex');
    assert.match(await response.text(), /Not found — beta/, 'the host 404 page is used');
  }
  const posted = await h.run('/next/sectionals/chart/boston/1953-12-01', { method: 'POST' });
  assert.equal(posted.status, 405);
});

test('everything outside the edition prefix, and a host without the config file, pass to the assets', async () => {
  const h = harness();
  for (const path of ['/next/app.ABC.js', '/', '/about', '/other/chart/boston/1953-12-01?x=1']) {
    const response = await h.run(path);
    assert.equal(await response.text(), 'asset:' + path.split('?')[0], path);
  }
  const bare = harness({ withConfig: false });
  const response = await bare.run('/next/sectionals/chart/boston/1953-12-01');
  assert.equal(await response.text(), 'asset:/next/sectionals/chart/boston/1953-12-01');
  assert.deepEqual(bare.indexCalls, []);
});

test('a failing chart index is a 502, never a cached page', async () => {
  const h = harness();
  const response = await handle(new Request(ORIGIN + '/next/sectionals/chart/boston/1953-12-01'), { ASSETS: { fetch: (r) => new URL(r.url).pathname === '/next/chart-pages.json' ? Response.json(config) : new Response(shell) } }, {}, { fetcher: async () => new Response('', { status: 503 }) });
  assert.equal(response.status, 502); assert.equal(response.headers.get('cache-control'), 'no-store');
});

test('a chart with a pre-rendered card of its own carries it as og:image, resolved against the data host', async () => {
  const own = { ...index, charts: index.charts.map(c => c.d === '1953-12-01' ? { ...c, og: 'sectionals/chart/boston/1953-12-01.jpg' } : c) };
  const h = harness({ chartIndex: own });
  const html = await (await h.run('/next/sectionals/chart/boston/1953-12-01')).text();
  assert.match(html, /<meta property="og:image" content="https:\/\/data-beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01.jpg">/);
  assert.match(html, /<meta name="twitter:image" content="https:\/\/data-beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01.jpg">/);
  assert.match(html, /og:image:alt" content="The Boston sectional chart of December 1953, as shown in the archive.aero chart viewer"/);
  assert.match(html, /"image":"https:\/\/data-beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01.jpg"/, 'JSON-LD names the same image');
});

test('at the apex with ORIGIN_FALLTHROUGH, a path the assets lack goes to the zone origin', async () => {
  const h = harness({ base: '/', fallthrough: true, held: ['/app.ABC.js', '/sw.js'] });
  // The shell and its files come from the assets.
  assert.equal(await (await h.run('/')).text(), shell);
  assert.equal(await (await h.run('/app.ABC.js')).text(), 'asset:/app.ABC.js');
  // Pages the Worker does not hold are the origin's: /about, /atc/, the legacy viewer and its files.
  for (const path of ['/about', '/atc/', '/classic/', '/classic/styles.css', '/assets/viewer.0123456789abcdef.js', '/robots.txt']) {
    const response = await h.run(path);
    assert.equal(response.headers.get('x-origin'), 'pages', path);
    assert.equal(await response.text(), 'origin:' + path, path);
  }
  const posted = await h.run('/contribute', { method: 'POST' });
  assert.equal(await posted.text(), 'origin:/contribute', 'a non-GET never touches the assets');
  assert.deepEqual(h.originCalls, ['GET /about', 'GET /atc/', 'GET /classic/', 'GET /classic/styles.css', 'GET /assets/viewer.0123456789abcdef.js', 'GET /robots.txt', 'POST /contribute']);
  // The edition pages themselves render at the apex: config read from /chart-pages.json, canonical at the apex.
  const page = await h.run('/sectionals/chart/boston/1953-12-01');
  assert.equal(page.status, 200);
  assert.match(await page.text(), /<link rel="canonical" href="https:\/\/beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01">/);
  assert.equal((await h.run('/sectionals/chart/Boston/1953-12-01')).headers.get('location'), ORIGIN + '/sectionals/chart/boston/1953-12-01');
  assert.equal((await h.run('/sectionals/chart/boston/1954-06-01')).status, 404, 'thin-content guard still a 404, not an origin fetch');
});

test('without ORIGIN_FALLTHROUGH a missing asset stays the assets 404', async () => {
  const h = harness({ held: ['/next/app.ABC.js'] });
  assert.equal((await h.run('/about')).status, 404);
  assert.deepEqual(h.originCalls, []);
});

test('a retired host answers everything 410 Gone, noindex, cached an hour', async () => {
  const h = harness();
  const env = { RETIRED: '1', ASSETS: { fetch: () => { throw new Error('assets must not be consulted'); } } };
  for (const path of ['/', '/next/', '/next/sectionals/chart/boston/1953-12-01', '/next/app.ABC.js', '/next/sw.js']) {
    const response = await handle(new Request(ORIGIN + path), env, {});
    assert.equal(response.status, 410, path);
    assert.equal(response.headers.get('cache-control'), 'public, max-age=3600');
    assert.equal(response.headers.get('x-robots-tag'), 'noindex');
    assert.match(await response.text(), /archive\.aero\//);
  }
  const head = await handle(new Request(ORIGIN + '/next/', { method: 'HEAD' }), env, {});
  assert.equal(head.status, 410); assert.equal(await head.text(), '');
  assert.equal((await handle(new Request(ORIGIN + '/next/', { method: 'POST' }), env, {})).status, 410);
  // Not retired: the harness still serves.
  assert.equal((await h.run('/next/sectionals/chart/boston/1953-12-01')).status, 200);
});

test('airport pages render at /<base>airports/<ident>: head, aside view, card of the newest edition; aliases 301; unknown 404', async () => {
  const h = harness();
  const response = await h.run('/next/airports/kbos');
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('content-security-policy'), config.csp);
  const html = await response.text();
  assert.match(html, /<title>Boston Logan International Airport on aeronautical charts, 1933–1970 · archive.aero<\/title>/);
  assert.match(html, /<link rel="canonical" href="https:\/\/beta.archive.aero\/next\/airports\/kbos">/);
  assert.match(html, /data-airport="kbos" data-lat="42.3643" data-lng="-71.0052" data-zoom="10" data-date="1960-01-01"/);
  assert.match(html, /href="\/next\/sectionals\/chart\/boston\/1953-12-01" data-ap-chart="boston\/1953-12-01"/);
  assert.match(html, /<meta property="og:image" content="https:\/\/data-beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01.jpg">/);
  assert.deepEqual(h.indexCalls, [config.airports + 'kbos.json']);
  for (const [path, target] of [['/next/airports/KBOS', '/next/airports/kbos'], ['/next/airports/kbos/?x=1', '/next/airports/kbos?x=1']]) {
    const r = await h.run(path); assert.equal(r.status, 301, path); assert.equal(r.headers.get('location'), ORIGIN + target, path);
  }
  for (const path of ['/next/airports/kxyz', '/next/airports/k', '/next/airports/kbos/1953']) {
    const r = await h.run(path); assert.equal(r.status, 404, path); assert.equal(r.headers.get('x-robots-tag'), 'noindex');
  }
  assert.equal((await h.run('/next/airports/kbos', { method: 'POST' })).status, 405);
});

test('without airport records in the config the address passes to the assets', async () => {
  const assetCalls = [];
  const env = { ASSETS: { async fetch(request) { const p = new URL(request.url).pathname; assetCalls.push(p); return p === '/chart-pages.json' ? Response.json({ ...config, base: '/', airports: null }) : new Response('asset:' + p); } } };
  const response = await handle(new Request(ORIGIN + '/airports/kbos'), env, {}, { fetcher: async () => { throw new Error('no record fetch'); } });
  assert.equal(await response.text(), 'asset:/airports/kbos');
  // The airports index and its slashless alias likewise: no redirect into a page this host does not have.
  for (const path of ['/airports/', '/airports']) assert.equal(await (await handle(new Request(ORIGIN + path), env, {}, { fetcher: async () => { throw new Error('no record fetch'); } })).text(), 'asset:' + path, path);
});

test('server-rendered chart and airport records use the tiles service binding', async () => {
  const calls = [];
  const env = {
    ORIGIN_FALLTHROUGH: '1',
    ASSETS: { async fetch(request) {
      const path = new URL(request.url).pathname;
      if (path === '/chart-pages.json') return Response.json({ ...config, base: '/' });
      return path === '/' ? new Response(shell) : new Response('', { status: 404 });
    } },
    DATA: { async fetch(input) {
      calls.push(input);
      return Response.json(input.endsWith('/airports.0123456789ab/index.json') ? airportList : input.includes('/airports.') ? airport : index);
    } }
  };
  const fetcher = async input => {
    assert.ok(input instanceof Request, 'record reads must not use public fetch');
    return new Response('origin');
  };
  for (const path of ['/airports/kbos', '/sectionals/chart/boston/1953-12-01', '/sectionals/chart/boston', '/airports/']) {
    assert.equal((await handle(new Request(ORIGIN + path), env, {}, { fetcher })).status, 200, path);
  }
  assert.equal(calls.length, 4);
  assert.equal(await (await handle(new Request(ORIGIN + '/about'), env, {}, { fetcher })).text(), 'origin');
});

test('a malformed chart index or airport record is a 502, not an uncaught exception', async () => {
  const env = { ASSETS: { async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === '/next/chart-pages.json') return Response.json(config);
    return new Response(shell, { headers: { 'content-type': 'text/html; charset=utf-8' } });
  } } };
  const fetcher = async () => new Response('<html>not json', { status: 200 });
  for (const path of ['/next/sectionals/chart/boston/1953-12-01', '/next/airports/kbos', '/next/sectionals/chart/boston', '/next/airports/']) {
    const response = await handle(new Request(ORIGIN + path), env, {}, { fetcher });
    assert.equal(response.status, 502, path);
    assert.equal(response.headers.get('cache-control'), 'no-store');
  }
});

// ---- Hub pages (worklist 19 F1) ----

test('the three hubs render as standalone documents under the shell CSP; HEAD is empty; POST is 405', async () => {
  const h = harness();
  for (const [path, title, source] of [
    ['/next/sectionals/', /<title>Sectional charts by location · archive.aero<\/title>/, null],
    ['/next/sectionals/chart/boston', /<title>Boston sectional charts, 1953 to 1954 · archive.aero<\/title>/, config.charts + 'boston.json'],
    ['/next/airports/', /<title>Airports on historical aeronautical charts · archive.aero<\/title>/, config.airports + 'index.json']
  ]) {
    h.indexCalls.length = 0; h.assetCalls.length = 0;
    const response = await h.run(path);
    assert.equal(response.status, 200, path);
    assert.equal(response.headers.get('content-type'), 'text/html; charset=utf-8');
    assert.equal(response.headers.get('cache-control'), 'no-cache');
    assert.equal(response.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(response.headers.get('content-security-policy'), config.csp);
    assert.equal(response.headers.get('x-robots-tag'), 'noindex, nofollow');
    const html = await response.text();
    assert.match(html, title, path);
    assert.ok(html.includes(`<link rel="canonical" href="${ORIGIN}${path}">`), path);
    assert.match(html, /<meta name="robots" content="noindex, nofollow">/);
    assert.ok(html.includes(`<style>${FACES}`), 'the build font faces'); assert.ok(html.endsWith(`${SNIPPET}</body></html>\n`), 'the analytics snippet, byte for byte');
    assert.doesNotMatch(html, /id=chartView|boot\(\)/, 'not the shell');
    assert.deepEqual(h.indexCalls, source ? [source] : [], path);
    assert.ok(!h.assetCalls.includes('/next/'), 'the shell is not fetched for a hub');
    const head = await h.run(path, { method: 'HEAD' });
    assert.equal(head.status, 200, path); assert.equal(await head.text(), ''); assert.equal(head.headers.get('content-security-policy'), config.csp);
    const posted = await h.run(path, { method: 'POST' });
    assert.equal(posted.status, 405, path); assert.equal(posted.headers.get('allow'), 'GET, HEAD');
  }
  const index_ = await (await h.run('/next/sectionals/')).text();
  assert.match(index_, /<a href="\/next\/sectionals\/chart\/boston">Boston<\/a> <span class="meta">1953 to 1954 · 3 editions<\/span>/);
  const hub = await (await h.run('/next/sectionals/chart/boston')).text();
  assert.equal((hub.match(/href="\/next\/sectionals\/chart\/boston\/\d{4}-\d{2}-\d{2}"/g) || []).length, 4, 'three tiled editions, the newest linked twice');
  assert.match(hub, /Editions we do not hold<\/h2><p>30\. Have one\? <a href="https:\/\/archive.aero\/contribute">/, 'the missing editions come from the hub index row');
  assert.match(await (await h.run('/next/airports/')).text(), /<a href="\/next\/airports\/kbos">Boston Logan International Airport<\/a>/);
});

test('each hub alias redirects once to its canonical form, with the query kept', async () => {
  const h = harness();
  for (const [path, target] of [
    ['/next/sectionals', '/next/sectionals/'],
    ['/next/sectionals?utm_source=x', '/next/sectionals/?utm_source=x'],
    ['/next/sectionals/chart', '/next/sectionals/'],
    ['/next/sectionals/chart/', '/next/sectionals/'],
    ['/next/sectionals/chart/boston/', '/next/sectionals/chart/boston'],
    ['/next/sectionals/chart/Boston?a=1&b=2', '/next/sectionals/chart/boston?a=1&b=2'],
    ['/next/airports', '/next/airports/'],
    ['/next/airports?x=1', '/next/airports/?x=1']
  ]) {
    const response = await h.run(path);
    assert.equal(response.status, 301, path); assert.equal(response.headers.get('location'), ORIGIN + target, path);
    const landed = await h.run(target);
    assert.equal(landed.status, 200, `${path} lands in one hop`);
  }
  assert.deepEqual(h.originCalls, []);
});

test('an unknown location is the 404 page; without the hub index /sectionals/ is a 404 and a location hub still stands', async () => {
  const h = harness();
  for (const path of ['/next/sectionals/chart/atlantis', '/next/sectionals/chart/index']) {
    const response = await h.run(path);
    assert.equal(response.status, 404, path); assert.equal(response.headers.get('x-robots-tag'), 'noindex');
    assert.match(await response.text(), /Not found — beta/, 'the host 404 page is used');
  }
  // A record filed under another slug, or with nothing tiled, is not this page.
  assert.equal((await harness({ chartIndex: { ...index, slug: 'boston_ma' } }).run('/next/sectionals/chart/boston')).status, 404);
  assert.equal((await harness({ chartIndex: { ...index, charts: [index.charts[2]] } }).run('/next/sectionals/chart/boston')).status, 404);
  for (const bare of [harness({ hubs: null }), harness({ overrides: { hubIndex: null } }), harness({ hubs: { v: 2, rows: [] } })]) {
    assert.equal((await bare.run('/next/sectionals/')).status, 404);
    const hub = await bare.run('/next/sectionals/chart/boston');
    assert.equal(hub.status, 200); assert.doesNotMatch(await hub.text(), /do not hold/);
    assert.equal((await bare.run('/next/airports/')).status, 200);
  }
});

test('hubs at the apex are rendered by the Worker, not passed to the origin; a host without the config passes them on', async () => {
  const h = harness({ base: '/', fallthrough: true, held: ['/app.ABC.js'] });
  for (const path of ['/sectionals/', '/sectionals/chart/boston', '/airports/']) {
    const response = await h.run(path);
    assert.equal(response.status, 200, path); assert.equal(response.headers.get('x-origin'), null);
    assert.ok((await response.text()).includes(`<link rel="canonical" href="${ORIGIN}${path}">`), path);
  }
  assert.equal((await h.run('/sectionals')).headers.get('location'), ORIGIN + '/sectionals/');
  assert.equal((await h.run('/sectionals/chart/atlantis')).status, 404, 'a 404 page, not an origin fetch');
  assert.deepEqual(h.originCalls, []);
  const bare = harness({ withConfig: false });
  for (const path of ['/next/sectionals/', '/next/sectionals', '/next/sectionals/chart/boston', '/next/airports/']) assert.equal(await (await bare.run(path)).text(), 'asset:' + path, path);
  assert.deepEqual(bare.indexCalls, []);
});

// ---- Per-view share cards (worklist 19 E2) ----

const VIEW = '/next/?date=1953-12-15&lat=42.3600&lng=-71.0000&zoom=10';
const untouched = async (response, what) => { assert.equal(response.status, 200, what); assert.equal(response.headers.get('x-shell-variant'), null, what); assert.equal(response.headers.get('etag'), '"abc"', what); assert.equal(await response.text(), shell, what); };

test('VIEW_CARDS=bots: a link-preview fetcher gets the chart under the view; a browser gets the shell byte for byte', async () => {
  const h = harness({ vars: { VIEW_CARDS: 'bots' }, chartIndex: indexWithCards });
  const response = await h.run(VIEW, UNFURLER);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('x-shell-variant'), 'view');
  assert.equal(response.headers.get('cache-control'), 'no-cache'); assert.equal(response.headers.get('content-security-policy'), config.csp);
  assert.equal(response.headers.get('etag'), null, 'the shell validator does not describe this body');
  const html = await response.text();
  // The 1953-12 edition is a two-sheet pair: one page, one card.
  assert.match(html, /<title>Boston sectional chart, December 1953 \(edition 32\) · archive.aero<\/title>/);
  assert.match(html, /<meta property="og:image" content="https:\/\/data-beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01.jpg">/);
  assert.match(html, /<meta name="twitter:image" content="https:\/\/data-beta.archive.aero\/sectionals\/chart\/boston\/1953-12-01.jpg">/);
  assert.match(html, /og:image:alt" content="The Boston sectional chart of December 1953, as shown in the archive.aero chart viewer"/);
  assert.ok(html.includes(`<link rel="canonical" href="${ORIGIN}/next/">`), 'canonical is the viewer itself: no view is indexed');
  assert.ok(html.includes(`<meta property="og:url" content="${(ORIGIN + VIEW).replaceAll('&', '&amp;')}">`), 'og:url is the shared view');
  assert.doesNotMatch(html, /ld\+json/); assert.equal((html.match(/<title>/g) || []).length, 1);
  assert.ok(html.endsWith(shell.slice(shell.indexOf('</head>'))), 'the body is the shell: the panel stays empty and hidden');
  assert.deepEqual(h.indexCalls, [`${config.files}${h.config.pins.base}${SHARD}.json`, config.charts + 'boston.json']);
  // The built shard is kept: a second view in it costs the chart index alone.
  h.indexCalls.length = 0;
  const single = await (await h.run('/next/?date=1953-07-04&lat=43&lng=-70&pin=43.0000,-70.0000&utm_source=x', UNFURLER)).text();
  assert.match(single, /<title>Boston sectional chart, June 1953 \(edition 31\) · archive.aero<\/title>/);
  assert.ok(single.includes(`<meta property="og:url" content="${ORIGIN}/next/?date=1953-07-04&amp;lat=43&amp;lng=-70&amp;pin=43.0000,-70.0000">`), 'known parameters only, in mint order');
  assert.deepEqual(h.indexCalls, [config.charts + 'boston.json']);
  const compared = await (await h.run(VIEW + '&vs=1954-12-25', UNFURLER)).text();
  assert.match(compared, /<title>Boston sectional chart, December 1953 \(edition 32\), compared with December 1954 · archive.aero<\/title>/);
  assert.ok(compared.includes('&amp;zoom=10&amp;vs=1954-12-25">'));
  const head = await h.run(VIEW, { ...UNFURLER, method: 'HEAD' });
  assert.equal(head.headers.get('x-shell-variant'), 'view'); assert.equal(await head.text(), '');
  for (const agent of ['Twitterbot/1.0', 'Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)', 'Mozilla/5.0 (compatible; Discordbot/2.0; +https://discordapp.com)', 'LinkedInBot/1.0', 'WhatsApp/2.23.20.0', 'TelegramBot (like TwitterBot)', 'Iframely/1.3.1'])
    assert.equal((await h.run(VIEW, { headers: { 'user-agent': agent } })).headers.get('x-shell-variant'), 'view', agent);
  // Browsers and search crawlers: the asset, untouched, with no lookup.
  h.indexCalls.length = 0;
  await untouched(await h.run(VIEW, BROWSER), 'a browser');
  await untouched(await h.run(VIEW, { headers: { 'user-agent': 'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)' } }), 'a search crawler');
  await untouched(await h.run(VIEW), 'no user agent');
  assert.deepEqual(h.indexCalls, []);
});

test('every miss serves the unmodified shell: no chart, no card, a failing or slow shard, a missing parameter, POST', async () => {
  const on = { vars: { VIEW_CARDS: 'bots' }, chartIndex: indexWithCards };
  const h = harness(on);
  for (const [path, what] of [
    ['/next/?date=1990-01-01&lat=42.36&lng=-71', 'no chart in effect on that date'],
    ['/next/?date=1954-06-15&lat=42.36&lng=-71', 'the chart in effect is not tiled'],
    ['/next/?date=1953-12-15&lat=30&lng=-71', 'a point in the shard but outside every sheet'],
    ['/next/?date=1953-12-15&lat=10&lng=20', 'a point in no listed shard'],
    ['/next/?date=1953-12-15&lat=42.36', 'no lng'],
    ['/next/?lat=42.36&lng=-71', 'no date'],
    ['/next/?date=1953-02-30&lat=42.36&lng=-71', 'not a date'],
    ['/next/?date=1953-12-15&lat=north&lng=-71', 'not a number'],
    ['/next/?date=1953-12-15&lat=95&lng=-71', 'no such latitude'],
    ['/next/', 'no parameters']
  ]) await untouched(await h.run(path, UNFURLER), what);
  // The chart is found but has no card of its own: the site card is better than a chart title on it.
  await untouched(await harness({ ...on, chartIndex: index }).run(VIEW, UNFURLER), 'no card image');
  await untouched(await harness({ ...on, shard: () => new Response('', { status: 500 }) }).run(VIEW, UNFURLER), 'a shard 500');
  await untouched(await harness({ ...on, shard: () => new Response('<html>', { status: 200 }) }).run(VIEW, UNFURLER), 'a shard that is not JSON');
  await untouched(await harness({ ...on, shard: () => { throw new Error('network'); } }).run(VIEW, UNFURLER), 'a shard fetch that throws');
  await untouched(await harness({ ...on, shard: () => new Promise(resolve => setTimeout(() => resolve(Response.json(pinShard)), 120)) }).run(VIEW, UNFURLER, { viewTimeout: 15 }), 'a slow shard');
  await untouched(await harness({ ...on, overrides: { pins: null } }).run(VIEW, UNFURLER), 'a build without pins');
  await untouched(await harness({ ...on, withConfig: false }).run(VIEW, UNFURLER), 'a host without the config');
  const posted = await h.run(VIEW, { ...UNFURLER, method: 'POST' });
  assert.equal(posted.headers.get('x-shell-variant'), null);
});

test('VIEW_CARDS off (the default) never looks anything up; "all" serves every visitor', async () => {
  for (const vars of [{}, { VIEW_CARDS: 'off' }, { VIEW_CARDS: 'yes' }]) {
    const h = harness({ vars, chartIndex: indexWithCards });
    await untouched(await h.run(VIEW, UNFURLER), JSON.stringify(vars));
    assert.deepEqual(h.indexCalls, []); assert.deepEqual(h.assetCalls, ['/next/'], 'not even the config is read');
  }
  const all = harness({ vars: { VIEW_CARDS: 'all' }, chartIndex: indexWithCards });
  for (const init of [BROWSER, UNFURLER, undefined]) assert.equal((await all.run(VIEW, init)).headers.get('x-shell-variant'), 'view');
  // At the apex, with the origin behind: the card on /, and other pages with the same parameters left alone.
  const apex = harness({ base: '/', fallthrough: true, held: [], vars: { VIEW_CARDS: 'all' }, chartIndex: indexWithCards });
  const card = await apex.run(VIEW.replace('/next/', '/'));
  assert.equal(card.headers.get('x-shell-variant'), 'view'); assert.match(await card.text(), /<link rel="canonical" href="https:\/\/beta.archive.aero\/">/);
  assert.equal(await (await apex.run('/about?date=1953-12-15&lat=42.36&lng=-71')).text(), 'origin:/about');
});
