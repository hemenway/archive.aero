import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createDataPlane } from '../../dataplane/index.js';
import { UNFURLERS, resolveView, shardOf, viewModel, viewRoute } from '../view-card.mjs';
import { index, indexWithCards, pinShard } from './fixtures.mjs';

test('shardOf names the shard the data plane requests, over 1,000 points and the edges', async () => {
  // Every z5 shard is listed, so queryPin fetches for any point; the recording fetcher says which.
  const pins = { z: 5, margin: 2, base: 'next/pins.0123456789ab/', shards: Array.from({ length: 1024 }, (_, i) => i) };
  const manifest = { version: 1, tileBase: 'http://fixture/t/', fileBase: 'http://fixture/', eras: [{ k: '1950-01-01_to_1960-01-01', h: '0123456789ab', z: [4, 8], b: null, c: null }], basemap: null, airspace: null, airfields: null, pins, coverage: { segments: [] } };
  const requested = new Set();
  const dp = await createDataPlane({ worker: false, manifestUrl: 'http://fixture/manifest', fetch: async url => {
    if (String(url).endsWith('manifest')) return Response.json(manifest);
    const m = /\/next\/pins\.0123456789ab\/(\d+)\.json$/.exec(String(url)); assert.ok(m, `unexpected request ${url}`);
    requested.add(+m[1]); return Response.json({ locations: {}, rings: {} });
  } });
  // mulberry32: the same points on every run.
  let seed = 0x19530601;
  const random = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const points = [[-180, 0], [180, 0], [179.9999, 85.2], [-179.9999, -85.2], [0, 90], [0, -90], [540, 45], [-540, -45], [-96.797, 32.7767], [0, 0], [-0, 85.05112878], [11.25, 0], [-11.25, 11.178401873711785]];
  for (let i = 0; i < 1000; i++) points.push([random() * 720 - 360, random() * 180 - 90]);
  for (const [lng, lat] of points) {
    const before = requested.size, expected = shardOf(pins, lng, lat);
    assert.ok(Number.isInteger(expected) && expected >= 0 && expected < 1024, `${lng},${lat} -> ${expected}`);
    await dp.queryPin(lng, lat, '1951-01-01');
    // The data plane keeps a loaded shard, so a repeat makes no request; either way the shard asked for is ours.
    assert.ok(requested.has(expected), `${lng},${lat}: shardOf says ${expected}`);
    assert.ok(requested.size - before <= 1 && (requested.size === before || [...requested].at(-1) === expected), `${lng},${lat}: the data plane asked for another shard`);
  }
  assert.ok(requested.size > 300, 'the points spread over the grid');
  dp.destroy();
});

test('viewRoute: a date and a centre on the shell address; the shared address rebuilt in mint order', () => {
  const route = s => viewRoute(new URL(s, 'https://archive.aero'));
  assert.deepEqual(route('/?date=1950-01-01&lat=32.8998&lng=-97.0403&zoom=10'), { base: '/', date: '1950-01-01', lat: 32.8998, lng: -97.0403, vs: null, shared: 'https://archive.aero/?date=1950-01-01&lat=32.8998&lng=-97.0403&zoom=10' });
  // Any order in, mint order out; unknown and malformed parameters are dropped from the shared address.
  assert.equal(route('/next/?utm_source=x&vs=1960-05-05&pin=32.9000,-97.0000&zoom=9.5&lng=-97&lat=32&date=1950-01-01&af=tx.meacham').shared, 'https://archive.aero/next/?date=1950-01-01&lat=32&lng=-97&zoom=9.5&pin=32.9000,-97.0000&vs=1960-05-05');
  assert.equal(route('/?date=1950-01-01&lat=32&lng=-97&zoom=ten&pin=here&vs=soon').shared, 'https://archive.aero/?date=1950-01-01&lat=32&lng=-97');
  assert.equal(route('/?date=1950-01-01&lat=32&lng=-97&vs=1950-01-01').vs, null, 'a comparison with the same date is no comparison');
  assert.equal(route('/?date=1950-01-01&lat=32&lng=-97&vs=1950-02-30').vs, null);
  for (const address of ['/', '/?date=1950-01-01', '/?date=1950-01-01&lat=32', '/?lat=32&lng=-97', '/?date=1950-13-01&lat=32&lng=-97', '/?date=1950-01-01&lat=1e2&lng=-97', '/?date=1950-01-01&lat=32&lng=', '/?date=1950-01-01&lat=91&lng=-97', '/?date=1950-01-01&lat=32&lng=-97"><script>',
    '/about?date=1950-01-01&lat=32&lng=-97', '/sectionals/chart/boston/1953-12-01?lat=32&lng=-97&date=1950-01-01', '/app.ABC.js?date=1950-01-01&lat=32&lng=-97'])
    assert.equal(route(address), null, address);
});

test('resolveView: the chart under the point on the date, as the edition page model; null for every miss', async () => {
  const config = { files: 'https://data.example/', charts: 'https://data.example/next/charts.x/', pins: { base: 'next/pins.resolve1/', z: 5, shards: [shardOf({ z: 5 }, -71, 42.36)] } };
  const calls = [];
  const dataFetch = async (input, init) => { calls.push(input); assert.deepEqual(init, { cf: { cacheEverything: true, cacheTtl: 86400 } }); return input.includes('/pins.') ? Response.json(pinShard) : input.endsWith('/boston.json') ? Response.json(indexWithCards) : new Response('', { status: 404 }); };
  const at = (date, lat = 42.36, lng = -71) => ({ base: '/', date, lat, lng, vs: null });
  const model = await resolveView(config, at('1953-12-15'), dataFetch);
  assert.equal(model.slug, 'boston'); assert.equal(model.chart.d, '1953-12-01'); assert.equal(model.halves, true); assert.equal(model.og, 'sectionals/chart/boston/1953-12-01.jpg');
  assert.deepEqual(calls, [`https://data.example/next/pins.resolve1/${config.pins.shards[0]}.json`, 'https://data.example/next/charts.x/boston.json']);
  assert.equal((await resolveView(config, at('1953-06-01'), dataFetch)).chart.d, '1953-06-01', 'a start date is inside its own edition');
  assert.equal((await resolveView(config, at('1953-07-01', 42.36, -71 + 360), dataFetch)).chart.d, '1953-06-01', 'longitude wraps');
  assert.equal(calls.filter(u => u.includes('/pins.')).length, 1, 'the shard is built once');
  assert.equal(await resolveView(config, at('1954-06-15'), dataFetch), null, 'untiled');
  assert.equal(await resolveView(config, at('1990-01-01'), dataFetch), null, 'no chart in effect');
  assert.equal(await resolveView(config, at('1953-12-15', 39.5, -71), dataFetch), null, 'outside the sheet');
  assert.equal(await resolveView(config, at('1953-12-15', 10, 20), dataFetch), null, 'no shard there');
  for (const broken of [null, {}, { ...config, pins: null }, { ...config, files: null }, { ...config, charts: null }, { ...config, pins: { base: 'x/', z: 5 } }])
    assert.equal(await resolveView(broken, at('1953-12-15'), async () => { throw new Error('no fetch without a usable config'); }), null);
  // A failing shard or chart index is a miss, and a failed shard is not remembered.
  let fail = true;
  const flaky = { ...config, pins: { ...config.pins, base: 'next/pins.resolve2/' } };
  const flakyFetch = async input => input.includes('/pins.') ? (fail ? new Response('', { status: 503 }) : Response.json(pinShard)) : new Response('', { status: 500 });
  assert.equal(await resolveView(flaky, at('1953-12-15'), flakyFetch), null);
  fail = false;
  assert.equal(await resolveView(flaky, at('1953-12-15'), flakyFetch), null, 'the chart index is down');
  assert.equal((await resolveView(flaky, at('1953-12-15'), dataFetch)).slug, 'boston', 'and the shard built on the retry serves the next view');
  // Only the last six built shards are kept.
  let shardFetches = 0;
  const counting = async input => { if (input.includes('/pins.')) { shardFetches++; return Response.json(pinShard); } return Response.json(index); };
  const numbered = n => ({ ...config, pins: { ...config.pins, base: `next/pins.lru${n}/` } });
  for (let n = 0; n < 7; n++) await resolveView(numbered(n), at('1953-12-15'), counting);
  await resolveView(numbered(6), at('1953-12-15'), counting); assert.equal(shardFetches, 7, 'the newest is held');
  await resolveView(numbered(0), at('1953-12-15'), counting); assert.equal(shardFetches, 8, 'the oldest was dropped');
});

test('the comparison title and the unfurler list', () => {
  const model = { title: 'Boston sectional chart, December 1953 (edition 32)', slug: 'boston' };
  assert.equal(viewModel(model, { vs: null }), model);
  assert.deepEqual(viewModel(model, { vs: '1970-03-05' }), { ...model, title: 'Boston sectional chart, December 1953 (edition 32), compared with March 1970' });
  for (const agent of ['facebookexternalhit/1.1', 'facebookexternalhit/1.1 Facebot Twitterbot/1.0', 'Twitterbot/1.0', 'Slackbot-LinkExpanding 1.0', 'Mozilla/5.0 (compatible; Discordbot/2.0)', 'LinkedInBot/1.0 (compatible; Mozilla/5.0)', 'WhatsApp/2.23', 'TelegramBot (like TwitterBot)', 'Mozilla/5.0 (compatible; redditbot/1.0)', 'http.rb/5.1.1 (Mastodon/4.2.1; +https://mastodon.social/)', 'Iframely/1.3.1 (+https://iframely.com/docs/about)'])
    assert.ok(UNFURLERS.test(agent), agent);
  for (const agent of ['', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15', 'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)', 'Mozilla/5.0 (compatible; bingbot/2.0)', 'curl/8.7.1'])
    assert.ok(!UNFURLERS.test(agent), agent);
});
