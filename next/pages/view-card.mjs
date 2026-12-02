// Per-view share cards (worklist 19 E2): a viewer link (/?date=&lat=&lng=…)
// pasted into a chat unfurls with the card of the chart under its centre on
// that date, instead of the one site card every link used to show.
//
// The Worker (worker.mjs) asks this module which chart a shared view is
// looking at; the answer is the same model an edition page is rendered from
// (chart-page.mjs describe), so the card and title are that chart's own.
// Nothing here may fail the home page: every miss is null, and the Worker
// then serves the shell untouched.
import { buildPinIndex, queryPins } from '../dataplane/pins.js';
import { describe, monthYear, slugFromArtifact, validDate } from './chart-page.mjs';

const BASE = /^\/(?:[\w-]+\/)*$/;
const NUMBER = /^-?\d{1,3}(?:\.\d{1,8})?$/, ZOOM = /^\d{1,2}(?:\.\d{1,4})?$/, PIN = /^-?\d{1,3}(?:\.\d{1,8})?,-?\d{1,3}(?:\.\d{1,8})?$/;

// A shared view: the shell's own address with a date and a centre. {base, date, lat, lng, vs, shared} or null.
// `shared` is the address again, rebuilt from the known parameters in the order the viewer mints them
// (date, lat, lng, zoom, pin, then vs): what og:url names, so a platform that re-scrapes og:url gets this card back.
// Every value kept has passed a strict pattern, so it goes back into the address as it came.
export function viewRoute(url) {
  if (!BASE.test(url.pathname)) return null;
  const q = url.searchParams, date = q.get('date'), lat = q.get('lat'), lng = q.get('lng');
  if (!date || !validDate(date) || !NUMBER.test(lat || '') || !NUMBER.test(lng || '')) return null;
  if (Math.abs(+lat) > 90 || Math.abs(+lng) > 360) return null;
  const zoom = q.get('zoom'), pin = q.get('pin'), other = q.get('vs');
  const vs = other && other !== date && validDate(other) ? other : null;
  const shared = `${url.origin}${url.pathname}?date=${date}&lat=${lat}&lng=${lng}${ZOOM.test(zoom || '') ? `&zoom=${zoom}` : ''}${PIN.test(pin || '') ? `&pin=${pin}` : ''}${vs ? `&vs=${vs}` : ''}`;
  return { base: url.pathname, date, lat: +lat, lng: +lng, vs, shared };
}

// The pin shard holding a point: the arithmetic of DataCore.queryPin (next/dataplane/core.js), repeated here
// because that code is in the data-plane worker bundle, which counts as critical JS and is not to be reshaped
// for the Worker's sake. test/view-card.test.mjs holds the two together over random points.
export function shardOf(pins, lng, lat) {
  const n = 2 ** pins.z, lon = ((lng + 180) % 360 + 360) % 360 - 180, clat = Math.max(-85.05112878, Math.min(85.05112878, lat));
  const x = Math.min(n - 1, Math.floor((lon + 180) / 360 * n)), rad = clat * Math.PI / 180;
  const y = Math.max(0, Math.min(n - 1, Math.floor((1 - Math.asinh(Math.tan(rad)) / Math.PI) / 2 * n)));
  return y * n + x;
}

// Built shard indexes, newest last. One shard is about 80 KB compressed and 430 KB parsed (shard 391), so an
// isolate keeps a handful; shard files are content-addressed (the hash is in pins.base), so an entry never goes stale.
const SHARDS_KEPT = 6, shards = new Map();
const CACHED = { cf: { cacheEverything: true, cacheTtl: 86400 } };

async function shardIndex(url, dataFetch) {
  const held = shards.get(url);
  if (held) { shards.delete(url); shards.set(url, held); return held; }
  const response = await dataFetch(url, CACHED);
  if (!response.ok) return null;
  const index = buildPinIndex(await response.json());
  shards.set(url, index);
  if (shards.size > SHARDS_KEPT) shards.delete(shards.keys().next().value);
  return index;
}

// The chart a shared view looks at, as describe()'s model, or null: no pins in the config, a point outside every
// sheet, a date with no chart there, a chart not yet tiled. The first result is the one the viewer's pin card
// names first; it counts only when the point is inside its sheet.
export async function resolveView(config, route, dataFetch) {
  const pins = config?.pins;
  if (!pins || !config.files || !config.charts || !Number.isInteger(pins.z) || !Array.isArray(pins.shards) || typeof pins.base !== 'string') return null;
  const i = shardOf(pins, route.lng, route.lat);
  if (!pins.shards.includes(i)) return null;
  const index = await shardIndex(new URL(`${pins.base}${i}.json`, config.files).href, dataFetch);
  if (!index) return null;
  const hit = queryPins(index, route.lat, route.lng, route.date)[0];
  if (!hit?.contains || !hit.chart.pm) return null;
  // A half-sheet pair lists two artifacts under one edition page.
  const artifact = slugFromArtifact(Array.isArray(hit.chart.pm) ? hit.chart.pm[0] : hit.chart.pm);
  if (!artifact) return null;
  const response = await dataFetch(`${config.charts}${artifact.slug}.json`, CACHED);
  if (!response.ok) return null;
  return describe(await response.json(), hit.chart.d);
}

// The model a view card is rendered from: the chart's own, with the second date of a comparison in the title.
export const viewModel = (model, route) => route.vs ? { ...model, title: `${model.title}, compared with ${monthYear(route.vs)}` } : model;

// Link-preview fetchers, for VIEW_CARDS="bots". facebookexternalhit is also what iMessage previews send.
// Search crawlers are left out on purpose: the canonical is the viewer's own address, so a different head gains nothing.
export const UNFURLERS = /facebookexternalhit|Twitterbot|Slackbot|Discordbot|LinkedInBot|WhatsApp|TelegramBot|redditbot|Mastodon|Iframely/i;
