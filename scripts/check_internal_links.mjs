#!/usr/bin/env node
// Offline link check for the hub pages (worklist 19 F1): renders /sectionals/, every /sectionals/chart/<slug> and
// /airports/ in-process, with the code the site Worker runs, and fails unless the pages they link are exactly the
// pages the sitemaps list. No network. Run it before every release, on the data the release will serve:
//
//   node scripts/check_internal_links.mjs --charts ~/archive-next-build/prod/next/charts.<hash> \
//     --airports ~/archive-next-build/prod/next/airports.<hash> --hub-index <the file given to build.mjs --hub-index> \
//     --sitemap ~/archive-next-build/prod/next/sitemap-sectionals.xml --sitemap ~/archive-next-build/prod/next/sitemap-airports.xml
//
// What it proves: every edition and airport page in a sitemap is one crawlable link away from a hub, every hub is
// linked from its index, and no hub links a page the sitemaps do not know (a 404, or a page left out of them).
// --hub-index is the file the build publishes; without it the index is built from --charts, which checks the code
// but not the file. --airports may be left out for a host with no airport pages.
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { buildHubIndex, readHubIndex } from '../next/pages/hub-index.mjs';
import { hubRoute, renderAirportsIndex, renderLocationHub, renderSectionalsIndex } from '../next/pages/hub-page.mjs';
import { canonicalChartPath } from '../next/pages/chart-page.mjs';
import { canonicalAirportPath } from '../next/pages/airport-page.mjs';

const args = process.argv.slice(2);
const value = flag => { const i = args.indexOf(flag); if (i < 0) return null; if (!args[i + 1] || args[i + 1].startsWith('--')) throw new Error(`${flag} needs a value`); return args[i + 1]; };
const home = p => p.startsWith('~/') ? path.join(process.env.HOME || '', p.slice(2)) : p;
const chartsDir = value('--charts'), airportsDir = value('--airports'), hubIndexFile = value('--hub-index');
const sitemaps = args.flatMap((a, i) => a === '--sitemap' ? [args[i + 1]] : []);
const origin = value('--origin') || 'https://archive.aero';
if (!chartsDir || !sitemaps.length) { console.error('usage: check_internal_links.mjs --charts DIR [--airports DIR] [--hub-index FILE] --sitemap FILE [--sitemap FILE ...] [--origin https://archive.aero]'); process.exit(2); }

const problems = [], problem = (what, list) => { if (list.length) problems.push(`${what} (${list.length}): ${list.slice(0, 8).join(', ')}${list.length > 8 ? ', …' : ''}`); };
const json = async file => JSON.parse(await readFile(file, 'utf8'));
const records = new Map();
for (const name of (await readdir(home(chartsDir))).filter(n => n.endsWith('.json') && n !== 'index.json').sort()) { const record = await json(path.join(home(chartsDir), name)); records.set(record.slug, record); }
const index = hubIndexFile ? readHubIndex(await json(home(hubIndexFile))) : buildHubIndex([...records.values()]);
if (!index) throw new Error(`${hubIndexFile} is not a hub index`);

// Every page as the Worker would serve it at the apex, keyed by its path.
const opts = { base: '/', origin, site: origin, airports: !!airportsDir }, pages = new Map();
pages.set('/sectionals/', renderSectionalsIndex(index, opts));
for (const [slug, record] of records) pages.set(`/sectionals/chart/${slug}`, renderLocationHub(record, { ...opts, row: index.rows.find(r => r.slug === slug) || null }));
if (airportsDir) pages.set('/airports/', renderAirportsIndex(await json(path.join(home(airportsDir), 'index.json')), opts));
problem('hubs that did not render', [...pages].filter(([, html]) => !html).map(([p]) => p));

// Links out of the hubs: edition pages, airport pages, other hubs. Site pages (/about ...) are absolute and not ours to check.
const editions = new Set(), airports = new Set(), hubLinks = new Set(), odd = new Set();
for (const [from, html] of pages) for (const m of (html || '').matchAll(/<a\s[^>]*?href="([^"]*)"/g)) {
  const href = m[1].replaceAll('&amp;', '&');
  if (!href.startsWith('/') || href === '/') continue;
  const rest = href.slice(1), hub = hubRoute(href);
  if (hub) { if (hub.redirect) odd.add(`${from} -> ${href} (an alias)`); else hubLinks.add(href); }
  else if (canonicalChartPath(rest) && !canonicalChartPath(rest).redirect) editions.add(origin + href);
  else if (canonicalAirportPath(rest) && !canonicalAirportPath(rest).redirect) airports.add(origin + href);
  else odd.add(`${from} -> ${href}`);
}
problem('hub links that are not a canonical page address', [...odd]);
problem('hubs no hub links to', [...pages.keys()].filter(p => p !== '/sectionals/' && !hubLinks.has(p)));
problem('hub links to a hub that does not exist', [...hubLinks].filter(p => !pages.has(p)));
problem('hub index rows without a chart index record', index.rows.filter(r => !records.has(r.slug)).map(r => r.slug));
problem('chart index records missing from the hub index', [...records.keys()].filter(slug => !index.rows.some(r => r.slug === slug)));

// The sitemaps. A hub's own address may be listed (worklist 19 F8); it then has to be one of the hubs rendered here.
const listed = { editions: new Set(), airports: new Set() }, strays = [];
for (const file of sitemaps) for (const m of (await readFile(home(file), 'utf8')).matchAll(/<loc>([^<]+)<\/loc>/g)) {
  const loc = m[1].replaceAll('&amp;', '&');
  if (!loc.startsWith(origin + '/')) { strays.push(loc); continue; }
  const pathname = loc.slice(origin.length), rest = pathname.slice(1);
  if (pages.has(pathname)) continue;
  if (canonicalChartPath(rest) && !canonicalChartPath(rest).redirect) listed.editions.add(loc);
  else if (canonicalAirportPath(rest) && !canonicalAirportPath(rest).redirect) listed.airports.add(loc);
  else strays.push(loc);
}
problem(`sitemap URLs that are neither a hub nor a canonical page address under ${origin}`, strays);
const compare = (what, linked, inSitemap) => {
  const unlinked = [...inSitemap].filter(u => !linked.has(u)), unlisted = [...linked].filter(u => !inSitemap.has(u));
  problem(`${what} in a sitemap that no hub links`, unlinked); problem(`${what} a hub links that no sitemap lists`, unlisted);
  const covered = inSitemap.size - unlinked.length;
  console.log(`${what}: ${linked.size} linked from hubs, ${inSitemap.size} in the sitemaps, ${inSitemap.size ? (100 * covered / inSitemap.size).toFixed(covered === inSitemap.size ? 0 : 2) : '0'}% of the sitemap linked`);
};
console.log(`Hubs rendered: ${pages.size} (1 index, ${records.size} locations${airportsDir ? ', the airports index' : ''}); hub index from ${hubIndexFile ? hubIndexFile : '--charts (built in-process)'}`);
compare('edition pages', editions, listed.editions);
if (airportsDir || listed.airports.size) compare('airport pages', airports, listed.airports);
if (problems.length) { console.error(`\nFAILED\n- ${problems.join('\n- ')}`); process.exit(1); }
console.log('OK: the hubs link exactly the pages the sitemaps list.');
