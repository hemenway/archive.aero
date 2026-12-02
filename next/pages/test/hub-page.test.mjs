import assert from 'node:assert/strict';
import { test } from 'node:test';
import { hubRoute, renderAirportsIndex, renderLocationHub, renderSectionalsIndex } from '../hub-page.mjs';
import { buildHubIndex, hubEditions, readHubIndex } from '../hub-index.mjs';
import { airportList, index } from './fixtures.mjs';

const opts = { base: '/', origin: 'https://archive.aero', site: 'https://archive.aero', image: 'https://archive.aero/social-card.jpg' };
const links = html => [...html.matchAll(/<a [^>]*href="([^"]+)"/g)].map(m => m[1]);
const ld = html => JSON.parse(/<script type="application\/ld\+json">([^]*?)<\/script>/.exec(html)[1]);
const chart = (d, ed, tiled = true) => ({ d, e: '', ed, f: '', ...(tiled ? { pm: `sectionals/chart/x/${d}.aaaaaaaaaaaa` } : {}) });
const records = [
  index,
  { slug: 'boston_ma', names: ['Boston, MA'], type: 'sectional', charts: [chart('1933-03-01', '1'), chart('1949-10-01', '30'), chart('1952-06-01', '31', false)] },
  { slug: 'albany_ny', names: ['Albany, NY'], type: 'sectional', charts: [chart('1941-01-01', '4')] },
  { slug: 'boston_tac', names: ['Boston TAC'], type: 'tac', charts: [chart('1980-01-01', '5')] },
  { slug: 'cd_12', names: ['CD-12 <WAC>'], type: 'wac', charts: [chart('1975-01-01', '9')] }
];
const groups = [
  { ref: 'sectional/boston', name: 'Boston', modern: ['Boston'], old: ['Boston, MA'] },
  { ref: null, name: 'No extent', modern: ['Albany, NY'], old: [] },
  { ref: '__unmatched__', name: 'Unmatched', modern: [], old: ['Boston TAC'] }
];

test('hubRoute: the three shapes and their aliases; nothing else is a hub', () => {
  assert.deepEqual(hubRoute('/sectionals/'), { base: '/', kind: 'sectionals' });
  assert.deepEqual(hubRoute('/next/sectionals/'), { base: '/next/', kind: 'sectionals' });
  for (const path of ['/sectionals', '/sectionals/chart', '/sectionals/chart/']) assert.deepEqual(hubRoute(path), { base: '/', kind: 'sectionals', redirect: 'sectionals/' }, path);
  assert.deepEqual(hubRoute('/sectionals/chart/boston_ma'), { base: '/', kind: 'location', slug: 'boston_ma' });
  for (const path of ['/sectionals/chart/Boston_MA', '/sectionals/chart/boston_ma/', '/sectionals/chart/BOSTON_MA//']) assert.deepEqual(hubRoute(path), { base: '/', kind: 'location', slug: 'boston_ma', redirect: 'sectionals/chart/boston_ma' }, path);
  assert.deepEqual(hubRoute('/airports/'), { base: '/', kind: 'airports' });
  assert.deepEqual(hubRoute('/next/airports'), { base: '/next/', kind: 'airports', redirect: 'airports/' });
  // A slug may be spelled like a hub's own segment; the first segment decides.
  assert.deepEqual(hubRoute('/sectionals/chart/airports'), { base: '/', kind: 'location', slug: 'airports' });
  for (const path of ['/', '/about', '/atc/', '/atc/sectionals.htm', '/app.ABC.js', '/chart-pages.json', '/sitemap-sectionals.xml', '/sectionals-old/', '/sectionals/chart/boston/1953-12-01', '/sectionals/chart/boston/1953-12-01/', '/sectionals/chart/bos-ton', '/sectionals/other', '/airports/kbos', '/airports/kbos/', '/airports//', '/Sectionals/'])
    assert.equal(hubRoute(path), null, path);
});

test('buildHubIndex: one row per slug, counted by start date, with the chart area and missing editions', () => {
  // 33 and 31 are in the Boston record (33 untiled, still held) and 725 is a catalog number: not missing editions.
  // 34 would follow ed. 33, but the record holds a later edition without a number, which may be it: not listed either.
  const built = buildHubIndex(records, { groups, missing: { Boston: [34, 33, 31, 725, 0, 30, 29], 'Boston, MA': [], 'Albany, NY': [2, 3, 'x'] } });
  assert.equal(built.v, 1);
  assert.deepEqual(built.rows.map(r => r.slug), ['albany_ny', 'boston', 'boston_ma', 'boston_tac', 'cd_12'], 'sorted by slug');
  const row = slug => built.rows.find(r => r.slug === slug);
  assert.deepEqual(row('boston'), { slug: 'boston', name: 'Boston', type: 'sectional', first: '1953-06-01', last: '1954-12-01', tiled: 3, total: 4, group: 'Boston', missing: [29, 30] });
  assert.deepEqual(row('boston_ma'), { slug: 'boston_ma', name: 'Boston, MA', type: 'sectional', first: '1933-03-01', last: '1952-06-01', tiled: 2, total: 3, group: 'Boston' });
  assert.equal(row('albany_ny').group, undefined, 'a group with no extent is not a chart area'); assert.deepEqual(row('albany_ny').missing, [2, 3]);
  assert.equal(row('boston_tac').group, undefined, 'nor is the catch-all');
  const plain = buildHubIndex(records);
  assert.ok(plain.rows.every(r => !('group' in r) && !('missing' in r)));
  // Two records that differ only in end date share one edition page: one edition, and tiled if either is.
  const twice = { slug: 'x', names: ['X'], type: 'sectional', charts: [{ d: '1950-01-01', e: '1950-06-01' }, { d: '1950-01-01', e: '1951-01-01', pm: 'p' }, chart('1960-01-01', '2')] };
  assert.deepEqual(hubEditions(twice.charts).map(c => [c.d, !!c.pm]), [['1950-01-01', true], ['1960-01-01', true]]);
  assert.deepEqual(buildHubIndex([twice]).rows[0], { slug: 'x', name: 'X', type: 'sectional', first: '1950-01-01', last: '1960-01-01', tiled: 2, total: 2 });
  assert.throws(() => buildHubIndex([index, index]), /listed twice/);
  assert.throws(() => buildHubIndex([{ slug: 'Bad Slug', names: ['x'], charts: [chart('1950-01-01', '1')] }]), /not a chart index record/);
  assert.throws(() => buildHubIndex([{ slug: 'empty', names: ['x'], charts: [] }]), /not a chart index record/);
  assert.deepEqual(readHubIndex(JSON.parse(JSON.stringify(built))), built);
  assert.equal(readHubIndex({ v: 2, rows: built.rows }), null); assert.equal(readHubIndex({ v: 1, rows: [] }), null); assert.equal(readHubIndex(null), null);
});

test('/sectionals/: the range starts with the sectional series; older strip charts are named, and no agency is claimed', () => {
  const year = new Date().getFullYear(), row = (slug, name, first, last) => ({ slug, name, type: 'sectional', first, last, tiled: 2, held: 2 });
  const html = renderSectionalsIndex({ v: 1, rows: [row('key_west', 'Key West', '1928-04-01', '1935-06-15'), row('chicago_il', 'Chicago, IL', '1930-12-01', '1970-05-28'), row('chicago', 'Chicago', '2003-01-01', `${year}-03-01`)] }, opts);
  assert.match(html, /<p class="lede">3 chart locations and 6 editions, 1930 to today\. The Key West strip charts go back to 1928\. Each location/);
  assert.match(html, /<meta name="description" content="Every chart location in the archive\.aero collection of historical sectional charts: 3 locations and 6 georeferenced editions, 1930 to today, /);
  // A collection that stops in an earlier year says the year; one with nothing before 1930 says nothing about strips.
  const older = renderSectionalsIndex({ v: 1, rows: [row('chicago_il', 'Chicago, IL', '1930-12-01', '1970-05-28')] }, opts);
  assert.match(older, /<p class="lede">1 chart location and 2 editions, 1930 to 1970\. Each location/);
  for (const page of [html, older]) assert.doesNotMatch(/<meta name="description" content="([^"]*)"/.exec(page)[1], /FAA/);
});

test('/sectionals/: every location linked once, by chart area, then TACs and WACs; counts in the text', () => {
  const html = renderSectionalsIndex(buildHubIndex(records, { groups }), opts);
  assert.match(html, /^<!doctype html><html lang="en"><head><meta charset="utf-8">/);
  assert.match(html, /<title>Sectional charts by location · archive.aero<\/title>/);
  assert.match(html, /<link rel="canonical" href="https:\/\/archive.aero\/sectionals\/">/);
  assert.match(html, /<meta property="og:url" content="https:\/\/archive.aero\/sectionals\/">/);
  assert.match(html, /<meta property="og:image" content="https:\/\/archive.aero\/social-card.jpg">/);
  assert.match(html, /<meta name="robots" content="max-image-preview:large">/);
  assert.match(html, /<h1>Sectional charts by location<\/h1><p class="lede">5 chart locations and 8 editions, 1933 to 1980\./);
  const hubs = links(html).filter(h => h.startsWith('/sectionals/chart/'));
  assert.deepEqual([...hubs].sort(), ['/sectionals/chart/albany_ny', '/sectionals/chart/boston', '/sectionals/chart/boston_ma', '/sectionals/chart/boston_tac', '/sectionals/chart/cd_12']);
  // The area: the series that runs latest first, then the older one, under one heading.
  assert.match(html, /<h2>Sectional charts, by chart area<\/h2><div class="cols"><div><h3>Boston<\/h3><ul><li><a href="\/sectionals\/chart\/boston">Boston<\/a> <span class="meta">1953 to 1954 · 3 editions<\/span><\/li><li><a href="\/sectionals\/chart\/boston_ma">Boston, MA<\/a> <span class="meta">1933 to 1952 · 2 editions<\/span><\/li><\/ul><\/div><\/div>/);
  assert.match(html, /<h2>Other sectional charts<\/h2><ul class="cols"><li><a href="\/sectionals\/chart\/albany_ny">Albany, NY<\/a> <span class="meta">1941 · 1 edition<\/span>/);
  assert.match(html, /<h2>Terminal area charts<\/h2><ul class="cols"><li><a href="\/sectionals\/chart\/boston_tac">Boston TAC<\/a>/);
  assert.match(html, /<h2>World aeronautical charts<\/h2><ul class="cols"><li><a href="\/sectionals\/chart\/cd_12">CD-12 &lt;WAC&gt;<\/a>/, 'names are escaped');
  // Site links: the viewer, the static pages, the airports index.
  for (const href of ['/', 'https://archive.aero/about', 'https://archive.aero/contribute', 'https://archive.aero/sources', 'https://archive.aero/atc/', '/airports/']) assert.ok(links(html).includes(href), href);
  const data = ld(html);
  assert.equal(data['@type'], 'CollectionPage'); assert.equal(data.url, 'https://archive.aero/sectionals/');
  assert.deepEqual(data.breadcrumb.itemListElement.map(i => [i.position, i.name, i.item]), [[1, 'archive.aero', 'https://archive.aero/'], [2, 'Sectional charts', 'https://archive.aero/sectionals/']]);
  // Without chart areas: one alphabetical list per type.
  const plain = renderSectionalsIndex(buildHubIndex(records), opts);
  assert.match(plain, /<h2>Sectional charts<\/h2><ul class="cols"><li><a href="\/sectionals\/chart\/albany_ny">Albany, NY<\/a>.*?<a href="\/sectionals\/chart\/boston">Boston<\/a>.*?<a href="\/sectionals\/chart\/boston_ma">Boston, MA<\/a>/);
  assert.doesNotMatch(plain, /by chart area/);
  assert.equal(renderSectionalsIndex(null, opts), null); assert.equal(renderSectionalsIndex({ v: 1, rows: [] }, opts), null);
});

test('a preview host: base and links origin in every address, noindex, no airports link; fonts and analytics verbatim', () => {
  const faces = '@font-face{font-family:"Barlow";src:url("/next/fonts/barlow-700.abc.woff2") format("woff2")}\n', snippet = '<script async src=https://plausible.io/js/x.js></script><script>window.plausible=1</script>';
  const html = renderSectionalsIndex(buildHubIndex(records), { base: '/next/', origin: 'https://beta.archive.aero', site: 'https://archive.aero', robots: 'noindex, nofollow', fontFaces: faces, analytics: snippet, airports: false });
  assert.match(html, /<link rel="canonical" href="https:\/\/beta.archive.aero\/next\/sectionals\/">/);
  assert.match(html, /<meta name="robots" content="noindex, nofollow">/);
  assert.ok(links(html).includes('/next/sectionals/chart/boston')); assert.ok(links(html).includes('/next/')); assert.ok(links(html).includes('https://archive.aero/about'));
  assert.ok(!links(html).includes('/next/airports/'), 'no airport pages on this host');
  assert.ok(html.includes(`<style>${faces}`), 'the build font faces lead the stylesheet');
  assert.ok(html.endsWith(`</main>${snippet}</body></html>\n`), 'the analytics snippet is emitted byte for byte (CSP hashes)');
  assert.doesNotMatch(html, /og:image/, 'no card without an image');
  assert.doesNotMatch(renderSectionalsIndex(buildHubIndex(records), opts), /<script(?! type="application\/ld\+json")/, 'no script at all without the snippet');
});

test('/sectionals/chart/<slug>: heading, counts, editions by decade linked to their pages, missing editions, the way up', () => {
  const row = buildHubIndex([index], { missing: { Boston: [22, 23, 24, 26, 40] } }).rows[0];
  const html = renderLocationHub(index, { ...opts, row });
  assert.match(html, /<title>Boston sectional charts, 1953 to 1954 · archive.aero<\/title>/);
  assert.match(html, /<link rel="canonical" href="https:\/\/archive.aero\/sectionals\/chart\/boston">/);
  assert.match(html, /<h1>Boston sectional charts, 1953 to 1954<\/h1><p class="lede">3 editions of the Boston sectional chart are on the map, June 1953 to December 1954\. 1 more is held but not yet tiled\.<\/p>/);
  assert.match(html, /<p><a href="\/sectionals\/chart\/boston\/1954-12-01">Open the newest edition, December 1954<\/a><\/p>/);
  assert.match(html, /<section><h2>1950s<\/h2><ul class="eds"><li><a href="\/sectionals\/chart\/boston\/1953-06-01">Jun 1953 · ed\. 31<\/a><\/li><li><a href="\/sectionals\/chart\/boston\/1953-12-01">Dec 1953 · ed\. 32<\/a><\/li><li class="meta">Jun 1954 · ed\. 33 · not yet tiled<\/li><li><a href="\/sectionals\/chart\/boston\/1954-12-01">Dec 1954<\/a><\/li><\/ul><\/section>/);
  const editions = new Set(links(html).filter(h => /^\/sectionals\/chart\/boston\/\d/.test(h)));
  assert.deepEqual([...editions].sort(), ['/sectionals/chart/boston/1953-06-01', '/sectionals/chart/boston/1953-12-01', '/sectionals/chart/boston/1954-12-01'], 'tiled editions only');
  assert.match(html, /<h2>Editions we do not hold<\/h2><p>22–24, 26\. Have one\? <a href="https:\/\/archive.aero\/contribute">Contribute<\/a>\.<\/p>/);
  assert.match(html, /<nav class="crumbs" aria-label="Breadcrumb"><a href="\/">archive.aero<\/a> \/ <a href="\/sectionals\/">Sectional charts<\/a> \/ <span aria-current="page">Boston<\/span><\/nav>/);
  const data = ld(html);
  assert.equal(data['@type'], 'CollectionPage');
  assert.deepEqual(data.breadcrumb.itemListElement.map(i => i.item), ['https://archive.aero/', 'https://archive.aero/sectionals/', 'https://archive.aero/sectionals/chart/boston']);
  // A hole with an edition of unknown number dated inside it is not claimed as missing.
  const gap = { slug: 'gap', names: ['Gap'], charts: [{ d: '1933-05-01', ed: '1', pm: 'x' }, { d: '1940-01-01', ed: '5560', pm: 'x' }, { d: '1952-09-01', ed: '32', pm: 'x' }, { d: '1953-03-01', ed: '33', pm: 'x' }, { d: '1954-03-01', ed: '35', pm: 'x' }] };
  assert.deepEqual(buildHubIndex([gap], { missing: { Gap: [2, 3, 20, 34] } }).rows[0].missing, [34]);
  // Without a hub index row the page stands, minus the missing-editions block.
  assert.doesNotMatch(renderLocationHub(index, opts), /do not hold/);
  // Decades in order; a type other than sectional names itself; one edition reads as one.
  const long = renderLocationHub({ slug: 'boston_tac', names: ['Boston <TAC>'], type: 'tac', charts: [chart('1989-12-01', '1'), chart('1990-06-01', '2'), chart('1971-01-01', 'Unknown')] }, opts);
  assert.match(long, /<h1>Boston &lt;TAC&gt; terminal area charts, 1971 to 1990<\/h1>/);
  assert.deepEqual([...long.matchAll(/<h2>(\d{4})s<\/h2>/g)].map(m => m[1]), ['1970', '1980', '1990']);
  const one = renderLocationHub({ slug: 'albany_ny', names: ['Albany, NY'], type: 'sectional', charts: [chart('1941-01-01', '4')] }, opts);
  assert.match(one, /<h1>Albany, NY sectional charts, 1941<\/h1><p class="lede">1 edition of the Albany, NY sectional chart is on the map, January 1941\.<\/p>/);
  // Nothing tiled is not a page (the thin-content guard the edition pages keep); nor is a record that is not one.
  assert.equal(renderLocationHub({ ...index, charts: [index.charts[2]] }, opts), null);
  assert.equal(renderLocationHub({ names: ['x'], charts: [] }, opts), null); assert.equal(renderLocationHub(null, opts), null);
});

test('/airports/: by state, linked to the airport pages, worded "covered by"', () => {
  const html = renderAirportsIndex(airportList, opts);
  assert.match(html, /<title>Airports on historical aeronautical charts · archive.aero<\/title>/);
  assert.match(html, /<link rel="canonical" href="https:\/\/archive.aero\/airports\/">/);
  assert.match(html, /<h1>Airports<\/h1><p class="lede">3 airports, by state\./);
  assert.deepEqual([...html.matchAll(/<h3>([^<]+)<\/h3>/g)].map(m => m[1]), ['Georgia', 'Massachusetts']);
  assert.match(html, /<h3>Massachusetts<\/h3><ul><li><a href="\/airports\/kbos">Boston Logan International Airport<\/a><br><span class="meta">KBOS \/ BOS · Boston · covered by 5 chart editions, 1933 to 1970<\/span><\/li><li><a href="\/airports\/kbed">Laurence G Hanscom Field<\/a><br><span class="meta">KBED · Bedford · covered by 1 chart edition, 1953<\/span><\/li>/);
  assert.doesNotMatch(html, /charted on/);
  assert.deepEqual(links(html).filter(h => /^\/airports\/[a-z0-9]+$/.test(h)).sort(), ['/airports/katl', '/airports/kbed', '/airports/kbos']);
  assert.deepEqual(ld(html).breadcrumb.itemListElement.map(i => i.item), ['https://archive.aero/', 'https://archive.aero/airports/']);
  assert.equal(renderAirportsIndex([], opts), null); assert.equal(renderAirportsIndex({ katl: {} }, opts), null);
  assert.deepEqual(links(renderAirportsIndex([{ ident: 'KBAD', name: 'Bad' }, { ident: 'kok', name: 'A & B', region: 'CA-ON' }], opts)).filter(h => h.startsWith('/airports/k')), ['/airports/kok'], 'an entry without a page address is left out');
});
