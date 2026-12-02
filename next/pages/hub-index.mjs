// The hub index: one row per location slug, the list /sectionals/ is rendered
// from (next/pages/hub-page.mjs) and the per-slug extras the location hubs add.
// It ships as a static asset of the site build (next/build.mjs --hub-index),
// not as a data release: no R2 write, no manifest change, same origin, and the
// file is locked to the code that reads it. scripts/next_hub_index.mjs writes
// it from a chart index folder; the stub build makes it in-process.
//
// Pure: chart index records in, plain data out.
//   records: [{ slug, names: [..], type, charts: [{ d, pm, .. }] }]   (the C5a chart index, one per slug)
//   groups:  [{ name, modern: [location name..], old: [..], ref? }]  (timeline_data.json's chart areas)
//   missing: { <location name>: [edition number..] }                 (each location's missing_eds)
//   -> { v: 1, rows: [{ slug, name, type, first, last, tiled, total, group?, missing? }] }
//      missing: the edition numbers (chart-page.mjs's rule) a name's sequence skips and no record of the slug holds

import { EDITION_LIMIT, editionNumber } from './chart-page.mjs';

const SLUG = /^[a-z0-9_]+$/;
// A group keyed on no extent (ref null) or on the builder's catch-all is not a chart area.
const realGroup = g => g && typeof g.name === 'string' && g.name && !('ref' in g && (g.ref === null || g.ref === '__unmatched__'));

// One entry per start date, in date order. The chart index holds one record per (d, e), and two records that
// differ only in end date share one edition-page address, so counts and links go by start date; a tiled record
// stands for its date ahead of an untiled one. This is why `tiled` adds up to the sitemap's URL count.
export function hubEditions(charts) {
  const by = new Map();
  for (const c of charts) { const held = by.get(c.d); if (!held || (!held.pm && c.pm)) by.set(c.d, c); }
  return [...by.values()].sort((a, b) => a.d < b.d ? -1 : a.d > b.d ? 1 : 0);
}

export function buildHubIndex(records, { groups = null, missing = null } = {}) {
  const groupOf = new Map();
  for (const g of Array.isArray(groups) ? groups.filter(realGroup) : [])
    for (const name of [...(g.modern || []), ...(g.old || [])]) if (!groupOf.has(name)) groupOf.set(name, g.name);
  const seen = new Set(), rows = [];
  for (const record of records) {
    if (!record || !SLUG.test(record.slug || '') || !record.names?.length || !Array.isArray(record.charts) || !record.charts.length) throw new Error(`Hub index: not a chart index record (${record?.slug ?? 'no slug'})`);
    if (seen.has(record.slug)) throw new Error(`Hub index: slug ${record.slug} listed twice`);
    seen.add(record.slug);
    const editions = hubEditions(record.charts);
    const row = { slug: record.slug, name: record.names[0], type: record.type || 'sectional', first: editions[0].d, last: editions[editions.length - 1].d, tiled: editions.filter(c => c.pm).length, total: editions.length };
    // A slug can stand for several catalog locations (`names`): the first that sits in a chart area names it.
    const group = record.names.map(name => groupOf.get(name)).find(Boolean);
    if (group) row.group = group;
    if (missing) {
      // The timeline's list is the holes between consecutive edition numbers of one name; a slug can hold the
      // number under another name, and a catalog number (725) is not an edition. Say only what is true of this page.
      // An edition held without its number (the old rows carry a catalog number instead) may be any of the
      // numbers its dates fall between, so a hole with one inside it is not listed at all.
      const numbered = record.charts.map(c => [editionNumber(c.ed), c.d]).filter(([n]) => n), held = new Set(numbered.map(([n]) => n));
      const unnumbered = record.charts.filter(c => !editionNumber(c.ed)).map(c => c.d);
      const unknownBetween = n => {
        const below = numbered.filter(([m]) => m < n).sort((a, b) => b[0] - a[0])[0], above = numbered.filter(([m]) => m > n).sort((a, b) => a[0] - b[0])[0];
        // Past either end of the numbered run, "between" is everything on that side of it.
        if (!below || !above) return unnumbered.some(d => below ? d > below[1] : above ? d < above[1] : true);
        const [from, to] = below[1] < above[1] ? [below[1], above[1]] : [above[1], below[1]];
        return unnumbered.some(d => d > from && d < to);
      };
      const eds = [...new Set(record.names.flatMap(name => missing[name] || []))].filter(n => Number.isInteger(n) && n > 0 && n < EDITION_LIMIT && !held.has(n) && !unknownBetween(n)).sort((a, b) => a - b);
      if (eds.length) row.missing = eds;
    }
    rows.push(row);
  }
  rows.sort((a, b) => a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0);
  return { v: 1, rows };
}

// What a reader of the file accepts: the version and rows that can be linked. Null for anything else.
export function readHubIndex(data) {
  if (!data || data.v !== 1 || !Array.isArray(data.rows)) return null;
  const rows = data.rows.filter(r => r && SLUG.test(r.slug || '') && typeof r.name === 'string' && r.name && typeof r.first === 'string' && typeof r.last === 'string');
  return rows.length ? { v: 1, rows } : null;
}
