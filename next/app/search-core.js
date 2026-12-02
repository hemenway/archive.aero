// Place and airport search: the matching, with no DOM (unit-tested with
// node:test). The gazetteer is one static file built by
// scripts/next_build_places.py:
//   { v: 1, rows: [[kind, name, ident, region, lat, lng, extra, page], ...] }
//   kind  'c' chart location (ident = slug, region = chart type, extra = [w, s, e, n], eighth element = its years, "1932–1970")
//         'a' airport (ident = ICAO or FAA code, extra = 3 large / 2 medium / 1 small, page = 1 when /airports/<ident> exists)
//         'p' place (extra = population, 0 when unknown)
// Rows arrive ordered most to least prominent within a kind; that order is the last tie-break.

export const normalize = text => String(text ?? '').normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
// "Saint Louis", "St. Louis" and "st louis" are one name; so are Mount/Mt and Fort/Ft. Names only: an ident is
// matched on what was typed, or "fort w" would be the code FTW.
const SHORT = { saint: 'st', mount: 'mt', fort: 'ft' };
const fold = n => n.replace(/\b(saint|mount|fort)\b/g, w => SHORT[w]);

export function prepare(data) {
  if (!data || data.v !== 1 || !Array.isArray(data.rows)) throw new Error('Unsupported places file');
  return data.rows.map(([kind, name, ident, region, lat, lng, extra, page], order) => {
    const n = fold(normalize(name));
    return { kind, name, ident: ident || '', region: region || '', lat, lng, extra: extra ?? 0, page: kind === 'a' && !!page, years: kind === 'c' && page ? String(page) : '', n, words: n.split(' '), id: kind === 'a' ? normalize(ident).replace(/ /g, '') : '', order };
  });
}

// "boston 1958" and "kdfw 1940s": a trailing year or decade is a date to open, not part of the name.
export function parseQuery(text) {
  const raw = String(text ?? '').trim();
  const pair = /^(-?\d{1,2}(?:\.\d+)?)\s*[, ]\s*(-?\d{1,3}(?:\.\d+)?)$/.exec(raw);
  if (pair) {
    const lat = +pair[1], lng = +pair[2];
    if (Math.abs(lat) <= 90 && Math.abs(lng) <= 180) return { q: '', hint: null, coords: { lat, lng } };
  }
  const dated = /^(.*\S)\s+((?:19|20)\d\d)(s)?$/.exec(raw);
  if (dated && normalize(dated[1])) {
    const year = +dated[2];
    return { q: normalize(dated[1]), hint: dated[3] ? `${year - year % 10 + 5}-01-01` : `${year}-07-01`, coords: null };
  }
  return { q: normalize(raw), hint: null, coords: null };
}

// The date to open for a hint the archive has no chart for (the 1970s and 1980s have holes): the nearer of the
// frame before it and the frame after it. `frames` are the timeline's era start dates, ascending.
export function nearestFrame(frames, date) {
  const t = Date.parse(date);
  let before = null, after = null;
  for (const f of frames) { if (Date.parse(f) <= t) before = f; else { after = f; break; } }
  return after && (!before || Date.parse(after) - t < t - Date.parse(before)) ? after : before ?? date;
}

// Lower is better. Exact ident, exact name, ident prefix, name prefix, every query word starting a name word, substring.
function score(row, q, tokens, compact) {
  if (row.id && (row.id === compact || (row.kind === 'a' && compact.length === 3 && row.id === 'k' + compact))) return 0;
  if (row.n === q) return 1;
  if (row.id && compact.length >= 2 && row.id.startsWith(compact)) return 2;
  if (row.n.startsWith(q)) return 3;
  if (tokens.every(t => row.words.some(w => w.startsWith(t)))) return 4;
  if (q.length >= 3 && row.n.includes(q)) return 5;
  return -1;
}

// Among equal matches: a large airport, then places by population, then a medium airport, a chart location, the rest.
// A town comes before the chart sheet named after it: somebody typing "Chicago" wants the city, and the sheet is the next row.
const weight = row => row.kind === 'a' ? (row.extra >= 3 ? 1e11 : row.extra === 2 ? 4e3 : 1e3) : row.kind === 'p' ? Math.max(+row.extra || 0, 5e3) : row.kind === 'c' ? 3e3 : 0;

export function search(rows, text, limit = 8) {
  const { q: typed, hint, coords } = parseQuery(text);
  if (coords) return { results: [{ kind: 'x', name: `${coords.lat.toFixed(4)}, ${coords.lng.toFixed(4)}`, ident: '', region: '', lat: coords.lat, lng: coords.lng, extra: 0, page: false }], hint: null };
  if (!typed) return { results: [], hint };
  const q = fold(typed), tokens = q.split(' '), compact = typed.replace(/ /g, ''), found = [];
  for (const row of rows) {
    const s = score(row, q, tokens, compact);
    if (s >= 0) found.push([s, row]);
  }
  found.sort((a, b) => a[0] - b[0] || weight(b[1]) - weight(a[1]) || a[1].order - b[1].order);
  return { results: found.slice(0, limit).map(f => f[1]), hint };
}

const TYPES = { sectional: 'Sectional chart', tac: 'Terminal area chart', wac: 'World aeronautical chart' };
// The grey text beside a result: what it is and where, so two Columbuses can be told apart.
export const sublabel = row => row.kind === 'c' ? [TYPES[row.region] || 'Chart', row.years].filter(Boolean).join(', ') : row.kind === 'x' ? 'Coordinates'
  : row.kind === 'a' ? [row.ident, row.region].filter(Boolean).join(' · ') : row.region;
