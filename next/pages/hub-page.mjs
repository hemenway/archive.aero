// Hub pages (worklist 19 F1; URI-POLICY.md address plan): the crawlable way
// down from / to every generated page.
//
//   /sectionals/               every chart location, by chart area
//   /sectionals/chart/<slug>   one location: its editions by decade
//   /airports/                 the airport pages, by state
//
// Worker-only, and standalone documents: no canvas, no app script, so a hub
// costs the viewer nothing and reads without JavaScript. Strings in, strings
// out, like chart-page.mjs. They are served under the shell's CSP, which is
// why the fonts and the analytics snippet come from the build (`fontFaces`,
// `analytics` in chart-pages.json) instead of being written here: the faces
// are self-hosted, and the snippet must match the CSP's script hashes byte
// for byte.
import { CARD_ALT, breadcrumbList, chartPath, editionLabel, escapeHtml, hubPath, monthYear, shortMonthYear, SECTIONALS_PATH } from './chart-page.mjs';
import { AIRPORT_PREFIX, airportPath } from './airport-page.mjs';
import { hubEditions } from './hub-index.mjs';

const SLUG = /^[a-z0-9_]+$/, IDENT = /^[a-z0-9]{3,4}$/;
// The first `sectionals` or `airports` segment splits the shell's base from the hub's own path.
const HUB = /^(\/(?:[\w-]+\/)*?)(sectionals|airports)(\/.*)?$/;

// Every spelling a hub answers: {base, kind} for the canonical form, the same
// with {redirect} (a path under base) for an alias, null for anything that is
// not a hub: edition and airport pages, assets, /about, /atc/ (URI-POLICY rules 2, 3, 5).
export function hubRoute(pathname) {
  const m = HUB.exec(pathname);
  if (!m) return null;
  const base = m[1], rest = m[3] ?? '';
  if (m[2] === 'airports') return rest === '/' ? { base, kind: 'airports' } : rest === '' ? { base, kind: 'airports', redirect: AIRPORT_PREFIX } : null;
  if (rest === '/') return { base, kind: 'sectionals' };
  if (rest === '' || rest === '/chart' || rest === '/chart/') return { base, kind: 'sectionals', redirect: SECTIONALS_PATH };
  const s = /^\/chart\/([^/]+)(\/*)$/.exec(rest);
  if (!s) return null;
  const slug = s[1].toLowerCase();
  if (!SLUG.test(slug)) return null;
  return s[1] === slug && !s[2] ? { base, kind: 'location', slug } : { base, kind: 'location', slug, redirect: hubPath('', slug) };
}

const KINDS = {
  sectional: { one: 'sectional chart', many: 'sectional charts', heading: 'Sectional charts' },
  tac: { one: 'terminal area chart', many: 'terminal area charts', heading: 'Terminal area charts' },
  wac: { one: 'world aeronautical chart', many: 'world aeronautical charts', heading: 'World aeronautical charts' }
};
const STATES = { AL: 'Alabama', AK: 'Alaska', AZ: 'Arizona', AR: 'Arkansas', CA: 'California', CO: 'Colorado', CT: 'Connecticut', DE: 'Delaware', DC: 'District of Columbia', FL: 'Florida', GA: 'Georgia', HI: 'Hawaii', ID: 'Idaho', IL: 'Illinois', IN: 'Indiana', IA: 'Iowa', KS: 'Kansas', KY: 'Kentucky', LA: 'Louisiana', ME: 'Maine', MD: 'Maryland', MA: 'Massachusetts', MI: 'Michigan', MN: 'Minnesota', MS: 'Mississippi', MO: 'Missouri', MT: 'Montana', NE: 'Nebraska', NV: 'Nevada', NH: 'New Hampshire', NJ: 'New Jersey', NM: 'New Mexico', NY: 'New York', NC: 'North Carolina', ND: 'North Dakota', OH: 'Ohio', OK: 'Oklahoma', OR: 'Oregon', PA: 'Pennsylvania', RI: 'Rhode Island', SC: 'South Carolina', SD: 'South Dakota', TN: 'Tennessee', TX: 'Texas', UT: 'Utah', VT: 'Vermont', VA: 'Virginia', WA: 'Washington', WV: 'West Virginia', WI: 'Wisconsin', WY: 'Wyoming', PR: 'Puerto Rico', GU: 'Guam', VI: 'U.S. Virgin Islands', AS: 'American Samoa', MP: 'Northern Mariana Islands' };

const count = n => Number(n).toLocaleString('en-US');
const plural = (n, one, many = one + 's') => `${count(n)} ${n === 1 ? one : many}`;
const years = (first, last) => first.slice(0, 4) === last.slice(0, 4) ? first.slice(0, 4) : `${first.slice(0, 4)} to ${last.slice(0, 4)}`;
const byName = (a, b) => a.name.localeCompare(b.name, 'en');
const SECTIONAL_ERA = '1930';   // first sectional (Chicago, December 1930)
// 22, 23, 24, 26 -> "22–24, 26"
const runs = numbers => {
  const out = [];
  for (let i = 0; i < numbers.length; i++) { let j = i; while (numbers[j + 1] === numbers[j] + 1) j++; out.push(j > i ? `${numbers[i]}–${numbers[j]}` : String(numbers[i])); i = j; }
  return out.join(', ');
};

// about.html's palette and site nav (the shared shell: wordmark, collections strip, page pills, Support), without
// what a list page does not use. Barlow comes from the build's own faces; system-ui stands in until, or without, them.
const CSS = ':root{--primary:#1e90ff;--primary-hover:#4da6ff;--secondary:#00d4aa;--bg-dark:#0a0e12;--text-light:#fff;--text-muted:rgba(255,255,255,.6)}'
  + '*{box-sizing:border-box}html,body{margin:0;background:var(--bg-dark);color:var(--text-light);font-family:system-ui,-apple-system,sans-serif;line-height:1.6}'
  + 'a{color:var(--primary);text-decoration:none}a:hover{color:var(--primary-hover);text-decoration:underline}a:focus-visible{outline:3px solid #8bc9ff;outline-offset:3px}'
  + '.skip-link{position:fixed;top:8px;left:8px;z-index:10;padding:10px 14px;border-radius:8px;background:#fff;color:#0a0e12;font-weight:700;transform:translateY(-160%)}.skip-link:focus{transform:translateY(0)}'
  + '.site-nav{display:flex;align-items:center;flex-wrap:wrap;gap:0 16px;padding:0 24px;border-bottom:1px solid rgba(255,255,255,.09)}'
  + '.site-nav-brand{display:inline-flex;align-items:center;gap:8px;min-height:56px;font-family:"Barlow",system-ui,sans-serif;font-size:19px;font-weight:700;letter-spacing:-.2px;color:var(--text-light);white-space:nowrap}'
  + '.site-nav-brand:hover{color:var(--primary-hover);text-decoration:none}.site-nav-brand svg{width:18px;height:18px;color:var(--primary)}'
  + '.collections{display:flex;align-items:center;gap:18px;margin-left:4px;padding-left:20px;border-left:1px solid rgba(255,255,255,.14)}'
  + '.collection{padding:3px 0;color:var(--text-muted);font-family:"Barlow",system-ui,sans-serif;font-size:15px;font-weight:600;line-height:1.15;white-space:nowrap}.collection:hover{color:var(--text-light);text-decoration:none}'
  + '.site-nav-links{display:flex;align-items:center;gap:12px;min-height:56px;margin-left:auto;flex:none}'
  + '.nav-btn{display:inline-flex;align-items:center;padding:7px 13px;border:1px solid rgba(255,255,255,.25);border-radius:8px;font-size:13px;font-weight:600;color:var(--text-light);white-space:nowrap}'
  + '.nav-btn:hover{background:rgba(255,255,255,.1);border-color:rgba(255,255,255,.45);color:var(--text-light);text-decoration:none}'
  + '.nav-cta{display:inline-flex;align-items:center;padding:8px 14px;border-radius:8px;background:#ff813f;color:#10161c;font-size:13px;font-weight:700;white-space:nowrap}.nav-cta:hover{background:#ff9257;color:#10161c;text-decoration:none}'
  + '.wrap{max-width:880px;margin:0 auto;padding:28px 20px 64px}'
  + '.crumbs{margin:0 0 8px;font-size:.85rem;color:var(--text-muted)}'
  + 'h1{font-family:"Barlow",system-ui,sans-serif;font-size:1.7rem;line-height:1.2;margin:0 0 6px}.lede{color:var(--text-muted);margin:0 0 24px}'
  + 'section{background:#10161c;border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:16px 20px;margin-bottom:16px}'
  + 'h2{font-family:"Barlow",system-ui,sans-serif;font-size:1.15rem;margin:0 0 10px;color:var(--secondary)}h3{font-size:.95rem;margin:0 0 2px}'
  + 'ul{list-style:none;margin:0;padding:0}li{margin:0 0 3px}li br+.meta{display:inline-block;margin-bottom:5px;line-height:1.4}p{margin:0 0 12px}section p:last-child{margin-bottom:0}'
  + '.cols{columns:2 300px;column-gap:32px}.cols>*{break-inside:avoid}.cols>div{margin-bottom:14px}'
  + '.eds{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:2px 16px}'
  + '.meta{color:var(--text-muted);font-size:.85rem}a+.meta{white-space:nowrap}'
  + 'footer{text-align:center;color:var(--text-muted);font-size:.85rem;margin-top:32px}footer a,p a{text-decoration:underline;text-underline-offset:2px}'
  + '@media (max-width:767px){.collections{flex-basis:100%;order:10;margin:0;padding:0;border-left:0;border-top:1px solid rgba(255,255,255,.07);gap:22px}.collection{padding:10px 0 8px}}'
  // Phones: rows a thumb can tell apart (36px pitch, up from 28).
  + '@media (max-width:640px){li{margin-bottom:10px}.cols>div{margin-bottom:20px}}'
  + '@media (max-width:640px){.site-nav{padding:0 12px}.site-nav-brand,.site-nav-links{min-height:52px}.site-nav-brand{font-size:17px}.site-nav-links{gap:6px}.nav-btn,.nav-cta{font-size:11px;padding:6px 9px}.nav-btn-sources{display:none}}';
const PLANE = 'M21 16v-2l-8-5V3.5c0-.83-.67-1.5-1.5-1.5S10 2.67 10 3.5V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5l8 2.5z';
const ICON = `data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%231e90ff'><path d='${PLANE}'/></svg>`;

// One document. `page` is what the hub says; `opts` is where it is served:
//   base      the shell's base ("/"), origin the page's own origin, site the origin of /about, /contribute ...
//   image     the site card; robots a preview host's policy; fontFaces and analytics from chart-pages.json
//   airports  false on a host with no airport pages (no link to /airports/)
function hubDocument({ path, title, description, crumbs, name, body }, { base = '/', origin = '', site = origin, image = null, robots = null, fontFaces = '', analytics = '', airports = true } = {}) {
  const canonical = `${origin}${base}${path}`, home = `${origin}${base}`;
  const m = (attr, key, content) => `<meta ${attr}="${key}" content="${escapeHtml(content)}">`;
  // The trail in the page and in the JSON-LD is the same list; the last entry is this page.
  const trail = [['archive.aero', home], ...crumbs.map(([label, to]) => [label, `${origin}${base}${to}`]), [name, canonical]];
  const ld = { '@context': 'https://schema.org', '@type': 'CollectionPage', name: title, description, url: canonical, inLanguage: 'en',
    isPartOf: { '@type': 'Collection', name: 'archive.aero historical aeronautical charts', url: site + '/' },
    publisher: { '@type': 'Organization', name: 'archive.aero', url: site + '/' },
    breadcrumb: breadcrumbList(trail) };
  const e = escapeHtml, link = (href, text) => `<a href="${e(href)}">${e(text)}</a>`;
  const head = [
    '<meta charset="utf-8">', '<meta name="viewport" content="width=device-width, initial-scale=1">',
    `<title>${e(title)} · archive.aero</title>`, m('name', 'description', description), `<link rel="canonical" href="${e(canonical)}">`,
    m('property', 'og:type', 'website'), m('property', 'og:site_name', 'archive.aero'), m('property', 'og:title', title), m('property', 'og:description', description), m('property', 'og:url', canonical),
    m('name', 'twitter:card', 'summary_large_image'), m('name', 'twitter:title', title), m('name', 'twitter:description', description),
    ...(image ? [m('property', 'og:image', image), m('property', 'og:image:width', '1200'), m('property', 'og:image:height', '630'), m('property', 'og:image:alt', CARD_ALT), m('name', 'twitter:image', image)] : []),
    // A preview host keeps its noindex; everywhere else the page's card may be shown large in results.
    m('name', 'robots', robots || 'max-image-preview:large'), `<link rel="icon" href="${ICON}">`,
    `<style>${fontFaces || ''}${CSS}</style>`,
    // A data block, not a script: CSP's script-src does not apply to JSON-LD.
    `<script type="application/ld+json">${JSON.stringify(ld).replaceAll('<', '\\u003c')}</script>`
  ].join('');
  const nav = '<a class="skip-link" href="#main-content">Skip to main content</a><div class="site-nav">'
    + `<a class="site-nav-brand" href="${e(base)}" title="archive.aero home"><svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="${PLANE}"/></svg>archive.aero</a>`
    + `<nav class="collections" aria-label="Collections"><a href="${e(base)}" class="collection">Sectional Charts</a><a href="${e(site)}/atc/" class="collection">ATC History</a></nav>`
    + `<nav class="site-nav-links" aria-label="Site"><a href="${e(site)}/about" class="nav-btn">About</a><a href="${e(site)}/sources" class="nav-btn nav-btn-sources">Sources</a><a href="${e(site)}/contribute" class="nav-btn">Contribute</a>`
    + '<a href="https://buymeacoffee.com/ryanhemenway" target="_blank" rel="noopener" class="nav-cta" title="Support this project">Support</a></nav></div>';
  const trailHtml = `<nav class="crumbs" aria-label="Breadcrumb">${[[ 'archive.aero', base], ...crumbs.map(([label, to]) => [label, base + to])].map(([label, href]) => link(href, label)).join(' / ')} / <span aria-current="page">${e(name)}</span></nav>`;
  const footer = `<footer>${[link(base, 'archive.aero'), link(base + SECTIONALS_PATH, 'Charts by location'), ...(airports ? [link(base + AIRPORT_PREFIX, 'Airports')] : []), link(`${site}/atc/`, 'ATC History'), link(`${site}/contribute`, 'Missing Charts'), link(`${site}/sources`, 'Sources & Attribution')].join(' · ')}</footer>`;
  return `<!doctype html><html lang="en"><head>${head}</head><body>${nav}<main class="wrap" id="main-content" tabindex="-1">${trailHtml}${body}${footer}</main>${analytics || ''}</body></html>\n`;
}

const rowLine = (row, base) => `<li><a href="${escapeHtml(hubPath(base, row.slug))}">${escapeHtml(row.name)}</a> <span class="meta">${escapeHtml(years(row.first, row.last))} · ${escapeHtml(plural(row.tiled, 'edition'))}</span></li>`;

// /sectionals/: `index` is the hub index (hub-index.mjs). Sectional locations sit under their chart area when the
// index names one, so the old and current series of an area read together; then the TACs and the WACs.
// Null when there is nothing to list.
export function renderSectionalsIndex(index, opts = {}) {
  const base = opts.base ?? '/', rows = (index?.rows || []).filter(r => r && SLUG.test(r.slug || '') && r.name && r.tiled > 0);
  if (!rows.length) return null;
  const of = type => rows.filter(r => (KINDS[r.type] ? r.type : 'sectional') === type);
  const sectionals = of('sectional'), areas = new Map(), loose = [];
  for (const row of sectionals) { if (row.group) areas.set(row.group, [...(areas.get(row.group) || []), row]); else loose.push(row); }
  // Within an area the series still in print comes first, then the older ones, newest first.
  const area = ([name, members]) => `<div><h3>${escapeHtml(name)}</h3><ul>${members.sort((a, b) => (a.last < b.last ? 1 : a.last > b.last ? -1 : 0) || byName(a, b)).map(r => rowLine(r, base)).join('')}</ul></div>`;
  const flat = list => `<ul class="cols">${[...list].sort(byName).map(r => rowLine(r, base)).join('')}</ul>`;
  const sections = [];
  if (areas.size) sections.push(`<section><h2>${KINDS.sectional.heading}, by chart area</h2><div class="cols">${[...areas].sort((a, b) => a[0].localeCompare(b[0], 'en')).map(area).join('')}</div></section>`);
  if (loose.length) sections.push(`<section><h2>${areas.size ? 'Other sectional charts' : KINDS.sectional.heading}</h2>${flat(loose)}</section>`);
  for (const type of ['tac', 'wac']) if (of(type).length) sections.push(`<section><h2>${KINDS[type].heading}</h2>${flat(of(type))}</section>`);
  const editions = rows.reduce((n, r) => n + r.tiled, 0), first = rows.map(r => r.first).sort()[0], last = rows.map(r => r.last).sort().at(-1);
  // The sectional series starts in 1930 (the home title's "1930 to today"); anything older is a strip chart
  // and is named as one, not folded into the range.
  const strips = rows.filter(r => r.first < SECTIONAL_ERA).sort((a, b) => (a.first < b.first ? -1 : 1));
  const from = strips.length && first < SECTIONAL_ERA ? SECTIONAL_ERA : first;
  const span = last.slice(0, 4) === String(new Date().getFullYear()) ? `${from.slice(0, 4)} to today` : years(from, last);
  const older = strips.length ? ` The ${strips.map(r => r.name).join(' and ')} strip charts go back to ${strips[0].first.slice(0, 4)}.` : '';
  return hubDocument({
    path: SECTIONALS_PATH, name: 'Sectional charts', crumbs: [],
    title: 'Sectional charts by location',
    description: `Every chart location in the archive.aero collection of historical sectional charts: ${plural(rows.length, 'location')} and ${plural(editions, 'georeferenced edition')}, ${span}, each viewable on an interactive map.`,
    body: `<h1>Sectional charts by location</h1><p class="lede">${escapeHtml(plural(rows.length, 'chart location'))} and ${escapeHtml(plural(editions, 'edition'))}, ${escapeHtml(span)}.${escapeHtml(older)} Each location lists its editions, and each edition opens on the map.</p>${sections.join('')}`
  }, opts);
}

// /sectionals/chart/<slug>: `record` is the location's chart index file; `row` (optional) its hub index row, for
// the editions known to be missing. Null for a record the page cannot stand on, or one with nothing tiled.
export function renderLocationHub(record, { row = null, ...opts } = {}) {
  if (!record || !SLUG.test(record.slug || '') || !record.names?.length || !Array.isArray(record.charts)) return null;
  const base = opts.base ?? '/', site = opts.site ?? opts.origin ?? '';
  const editions = hubEditions(record.charts.filter(c => c && typeof c.d === 'string')), tiled = editions.filter(c => c.pm);
  if (!tiled.length) return null;
  const name = record.names[0], kind = KINDS[record.type] || KINDS.sectional;
  const first = tiled[0], newest = tiled[tiled.length - 1], untiled = editions.length - tiled.length;
  const span = years(editions[0].d, editions[editions.length - 1].d);
  // The same label the chart view's edition list uses.
  const label = c => `${shortMonthYear(c.d)}${editionLabel(c.ed, true) ? ` · ${editionLabel(c.ed, true)}` : ''}`;
  const decades = new Map();
  for (const c of editions) { const decade = Math.floor(+c.d.slice(0, 4) / 10) * 10; decades.set(decade, [...(decades.get(decade) || []), c]); }
  const sections = [...decades].map(([decade, list]) => `<section><h2>${decade}s</h2><ul class="eds">${list.map(c => c.pm
    ? `<li><a href="${escapeHtml(chartPath(base, record.slug, c.d))}">${escapeHtml(label(c))}</a></li>`
    : `<li class="meta">${escapeHtml(label(c))} · not yet tiled</li>`).join('')}</ul></section>`);
  const missing = Array.isArray(row?.missing) ? row.missing.filter(Number.isInteger) : [];
  if (missing.length) sections.push(`<section><h2>Editions we do not hold</h2><p>${escapeHtml(runs(missing))}. Have one? <a href="${escapeHtml(site)}/contribute">Contribute</a>.</p></section>`);
  const title = `${name} ${kind.many}, ${span}`;
  const range = first.d === newest.d ? monthYear(first.d) : `${monthYear(first.d)} to ${monthYear(newest.d)}`;
  return hubDocument({
    path: hubPath('', record.slug), name, crumbs: [['Sectional charts', SECTIONALS_PATH]], title,
    description: `Every edition of the ${name} ${kind.one} in the archive.aero collection of historical aeronautical charts: ${plural(tiled.length, 'georeferenced edition')}, ${range}, each viewable on an interactive map.`,
    body: `<h1>${escapeHtml(title)}</h1><p class="lede">${escapeHtml(plural(tiled.length, 'edition'))} of the ${escapeHtml(name)} ${kind.one} ${tiled.length === 1 ? 'is' : 'are'} on the map, ${escapeHtml(range)}.${untiled ? ` ${count(untiled)} more ${untiled === 1 ? 'is' : 'are'} held but not yet tiled.` : ''}</p>`
      + `<p><a href="${escapeHtml(chartPath(base, record.slug, newest.d))}">Open the newest edition, ${escapeHtml(monthYear(newest.d))}</a></p>${sections.join('')}`
  }, opts);
}

// /airports/: `list` is airports.<hash>/index.json, one summary per airport page. By state.
// "Covered by", never "charted on": an edition's sheet covers the airport whether or not it draws it.
export function renderAirportsIndex(list, opts = {}) {
  const base = opts.base ?? '/', airports = (Array.isArray(list) ? list : []).filter(a => a && IDENT.test(a.ident || '') && a.name);
  if (!airports.length) return null;
  const states = new Map();
  for (const a of airports) {
    const code = typeof a.region === 'string' && a.region.includes('-') ? a.region.split('-')[1] : (a.region || ''), state = STATES[code] || code || 'Other';
    states.set(state, [...(states.get(state) || []), a]);
  }
  const line = a => {
    const codes = [a.icao || a.ident.toUpperCase(), a.iata].filter(Boolean).join(' / ');
    const covered = Number.isFinite(a.editions) ? `covered by ${plural(a.editions, 'chart edition')}${a.first && a.last ? `, ${years(a.first, a.last)}` : ''}` : '';
    // Names run long (two lines on a phone), so the details sit on their own line under the link.
    return `<li><a href="${escapeHtml(airportPath(base, a.ident))}">${escapeHtml(a.name)}</a><br><span class="meta">${escapeHtml([codes, a.city, covered].filter(Boolean).join(' · '))}</span></li>`;
  };
  const blocks = [...states].sort((a, b) => a[0].localeCompare(b[0], 'en')).map(([state, members]) => `<div><h3>${escapeHtml(state)}</h3><ul>${members.sort(byName).map(line).join('')}</ul></div>`);
  return hubDocument({
    path: AIRPORT_PREFIX, name: 'Airports', crumbs: [], title: 'Airports on historical aeronautical charts',
    description: `${plural(airports.length, 'airport')} in the archive.aero collection of historical aeronautical charts, by state. Each page lists every chart edition that covers the airport, viewable on an interactive map.`,
    body: `<h1>Airports</h1><p class="lede">${escapeHtml(plural(airports.length, 'airport'))}, by state. Each page opens the map on the airport and lists every chart edition that covers it.</p><section><div class="cols">${blocks.join('')}</div></section>`
  }, { ...opts, airports: true });
}
