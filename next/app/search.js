// Place and airport search. The box is in the header (index.html, hidden);
// below 928px it opens from the rail's Search button. The gazetteer is fetched
// the first time the field is focused, never at boot. A result is an ordinary
// view of the map (it mints no address of its own): the map flies there and
// the pin drops, and D2's address sync writes the permalink.
import { track } from './events.js';
import { nearestFrame, prepare, search, sublabel } from './search-core.js';

const $ = (id) => document.getElementById(id);

export function installSearch({ mapCtrl, timelineApp, pinInspector, chartView, airportView, mapEl }) {
  const box = $('searchBox'), input = $('searchInput'), list = $('searchResults'), button = $('searchBtn');
  if (!__PLACES_URL__ || !box || !input || !list) return;
  let rows = null, loading = null, results = [], hint = null, active = -1;

  const load = () => loading ||= fetch(__PLACES_URL__)
    .then(r => { if (!r.ok) throw new Error(`Places HTTP ${r.status}`); return r.json(); })
    .then(data => { rows = prepare(data); })
    .catch(error => { loading = null; console.warn('Search index unavailable', error); });

  const close = () => {
    list.hidden = true;
    list.replaceChildren();
    input.setAttribute('aria-expanded', 'false');
    input.removeAttribute('aria-activedescendant');
    results = []; active = -1;
  };
  const mark = (index) => {
    active = index;
    [...list.children].forEach((li, i) => li.setAttribute('aria-selected', String(i === index)));
    if (index >= 0) input.setAttribute('aria-activedescendant', `searchResult${index}`);
    else input.removeAttribute('aria-activedescendant');
  };
  const render = () => {
    const text = input.value.trim();
    if (!text) { close(); return; }
    const row = (label, sub, cls) => {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.textContent = label;
      li.append(name);
      if (sub) { const s = document.createElement('span'); s.className = 'search-sub'; s.textContent = sub; li.append(s); }
      if (cls) li.className = cls;
      return li;
    };
    if (!rows) { results = []; list.replaceChildren(row(loading ? 'Loading places…' : 'Search is unavailable. Reload to retry.', '', 'search-empty')); }
    else {
      ({ results, hint } = search(rows, text));
      list.replaceChildren(...(results.length ? results.map((r, i) => {
        const li = row(r.name, sublabel(r));
        li.id = `searchResult${i}`; li.setAttribute('role', 'option'); li.dataset.index = i;
        return li;
      }) : [row('No place or airport by that name', '', 'search-empty')]));
    }
    list.hidden = false;
    input.setAttribute('aria-expanded', 'true');
    mark(results.length ? 0 : -1);
  };

  const collapse = () => { close(); box.classList.remove('open'); button?.setAttribute('aria-expanded', 'false'); };
  const go = (r) => {
    track('Search used', { kind: r.kind, result: 'hit' });
    const date = hint;
    input.value = '';
    collapse();
    mapEl.focus({ preventScroll: true });
    if (timelineApp.isPlaying) timelineApp.togglePlay();
    // An airport with a page of its own opens on it: the page is the fuller answer.
    if (r.kind === 'a' && r.page && airportView.enabled && !date) {
      airportView.open({ ident: r.ident.toLowerCase() }, { push: true }).then(ok => { if (!ok) fly(r); });
      return;
    }
    if (airportView.active) airportView.exit();
    if (chartView.active) chartView.exit();
    if (date) openDate(date);
    fly(r);
  };
  // "key west 1920s" is 1925, before the first chart, and "dallas 1975" falls in a hole: open the nearest date
  // the archive has a chart for, never an empty map.
  const openDate = async (date) => {
    const { min, max } = timelineApp.dateBounds;
    date = min && date < min ? min : max && date > max ? max : date;
    try {
      await mapCtrl.dp.ensureDate?.(date);
      if (mapCtrl.dp.eraCountAt(date) === 0) date = nearestFrame(timelineApp.frames.map(f => f.date), date);
    } catch { /* the archive index did not load: updateByDate reports it */ }
    timelineApp.updateByDate(date);
  };
  const fly = (r) => {
    if (r.kind === 'c' && Array.isArray(r.extra)) {
      const [w, s, e, n] = r.extra;
      mapCtrl.map.fitBounds([[s, w], [n, e]], { padding: [40, 40], maxZoom: 11 });
      return;
    }
    mapCtrl.map.flyTo([r.lat, r.lng], r.kind === 'a' ? 11 : 10);
    pinInspector.setPin({ lat: r.lat, lng: r.lng });
  };

  const open = () => {
    box.classList.add('open');
    button?.setAttribute('aria-expanded', 'true');
    input.focus();
  };
  input.addEventListener('focus', () => { load().then(() => { if (document.activeElement === input) render(); }); });
  input.addEventListener('input', render);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!results.length) return;
      e.preventDefault();
      mark((active + (e.key === 'ArrowDown' ? 1 : results.length - 1)) % results.length);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (results[active]) go(results[active]);
      else if (rows && input.value.trim()) track('Search used', { kind: 'none', result: 'none' });
    } else if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      input.value = '';
      collapse();
      mapEl.focus({ preventScroll: true });
    }
  });
  // mousedown, not click: the field must not lose focus (and the list) first.
  list.addEventListener('mousedown', (e) => {
    const li = e.target.closest('li[data-index]');
    e.preventDefault();
    if (li) go(results[+li.dataset.index]);
  });
  document.addEventListener('click', (e) => {
    if (!box.contains(e.target) && !button?.contains(e.target)) { if (input.value.trim()) close(); else collapse(); }
  });
  // Tabbing out of the field puts the list away. A click elsewhere is the handler above (Safari gives it no relatedTarget).
  box.addEventListener('focusout', (e) => {
    if (e.relatedTarget && !box.contains(e.relatedTarget) && e.relatedTarget !== button) { if (input.value.trim()) close(); else collapse(); }
  });
  button?.addEventListener('click', () => { if (box.classList.contains('open')) collapse(); else open(); });
  // "/" from the map or the timeline, like the other character shortcuts (timeline.js).
  window.addEventListener('keydown', (e) => {
    if (e.key !== '/' || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || !['map', 'trackWrapper', 'main-content'].includes(e.target.id)) return;
    e.preventDefault();
    open();
  });

  box.hidden = false;
  if (button) { button.hidden = false; button.setAttribute('aria-expanded', 'false'); button.setAttribute('aria-controls', 'searchBox'); }
}
