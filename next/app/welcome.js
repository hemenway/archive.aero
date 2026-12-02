// First-visit card: one sentence saying what the site is, above the timeline it
// points at, with four views to start from. Shown only on the bare address (a
// link to a view, a chart or an airport already says where to look) and only
// until the visitor closes it, takes a start link or uses the timeline. The
// markup is in the page (index.html, hidden); this reveals it.
import { Utils } from './utils.js';
import { track } from './events.js';

const SEEN = 'welcomeSeen';

export function installWelcome({ mapCtrl, timelineApp, chartView, airportView, mapEl }) {
  const card = document.getElementById('welcome');
  const controls = document.querySelector('.controls-card');
  if (!card || location.pathname !== __BASE__ || location.search || chartView.active || airportView.active || Utils.storageGet(SEEN)) return;

  const done = (action) => {
    if (card.hidden) return;
    const focused = card.contains(document.activeElement);
    card.hidden = true;
    Utils.storageSet(SEEN, '1');
    controls?.removeEventListener('pointerdown', used, true);
    controls?.removeEventListener('keydown', used, true);
    if (focused) mapEl.focus({ preventScroll: true });
    track('First-visit card', { action });
  };
  // Using the timeline is what the card asks for: it has done its job.
  const used = (e) => { if (e.key !== 'Tab' && e.key !== 'Shift') done('timeline'); };

  card.addEventListener('click', (e) => {
    if (e.target.closest('#welcomeClose')) { done('closed'); return; }
    const link = e.target.closest('a');
    // A modified click opens the link as a link (new tab); the href is a real permalink.
    if (!link || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const q = new URL(link.href).searchParams, lat = parseFloat(q.get('lat')), lng = parseFloat(q.get('lng'));
    if (!q.get('date') || isNaN(lat) || isNaN(lng)) return;
    e.preventDefault();
    if (timelineApp.isPlaying) timelineApp.togglePlay();
    timelineApp.updateByDate(q.get('date'));
    mapCtrl.map.flyTo([lat, lng], parseFloat(q.get('zoom')) || 10);
    done('start');
  });
  card.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !e.defaultPrevented) { e.preventDefault(); done('closed'); }
  });
  controls?.addEventListener('pointerdown', used, true);
  controls?.addEventListener('keydown', used, true);

  card.hidden = false;
  track('First-visit card', { action: 'shown' });
}
