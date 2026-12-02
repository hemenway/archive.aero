// Entry point: production's initApp (src/viewer.js) on the C7 renderer and
// data plane. The page, its controls and their behaviour are the current
// viewer's; only the map engine underneath is new.
import { createRenderer, RendererUnsupportedError } from '@next/renderer';
import { createDataPlane } from '@next/dataplane';
import { Utils } from './utils.js';
import { MapController } from './engine.js';
import { TimelineApp } from './timeline.js';

const MIN_ZOOM = 4, MAX_ZOOM = 14;
// First view without ?lat/lng: the lower 48, fitted to the viewport. The
// inline boot script (shell/early.js) fits the same box with the same padding
// to request the first tiles before this module has loaded: keep them equal.
const INITIAL_BOUNDS = [[24.4, -124.8], [49.4, -67.1]];
const INITIAL_PADDING = 70;
const $ = (id) => document.getElementById(id);

/** MENU **/
const menuToggle = $('menuToggle');
const menuPanel = $('siteMenu');
const menuTrigger = document.querySelector('.menu-trigger');

if (menuToggle && menuPanel && menuTrigger) {
  const closeMenu = () => {
    // The panel goes visibility:hidden when closed, so focus sitting on a link
    // inside would be dropped to <body>. Only pull it back when it is actually
    // in there — outside-click and link-click callers must not steal focus.
    if (menuPanel.contains(document.activeElement)) menuToggle.focus();
    menuTrigger.classList.remove('open');
    menuToggle.setAttribute('aria-expanded', 'false');
  };

  menuToggle.addEventListener('click', (event) => {
    event.stopPropagation();
    const toolsControl = $('toolsControl');
    if (toolsControl?.classList.contains('open')) {
      toolsControl.classList.remove('open');
      $('toolsBtn')?.setAttribute('aria-expanded', 'false');
    }
    const isOpen = menuTrigger.classList.toggle('open');
    menuToggle.setAttribute('aria-expanded', String(isOpen));
  });

  menuPanel.querySelectorAll('a').forEach((item) => {
    item.addEventListener('click', () => {
      closeMenu();
    });
  });

  document.addEventListener('click', (event) => {
    if (!menuTrigger.contains(event.target)) {
      closeMenu();
    }
  });

  document.addEventListener('keydown', (event) => {
    if (!event.defaultPrevented && event.key === 'Escape' && menuTrigger.classList.contains('open')) {
      event.preventDefault();
      closeMenu();
    }
  });
}

/** LOADING SPLASH **/
const loadingSplash = $('loadingSplash');
const loadingProgressBar = $('loadingProgressBar');
const loadingStatus = $('loadingStatus');

const updateLoading = (percent, status) => {
  loadingProgressBar.style.width = `${percent}%`;
  loadingStatus.textContent = status;
};

// Fade the splash out, then take it out of layout. The fade is a CSS
// transition; a stalled one (throttled tab, cold mobile WebKit) would
// otherwise leave an overlay that is hidden by class yet still rendered.
let splashFailed = false;
const hideSplash = () => {
  loadingSplash.classList.add('hidden');
  const finish = () => { if (!splashFailed) loadingSplash.hidden = true; };
  loadingSplash.addEventListener('transitionend', finish, { once: true });
  setTimeout(finish, 700);
};

// A failure the viewer cannot recover from. The splash is the error surface,
// as it is for a failed boot of the current viewer: it comes back (or stays)
// with the reason, and the loading pill goes away.
const fail = (message, link) => {
  splashFailed = true;
  loadingSplash.hidden = false;
  loadingSplash.classList.remove('hidden');
  loadingSplash.classList.add('failed');
  loadingStatus.textContent = message;
  if (link) {
    const a = document.createElement('a');
    a.href = link.href;
    a.textContent = link.text;
    loadingStatus.append(' ', a);
  }
  $('loader')?.classList.remove('active');
};

// Map credits, bottom right: only for what this build actually draws.
const renderAttribution = (el, { basemap, airfields, airspace }) => {
  if (!el) return;
  const link = (text, href) => {
    const a = document.createElement('a');
    a.href = href;
    a.textContent = text;
    a.target = '_blank';
    a.rel = 'noopener';
    return a;
  };
  const nodes = [];
  if (basemap) {
    nodes.push('© ', link('OpenStreetMap', 'https://www.openstreetmap.org/copyright'), ' contributors · ',
      link('Protomaps', 'https://protomaps.com'));
  }
  if (airfields) {
    if (nodes.length) nodes.push(' · ');
    nodes.push('airfields ', link('Freeman', 'https://www.airfields-freeman.com/'));
  }
  if (airspace.length) {
    if (nodes.length) nodes.push(', ');
    nodes.push('airspace ');
    airspace.forEach(({ source, url }, i) => {
      if (i) nodes.push(', ');
      nodes.push(/^https?:\/\//.test(url || '') ? link(source, url) : source);
    });
  }
  el.replaceChildren(...nodes);
  el.hidden = !nodes.length;
};

async function initApp() {
  updateLoading(10, 'Loading timeline data...');

  // Show warning banner temporarily
  const warningOverlay = $('warningOverlay');
  setTimeout(() => warningOverlay.classList.add('visible'), 1500);
  setTimeout(() => warningOverlay.classList.remove('visible'), 8000);

  const urlParams = new URLSearchParams(window.location.search);
  // An edition address (/<base>sectionals/chart/<slug>/<date>) opens on that
  // chart: its date, its extent, the chart alone (ChartView takes over once the
  // cards load). Its location's chart index is fetched beside the manifest.
  const routeMatch = location.pathname.startsWith(__BASE__) && /^sectionals\/chart\/([a-z0-9_]+)\/(\d{4}-\d{2}-\d{2})$/.exec(location.pathname.slice(__BASE__.length));
  const route = routeMatch ? { slug: routeMatch[1], date: routeMatch[2] } : null;
  const routeIndexLoading = route && __CHARTS_BASE__ ? fetch(`${__CHARTS_BASE__}${route.slug}.json`).then(r => (r.ok ? r.json() : null), () => null) : null;
  // An airport address (/<base>airports/<ident>): the page Worker put the view on the
  // aside (data-lat/lng/zoom/date), so the first paint is the airport; AirportView
  // fills the panel once the cards load. Without those attributes (a dev server)
  // the view fits once the record has loaded.
  const airportMatch = location.pathname.startsWith(__BASE__) && /^airports\/([a-z0-9]{3,4})$/.exec(location.pathname.slice(__BASE__.length));
  const aside = $('chartView')?.dataset || {};
  const dateParam = route ? route.date : urlParams.get('date') || aside.date || null;
  const latParam = urlParams.get('lat') ?? aside.lat ?? null;
  const lngParam = urlParams.get('lng') ?? aside.lng ?? null;
  const zoomParam = urlParams.get('zoom') ?? aside.zoom ?? null;

  // Without ?date= the viewer opens on today's chart. The local date: for a US
  // evening visitor the UTC date is already tomorrow.
  const now = new Date();
  const today = new Date(now - now.getTimezoneOffset() * 6e4).toISOString().slice(0, 10);

  // Begin data loading before WebGL setup so the network and GPU overlap.
  const dataLoading = createDataPlane({ manifestUrl: __MANIFEST_URL__,
    startupUrl: __STUBS__ ? undefined : __STARTUP_URL__, date: dateParam || today,
    earlyFetches: window.__earlyFetches || new Map() });
  dataLoading.catch(() => {}); // reported when awaited below
  updateLoading(40, 'Initializing map...');

  // Keyboard focus belongs to the #map region, which carries the label and
  // the help text; a click on the canvas hands its focus up.
  const mapEl = $('map');
  const canvas = $('mapCanvas');
  canvas.tabIndex = -1;
  canvas.addEventListener('focus', () => mapEl.focus({ preventScroll: true }));

  let renderer;
  try {
    // The renderer stops uploading once everything the plans need is pinned
    // past its budget, and it stays stopped until demand shrinks. A scrub
    // through the 1940s-50s, where dozens of partial eras overlap, pins the
    // old date's drawn tiles and the new date's items together: ~85 MiB at
    // 2000×1200 z5, ~100 MiB at z6, ~40 MiB on a phone (2026-10-05, when a
    // 96 MiB desktop budget left half the map on its blurry fallback).
    renderer = createRenderer(canvas, {
      minZoom: MIN_ZOOM, maxZoom: MAX_ZOOM,
      // The pool is also the cross-date cache: a scrub back to a date whose
      // textures are still resident draws at once. Machines with 8 GB or more
      // keep a decade of views.
      maxTextureBytes: (matchMedia('(pointer: coarse)').matches ? 96 : navigator.deviceMemory >= 8 ? 384 : 256) * 1024 * 1024
    });
  } catch (error) {
    console.error('Renderer failed to start', error);
    void dataLoading.then(dp => dp.destroy(), () => {});
    if (error instanceof RendererUnsupportedError) {
      // No fallback viewer (decision 2026-10-12): the viewer needs WebGL2, which every current browser has.
      fail('This browser cannot run the chart viewer: it needs WebGL2, which current browsers provide.', { href: `${__SITE_ORIGIN__}/about`, text: 'About the archive' });
    } else {
      fail('Failed to start the chart viewer. Reload to try again.');
    }
    return;
  }

  let dp;
  try { dp = await dataLoading; }
  catch (error) {
    renderer.destroy();
    console.error('Initialization failed', error);
    fail('Failed to load chart data. Check your connection and reload.');
    return;
  }
  const manifest = dp.manifest;
  if (!manifest.frames.length) {
    dp.destroy(); renderer.destroy();
    fail('Failed to load chart data. Check your connection and reload.');
    return;
  }

  let timelineApp = null;
  const mapCtrl = new MapController(dp, renderer, {
    onFatal: (error) => {
      console.error('Data worker failed', error);
      if (timelineApp?.isPlaying) timelineApp.togglePlay();
      fail('The chart viewer stopped working. Reload the page to continue.');
    }
  });

  // Resolve the initial view BEFORE the first frame is requested so the
  // first tiles fetched are the ones kept. A share link's lat/lng are honored
  // even when zoom is missing or invalid; otherwise the map opens on the
  // lower 48. Nothing geolocates the visitor on load; only the locate button
  // asks where they are.
  const urlLat = parseFloat(latParam);
  const urlLng = parseFloat(lngParam);
  const urlZoom = parseFloat(zoomParam);
  const routeIndex = routeIndexLoading ? await routeIndexLoading : null;
  const routeChart = routeIndex?.charts?.find(c => c.d === route.date) || null;
  const routeBox = routeChart?.pmb;
  const sharedView = !isNaN(urlLat) && !isNaN(urlLng) && Math.abs(urlLat) <= 90;
  if (sharedView) {
    mapCtrl.map.setView([urlLat, urlLng], Number.isFinite(urlZoom) ? urlZoom : 10);
  } else if (routeBox && routeBox[2] > routeBox[0] && routeBox[2] - routeBox[0] <= 180) {
    mapCtrl.map.fitBounds([[routeBox[1], routeBox[0]], [routeBox[3], routeBox[2]]], { padding: [40, 40], maxZoom: 11 });
  } else {
    mapCtrl.map.fitBounds(INITIAL_BOUNDS, { padding: INITIAL_PADDING, maxZoom: 6 });
  }

  // Panels drop their backdrop blur while the map zooms (styles.css keys on
  // body.zooming), as they do over Leaflet's zoom animation.
  let zoomingTimer = null;
  mapCtrl.map.on('zoom', () => {
    clearTimeout(zoomingTimer);
    zoomingTimer = null;
    document.body.classList.add('zooming');
  });
  mapCtrl.map.on('moveend', () => {
    if (zoomingTimer || !document.body.classList.contains('zooming')) return;
    zoomingTimer = setTimeout(() => {
      document.body.classList.remove('zooming');
      zoomingTimer = null;
    }, 120);
  });

  // Zoom control: Leaflet's markup and classes, driven by the renderer.
  const zoomIn = $('zoomInBtn');
  const zoomOut = $('zoomOutBtn');
  const syncZoomButtons = () => {
    const zoom = mapCtrl.map.getZoom();
    for (const [el, off] of [[zoomIn, zoom >= MAX_ZOOM], [zoomOut, zoom <= MIN_ZOOM]]) {
      el?.classList.toggle('leaflet-disabled', off);
      el?.setAttribute('aria-disabled', String(off));
    }
  };
  zoomIn?.addEventListener('click', (e) => { e.preventDefault(); mapCtrl.map.zoomBy(1); });
  zoomOut?.addEventListener('click', (e) => { e.preventDefault(); mapCtrl.map.zoomBy(-1); });
  mapCtrl.map.on('zoomend', syncZoomButtons);
  syncZoomButtons();

  // The focused map owns arrow keys for panning and +/− for zooming.
  // Timeline stepping belongs to its own slider so both work by keyboard.
  mapEl.addEventListener('keydown', (e) => {
    if (e.target !== mapEl || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const pan = { ArrowLeft: [-80, 0], ArrowRight: [80, 0], ArrowUp: [0, -80], ArrowDown: [0, 80] }[e.key];
    if (pan) {
      e.preventDefault();
      mapCtrl.map.panBy(...pan);
    } else if (e.key === '+' || e.key === '=') {
      e.preventDefault();
      mapCtrl.map.zoomBy(1);
    } else if (e.key === '-' || e.key === '_') {
      e.preventDefault();
      mapCtrl.map.zoomBy(-1);
    }
  });
  updateLoading(70, 'Loading controls...');

  // Clamp an out-of-range ?date= into the covered window so a stale/typo'd
  // date opens to the nearest real frame instead of a blank overlay. Resolved
  // before the timeline exists, so the first frame requested is the one shown.
  // No date in the address: today, held inside the newest edition's span, so a
  // wrong device clock cannot open a historical date.
  const { min, max } = manifest.dateBounds;
  const t = dateParam ? new Date(dateParam).getTime() : NaN;
  const iso = isNaN(t) ? today : new Date(t).toISOString().slice(0, 10);
  const floor = isNaN(t) ? manifest.frames.at(-1) : min;
  const initialDate = floor && iso < floor ? floor : max && iso > max ? max : iso;

  timelineApp = new TimelineApp(mapCtrl, {
    frames: manifest.frames.map((date) => ({ date, id: Utils.formatDateId(date) })),
    dateBounds: manifest.dateBounds,
    coverage: manifest.coverage,
    initialDate
  });
  // An edition page paints its chart alone from the first frame, not after a
  // flash of the whole mosaic; the view was placed above.
  if (routeChart?.pm) mapCtrl.enterSolo({ name: routeIndex.names?.[0] || route.slug, bbox: null, crossesAM: true, ringClip: null }, routeChart, 1, { fit: false });

  // Layers-panel stats footer: era count is static; zoom and charts-in-view
  // update live (the latter from showFrame via #chartInfoEffective).
  const chartInfoTotal = $('chartInfoTotal');
  const chartInfoZoom = $('chartInfoZoom');
  if (chartInfoTotal) chartInfoTotal.textContent = manifest.eraCount.toLocaleString('en-US');

  // Update zoom level display
  const updateZoomDisplay = () => {
    if (chartInfoZoom) {
      // Trimmed of trailing zeros: "8", "8.25" — not "8.00".
      chartInfoZoom.textContent = parseFloat(mapCtrl.map.getZoom().toFixed(2)).toString();
    }
  };
  mapCtrl.map.on('zoomend', updateZoomDisplay);
  updateZoomDisplay(); // Initial value

  // Map credits; install.js adds the airspace sources while that layer is drawn.
  const credit = (airspace) => renderAttribution($('mapAttribution'), {
    basemap: manifest.hasBasemap,
    airfields: manifest.hasAirfields,
    airspace
  });
  credit([]);

  // A page parked in the back/forward cache (persisted) comes back alive;
  // only a real unload tears the viewer down.
  let torn = false;
  window.addEventListener('pagehide', (e) => {
    if (e.persisted || torn) return;
    torn = true;
    if (timelineApp.isPlaying) timelineApp.togglePlay();
    mapCtrl.destroy();
    dp.destroy();
    renderer.destroy();
  });

  // The map and the timeline are live and the first frame is requested:
  // hide the loading splash. Production holds "Ready!" for 300 ms; nothing is
  // still loading behind it here, so the map is shown at once.
  updateLoading(100, 'Ready!');
  hideSplash();

  let queuedPin = null;
  const rememberPin = e => { queuedPin = {latlng:{lat:e.lat,lng:e.lng},focus:false}; };
  const rememberEnter = e => {
    if (e.target === mapEl && e.key === 'Enter' && !e.altKey && !e.ctrlKey && !e.metaKey) {
      e.preventDefault(); queuedPin = {latlng:mapCtrl.map.getCenter(),focus:true};
    }
  };
  renderer.on('click', rememberPin);
  mapEl.addEventListener('keydown', rememberEnter);
  document.body.dataset.ready = 'true';
  // Keep layer controls actionable once their handlers are installed. Chart
  // navigation and the timeline are already live while the first tiles load.
  const layerButtons = [$('airfieldsBtn'), $('airspaceBtn')].filter(Boolean);
  layerButtons.forEach(button => { button.disabled = true; });
  const afterPaint = mapCtrl.painted ? Promise.resolve() : new Promise(resolve =>
    window.addEventListener('first-chart-paint', resolve, { once: true }));
  await afterPaint;
  if (torn) return;
  const later = run => window.requestIdleCallback ? requestIdleCallback(run, { timeout: 2000 }) : setTimeout(run, 0);
  later(() => { if (!torn) document.body.dataset.fonts = 'true'; });
  // Preserve the current chart and tile caches when the full archive arrives.
  later(() => { if (!torn) dp.loadArchive?.().catch(error => console.warn('Full archive index unavailable', error)); });

  let cards;
  try {
    cards = await import('./cards.js');
  } catch (error) {
    console.error('Viewer cards failed to load', error);
    Utils.toast('Part of the viewer failed to load. Reload to retry.', 6000);
    document.body.dataset.ready = 'true';
    return;
  }
  if (torn) return;
  // Everything after first paint is wired in the cards chunk (install.js).
  cards.install({ mapCtrl, timelineApp, dp, renderer, mapEl, manifest, urlParams, route, routeIndex, airportMatch, aside, credit,
    stopQueue: () => { renderer.off('click', rememberPin); mapEl.removeEventListener('keydown', rememberEnter); return queuedPin; } });

  // The offline shell is a convenience; a browser that refuses it still works.
  if ('serviceWorker' in navigator && !__STUBS__) {
    // Installation fetches the complete offline shell, including lazy modules.
    // Let the first map paint finish before those downloads start competing.
    const register = () => {
      const run = () => {
        // By the deploy base, not the document: an edition page at /sectionals/chart/<slug>/<date>
        // would otherwise look for sw.js in the chart's directory (a 404 on the beta, 2026-10-12).
        if (!torn) navigator.serviceWorker.register(`${__BASE__}sw.js`, { scope: __BASE__ })
          .catch((error) => console.warn('service worker unavailable', error));
      };
      if (window.requestIdleCallback) requestIdleCallback(run, { timeout: 2000 });
      else setTimeout(run, 0);
    };
    if (mapCtrl.painted) register();
    else window.addEventListener('first-chart-paint', register, { once: true });
  }

  layerButtons.forEach(button => { button.disabled = false; });
  document.body.dataset.controlsReady = 'true';
}

initApp().catch((error) => {
  console.error('Initialization failed', error);
  fail('Failed to load chart data. Check your connection and reload.');
});
