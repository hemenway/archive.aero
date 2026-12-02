// Everything the viewer wires up once the first chart has painted: the cards
// (pin inspector, airfields, airspace, chart and airport views), the locate
// button, the shortcuts dialog, the share link and the timeline's hover tip.
// main.js is the first-paint path and is held to a byte budget (build.mjs), so
// code an existing control needs straight after paint lives here, in the lazy
// cards chunk; features that can wait for idle go in extras.js. Neither adds a
// line to main.js.
import { Utils } from './utils.js';
import { PinInspector } from './pin.js';
import { AirfieldsLayer } from './airfields.js';
import { AirspaceLayer } from './airspace.js';
import { ChartView } from './chartview.js';
import { AirportView } from './airportview.js';

const $ = (id) => document.getElementById(id);

// TimelineApp methods that no first frame needs. They are assigned onto the
// instance before anything else here runs: the cards call copyShareLink and
// updateShareUrl. Until this chunk arrives, ?, S and the share button do nothing.
const timelineMethods = {
  showShortcuts() {
    const overlay = document.getElementById('shortcutsOverlay');
    if (!overlay || overlay.classList.contains('visible')) return;
    this._shortcutsOpener = document.activeElement;
    if (this.isPlaying) this.togglePlay();
    this.hideAllPanels();
    overlay?.classList.add('visible');
    overlay?.setAttribute('aria-hidden', 'false');
    // Keep virtual and keyboard focus inside the modal. Save only elements
    // changed here so an existing inert state is never accidentally removed.
    this._shortcutsInerted = [];
    for (const child of document.body.children) {
      if (child === overlay || child.tagName === 'SCRIPT' || child.inert) continue;
      child.inert = true;
      this._shortcutsInerted.push(child);
    }
    // Move focus into the dialog so keyboard/AT users land on it (and can Esc).
    document.getElementById('closeShortcuts')?.focus();
  },

  hideShortcuts() {
    const overlay = document.getElementById('shortcutsOverlay');
    if (!overlay?.classList.contains('visible')) return;
    for (const child of this._shortcutsInerted || []) child.inert = false;
    this._shortcutsInerted = [];
    // Restore focus to whatever opened the dialog.
    if (this._shortcutsOpener && typeof this._shortcutsOpener.focus === 'function') {
      this._shortcutsOpener.focus();
    }
    this._shortcutsOpener = null;
    overlay.classList.remove('visible');
    overlay.setAttribute('aria-hidden', 'true');
  },

  updateShareUrl() {
    // In chart view the link is the edition page (the date is the chart's).
    if (this.chartView?.active) return this.chartView.shareUrl();
    const selectedDate = this.selectedDate || this.frames[this.currentIndex]?.date;
    const center = this.mapCtrl.map.getCenter();
    // The renderer zooms continuously; share at most two decimals ("8", "8.25").
    const zoom = parseFloat(this.mapCtrl.map.getZoom().toFixed(2));
    // Longitude back into ±180 for a view panned across the antimeridian.
    const lng = ((center.lng + 180) % 360 + 360) % 360 - 180;
    // The viewer's own address is the shell base: in chart view the pathname is the edition page.
    let url = `${window.location.origin}${__BASE__}?date=${selectedDate}&lat=${center.lat.toFixed(4)}&lng=${lng.toFixed(4)}&zoom=${zoom}`;
    const pin = this.pinInspector?.latlng;
    if (pin) url += `&pin=${pin.lat.toFixed(4)},${pin.lng.toFixed(4)}`;
    return url;
  },

  async copyShareLink(url = this.updateShareUrl()) {
    try {
      await navigator.clipboard.writeText(url);
      Utils.toast('Link copied');
    } catch (err) {
      // Clipboard API can be unavailable (insecure context, old browsers).
      try {
        const ta = document.createElement('textarea');
        ta.value = url;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        ta.setSelectionRange(0, ta.value.length);
        const ok = document.execCommand('copy');
        ta.remove();
        if (ok) {
          Utils.toast('Link copied');
        } else {
          window.prompt('Copy this link:', url);
        }
      } catch (fallbackErr) {
        window.prompt('Copy this link:', url);
      }
    }
  },
};

const wireShortcuts = (app) => {
  // Help button
  document.getElementById('helpBtn')?.addEventListener('click', () => {
    app.showShortcuts();
  });

  document.getElementById('closeShortcuts')?.addEventListener('click', () => {
    app.hideShortcuts();
  });

  document.getElementById('shortcutsOverlay')?.addEventListener('click', (e) => {
    if (e.target.id === 'shortcutsOverlay') {
      app.hideShortcuts();
    }
  });

  document.getElementById('shortcutsOverlay')?.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      app.hideShortcuts();
      return;
    }
    if (e.key !== 'Tab') return;
    const dialog = e.currentTarget.querySelector('[role="dialog"]');
    const focusable = Array.from(dialog?.querySelectorAll(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
    ) || []).filter(el => !el.hidden);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  });
};

const coverageTip = (app) => {
  const tip = app.ui.trackTip;
  const wrap = app.ui.track;
  // No coverage in the manifest: no heat strip, and nothing for the tip to say.
  if (!tip || !wrap || !app.coverageSegs) return;
  wrap.addEventListener('mousemove', (e) => {
    const r = wrap.getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    const t = app.minTime + pct * (app.maxTime - app.minTime);
    const [count, covPct] = app.coverageAt(t);
    const label = new Date(t).toLocaleDateString('en-US', { year: 'numeric', month: 'short' });
    tip.style.display = 'block';
    tip.style.left = `${pct * 100}%`;
    // Built as nodes rather than innerHTML: the page's CSP forbids nothing
    // here, but text stays text.
    const bold = document.createElement('b');
    bold.textContent = label;
    const cov = document.createElement('span');
    cov.className = 'tip-cov';
    cov.textContent = app.coverageText(count, covPct);
    tip.replaceChildren(bold, document.createElement('br'), cov);
  });
  wrap.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
};

export function install(ctx) {
  const { mapCtrl, timelineApp, dp, manifest, urlParams, route, routeIndex, airportMatch, aside } = ctx;
  Object.assign(timelineApp, timelineMethods);
  wireShortcuts(timelineApp);
  coverageTip(timelineApp);

  // Location Crosshair Button - Request User's Geolocation
  const locateBtn = $('locateBtn');
  locateBtn?.addEventListener('click', () => {
    if ('geolocation' in navigator) {
      navigator.geolocation.getCurrentPosition(
        (position) => {
          const lat = position.coords.latitude;
          const lng = position.coords.longitude;
          mapCtrl.map.flyTo([lat, lng], 10);
          Utils.toast('Centered on your location (GPS)');
        },
        () => {
          console.log('GPS failed, trying IP geolocation...');
          // Fallback to IP Geolocation, capped so a stalled service doesn't
          // leave the button looking dead with no feedback.
          Promise.race([
            fetch('https://get.geojs.io/v1/ip/geo.json').then(response => response.json()),
            new Promise((_, reject) => setTimeout(() => reject(new Error('ipgeo-timeout')), 4000))
          ])
            .then(data => {
              const lat = parseFloat(data.latitude);
              const lng = parseFloat(data.longitude);
              if (isNaN(lat) || isNaN(lng)) throw new Error('bad-ipgeo');
              mapCtrl.map.flyTo([lat, lng], 10);
              Utils.toast('Centered on your approximate location (IP)');
            })
            .catch(err => {
              console.error('IP Geolocation error:', err);
              Utils.toast('Unable to determine location');
            });
        },
        {
          enableHighAccuracy: true,
          timeout: 10000,
          maximumAge: 0
        }
      );
    } else {
      Utils.toast('Geolocation not supported by your browser');
    }
  });

  const pinInspector = new PinInspector(mapCtrl, timelineApp);
  // One chart alone, at its edition-page address (shares its module with the edition-page Worker).
  const chartView = new ChartView(mapCtrl, timelineApp, pinInspector, { base: __BASE__, chartsBase: __CHARTS_BASE__, site: __SITE_ORIGIN__ });
  timelineApp.chartView = chartView;
  pinInspector.chartView = chartView;
  const airportView = new AirportView(mapCtrl, timelineApp, chartView, pinInspector, { base: __BASE__, airportsBase: __AIRPORTS_BASE__, site: __SITE_ORIGIN__ });
  const queuedPin = ctx.stopQueue();
  // Exposed so updateShareUrl can encode the pin.
  timelineApp.pinInspector = pinInspector;

  // The address bar is a permalink of the view, as it was in the retired
  // viewer: most people share by copying it. Written through one 400 ms
  // debounce (Safari allows 100 history calls per 30 s) and always with
  // replaceState, so a pan is never a history entry or a counted pageview.
  // The hooks attach after the first frame, so a bare address stays bare until
  // the visitor moves the map, the timeline or the pin. A chart or airport
  // page keeps its own address.
  timelineApp.syncUrl = Utils.debounce(() => {
    if (chartView.active || airportView.active || timelineApp.isPlaying) return;
    try { history.replaceState(history.state, '', timelineApp.updateShareUrl()); } catch { /* file: origin or a rate limit */ }
  }, 400);
  mapCtrl.map.on('moveend', timelineApp.syncUrl);
  // Back out of a chart or airport view leaves the map where that view put it, under the address of the
  // view before: write the address of what is on screen. A no-op when Back lands on another chart or airport.
  window.addEventListener('popstate', () => timelineApp.syncUrl());
  const togglePlay = timelineApp.togglePlay.bind(timelineApp);
  timelineApp.togglePlay = function () { togglePlay(); if (!this.isPlaying) this.syncUrl(); };

  const airfieldsLayer = new AirfieldsLayer(mapCtrl, timelineApp);
  timelineApp.airfieldsLayer = airfieldsLayer;
  const airfieldsBtn = $('airfieldsBtn');
  const syncAirfieldsBtn = () => {
    airfieldsBtn?.setAttribute('aria-pressed', String(airfieldsLayer.enabled));
  };
  airfieldsBtn?.addEventListener('click', () => {
    airfieldsLayer.setEnabled(!airfieldsLayer.enabled);
    syncAirfieldsBtn();
  });
  syncAirfieldsBtn();
  const afChips = document.querySelectorAll('#afFilterRow .af-chip');
  const syncAfChips = () => {
    afChips.forEach((chip) => {
      const k = chip.dataset.afStatus;
      chip.setAttribute('aria-pressed', String(!!airfieldsLayer.statusFilter[k]));
    });
  };
  afChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      const k = chip.dataset.afStatus;
      airfieldsLayer.setStatusFilter(k, !airfieldsLayer.statusFilter[k]);
      syncAfChips();
    });
  });
  syncAfChips();

  const airspaceLayer = new AirspaceLayer(mapCtrl, timelineApp, { available: manifest.hasAirspace });
  timelineApp.airspaceLayer = airspaceLayer;
  const airspaceBtn = $('airspaceBtn');
  const syncAirspaceBtn = () => {
    airspaceBtn?.setAttribute('aria-pressed', String(airspaceLayer.enabled));
  };
  airspaceBtn?.addEventListener('click', () => {
    airspaceLayer.setEnabled(!airspaceLayer.enabled);
    syncAirspaceBtn();
  });
  syncAirspaceBtn();
  const asChips = document.querySelectorAll('#asFilterRow .af-chip');
  const syncAsChips = () => {
    asChips.forEach((chip) => {
      chip.setAttribute('aria-pressed', String(!!airspaceLayer.filter[chip.dataset.asKey]));
    });
  };
  asChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      const k = chip.dataset.asKey;
      airspaceLayer.setFilter(k, !airspaceLayer.filter[k]);
      syncAsChips();
    });
  });
  syncAsChips();

  // The airspace sources join the map credits while that layer is drawn.
  const updateAttribution = () => ctx.credit(airspaceLayer.enabled ? dp.airspaceCredits() : []);
  airspaceLayer.onStateChange = updateAttribution;
  updateAttribution();

  // Restore a shared pin (the one case where the chart inventory loads at
  // boot rather than on a click).
  const pinParam = urlParams.get('pin');
  if (route) {
    chartView.openRoute(route, { push: false, index: routeIndex, fit: false }).then(ok => { if (!ok) Utils.toast('That chart is not in the archive'); });
  } else if (airportMatch) {
    airportView.open({ ident: airportMatch[1] }, { fit: !aside.lat }).then(ok => { if (!ok) Utils.toast('That airport page is not in the archive'); });
  } else if (queuedPin) pinInspector.setPin(queuedPin.latlng, queuedPin.focus);
  else if (pinParam) {
    const [pinLat, pinLng] = pinParam.split(',').map(parseFloat);
    if (!isNaN(pinLat) && !isNaN(pinLng) && Math.abs(pinLat) <= 90) {
      pinInspector.setPin({ lat: pinLat, lng: pinLng });
    }
  }

  // Follow frame changes: pin list and airfield dots track the timeline.
  const originalUpdate = timelineApp.update.bind(timelineApp);
  timelineApp.update = function (index, lazy, selectedDateOverride) {
    originalUpdate(index, lazy, selectedDateOverride);
    airportView.onDateChange();
    const displayDate = this.selectedDate || this.frames[index]?.date;
    // A pinned list ranks charts in effect on the selected date, so it
    // follows the timeline (debounced for scrubbing).
    pinInspector.refreshDebounced();
    // Airfield dots follow the same timeline (debounced internally).
    if (displayDate) airfieldsLayer.onDateChanged(displayDate);
    // Airspace repaints its resident tiles for the new date.
    if (displayDate) airspaceLayer.onDateChanged(displayDate);
    this.syncUrl();
  };
  const initialDisplayDate = timelineApp.selectedDate || timelineApp.frames[timelineApp.currentIndex]?.date;
  airfieldsLayer.init(initialDisplayDate);
  airspaceLayer.init(initialDisplayDate);

  // Features that can wait for an idle moment (the first-visit card, search).
  const extras = () => import('./extras.js')
    .then(m => m.installExtras({ ...ctx, pinInspector, chartView, airportView, airfieldsLayer, airspaceLayer }))
    .catch(error => console.warn('Viewer extras failed to load', error));
  if (window.requestIdleCallback) requestIdleCallback(extras, { timeout: 2000 });
  else setTimeout(extras, 0);
}
