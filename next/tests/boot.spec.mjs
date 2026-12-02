import { readFile } from 'node:fs/promises';
import { test, expect, ready, readyExtras, view } from './fixtures.mjs';
test('boot requests are bounded, early requests adopted, fonts self-hosted, size budgets', async ({ page, guard }) => {
  await page.addInitScript(() => { window.addEventListener('first-chart-paint', () => { window.__paintResources = performance.getEntriesByType('resource').map(r => r.name); }); });
  await ready(page, './');
  const resources = await page.evaluate(() => window.__paintResources);
  expect(resources.length).toBeLessThanOrEqual(50);
  const tiles = guard.requests.filter(u => u.includes('/t/')); expect(new Set(tiles).size).toBe(tiles.length);
  expect(guard.requests.some(u => /fonts\.(googleapis|gstatic)\.com|unpkg|cdnjs/.test(u))).toBe(false);
  await expect(page.locator('link[rel=preload][as=fetch]')).toHaveAttribute('crossorigin', '');
  expect(await page.locator('link[rel=modulepreload]').count()).toBeGreaterThanOrEqual(1);
  const budget = JSON.parse(await readFile(new URL('../dist/budgets.json', import.meta.url)));
  for (const [name, max] of Object.entries(budget.limits)) expect(budget.bytes[name]).toBeLessThanOrEqual(max);
  expect(budget.bytes.inlineBoot).toBeLessThanOrEqual(1536);
});
test('the splash shows progress, then leaves; the page is the production page', async ({ page }) => {
  await ready(page);
  await expect(page.locator('#loadingStatus')).toHaveText('Ready!');
  await expect(page.locator('.header-bar .site-logo')).toContainText('archive.aero');
  await expect(page.locator('#toolsBtn .tools-btn-label')).toHaveText('Layers');
  await expect(page.locator('.leaflet-top.leaflet-right #toolsControl')).toHaveCount(1);
  await expect(page.locator('.ctl-col .leaflet-control-zoom + #utilRail')).toHaveCount(1);
  expect(await page.locator('svg').count()).toBeGreaterThanOrEqual(12);
  // Barlow is served by this origin, not a font CDN.
  // Fonts activate on idle after first paint; fonts.ready can resolve before that.
  await expect(page.locator('body')).toHaveAttribute('data-fonts', 'true');
  expect(await page.evaluate(async () => { await document.fonts.ready; return getComputedStyle(document.querySelector('.site-logo')).fontFamily; })).toContain('Barlow');
});
test('manifest failure leaves the splash up with an actionable message', async ({ page }) => {
  await page.route('**/manifest.*.json', route => route.fulfill({ status: 503, body: '' }));
  await page.goto(view); await expect(page.locator('#loadingStatus')).toHaveText('Failed to load chart data. Check your connection and reload.');
  await expect(page.locator('#loadingSplash')).toBeVisible(); await expect(page.locator('#loader')).toBeHidden();
});
test('renderer unsupported error names WebGL2 and links to the About page', async ({ page }) => {
  await page.addInitScript(() => { const get = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function(type, ...args) { return this.id === 'mapCanvas' ? null : get.call(this, type, ...args); }; });
  await page.goto(view); await expect(page.locator('#loadingStatus')).toContainText('needs WebGL2'); await expect(page.locator('#loadingStatus a')).toHaveAttribute('href', '/about');
  await expect(page.locator('#loadingSplash')).toBeVisible();
});
test('worker failure brings the splash back with the reason and stops playback', async ({ page }) => {
  await page.addInitScript(() => { const Original = window.Worker; window.Worker = class extends Original { constructor(...args) { super(...args); window.__failWorker = () => this.dispatchEvent(new ErrorEvent('error', { message: 'fixture worker failed', cancelable: true })); } }; });
  await page.goto(view); await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  await page.locator('#playBtn').click(); await expect(page.locator('#playBtn')).toHaveAttribute('aria-label', 'Pause animation');
  await page.evaluate(() => window.__failWorker());
  await expect(page.locator('#loadingStatus')).toHaveText('The chart viewer stopped working. Reload the page to continue.');
  await expect(page.locator('#loadingSplash')).toBeVisible(); await expect(page.locator('#loader')).toBeHidden();
  await expect(page.locator('#playBtn')).toHaveAttribute('aria-label', 'Play animation');
});
test('100 ms loading grace and playback readiness gate', async ({ page }) => {
  await page.clock.install(); await page.clock.pauseAt(new Date());
  let release; const gate = new Promise(resolve => release = resolve);
  await page.route('**/t/**', async route => { await gate; await route.fallback(); });
  await page.goto(view); await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  await page.clock.runFor(99); await expect(page.locator('#loader')).toBeHidden();
  await page.clock.runFor(1); await expect(page.locator('#loader')).toBeVisible(); await expect(page.locator('#loader')).toHaveText('Loading charts');
  await page.locator('#playBtn').click(); await page.clock.runFor(2100); await expect(page.locator('#timeSelect')).toHaveValue('1960-01-01');
  release(); await expect(page.locator('#loader')).toBeHidden(); await page.locator('#playBtn').click();
});
test('warning banner follows its 1.5 to 8 second window', async ({ page }) => {
  // The window is timed from boot. A ticking clock let a slow (CI WebKit)
  // boot run into it before the first assertion, so time stands still until
  // the test moves it.
  await page.clock.install(); await page.clock.pauseAt(new Date());
  await page.goto(view); await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  const banner = page.locator('#warningOverlay');
  await page.clock.runFor(1499); await expect(banner).not.toHaveClass(/visible/);
  await page.clock.runFor(1); await expect(banner).toHaveClass(/visible/);
  await page.clock.runFor(6499); await expect(banner).toHaveClass(/visible/);
  await page.clock.runFor(1); await expect(banner).not.toHaveClass(/visible/);
});
test('the address bar is a permalink of the view once the visitor moves something', async ({ page }) => {
  await page.addInitScript(() => { window.__replaced = 0; const replace = history.replaceState.bind(history); history.replaceState = (...args) => { window.__replaced++; return replace(...args); }; });
  // A bare address stays bare: nothing writes it before an interaction.
  await ready(page, './'); const bare = page.url(); await page.waitForTimeout(1000); expect(page.url()).toBe(bare);
  await page.locator('#map').focus(); await page.keyboard.press('ArrowRight');
  await expect.poll(() => page.url()).toMatch(/\/next\/\?date=1970-12-31&lat=-?\d+\.\d{4}&lng=-?\d+\.\d{4}&zoom=[\d.]+$/);
  // Six date changes in one task are one debounced write, of the last date.
  const writes = await page.evaluate(() => window.__replaced);
  await page.evaluate(() => { const field = document.getElementById('timeSelect'); for (let i = 0; i < 6; i++) { field.value = i % 2 ? '1960-01-01' : '1950-01-01'; field.dispatchEvent(new Event('change', { bubbles: true })); } });
  await expect.poll(() => page.url()).toContain('date=1960-01-01'); expect(await page.evaluate(() => window.__replaced)).toBe(writes + 1);
  // The pin joins the address and leaves it again.
  await page.keyboard.press('Enter'); await expect.poll(() => page.url()).toMatch(/&pin=-?\d+\.\d{4},-?\d+\.\d{4}$/);
  await page.locator('#pinClose').click(); await expect.poll(() => page.url()).not.toContain('pin=');
  // Share copies the same permalink the address shows.
  await page.locator('#shareBtn').click(); await expect.poll(() => page.evaluate(() => window.__copied)).toContain('date=1960-01-01');
  await expect(page.locator('#toast')).toHaveText('Link copied'); await expect(page.locator('#toast')).toHaveClass(/visible/);
  await expect.poll(() => page.url()).toBe(await page.evaluate(() => window.__copied));
  // Reloading the address returns to the same view.
  const shared = page.url(); await ready(page, shared); await expect(page.locator('#timeSelect')).toHaveValue('1960-01-01');
});
test('a chart or airport address is not rewritten by a pan', async ({ page }) => {
  for (const address of ['/next/airports/ktst', '/next/sectionals/chart/test_dallas/1960-01-01']) {
    await ready(page, address); await expect(page.locator('#chartView')).toBeVisible();
    await page.locator('#map').focus(); await page.keyboard.press('ArrowRight'); await page.waitForTimeout(700);
    expect(new URL(page.url()).pathname).toBe(address); expect(new URL(page.url()).search).toBe('');
  }
});
test('first-visit card: only on the bare address, until it is used or closed', async ({ page }) => {
  await readyExtras(page, './'); const card = page.locator('#welcome');
  await expect(card).toBeVisible(); await expect(card).toContainText('Nearly a century of U.S. aeronautical charts');
  // It sits above the timeline and covers neither the map centre nor the rail.
  const box = await card.boundingBox(), size = page.viewportSize(), rail = await page.locator('#utilRail').boundingBox(), controls = await page.locator('.controls-card').boundingBox();
  expect(box.y + box.height).toBeLessThanOrEqual(controls.y); expect(box.y).toBeGreaterThan(size.height / 2);
  expect(box.x + box.width < rail.x || box.y > rail.y + rail.height).toBe(true);
  // The Layers panel opens inside the map, under the card's layer: the card steps aside while it is open.
  await page.locator('#toolsBtn').click(); await expect(page.locator('#toolsControl')).toHaveClass(/open/); await expect(card).toBeHidden();
  await page.locator('#toolsBtn').click(); await expect(page.locator('#toolsControl')).not.toHaveClass(/open/); await expect(card).toBeVisible();
  // A start link is handled in place: date, camera, address; the card goes and stays gone.
  await card.getByRole('link', { name: 'New York, 1950' }).click();
  await expect(card).toBeHidden(); await expect(page.locator('#timeSelect')).toHaveValue('1950-06-01');
  await expect.poll(() => page.url()).toMatch(/date=1950-06-01&lat=40\.7000&lng=-74\.0000&zoom=10$/);
  await readyExtras(page, './'); await expect(card).toBeHidden();
  // A link to a view never shows it.
  await page.evaluate(() => localStorage.clear()); await readyExtras(page, './?date=1960-01-01'); await expect(card).toBeHidden();
  // Using the timeline dismisses it too.
  await readyExtras(page, './'); await expect(card).toBeVisible(); await page.locator('#nextBtn').click(); await expect(card).toBeHidden();
  await readyExtras(page, './'); await expect(card).toBeHidden();
});
test('first-visit card closes without storage', async ({ page }) => {
  await page.addInitScript(() => { Object.defineProperty(window, 'localStorage', { get() { throw new Error('Storage unavailable'); } }); });
  await readyExtras(page, './'); const card = page.locator('#welcome'); await expect(card).toBeVisible();
  // By keyboard: focus was inside the card, so it goes to the map (Safari does not focus a clicked button).
  await page.locator('#welcomeClose').focus(); await page.keyboard.press('Enter'); await expect(card).toBeHidden(); await expect(page.locator('#map')).toBeFocused();
  await page.reload(); await expect(page.locator('body')).toHaveAttribute('data-extras-ready', 'true'); await expect(card).toBeVisible(); await card.locator('#welcomeClose').click(); await expect(card).toBeHidden();
});
test('a failing tile degrades the view instead of ending it', async ({ page }) => {
  const warnings = []; page.on('console', message => { if (message.type() === 'warning') warnings.push(message.text()); });
  let failed = false;
  await page.route('**/t/sectionals/**', route => { if (failed) return route.fallback(); failed = true; return route.fulfill({ status: 404, body: '' }); });
  await ready(page); await expect(page.locator('#toast')).toHaveText('Some chart data failed to load — showing base map only');
  expect(warnings.some(text => /Tile unavailable/.test(text))).toBe(true);
});
test('header rules are scoped to the deployed base, never the whole origin', async () => {
  const headers = await readFile(new URL('../dist/_headers', import.meta.url), 'utf8');
  expect(headers.startsWith('/next/*\n')).toBe(true); expect(headers).not.toMatch(/^\/\*$/m);
  expect(headers).toContain('/next/sw.js\n  Cache-Control: no-cache');
  const budget = JSON.parse(await readFile(new URL('../dist/budgets.json', import.meta.url))); expect(budget.base).toBe('/next/');
});
test('the map is revealed when no chart can paint: outside coverage, or every tile failing', async ({ page }) => {
  await page.goto('./?date=1960-01-01&lat=0&lng=0&zoom=8'); await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  await expect(page.locator('body')).toHaveClass(/painted/); await expect(page.locator('#mapCanvas')).toHaveCSS('opacity', '1');
  await page.route('**/t/sectionals/**', route => route.fulfill({ status: 404, body: '' }));
  await page.goto(view); await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  await expect(page.locator('body')).toHaveClass(/painted/); await expect(page.locator('#loadingSplash')).toBeHidden();
});
