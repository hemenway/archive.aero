import { test as base, expect } from '@playwright/test';
// Fail every test on unexpected requests and uncaught application errors.
const shellFile = /^\/next\/(?:index\.html|sw\.js|(?:app|chunk|worker)\.[\w-]+\.js|styles\.[\w-]+\.css|fonts\/barlow-\d+\.[\w-]+\.woff2|(?:manifest|startup|places)\.[\w-]+\.json|startup\/\d{4}\.[\w-]+\.json|charts\.[\w-]+\/[a-z0-9_]+\.json|airports\.[\w-]+\/[a-z0-9]+\.json|sectionals\/chart\/[a-z0-9_]+\/\d{4}-\d{2}-\d{2}|airports\/[a-z0-9]{3,4}|sectionals\/(?:chart\/[a-z0-9_]+)?|airports\/)?$/;
export const test = base.extend({
  guard: [async ({ page, context }, use) => {
    const errors = [], unexpected = [], requests = [], allowed = new Set();
    const attach = async target => {
      target.on('pageerror', e => errors.push(e.message));

      await target.addInitScript(() => {
        window.__geoCalls = 0;
        Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: async text => window.__copied = text } });
        Object.defineProperty(navigator, 'geolocation', { configurable: true, value: { getCurrentPosition(ok, fail) { window.__geoCalls++; fail(new Error('GPS denied')); } } });
      });
    };
    const own = url => url.origin === 'http://127.0.0.1:4183' && (url.pathname.startsWith('/next/t/') || shellFile.test(url.pathname));
    await attach(page); context.on('page', target => attach(target));
    context.on('request', req => { const url = new URL(req.url()); requests.push(url.href); if (url.protocol === 'blob:' || url.protocol === 'data:' || url.hostname === 'plausible.io' && url.pathname.startsWith('/js/') || allowed.has(url.href)) return; if (!own(url)) unexpected.push(url.href); });
    await context.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.hostname === 'plausible.io' && url.pathname.startsWith('/js/')) return route.fulfill({ contentType: 'application/javascript', body: '' });
      if (url.protocol === 'blob:' || url.protocol === 'data:') return route.continue();
      if (own(url)) return route.continue();
      unexpected.push(url.href); return route.abort();
    });
    await use({ errors, unexpected, requests, allowed });
    expect(errors).toEqual([]); expect(unexpected).toEqual([]);
  }, { auto: true }]
});
export { expect };
export const view = './?date=1960-01-01&lat=32.7767&lng=-96.7970&zoom=10';
export async function ready(page, url = view) {
  await page.goto(url); await expect(page.locator('body')).toHaveAttribute('data-ready', 'true');
  await expect(page.locator('body')).toHaveClass(/painted/);
  await expect(page.locator('body')).toHaveAttribute('data-controls-ready', 'true');
  // The splash is the error surface: once the viewer is up it is gone.
  await expect(page.locator('#loadingSplash')).toBeHidden();
}
// The second lazy chunk (app/extras.js) installs on idle, after the cards.
export async function readyExtras(page, url = view) {
  await ready(page, url);
  await expect(page.locator('body')).toHaveAttribute('data-extras-ready', 'true');
}
// Resize and make sure the page is laid out at that size. With isMobile on, Linux
// WebKit (CI) lays out at the size before this one until another resize arrives:
// innerWidth is new, the layout and its media queries are not. One more pixel of
// height brings the layout to the size asked for.
export async function resize(page, size) {
  const laidOut = () => page.evaluate(() => ({ width: document.documentElement.clientWidth, height: document.documentElement.clientHeight }));
  await page.setViewportSize(size);
  const now = await laidOut();
  if (now.width !== size.width || now.height !== size.height) await page.setViewportSize({ ...size, height: size.height + 1 });
  await expect.poll(laidOut, `layout at ${size.width}x${size.height}`).toEqual(size);
}
