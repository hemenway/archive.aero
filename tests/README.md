# Regression coverage

Use Node.js 22 (the version used in CI). From the repository root:

```sh
npm ci
npx playwright install chromium webkit
npm test
```

On Linux, install browser system dependencies with
`npx playwright install --with-deps chromium webkit`.

## Suites

- `npm run check:frontend`: verifies vendor versions/SRI and generated module fingerprints.
- `npm run test:frontend`: checks legacy publishing-script compatibility and module regeneration.
- `npm run test:workers`: tile Worker HTTP contracts (exact range bytes, boundaries,
  suffix/open ranges, GET/HEAD, ETags, cache hits, republished objects, CORS and
  failure recovery), plus ATC routing, shell, facility filters, old location
  links, and selection-specific cache validators.
- `npm run test:browser`: desktop Chromium and mobile WebKit exercise the shipped
  viewer: metadata boot, CSV fallback, outage messaging, date/keyboard navigation,
  playback, pin/solo view, share-link restoration, the loading pill while chart
  tiles are in flight, and the lower-48 default view (no geolocation on load). It
  also runs the existing pixel-level flicker/stale-render guard against code
  extracted from `src/viewer.js`.
  Loading tests cover local/deferred dependencies, on-demand PapaParse, missing or
  slow scripts, the no-DecompressionStream fallback, and conditional asset requests.
- `npm run test:browser:site`: stages `_site/`, minifies it as the Pages deploy
  does, and reruns the browser suite with `index.html` and `assets/` served from it.

Browser tests serve the actual page, fingerprinted modules, styles and vendored
libraries on `127.0.0.1:4173`, preserving the page's integrity checks. The local
server emulates cache headers/ETags; it does not establish production cache policy.
Tiny valid PMTiles archives and metadata replace production
data; unexpected network requests fail the tests. No production archive,
credentials or deployment is needed. Clipboard writes are recorded in-page.

Worker tests use Node Request/Response with deterministic R2 and Cache API doubles,
not a Cloudflare runtime emulator. They do not establish production R2/edge-cache
behavior. Browser fixtures likewise do not validate the published archive catalog,
real chart imagery, CDN availability, or performance. Keep staging smoke checks for
those integration boundaries.

## Debugging and CI

The catalog's corner-GCP fit check (`scripts/dole_v2.py check-gcps`, which the
slicer also applies at load) has a standard-library suite, run in CI: synthetic
scans of known sheets, including the Boston 1953–70 corner error, plus a
PROJ cross-check of its projections that runs where GDAL is installed:

```sh
python3 -m unittest discover -s tests -p 'test_dole_gcp_fit.py' -v
```

The slicer tests (`test_slicer_*.py`) need GDAL ≥ 3.9 (`cutlineSRS`). CI runs
them, with the source-georeferencing suite, in the `pipeline` job, inside the
GDAL image the build server uses. The other Python suites need only
`tests/requirements.txt` and run in the main job.

The source-georeferencing suite uses GDAL and small temporary TIFF/JPG/ZIP
fixtures. It verifies the sidebar cannot hide plain scans behind a cutline or
CRS alone, world-file and ZIP-face handling, and metadata-cache invalidation:

```sh
~/venv/bin/python -m unittest discover -s tests -p 'test_georef_status.py' -v
```

Core probes run independently; three Flask/sidebar checks also run when the
intentionally gitignored local `scripts/1georef_toolv10.py` is installed.

The g2p dependency updater has a Python suite (standard library only), also run in CI:

```sh
python3 -m unittest discover -s tests -p 'test_geotiff2pmtiles_dependency.py' -v
```

It checks commit caching, switching to a new upstream revision while preserving
the binary used by an existing batch, and failure handling without stale fallback.
It does not download Go dependencies or convert production chart data.

```sh
npm run test:browser -- --project=chromium --headed
npx playwright show-report
```

Failures retain screenshots and traces under `test-results/` and an HTML report
under `playwright-report/`. The GitHub Actions regression workflow runs both suites
on pushes and pull requests and uploads those artifacts when it fails. To make
passing tests mandatory before merge, require the `regression` job in the
repository's branch protection settings.
