# archive.aero

**Nearly a century of U.S. aeronautical charts on one map, with a timeline you can scrub.**

[![archive.aero: historical sectional charts on a timeline](social-card.jpg)](https://archive.aero)

[![Live site](https://img.shields.io/badge/live-archive.aero-1f6feb)](https://archive.aero)
[![Regression tests](https://github.com/hemenway/archive.aero/actions/workflows/regression.yml/badge.svg)](https://github.com/hemenway/archive.aero/actions/workflows/regression.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[archive.aero](https://archive.aero) is a free viewer for historical FAA VFR
charts: more than 7,000 chart editions, from the airway strip charts of 1930 to
the edition in effect today. Each scan is georeferenced, trimmed of its paper
collar, mosaicked with its neighbours and tiled, so any date since 1930 is a
seamless map of the country as pilots saw it then. Every edition also has its own
permanent page, such as
[/sectionals/chart/seattle_wa/1934-09-01](https://archive.aero/sectionals/chart/seattle_wa/1934-09-01).

Every chart on the site is a historical scan. **Never use it for navigation.**

How it works, for readers rather than developers: [archive.aero/about](https://archive.aero/about).

## What is in this repository

Everything except the charts themselves: the viewer, the Workers that serve it,
and the pipeline that turns a scan into tiles.

| Part | Where | What it is |
|---|---|---|
| WebGL2 renderer | [`next/renderer/`](next/renderer/) | Dependency-free map renderer: GLSL shaders, a GPU texture pool, stencil-buffer clip rings, atomic date swaps |
| Data plane | [`next/dataplane/`](next/dataplane/) | Web Worker that plans, fetches, caches and decodes tiles, with its own vector-tile parser |
| Viewer app | [`next/app/`](next/app/), [`next/build.mjs`](next/build.mjs) | Timeline, search, pin inspector, chart view; esbuild bundle with size budgets and a generated CSP |
| Site Worker | [`next/pages/`](next/pages/) | Renders edition pages, airport pages, hub pages and share cards at the edge, in front of the static shell |
| Tiles Worker | [`worker/`](worker/) | Serves tiles and byte ranges out of PMTiles archives in R2 with its own PMTiles reader, caching and sampled analytics |
| Chart pipeline | [`scripts/slicer.py`](scripts/slicer.py), [`scripts/`](scripts/) | GDAL: georeference, crop, warp to Web Mercator, mosaic one GeoTIFF per edition date |
| Build server | [`slicerd/`](slicerd/) | Containerized job queue (REST + MCP) that runs the pipeline on a home server and publishes to R2 |
| ATC History | [`worker-atc/`](worker-atc/) | Serves the preserved atchistory.org collection under `/atc/` |
| URL covenant | [`URI-POLICY.md`](URI-POLICY.md) | The rules every published URL follows, so links to the archive keep working |

## Architecture

```mermaid
flowchart LR
    subgraph Pipeline
        A["Chart scans<br/>National Archives, FAA,<br/>donated paper"] --> B["Georeferencing<br/>corner control points<br/>per sheet"]
        B --> C["slicer.py (GDAL)<br/>crop, warp, mosaic<br/>run by slicerd"]
        C --> D["geotiff2pmtiles<br/>WebP tiles in one<br/>PMTiles file per date"]
    end
    D --> E["Cloudflare R2<br/>content-hashed,<br/>immutable archives"]
    subgraph Edge
        E --> F["tiles Worker<br/>tile + range reads,<br/>cache, analytics"]
        G["site Worker<br/>edition, airport and<br/>hub pages"]
    end
    subgraph Browser
        F --> H["Data plane<br/>(Web Worker)<br/>plan, fetch, decode"]
        H --> I["WebGL2 renderer<br/>textures, clip rings,<br/>atomic swaps"]
        G --> J["Viewer app<br/>timeline, search,<br/>pin inspector"]
        J --> H
        J --> I
    end
```

### Viewer ([`next/`](next/))

The viewer is three modules behind a written contract
([`next/CONTRACT.md`](next/CONTRACT.md)), each testable on its own. No framework,
no map library.

- **Renderer** ([`next/renderer/`](next/renderer/)). A WebGL2 renderer with no
  dependencies. Chart tiles live in a pooled texture array with a cap on uploads
  per frame. A date change is staged per screen cell and swapped in one frame
  once every tile for the new date is on the GPU, so scrubbing the timeline never
  flashes the basemap or mixes two dates. Overlapping charts are trimmed to their
  neatlines with even/odd stencil masks, blending is premultiplied throughout, and
  a lost GL context is restored. Design notes and measurements:
  [`next/renderer/NOTES.md`](next/renderer/NOTES.md).
- **Data plane** ([`next/dataplane/`](next/dataplane/)). Runs in a Web Worker.
  It turns the camera and date into a draw plan, schedules requests by distance
  from the view centre, keeps an LRU of encoded tiles, decodes to `ImageBitmap`
  off the main thread and transfers the result. Airspace arrives as Mapbox
  vector tiles, read by a parser written here. Startup uses a small index with one
  manifest shard per year, and requests the page fired before the Worker existed
  are handed over rather than repeated. Falls back to the main thread where
  Workers or Worker-side decoding are missing.
  [`next/dataplane/NOTES.md`](next/dataplane/NOTES.md).
- **App** ([`next/app/`](next/app/)). The timeline, place and airport search,
  the pin inspector (which charts cover this point, and when), the single-chart
  view, permalinks in the address bar, keyboard controls and a service worker
  for the shell. [`next/build.mjs`](next/build.mjs) bundles it with esbuild,
  fingerprints every file, writes the Content-Security-Policy and fails the
  build when a size budget is exceeded.

### Edge ([`next/pages/`](next/pages/), [`worker/`](worker/), [`worker-atc/`](worker-atc/))

No application server and no database. Three Cloudflare Workers:

- **Site Worker** ([`next/pages/worker.mjs`](next/pages/worker.mjs)) runs in
  front of the static shell. It renders an indexable page for every chart
  edition, for airports and for the hub pages that list them, with canonical
  links, structured data and a share card each, and passes every other path to
  the static assets.
- **Tiles Worker** ([`worker/`](worker/)) serves single tiles and byte ranges
  out of the PMTiles archives in R2, with a dependency-free PMTiles v3 reader.
  Archives are multi-gigabyte, so it reads them in cached 1 MiB blocks, coalesces
  concurrent reads of the same block and logs sampled tile reads and every
  failure to Analytics Engine.
  [`worker/README.md`](worker/README.md).
- **ATC Worker** ([`worker-atc/`](worker-atc/)) serves the
  [Air Traffic Control History collection](https://archive.aero/atc/), the
  atchistory.org archive of FAA Flight Service Station history, as a static
  site from R2, and redirects every old atchistory.org URL to its preserved page.

Archive keys are content-hashed and never overwritten, so everything is
cacheable forever and a release is a new manifest. Page URLs are permanent by
policy: [`URI-POLICY.md`](URI-POLICY.md) is the covenant every new URL space
has to follow.

### Pipeline ([`scripts/`](scripts/), [`slicerd/`](slicerd/))

- **[`scripts/slicer.py`](scripts/slicer.py)** takes the catalog of scans and,
  for each edition date, georeferences every sheet in effect from its corner
  control points, crops the collar along a cutline, warps to Web Mercator with
  Lanczos resampling and mosaics the sheets into one GeoTIFF aligned to the tile
  grid. It copes with what ninety years of scans contain: PDFs named `.tif`,
  16-bit sources, folded and overscanned sheets and charts across the
  antimeridian. Control points are checked for
  mirrored or crossed corners and for affine-fit residual before any warp.
- **geotiff2pmtiles** ([pspoerri/geotiff2pmtiles](https://github.com/pspoerri/geotiff2pmtiles),
  Go) converts each mosaic to a [PMTiles](https://github.com/protomaps/PMTiles)
  archive of WebP tiles. A run-length defect found while building this archive
  was fixed upstream in [PR #49](https://github.com/pspoerri/geotiff2pmtiles/pull/49).
  [`scripts/install_geotiff2pmtiles.py`](scripts/install_geotiff2pmtiles.py)
  pins and builds it; see [docs/deployment.md](docs/deployment.md#geotiff2pmtiles).
- **[`slicerd/`](slicerd/)** is the build server: a Docker image with GDAL, the
  converter and rclone behind a small job controller with a REST API and an MCP
  endpoint. It queues slice, convert, verify and upload jobs in lanes, reads the
  source scans through a read-only overlay so originals are never modified,
  checks every archive's pixel alignment before upload and can hand work to a
  second machine. [`slicerd/README.md`](slicerd/README.md).
- Around those: sibling-based georeference inference, the vector basemap and
  class-airspace overlay builds, and the manifest and overlay builders for the
  viewer, all in [`scripts/`](scripts/).

The chart catalog and the scans are not in this repository.

## Local development and testing

Node.js 22 and Python 3.

```sh
npm ci
npx playwright install chromium webkit

npm run build:next        # build the viewer against fixture data
node next/server.mjs      # http://127.0.0.1:4183/next/

npm test                  # everything CI runs on the Node side
```

`npm test` runs the Worker suites, the data plane and page-renderer unit tests,
and the browser suites (Chromium, WebKit and mobile WebKit) against fixture
archives; a test fails on any request it did not expect. More targeted:

| Command | Covers |
|---|---|
| `npm run test:dataplane` | Planner, scheduler, LRU, PMTiles and vector-tile parsing |
| `npm run test:pages` | Edition, airport and hub page rendering; site Worker routing |
| `npm run test:workers` | Tiles Worker HTTP contract (ranges, ETags, cache, failures); ATC routing |
| `npm run test:renderer` | WebGL2 renderer in Chromium and mobile WebKit |
| `npm run test:next` | The built viewer end to end on fixture data |
| `python3 -m unittest discover -s tests` | Pipeline and build scripts; `pip install -r tests/requirements.txt` first, and the slicer tests need GDAL 3.9 or newer |

CI ([`regression.yml`](.github/workflows/regression.yml)) runs `npm test` and
the Python suites on every push, the GDAL ones in the GDAL image the build
server is built from. The renderer suite is run locally, not in CI.
[`tests/README.md`](tests/README.md) says what each suite does and does not prove.

## Repository map

| Path | Contents |
|---|---|
| [`next/`](next/) | The viewer at archive.aero: renderer, data plane, app, build, site Worker |
| [`worker/`](worker/) | Tiles Worker for `data.archive.aero` |
| [`worker-atc/`](worker-atc/) | Worker for the `/atc/` collection |
| [`slicerd/`](slicerd/) | Build server image, job controller and its command-line client |
| [`scripts/`](scripts/) | Chart pipeline, catalog loader, data builders, publishing and analytics tools |
| [`shapefiles/`](shapefiles/) | Cutlines: one outline per chart sheet format |
| [`tests/`](tests/) | Python suites and browser tests for the static pages |
| [`about.html`](about.html), [`contribute.html`](contribute.html), [`sources.html`](sources.html) | Static pages, published by GitHub Pages |
| [`index.html`](index.html), [`src/`](src/), [`assets/`](assets/), [`vendor/`](vendor/) | The earlier Leaflet viewer: the source the current shell's page and stylesheet are derived from, and the rollback copy |
| [`worklists/`](worklists/) | Working notes: audits, runbooks and release records |
| [`docs/`](docs/) | Deployment and publishing |

## Deployment

The viewer and the Workers deploy with Wrangler; the static pages deploy to
GitHub Pages from an allowlist. Details, including what a merge to `main` does
and does not update: [docs/deployment.md](docs/deployment.md).

## Data sources

Historical charts are digitized scans held by the
[U.S. National Archives](https://catalog.archives.gov/) (Record Group 237,
Records of the Federal Aviation Administration), plus paper charts donated and
scanned for the project. Current editions come from FAA digital products. Full attribution and
licensing: [archive.aero/sources](https://archive.aero/sources). To offer
charts: [archive.aero/contribute](https://archive.aero/contribute).

## License

Original archive.aero software and associated documentation are licensed under
the [MIT License](LICENSE), including the frontend, Workers, and processing
scripts. Archived charts, scans, photographs, source datasets, and other
third-party content are not relicensed by this grant; their rights and source
terms remain applicable. See [Sources & Attribution](https://archive.aero/sources).
Vendored libraries retain their own licenses and
[third-party notices](vendor/THIRD_PARTY_LICENSES.txt).

## Roadmap

- More Terminal Area and World Aeronautical Charts alongside the Sectionals
- Historical charts from outside the United States
- Keep the site free: if hosting costs ever demand it, aviation sponsorships
  before paywalls

## About

Built and maintained by [Ryan Hemenway](https://ryanhemenway.com), a private
pilot who wanted a "ForeFlight Time Machine" and decided to build one. If the
project is useful to you, you can
[support it here](https://buymeacoffee.com/ryanhemenway).
