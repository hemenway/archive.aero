# Deployment and publishing

What is served from where, and what updates it. The runbook for the viewer's
releases is [`worklists/18_apex_cutover.md`](../worklists/18_apex_cutover.md);
hosting decisions are in [`next/HOSTING.md`](../next/HOSTING.md).

## What serves what

| URL | Served by | Updated by |
|---|---|---|
| `archive.aero/`, `/sectionals/…`, `/airports/…` | `archive-aero-site` Worker ([`next/site/wrangler.jsonc`](../next/site/wrangler.jsonc)): the built viewer as static assets, pages rendered by [`next/pages/worker.mjs`](../next/pages/worker.mjs) | `npm --prefix next run deploy:site`, by hand |
| `/about`, `/contribute`, `/sources`, root sitemap index, `/assets/` | GitHub Pages; the site Worker passes on every path its assets do not hold | A merge to `main` |
| `archive.aero/atc/*` | `worker-atc` Worker, from the `atc-site` R2 bucket | `cd worker-atc && npm run deploy` |
| `data.archive.aero/*` | `tiles` Worker ([`worker/`](../worker/)), from R2 | `cd worker && npx wrangler deploy` |

A merge to `main` therefore updates the Pages-hosted pages but not the viewer
at `/`. The viewer build is
`node next/build.mjs --base / --outdir next/site/dist` against a published
manifest. The Leaflet viewer (`index.html` + `src/`) is still the source the
`next/` shell's page and stylesheet are derived from, and remains the Pages
rollback copy: removing the Worker's route makes `/` the Pages page again.

## GitHub Pages

Pages uses the `Deploy site to GitHub Pages` Actions workflow
([`pages.yml`](../.github/workflows/pages.yml)). It publishes only `_site/`,
staged by `python3 scripts/build_pages.py` from
[`site-files.json`](../site-files.json) and the committed, fingerprinted
`assets/{boot,viewer,csv}.*.js` modules. The workflow then minifies those staged
modules with esbuild (`scripts/minify_site.mjs`); the committed copies stay
readable, and `npm run test:browser:site` runs the browser suite against the
minified artifact. `dates.csv` is the Leaflet viewer's public fallback inventory
(date and chart URL); operational CSVs are excluded.

Worklists, scripts, source trees, local catalogs, credentials, and repository
documentation are excluded from the site artifact. The GitHub repository is
public: tracked files and history remain accessible there. Adding a new published
file requires reviewing and updating the allowlist. Pages must use **GitHub
Actions** as its publishing source, not a branch root.

## Leaflet viewer: changes and dependencies

Edit `src/`, then run `npm run build:frontend` and commit the generated `assets/`
files with `index.html`. `npm run check:frontend` detects stale artifacts and checks
vendored bytes against the locked npm packages and the existing SRI hashes.
The metadata/airspace builders still accept `--update-html index.html`; they
update `src/viewer.js` and regenerate the module graph automatically (requires Node).

Leaflet 1.9.4 (including CSS/images), PMTiles 3.0.6, Protomaps Leaflet 5.0.0, and
PapaParse 5.4.1 are served from versioned `vendor/` paths. Reproduce them with
`npm ci && npm run vendor:frontend`. PapaParse loads only when the metadata bundle
cannot be used and the viewer needs `dates.csv`. Normal startup requests no unpkg
resources.

Content-hashed module URLs and versioned vendor URLs are safe to cache. `assets/`
holds the module set `index.html` references; a rebuild adds new hashes and does
not delete the previous ones, so keep the previous set through a deploy for
cached HTML and remove it afterwards. Actual cache headers are controlled by the
GitHub Pages/Cloudflare hosting, not a repository `_headers` file. Do not edit
vendored files or hashed outputs in place; see
[`vendor/README.md`](../vendor/README.md) for dependency update details.

## geotiff2pmtiles

The converter is an external CLI from
[pspoerri/geotiff2pmtiles](https://github.com/pspoerri/geotiff2pmtiles).
`slicer.py --chart-pmtiles ...` checks upstream `main` once at startup and
installs that commit with `CGO_ENABLED=1`, preserving lossy WebP quality 80.
Binaries and build provenance are cached by commit outside the project:
`~/Library/Caches/archive.aero/geotiff2pmtiles/` on macOS, or
`${XDG_CACHE_HOME:-~/.cache}/archive.aero/geotiff2pmtiles/` on Linux.
An existing build is reused; a missing or newer revision is downloaded and built.
The selected binary stays fixed throughout the batch. A failed
update stops the run rather than silently using stale code. Ordinary GeoTIFF-only
slicer runs do not fetch or build it. The build server pins its own commit and
patch in [`slicerd/Dockerfile`](../slicerd/Dockerfile).

Prerequisites: Git, Python 3, Go with automatic toolchain downloads enabled
(`GOTOOLCHAIN=auto`, Go's default), a C compiler, pkg-config, and libwebp.
On macOS: `brew install go pkg-config webp` plus the Xcode command-line tools.
Upstream's `go.mod` controls the required Go version.

For standalone mosaic conversion, resolve the current dependency once per batch:

```sh
g2p="$(python3 scripts/install_geotiff2pmtiles.py)" || exit 1
"$g2p" -format webp -quality 80 input.tif output.pmtiles
```

The installer also updates `bin/geotiff2pmtiles` inside that user cache for direct CLI use.
To rerun a specific build or work offline, pass
`--geotiff2pmtiles-bin /absolute/path/to/geotiff2pmtiles` to the slicer; this
explicit override skips the update. A development checkout is not required;
keep any checkout used for upstream contributions outside this project.

## Chart archives in R2

The viewer's archives are content-hashed and immutable
(`sectionals/<era>.<hash>.pmtiles`); a release publishes a new manifest that
names them. The permanent per-chart keys (`sectionals/chart/<slug>/<date>`) are
never renamed or deleted, and an improved build is republished in place under
the same key ([URI-POLICY.md](../URI-POLICY.md), covenant 7).

## ATC History collection

A dedicated Worker serves the collection from the `atc-site` R2 bucket under
`/atc/` and 301s every old atchistory.org URL to its preserved page. The
content (about 3.6 GB) lives only in R2 and the offline build tree, never in
this repository.

The facility-location browser is `worker-atc/src/facilities.js`: native state
dropdowns link to server-rendered city galleries. Its public metadata index
(303 locations, 993 entries) is generated from the preserved site with
`python3 scripts/atc_build_facilities.py`. After refreshing that index or
changing the rendered markup, increment `FACILITIES_VERSION` to invalidate HTML
cache entries and validators, then deploy `worker-atc`.
