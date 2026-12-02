# archive.aero URI policy

Adopted 2026-08-21. Framework: W3C **"Cool URIs don't change"**
(<https://www.w3.org/Provider/Style/URI>) — the doctrine already applied to the
ATC collection's canonical space (worklist 08 §A3) and to the per-chart PMTiles
keys, promoted here to site law.

**An intentionally published public URI works forever.** Improvements overwrite content at the
same address; they never move it. Every workstream that mints URLs — generated
pages, new collections, redirects — follows this file.

## The covenant

1. **One canonical form per resource,** `https` + apex host only
   (`https://archive.aero/…`); `www` and `http` are permanent 301s to it.
2. **Documents are extensionless with no trailing slash** (`/about`). `.html`
   names the server's technology, not the resource; the `.html` spellings are
   permanent 301 aliases, never the canonical. Format extensions on real files
   (`.pdf`, `.jpg`, `.xls`) stay — they name the artifact's format.
3. **Collections are one short top-level prefix with a trailing slash**
   (`/atc/`, `/sectionals/`). Everything a collection publishes lives under its
   prefix; the prefix never encodes software, vendor, or hosting choices.
4. **Cross-collection entities** — things many collections describe, like
   airports — get their own top-level space (`/airports/…`) rather than living
   inside any one collection's prefix.
5. **Lowercase canonical in all newly minted spaces**; mixed-case forms are 301
   aliases. (Scar tissue, not theory: case-insensitive APFS silently destroyed
   four case-colliding files in 2026-08 — see worklist 08 §A4. Never mint a
   space where two spellings can collide.)
6. **Aliases are permanent.** A published 301 is never removed, and never
   retargeted except to shorten a chain. Alias maps live in
   `worker-atc/src/route_map.json` (the `/atc/` space) and in Cloudflare
   redirect rules on the zone (core pages, `www`).
7. **Keys are never renamed or deleted.** Republishing an improved artifact
   overwrites the same key — the per-chart PMTiles rule
   (`sectionals/chart/<slug>/<date>`, extension-less), applied site-wide.
8. **The viewer's query parameters are API.** `?date=&lat=&lng=&zoom=` on `/`
   are published permalinks (the share button mints them, and since 2026-12
   the address bar shows them as the view changes); the names and semantics
   are permanent and never repurposed. `pin=<lat>,<lng>` (the inspected
   point, four decimals each) has been minted with them since the pin
   inspector shipped and is covered by the same rule. Parameters are
   additive: a link without `pin` means what it always meant. Place search
   mints no parameter of its own; a result is an ordinary view.

## The address plan

| Space | Meaning | Status |
|---|---|---|
| `/` | The sectional chart viewer — permanent. Never relocated, never demoted to a portal; the front-door job belongs to the nav and `/about`. Since 2026-10-12 the page is the `next/` shell (WebGL renderer, hashed era archives), served by the `archive-aero-site` Worker ahead of GitHub Pages; its `?date=&lat=&lng=&zoom=` permalinks are unchanged. | live |
| `/about` `/contribute` `/sources` | Site-level documents | live — extensionless canonical since 2026-08-21 |
| `/atc/…` | ATC History collection (designed canonical space, worklist 08 §A3) | live |
| `/sectionals/…` | Sectional-chart pages. Edition pages at `/sectionals/chart/<slug>/<date>`, mirroring the R2 artifact key on `data.archive.aero` — the human page and the machine artifact share one identifier on two hosts. Each page's card image is `data.archive.aero/sectionals/chart/<slug>/<date>.jpg` (overwritten in place when re-rendered, rule 7). `sitemap-sectionals.xml` lists the pages (tiled charts only; the rest 404). | minted at the apex 2026-10-12 (built 2026-10-06 in the next shell; worklist 09 B2–B5) |
| `/sectionals/` | Collection index: every chart location with its year range and edition count, by chart area, each linked to its location hub. Trailing slash (rule 3); `/sectionals`, `/sectionals/chart` and `/sectionals/chart/` are 301s to it. Rendered by the site Worker (`next/pages/hub-page.mjs`). | minted 2026-12-01 (worklist 19 F1) |
| `/sectionals/chart/<slug>` | Location hub: every edition held for one slug, by decade, each tiled one linked to its edition page. A document, so no trailing slash (rule 2); the slashed and mixed-case forms are 301s. One hub per slug, never merged: slugs are permanent (rule 7) and some pairs overlap in time. A slug with no tiled chart has no hub (404). | minted 2026-12-01 (worklist 19 F1) |
| `/airports/` | Index of the cross-collection airport space: the airport pages, by state. Trailing slash; `/airports` is a 301 to it. | minted 2026-12-01 (worklist 19 F1) |
| `/airports/<icao>` | Cross-collection airport pages, lowercase (`/airports/kbos`; uppercase forms 301): the viewer centred on the airport with every chart edition covering it, by decade, linking to the edition pages. Records built by `scripts/next_build_airports.py`, pages rendered by the site Worker, listed in `sitemap-airports.xml`. | minted 2026-10-12 with a 50-airport pilot (worklist 09 B1) |
| future collections | one new prefix each (e.g. `/tac/`), added to this table when minted | — |

## Checklist for a new collection

Ship all of these on day one, none later:

1. The prefix, recorded in the table above with its mint date.
2. `sitemap-<name>.xml` slotted into the `sitemap.xml` index
   (`scripts/atc_gen_sitemaps.py` is the pattern).
3. A nav entry: viewer menu-panel "Collections" group + the shared header on
   the static pages.
4. Permanent 301 aliases from any prior home of the content (the whole 08
   migration is the worked example).
5. `rel=canonical` + `og:url` + `og:image` on every page.

## Redirect inventory — core site (Cloudflare Bulk Redirect List)

The `/atc/*` space handles its own aliases inside the worker; the core site's
aliases live in a Cloudflare **Bulk Redirect List** (live + verified
2026-08-21), uploaded from
`scripts/cf_bulk_redirects_core.csv` (the versioned source of truth — CSV
columns: `source,target,status,preserve_query,include_subdomains,
subpath_matching,preserve_path_suffix`; no header row). Enumerated exact URLs,
deliberately no wildcards, so nothing can ever intercept `/atc/*` paths ahead
of the worker:

- `www.archive.aero/` → `https://archive.aero/`, 301, subpath matching +
  preserve path suffix + preserve query (i.e. `www.archive.aero/anything` →
  `archive.aero/anything`; scheme-less source matches http and https).
  Requires the `www` DNS record (added 2026-08-21) — a hostname that doesn't
  resolve is worse than any redirect.
- `/index.html` → `/`, and `/{about,contribute,sources}.html` → the
  extensionless canonical, all 301 with query preserved.

**When a new core doc page is minted, add its `.html` alias row to the CSV
and re-upload the list** — the alias is part of shipping the page. The list
does nothing until an account-level **Bulk Redirect Rule** references it;
that rule stays enabled forever.

### Open gap — plain `http://` on the apex is not redirected (found 2026-08-23)

Covenant 1 says `http` is a permanent 301 to the `https` canonical. It isn't:
every canonical URL answers **200 over plain http** — verified on `/`, `/about`,
`/contribute`, `/sources`, and `/atc/`. Only the `.html` aliases redirect, and
only because those bulk-redirect rows are scheme-less. There is also no HSTS
header on the `https` responses.

So `http://archive.aero/about` and `https://archive.aero/about` are both live,
serving the same page — a duplicate-content split, and cleartext delivery of the
whole site. It should be closed **before the cutover-day sitemap submission**,
which is when Google starts hard-canonicalizing these URLs.

Fix is a dashboard change (not in this repo). Preferred: a **Single Redirect
rule** on the zone, `http.request.scheme eq "http" and http.host eq
"archive.aero"` -> 301 to the same path on `https`. That closes the apex without
touching `www`, whose `http` form already reaches the canonical in one hop via
the Bulk Redirect list (verified 08 §F).

Do **not** simply switch on **Always Use HTTPS**: it runs ahead of Bulk
Redirects, so `http://www.archive.aero/x` would become a two-hop chain
(`-> https://www/x -> https://apex/x`) — the exact chain 08 §F avoided. Add HSTS
(`max-age=31536000`, no preload at first) once the redirect is in place.

## Exceptions log

Covenants 6 and 7 apply to intentionally published public resources. Accidental
publication of credentials, private personal information, or internal operational
files can be removed to protect privacy and security; record the removal here.
The entries below are the only departures, each recorded here before it was made.

- **2026-10-01 — repository internals excluded from Pages.** Branch-root Pages
  exposed internal worklists and processing scripts. Switch to an allowlisted
  Actions artifact and withdraw those accidental site URLs (including generated
  Markdown pages and operational CSVs). No redirects preserve private content.
  Public viewer assets, data used by the viewer, collection URLs, and their aliases
  remain in service. This changes website publication, not public GitHub history.

- **2026-09-01 — `/contact/` retargeted out of the collection.** The alias
  `/contact/` (and `/atc/contact`) now 301s to `/contribute` instead of serving
  a static copy of a Ninja Forms page that silently delivered nothing. The
  key entry `/atc/contact` was removed from `route_map.json`; the URI itself
  still answers in one hop from either hostname. Retarget, not removal.
- **2026-09-14 — `/atc/BLOG` and `/atc/Blog` key entries removed.** Both were
  canonicals minted by `atc_canonical_map.py` because case-insensitive APFS
  vouched for `BLOG/` and `Blog/` while only `blog/` exists in R2: they have
  been 301 → 404 since cutover and no reader ever reached a page there. The
  aliases `/BLOG/` and `/Blog/` stay and now resolve in one hop to `/atc/`
  (the WordPress "Blog" listing's content is gone; the landing page carries
  the recent-posts list). The generator now refuses to write a map that
  removes entries (`--allow-delete`) or holds case-colliding canonicals, and
  checks the build tree case-exactly.
