// atc worker — serves the flattened atchistory.org archive from R2 (atc-site)
// and, after cutover, 301s the old hostnames into archive.aero/atc/.
// Worklist: worklists/08_atchistory_migration.md
//
// Hostname behavior:
//   atc-staging.archive.aero   serve (X-Robots-Tag: noindex)
//   archive.aero/atc/*         serve
//   (www.)atchistory.org       MODE var: "serve" (cutover morning) or "redirect"
//
// URI scheme, canonical/alias resolution and the route table live in
// routes.js (W3C "Cool URIs don't change" — see that file's header).

import P_MAP from "./p_map.json" with { type: "json" };
import { PREFIX, keyCandidates, libraryTwin, routeOldPath, slashedOnlyCandidates, wantsDirectorySlash }
  from "./routes.js";
import { SHELL_VERSION, injectShell, shellBody, shellHead } from "./shell.js";
import { FACILITIES_VERSION, facilityVariant, restoreFacilities } from "./facilities.js";

const NEW_ORIGIN = "https://archive.aero";
const OLD_HOSTS = new Set(["atchistory.org", "www.atchistory.org"]);

// Error pages share the archive.aero design language (Barlow display face,
// dark solid surfaces, plane mark — see design-de-ai conventions) and carry
// the same site shell as every served page. Inline and self-contained: they
// must render even when R2 or the fonts host is down.
function pageShell(title, heading, inner) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${title}</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%231e90ff'><path d='M21 16v-2l-8-5V3.5c0-.83-.67-1.5-1.5-1.5S10 2.67 10 3.5V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5l8 2.5z'/></svg>">
${shellHead()}
<style>
  body { margin: 0; background: #0a0e12; color: #fff; line-height: 1.6;
         font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 34rem; margin: 12vh auto 0; padding: 0 20px; }
  h1 { font-family: Barlow, system-ui, sans-serif; font-weight: 700;
       font-size: 1.7rem; margin: 0 0 10px; }
  p { margin: 0 0 14px; color: rgba(255,255,255,0.75); }
  a { color: #1e90ff; text-decoration: none; }
  a:hover { color: #4da6ff; text-decoration: underline; }
  .links { margin-top: 26px; padding-top: 16px;
           border-top: 1px solid rgba(255,255,255,0.09); }
  .links a { display: inline-block; margin-right: 8px; margin-bottom: 8px;
             padding: 7px 13px; border: 1px solid rgba(255,255,255,0.22);
             border-radius: 8px; color: #fff; font-weight: 600;
             font-family: Barlow, system-ui, sans-serif; font-size: 0.9rem; }
  .links a:hover { text-decoration: none; border-color: #4da6ff; color: #4da6ff; }
</style>
</head>
<body>
${shellBody({ atcHome: NEW_ORIGIN + PREFIX + "/" })}
<main>
  <h1>${heading}</h1>
  ${inner}
</main>
</body>
</html>`;
}

const PAGE_404 = pageShell(
  "Page not found — Air Traffic Control History",
  "Page not found",
  `<p>There's no page at this address in the Air Traffic Control History
collection.</p>
<p>If a link from the old <strong>atchistory.org</strong> brought you here, it
should have landed on the page's new home — tell
<a href="mailto:ryan@archive.aero">ryan@archive.aero</a> and it will
be fixed.</p>
<div class="links">
  <a href="${NEW_ORIGIN}/atc/">ATC History home</a>
  <a href="${NEW_ORIGIN}/">Chart viewer</a>
</div>`);

const PAGE_410 = pageShell(
  "Gone — atchistory.org",
  "This page is gone for good",
  `<p>The old atchistory.org forum and WordPress internals were retired when
the collection moved to its permanent home. The archive itself — every
article, photo, and document — is preserved at
<strong>archive.aero/atc</strong>.</p>
<div class="links">
  <a href="${NEW_ORIGIN}/atc/">ATC History home</a>
</div>`);

const OLD_ROBOTS = `User-agent: *
Allow: /

Sitemap: https://www.atchistory.org/wp-sitemap.xml
`;

function log(env, host, path, status, referer) {
  try {
    if (!env.ATC_LOGS) return;
    const always = status >= 400;
    if (!always && Math.random() > parseFloat(env.SAMPLE_RATE || "0.05")) return;
    env.ATC_LOGS.writeDataPoint({
      blobs: [host, path.slice(0, 96), (referer || "").slice(0, 96)],
      doubles: [status],
      indexes: [String(status)],
    });
  } catch (e) {
    // analytics must never break serving
  }
}

function html(body, status, extra = {}) {
  return new Response(body, {
    status,
    headers: { "content-type": "text/html; charset=utf-8", ...extra },
  });
}

function parseRange(header) {
  const m = /^bytes=(\d*)-(\d*)$/.exec(header || "");
  if (!m || (!m[1] && !m[2])) return null;
  if (!m[1]) return { suffix: parseInt(m[2], 10) };
  const offset = parseInt(m[1], 10);
  if (!m[2]) return { offset };
  const length = parseInt(m[2], 10) - offset + 1;
  // Inverted range (end < start): ignore it and serve the whole object rather
  // than handing R2 a negative length, which throws out of serveKey.
  if (length <= 0) return null;
  return { offset, length };
}

// `shell` = { atcHome, all }: splice the site shell (shell.js) into HTML.
// `all` covers every page; without it only the landing page (index.html)
// gets it — the switch that lets the landing carry the new header while the
// preserved interior pages wait for the post-cutover stabilization window
// (worklist 08 §5). Whole-object responses only: a Range request gets the
// raw bytes, since offsets into the spliced page would mean nothing.
async function serveKey(env, key, request, headers, shell = null) {
  const range = parseRange(request.headers.get("range"));
  let obj;
  try {
    obj = await env.BUCKET.get(key, range ? { range } : undefined);
  } catch (err) {
    // A range past EOF is the client's problem — a resumed `curl -C -` on an
    // already-complete file sends exactly bytes=<size>-. Answer 416 with the
    // real size instead of letting the throw escape as an opaque 500, which
    // also skips the log() call at the end of fetch().
    if (!/satisfiable|invalid range|10039/i.test(String((err && err.message) || err)))
      throw err;
    const head = await env.BUCKET.head(key).catch(() => null);
    if (!head) return null; // key really doesn't exist: keep probing candidates
    return new Response(null, {
      status: 416,
      headers: { ...headers, "content-range": `bytes */${head.size}`, "accept-ranges": "bytes" },
    });
  }
  if (obj === null) return null;

  const h = new Headers(headers);
  obj.writeHttpMetadata(h);
  h.set("etag", obj.httpEtag);
  h.set("accept-ranges", "bytes");
  const isHtml = /\.(html?|shtml)$/i.test(key);
  const requestUrl = new URL(request.url);
  const withFacilities = isHtml && key !== "feed/index.html" && obj.size <= 2 * 1024 * 1024;
  const wantsShell = shell && isHtml && key !== "feed/index.html" && (shell.all || key === "index.html");
  // Conditional GET: the ETag was emitted but never honoured, so every
  // revalidating browser got a full 200 body. Transformed HTML has a versioned,
  // selection-specific validator: the old unfiltered body must not yield 304.
  const inm = request.headers.get("if-none-match");
  const renderedEtag = obj.httpEtag.replace(/"$/, `${wantsShell ? `-shell-${SHELL_VERSION}` : ""}${withFacilities ? `-${FACILITIES_VERSION}-${facilityVariant(requestUrl)}` : ""}"`);
  if (inm && !range && inm.split(",").some((t) => {
        t = t.trim().replace(/^W\//, "");
        return t === "*" || t === renderedEtag;
      })) {
    const cc = isHtml ? "public, max-age=3600" : "public, max-age=86400";
    return new Response(null, { status: 304, headers: { ...headers, etag: renderedEtag, "cache-control": cc } });
  }
  // FrontPage-era .htm pages are windows-1252 with meta tags. rclone stored
  // "text/html; charset=utf-8" (Go's mime table), and a header charset beats
  // the meta tag — strip it on .htm/.shtml so the page's own declaration wins.
  if (/\.(htm|shtml)$/i.test(key)) h.set("content-type", "text/html");
  h.set("cache-control", isHtml ? "public, max-age=3600" : "public, max-age=86400");
  if (key === "feed/index.html") h.set("content-type", "application/rss+xml");

  let status = 200;
  if (range && obj.range) {
    status = 206;
    const off = obj.range.offset ?? 0;
    const len = obj.range.length ?? obj.size - off;
    h.set("content-range", `bytes ${off}-${off + len - 1}/${obj.size}`);
    h.set("content-length", String(len));
  }
  if (!range && (wantsShell || withFacilities)) {
    let bytes = new Uint8Array(await obj.arrayBuffer());
    if (withFacilities) {
      const prefix = requestUrl.hostname === "archive.aero" ? PREFIX : "";
      bytes = restoreFacilities(bytes, requestUrl, prefix) ?? bytes;
    }
    if (wantsShell) bytes = injectShell(bytes, shell) ?? bytes;
    // a different representation than the stored object: give caches a
    // distinct validator and the real length
    h.set("etag", renderedEtag);
    h.set("content-length", String(bytes.length));
    return new Response(request.method === "HEAD" ? null : bytes, { status, headers: h });
  }
  if (request.method === "HEAD") {
    // the runtime omits Content-Length for null-body responses; clients
    // (and the parity harness) want the real size on HEAD
    if (status === 200) h.set("content-length", String(obj.size));
    return new Response(null, { status, headers: h });
  }
  return new Response(obj.body, { status, headers: h });
}

// Serve a canonical URI ("/atc/lewiston", "/atc/history/checklst") from R2 by
// probing its key candidates. DIRECTORY_SLASH: the path names a directory
// whose index file answered (or would answer the slashed spelling) -- the
// caller 301s to path + "/" so the page's relative links resolve inside the
// directory (routes.js, wantsDirectorySlash).
const DIRECTORY_SLASH = Symbol("directory-slash");

// Link: rel="canonical" on files the old site stored in two trees (routes.js,
// libraryTwin). Emitted only when the twin exists under the same ETag -- the
// trees disagree on six PDFs, and those stay separate documents. Both copies
// keep serving 200 (URIs are permanent); the header just names which one
// search engines should index. One R2 head per uncached request; cachedServe
// keeps the result for the response's own max-age.
async function withTwinCanonical(env, key, response) {
  const twin = libraryTwin(key);
  if (!twin || ![200, 206, 304].includes(response.status)) return response;
  const head = await env.BUCKET.head(twin.key).catch(() => null);
  if (!head || head.httpEtag !== response.headers.get("etag")) return response;
  response.headers.set("link", `<${NEW_ORIGIN}${encodeURI(twin.canon)}>; rel="canonical"`);
  return response;
}

async function serveCanonical(env, canon, request, extraHeaders, shell) {
  for (const k of keyCandidates(canon)) {
    const r = await serveKey(env, k, request, extraHeaders, shell);
    if (r) return wantsDirectorySlash(canon, k) ? DIRECTORY_SLASH : withTwinCanonical(env, k, r);
  }
  for (const k of slashedOnlyCandidates(canon))
    if (await env.BUCKET.head(k)) return DIRECTORY_SLASH;
  return null;
}

async function redirectOldHost(env, url, request) {
  const rawPath = url.pathname; // keep original percent-encoding
  let path;
  try {
    path = decodeURIComponent(rawPath);
  } catch {
    return html("Bad request", 400);
  }

  // Exceptions that must keep answering 200 on the old hostname. Guard the R2
  // misses: a probed wp-sitemap variant that was never frozen must 404, not
  // crash the handler on a null response.
  if (path === "/robots.txt")
    return new Response(OLD_ROBOTS, { headers: { "content-type": "text/plain" } });
  if (path === "/google994516164ab8ab88.html")
    return (
      (await serveKey(env, "google994516164ab8ab88.html", request, {})) ??
      html(PAGE_404, 404)
    );
  if (/^\/wp-sitemap[\w-]*\.xml$/.test(path))
    return (
      (await serveKey(env, "_oldhost" + path, request, {
        "content-type": "application/xml",
      })) ?? html(PAGE_404, 404)
    );

  // Query-string shortlinks — resolved through the FULL route table, not just
  // canonicalOf: dropped slugs (junk pages, /home/) must also cost exactly one
  // hop instead of bouncing through /atc/<slug> a second time.
  const p = url.searchParams.get("p") || url.searchParams.get("page_id");
  if (p && Object.hasOwn(P_MAP, p)) { // own keys only: ?p=constructor is not a page
    const r = routeOldPath(P_MAP[p]);
    if (r?.status === 410) return html(PAGE_410, 410);
    const to = r?.to ?? PREFIX + P_MAP[p];
    return Response.redirect(NEW_ORIGIN + to + facilityQuery(url, to), 301);
  }
  if (url.searchParams.has("s")) return Response.redirect(NEW_ORIGIN + PREFIX + "/", 301);

  const route = routeOldPath(path);
  if (route?.status === 410) return html(PAGE_410, 410);
  if (route?.to) return Response.redirect(NEW_ORIGIN + route.to + facilityQuery(url, route.to), 301);

  // Unknown path: prefix it unchanged (original encoding preserved) and let the
  // serving side 404 honestly.
  return Response.redirect(NEW_ORIGIN + PREFIX + rawPath + facilityQuery(url, PREFIX + rawPath), 301);
}

// These queries used to be interpreted by WordPress; retain them across the
// old-host and trailing-slash redirects so bookmarked locations still work.
function facilityQuery(url, target) {
  if (target !== PREFIX + "/facility-photos") return "";
  const params = new URLSearchParams();
  for (const key of ["state", "city"])
    if (url.searchParams.has(key)) params.set(key, url.searchParams.get(key));
  return params.size ? "?" + params : "";
}

const PAGE_500 = pageShell(
  "Temporary error — Air Traffic Control History",
  "Something went wrong on our side",
  `<p>The archive's storage did not answer this request. Nothing is lost;
please try again in a moment.</p>
<div class="links">
  <a href="${NEW_ORIGIN}/atc/">ATC History home</a>
</div>`);

// Edge cache for whole-object GETs (not ranges, not errors): every hit used
// to be a full R2 read. Keyed on the full URL, so host-specific headers
// (noindex on staging, the shell) never leak across hostnames; Cache-Control
// on the response (1 h HTML / 24 h assets) bounds staleness.
async function cachedServe(request, url, ctx, produce) {
  const cacheable = request.method === "GET" && !request.headers.get("range");
  const cache = caches.default;
  const versionedUrl = new URL(url);
  // Bypass pre-fix HTML still in the edge cache after a Worker deployment.
  versionedUrl.searchParams.set("__aa_render", `${FACILITIES_VERSION}-${SHELL_VERSION}`);
  const cacheKey = new Request(versionedUrl.toString(), { method: "GET" });
  if (cacheable) {
    const hit = await cache.match(cacheKey);
    if (hit) {
      const inm = request.headers.get("if-none-match");
      const et = hit.headers.get("etag");
      if (inm && et && inm.split(",").some((t) => t.trim().replace(/^W\//, "") === et)) {
        return new Response(null, { status: 304, headers: { etag: et, "cache-control": hit.headers.get("cache-control") || "" } });
      }
      const h = new Headers(hit.headers);
      h.set("x-cache", "HIT");
      return new Response(hit.body, { status: hit.status, headers: h });
    }
  }
  const response = await produce();
  if (cacheable && response.status === 200 && response.headers.get("cache-control")?.includes("max-age")) {
    ctx.waitUntil(cache.put(cacheKey, response.clone()).catch(() => {}));
  }
  return response;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const host = url.hostname;
    const referer = request.headers.get("referer");
    let response;
    try {
      response = await handle(request, env, ctx, url, host);
    } catch (err) {
      // An R2 outage or a bug used to escape as an unlogged Cloudflare 1101;
      // answer with the site's own error page and record it.
      console.error(`atc: unhandled error for ${host}${url.pathname}: ${String((err && err.stack) || err)}`);
      response = html(PAGE_500, 500, { "cache-control": "no-store", "retry-after": "5" });
    }
    // Every response is logged, including the early 400/404/405s that used
    // to return before this line (the "always log >= 400" rule missed them).
    ctx.waitUntil(Promise.resolve(log(env, host, url.pathname, response.status, referer)));
    return response;
  },
};

async function handle(request, env, ctx, url, host) {
    if (request.method !== "GET" && request.method !== "HEAD")
      return new Response("Method not allowed", {
        status: 405,
        headers: { allow: "GET, HEAD" },
      });

    // Plain http on the apex is a 301 to the https canonical (URI-POLICY
    // covenant 1). The zone redirect rule URI-POLICY.md prescribes runs ahead
    // of the Worker and covers the whole apex; this closes /atc/* without it.
    if (url.protocol === "http:" && host === "archive.aero")
      return Response.redirect(
        NEW_ORIGIN + (url.pathname === PREFIX ? PREFIX + "/" : url.pathname) + url.search, 301);

    let response;
    if (OLD_HOSTS.has(host) && env.MODE === "redirect") {
      response = await redirectOldHost(env, url, request);
    } else {
      // Serving. archive.aero owns only /atc/*; staging answers both that and
      // the bare site root, so pre-cutover click-through works either way.
      const staging = host !== "archive.aero";
      let rawPath = url.pathname;
      // Keep the query: /atc?p=379 and /atc?state=… must reach their page.
      if (rawPath === PREFIX) return Response.redirect(NEW_ORIGIN + PREFIX + "/" + url.search, 301);
      if (rawPath.startsWith(PREFIX + "/")) rawPath = rawPath.slice(PREFIX.length);
      else if (!staging) return html(PAGE_404, 404);
      let path;
      try {
        path = decodeURIComponent(rawPath);
      } catch {
        return html("Bad request", 400);
      }
      // WordPress ?p= / ?page_id= shortlinks reach the NEW host too: every
      // preserved page ships <link rel="shortlink" href=".../atc/?p=N">, and
      // the serve branch answered them with the landing page. Same one-hop
      // resolution as the old host.
      const pid = url.searchParams.get("p") || url.searchParams.get("page_id");
      if (pid && Object.hasOwn(P_MAP, pid)) {
        const r = routeOldPath(P_MAP[pid]);
        if (r?.status === 410) return html(PAGE_410, 410);
        const to = r?.to ?? PREFIX + P_MAP[pid];
        return Response.redirect(
          (to.startsWith(PREFIX) && staging ? url.origin + to.slice(PREFIX.length) : NEW_ORIGIN + to) + facilityQuery(url, to), 301);
      }
      // `staging` above means "serve the bare site root, no /atc/ prefix" — a
      // shape the old hostnames share with atc-staging once the cutover 09:00
      // step routes them here. It must NOT imply noindex: atchistory.org in
      // serve mode IS the live indexed site, and noindexing it during the
      // 09:00→13:00 window would deindex the corpus the 301s are meant to move.
      const noindex =
        !OLD_HOSTS.has(host) && (staging || env.ATC_NOINDEX === "1");
      const extra = noindex ? { "x-robots-tag": "noindex, nofollow" } : {};
      const selfOrigin = staging ? url.origin : NEW_ORIGIN;
      const selfPrefix = staging ? "" : PREFIX;
      // Site shell on every page: staging always (that is where it is
      // previewed), archive.aero once ATC_SHELL=1. The landing page carries it
      // regardless — see serveKey.
      const shell = { atcHome: selfPrefix + "/", all: staging || env.ATC_SHELL === "1" };

      // An old spelling reaching the new host 301s to the canonical URI —
      // same map, same single hop, so a stale link costs one redirect whether
      // it arrives via atchistory.org or via archive.aero/atc/.
      const route = routeOldPath(path);
      if (route?.status === 410) response = html(PAGE_410, 410, extra);
      else if (route?.to)
        response = Response.redirect(
          route.to.startsWith(PREFIX)
            ? selfOrigin + selfPrefix + route.to.slice(PREFIX.length) + facilityQuery(url, route.to)
            : NEW_ORIGIN + route.to,
          301);
      else
        response = await cachedServe(request, url, ctx, async () => {
          const served = await serveCanonical(env, PREFIX + path, request, extra, shell);
          if (served === DIRECTORY_SLASH) // same host, same spelling, one more slash
            return Response.redirect(url.origin + url.pathname + "/" + url.search, 301);
          return served ?? html(PAGE_404, 404, extra);
        });
    }
    return response;
}
