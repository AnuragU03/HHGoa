/**
 * Scroll-state probe.
 *
 * Serves index.html, drives headless Chrome to a set of scroll positions,
 * and reads computed styles back. Catches the regressions that are invisible
 * by eye: a transform landing on #preview, a fixed overlay captured by an
 * ancestor containing block, dead scroll in the fallback path.
 *
 *   node test/scroll-probe.mjs
 *
 * Skips cleanly when Chrome is absent; set CHROME_PATH to override lookup.
 */
import { createServer } from "node:http";
import { readFileSync, existsSync, mkdtempSync } from "node:fs";
import { execFile } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { tmpdir } from "node:os";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");

const CHROME = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].find((p) => p && existsSync(p));

if (!CHROME) {
  console.log("\n  scroll probe SKIPPED — no Chrome found (set CHROME_PATH)\n");
  process.exit(0);
}

/* ---------- the page-side collector ----------
   Runs inside Chrome, samples computed styles at three scroll positions,
   and writes one JSON blob into #probe for the Node side to assert on. */
const COLLECTOR = `
<div id="probe">PENDING</div>
<script>
(async function(){
  const cs = (sel, prop, pseudo) => {
    const el = document.querySelector(sel);
    if (!el) return "NO_ELEMENT";
    return getComputedStyle(el, pseudo || null)[prop];
  };
  const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const at = async (y) => { window.scrollTo(0, y); await frame(); };

  const out = { samples: {}, meta: {} };
  const max = () => Math.max(0, document.documentElement.scrollHeight - innerHeight);

  // clientWidth/Height exclude the scrollbar; innerWidth/Height include it.
  // A position:fixed;inset:0 element spans the former, so every geometry
  // comparison below uses client*, never inner*.
  out.meta.innerWidth   = innerWidth;
  out.meta.innerHeight  = innerHeight;
  out.meta.clientWidth  = document.documentElement.clientWidth;
  out.meta.clientHeight = document.documentElement.clientHeight;
  out.meta.scrollRange  = max();
  out.meta.reduced      = matchMedia("(prefers-reduced-motion: reduce)").matches;
  out.meta.hasViewTL    = CSS.supports("animation-timeline: view()");
  out.meta.appHidden    = !!document.querySelector("#app").hidden;

  for (const [label, y] of [["top", 0], ["mid", max() / 2], ["end", max()]]) {
    await at(y);
    out.samples[label] = {
      scrollY:        Math.round(window.scrollY),
      scrollWidth:    document.documentElement.scrollWidth,
      appTransform:   cs("#app", "transform"),
      appReflectOp:   cs("#app", "opacity", "::before"),
      heroBodyTr:     cs(".h-body", "transform"),
      canvasHoldOp:   cs(".canvas-hold", "opacity"),
      previewTr:      cs("#preview", "transform"),
      previewFilter:  cs("#preview", "filter"),
      appVisible:     document.querySelector("#app").offsetParent !== null,
    };
  }

  // share modal must still cover the viewport — a transformed ancestor
  // silently turns position:fixed into position:absolute
  await at(max() / 2);
  document.querySelector("#sheet").setAttribute("open", "");
  await frame();
  const r = document.querySelector("#sheet").getBoundingClientRect();
  out.meta.sheetCoversViewport =
    Math.round(r.width)  >= document.documentElement.clientWidth  - 1 &&
    Math.round(r.height) >= document.documentElement.clientHeight - 1;
  out.meta.sheetRect = [Math.round(r.width), Math.round(r.height)];
  out.meta.sheetTop = Math.round(r.top);
  document.querySelector("#sheet").removeAttribute("open");

  document.getElementById("probe").textContent = "PROBE:" + JSON.stringify(out) + ":END";
})();
</` + `script>`;

/* ---------- runner ---------- */
function buildPage() {
  const src = readFileSync(join(ROOT, "index.html"), "utf8");
  // index.html contains a "</body>" inside a JS string literal — take the last
  const at = src.lastIndexOf("</body>");
  return src.slice(0, at) + COLLECTOR + "\n" + src.slice(at);
}

function serve(dir, page) {
  const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript" };
  const server = createServer((q, r) => {
    const path = decodeURIComponent(q.url.split("?")[0]);
    if (path === "/probe.html") {
      r.writeHead(200, { "Content-Type": "text/html" });
      return r.end(page);
    }
    try {
      const buf = readFileSync(join(dir, "." + path));
      const ext = path.slice(path.lastIndexOf("."));
      r.writeHead(200, { "Content-Type": TYPES[ext] || "text/plain" });
      r.end(buf);
    } catch {
      r.writeHead(404);
      r.end("x");
    }
  });
  return new Promise((res) => server.listen(0, () => res([server, server.address().port])));
}

function chrome(url, { width, height, reduced }) {
  const profile = mkdtempSync(join(tmpdir(), "scrollprobe-"));
  const args = [
    "--headless=new", "--disable-gpu", "--no-first-run",
    `--user-data-dir=${profile}`,
    `--window-size=${width},${height}`,
    "--virtual-time-budget=8000",
    "--dump-dom", url,
  ];
  if (reduced) args.splice(1, 0, "--force-prefers-reduced-motion");
  return new Promise((res, rej) => {
    execFile(CHROME, args, { maxBuffer: 64 * 1024 * 1024 }, (err, stdout) => {
      if (err && !stdout) return rej(err);
      const m = stdout.match(/PROBE:(.*?):END/s);
      if (!m) return rej(new Error("collector did not report — page script failed"));
      res(JSON.parse(m[1]));
    });
  });
}

/* ---------- assertions ---------- */
const results = [];
function check(name, fn) {
  try { const d = fn(); results.push({ ok: true, name, detail: d || "" }); }
  catch (e) { results.push({ ok: false, name, detail: e.message }); }
}
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const hasTransform = (v) => v && v !== "none";

const page = buildPage();
const [server, port] = await serve(ROOT, page);
const URL_ = `http://127.0.0.1:${port}/probe.html`;

const desktop = await chrome(URL_, { width: 1280, height: 860, reduced: false });
const mobile  = await chrome(URL_, { width: 390,  height: 844, reduced: false });
const reduced = await chrome(URL_, { width: 1280, height: 860, reduced: true });

server.close();

/* --- invariants: true today and forever --- */
check("#preview carries no transform at any scroll position", () => {
  for (const [label, s] of Object.entries(desktop.samples)) {
    assert(!hasTransform(s.previewTr), `${label}: previewTr = ${s.previewTr}`);
  }
  return "top, mid, end all `none`";
});

check("#preview carries no filter at any scroll position", () => {
  for (const [label, s] of Object.entries(desktop.samples)) {
    assert(s.previewFilter === "none", `${label}: previewFilter = ${s.previewFilter}`);
  }
  return "top, mid, end all `none`";
});

check("share modal still covers the viewport mid-scroll", () => {
  assert(desktop.meta.sheetCoversViewport,
    `sheet is ${desktop.meta.sheetRect.join("x")} at top=${desktop.meta.sheetTop}, viewport is ` +
    `${desktop.meta.clientWidth}x${desktop.meta.clientHeight} — a transformed ancestor likely captured position:fixed`);
  return `covers ${desktop.meta.clientWidth}x${desktop.meta.clientHeight}`;
});

check("no horizontal overflow at 1280 or 390", () => {
  for (const [w, probe] of [[1280, desktop], [390, mobile]]) {
    for (const [label, s] of Object.entries(probe.samples)) {
      assert(s.scrollWidth <= probe.meta.clientWidth + 1,
        `${w}px ${label}: scrollWidth ${s.scrollWidth} > clientWidth ${probe.meta.clientWidth}`);
    }
  }
  return "1280 and 390 clean at top, mid, end";
});

check("reduced motion applies no transform to #app or .h-body", () => {
  for (const [label, s] of Object.entries(reduced.samples)) {
    assert(!hasTransform(s.appTransform), `${label}: #app transform = ${s.appTransform}`);
    assert(!hasTransform(s.heroBodyTr),   `${label}: .h-body transform = ${s.heroBodyTr}`);
  }
  return "flat at top, mid, end";
});

check("reduced motion leaves the canvas visible", () => {
  for (const [label, s] of Object.entries(reduced.samples)) {
    assert(Number(s.canvasHoldOp) === 1, `${label}: .canvas-hold opacity = ${s.canvasHoldOp}`);
  }
  return "opacity 1 throughout";
});

check("the form is reachable by scrolling, without clicking Create", () => {
  assert(!desktop.meta.appHidden, "#app still carries the hidden attribute");
  assert(desktop.samples.end.appVisible, "#app is not rendered at the bottom of the page");
  return "#app in the document from first paint";
});

/* ---------- report ---------- */
const pass = results.filter((r) => r.ok).length;
console.log("\n  HH Goa 2026 — scroll-state probe\n  " + "-".repeat(58));
for (const r of results) {
  console.log(`  ${r.ok ? "PASS" : "FAIL"}  ${r.name}`);
  if (r.detail) console.log(`        ${r.detail}`);
}
console.log("  " + "-".repeat(58));
console.log(`  ${pass}/${results.length} passed\n`);
process.exit(pass === results.length ? 0 : 1);
