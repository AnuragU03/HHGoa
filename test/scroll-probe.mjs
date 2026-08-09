/**
 * Scroll-state probe.
 *
 * Drives headless Chrome to a set of scroll positions and reads computed
 * styles back. Catches the regressions that are invisible by eye: a transform
 * landing on #preview, a fixed overlay captured by an ancestor containing
 * block, a flip that completes below the fold.
 *
 *   node test/scroll-probe.mjs
 *
 * Talks to Chrome over the DevTools protocol rather than --dump-dom, because
 * --dump-dom needs --virtual-time-budget to give the page time to run, and
 * virtual time fast-forwards timers while *stopping frame production* after
 * about ten frames. Scroll-driven animations only advance on a frame, so
 * every sample after that point read a stale transform and the probe reported
 * a frozen animation for a page that was fine in a real browser.
 *
 * Skips cleanly when Chrome is absent; set CHROME_PATH to override lookup.
 */
import { createServer } from "node:http";
import { readFileSync, existsSync, mkdtempSync } from "node:fs";
import { spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { tmpdir } from "node:os";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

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
   Evaluated inside Chrome and resolves to one JSON blob. Nothing is injected
   into index.html, so the page under test is byte-for-byte the shipped one. */
const COLLECTOR = `(async function(){
  const cs = (sel, prop, pseudo) => {
    const el = document.querySelector(sel);
    if (!el) return "NO_ELEMENT";
    return getComputedStyle(el, pseudo || null)[prop];
  };
  const frame = () => new Promise(r => {
    let done = false;
    const fin = () => { if (!done) { done = true; r(); } };
    requestAnimationFrame(() => requestAnimationFrame(fin));
    setTimeout(fin, 1000);
  });
  // Scroll-driven animations advance during the frame that follows the
  // scroll, and the new value reaches getComputedStyle only after that.
  // Settle deliberately rather than reading the previous sample's value.
  const settle = async () => { await frame(); await frame(); await new Promise(r => setTimeout(r, 60)); };
  const at = async (y) => { window.scrollTo(0, y); await settle(); };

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

  // An unattached view timeline reports currentTime === null, and fill-mode
  // then pins every sample at the start state — which reads as "the animation
  // never moves" rather than "not ready yet". Wait for it to attach.
  if (out.meta.hasViewTL) {
    for (let i = 0; i < 120; i++) {
      const a = document.querySelector("#app").getAnimations()[0];
      out.meta.timelineAttached = !!(a && a.timeline && a.currentTime !== null);
      if (out.meta.timelineAttached) break;
      await new Promise(r => setTimeout(r, 25));
    }
  }

  // vh50/vh100 are relative to the viewport, so they land inside the scrub
  // regardless of how long the form below happens to be.
  const ch = document.documentElement.clientHeight;
  for (const pair of [
    ["top", 0], ["vh50", ch * 0.5], ["vh100", ch],
    ["mid", max() / 2], ["end", max()],
  ]) {
    await at(pair[1]);
    out.samples[pair[0]] = {
      scrollY:        Math.round(window.scrollY),
      scrollWidth:    document.documentElement.scrollWidth,
      appTransform:   cs("#app", "transform"),
      appReflectOp:   cs("#app", "opacity", "::before"),
      appReflectDisp: cs("#app", "display", "::before"),
      heroBodyTr:     cs(".h-body", "transform"),
      canvasHoldOp:   cs(".canvas-hold", "opacity"),
      previewTr:      cs("#preview", "transform"),
      previewFilter:  cs("#preview", "filter"),
      appVisible:     document.querySelector("#app").offsetParent !== null,
      heroTop:        Math.round(document.querySelector("#hero").getBoundingClientRect().top),
      appTop:         Math.round(document.querySelector("#app").getBoundingClientRect().top),
    };
  }

  // Horizontal scrollability, measured in its own pass. scrollWidth reports
  // the content bounding box even when overflow is clipped, and a 3D-rotated
  // panel legitimately projects wider than the viewport — what matters is
  // whether the user can actually scroll sideways. Kept out of the sampling
  // loop above: the extra scrolls perturbed the timeline readings.
  for (const label of ["top", "vh50", "end"]) {
    const s = out.samples[label];
    await at(s.scrollY);
    window.scrollTo(9999, s.scrollY);
    await settle();
    s.maxScrollX = Math.round(window.scrollX);
    window.scrollTo(0, s.scrollY);
    await settle();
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

  return out;
})()`;

/* ---------- static server ---------- */
function serve(dir) {
  const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript" };
  const server = createServer((q, r) => {
    const path = decodeURIComponent(q.url.split("?")[0]);
    const file = path === "/" ? "/index.html" : path;
    try {
      const buf = readFileSync(join(dir, "." + file));
      const ext = file.slice(file.lastIndexOf("."));
      r.writeHead(200, { "Content-Type": TYPES[ext] || "text/plain" });
      r.end(buf);
    } catch {
      r.writeHead(404);
      r.end("x");
    }
  });
  return new Promise((res) => server.listen(0, () => res([server, server.address().port])));
}

/* ---------- minimal DevTools protocol client ---------- */
function connect(wsUrl) {
  const ws = new WebSocket(wsUrl);
  const pending = new Map();
  let id = 0;
  ws.addEventListener("message", (e) => {
    const msg = JSON.parse(e.data);
    const p = msg.id && pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.error) p.rej(new Error(msg.error.message));
    else p.res(msg.result);
  });
  const ready = new Promise((res, rej) => {
    ws.addEventListener("open", () => res());
    ws.addEventListener("error", () => rej(new Error("devtools socket failed")));
  });
  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const i = ++id;
      pending.set(i, { res, rej });
      ws.send(JSON.stringify({ id: i, method, params }));
    });
  return { ready, send, close: () => ws.close() };
}

async function evaluate(cdp, expression) {
  const r = await cdp.send("Runtime.evaluate", {
    expression, awaitPromise: true, returnByValue: true,
  });
  if (r.exceptionDetails) {
    const d = r.exceptionDetails;
    throw new Error("page threw: " + (d.exception?.description || d.text));
  }
  return r.result.value;
}

/* ---------- runner ---------- */
async function probe(url, { width, height, reduced }) {
  const profile = mkdtempSync(join(tmpdir(), "scrollprobe-"));
  const args = [
    "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
    `--user-data-dir=${profile}`,
    `--window-size=${width},${height}`,
    "--remote-debugging-port=0",
  ];
  if (reduced) args.push("--force-prefers-reduced-motion");
  args.push(url);

  const child = spawn(CHROME, args, { stdio: "ignore" });
  try {
    // Chrome writes the port it actually bound into the profile directory.
    let port = 0;
    for (let i = 0; i < 300 && !port; i++) {
      try { port = Number(readFileSync(join(profile, "DevToolsActivePort"), "utf8").split("\n")[0]); }
      catch { await sleep(50); }
    }
    if (!port) throw new Error("Chrome never wrote DevToolsActivePort");

    let wsUrl = "";
    for (let i = 0; i < 200 && !wsUrl; i++) {
      const list = await fetch(`http://127.0.0.1:${port}/json/list`).then((r) => r.json()).catch(() => []);
      wsUrl = (list.find((t) => t.type === "page" && t.webSocketDebuggerUrl) || {}).webSocketDebuggerUrl || "";
      if (!wsUrl) await sleep(50);
    }
    if (!wsUrl) throw new Error("no page target appeared");

    const cdp = connect(wsUrl);
    await cdp.ready;

    // The Google Fonts request never resolves offline, so `load` never fires.
    // Wait on the DOM being parsed and the elements existing instead.
    let ok = false;
    for (let i = 0; i < 300 && !ok; i++) {
      ok = await evaluate(cdp, `document.readyState !== "loading" && !!document.querySelector("#app")`)
        .catch(() => false);
      if (!ok) await sleep(50);
    }
    if (!ok) throw new Error("page never finished parsing");

    const data = await evaluate(cdp, COLLECTOR);
    cdp.close();
    return data;
  } finally {
    child.kill();
  }
}

/* ---------- assertions ---------- */
const results = [];
function check(name, fn) {
  try { const d = fn(); results.push({ ok: true, name, detail: d || "" }); }
  catch (e) { results.push({ ok: false, name, detail: e.message }); }
}
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const hasTransform = (v) => v && v !== "none";

/* rotateX angle in degrees from a computed transform.
   rotateX(t) puts cos(t) at m22 and sin(t) at m23 — indices 5 and 6 of the
   column-major matrix3d. A 2D `matrix()` or `none` has no X rotation.
   Note rotateX(0) under perspective() still serialises as matrix3d (with the
   -1/d perspective term), so testing the string shape does not work. */
function tiltDeg(v) {
  if (!v || !v.startsWith("matrix3d(")) return 0;
  const n = v.slice(9, -1).split(",").map(Number);
  return Math.atan2(n[6], n[5]) * 180 / Math.PI;
}

const [server, port] = await serve(ROOT);
const URL_ = `http://127.0.0.1:${port}/index.html`;

const desktop = await probe(URL_, { width: 1280, height: 860, reduced: false });
const mobile  = await probe(URL_, { width: 390,  height: 844, reduced: false });
const reduced = await probe(URL_, { width: 1280, height: 860, reduced: true });

server.close();

/* --- invariants: true today and forever --- */
check("#preview carries no transform at any scroll position", () => {
  for (const [label, s] of Object.entries(desktop.samples)) {
    assert(!hasTransform(s.previewTr), `${label}: previewTr = ${s.previewTr}`);
  }
  return "none at every sample";
});

check("#preview carries no filter at any scroll position", () => {
  for (const [label, s] of Object.entries(desktop.samples)) {
    assert(s.previewFilter === "none", `${label}: previewFilter = ${s.previewFilter}`);
  }
  return "none at every sample";
});

check("share modal still covers the viewport mid-scroll", () => {
  assert(desktop.meta.sheetCoversViewport,
    `sheet is ${desktop.meta.sheetRect.join("x")} at top=${desktop.meta.sheetTop}, viewport is ` +
    `${desktop.meta.clientWidth}x${desktop.meta.clientHeight} — a transformed ancestor likely captured position:fixed`);
  return `covers ${desktop.meta.clientWidth}x${desktop.meta.clientHeight}`;
});

check("the page cannot be scrolled sideways at 1280 or 390", () => {
  for (const [w, p] of [[1280, desktop], [390, mobile]]) {
    for (const [label, s] of Object.entries(p.samples).filter(([, v]) => v.maxScrollX !== undefined)) {
      assert(s.maxScrollX === 0,
        `${w}px ${label}: page scrolls ${s.maxScrollX}px sideways (content box ${s.scrollWidth}px)`);
    }
  }
  return "1280 and 390 locked at scrollX 0";
});

check("reduced motion applies no transform to #app or .h-body", () => {
  for (const [label, s] of Object.entries(reduced.samples)) {
    assert(!hasTransform(s.appTransform), `${label}: #app transform = ${s.appTransform}`);
    assert(!hasTransform(s.heroBodyTr),   `${label}: .h-body transform = ${s.heroBodyTr}`);
  }
  return "flat at every sample";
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

check("panel tilts back ~72deg at the top and lands flat at the end", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  const top = tiltDeg(desktop.samples.top.appTransform);
  const end = tiltDeg(desktop.samples.end.appTransform);
  assert(Math.abs(top) > 60, `tilt at top is ${top.toFixed(1)}deg, expected ~72 — the flip is not running`);
  assert(Math.abs(end) < 2,  `tilt at end is ${end.toFixed(1)}deg, expected ~0 — the panel never lands`);
  return `${top.toFixed(1)}deg at top, ${end.toFixed(1)}deg at end`;
});

check("hero illustration is pushed in and faded by the end", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  assert(hasTransform(desktop.samples.end.heroBodyTr),
    ".h-body has no transform at the end — the push-in is not running");
  return "push-in running";
});

// The transition rides scroll the page already had. If the motion build is
// taller than the reduced-motion build, something added scroll purely to
// host the animation — which is the dead-scroll failure the spec forbids.
check("the transition adds no scrolling of its own", () => {
  const delta = desktop.meta.scrollRange - reduced.meta.scrollRange;
  assert(Math.abs(delta) <= 4,
    `motion page scrolls ${delta}px more than reduced motion — the transition bought itself scroll`);
  return `both ${desktop.meta.scrollRange}px`;
});

check("the flip completes within one viewport of scrolling", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  const t0   = tiltDeg(desktop.samples.top.appTransform);
  const t50  = tiltDeg(desktop.samples.vh50.appTransform);
  const t100 = tiltDeg(desktop.samples.vh100.appTransform);
  assert(Math.abs(t100) < 2,
    `after one viewport the panel is still at ${t100.toFixed(1)}deg — the scrub is longer than a viewport`);
  assert(Math.abs(t50) > 20 && Math.abs(t50) < 60,
    `half a viewport in, tilt is ${t50.toFixed(1)}deg — expected roughly half of ${t0.toFixed(0)}deg`);
  return `${t0.toFixed(0)}deg -> ${t50.toFixed(0)}deg -> ${t100.toFixed(0)}deg over one viewport`;
});

check("reflection is present at the top and gone by the end", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  const top = Number(desktop.samples.top.appReflectOp);
  const end = Number(desktop.samples.end.appReflectOp);
  assert(top > 0.05, `reflection opacity at top is ${top} — layer is not rendering`);
  assert(end < 0.02, `reflection opacity at end is ${end} — it should be gone`);
  return `${top} at top, ${end} at end`;
});

check("canvas is hidden while the panel is tilted and visible when flat", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  const top = Number(desktop.samples.top.canvasHoldOp);
  const end = Number(desktop.samples.end.canvasHoldOp);
  assert(top < 0.05, `.canvas-hold opacity at top is ${top} — the preview is visible through the 3D skew`);
  assert(end > 0.95, `.canvas-hold opacity at end is ${end} — the preview never arrives`);
  return `${top} at top, ${end} at end`;
});

check("mobile drops the reflection and eases the tilt", () => {
  if (!mobile.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  // opacity is the wrong question here: a display:none pseudo reports 1.
  assert(mobile.samples.top.appReflectDisp === "none",
    `reflection still rendering at 390px: display ${mobile.samples.top.appReflectDisp}`);
  const t = tiltDeg(mobile.samples.top.appTransform);
  assert(Math.abs(t) > 30 && Math.abs(t) < 60,
    `tilt at 390px is ${t.toFixed(1)}deg — expected the eased -48deg, not the desktop -72deg`);
  return `reflection dropped, ${t.toFixed(0)}deg tilt`;
});

check("the panel is on screen while it flips", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  const vh = desktop.meta.clientHeight;
  assert(desktop.samples.vh50.appTop < vh,
    `#app top is ${desktop.samples.vh50.appTop} at half a viewport, below the ${vh}px fold — the flip is happening off screen`);
  return `#app top ${desktop.samples.top.appTop} -> ${desktop.samples.vh50.appTop} -> ${desktop.samples.vh100.appTop}`;
});

// Kept because it is how the off-screen-flip bug was found: the hero/app
// track makes it obvious when the scrub range and the visible region diverge.
check("hero starts flush with the top of the document", () => {
  const g = (l) => `${l}: hero ${desktop.samples[l].heroTop} app ${desktop.samples[l].appTop}`;
  assert(Math.abs(desktop.samples.top.heroTop) <= 1,
    `hero is not at the top at scroll 0 — ${g("top")}`);
  return [g("top"), g("vh50"), g("vh100")].join(" | ");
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
