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

  // Hero subject. heroH/footTop catch the silent failure: adding anything to
  // the hero grows it past 100dvh and pushes the lime band below the fold.
  out.meta.discDisplay  = cs(".h-disc", "display");
  // offsetHeight/offsetTop, not getBoundingClientRect: the band enters on a
  // translateY(100%) and the rect would report where it is mid-entrance
  // rather than where it lays out.
  out.meta.heroH        = document.querySelector("#hero").offsetHeight;
  out.meta.footTop      = document.querySelector(".h-foot").offsetTop;
  out.meta.passPresent  = !!document.querySelector(".h-plate");
  out.meta.discLit      = document.querySelector(".h-disc").classList.contains("lit");
  out.meta.markHEarly   = document.querySelector(".h-mark").offsetHeight;
  out.meta.heroHEarly   = document.querySelector("#hero").offsetHeight;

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

  // Hero geometry, read late. Early in the load the wordmark can still be
  // laying out, and a hero measured then is not the hero anyone sees.
  await at(0);
  if (out.meta.discDisplay !== "none") {
    for (let i = 0; i < 200 && !document.querySelector(".h-plate"); i++) {
      await new Promise(r => setTimeout(r, 25));
    }
  }
  await settle();
  out.meta.markH       = document.querySelector(".h-mark").offsetHeight;
  out.meta.heroH       = document.querySelector("#hero").offsetHeight;
  out.meta.footTop     = document.querySelector(".h-foot").offsetTop;
  out.meta.passPresent = !!document.querySelector(".h-plate");
  out.meta.discLit     = document.querySelector(".h-disc").classList.contains("lit");
  out.meta.scrollRange = max();

  /* Ink in the bottom third of the ground canvas. Below 1080px there is no
     disc, so the sun is drawn into the plate itself — if that stops
     happening the hero quietly loses its subject on phones. Read here, not
     with the early meta: heroField() is deferred off the LCP path, so the
     canvas is still blank when the first block runs. */
  for (let i = 0; i < 240; i++) {
    const c = document.querySelector(".h-field");
    if (c && c.width) break;
    await new Promise(r => setTimeout(r, 25));
  }
  out.meta.fieldInkLow = (() => {
    const c = document.querySelector(".h-field");
    if (!c || !c.width) return -1;
    const g = c.getContext("2d");
    const y0 = Math.floor(c.height * 0.66);
    const d = g.getImageData(0, y0, c.width, c.height - y0).data;
    const step = 4 * 37;
    let lit = 0, n = 0;
    for (let i = 3; i < d.length; i += step) { n++; if (d[i] > 8) lit++; }
    return n ? +(lit / n).toFixed(3) : -1;
  })();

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

/* ---------- the interaction collector ----------
   Sections B, D and E are event-driven, not scroll-driven, so they get
   their own pass. The one that matters most is the strobe check: the card
   beat must fire on a photo and stay silent on a keystroke, and render()
   runs on every keystroke. */
const INTERACT = `(async function(){
  const f = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const out = {};

  const hold  = document.querySelector(".canvas-hold");
  const nameI = document.querySelector("#roster [data-name]");
  const file  = document.querySelector("#roster [data-drop] input[type=file]");
  const sheet = document.querySelector("#sheet");

  /* --- B: ambient is declared, and #heroCta is deliberately left alone --- */
  out.heroDotsAnim = getComputedStyle(document.querySelector("#hero"), "::before").animationName;
  out.badgeAnim    = getComputedStyle(document.querySelector(".h-mark .badge")).animationName;
  out.ctaAnim      = getComputedStyle(document.querySelector("#heroCta")).animationName;

  /* --- D: a keystroke must not fire the beat --- */
  hold.classList.remove("sheen");
  const baseAnims = hold.getAnimations().length;
  nameI.value = "Probe";
  nameI.dispatchEvent(new Event("input", { bubbles:true }));
  await f(); await f(); await wait(150);
  out.sheenAfterKeystroke = hold.classList.contains("sheen");
  out.animsAfterKeystroke = hold.getAnimations().length;
  out.baseAnims = baseAnims;

  /* --- D: loading a photo must fire it --- */
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const cx = c.getContext("2d");
  cx.fillStyle = "#cc3344"; cx.fillRect(0, 0, 64, 64);
  const blob = await new Promise(r => c.toBlob(r, "image/png"));
  const dt = new DataTransfer();
  dt.items.add(new File([blob], "probe.png", { type:"image/png" }));
  file.files = dt.files;
  file.dispatchEvent(new Event("change", { bubbles:true }));

  let peak = 0;
  for (let i = 0; i < 160; i++) {
    peak = Math.max(peak, hold.getAnimations().length);
    if (hold.classList.contains("sheen") && peak > baseAnims) break;
    await wait(25);
  }
  out.sheenAfterPhoto = hold.classList.contains("sheen");
  out.peakAnims = peak;
  out.sheenAnim = getComputedStyle(hold, "::after").animationName;

  /* --- hero subject: deferred off the LCP path, so wait for it --- */
  for (let i = 0; i < 240; i++) {
    if (document.querySelector(".h-plate")) break;
    await wait(50);
  }
  const plate = document.querySelector(".h-plate");
  out.heroPlate    = !!plate;
  out.heroDiscLit  = document.querySelector(".h-disc").classList.contains("lit");
  out.heroPlateMask = plate ? getComputedStyle(plate).maskImage : "";
  // offsetWidth: the disc is still scaling in, and a rect would measure the
  // animation rather than the layout.
  out.heroPlateW   = plate ? plate.offsetWidth : 0;
  out.plateHidden  = document.querySelector(".h-disc").getAttribute("aria-hidden") === "true";
  // The canvas must fill its disc. A replaced element under inset:0 falls back
  // to its intrinsic size, which left it letterboxed and squashed the plate.
  const dsc = document.querySelector(".h-disc");
  out.discBox  = dsc ? [Math.round(dsc.getBoundingClientRect().width), Math.round(dsc.getBoundingClientRect().height)] : [0,0];
  out.plateBox = plate ? [Math.round(plate.getBoundingClientRect().width), Math.round(plate.getBoundingClientRect().height)] : [0,0];
  out.catalogueGone = !document.querySelector(".h-scale, .h-record, .h-plateinfo");

  // The screen must not hold an always-on rAF. Let the transition finish,
  // then watch the paint counter across a quiet window that is deliberately
  // shorter than the 3600ms rotation dwell — an idle screen paints zero.
  await wait(1200);
  const p0 = window.__htPaints ? window.__htPaints() : -1;
  await wait(900);
  out.idleRepaints = window.__htPaints ? window.__htPaints() - p0 : -1;

  /* --- the screened ground --- */
  const fld = document.querySelector(".h-field");
  out.fieldPresent = !!fld;
  out.heroScreened = document.querySelector("#hero").classList.contains("screened");
  out.fieldPE      = fld ? getComputedStyle(fld).pointerEvents : "";
  // A full-bleed canvas that took pointer events would swallow the nav.
  out.ctaHit = (() => {
    const c = document.querySelector("#heroCta").getBoundingClientRect();
    const el = document.elementFromPoint(c.left + c.width / 2, c.top + c.height / 2);
    return !!(el && el.closest("#heroCta"));
  })();
  // the loupe has to actually repaint when the pointer moves over the hero
  const pl0 = window.__htPaints ? window.__htPaints() : 0;
  document.querySelector("#hero").dispatchEvent(
    new PointerEvent("pointermove", { clientX: 420, clientY: 300, bubbles: true }));
  await wait(500);
  out.loupePaints = (window.__htPaints ? window.__htPaints() : 0) - pl0;


  /* --- E: open, focus, exit --- */
  document.querySelector("#heroCta").focus();
  openSheet([{ label:"One" }, { label:"Two", warn:true }], "<ol><li>x</li></ol>", "Probe");
  out.focusOnOpen = document.activeElement && document.activeElement.id === "sheetDone";
  await f();
  out.cardAnim   = getComputedStyle(document.querySelector(".sheet-card")).animationName;
  out.chipDelays = [...document.querySelectorAll("#sheetChips .chip")]
    .map(el => getComputedStyle(el).animationDelay);

  closeSheet();
  out.closingClass  = sheet.classList.contains("closing");
  out.focusReturned = document.activeElement && document.activeElement.id === "heroCta";
  // Tab must not be yanked back into a modal the user already dismissed
  document.dispatchEvent(new KeyboardEvent("keydown", { key:"Tab", bubbles:true }));
  out.focusStolenWhileClosing = document.activeElement && document.activeElement.id === "sheetDone";
  await wait(300);
  out.sheetOpenAfterClose = sheet.hasAttribute("open");
  out.closingAfterClose   = sheet.classList.contains("closing");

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
async function probe(url, { width, height, reduced, script }) {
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

    const data = await evaluate(cdp, script || COLLECTOR);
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
const acts    = await probe(URL_, { width: 1280, height: 860, reduced: false, script: INTERACT });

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

/* --- hero subject --- */
// The failure this exists for is silent: anything added to the hero grows it
// past 100dvh, and the lime band quietly leaves the first screen.
check("the hero still fits one viewport with the disc in it", () => {
  for (const [w, p] of [[1280, desktop], [390, mobile]]) {
    assert(p.meta.heroH <= p.meta.clientHeight + 1,
      `${w}px: hero is ${p.meta.heroH}px in a ${p.meta.clientHeight}px viewport`);
    assert(p.meta.footTop < p.meta.clientHeight,
      `${w}px: the lime band starts at ${p.meta.footTop}, below the ${p.meta.clientHeight}px fold`);
  }
  return `1280 ${desktop.meta.heroH}/${desktop.meta.clientHeight}, 390 ${mobile.meta.heroH}/${mobile.meta.clientHeight}`;
});

check("the disc is not rendered below 1080px", () => {
  assert(mobile.meta.discDisplay === "none",
    `at 390px .h-disc display is "${mobile.meta.discDisplay}"`);
  assert(!mobile.meta.passPresent,
    "a 1080x1350 pass was rendered at 390px, where the disc is not even displayed");
  return "hidden, and nothing rendered into it";
});

check("the hero disc carries a screened plate", () => {
  assert(acts.heroPlate, ".h-plate never appeared — heroSubject() did not run");
  assert(acts.heroPlateW > 80, `.h-plate is only ${acts.heroPlateW}px wide`);
  return `${acts.heroPlateW}px canvas in the disc`;
});

check("the slat reveal opens and does not snap shut when it ends", () => {
  assert(acts.heroDiscLit, "the disc never got its `lit` class");
  // 9% is the band period: at 9% the opaque bands touch and the mask is open.
  // A `backwards` fill here would revert --slat to 0% and hide the plate.
  assert(/9%/.test(acts.heroPlateMask),
    `mask settled at "${acts.heroPlateMask}" — expected the bands fully open at 9%`);
  return "mask open at 9%";
});

// The spec is explicit: the loop runs only while something is live and stops
// itself otherwise. An always-on rAF is invisible until it is a battery bug.
check("the halftone loop stops when nothing is moving", () => {
  assert(acts.idleRepaints >= 0, "no paint counter — window.__htPaints is missing");
  assert(acts.idleRepaints === 0,
    `the screen repainted ${acts.idleRepaints} times while idle — the rAF never stopped`);
  return "0 repaints while idle";
});

check("the disc holds one subject and fills its canvas", () => {
  assert(acts.plateHidden, ".h-disc is not aria-hidden — the canvas is decoration");
  assert(acts.catalogueGone,
    "the rotating catalogue UI is still in the DOM — .h-scale/.h-record should be gone");
  // A canvas is a replaced element: under inset:0 with width:auto it falls
  // back to its intrinsic size and sits letterboxed, which squashes the
  // source plate without any error anywhere.
  assert(acts.plateBox[0] === acts.discBox[0] && acts.plateBox[1] === acts.discBox[1],
    `canvas is ${acts.plateBox.join("x")} inside a ${acts.discBox.join("x")} disc — ` +
    `letterboxed, so the plate is drawn squashed`);
  return `one subject, canvas ${acts.plateBox.join("x")} filling the disc`;
});

// Wide screens get the sun as the disc holding the pass; narrow ones have no
// room for a disc, so the plate draws the sun itself, low, rising out of the
// lime band. Both must actually put ink down there.
check("the sun reaches the bottom of the hero at 390 and 1280", () => {
  for (const [w, p] of [[1280, desktop], [390, mobile]]) {
    assert(p.meta.fieldInkLow > 0.01,
      `${w}px: the ground canvas has ${p.meta.fieldInkLow} ink in its bottom third — no sun, no palms`);
  }
  return `1280 ${desktop.meta.fieldInkLow}, 390 ${mobile.meta.fieldInkLow}`;
});

check("the hero ground is screened and stays out of the pointer's way", () => {
  assert(acts.fieldPresent, ".h-field is missing — the ground was never screened");
  assert(acts.heroScreened,
    "#hero never got `screened`, so the CSS dot field is still stacked under the canvas");
  assert(acts.fieldPE === "none",
    `.h-field has pointer-events: ${acts.fieldPE} — a full-bleed canvas will swallow the nav`);
  assert(acts.ctaHit, "#heroCta is not the top element at its own centre — something covers it");
  assert(acts.loupePaints > 0, "moving the pointer over the hero repainted nothing — no loupe");
  return `screened, pointer-events none, ${acts.loupePaints} loupe repaints`;
});

check("reduced motion shows the plate with no slat and no disc entrance", () => {
  assert(reduced.meta.passPresent, "reduced motion never rendered the hero plate");
  assert(!reduced.meta.discLit,
    "the `lit` class was applied under reduced motion — the disc and slats will animate");
  return "pass at rest, unanimated";
});

/* --- B. ambient --- */
check("ambient drift and badge sway run alongside the entrance", () => {
  assert(acts.heroDotsAnim.includes("hDrift"),
    `#hero::before animation-name is "${acts.heroDotsAnim}" — the drift is missing or replaced the entrance`);
  assert(acts.heroDotsAnim.includes("hDots"),
    `#hero::before lost its entrance: "${acts.heroDotsAnim}"`);
  assert(acts.badgeAnim.includes("hSway") && acts.badgeAnim.includes("hBadge"),
    `.badge animation-name is "${acts.badgeAnim}" — entrance and sway must stack, not replace`);
  return `${acts.heroDotsAnim} · ${acts.badgeAnim}`;
});

check("#heroCta has no idle pulse", () => {
  assert(acts.ctaAnim === "none",
    `#heroCta is animating "${acts.ctaAnim}" — it competes with the badge and reads as a nag`);
  return "none";
});

/* --- D. card beat --- */
// The whole point of the beat is that it marks a rare event. render() runs
// on every keystroke, so wiring the beat there would strobe the canvas.
check("typing does not fire the card beat", () => {
  assert(acts.sheenAfterKeystroke === false, "a keystroke added .sheen — the beat is wired to render()");
  assert(acts.animsAfterKeystroke <= acts.baseAnims,
    `a keystroke started ${acts.animsAfterKeystroke - acts.baseAnims} animation(s) on .canvas-hold`);
  return "silent on input";
});

check("loading a photo fires the card beat once", () => {
  assert(acts.sheenAfterPhoto, ".sheen never appeared — the sheen sweep did not run");
  assert(acts.peakAnims > acts.baseAnims,
    `.canvas-hold peaked at ${acts.peakAnims} animations vs ${acts.baseAnims} at rest — the scale pop did not run`);
  assert(acts.sheenAnim.includes("cardSheen"),
    `::after animation-name is "${acts.sheenAnim}"`);
  return `sheen + pop (${acts.baseAnims} -> ${acts.peakAnims} animations)`;
});

/* --- E. share modal --- */
check("modal focus lands on Got it immediately, not behind the animation", () => {
  assert(acts.focusOnOpen, "focus is not on #sheetDone right after openSheet()");
  assert(acts.cardAnim.includes("cardIn"), `.sheet-card animation-name is "${acts.cardAnim}"`);
  return "focused synchronously, card animating";
});

check("chips stagger by 60ms", () => {
  assert(acts.chipDelays.join(",") === "0s,0.06s",
    `chip animation-delays are ${JSON.stringify(acts.chipDelays)}`);
  return acts.chipDelays.join(" -> ");
});

check("closing animates out, returns focus, and releases the tab trap", () => {
  assert(acts.closingClass, "no .closing class — the exit animation was skipped");
  assert(acts.focusReturned, "focus did not return to the opener");
  assert(!acts.focusStolenWhileClosing,
    "Tab was yanked back into the modal during its exit — the trap still thinks it is open");
  assert(!acts.sheetOpenAfterClose, "#sheet still has the open attribute after the exit");
  assert(!acts.closingAfterClose, ".closing was left behind, so the next open starts mid-exit");
  return "fades out, unmounts, focus restored";
});

// splitMark() swaps the wordmark's text for per-letter inline-blocks, and
// between that and the font settling the .wd spans measure ~239px instead of
// 120. The wordmark is one line throughout — the line box is not. Unpinned,
// that is a layout shift in the LCP element.
check("the hero does not reflow between first paint and settling", () => {
  for (const [n, p] of [["1280", desktop], ["390", mobile], ["reduced", reduced]]) {
    assert(p.meta.markHEarly === p.meta.markH,
      `${n}: wordmark is ${p.meta.markHEarly}px at first paint and ${p.meta.markH}px once settled`);
    assert(p.meta.heroHEarly === p.meta.heroH,
      `${n}: hero is ${p.meta.heroHEarly}px at first paint and ${p.meta.heroH}px once settled`);
  }
  return `mark ${desktop.meta.markH}px and hero ${desktop.meta.heroH}px, stable from first paint`;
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
