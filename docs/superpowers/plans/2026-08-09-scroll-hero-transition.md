# Scroll-driven Hero → Form Transition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the click-driven hero→app section swap with a scroll-linked descent — the hero illustration pushes in while the generator panel tilts up from the floor carrying a reflection of the hero.

**Architecture:** One named CSS view timeline (`--panel`) declared on `#app` and consumed by four elements. No JavaScript drives the motion; `enterApp()` shrinks to a scroll-to. Everything nests inside a single `@media (prefers-reduced-motion: no-preference) { @supports (animation-timeline: view()) { … } }` guard, so browsers without support and users with reduced motion get exactly today's layout with no dead scroll.

**Tech Stack:** Vanilla HTML/CSS/JS in a single `index.html`, no build step. Verification by `node test/render-harness.mjs` (existing, 22 checks) plus a new headless-Chrome scroll probe.

**Spec:** `docs/superpowers/specs/2026-08-09-scroll-hero-transition-design.md`

## Global Constraints

- `npm test` must stay **22/22** at every commit.
- All UI/motion JS goes **below** the `/* ===== 5. RENDER LOOP` marker (`index.html:1570`). The harness slices source between `const HASHTAG` and that marker and runs it in Node with only `document.createElement` stubbed — anything above it touching `querySelector`, `window`, or `matchMedia` breaks all 22 checks.
- Animate **only** `transform` and `opacity`. No `width`, `height`, `top`, `left`, `box-shadow`, or `filter` on full-bleed elements.
- Never apply a `transform` or `filter` to `#preview`. Animate `.canvas-hold` instead.
- Never split, letter-space, or per-glyph transform `गोवा`.
- `prefers-reduced-motion: reduce` skips everything, including layout changes (`.hero-stage` height, `#hero` sticky).
- A start state must never live in a base rule when an animation owns it — start states go in `from`/`0%` keyframes with `animation-fill-mode` covering them.
- Perspective is applied via the `perspective()` **transform function** on `#app`, never the `perspective` **property** on an ancestor (that would make the ancestor a containing block for `position: fixed`, capturing `.sheet` and `.toast`).
- All scrubbed animations use `animation-timing-function: linear`.
- Resting contrast values in `ANIMATION-HANDOFF.md` § "Accessibility checklist" must not regress.
- `#heroCta` stays clickable at first paint and jumps straight to the form.

---

### Task 1: Scroll-state probe harness

Builds the browser-side check this feature will be developed against. Every assertion here passes against the **current** code — it is a regression net installed before the refactor, not a red test.

**Files:**
- Create: `test/scroll-probe.mjs`
- Modify: `package.json` (add `probe` script)

**Interfaces:**
- Consumes: nothing.
- Produces: `npm run probe` — exits 0 on pass, 1 on failure, 0 with a SKIPPED notice when no Chrome binary is found. Later tasks add assertions to the `CASES` array in this file.

- [ ] **Step 1: Write the probe harness**

Create `test/scroll-probe.mjs`:

```js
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
import { readFileSync, existsSync } from "node:fs";
import { execFile } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { mkdtempSync, writeFileSync } from "node:fs";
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

  out.meta.innerWidth   = innerWidth;
  out.meta.innerHeight  = innerHeight;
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
    Math.round(r.width) >= innerWidth - 1 && Math.round(r.height) >= innerHeight - 1;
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
    `sheet does not cover viewport (top=${desktop.meta.sheetTop}) — a transformed ancestor likely captured position:fixed`);
  return `covers ${desktop.meta.innerWidth}x${desktop.meta.innerHeight}`;
});

check("no horizontal overflow at 1280 or 390", () => {
  for (const [w, probe] of [[1280, desktop], [390, mobile]]) {
    for (const [label, s] of Object.entries(probe.samples)) {
      assert(s.scrollWidth <= probe.meta.innerWidth + 1,
        `${w}px ${label}: scrollWidth ${s.scrollWidth} > ${probe.meta.innerWidth}`);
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
```

- [ ] **Step 2: Add the npm script**

In `package.json`, add to `"scripts"`:

```json
"probe": "node test/scroll-probe.mjs"
```

- [ ] **Step 3: Run the probe against current code**

Run: `npm run probe`
Expected: **6/6 passed**. Every assertion describes behaviour that already holds. If `#preview carries no transform` fails now, stop — something is already wrong.

- [ ] **Step 4: Run the render harness**

Run: `npm test`
Expected: `22/22 passed`

- [ ] **Step 5: Commit**

```bash
git add test/scroll-probe.mjs package.json
git commit -m "test: scroll-state probe harness

Headless-Chrome check for the regressions that are invisible by eye:
a transform landing on #preview, a fixed overlay captured by an ancestor
containing block, horizontal overflow, reduced-motion end states.

Skips cleanly when Chrome is absent. 6/6 against current code."
```

---

### Task 2: Retire the click swap, put both sections in one document

Removes § C of the old handoff spec. After this task the page has no hero→app motion at all — hero and app simply stack and scroll. This is deliberate: it isolates the structural change from the motion.

**Files:**
- Modify: `index.html:325-346` (delete the `.leaving` / `.entering` CSS block)
- Modify: `index.html:283-284` (`#hero[hidden]` / `#app[hidden]`)
- Modify: `index.html:426,461` (wrap `<section id="hero">` in `.hero-stage`)
- Modify: `index.html:464` (`<div id="app" hidden>`)
- Modify: `index.html:1872-1901` (`enterApp` and the hash handler)

**Interfaces:**
- Consumes: `REDUCED` (`index.html:1830`, `const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches`).
- Produces: `.hero-stage` wrapper element and an `#app` with no `hidden` attribute — Task 3 attaches the timeline to both. `enterApp()` keeps its name and stays bound to `#heroCta`.

- [ ] **Step 1: Add the red assertion**

In `test/scroll-probe.mjs`, add after the `reduced motion leaves the canvas visible` check:

```js
check("the form is reachable by scrolling, without clicking Create", () => {
  assert(!desktop.meta.appHidden, "#app still carries the hidden attribute");
  assert(desktop.samples.end.appVisible, "#app is not rendered at the bottom of the page");
  return "#app in the document from first paint";
});
```

- [ ] **Step 2: Run the probe to verify it fails**

Run: `npm run probe`
Expected: **6/7**, failing with `#app still carries the hidden attribute`.

- [ ] **Step 3: Delete the click-transition CSS**

Delete `index.html` lines 325-346 entirely — the whole `/* ---------- C. hero -> app ---------- */` block through `#app.entering .stage {animation-delay:360ms}`, including the `heroOut`, `appIn` and `riseIn` keyframes.

- [ ] **Step 4: Replace the hidden-state rules**

Replace `index.html:283-284`:

```css
  #hero[hidden]{display:none}
  #app[hidden]{display:none}
```

with:

```css
  #hero[hidden]{display:none}
  /* #app is no longer hidden — it is the panel the hero scrolls into, and
     display:none cannot participate in a scroll timeline. */
```

- [ ] **Step 5: Wrap the hero in a scroll stage**

At `index.html:426`, change:

```html
<section id="hero">
```

to:

```html
<div class="hero-stage">
<section id="hero">
```

At `index.html:461`, change:

```html
</section>
```

to:

```html
</section>
</div><!-- /.hero-stage -->
```

- [ ] **Step 6: Unhide the app**

At `index.html:464`, change `<div id="app" hidden>` to `<div id="app">`.

- [ ] **Step 7: Rewrite enterApp**

Replace `index.html:1872-1901` with:

```js
/* Create is the instant path: it skips the scroll cinematic entirely and
   drops you straight on the form. The scroll transition is for people who
   scroll; it must never become a tax on people who don't. */
function enterApp(){
  const app = $("#app");
  if(location.hash !== "#create") history.replaceState(null, "", "#create");
  app.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
  render();
  // A click is a user action, so moving focus is correct here. Scrolling is
  // not, which is why the scrubbed path has no focus call at all.
  const first = $(".tabs button[data-mode]");
  if(first) first.focus({ preventScroll:true });
}
$("#heroCta").addEventListener("click", enterApp);
if(location.hash === "#create") $("#app").scrollIntoView({ block:"start" });
```

- [ ] **Step 8: Run the probe**

Run: `npm run probe`
Expected: **7/7 passed**

- [ ] **Step 9: Run the render harness**

Run: `npm test`
Expected: `22/22 passed`

- [ ] **Step 10: Check by hand**

Open the page. Confirm: hero renders and its entrance animation still plays; scrolling reveals the form below it; clicking **Create** jumps to the form and focuses the Builder Pass tab; reloading with `#create` lands on the form.

- [ ] **Step 11: Commit**

```bash
git add index.html test/scroll-probe.mjs
git commit -m "refactor: hero and app share one scroll document

Removes the hidden-section swap. display:none cannot participate in a
scroll timeline, so #app is in the document from first paint and
enterApp() becomes a scroll-to. Create keeps its job as the instant path.

No motion yet — this isolates the structural change. 22/22, probe 7/7."
```

---

### Task 3: The view timeline, panel flip and hero push-in

**Files:**
- Modify: `index.html` — insert a new block immediately after the `.h-foot` entrance rule (currently `index.html:323`) and before the `@media(max-width:560px)` word-block override.

**Interfaces:**
- Consumes: `.hero-stage` and unhidden `#app` from Task 2; `--ease-*` and `--dur-*` tokens from `:root`.
- Produces: the `--panel` named view timeline, consumed by `#app::before` in Task 4 and `.canvas-hold` in Task 5 via `animation-timeline: --panel`.

- [ ] **Step 1: Add the red assertions**

In `test/scroll-probe.mjs`, add after the Task 2 check:

```js
check("panel is tilted at the top of the scroll and flat at the end", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  assert(hasTransform(desktop.samples.top.appTransform),
    "#app is flat at scroll top — the flip is not running");
  assert(!hasTransform(desktop.samples.end.appTransform) ||
         desktop.samples.end.appTransform.startsWith("matrix(1,"),
    `#app is still tilted at the end: ${desktop.samples.end.appTransform}`);
  return "tilted at top, flat at end";
});

check("hero illustration is pushed in and faded by the end", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  assert(hasTransform(desktop.samples.end.heroBodyTr),
    ".h-body has no transform at the end — the push-in is not running");
  return "push-in running";
});

check("scroll range is at least one extra viewport", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  assert(desktop.meta.scrollRange >= desktop.meta.innerHeight,
    `scroll range ${desktop.meta.scrollRange} < viewport ${desktop.meta.innerHeight}`);
  return `${desktop.meta.scrollRange}px of scroll`;
});

check("reduced motion adds no extra scroll", () => {
  assert(reduced.meta.scrollRange < desktop.meta.innerHeight * 1.5,
    `reduced-motion page has ${reduced.meta.scrollRange}px of scroll — the 200dvh stage leaked outside the guard`);
  return `${reduced.meta.scrollRange}px`;
});
```

- [ ] **Step 2: Run the probe to verify they fail**

Run: `npm run probe`
Expected: **7/11**, with `#app is flat at scroll top — the flip is not running` and `.h-body has no transform at the end`.

Note: `reduced motion adds no extra scroll` passes already — it is there to catch the guard-placement mistake introduced in the next step if it is done wrong.

- [ ] **Step 3: Add the scroll block**

Insert into `index.html` immediately after the `.h-foot` entrance rule (currently line 323):

```css
  /* ---------- C. hero -> form, scroll-linked ----------
     One named view timeline drives everything. `entry 0% -> 100%` is exactly
     "as #app travels from just below the fold to fully entered" — one
     viewport, declared rather than computed in a scroll listener.

     The whole block is guarded twice. Both the layout changes (stage height,
     sticky) and the animations must sit inside: left outside, a reduced-motion
     or unsupporting browser gets a dead viewport of scrolling past a pinned
     hero with nothing happening. */
  @media (prefers-reduced-motion: no-preference){
   @supports (animation-timeline: view()){

    .hero-stage{ height:200dvh }
    #hero{ position:sticky; top:0; height:100dvh }

    body{ timeline-scope:--panel }
    #app{ view-timeline:--panel block }

    /* Perspective is the transform FUNCTION, never the ancestor property —
       the property makes its element a containing block for position:fixed,
       which would capture .sheet and .toast. */
    @keyframes panelRise{
      from{ transform:perspective(1200px) rotateX(-72deg) }
      to  { transform:perspective(1200px) rotateX(0deg) }
    }
    /* opacity holds until 55% so the type stays readable through most of
       the push, then leaves before the panel lands */
    @keyframes heroPush{
      from{ transform:scale(1);   opacity:1 }
      55% { opacity:1 }
      to  { transform:scale(1.6); opacity:0 }
    }

    #app, .h-body{
      animation-timeline:--panel;
      animation-range:entry 0% entry 100%;
      /* linear is mandatory: an ease curve on a scrubbed timeline decouples
         motion from the finger — push 10%, move 2%, reads as lag */
      animation-timing-function:linear;
      animation-fill-mode:both;
    }
    #app    { animation-name:panelRise; transform-origin:50% 100% }
    .h-body { animation-name:heroPush }

   }
  }
```

- [ ] **Step 4: Run the probe**

Run: `npm run probe`
Expected: **11/11 passed**

- [ ] **Step 5: Run the render harness**

Run: `npm test`
Expected: `22/22 passed`

- [ ] **Step 6: Check by hand**

Scroll slowly from the top. The hero should stay pinned while the wordmark block grows and fades, and the panel should swing up from lying-away to upright — **wide at the top, narrow at the bottom**. If the trapezoid is inverted (narrow at top), the `rotateX` sign or `transform-origin` is wrong.

- [ ] **Step 7: Commit**

```bash
git add index.html test/scroll-probe.mjs
git commit -m "feat: scroll-linked hero push-in and panel flip

One named view timeline (--panel) on #app, consumed by #app and .h-body.
Zero JS. Guarded by prefers-reduced-motion AND @supports so the fallback
is exactly the previous layout with no dead scroll.

Perspective via the transform function, not the ancestor property, so
.sheet and .toast keep position:fixed. 22/22, probe 11/11."
```

---

### Task 4: The reflection layer

**Files:**
- Modify: `index.html` — add `#app::before` rules inside the `@supports` block from Task 3.

**Interfaces:**
- Consumes: the `--panel` timeline from Task 3; `--lime` from `:root`.
- Produces: nothing later tasks depend on.

- [ ] **Step 1: Add the red assertion**

In `test/scroll-probe.mjs`, add:

```js
check("reflection is present at the top and gone by the end", () => {
  if (!desktop.meta.hasViewTL) return "SKIPPED — no scroll-timeline support";
  const top = Number(desktop.samples.top.appReflectOp);
  const end = Number(desktop.samples.end.appReflectOp);
  assert(top > 0.05, `reflection opacity at top is ${top} — layer is not rendering`);
  assert(end < 0.02, `reflection opacity at end is ${end} — it should be gone`);
  return `${top} at top, ${end} at end`;
});
```

- [ ] **Step 2: Run the probe to verify it fails**

Run: `npm run probe`
Expected: **11/12**, failing with `reflection opacity at top is 0`.

- [ ] **Step 3: Add the reflection**

Inside the `@supports` block from Task 3, immediately after the `.h-body { animation-name:heroPush }` line:

```css
    /* The panel catches the hero. It mirrors only what a pseudo-element can
       reproduce exactly — the halftone declaration is copied verbatim from
       #hero::before, and .h-foot's lime band is the nearest bright thing
       above the hinge. A `content:` string was rejected: .h-mark is a
       two-font lockup with a rotated magenta badge, so a text mirror would
       not match its source and would read as a bug.

       No blur() — a blurred full-bleed surface recomposited under a rotateX
       every scroll frame busts the mid-range Android budget. The mask
       carries the falloff for free. */
    @keyframes panelReflect{
      from{ opacity:.18 }
      80% { opacity:0 }
      to  { opacity:0 }
    }
    #app::before{
      content:"";
      position:absolute; left:0; right:0; top:0; height:46vh;
      pointer-events:none; z-index:1;
      transform:scaleY(-1);
      transform-origin:50% 0;
      background-image:
        linear-gradient(to top, rgba(143,187,44,.55), transparent 42%),
        radial-gradient(#FFD400 1.4px, transparent 1.5px);
      background-size:auto, 15px 15px;
      -webkit-mask-image:linear-gradient(#000, transparent 60%);
      mask-image:linear-gradient(#000, transparent 60%);
      animation:panelReflect linear both;
      animation-timeline:--panel;
      animation-range:entry 0% entry 100%;
    }
    #app{ position:relative }
```

- [ ] **Step 4: Run the probe**

Run: `npm run probe`
Expected: **12/12 passed**

- [ ] **Step 5: Run the render harness**

Run: `npm test`
Expected: `22/22 passed`

- [ ] **Step 6: Check by hand**

Scroll slowly. As the panel rises, its upper face should carry a faint mirrored dot field with a lime wash near the hinge, fading out before the panel lands flat. It must be gone by the time the form is usable — a lingering wash over the roster is a bug.

- [ ] **Step 7: Commit**

```bash
git add index.html test/scroll-probe.mjs
git commit -m "feat: reflection on the rising panel

Mirrors the halftone field and .h-foot's lime band — the two things a
pseudo-element can reproduce exactly. No blur; a static mask carries the
falloff at no per-frame cost. 22/22, probe 12/12."
```

---

### Task 5: Canvas reveal and mobile tuning

**Files:**
- Modify: `index.html` — `.canvas-hold` rules inside the `@supports` block, plus a `max-width:560px` override nested inside it.

**Interfaces:**
- Consumes: the `--panel` timeline from Task 3.
- Produces: nothing later tasks depend on.

- [ ] **Step 1: Add the red assertions**

In `test/scroll-probe.mjs`, add:

```js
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
  assert(Number(mobile.samples.top.appReflectOp) < 0.02,
    `reflection still rendering at 390px: ${mobile.samples.top.appReflectOp}`);
  assert(hasTransform(mobile.samples.top.appTransform), "panel is flat at 390px");
  return "reflection dropped, tilt present";
});
```

- [ ] **Step 2: Run the probe to verify they fail**

Run: `npm run probe`
Expected: **12/14**, failing with `.canvas-hold opacity at top is 1` and `reflection still rendering at 390px`.

- [ ] **Step 3: Add the canvas reveal and mobile overrides**

Inside the `@supports` block, after the `#app{ position:relative }` line:

```css
    /* The preview resolves as the panel arrives, so #preview is never seen
       through a 3D transform. opacity lives on .canvas-hold, never on
       #preview, and only in this keyframe — a base rule here would leave
       reduced-motion users with a permanently invisible canvas. */
    @keyframes canvasArrive{
      from{ opacity:0 }
      85% { opacity:0 }
      to  { opacity:1 }
    }
    .canvas-hold{
      animation:canvasArrive linear both;
      animation-timeline:--panel;
      animation-range:entry 0% entry 100%;
    }

    @media (max-width:560px){
      /* -72deg on a 390px-wide panel foreshortens it into an unreadable
         sliver, and a second composited layer is where a low-end Android
         starts dropping frames */
      @keyframes panelRise{
        from{ transform:perspective(900px) rotateX(-48deg) }
        to  { transform:perspective(900px) rotateX(0deg) }
      }
      #app::before{ display:none }
    }
```

- [ ] **Step 4: Run the probe**

Run: `npm run probe`
Expected: **14/14 passed**

- [ ] **Step 5: Run the render harness**

Run: `npm test`
Expected: `22/22 passed`

- [ ] **Step 6: Check by hand at 390px**

In device emulation at 390×844: no horizontal scroll, the panel tilt is gentler, no reflection, and the pass preview fades in only as the panel lands.

- [ ] **Step 7: Commit**

```bash
git add index.html test/scroll-probe.mjs
git commit -m "feat: canvas reveal and mobile tuning for the panel flip

.canvas-hold fades in over the final 15% so #preview is never seen through
a 3D transform. Under 560px the tilt eases to -48deg and the reflection
layer drops. 22/22, probe 14/14."
```

---

### Task 6: Update the handoff spec and sweep the verify list

**Files:**
- Modify: `ANIMATION-HANDOFF.md` § C and § Verification

**Interfaces:**
- Consumes: everything built in Tasks 2-5.
- Produces: nothing.

- [ ] **Step 1: Replace section C**

In `ANIMATION-HANDOFF.md`, replace the whole `### C. Hero → app — on Create` section with:

```markdown
### C. Hero → form — scroll-linked

**Superseded the click swap on 2026-08-09.** Full spec:
`docs/superpowers/specs/2026-08-09-scroll-hero-transition-design.md`.

Hero and form live in one scroll document. `#hero` is sticky inside a
200dvh `.hero-stage`; `#app` declares a `--panel` view timeline that four
layers consume over `entry 0% → 100%`, all `linear`.

| Layer | entry 0% | entry 100% |
|---|---|---|
| `.h-body` | `scale(1)`, opacity 1 | `scale(1.6)`, opacity 0 (holds to 55%) |
| `#app` | `rotateX(-72deg)` | `rotateX(0)` |
| `#app::before` | opacity `.18` | 0 (gone by 80%) |
| `.canvas-hold` | opacity 0 | 1 (fades over the final 15%) |

Everything nests inside
`@media (prefers-reduced-motion: no-preference) { @supports (animation-timeline: view()) { … } }` —
layout changes included, or the fallback gets a dead viewport of scroll.

`#heroCta` remains the instant path and skips the cinematic entirely.
Perspective is the `perspective()` transform function, never the ancestor
property: the property would make its element a containing block for
`position: fixed` and capture `.sheet` and `.toast`.
```

- [ ] **Step 2: Replace the Verification block**

Replace the ```bash npm test ...``` block under `## Verification` with:

```markdown
```bash
npm test       # render harness — must stay 22/22
npm run probe  # scroll-state probe — must stay 14/14
```
```

- [ ] **Step 3: Run both suites**

Run: `npm test && npm run probe`
Expected: `22/22 passed` then `14/14 passed`

- [ ] **Step 4: Walk the spec's manual verify list**

From the spec's Verification section, confirm by hand the items the probe cannot cover:

- Disable scroll-timeline support (Chrome → `chrome://flags` → *Experimental Web Platform features* off, or test in a browser without `animation-timeline`) and confirm the page is exactly the pre-change layout with no dead scroll. **Not automated:** Chrome exposes no stable flag to disable `animation-timeline` for a headless run.
- `.stage { position: sticky }` still sticks while scrolling the form column.
- Tab from the hero into the form without scrolling; confirm the panel flattens and the focused control is usable.
- 4× CPU throttle: the scrub holds 60fps.
- LCP not regressed vs `git stash` baseline.

- [ ] **Step 5: Commit**

```bash
git add ANIMATION-HANDOFF.md
git commit -m "docs: handoff section C is now the scroll-linked transition

Replaces the click-swap spec with the shipped scroll timeline and points
at the full design doc. Adds npm run probe to the verification block."
```

---

## Self-Review

**Spec coverage.** Architecture → Task 2 (structure) + Task 3 (timeline). Keyframe map rows 1-2 → Task 3; row 3 → Task 4; row 4 → Task 5. Reflection rationale → Task 4. Fallback/reduced-motion single guard → Task 3 Step 3, asserted by `reduced motion adds no extra scroll`. `.canvas-hold` start state in keyframe only → Task 5 Step 3. Focus rules → Task 2 Step 7. Responsive → Task 5. Code-changes list → Task 2. Verification list → Task 1 and Task 6 Step 4; the fallback-path item is explicitly marked not-automatable with the reason.

**Not covered by design:** § B ambient drift pausing offscreen is listed in the spec as *carried forward*, not in scope. No task, correctly.

**Placeholder scan.** No TBD/TODO. Every code step carries literal content. Test assertions are written out per task rather than referenced.

**Type consistency.** `--panel` is the timeline name in Tasks 3, 4, 5. Keyframe names `panelRise`, `heroPush`, `panelReflect`, `canvasArrive` are each defined once and referenced consistently; `panelRise` is deliberately redefined inside the `max-width:560px` block in Task 5, which is a legal same-name override and is called out in its comment. Probe field names (`appTransform`, `appReflectOp`, `canvasHoldOp`, `heroBodyTr`, `previewTr`, `previewFilter`, `appVisible`, `scrollRange`, `hasViewTL`, `appHidden`) are defined in the Task 1 collector and used unchanged in Tasks 2-5. `hasTransform` and `assert` helpers are defined in Task 1.

**One risk carried into execution.** `#app { view-timeline: --panel block }` makes `#app` its own timeline subject while also consuming that timeline. This is legal, but if Chrome resolves the range unexpectedly the flip may complete too early. If Task 3 Step 6 shows the panel landing before it reaches the viewport centre, switch `animation-range` to `entry 0% cover 50%` and re-run the probe.
