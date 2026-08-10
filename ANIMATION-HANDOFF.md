# Handoff Spec: Hero + App Motion

**Target:** `index.html` (single file, no build step)
**Goal:** the hero should feel like an event title sequence, without costing the "instant" quality the whole submission is judged on.

---

## Read this first — five things that will silently break

These aren't style notes. Each one has already bitten this codebase or will.

**1. Animation JS goes *below* the `5. RENDER LOOP` comment.**
`test/render-harness.mjs` extracts the source between `const HASHTAG` and the comment block preceding `/* ===== 5. RENDER LOOP`, then runs it in Node with only `document.createElement` stubbed. Anything you add in that region that touches `querySelector`, `window`, or `matchMedia` will crash all 22 tests. Put motion code after the marker, with the rest of the UI code.

**2. The wordmark is the LCP element.**
`.h-mark` is the largest text on first paint. Starting it at `opacity: 0` behind a 600ms delay moves Largest Contentful Paint by 600ms. Animate `transform` and let opacity start at or near 1, or keep any fade under ~150ms. Measure LCP before and after.

**3. `prefers-reduced-motion` currently only covers CSS.**
The existing guard is:
```css
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{transition:none !important;animation:none !important}
}
```
That kills CSS animations but *not* Web Animations API or JS-driven values. Any JS motion must check explicitly:
```js
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
```
and skip to the end state.

**4. Don't gate interactivity on the intro.**
`#heroCta` must be clickable at first paint. If someone clicks Create at 200ms, the intro should be abandoned, not awaited.

**5. Don't animate `#preview`.**
It's a canvas holding rasterised output. Scaling or filtering it makes the preview look soft and misrepresents the export. Animate `.canvas-hold` (the wrapper) instead. Transforms on the element don't affect `toBlob`, which reads the backing store — but visually it's misleading, so don't.

Bonus: the QR lives *inside* the canvas raster, so CSS can't damage it. Just never add anything to the canvas render path itself.

---

## Current DOM

```
#hero                       full-viewport, display:flex column
  ::before                  halftone dot field, radial-gradient tile + radial mask
  ::after                   lower halftone, lime dots, linear mask
  .h-nav                    .h-studio · .h-navspace ( a.h-ghost, button#heroCta.h-cta )
  .h-body                   .h-mark ( text + span.badge ) · .h-bar · .h-sub · ul.h-feats > li
  .h-foot                   solid lime band
#app                        the generator — hinges up on scroll, see § C
  ::before                  reflection of the hero caught on the panel face
  .wrap > header.top, h1, .sub, .grid ( .panel×3, .stage > .canvas-hold > canvas#preview )
.sheet[open]                share modal → .sheet-card > .sheet-chips > .chip
```

Hero and form are one scroll document. `#app` is never `hidden` —
`display:none` cannot participate in a scroll timeline.

---

## Design tokens

Existing, in `:root`:

| Token | Value | Usage |
|---|---|---|
| `--sun` | `#FFD400` | accent, focus rings, wordmark |
| `--txt` | `#EDE7DC` | body text |
| `--dim` / `--dim-2` | `#8E8B84` / `#7E7A73` | labels / smallest text |
| `--edge` | `#5E5E6C` | control borders (3:1, WCAG 1.4.11) |
| `--tap` | `44px` | minimum target |

Hero palette (not yet tokenised — **do that as step one**):

| Proposed token | Value | Usage |
|---|---|---|
| `--hero-0` | `#042416` | gradient top |
| `--hero-1` | `#07472C` | gradient mid |
| `--hero-2` | `#0B5D3B` | gradient bottom |
| `--lime` | `#8FBB2C` | footer band, lower dots |
| `--magenta` | `#E8286B` | गोवा badge, CTA shadow |
| `--cream` | `#FDF6E3` | hero body copy |
| `--ink-goa` | `#08331F` | text on lime |

**Add motion tokens:**

| Token | Value | Usage |
|---|---|---|
| `--dur-fast` | `140ms` | hovers, chips |
| `--dur-base` | `260ms` | modal, panel entrances |
| `--dur-slow` | `520ms` | bar wipe, hero→app |
| `--dur-hero` | `900ms` | halftone settle |
| `--ease-out` | `cubic-bezier(.22,1,.36,1)` | default entrance |
| `--ease-snap` | `cubic-bezier(.2,.9,.3,1.25)` | badge pop, modal |
| `--ease-inout` | `cubic-bezier(.65,0,.35,1)` | hero→app crossfade |

---

## Motion spec

### A. Hero entrance — on load, one shot

Total budget **1150ms**. Each row starts at the offset given.

| # | Element | At | Animation | Duration | Easing |
|---|---|---|---|---|---|
| 1 | `#hero::before` | 0 | `opacity 0→.5`, `scale(1.06)→1` | `--dur-hero` | `--ease-out` |
| 2 | `.h-nav` | 80 | `translateY(-12px)→0`, `opacity 0→1` | 420ms | `--ease-out` |
| 3 | `.h-mark` letters | 160 | per-letter `translateY(.32em)→0`, `opacity .0→1`, **stagger 26ms** | 460ms each | `--ease-out` |
| 4 | `.h-mark .badge` | after "HACKER" letters | `scale(.6)→1`, `rotate(-14deg)→-3.5deg` | 420ms | `--ease-snap` |
| 5 | `.h-bar` | 560 | `clip-path: inset(0 100% 0 0)` → `inset(0)` | `--dur-slow` | `--ease-out` |
| 6 | `.h-sub` | 640 | `translateY(10px)→0`, `opacity 0→1` | 420ms | `--ease-out` |
| 7 | `.h-feats li` | 720 | `scale(.9)→1`, `opacity 0→1`, **stagger 60ms** | 300ms each | `--ease-snap` |
| 8 | `.h-foot` | 900 | `translateY(100%)→0` | 420ms | `--ease-out` |

**Letter splitting.** `.h-mark` contains `HACKER<span class="badge">गोवा</span>HOUSE`. Split only the two Latin words; **never split गोवा** — Devanagari is a complex script and splitting it breaks shaping (the ो matra would detach). Split after `document.fonts.ready` so metrics are settled.

Accessibility: splitting destroys the accessible name. Set `aria-label="Hacker Goa House"` on `.h-mark` and `aria-hidden="true"` on the generated letter spans.

### A2. Hero subject — disc + live pass (≥1080px)

**Added 2026-08-09.** Plan:
`docs/superpowers/plans/2026-08-09-hero-disc-subject.md`.

At ≥1080px the hero is one centred column: wordmark, info bar, then a solid
gold disc carrying the **screened entry document**, feature chips on a single
line, then the paragraph. The whole group is centred; nothing is pinned to
the floor of the hero, because an auto margin there opens a 200px hole on a
1080px-tall screen. The disc rises
behind the bar on a negative margin so it tucks under the wordmark. `.h-row`
is `display:contents` at every width, so `order` alone does the rearranging
and the layout below 1080px is untouched.

The subject is the pass silhouette, drawn and screened — see § A3. Not stock
art, and not the rendered card: the hero demonstrates the product and ships
no new asset.

**`--disc-rise` stops at the wordmark's baseline and must not cross it.** The
wordmark and the disc are both gold: any letterform that laps onto the ink
disappears. At rise 158 the R of HACKER did exactly that. Riding higher means
knocking the type out to ink inside the circle — a second clipped copy — not
just moving the disc.

| Layer | From | To | Timing |
|---|---|---|---|
| `.h-disc.lit` | `scale(.8)`, opacity 0 | rest | 620ms `--ease-snap` |
| `.h-disc.lit .h-plate` | slats closed | open | 780ms `--ease-out`, +160ms |

Things that will bite whoever touches this next:

- **`renderPass()` must not run on the LCP path.** It produces a 1080×1350
  canvas. `scheduleHeroSubject()` waits for fonts (with a 2.5s cap, because a
  font that never resolves must not cost the hero its subject) and then a
  further 900ms. The slat reveal covers the arrival.
- **`scheduleHeroSubject()` has to be called below `const REDUCED`.** Calling
  it next to `heroSubject()` is a temporal-dead-zone `ReferenceError` that
  kills every script after it — including the share modal.
- **The slat mask is an `@property` percentage** animated `0% → 9%`, where 9%
  is the band period. Fill is `both`: with `backwards`, `--slat` reverts to
  its `0%` initial value the moment the animation ends and the mask closes
  over the card. If `@property` is unsupported the custom property never
  registers, the mask is invalid, and the card simply renders.
- **The hero must still fit 100dvh.** Adding the disc pushed it 53px over and
  moved the lime band below the fold; the wordmark's ceiling drops to
  `clamp(120px, 11vw, 158px)` at ≥1080px to pay for it, which also puts the
  lockup on one line. `npm run probe` now measures this — with `offsetTop`,
  not `getBoundingClientRect`, since the band enters on a `translateY(100%)`.
- **`.h-mark` carries an explicit one-line height at ≥1080px.** Between
  `splitMark()` swapping the text for per-letter inline-blocks and the font
  settling, the `.wd` spans measure ~239px instead of 120 — the wordmark is
  one line throughout, the line box is not. Unpinned that is a 119px layout
  shift in the LCP element. `flex-wrap: nowrap` goes with it, so a wider
  fallback face cannot turn the transient into a real wrap that the pinned
  height would then clip.
- **Measure the hero late, never at first paint.** Reading geometry during
  that transient made the probe report a 125px overflow and a 122px gap
  between the motion and reduced-motion builds. Neither was real.
- **`.h-row` is `display:contents` below 1080px**, so the narrow layout is
  byte-for-byte what it was and nothing is rendered into the hidden disc.

**Open:** whether mobile should get the disc at the cost of dropping two
feature chips. Not decided.

### A3. Halftone screen

**Added 2026-08-09.** Spec:
`docs/superpowers/plans/2026-08-09-halftone-screen.md`.

Every image in the hero is printed, not photographed: a source plate is
rasterised once to a ~300px offscreen canvas, then re-screened as a
two-colour dot lattice — black at 45°, spot at 15°.

Six rules, and getting any of them wrong is visible immediately:

1. `r = pitch * k * sqrt(coverage)`. Dot **area** tracks ink. Feeding
   coverage in directly reads as a scatter plot, not a print.
2. Two lattices at two angles, or the rosette moirés.
3. The spot plate prints only in shadow (`c > 0.5`, rescaled) and finer
   (0.46 vs 0.53). That is what colours the dense centre while the edges
   stay pure black.
4. `pitch = max(cell, sqrt(w*h / 4600))` caps the dot count.
5. One `beginPath()` and one `fill()` per plate, `moveTo(x+r, y)` before
   each `arc()`. A `fill()` per dot drops frames.
6. Skip `c <= 0.012` and `r < 0.22`.

Things that already went wrong here:

- **Each plate needs its own coverage array.** Sampling on the 45° lattice
  and drawing the 15° plate from it printed diagonal magenta streaks across
  bare paper — the positions mean nothing to each other.
- **The raking light must be `destination-out`.** `source-atop`'s output
  alpha is the backdrop's by definition, so it changes colour and leaves the
  alpha channel — the only thing sampled — untouched. Without the light a
  drawn silhouette is binary and screens as a stencil.
- **Coverage for the ground is tiny.** The field replaces a 1.4px dot on a
  15px grid, about 3% ink. At 0.6 coverage a full-viewport canvas produces
  13px dots on a 16px grid and the hero fills in solid — every word on it
  becomes unreadable. Peak is 0.048.
- **Freeze before you resample.** `covFrom` is frozen from the current
  interpolation *first*, then the new subject is sampled. That is what makes
  an interrupted transition continue rather than snap.
- **The loop must stop.** `requestAnimationFrame` runs only while `mix < 1`
  or the loupe is settling. `paint()` increments `window.__htPaints` purely
  so the probe can assert zero repaints while idle.
- **The field canvas is `pointer-events: none`** and the loupe is fed
  coordinates from `#hero`. A full-bleed canvas that took pointer events
  would swallow every click meant for the nav — the probe hit-tests
  `#heroCta` for exactly this.
- **The loupe is wired only for `(pointer: fine)`.** On touch, `pointermove`
  fires throughout a scroll, which would repaint a full-bleed canvas on
  every scroll frame for a magnifier nobody can aim.

- **One subject, the entry document.** A rotating catalogue of six mechanical parts (screw, bearing, rotor, extrusion, DIP-8, propeller) lived here briefly and was removed: it made the hero about the drawing technique instead of about the pass. The record line and scale bars went with it.
- **The pass is a drawn plate, not a screened render.** Screening the real
  1080×1350 canvas does not work: at the pitch the dot cap allows it is about
  60 dots across, and a card built from small type collapses into a grey
  slab. Raising the resolution enough to hold the type is exactly what the
  cap exists to prevent. The `pass` plate draws the silhouette instead —
  photo well, ruled name block, perforation, barcode and QR stub.
- **Disc subjects are nudged down by `offsetY`.** The top of the disc sits
  behind the info bar, so a centred subject is half-hidden.
- **The plate canvas needs explicit `width:100%; height:100%`, not just
  `inset:0`.** A canvas is a replaced element, so `width:auto` under `inset:0`
  resolves to its *intrinsic* size — which is whatever `htScreen` last wrote
  to the width attribute. That is a feedback loop, and it settled at 283×142
  inside a 340×340 disc. Before that, a stale `padding-bottom` on the disc
  letterboxed it to 340×261. Both squash the source plate silently; nothing
  errors. `npm run probe` now asserts canvas and disc are the same size.
- **A card's size in the disc has a geometric ceiling.** A 4:5 card centred in
  a circle fits until its height reaches 0.78 of the frame; past that the
  corners clip. With `offsetY` moving it off-centre, the usable ceiling is
  lower still.

### The sun, at both sizes

The `goa` plate draws the scene — rays, reflection, sea line, palms — around
a sun whose centre and radius are passed in, never assumed.

- **≥1080px:** the sun *is* `.h-disc`, a real gold circle holding the pass.
  The plate draws everything except its body (`sun.body = false`); screening
  a second circle behind a solid one prints a dotted ring around its edge.
- **<1080px:** there is no disc — the hero has no room for one — so the plate
  draws the body too, centred on the bottom edge so only the top arc shows,
  rising out of the lime band. Higher up it printed straight through the
  paragraph and took the body copy's contrast with it.

Palms size off `Math.min(w, h)`, not `h`. Off height they are right in
landscape and nearly twice too big in portrait, where they grew up the sides
and through the paragraph.

`npm run probe` measures ink in the bottom third of the ground canvas at both
widths, so the sun cannot silently vanish on phones. It has to be read late —
`heroField()` is deferred off the LCP path and the canvas is blank when the
early meta block runs.

`htScreen` still accepts `{ image }` and puts it through the photograph path
(auto-levels, then ink limit). Nothing uses it — the only photograph to hand
is the pass, and that is drawn for the reason above.

Canvas colours are literal hex — CSS custom properties do not reach a 2D
context. Re-plate by hand if a token moves.

### B. Ambient — continuous, after entrance

Keep this nearly free. Two layers maximum.

| Element | Animation | Duration | Notes |
|---|---|---|---|
| `#hero::before` | `translate3d` drift, ±8px diagonal | 40s linear infinite | Transform only — animating `background-position` repaints the whole layer |
| `.h-mark .badge` | `rotate(-3.5deg)` → `-2deg` → `-5deg` | 6s `--ease-inout` infinite | Small enough to read as "alive", not "distracting" |

Do **not** add an idle pulse to `#heroCta` — it competes with the badge and reads as a nag.

**Shipped 2026-08-09** as `hDrift` and `hSway`. Both are the *second* entry in
an existing `animation` list, not new rules — a later `animation` shorthand on
the same selector replaces the entrance instead of stacking with it. Each is
delayed until the entrance ends, so the two never own `transform` at once.
`#hero::before` moved from `inset: 0` to `inset: -10px`: drifting 8px at
`inset: 0` drags a bald strip in at one edge. `#hero` clips the overflow.

### C. Hero → form — scroll-linked

**Superseded the click swap on 2026-08-09.** Full spec:
`docs/superpowers/specs/2026-08-09-scroll-hero-transition-design.md`.

Hero and form live in one scroll document — no sticky stage, no wrapper.
`#app` declares a `--panel` view timeline that four layers consume over
`cover 0% → contain 0%`, all `linear`. That range is the panel's top edge
travelling from the bottom of the viewport to the top: exactly one viewport
of scroll, and the stretch where `#app` is actually on screen.

| Layer | range start | range end |
|---|---|---|
| `.h-body` | `scale(1)`, opacity 1 | `scale(1.6)`, opacity 0 (holds to 55%) |
| `#app` | `rotateX(-72deg)` | `rotateX(0)` |
| `#app::before` | opacity `.18` | 0 (gone by 80%) |
| `.canvas-hold` | opacity 0 | 1 (fades over the final 15%) |

Under 560px the tilt eases to `-48deg` and `#app::before` is dropped.

Four things here are load-bearing, each learned the hard way:

- **`timeline-scope: --panel` on `body`.** A named view timeline is visible
  only to the subject's *descendants*. `.h-body` is inside `#hero`, a
  sibling of `#app`, so without the scope it cannot see `--panel` and the
  hero simply does not move.
- **`transform-origin: 50% 0` on `#app`.** `#app` is ~1900px tall. Hinged
  at its bottom, the top edge swings past the 1200px projection plane and
  magnifies to ~10000px wide, opening a horizontal scrollbar. Hinged at the
  top the body recedes instead — same wide-at-top trapezoid, no overflow.
- **`perspective()` the transform function, never the `perspective`
  property on an ancestor.** The property makes its element a containing
  block for `position: fixed` and would capture `.sheet` and `.toast`.
- **`animation-range: cover 0% contain 0%`, not `entry`.** `entry` ends when
  the subject's *bottom* edge enters the viewport, so on a panel this much
  taller than the viewport it smears the flip across the whole form.

Everything nests inside
`@media (prefers-reduced-motion: no-preference) { @supports (animation-timeline: view()) { … } }` —
layout changes included, or the fallback gets a dead viewport of scroll.

`#heroCta` remains the instant path: it scrolls straight to the form and
skips the cinematic. `render()` still runs immediately in `enterApp()`, and
focus still lands on the first mode tab with `focus({preventScroll:true})` —
but only on the click path. Scrolling is not a user action that should move
focus, so the scrubbed path has no focus call at all.

### D. Card generated — the actual "wow" moment

The strongest beat isn't the hero, it's the instant a photo becomes a pass. Fire when `ingest()` resolves and `render()` has painted.

| Element | Animation | Duration | Easing |
|---|---|---|---|
| `.canvas-hold` | `scale(.985)→1` | 320ms | `--ease-snap` |
| `.canvas-hold::after` | one-shot diagonal sheen sweep, `translateX(-120%)→120%` | 620ms | `linear` |
| Stamp beat *(optional)* | brief `rotate(-2deg) scale(1.04)` overlay pulse on the wrapper | 240ms | `--ease-snap` |

Do this on the wrapper. Nothing here may touch the canvas element or its contents.

**Shipped 2026-08-09** as `cardBeat()`, called from `ingest()` only — never
from `render()`, which runs on every keystroke and would strobe the canvas.
Two mechanisms, each for a reason:

- The **scale** is WAAPI. `.canvas-hold` already carries the scroll-linked
  `canvasArrive` animation, and a second CSS `animation` shorthand would
  replace it rather than stack. The easing is read from `--ease-snap` so the
  curve is not duplicated.
- The **sheen** is a class on `.canvas-hold`, driving `::after` — WAAPI cannot
  address pseudo-elements portably. Its resting state is off-frame at `-120%`,
  which is also where it lands when the animation ends unfilled, so a
  reduced-motion `animation: none` leaves nothing rather than a bar parked
  across the pass. The class is removed and re-added through a forced reflow,
  or the sweep only ever plays for the first photo.

The optional stamp beat was **not** built — one celebratory motion is enough
on the moment, and a second overlay pulse on the same element competes with
the sheen.

### E. Share modal

| Element | Trigger | Animation | Duration | Easing |
|---|---|---|---|---|
| `.sheet` backdrop | open | `opacity 0→1` | 180ms | `--ease-out` |
| `.sheet-card` | open | `scale(.94)→1`, `translateY(12px)→0` | `--dur-base` | `--ease-snap` |
| `.chip` | open | `opacity 0→1`, `scale(.85)→1`, stagger 60ms | 200ms | `--ease-snap` |
| `.sheet` | close | reverse, no stagger | 140ms | `--ease-inout` |

Focus moves to `#sheetDone` on open — **don't delay it behind the animation**, screen reader users get nothing until focus lands.

**Shipped 2026-08-09.** Only `.sheet-card` is transformed; `.sheet` itself
animates opacity alone so it stays a clean `position: fixed` containing block.

The exit needs the element to outlive the close, so `closeSheet()` adds a
`.closing` class, then drops the `open` attribute on a 140ms timer. Three
consequences worth knowing:

- Focus returns to the opener **synchronously**, never behind the fade.
- `open` alone stops being the test for "is the modal up". `sheetIsOpen()`
  excludes `.closing`, or Tab gets trapped in a modal the user has already
  dismissed and yanked off the control they just landed on.
- `openSheet()` clears the pending timer and the class, or reopening during
  the fade gets closed again by the previous close.

`.closing` also sets `pointer-events: none`, so a click during the exit cannot
reach the backdrop and re-trigger a close.

---

## Responsive

| Breakpoint | Changes |
|---|---|
| ≥ 900px | Full spec |
| 560–900px | Letter stagger 26ms → 18ms; drop the ambient drift |
| < 560px | Entrance total ≤ 700ms; letters animate as two word-blocks, not per-letter (26 individual layers on a low-end Android is where jank shows up); no ambient layers |

---

## Performance budget

- **Only `transform` and `opacity`.** No animating `width`, `height`, `top`, `left`, `box-shadow`, or `filter` on anything full-bleed. `clip-path` on `.h-bar` is fine — it's small and one-shot.
- `will-change` set on entrance, **removed on `animationend`**. Leaving it on permanently keeps layers in GPU memory and hurts more than it helps.
- Target 60fps on a mid-range Android. Profile with a 4× CPU throttle.
- The intro must not delay `#heroCta` interactivity or push LCP past ~2.0s.

---

## Library guidance

**Baseline — recommended: pure CSS + ~30 lines of JS for the splitter.** Zero dependency, no CDN round-trip, and it keeps the "single file, no build step" property that the README leads with. Everything in this spec is achievable this way.

If you want something CSS genuinely can't do:

| Option | Size | Verdict |
|---|---|---|
| Motion One | ~12KB | Reasonable if you want a real timeline API |
| GSAP 3 | ~70KB | Hard to justify — the pitch is "instant", and this is the landing page |
| Anime.js | ~17KB | Fine, but Motion One is closer to the platform |

CDN must be `cdnjs.cloudflare.com` or `cdn.jsdelivr.net`, loaded `defer`, and the page must still work if it 404s.

---

## Accessibility checklist

- [ ] `.h-mark` keeps an accessible name via `aria-label`; letter spans are `aria-hidden`
- [ ] गोवा is never split into per-character spans
- [ ] Reduced motion: every animation skipped, all end states applied, JS path checks `matchMedia` explicitly
- [ ] Focus never moves as a side effect of an animation
- [ ] Modal focus lands on `#sheetDone` immediately on open
- [ ] No animation traps focus or hides a focused element mid-transition
- [ ] Contrast unchanged — mid-animation opacity may dip below AA, but no *resting* state may. Current values to preserve: nav 11.4:1, wordmark 7.1:1 (large), sub 6.7:1, event bar 9.0:1, pills 10.1:1, footer band 6.2:1, modal 11.7:1

---

## Verification

```bash
npm test       # render harness — must stay 22/22 (animation JS below the RENDER LOOP marker)
npm run probe  # scroll + interaction probe — must stay 33/33
```

The probe runs four Chrome passes: scroll state at 1280 and 390, a
reduced-motion pass, and an interaction pass that drives a real photo upload
and a real modal open/close for §§ B, D and E.

`npm run probe` drives headless Chrome over the DevTools protocol. It does
**not** use `--dump-dom` with `--virtual-time-budget`: virtual time
fast-forwards timers while stopping frame production after ~10 frames, and
scroll-driven animations only advance on a frame — so every sample past
that point reads a stale transform and the probe reports a frozen animation
for a page that is fine in a real browser. If you ever see the tilt "freeze"
mid-run, that is the bug to look for, not a CSS problem.

Then by hand:

- [ ] Click Create at ~200ms into the intro — no broken state, transition abandons cleanly
- [ ] Reload with reduced motion on — everything renders in final position, nothing moves
- [ ] Lighthouse: LCP not regressed vs `git stash` baseline
- [ ] 4× CPU throttle: entrance holds 60fps
- [ ] 390px viewport: entrance ≤ 700ms

Now covered by `npm run probe`, no longer hand-checks:

- ~~Upload a photo — the beat fires once, not on every keystroke~~
- ~~Type in the name field — the beat does not re-fire~~
- ~~Modal animates, focus lands on Got it~~
- ~~`#preview` has no transform or filter at any point~~
- ~~No horizontal scroll at 1280 or 390~~

Scroll transition (§ C), the parts the probe cannot reach:

- [ ] In a browser without `animation-timeline`, the page is exactly the
      pre-change layout with no dead scroll. **Not automatable:** Chrome
      exposes no stable flag to disable `animation-timeline` headlessly.
- [ ] `.stage { position: sticky }` still sticks while scrolling the form column
- [ ] Tab from the hero into the form without scrolling. Measured at 1280×860:
      focus scrolls to y=457 and the control is fully on screen, but the panel
      is still at **−29°**, not flat — the browser's scroll-into-view stops as
      soon as the element is visible, which lands mid-flip. The control is
      operable and hit-testing is correct; it is drawn on a mildly skewed
      surface until the next tab advances the scrub. Judge whether that is
      acceptable on real hardware before adding JS to force the flip closed —
      a `focusin` handler that scrolls further would override a deliberate
      scroll position and needs its own reduced-motion branch.
- [ ] 4× CPU throttle: the scrub holds 60fps

---

## Prompt for Claude Code

```
Read ANIMATION-HANDOFF.md and implement the motion spec in index.html.

Hard constraints from that doc:
- All animation JS goes below the "5. RENDER LOOP" comment marker, or
  test/render-harness.mjs breaks. Run `npm test` after — must stay 22/22.
- Only transform and opacity. Never animate #preview, only .canvas-hold.
- Never split the गोवा span into per-character elements.
- prefers-reduced-motion must skip everything, including the JS path.
- #heroCta stays clickable at first paint; clicking mid-intro abandons it.
- Don't regress the resting contrast values listed in the doc.

Start with sections A and C (hero entrance, hero→app). Show me that before
doing B, D and E.
```
