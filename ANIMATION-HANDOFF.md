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
#app[hidden]                the generator
  .wrap > header.top, h1, .sub, .grid ( .panel×3, .stage > .canvas-hold > canvas#preview )
.sheet[open]                share modal → .sheet-card > .sheet-chips > .chip
```

Reveal is a hidden-section swap in `enterApp()`, not a route.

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

### B. Ambient — continuous, after entrance

Keep this nearly free. Two layers maximum.

| Element | Animation | Duration | Notes |
|---|---|---|---|
| `#hero::before` | `translate3d` drift, ±8px diagonal | 40s linear infinite | Transform only — animating `background-position` repaints the whole layer |
| `.h-mark .badge` | `rotate(-3.5deg)` → `-2deg` → `-5deg` | 6s `--ease-inout` infinite | Small enough to read as "alive", not "distracting" |

Do **not** add an idle pulse to `#heroCta` — it competes with the badge and reads as a nag.

### C. Hero → app — on Create

Currently an instant swap. Target **≤ 420ms total**, overlapping.

| Phase | At | Animation | Duration |
|---|---|---|---|
| Hero out | 0 | `scale(1)→.97`, `opacity 1→0` | 280ms `--ease-inout` |
| App in | 120 | `translateY(16px)→0`, `opacity 0→1` | 300ms `--ease-out` |
| Panels | 180 | `.panel` and `.stage` stagger 60ms, `translateY(12px)→0` | 260ms each |

**Keep `render()` where it is** — called immediately in `enterApp()`, not deferred behind the transition. The canvas must be painted before it becomes visible or the first frame is blank. Move only the `hidden` toggles and focus call.

Focus currently jumps to the first mode tab. Keep that, and do it *after* the transition ends so the browser doesn't scroll mid-animation. Use `focus({preventScroll:true})` — already in the code.

### D. Card generated — the actual "wow" moment

The strongest beat isn't the hero, it's the instant a photo becomes a pass. Fire when `ingest()` resolves and `render()` has painted.

| Element | Animation | Duration | Easing |
|---|---|---|---|
| `.canvas-hold` | `scale(.985)→1` | 320ms | `--ease-snap` |
| `.canvas-hold::after` | one-shot diagonal sheen sweep, `translateX(-120%)→120%` | 620ms | `linear` |
| Stamp beat *(optional)* | brief `rotate(-2deg) scale(1.04)` overlay pulse on the wrapper | 240ms | `--ease-snap` |

Do this on the wrapper. Nothing here may touch the canvas element or its contents.

### E. Share modal

| Element | Trigger | Animation | Duration | Easing |
|---|---|---|---|---|
| `.sheet` backdrop | open | `opacity 0→1` | 180ms | `--ease-out` |
| `.sheet-card` | open | `scale(.94)→1`, `translateY(12px)→0` | `--dur-base` | `--ease-snap` |
| `.chip` | open | `opacity 0→1`, `scale(.85)→1`, stagger 60ms | 200ms | `--ease-snap` |
| `.sheet` | close | reverse, no stagger | 140ms | `--ease-inout` |

Focus moves to `#sheetDone` on open — **don't delay it behind the animation**, screen reader users get nothing until focus lands.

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
npm test          # must stay 22/22 — animation code below the RENDER LOOP marker
```

Then by hand:

- [ ] Click Create at ~200ms into the intro — no broken state, transition abandons cleanly
- [ ] Reload with reduced motion on — everything renders in final position, nothing moves
- [ ] Upload a photo — the card-generated beat fires once, not on every keystroke
- [ ] Type in the name field — the beat does **not** re-fire on each re-render
- [ ] Post to X — modal animates, focus lands on Got it, Escape closes
- [ ] Lighthouse: LCP not regressed vs `git stash` baseline
- [ ] 4× CPU throttle: entrance holds 60fps
- [ ] 390px viewport: entrance ≤ 700ms, no horizontal scroll
- [ ] `#preview` has no transform or filter applied at any point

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
