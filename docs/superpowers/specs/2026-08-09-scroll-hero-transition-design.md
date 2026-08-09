# Scroll-driven hero → form transition

**Date:** 2026-08-09
**Target:** `index.html` (single file, no build step)
**Supersedes:** `ANIMATION-HANDOFF.md` § C (hero → app click swap). § A (hero entrance) is unaffected and still plays on load.

---

## Problem

The hero and the generator are two mutually exclusive sections swapped by a `hidden` toggle on click. The reference motion the user selected — three Dribbble shots, two of which were reviewed frame by frame — is a *continuous scroll-linked descent*: the hero illustration pushes in while a panel tilts up out of the floor carrying a reflection of the scene above it.

## What the references actually do

Reviewed by extracting frames through headless Chrome (Dribbble blocks fetching; the user supplied the mp4s).

| Clip | What it is | Motion |
|---|---|---|
| Daynote hero (800×600, 23.6s) | Pastel mountain illustration, headline held centred | Illustration pushes in **and** a panel tilts up along the bottom edge. Mid-frames show a clear trapezoid — narrow at the bottom, wide at the top — i.e. a `rotateX` surface. The surface carries a mirrored, washed copy of the sky above it. |
| Elephant queen (800×600, 12.1s) | Dark landing page inside a browser card | One slow continuous push-in, type held still. |
| LP Intelligence (1920×1080, 20.3s) | Motion-graphics promo film, wireframe globe | Slow push-in with kinetic type. **Not a web interaction** — informs feel only. |

**Common thread: one slow continuous dolly push-in, type held still.** None is busy. The failure mode when copying these is stacking six effects; the spec deliberately ships one sequence.

## Motion thesis

**Focal moment — the descent.** The generator surfaces from beneath the wordmark and catches the hero's reflection on its face as it rises. Specific to this product: the thing rising *is* the pass you came to make, and what is mirrored on it is the same event branding it will print onto the card.

**Continuity:** hero and tool are one place, not two pages.
**Feedback:** unchanged. This feature adds no hover or state motion.
**Budget:** four animated layers, `transform` and `opacity` only.

Panel contents do **not** stagger in on arrival — one authored move, not a cascade.

---

## Architecture

```
<div class="hero-stage">        height: 200dvh   (1 screen hold + 1 screen scrub)
  <section id="hero">           position: sticky; top: 0; height: 100dvh
</div>
<div id="app">                  the panel — perspective parent + rotateX
```

Driven by one named view timeline. Zero JavaScript:

```css
body { timeline-scope: --panel }
#app { view-timeline: --panel block }

.h-body, #app, #app::before, .canvas-hold {
  animation-timeline: --panel;
  animation-range: entry 0% entry 100%;
  animation-timing-function: linear;
  animation-fill-mode: both;
}
```

`entry 0% → 100%` is exactly "as `#app` travels from just below the fold to fully entered" — one viewport, expressed declaratively.

**Panel geometry:** `transform-origin: 50% 100%`, `rotateX(-72deg) → 0`. Origin at the bottom edge means the top swings toward the viewer, projecting **wide at the top, narrow at the bottom** — the trapezoid measured in the Daynote frames. The opposite sign inverts it and reads as sinking.

**Perspective is applied as the `perspective()` function inside `#app`'s own transform**, not as a `perspective` property on an ancestor:

```css
transform: perspective(1200px) rotateX(-72deg);
```

The `perspective` **property** on an ancestor establishes a containing block for `position: fixed` descendants. On `body` that would capture `.sheet` (the full-screen share modal, `position: fixed; inset: 0`) and `.toast` — the precise hazard confirmed clear during architecture review. The function form carries no such side effect.

The usual argument for the property form is a shared vanishing point across sibling 3D elements. `#app` is the only 3D-transformed element here, so the two are visually identical and the function form is strictly safer.

---

## Keyframe map

Every scrubbed animation is `linear`. An ease curve on a scrubbed timeline decouples motion from the user's finger: push 10%, move 2%, which reads as lag. The scroll *is* the easing.

| # | Layer | Property | entry 0% | entry 100% |
|---|---|---|---|---|
| 1 | `.h-body` | `scale`, `opacity` | `1`, `1` | `1.6`, `0` (opacity holds 1 until 55%, then falls) |

> **Note on the scale value.** The approved preview showed `1.75` for the wordmark alone. `.h-body` also carries the event bar, sub-copy and pills, so the same factor pushes the pills well past the viewport edge. `1.6` is the value to build; treat it as a tuning knob and confirm against the 1440px and 390px viewports rather than as a fixed constant.
| 2 | `#app` | `rotateX` | `-72deg` | `0` |
| 3 | `#app::before` | `opacity` | `.18` | `0` (gone by 80%) |
| 4 | `.canvas-hold` | `opacity` | `0` | `1` (fades only over the final 15%) |

`.h-body` carries wordmark, event bar, sub-copy and pills as a **single illustration plane**, matching the reference and saving an animated layer versus separating wordmark from halftone.

### The reflection (`#app::before`)

Mirrors only what a pseudo-element can reproduce **exactly**:

- the halftone dot field — the identical `radial-gradient` declaration used by `#hero::before`, so it matches by construction
- a lime bloom at the hinge edge — `.h-foot` is a solid `--lime` band immediately above the hinge, so it is the correct thing to bounce

`transform: scaleY(-1)`, `mask-image: linear-gradient(#000, transparent 60%)`, opacity `.18 → 0`.

**No `blur()`.** A blurred full-width surface recomposited under a `rotateX` every scroll frame violates the mid-range-Android budget. The mask carries the falloff for free. Static mask, animated opacity only.

**Rejected: `content: "HACKER गोवा HOUSE"`.** `.h-mark` is a composite lockup — Space Grotesk for Latin, Noto Sans Devanagari for गोवा, in a magenta pill rotated −3.5°. A pseudo-element reproduces none of that, so the mirror would not match its source and would read as a bug. Secondary benefit: no generated content duplicating a heading for screen readers.

---

## Fallback, reduced motion, accessibility

Everything nests inside **one** guard. No `!important`, and the fallback is today's layout:

```css
@media (prefers-reduced-motion: no-preference) {
  @supports (animation-timeline: view()) {
    .hero-stage { height: 200dvh }
    #hero { position: sticky; top: 0; height: 100dvh }
    /* timeline + keyframes */
  }
}
```

**`height: 200dvh` and `position: sticky` must live inside the guard.** Outside it, a reduced-motion or older browser gets a full dead viewport of scrolling past a pinned hero with nothing happening.

**`.canvas-hold { opacity: 0 }` exists only in the keyframe**, never as a base rule — same trap as § A. A base rule leaves reduced-motion users with a permanently invisible preview. (DESIGN.md: *"Don't let a start state live in a base rule when an animation owns it."*)

**Focus never moves on scroll.** `focus({preventScroll:true})` survives only on the Create path, where a click justifies it.

**`#app` is always in the DOM**, so a keyboard user can Tab from the hero into the form without scrolling. Focus can therefore land in a still-tilted panel; the browser's scroll-into-view then advances the timeline and flattens it. Self-correcting in principle — **verify, do not assume**.

**Resting contrast is unchanged.** At rest the panel is today's app. No value in § "Accessibility checklist" of `ANIMATION-HANDOFF.md` may regress.

---

## Responsive

| Breakpoint | Change |
|---|---|
| ≥ 900px | Full spec |
| < 560px | `rotateX` starts at `-48deg`; reflection layer dropped entirely |

Extreme foreshortening on a 390px-wide panel turns it into an unreadable sliver. Reuses the `--k` responsive pattern already in the file.

---

## Code changes

**Delete:**
- `#hero.leaving` / `#app.entering` CSS blocks
- both `setTimeout`s in `enterApp()`
- `HERO_OUT` and `APP_IN` constants

**Change:**
- remove `hidden` from `<div id="app">` in markup
- `enterApp()` → scroll-to, keeping `history.replaceState` and the focus call
- `location.hash === "#create"` → instant scroll, no animation
- wrap `#hero` in `.hero-stage`
- rewrite `ANIMATION-HANDOFF.md` § C

**Net JavaScript for this feature is negative.**

**Carried forward into § B (ambient):** the halftone drift must pause once the hero scrolls offscreen — nonessential loops stop when not visible. A sticky hero makes this straightforward.

---

## Verification

- [ ] `npm test` stays **22/22**. All changes are CSS plus a smaller `enterApp()`, all below the `5. RENDER LOOP` marker.
- [ ] `.stage { position: sticky }` still sticks under a transformed `#app` ancestor — a transform on an ancestor creates a containing block, and this is the most likely thing to break.
- [ ] `.sheet` and `.toast` `position: fixed` unaffected. Both are siblings of `#app`, **and** perspective is applied via the transform function rather than the ancestor property — open the share modal mid-scrub and confirm it still covers the viewport.
- [ ] `#preview` has no `transform` and no `filter` at **any** scroll position.
- [ ] No dead scroll in the fallback path: disable `animation-timeline` support and confirm the page is exactly today's layout.
- [ ] Reduced motion: no sticky, no 200dvh stage, panel flat, canvas visible.
- [ ] Create at scroll 0 jumps straight to the form with no cinematic.
- [ ] `#create` deep link lands at the form, no animation.
- [ ] Tab from hero into the form without scrolling; confirm the panel flattens and the focused control is usable.
- [ ] 4× CPU throttle: the scrub holds 60fps.
- [ ] 390px: no horizontal scroll, panel legible at `-48deg`.
- [ ] LCP not regressed vs baseline — `.h-body` must not start at `opacity: 0`.

---

## Out of scope

§ B (ambient drift), § D (card-generated beat) and § E (share modal) from `ANIMATION-HANDOFF.md` remain unbuilt and are not part of this work.
