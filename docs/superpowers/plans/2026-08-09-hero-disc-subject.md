# Hero disc + live pass subject

**Goal:** give the hero a subject. Port the `minimalist-hero` composition
(solid disc behind a centred subject, text flanking) and the VEXO slat-reveal
motion into the existing vanilla hero, in `index.html`, with no React.

**Decided with the user:**
- Vanilla port. No React/Tailwind/shadcn/framer-motion — both test harnesses
  depend on `index.html` being one file, and the scroll transition is a CSS
  `view-timeline` that a JS motion library would fight.
- The subject is a **live-rendered sample pass**, not a stock portrait. The
  hero demos the product with code that already exists (`renderPass`), ships
  no new asset, and keeps the passport identity.

---

## Composition

Today `.h-body` is one centred column: mark → bar → sub → chips. The mark is
the LCP element and is not being touched.

At **≥1080px** the sub/chips band becomes a three-column row:

```
                HACKER गोवा
                HOUSE
        [ ---------- bar, full width ---------- ]
   [ sub ]      [ disc + pass ]      [ chips ]
```

That is the `minimalist-hero` grid (text · subject · text) and it costs less
vertical space than stacking sub above chips, which is what buys room for the
disc without pushing the lime footer band below the fold.

Below 1080px the hero stays exactly as it is today and the disc is not
rendered. Mobile vertical space is already tight and the hero is already
dense. **Open:** whether mobile should get the disc at the cost of dropping
two feature chips. Not decided, not in this pass.

## Departures from DESIGN.md, deliberate

- **Shapes** says "rounded rectangles throughout". A full disc is new. It is
  defensible as the limit of the existing 99px pill, but it is a departure and
  is recorded here rather than smuggled in.
- The disc is gold (`--sun`), a solid flat field — consistent with the **Band
  Rule** (bright colour in solid areas, never in the gradient). The wordmark
  stays on the green ground, never on the disc, so no gold-on-gold contrast.

## Motion

| Layer | From | To | Timing |
|---|---|---|---|
| disc | `scale(.8)`, opacity 0 | `scale(1)`, opacity 1 | 620ms `--ease-snap`, after the mark |
| pass | slat mask closed | open | 780ms `--ease-out`, 160ms after the disc |

The slat reveal is the VEXO signature — the subject assembles out of
horizontal strips. Implemented as a `repeating-linear-gradient` mask whose
band width is an `@property`-registered percentage, so one animatable
custom property drives it. If `@property` is unsupported the custom property
is invalid, the mask is invalid, and the card simply renders — a safe
degrade, not a blank hero.

The wordmark's existing per-letter entrance is left alone. It is the LCP
element and already tuned.

## Cost control

`renderPass()` produces a 1080×1350 canvas. It must not run on the LCP path.
It renders after the entrance has committed, and the slat reveal covers the
arrival — which is what the reference does anyway (its subject lands ~0.6s in).

Under `prefers-reduced-motion` the pass renders immediately at rest with no
disc scale and no slat.

## Tasks

1. Markup + CSS for the disc and the three-column row, ≥1080px only.
2. Render the sample pass into the hero off the LCP path.
3. Slat reveal + disc entrance, both behind the reduced-motion guard.
4. Probe assertions, then verify.

## Verification

- `npm test` stays 22/22, `npm run probe` stays green plus new checks.
- The hero still fits 100dvh at 1440×900 — the lime band must not be pushed
  below the fold.
- `#preview` is untouched; the hero pass is its own canvas.
- Reduced motion: disc and pass at rest, no slats, nothing moves.
- Below 1080px the hero is byte-for-byte today's layout.
