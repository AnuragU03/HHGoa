# Halftone screen

**Goal:** every image in the hero is *printed*, not photographed. A source
plate is rasterised to a small offscreen canvas, then re-screened as a
two-colour dot lattice — black at 45°, spot at 15°.

**Decided with the user:** build the full spec — engine, six mechanical
plates, rotation with record line and scale bars, the pass screened in the
disc, and the hero background field. My objection is recorded below and was
overruled; it is not a reason to build less.

## Objection, on record

The spec's six subjects (socket-head screw, deep-groove bearing, stepper
rotor, 2020 extrusion, DIP-8, propeller) come from an industrial parts
catalogue. They carry no meaning for a Goa hackathon pass generator, and the
rotating carousel plus scale bars is a second UI competing with the product
for the hero. The *technique* is a perfect fit for the passport identity;
the subject matter is not. Building as instructed.

## Placement

The spec's host hero is two columns with the canvas bleeding off the right
edge. Ours is centred and already exactly 100dvh, so:

- The disc becomes the plate holder — `<canvas class="h-plate">` fills it,
  clipped by the existing border-radius.
- The record line sits directly under the disc (9px mono, 0.22em, tabular).
- The scale bars sit under the record line.
- The disc gives back ~44px of diameter to pay for both. The hero must stay
  ≤ 100dvh; `npm run probe` enforces it.

The rendered pass becomes a seventh subject, taking the photograph path
(auto-levels + ink limit) rather than the drawn-plate path.

## Engine rules that are not negotiable

1. `r = pitch * 0.53 * sqrt(c)` — dot *area* tracks coverage. Using `c`
   directly is the classic mistake and looks like a scatter plot.
2. Two lattices, two angles: black 45°, spot 15°. Rosette, no moiré.
3. Spot prints only in shadow: `c = c <= 0.5 ? 0 : (c - 0.5) / 0.5`, and its
   dots are smaller (0.46 vs 0.53).
4. `pitch = max(cell, sqrt(w * h / 4600))` caps the dot count.
5. One `beginPath()` and one `fill()` per plate. `moveTo(x + r, y)` before
   each `arc()`. Never fill per dot.
6. Skip `c <= 0.012` and `r < 0.22`.

## The two bugs the spec warns about

- **The raking light must be `destination-out`, not `source-atop`.** Atop's
  output alpha is the backdrop's alpha by definition, so a translucent
  gradient painted that way changes colour and leaves the alpha channel —
  the one thing being sampled — completely untouched. Without the light a
  drawn silhouette is binary and screens as a stencil.
- **Re-screen, never cross-fade.** Keep `covFrom`/`covTo` and a `mix`. On a
  switch, freeze the current interpolation into `covFrom` *first*, then
  sample the new subject, then ease `mix` 0→1 over 620ms with ease-out-expo.
  Freezing first is what makes an interrupted transition work.

## Colour

Paper is the gold disc. Black plate is `--ink-goa` `#08331F`; spot is
`--magenta` `#E8286B`. Both are picked for contrast against gold, not brand
fidelity. Canvas colours are literal hex — CSS custom properties do not
reach a 2D context — and must be re-plated by hand if a token moves.

## Loop and motion

`requestAnimationFrame` runs only while something is live: `mix < 1`, or the
loupe amplitude or position still settling. It stops itself otherwise. Never
an always-on RAF. Under `prefers-reduced-motion`: render once, no loupe
listeners, switches jump to `mix = 1`.

## Verification

- `npm test` 22/22; `npm run probe` green, with the `.h-pass` assertions
  rewritten for the canvas.
- Hero stays ≤ 100dvh with the record line and scale bars added.
- No always-on RAF: the loop must stop with the page idle.
- Reduced motion: one paint, no listeners.
