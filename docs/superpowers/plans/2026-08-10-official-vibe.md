# Matching the official vibe

**Goal:** the hero should read as the same brand as `hhgoa.com`, and the form
should read as the same product as the hero. Today it is three worlds.

**Decided with the user:** draw our own scene rather than take their asset;
switch the wordmark to a condensed high-contrast serif; move the whole app
onto the green world.

## What the official hero actually is

Flat deep green ground — not a gradient. A tall, narrow, very high-contrast
serif wordmark in yellow with a soft dark offset. A magenta गोवा badge
rotated off-axis. A mono caption row: place and dates left, studio right.
Below it, a line-drawn beach: a rising sun with radiating rays, its
reflection rippling on water, palms, umbrellas, loungers, a beach shack.

We already have: flat-ish green, magenta badge, the mono caption row
(`.h-bar`). We are missing the face and the scene.

## A. The disc becomes the sun

Their hero has a rising sun. Ours has a gold disc. Placed together they read
as two competing circles, so they become one thing: rays radiate from our
disc, the water and its reflection ripples sit under it, palm silhouettes
flank it. The pass then lives *inside the sun*, which is a better idea than
either had alone.

Drawn, not copied — into the existing halftone field plate, so the scene is
screened like everything else and costs no new asset and no third-party
request on the LCP path. The sun's centre and radius are passed in from the
disc's measured box so the rays actually line up with it rather than
approximately.

## B. Wordmark → condensed high-contrast serif

This is the single biggest reason our hero reads as a different brand.
`Bodoni Moda` at 700–900 with tight tracking is the closest Google-hosted
didone; if it sits too wide, tighten with tracking, never with a horizontal
scale — distorting a didone destroys the thick/thin that is the whole point.

Consequences to handle, not discover later:

- It is the **LCP element**. The pinned one-line height and `nowrap` in the
  ≥1080px block were tuned to Space Grotesk's metrics and must be re-measured.
- `DESIGN.md`'s `typography.display` token gets rewritten.
- The **pass card keeps Space Grotesk**. It is a document, and its lockup is
  drawn to canvas by `renderPass()` where the harness has no webfonts anyway.
  Scope this to the hero.

## C. The app moves onto the green world

Today the app is `#0B0B0F` ground with `#14141B` panels and `#E8541F` buttons
— a different product from the hero. Every reference submission the user
showed keeps one world across hero and form.

| Role | From | To |
|---|---|---|
| App ground | `#0B0B0F` | `#042416` deep green |
| Panel | `#14141B` | `#07472C` mid green |
| Input | `#0E0E15` | darker green than the panel |
| Primary action | `#E8541F` orange | `#FFD400` yellow, ink text |
| Control edge | `#5E5E6C` | green-tinted, still ≥3:1 |

**Contrast is the risk, not the colour.** `PRODUCT.md` records resting ratios
as values not to regress, and moving the ground changes every one of them.
Measure the pairs after, do not eyeball them: body ≥4.5:1, large ≥3:1,
control edges ≥3:1.

`--transit-orange` does not survive as the primary action. Whether it stays
anywhere at all is a DESIGN.md decision, not a find-and-replace.

## Order

1. B — the face, and re-measure the hero's pinned height.
2. A — the scene.
3. C — the app world, with a contrast sweep.

Each commits separately so any one can be reverted alone.

## Verification

- `npm test` 22/22 and `npm run probe` green at every step.
- Hero within 100dvh at 390, 1280, 1440, 1920.
- No layout shift between first paint and settled — the check already exists.
- Contrast sweep over the new app pairs before C is committed.
