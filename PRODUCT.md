# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Builders applying to or celebrating **Hacker House Goa 2026**, arriving from a social feed on a phone, with a photo already in their camera roll and no patience for a signup form. The job is: turn a photo into something worth posting, in the time it takes to decide to post it.

A secondary audience reads the repository rather than the app — HH Goa Open Trials reviewers evaluating Task #1 as an engineering artifact. This is why the README argues its decisions rather than just listing features, and why a headless render harness exists at all.

## Product Purpose

A client-side generator that turns an uploaded photo into a stamped "Goa entry visa" builder pass, ready to download and share. Success is measured in seconds from upload to shareable output, and in whether the result is good enough that someone posts it publicly with `#FrameInGoa`.

Three output formats share one roster, so switching between them never loses entered data:

| Mode | Size | Purpose |
|---|---|---|
| Builder Pass | 1080 × 1350 | Full entry visa — photo, name, stack, generated builder class, pass number, MRZ, barcode, optional contact rows |
| PFP Frame | 1080 × 1080 | Photo stays the hero, wrapped in HH Goa branding |
| Crew Frame | 1600 × 900 | Up to three passes in one X-native frame |

Every export renders at 2× so it survives retina displays and X's recompression.

## Positioning

Two mechanisms a neighbouring "meme pass generator" could not truthfully copy:

**Native decode first, WebAssembly only as fallback.** HEIC support is required by the brief, and Chromium and Firefox refuse to decode HEIC over HEVC patent licensing. The common fix routes every upload through `heic2any` — a ~2.7 MB WASM payload. Here the pipeline tries `createImageBitmap(file)` first and only reaches for the decoder when the browser genuinely cannot handle the file, so the majority path pays nothing.

**The bureaucratic artifacts are real, not decorative.** The MRZ follows ICAO line format. The builder class and serial are deterministic from a name. The QR encodes a live URL and is verified by decoding the rendered pixels back through `jsQR` in the test harness, including cropped out of a fully composited 2× pass. A generator that only *looks* like a document is a different product.

## Operating Context

Used once, on a phone, from a social feed, then abandoned. There is no return visit and no account, so nothing may depend on stored state. The output leaves through the system share sheet on mobile, or through a download plus clipboard-attach flow on desktop where X's composer cannot accept a file directly.

Distribution is the point of the artifact: the pass exists to be posted, so the share card, the OG metadata and the caption are product surface, not afterthought.

## Capabilities and Constraints

- **Entirely client-side.** The photo never leaves the device. This is a speed decision before it is a privacy one — a round trip to a Node service with Sharp would blow the seconds-to-output requirement by itself.
- **One file, no build step.** `index.html` carries markup, styles and logic. Dev dependencies exist only for the test harness (`@napi-rs/canvas`, `jsqr`); `@vercel/blob` serves the share-page half.
- **Canvas 2D compositing** with cover-fit that preserves aspect ratio for every input shape, and a 0.36 vertical focus bias so faces survive a portrait crop.
- **Text never overflows** — long names and contact values shrink to fit rather than clipping.
- **Two themes** (Goa Green, Entry Visa) drive identical geometry; no renderer names a literal colour.
- **First render is gated on `document.fonts.ready`.** `fillText` before the webfont resolves silently rasterises a fallback and never repaints.
- **Verification is a headless render harness**, not a browser test suite: `node test/render-harness.mjs` extracts the render half of `index.html` between `const HASHTAG` and the `5. RENDER LOOP` marker and runs it under `@napi-rs/canvas` with only `document.createElement` stubbed. **Any code added to that region that touches `querySelector`, `window` or `matchMedia` breaks all 22 checks.** UI and motion code belongs below the marker.

### Deployment

`https://hh-goa-sigma.vercel.app` is the **production URL and a durable constraint**. Share links and QR payloads are built from a hardcoded `SITE` constant rather than `location.origin`, because Vercel per-deployment URLs sit behind Deployment Protection and serve a login page to crawlers — a link built from the current host would preview as nothing at all. `vercel.json` rewrites `/s/:id` to `/api/s/:id`.

### Open decisions

- **Whether the single-file, no-build-step property survives.** It is currently load-bearing: the README leads with it, and it is part of why the project reads as fast. Anything that introduces a bundler changes the pitch, not just the tooling.
- **The `/s/<id>` share-page resolver.** `api/share.js` and `api/s/` exist and `@vercel/blob` is a dependency, but this half is still in motion. Every QR already encodes `SITE/s/<id>`, so the resolver's contract is effectively fixed even while its implementation is not.

## Brand Commitments

- **Fan-made and unofficial.** Not affiliated with or endorsed by HH Goa or 2:47 PM Studio. This disclaimer appears in the hero footer, the app footer and the README, and must survive any redesign.
- **`#FrameInGoa`** — exact casing, enforced by a test that fails on any variant spelling anywhere in `index.html`.
- **`@247pmstudio`** in share captions.
- **HACKER गोवा HOUSE** is the wordmark lockup. The Devanagari is not decoration; see DESIGN.md's Two-Script Rule.

## Evidence on Hand

- Working generator with 22 passing render checks, including QR decode round-trips at 156px and 312px and out of a composited 2× pass.
- `README.md` argues three engineering decisions in depth (native-decode-first, client-side compositing, deterministic identity).
- `ANIMATION-HANDOFF.md` — a motion spec with measured contrast ratios and named failure modes.
- **No usage data, no testimonials, no user research, and no launch yet.** The demo GIF and live URL placeholders in the README are unfilled. Future work must not fabricate adoption, engagement or endorsement.

## Product Principles

1. **Seconds, not steps.** No signup, no route change, no loading screen. Anything that adds a gesture between arriving and having an image must justify itself against the pitch.
2. **The artifact is the product.** The interface is scaffolding around one downloadable object; quality of that object outranks quality of the tool around it.
3. **Fidelity over pastiche.** Document artifacts are implemented properly or left out. A QR that only looks like a QR is worse than no QR.
4. **The photo never leaves the device.** Non-negotiable, and the reason the thing is fast.
5. **Verify by rendering, not by asserting.** Correctness claims about output are proved by decoding or measuring the actual pixels.

## Accessibility & Inclusion

No external standard is imposed and no accessibility requirement was set at the outset — the current behaviour arose in the course of building rather than from a commitment.

That said, the incumbent code documents its own targets inline, and future work should preserve them as incumbent truth: `--tap: 44px` on every interactive element, `--edge: #5E5E6C` chosen for 3:1 on control boundaries, `--dim-2: #7E7A73` marked as the 4.5:1 floor, 16px text inputs to prevent iOS Safari zoom, and a `prefers-reduced-motion` guard. `ANIMATION-HANDOFF.md` records the resting contrast ratios for the hero (nav 11.4:1, wordmark 7.1:1 large, sub 6.7:1, event bar 9.0:1, pills 10.1:1, footer band 6.2:1, modal 11.7:1) as values not to regress.
