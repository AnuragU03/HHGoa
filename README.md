# HH Goa 2026: two builds

Two entries for Hacker House Goa 2026.

| Build | What it does | Try it |
|---|---|---|
| **[Voice search](voicerag/)** | Ask a question by voice in an Indian language, get an answer from a document set | [Live demo](https://menoone-voicerag.hf.space) (may take a minute to wake up) |
| **Goa Entry Visa** | Upload a photo and get a shareable builder pass | Run it locally, steps below |

**The hard problem in voice search.** The answer had to come back in under 200 ms, even in the worst case. On a GPU the worst case was 13 ms. On a normal CPU the best setup took 303 ms, so the free live demo is slower than the target. The measurements are in [voicerag/results](voicerag/results/).

---

## Goa Entry Visa

**HH Goa 2026 builder pass generator.** Upload a photo, get a stamped entry visa with your builder class, bring your crew into one frame. Download and share in three seconds — no login, no backend, no loading screen.

Built for [Hacker House Goa 2026](https://hhgoa.com) Open Trials, Task #1.

---

## What it does

A hero landing carries the HACKER गोवा HOUSE lockup over a halftone field; **Create** reveals the generator. It's a hidden section rather than a route, so entering costs no navigation and the canvas is already warm by the time it appears — `#create` deep-links straight past it.


Three output formats, one shared roster — switching modes never loses your data.

| Mode | Size | What it's for |
|---|---|---|
| **Builder Pass** | 1080 × 1350 | Full entry visa: photo, name, stack, generated builder class, pass number, MRZ, barcode, optional contact rows. |
| **PFP Frame** | 1080 × 1080 | Photo stays the hero, wrapped in HH Goa branding. Drop-in profile picture. |
| **Crew Frame** | 1600 × 900 | Up to three passes fanned into one X-native frame. |

Single theme: **Goa Green** (house palette, HACKER गोवा HOUSE lockup). All canvas fills read from the central theme configuration.

Contact rows (GitHub, X, LinkedIn, location) are optional and render only when filled, so an empty card never shows a blank slot.

Every export renders at **2×** (2160 × 2700 for the pass) so it survives retina displays and X's recompression.

---

## Running it

It's one file with no build step.

```bash
git clone <your-repo-url>
cd hhgoa-entry-visa
python3 -m http.server 8000     # or: npx serve .
# open http://localhost:8000
```

Deploy by dropping the folder on Netlify, Vercel, Cloudflare Pages, or GitHub Pages. There is nothing to configure.

---

## Architecture

Everything runs client-side. Your photo never leaves your device — there's no upload, no server, no storage bucket. That isn't a privacy talking point so much as the reason it's fast: a round trip to a Node service with Sharp would blow the "seconds from upload to shareable output" requirement on its own.

### Three decisions worth explaining

**1. Native decode first, WebAssembly only as a fallback.**

The task requires HEIC support, and Chromium and Firefox refuse to decode HEIC because of HEVC patent licensing. The usual fix is to always route uploads through `heic2any`, which is a ~2.7 MB WASM payload.

But Safari — and Chrome on macOS — decode HEIC natively. So the pipeline tries `createImageBitmap(file)` first, and only reaches for the decoder when the browser genuinely can't handle the file:

```
file ──▶ createImageBitmap(file, {imageOrientation:'from-image'})
           │ ok  ──────────────────────────────────▶ bitmap
           │ throws, and the file looks like HEIC
           ▼
        Web Worker ──▶ lazy importScripts(heic2any) ──▶ JPEG blob ──▶ bitmap
```

Most users never download the WASM at all. The ones who do get it in a Worker, so the main thread keeps painting at 60fps instead of freezing on a 12-megapixel HEVC frame. The Worker is built from an inline blob, so the app stays a single file.

`imageOrientation: 'from-image'` applies EXIF rotation. Without it, photos shot sideways render sideways — one of the first things anyone tests.

**2. Compositing is programmatic Canvas 2D, not DOM-to-image.**

`html2canvas` and friends work by serializing the DOM into a `ForeignObject` SVG. They break on Firefox text rendering, taint the canvas on cross-origin images, and produce soft output. Every pixel here is drawn with explicit `drawImage` / `fillText` calls against known geometry.

Photos are fitted with a `object-fit: cover` implementation in canvas coordinates — take the **larger** of the two axis scale factors, then centre and clip:

```js
const scale = Math.max(dw / iw, dh / ih);
const x = dx + (dw - iw * scale) / 2;
const y = dy + (dh - ih * scale) * focusY;
```

`focusY` defaults to `0.36` rather than `0.5`. Centring a tall portrait in a shorter slot crops the top of the head off; biasing the crop upward keeps faces in frame. That single constant is the difference between "works on any photo" and "works on photos shaped like the slot".

**3. Rendering is gated on the fonts.**

`fillText()` before a webfont resolves silently rasterizes in a fallback — and because canvas is a one-shot rasterization, it never re-renders when the font arrives. No FOUT, just a permanently wrong export. So first paint happens immediately with system fonts, then `document.fonts.load()` resolves and the canvas repaints with the real faces.

Long names are handled by measuring and shrinking (`fitText`) rather than truncating. A 28-character name renders at 20px instead of overflowing the card.

### Smaller things

- **The QR is real, and verified as such.** Each pass carries a QR resolving to its own `/s/<id>` page, so the card can be checked rather than just admired. The encoder is written into the file — byte mode, ECC level M, versions 1–6, Reed-Solomon over GF(256), mask chosen by the spec's four penalty rules — rather than pulled from a CDN, specifically so the test suite can decode its own output with `jsQR`. A QR that merely looks like a QR is worse than no QR, and the first implementation didn't scan: the format-information word is placed MSB-first, and its second copy skips the permanent dark module. Both bugs were invisible to the eye and obvious to a decoder.
- **The share id is minted client-side.** The QR has to encode its own URL, but the id wouldn't normally exist until after upload — and the card is rendered before that. So the client generates 12 random base64url characters (~71 bits) and hands them to the server as the blob pathname. Not guessable, not realistically collidable, and it collapses what would otherwise be a render → upload → re-render → re-upload cycle.
- **Deterministic identity.** Builder class and pass number are an FNV-1a hash of name + stack, so the same person always gets the same card. Random assignment would mean you couldn't regenerate your own pass.
- **Devanagari is pinned, not inherited.** Space Grotesk has no Devanagari glyphs, so the गोवा badge would fall back per-OS — or render tofu. Noto Sans Devanagari is loaded explicitly and awaited before first paint. Same reason the contact icons are drawn vectors rather than emoji: emoji rasterize differently on every platform.
- **Blob stays hot.** `navigator.share` has to be called inside a user gesture; awaiting `toBlob` inside the click handler gets the share blocked in Safari. The export blob is re-cached after every render so the handler can fire immediately.
- **Oversized photos are downscaled once, up front** (2600px max edge). Compositing a 48MP photo at native resolution is what crashes iOS Safari, not the export.
- **One pass renderer, three layouts.** `renderPass()` draws to its own offscreen canvas at a fixed design size; the crew frame scales and rotates those canvases. The pass geometry is written once, not duplicated per layout.

---

## Sharing

The brief allows either a directly attached image *or* a link whose preview shows the real graphic — and explicitly warns against a link that previews a default thumbnail. Both paths are covered:

| Button | Behaviour |
|---|---|
| **Post to X** | Always opens the X composer, on every platform. Uploads a purpose-built 1200×630 share card to Blob storage and pre-fills a `/s/<id>` link whose `og:image` is *that user's* card, so the tweet previews the real graphic. |
| **Share** | Hands the image file to the OS share sheet. On a phone that sheet contains X, Instagram and LinkedIn, so this is the best mobile path — the real file gets attached. |

**X web intents cannot attach media.** There is no parameter for it and never has been; the only programmatic route is the API with OAuth, which would mean exactly the login wall the brief rules out. So there are three paths, best-first: `navigator.share` on mobile attaches the real file; on desktop the image goes to the **clipboard** so one `Ctrl+V` attaches it in the composer; and the pre-filled link previews the card regardless. The clipboard write fires before any `await` — Safari drops transient activation across promise boundaries and silently refuses it otherwise.

**"Post to X" deliberately never calls `navigator.share`.** Desktop Chrome and Edge on Windows support the API, but their share sheets contain Paint and Nearby Sharing, not X — so feature-detecting `canShare` and treating it as "this must be a phone" sends desktop users to the wrong place entirely. A button labelled *Post to X* has to open X.

The intent tab is opened synchronously inside the click handler and redirected once the upload resolves; calling `window.open` after an `await` gets caught by popup blockers.

**Share links are pinned to the production alias, never `location.origin`.** Vercel's per-deployment URLs (`project-hash-team.vercel.app`) sit behind Deployment Protection and serve a login page to crawlers — so a link built from whatever host the user happens to be on previews as nothing at all. The canonical origin lives in the `SITE` constant at the top of the script.

When the upload succeeds the image is *not* also downloaded — the link preview already carries it, and two things firing at once reads as a bug. The file only downloads on the fallback path, where you actually need it.

Images over 4.2 MB are shared as JPEG instead of PNG — X rejects PNGs above 5 MB, and a 2× export of a busy photo lands close to that. The Download button always gives the full-quality PNG.

The share card is rendered separately from the download asset — the 2× PNG is 3–6 MB (over Vercel's 4.5 MB function body limit) and the wrong shape for a Twitter card. The share card is a few hundred KB and fills the preview slot properly.

`/s/<id>` is also a landing page: it shows the card with a "Generate mine" CTA, so a shared link recruits rather than just carrying metadata. It's stateless — the blob pathname *is* the id, no database.

If the upload fails — running as a plain static file, no blob token, offline — it degrades to download + plain intent rather than breaking.

The caption carries `#FrameInGoa` in every path.

### Deploying with the share route

```bash
npm i -g vercel
vercel link
# Storage -> Create Database -> Blob, connect to this project
vercel env pull        # pulls BLOB_READ_WRITE_TOKEN
vercel --prod
```

Without a Blob store the app still works everywhere else — only the desktop link preview falls back.

---

## Accessibility

WCAG 2.1 AA. Every foreground/background pair in the UI was measured, not eyeballed:

- **Contrast** — body text 15.96:1, dim labels 5.65:1, placeholders 4.50:1, control borders 3.08:1 (1.4.11), focus ring 13.72:1. All pass.
- **Touch targets** — 44px minimum throughout, 48–50px on screens under 560px (2.5.5).
- **Labels** — every input has an `aria-label`; placeholders are never the only label (3.3.2).
- **Controls** — mode and theme switches are `aria-pressed` buttons in a labelled group, not fake tabs without tabpanels (4.1.2).
- **Focus** — visible 3px ring on every interactive element including the file drop zone (2.4.7).
- **Canvas** — `role="img"` with a live `aria-label` naming the mode, the builder and their class.
- **iOS** — inputs are 16px so Safari doesn't zoom the page on focus.
- **Motion** — `prefers-reduced-motion` disables all transitions and the decode shimmer.
- **Modal** — the share status dialog traps focus, closes on Escape or backdrop click, and returns focus to the button that opened it.

The hero gradient was measured, not eyeballed, and the first attempt failed: fading to lime put the body copy on a mid-tone at 3.7:1. The gradient now stays green top to bottom and the bright colour lives in a solid footer band, where dark text sits on it at 6.2:1.

---

## Tests

```bash
npm install
npm test
```

`test/render-harness.mjs` extracts the rendering half of `index.html`, runs it against `@napi-rs/canvas` with a stubbed `document.createElement`, and asserts:

- all three modes render at the correct dimensions **in both themes**, including the 2× export
- the 1200×630 share card renders for every mode and stays under the function body limit
- **the QR decodes back to the exact URL** — standalone across versions 2–6, at both 156px and 312px, and cropped straight out of a fully composited 2× pass so theme colours can't quietly break scannability
- share ids are unique across 3000 draws, 12 chars, URL-safe
- contact rows scale 0→4 and whitespace-only input never creates an empty row
- the empty first-paint state doesn't throw
- `drawCover` fills the slot and preserves aspect ratio across 1:1, 9:16, 16:9, 4:1 and sub-slot-size inputs
- a face in the upper third survives a portrait crop
- long names shrink to fit instead of overflowing
- builder class is deterministic, on-list, and evenly distributed over 4000 samples
- pass numbers land in 1–247
- **the hashtag is exactly `#FrameInGoa`** everywhere in the file
- names in Devanagari, Chinese, Arabic and emoji don't throw

Rendered PNGs land in `test/out/` for eyeballing. The harness covers the draw path only — decode and share are browser APIs and need a real device.

Browser checks that can't be automated here: HEIC from an actual iPhone, `navigator.share` on iOS and Android, and a 12MP+ upload on iOS Safari.

---

## Browser support

Chrome / Edge 90+, Firefox 90+, Safari 15+. HEIC works everywhere: natively on Safari, via the WASM fallback elsewhere. `navigator.share` with files is mobile Safari 15+ and Android Chrome; desktop falls back to download + intent.

---

## Deploying

See **[DEPLOY.md](DEPLOY.md)** for the full runbook — push, Vercel setup, the Blob store, and a post-deploy verification checklist.

Short version: import the repo on Vercel with preset **Other** and no build command, create a **Blob** store in Storage and connect it to the project, then redeploy. That's the only configuration required.

---

## Notes

Fan-made, for the HH Goa 2026 Open Trials. Not affiliated with or endorsed by Hacker House Goa or 2:47 PM Studio. Fonts are Space Grotesk and JetBrains Mono via Google Fonts (both OFL).

MIT licensed — see [LICENSE](LICENSE).
