---
name: Goa Entry Visa
description: HH Goa 2026 builder pass generator — border-control bureaucracy repurposed as celebration
colors:
  visa-stamp-yellow: "#FFD400"
  cancellation-magenta: "#E8286B"
  customs-lime: "#8FBB2C"
  bottle-green: "#0B5D3B"
  mid-green: "#07472C"
  deep-green: "#042416"
  document-cream: "#FDF6E3"
  entry-ink: "#08331F"
  terminal-ink: "#03190F"
  panel-ink: "#08301E"
  divider: "#14392A"
  control-edge: "#63A183"
  body-text: "#EDE7DC"
  label-dim: "#9DB1A7"
  label-dimmest: "#8EA298"
  passport-paper: "#F4EDE0"
  passport-paper-shade: "#E7DCC9"
  transit-orange: "#E8541F"
  transit-orange-light: "#FF7A45"
typography:
  display:
    fontFamily: "Bodoni Moda, Space Grotesk, serif"
    fontSize: "clamp(40px, 11.4vw, 150px)"
    fontWeight: 900
    lineHeight: 0.92
    letterSpacing: "-0.005em"
  headline:
    fontFamily: "Space Grotesk, system-ui, sans-serif"
    fontSize: "clamp(24px, 4.6vw, 38px)"
    fontWeight: 700
    lineHeight: 1.06
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Space Grotesk, system-ui, sans-serif"
    fontSize: "21px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Space Grotesk, system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "normal"
  label:
    fontFamily: "JetBrains Mono, monospace"
    fontSize: "10px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "0.18em"
  data:
    fontFamily: "JetBrains Mono, monospace"
    fontSize: "11px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "0.08em"
  devanagari:
    fontFamily: "Noto Sans Devanagari, sans-serif"
    fontSize: "0.60em"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "normal"
rounded:
  stamp: "4px"
  sm: "8px"
  md: "10px"
  lg: "11px"
  card: "14px"
  sheet: "16px"
  pill: "99px"
spacing:
  xs: "6px"
  sm: "9px"
  md: "12px"
  lg: "18px"
  xl: "26px"
  tap: "44px"
components:
  button-cta:
    backgroundColor: "{colors.visa-stamp-yellow}"
    textColor: "#0A3B25"
    rounded: "{rounded.stamp}"
    padding: "13px 30px"
    height: "44px"
  button-primary:
    backgroundColor: "{colors.visa-stamp-yellow}"
    textColor: "{colors.entry-ink}"
    rounded: "{rounded.md}"
    padding: "13px 14px"
    height: "44px"
  button-act:
    backgroundColor: "#0B3A25"
    textColor: "{colors.body-text}"
    rounded: "{rounded.md}"
    padding: "13px 14px"
    height: "44px"
  input-text:
    backgroundColor: "#052014"
    textColor: "{colors.body-text}"
    rounded: "{rounded.sm}"
    padding: "11px"
    height: "44px"
  chip:
    backgroundColor: "#E4F2E2"
    textColor: "#0A3B25"
    rounded: "{rounded.pill}"
    padding: "7px 13px"
  panel:
    backgroundColor: "{colors.panel-ink}"
    textColor: "{colors.body-text}"
    rounded: "{rounded.card}"
    padding: "18px"
---

# Design System: Goa Entry Visa

## Overview

**Creative North Star: "The Immigration Desk"**

This system takes the apparatus of border control — the machine-readable zone, the port of entry, the serial number, the rubber stamp, the barcode — and repurposes it as a celebration. The joke and the craft are the same object: the pass is funny *because* it is meticulous. Every bureaucratic artifact on the card is real work. The MRZ follows the ICAO line format. The QR actually decodes to a live URL, verified by decoding the rendered pixels back in the test harness. The serial is deterministic from a name. Nothing here is a texture standing in for a document.

The interface around that artifact is a dark terminal, and the artifact itself is the only bright thing in the room. Panels are near-black gradients separated by hairline dividers; type is small, tracked and monospaced wherever it labels rather than speaks. The one hero surface inverts this — a bottle-green field under a halftone dot wash, carrying a wordmark large enough to be the largest paint on the page. That inversion is the whole emotional arc of the product: you arrive at a poster and descend into an instrument.

The design refuses two adjacent clichés. It is not a beach poster — there is no sunset gradient, no palm silhouette, no travel-brochure warmth. And it is not a generic dark SaaS dashboard — the accent is a stamp yellow, not an indigo, and controls are pressed rather than lit. Where those two worlds would reach for softness, this one reaches for print: hard offsets, flat bands, no blur on anything that a finger can touch.

**Key Characteristics:**
- Bureaucratic artifacts rendered with real fidelity, never faked as texture
- Dark instrument surrounding a bright document
- Print materials: halftone fields, hard un-blurred offsets, flat colour bands
- Monospace for anything that labels, measures, or identifies
- Two scripts, deliberately — Latin and Devanagari, never blended

## Colors

A bottle-green field with three loud inks on it, and a near-black instrument surrounding all of it.

### Primary
- **Visa Stamp Yellow** (`#FFD400`): the single accent. Wordmark, focus rings, the hero CTA fill, the accent in both canvas themes, the band text on the pass. It is the only colour permitted to carry attention.

### Secondary
- **Cancellation Magenta** (`#E8286B`): the गोवा badge fill and the hard offset shadow under the hero CTA. Named for the cancellation ink a clerk stamps across a used document. Appears twice on the hero and nowhere else in the UI chrome.
- **Customs Lime** (`#8FBB2C`): the solid footer band and the lower halftone field. The brightest surface in the system, and the reason dark text can sit on it at 6.2:1.

### Tertiary
- **Transit Orange** (`#E8541F` → `#FF7A45`): the only gradient in the interface, reserved exclusively for primary actions and the selected tab. Its rarity is what makes a primary action findable in a dark panel.

### Neutral
- **Bottle Green / Mid Green / Deep Green** (`#0B5D3B`, `#07472C`, `#042416`): the hero ground, running top-to-bottom as one continuous gradient.
- **Terminal Ink / Panel Ink** (`#0B0B0F`, `#14141B`): the application ground and panel fills.
- **Divider** (`#26262F`): decorative separation only, never a control boundary.
- **Control Edge** (`#5E5E6C`): every interactive boundary. Distinct from Divider by requirement, not taste — it hits 3:1 for WCAG 1.4.11.
- **Document Cream** (`#FDF6E3`) and **Body Text** (`#EDE7DC`): copy on green and copy on ink respectively.
- **Label Dim / Dimmest** (`#8E8B84`, `#7E7A73`): monospace labels. Dimmest is the floor at 4.5:1; nothing goes quieter.
- **Passport Paper** (`#F4EDE0`, `#E7DCC9`): the Entry Visa theme's document stock.

### Named Rules

**The One-World Rule.** The hero and the generator are the same surface. The app was a near-black terminal (#0B0B0F ground, #14141B panels, an orange primary) bolted onto a green hero — two products in one page, and the seam was the first thing anyone noticed. The app ground is now a green deeper than the hero's darkest stop, so the panel still reads as a separate plane when it hinges up, and the primary action is the hero's yellow. No colour appears in the app that does not appear in the hero.

**The Tinted-Dim Rule.** Secondary text is tinted from the surface it sits on, never grey. The old greys were chosen against near-black; on the green panel they measured 3.8:1 and 3.0:1. `label-dim` and `label-dimmest` are green-tinted and measure 5.6:1 and 4.7:1 on the panel's lighter stop.

**The Band Rule.** Bright colour lives in solid bands, never in the gradient. The hero gradient stays green the entire way down. An earlier revision faded it toward lime, which put body copy on a mid-tone and dropped it to 3.7:1 — so the bright colour moved into the flat footer band, where dark text sits on it at 6.2:1. Any future warmth goes into a band, not a fade.

**The Two-Boundary Rule.** `divider` (`#26262F`) is decorative and `control-edge` (`#5E5E6C`) is functional. Never use the decorative value on something a user can operate; it fails 1.4.11 and the failure is invisible on a good monitor.

**The Theme-Indirection Rule.** No renderer ever names a literal colour. Every canvas fill reads from the active theme object, so both Goa Green and Entry Visa drive identical geometry. A hardcoded hex in a draw function silently breaks one theme.

## Typography

**Display Font:** Space Grotesk (with system-ui, -apple-system, Segoe UI, Roboto)
**Body Font:** Space Grotesk
**Label/Mono Font:** JetBrains Mono
**Devanagari:** Noto Sans Devanagari — a functional dependency, not a decorative one

**Character:** Space Grotesk's slightly mechanical geometry does the shouting; JetBrains Mono does the paperwork. The pairing works because the two never contest the same job — Grotesk speaks, Mono labels, measures, and identifies. Nothing in this system is set in a humanist or serif face.

### Hierarchy
- **Display** (700, `clamp(46px, 13.2vw, 178px)`, 0.86, `-0.035em`): the HACKER गोवा HOUSE lockup. Exactly one instance exists. It is the LCP element.
- **Headline** (700, `clamp(24px, 4.6vw, 38px)`, 1.06, `-0.02em`): the in-app h1.
- **Title** (700, 21px): modal headings.
- **Body** (400, 16px, 1.5): copy and all text inputs. 16px on inputs is load-bearing — anything smaller makes iOS Safari zoom the viewport on focus.
- **Label** (700, 10px, `0.18em`, uppercase): panel labels and section headers.
- **Data** (400, 10.5–11px, `0.08em`): serials, dimensions, render timings, MRZ.

### Named Rules

**The Two-Script Rule.** गोवा is set in Noto Sans Devanagari and is never split into per-character elements, never letter-spaced, and never transformed per glyph. Space Grotesk carries no Devanagari glyphs, so without the explicit family it falls back per-OS or renders tofu; and splitting the string detaches the ो matra from its base. It travels as one indivisible unit, and the font is preloaded with the literal string as a unicode hint.

**The Mono-Labels Rule.** If text labels, measures, or identifies — a field name, a serial, a dimension, a timing — it is JetBrains Mono, uppercase, tracked. If text speaks to a person, it is Space Grotesk, sentence case, untracked. There is no third category.

## Layout

A single centred column capped at 1180px, splitting into a two-column grid above 900px: a fluid controls column and a fixed-max 420px stage. The stage is sticky at `top: 16px` on desktop and static below 900px, where it also reorders above the controls — you see the artifact before the form that drives it.

Spacing is loose and observed rather than a strict scale: 6 / 9 / 12 / 18 / 26px carry most of the rhythm, with panels at 18px internal padding and 16px between them. Two breakpoints do all the work: 900px splits the grid, 560px collapses tabs to a single column, raises touch targets to 48–50px, and drops the crew roster to a wider photo cell.

`--tap: 44px` is a floor applied to every interactive element including summary rows and file drop labels, not just buttons.

## Elevation & Depth

The system is materially flat and separates surfaces with tone and hairlines rather than shadow. Panels are near-black vertical gradients on a slightly darker ground, bounded by a 1px divider. Depth in the hero comes from masked halftone density and a hard text shadow, not from blur.

Shadow appears in exactly three roles, and only one of them is soft.

### Shadow Vocabulary
- **Stamp offset** (`box-shadow: 4px 4px 0 #E8286B`): the hero CTA. Hard, un-blurred, coloured. Shifts to `6px 6px` on hover and `1px 1px` on press.
- **Focus ring** (`box-shadow: 0 0 0 3px rgba(255,212,0,.22)` alongside a solid border shift): inputs and drop targets.
- **Overlay lift** (`0 26px 70px rgba(0,0,0,.5)` on the modal, `0 12px 40px rgba(0,0,0,.6)` on the toast): the only genuinely soft shadows, reserved for the two surfaces that leave the document plane.

### Named Rules

**The No-Blur Rule.** Anything a finger can touch casts a hard offset or nothing at all. Blur is reserved for surfaces that have left the page — the modal and the toast. A soft shadow on a button in this system reads as a foreign import.

**The Press-Don't-Light Rule.** Active states displace the element. The CTA translates 2px toward its shadow and the shadow shrinks to match, so the control appears physically pressed. Nothing dims or glows to acknowledge a press.

## Shapes

Rounded rectangles throughout, on a deliberately non-uniform scale where radius encodes function rather than hierarchy: 4px on the hero CTA (a stamp, nearly square), 8–11px on controls and inputs, 14px on panels, 16px on the modal, and full 99px pills on status chips and hero feature tags.

The pass artifact itself introduces the system's one distinctive silhouette: a perforation line separating the main card from its stub, which is where the serial, the barcode and the QR live. Photo wells are hard-cropped 1:1 with a 1.5px dashed boundary when empty and a flush cover-fit image when filled.

## Components

### Buttons
- **Shape:** stamp-square on the hero CTA (4px), gently rounded elsewhere (10px)
- **Hero CTA:** Visa Stamp Yellow on dark green, mono uppercase at `0.18em`, hard magenta offset. The only yellow-filled control in the system.
- **Primary:** the Transit Orange gradient, dark brown text. One per panel, maximum.
- **Secondary:** near-black fill on a divider-toned border, brightening on hover.
- **Hover / Focus:** transforms and border colour at 120–160ms. Focus-visible is a 2–3px solid Visa Stamp Yellow outline at 2–3px offset, never a removed outline.

### Chips
- **Style:** pale green fill, 1.5px Entry Ink border, full pill, mono at 11px
- **Warn variant:** amber fill with a brown border — the only place a warning colour appears

### Cards / Containers
- **Corner Style:** 14px panels, 16px modal
- **Background:** a vertical near-black gradient, one step lighter than the page
- **Shadow Strategy:** none — see Elevation
- **Border:** 1px divider
- **Internal Padding:** 18px, 16px between stacked panels

### Inputs / Fields
- **Style:** near-black fill, 1px Control Edge border, 8px radius, 16px text
- **Focus:** border shifts to Visa Stamp Yellow, background warms one step, 3px translucent yellow ring
- **Drop targets:** 1.5px dashed until filled; a busy state runs a sweeping gradient across the well while a photo decodes

### Navigation
Segmented control rather than a nav bar: a bordered track holding three (or two) equal buttons, the selected one filled with the Transit Orange gradient and marked `aria-pressed`. Collapses to a single column under 560px with 48px minimum height.

### The Pass (signature component)
The generated artifact: a bordered card on the theme ground, carrying a cover-fit photo well with a 0.36 vertical focus bias so faces survive a portrait crop, a name and stack block that shrinks type to fit rather than overflowing, a generated builder class, a CLEARED rubber stamp rotated off-axis, an ICAO-format MRZ block, and a perforated stub holding the serial, a barcode and a scannable QR. It renders at 1× for preview and 2× for export, from the same code path.

## Do's and Don'ts

### Do:
- **Do** route every canvas fill through the active theme object so both themes stay in lockstep.
- **Do** keep `--tap: 44px` as a floor on every interactive element, including `summary` rows and file-drop labels.
- **Do** set text inputs at 16px so iOS Safari does not zoom the viewport on focus.
- **Do** put bright colour in a solid band where dark text can sit on it, never in a gradient behind body copy.
- **Do** preload Noto Sans Devanagari with the literal string `गोवा` as a unicode hint, and gate the first canvas render on `document.fonts.ready` — `fillText` before the webfont resolves silently rasterises a fallback and never repaints.
- **Do** use `control-edge` (`#5E5E6C`) for anything operable and `divider` (`#26262F`) only for decoration.

### Don't:
- **Don't** split, letter-space, or per-glyph transform गोवा. It is one indivisible unit in one specific font.
- **Don't** animate or filter `#preview`. It holds rasterised output; scaling or blurring it makes the preview look soft and misrepresents what the user will download. Animate `.canvas-hold` instead.
- **Don't** add anything to the canvas render path that could disturb the QR — it lives inside the raster, so CSS cannot damage it but the renderer can.
- **Don't** put a soft blurred shadow on an interactive control. Hard offset or nothing.
- **Don't** fade the hero gradient toward lime. It has been tried; body copy drops to 3.7:1.
- **Don't** introduce a second accent hue. Visa Stamp Yellow carries attention alone; magenta and lime are surfaces, not accents.
- **Don't** let a start state live in a base rule when an animation owns it. Start states belong in `from` keyframes with `animation-fill-mode: backwards`, so the reduced-motion `animation: none` override leaves elements at their resting position instead of stranding them invisible.
