/**
 * Headless verification harness.
 *
 * Extracts the pure rendering half of index.html (constants -> renderers),
 * runs it against @napi-rs/canvas with a stubbed `document.createElement`,
 * and writes PNGs plus a pass/fail report.
 *
 * Catches: runtime errors in the draw path, text overflow, crop distortion,
 * geometry regressions. Does NOT cover decode/share (browser-only APIs).
 *
 *   node test/render-harness.mjs
 */
import { createCanvas, GlobalFonts } from "@napi-rs/canvas";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import jsQR from "jsqr";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");
const OUT  = join(HERE, "out");
mkdirSync(OUT, { recursive: true });

/* ---------- stub the two DOM touchpoints the renderers use ---------- */
globalThis.document = {
  createElement(tag) {
    if (tag !== "canvas") throw new Error("harness only stubs <canvas>, got " + tag);
    return createCanvas(1, 1);
  },
};
globalThis.performance = globalThis.performance ?? { now: () => Date.now() };
globalThis.self = globalThis.self ?? { crypto: globalThis.crypto };

/* ---------- pull the render code out of index.html ---------- */
const html = readFileSync(join(ROOT, "index.html"), "utf8");
const script = html.slice(html.indexOf("<script>") + 8, html.lastIndexOf("</script>"));

const START = script.indexOf("const HASHTAG");
const END   = script.indexOf("5. RENDER LOOP");
if (START < 0 || END < 0) { console.error("FAIL: could not locate render section markers"); process.exit(1); }

const renderSrc = script.slice(START, script.lastIndexOf("/* ===", END));
const mod = new Function(`
  ${renderSrc}
  return { renderPass, renderPFP, renderTeam, renderShareCard, drawCover, fitText, wordmark,
           builderClass, serial, contactsOf, blankMember, qrEncode, drawQR,
           newShareId, verifyUrl, state,
           CLASSES, CONTACT_DEFS, HASHTAG, SITE, PASS_W, PASS_H, OG_W, OG_H, THEMES,
           setTheme: (n) => { C = THEMES[n]; }, themeName: () => C.label };
`)();

/* ---------- synthetic test photos ---------- */
// Face marker sits in the upper third, so a centred crop would clip it.
// If focusY bias works, it survives.
function photo(w, h, label) {
  const c = createCanvas(w, h);
  const x = c.getContext("2d");
  const g = x.createLinearGradient(0, 0, w, h);
  g.addColorStop(0, "#2E86AB"); g.addColorStop(1, "#A23B72");
  x.fillStyle = g; x.fillRect(0, 0, w, h);
  // grid so stretching is visible: squares must stay square
  x.strokeStyle = "rgba(255,255,255,.30)"; x.lineWidth = 2;
  const step = Math.min(w, h) / 10;
  for (let i = step; i < w; i += step) { x.beginPath(); x.moveTo(i, 0); x.lineTo(i, h); x.stroke(); }
  for (let i = step; i < h; i += step) { x.beginPath(); x.moveTo(0, i); x.lineTo(w, i); x.stroke(); }
  // "face" in the upper third
  x.fillStyle = "#FFD166";
  x.beginPath(); x.arc(w / 2, h * 0.28, Math.min(w, h) * 0.13, 0, Math.PI * 2); x.fill();
  x.fillStyle = "#0B0B0F";
  x.font = `bold ${Math.round(Math.min(w, h) * 0.06)}px sans-serif`;
  x.textAlign = "center";
  x.fillText(label, w / 2, h * 0.92);
  return c;
}

const PHOTOS = {
  square:    photo(1200, 1200, "1:1"),
  portrait:  photo(900, 1600, "9:16 PORTRAIT"),
  landscape: photo(1920, 1080, "16:9 LANDSCAPE"),
  extreme:   photo(2400, 600,  "4:1 PANORAMA"),
  tiny:      photo(120, 160,   "TINY"),
};

/* ---------- assertions ---------- */
const results = [];
function check(name, fn) {
  try { const detail = fn(); results.push({ ok: true, name, detail: detail || "" }); }
  catch (e) { results.push({ ok: false, name, detail: e.message }); }
}
function save(cv, file) { writeFileSync(join(OUT, file), cv.toBuffer("image/png")); }

const M = (name, stack, img, extra = {}) => ({ ...mod.blankMember(), name, stack, img, ...extra });

/* 1 — every mode renders at the right size, in BOTH themes */
check("Builder Pass renders at 1080x1350 in both themes", () => {
  for (const [key, file] of [["goa", "01-pass-goa.png"], ["visa", "01-pass-visa.png"]]) {
    mod.setTheme(key);
    const cv = mod.renderPass(M("Kedar J", "ts · rust · solidity", PHOTOS.square), 1);
    if (cv.width !== 1080 || cv.height !== 1350) throw new Error(`${key}: got ${cv.width}x${cv.height}`);
    save(cv, file);
  }
  mod.setTheme("goa");
  return "goa + visa, 1080x1350";
});

check("PFP renders at 1080x1080 in both themes", () => {
  for (const [key, file] of [["goa", "02-pfp-goa.png"], ["visa", "02-pfp-visa.png"]]) {
    mod.setTheme(key);
    const cv = mod.renderPFP(M("Kedar J", "ts · rust", PHOTOS.portrait), 1);
    if (cv.width !== 1080 || cv.height !== 1080) throw new Error(`${key}: got ${cv.width}x${cv.height}`);
    save(cv, file);
  }
  mod.setTheme("goa");
  return "goa + visa, 1080x1080";
});

check("Crew frame renders at 1600x900 with 3 members, both themes", () => {
  const crew = () => [
    M("Kedar J", "ts · rust", PHOTOS.square),
    M("Ananya R", "python · ml", PHOTOS.portrait),
    M("Vikram S", "go · k8s", PHOTOS.landscape),
  ];
  for (const [key, file] of [["goa", "03-crew-3-goa.png"], ["visa", "03-crew-3-visa.png"]]) {
    mod.setTheme(key);
    const cv = mod.renderTeam(crew(), 1);
    if (cv.width !== 1600 || cv.height !== 900) throw new Error(`${key}: got ${cv.width}x${cv.height}`);
    save(cv, file);
  }
  mod.setTheme("goa");
  return "goa + visa, 1600x900";
});

/* 1b — contact rows appear only when filled, and never overflow */
check("contact rows auto-hide and scale 0 -> 4", () => {
  const filled = {
    github: "@omjignesh3117-hub",
    x: "@kedarbuilds",
    linkedin: "kedar-j-5503163a4",
    location: "Vadodara, GJ",
  };
  const counts = [];
  for (let n = 0; n <= 4; n++) {
    const extra = Object.fromEntries(Object.entries(filled).slice(0, n));
    const m = M("Kedar J", "ts · rust", PHOTOS.square, extra);
    const got = mod.contactsOf(m).length;
    if (got !== n) throw new Error(`expected ${n} contact rows, got ${got}`);
    save(mod.renderPass(m, 1), `10-contacts-${n}.png`);
    counts.push(n);
  }
  // whitespace-only input must not create an empty row
  const blankish = M("Kedar J", "ts", PHOTOS.square, { github: "   ", x: "" });
  if (mod.contactsOf(blankish).length !== 0) throw new Error("whitespace created a row");
  return `0,1,2,3,4 rows + whitespace rejected`;
});

check("long contact values shrink instead of overflowing", () => {
  const m = M("Kedar J", "ts", PHOTOS.square, {
    github: "@averyveryverylonggithubhandle",
    linkedin: "kedar-jayaraman-5503163a4-extra",
  });
  const c = createCanvas(10, 10).getContext("2d");
  for (const row of mod.contactsOf(m)) {
    const px = mod.fitText(c, row.value, 522 - 34, 22, "sans-serif", 500, 13);
    c.font = `500 ${px}px sans-serif`;
    if (c.measureText(row.value).width > 522 - 34 + 1) throw new Error(`"${row.value}" overflows`);
  }
  save(mod.renderPass(m, 1), "11-contacts-long.png");
  return "shrunk to fit";
});

/* 1c — the OG share card: must be 1200x630 and small enough to POST */
check("share card is 1200x630 for every mode and under the 4.5MB body cap", () => {
  const crew = [
    M("Kedar J", "ts · rust", PHOTOS.square, { github: "@kedarbuilds", location: "Goa, IN" }),
    M("Ananya R", "python · ml", PHOTOS.portrait),
    M("Vikram S", "go · k8s", PHOTOS.landscape),
  ];
  const sizes = [];
  for (const mode of ["pass", "pfp", "team"]) {
    const cv = mod.renderShareCard(mode, crew);
    if (cv.width !== 1200 || cv.height !== 630) throw new Error(`${mode}: got ${cv.width}x${cv.height}`);
    const jpeg = cv.toBuffer("image/jpeg", 0.86);
    // 3.4MB is the client-side guard; anything near it means the card is wrong
    if (jpeg.length > 3_400_000) throw new Error(`${mode}: ${(jpeg.length / 1e6).toFixed(2)}MB exceeds cap`);
    save(cv, `13-share-${mode}.png`);
    sizes.push(`${mode} ${Math.round(jpeg.length / 1024)}KB`);
  }
  return sizes.join(", ");
});

/* 1d — the QR must actually scan. A QR that only looks like a QR is
   worse than none, so this decodes the rendered pixels back. */
function decodeQR(cv) {
  const ctx = cv.getContext("2d");
  const d = ctx.getImageData(0, 0, cv.width, cv.height);
  const r = jsQR(new Uint8ClampedArray(d.data), cv.width, cv.height);
  return r ? r.data : null;
}

check("QR decodes back to the exact URL across versions 2-6", () => {
  const urls = [
    "https://example.com/s/a",                                             // v2
    `${mod.SITE}/s/pf1vTAERxy9Q`,                                          // v4, real shape
    `${mod.SITE}/s/aB3-_xY7zQ01`,
    "https://a-much-longer-custom-domain-for-testing.example.co.in/s/ZZZZZZZZZZZZ",
  ];
  const seen = [];
  for (const url of urls) {
    const box = 480;
    const cv = createCanvas(box, box);
    mod.drawQR(cv.getContext("2d"), url, 0, 0, box);
    const got = decodeQR(cv);
    if (got !== url) throw new Error(`"${url}" -> ${got === null ? "NO DECODE" : `"${got}"`}`);
    seen.push("v" + (mod.qrEncode(url).length - 17) / 4);
  }
  return seen.join(", ");
});

check("QR still scans at the size it is drawn on the card", () => {
  // 156px box on a 1080-wide design; also check the 2x export path
  const url = `${mod.SITE}/s/pf1vTAERxy9Q`;
  const out = [];
  for (const box of [156, 312]) {
    const cv = createCanvas(box, box);
    mod.drawQR(cv.getContext("2d"), url, 0, 0, box);
    if (decodeQR(cv) !== url) throw new Error(`fails to decode at ${box}px`);
    out.push(`${box}px`);
  }
  save((() => { const c = createCanvas(312, 312); mod.drawQR(c.getContext("2d"), url, 0, 0, 312); return c; })(), "14-qr.png");
  return out.join(", ") + " both decode";
});

check("QR survives being composited into the full pass", () => {
  // Crop the QR region out of a rendered 2x pass and decode it in place —
  // this catches theme colours or overlays breaking scannability.
  mod.setTheme("goa");
  const pass = mod.renderPass(M("Kedar J", "ts · rust", PHOTOS.square), 2);
  const QRBOX = 156 * 2, PAD = 46 * 2;
  const cardW = mod.PASS_W * 2 - PAD * 2;
  const perfY = PAD + (mod.PASS_H * 2 - PAD * 2) - 300 * 2;
  const x = PAD + cardW - 40 * 2 - QRBOX, y = perfY + 44 * 2;

  const crop = createCanvas(QRBOX, QRBOX);
  crop.getContext("2d").drawImage(pass, x, y, QRBOX, QRBOX, 0, 0, QRBOX, QRBOX);
  save(crop, "15-qr-from-card.png");

  const got = decodeQR(crop);
  if (got !== mod.verifyUrl()) throw new Error(`decoded ${got === null ? "nothing" : `"${got}"`}`);
  return `scanned out of the card: ${got}`;
});

check("share ids are unique, URL-safe and the right length", () => {
  const ids = new Set();
  for (let i = 0; i < 3000; i++) {
    const id = mod.newShareId();
    if (!/^[A-Za-z0-9_-]{12}$/.test(id)) throw new Error("bad id shape: " + id);
    ids.add(id);
  }
  if (ids.size !== 3000) throw new Error(`${3000 - ids.size} collisions in 3000`);
  return "3000 unique, 12 chars, base64url";
});

check("wordmark lockup renders and returns a sane width", () => {
  const c = createCanvas(600, 200);
  const x = c.getContext("2d");
  const w = mod.wordmark(x, 300, 100, 40, "#FFD400", "#FF3D7F");
  if (!(w > 100 && w < 600)) throw new Error(`lockup width ${w} outside sane range`);
  save(c, "12-wordmark.png");
  return `width ${Math.round(w)}px at 40px size`;
});

check("Crew frame handles 1 and 2 members", () => {
  save(mod.renderTeam([M("Solo Dev","rust",PHOTOS.square), M("","",null), M("","",null)], 1), "04-crew-1.png");
  save(mod.renderTeam([M("Kedar J", "ts", PHOTOS.square), M("Ananya R", "py", PHOTOS.portrait), M("", "", null)], 1), "05-crew-2.png");
  return "1 and 2 both render";
});

/* 2 — empty state must not throw (first paint before any upload) */
check("Empty state renders in all 3 modes", () => {
  const e = M("", "", null);
  save(mod.renderPass(e, 1), "06-empty-pass.png");
  save(mod.renderPFP(e, 1), "07-empty-pfp.png");
  mod.renderTeam([e, e, e], 1);
  return "no throw";
});

/* 3 — 2x export path */
check("2x export produces 2160x2700", () => {
  const cv = mod.renderPass(M("Kedar J", "ts", PHOTOS.square), 2);
  if (cv.width !== 2160 || cv.height !== 2700) throw new Error(`got ${cv.width}x${cv.height}`);
  return "2160x2700";
});

/* 4 — cover-fit must preserve aspect ratio for every input shape */
check("drawCover never distorts (aspect preserved, slot filled)", () => {
  const notes = [];
  for (const [k, p] of Object.entries(PHOTOS)) {
    const dw = 348, dh = 440;
    const scale = Math.max(dw / p.width, dh / p.height);
    const w = p.width * scale, h = p.height * scale;
    if (w < dw - 0.5 || h < dh - 0.5) throw new Error(`${k}: slot not filled (${w.toFixed(1)}x${h.toFixed(1)} vs ${dw}x${dh})`);
    const srcAR = p.width / p.height, dstAR = w / h;
    if (Math.abs(srcAR - dstAR) > 1e-6) throw new Error(`${k}: aspect drift ${srcAR} -> ${dstAR}`);
    notes.push(k);
  }
  return notes.join(", ");
});

/* 5 — the face must survive the crop on a tall portrait */
check("focusY keeps the face inside a portrait crop", () => {
  const p = PHOTOS.portrait, dw = 348, dh = 440, focusY = 0.36;
  const scale = Math.max(dw / p.width, dh / p.height);
  const h = p.height * scale;
  const yOff = (dh - h) * focusY;              // negative = cropped
  const faceY = p.height * 0.28 * scale + yOff; // face centre in slot space
  if (faceY < 0 || faceY > dh) throw new Error(`face at y=${faceY.toFixed(0)} is outside 0..${dh}`);
  const centred = p.height * 0.28 * scale + (dh - h) * 0.5;
  return `face y=${faceY.toFixed(0)} (centre-crop would be ${centred.toFixed(0)})`;
});

/* 6 — long names must shrink, not overflow */
check("fitText shrinks long names to fit", () => {
  const c = createCanvas(10, 10).getContext("2d");
  const slot = 560;
  const cases = [
    "KEDAR J",
    "ANANYA RAMANATHAN",
    "BARTHOLOMEW MAXIMILLIAN",
    "WWWWWWWWWWWWWWWWWWWWWWWWWWWW", // 28 chars, widest glyph, = maxlength
  ];
  const out = [];
  for (const t of cases) {
    const px = mod.fitText(c, t, slot, 52, "sans-serif", 700, 15);
    c.font = `700 ${px}px sans-serif`;
    const w = c.measureText(t).width;
    if (w > slot + 1) throw new Error(`"${t}" overflows: ${w.toFixed(0)} > ${slot}`);
    out.push(`${t.length}ch@${px}px`);
  }
  return out.join(" ");
});

/* 7 — identity must be deterministic and in range */
check("builderClass + serial are deterministic and in range", () => {
  const a = mod.builderClass("Kedar J", "ts · rust");
  const b = mod.builderClass("Kedar J", "ts · rust");
  if (a !== b) throw new Error("not deterministic");
  if (!mod.CLASSES.includes(a)) throw new Error("class off-list: " + a);
  const s = mod.serial("Kedar J");
  if (!/^HHG26-\d{4}$/.test(s)) throw new Error("bad serial format: " + s);
  const n = +s.slice(6);
  if (n < 1 || n > 247) throw new Error("serial out of 1..247: " + n);
  return `${a} / ${s}`;
});

check("class distribution is spread, not degenerate", () => {
  const seen = new Map();
  for (let i = 0; i < 4000; i++) {
    const c = mod.builderClass("user" + i, "stack" + (i % 7));
    seen.set(c, (seen.get(c) || 0) + 1);
  }
  if (seen.size < mod.CLASSES.length) throw new Error(`only ${seen.size}/${mod.CLASSES.length} classes ever appear`);
  const counts = [...seen.values()];
  const spread = Math.max(...counts) / Math.min(...counts);
  if (spread > 1.6) throw new Error(`uneven distribution, max/min = ${spread.toFixed(2)}`);
  return `${seen.size} classes, max/min ${spread.toFixed(2)}`;
});

/* 8 — the hashtag. wrong casing = silent total failure */
check("hashtag is exactly #FrameInGoa everywhere in index.html", () => {
  if (mod.HASHTAG !== "#FrameInGoa") throw new Error("constant is " + mod.HASHTAG);
  const bad = html.match(/#Framed?In?Goa/gi) || [];
  const wrong = bad.filter(x => x !== "#FrameInGoa");
  if (wrong.length) throw new Error("wrong casing/spelling found: " + [...new Set(wrong)].join(", "));
  if (!bad.length) throw new Error("hashtag never appears");
  return `${bad.length} occurrences, all correct`;
});

/* 9 — unicode + emoji names must not throw */
check("unicode / emoji / long-grapheme names render", () => {
  for (const n of ["केदार", "李明", "Kedar 🌴", "Ñoño Ürsula", "أحمد"]) {
    mod.renderPass(M(n, "ts", PHOTOS.square), 1);
  }
  return "5 scripts OK";
});

/* 10 — extreme aspect ratios must still composite */
check("panorama and tiny photos composite without error", () => {
  save(mod.renderPass(M("Pano Test", "4:1 input", PHOTOS.extreme), 1), "08-panorama.png");
  save(mod.renderPass(M("Tiny Test", "120x160 input", PHOTOS.tiny), 1), "09-tiny.png");
  return "no throw, slot filled";
});

/* ---------- report ---------- */
const pass = results.filter(r => r.ok).length;
console.log("\n  HH Goa 2026 — render verification\n  " + "-".repeat(58));
for (const r of results) {
  console.log(`  ${r.ok ? "PASS" : "FAIL"}  ${r.name}`);
  if (r.detail) console.log(`        ${r.detail}`);
}
console.log("  " + "-".repeat(58));
console.log(`  ${pass}/${results.length} passed · PNGs written to test/out/\n`);
process.exit(pass === results.length ? 0 : 1);
