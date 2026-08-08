import { list } from "@vercel/blob";

/**
 * GET /s/<id>
 *
 * Serves the Open Graph tags X's crawler reads, pointing og:image at the
 * user's actual generated card. Humans get a landing page with the image
 * and a CTA back to the generator — so a shared link is also a funnel,
 * not just a metadata shim.
 *
 * Stateless: the blob pathname is the id, so there's no database.
 */
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );

export default async function handler(req, res) {
  const id = String(req.query.id || "").replace(/[^A-Za-z0-9_-]/g, "").slice(0, 32);
  const proto = (req.headers["x-forwarded-proto"] || "https").split(",")[0];
  const site = `${proto}://${req.headers.host}`;

  let image = null;
  if (id) {
    try {
      const { blobs } = await list({ prefix: `frames/${id}`, limit: 1 });
      if (blobs.length) image = blobs[0].url;
    } catch (_) { /* unknown or expired id — fall through to a text card */ }
  }

  const title = "HH Goa 2026 Builder Pass";
  const desc  = "Upload a photo, get your builder class, ship it in seconds. Works for your whole crew. #FrameInGoa";

  // No static fallback image: an og:image pointing at a missing file makes
  // the crawler render a broken card, which is worse than a text card.
  const imageTags = image ? `
<meta property="og:image" content="${esc(image)}" />
<meta property="og:image:width" content="1200" />
<meta property="og:image:height" content="630" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:image" content="${esc(image)}" />` : `
<meta name="twitter:card" content="summary" />`;

  res.setHeader("content-type", "text/html; charset=utf-8");
  res.setHeader("cache-control", "public, max-age=300, s-maxage=86400");
  res.status(200).send(`<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${esc(title)}</title>
<meta name="description" content="${esc(desc)}" />
<meta property="og:type" content="website" />
<meta property="og:title" content="${esc(title)}" />
<meta property="og:description" content="${esc(desc)}" />
<meta property="og:url" content="${esc(site)}/s/${esc(id)}" />
<meta name="twitter:title" content="${esc(title)}" />
<meta name="twitter:description" content="${esc(desc)}" />${imageTags}
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet" />
<style>
  *{box-sizing:border-box}
  body{margin:0;min-height:100dvh;display:grid;place-items:center;padding:26px;
    background:radial-gradient(900px 520px at 70% -10%,rgba(255,212,0,.14),transparent 60%),#08301E;
    color:#FDF6E3;font-family:'Space Grotesk',system-ui,sans-serif;text-align:center}
  .card{max-width:660px;width:100%}
  img{width:100%;height:auto;border-radius:14px;display:block;
    box-shadow:0 22px 60px rgba(0,0,0,.5);border:1px solid rgba(253,246,227,.14)}
  h1{font-size:clamp(21px,4.4vw,30px);margin:24px 0 6px;letter-spacing:-.01em}
  p{color:rgba(253,246,227,.66);font-size:14.5px;margin:0 0 22px;line-height:1.55}
  a.cta{display:inline-block;background:linear-gradient(180deg,#FFE04A,#FFD400);color:#0A3B25;
    font-weight:700;text-decoration:none;padding:14px 30px;border-radius:11px;font-size:15px}
  .tag{font-family:'JetBrains Mono',monospace;font-size:11.5px;letter-spacing:.14em;
    color:#FFD400;margin-top:20px}
</style>
</head><body>
  <div class="card">
    ${image ? `<img src="${esc(image)}" alt="Hacker House Goa 2026 builder pass" />` : ""}
    <h1>Make your own builder pass</h1>
    <p>Upload a photo, get your builder class, download and share. No signup, takes about three seconds &mdash; and you can pull your whole crew into one frame.</p>
    <a class="cta" href="${esc(site)}/">Generate mine &rarr;</a>
    <div class="tag">#FrameInGoa</div>
  </div>
</body></html>`);
}
