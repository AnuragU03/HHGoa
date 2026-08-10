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
  body{margin:0;min-height:100dvh;display:grid;place-items:center;padding:32px 18px;
    background:radial-gradient(1000px 600px at 50% -10%,rgba(255,212,0,.22),transparent 62%),
               radial-gradient(800px 500px at 80% 110%,rgba(232,40,107,.16),transparent 60%),
               #041A10;
    color:#FDF6E3;font-family:'Space Grotesk',system-ui,sans-serif;text-align:center;
    -webkit-font-smoothing:antialiased}
  .wrap{max-width:720px;width:100%}
  .status-chip{display:inline-flex;align-items:center;gap:8px;font-family:'JetBrains Mono',monospace;font-size:11px;
    letter-spacing:.12em;color:#FF3D7F;background:rgba(232,40,107,.12);border:1.5px solid #FF3D7F;
    padding:6px 14px;border-radius:99px;margin-bottom:14px;text-transform:uppercase;font-weight:700}
  .badge-id{display:inline-block;font-family:'JetBrains Mono',monospace;font-size:12.5px;
    letter-spacing:.16em;color:#FFD400;background:rgba(8,50,31,.85);border:1px solid rgba(255,212,0,.40);
    padding:8px 18px;border-radius:99px;margin-bottom:24px;text-transform:uppercase;box-shadow:0 4px 16px rgba(0,0,0,.3)}
  .card-stage{perspective:1200px;margin-bottom:28px}
  .card-stage img{width:100%;height:auto;border-radius:18px;display:block;
    transform:rotateX(4deg);
    box-shadow:0 30px 80px rgba(0,0,0,.7), 0 0 0 1px rgba(253,246,227,.16);
    transition:transform .3s ease-out}
  .card-stage img:hover{transform:rotateX(0deg) scale(1.01)}
  .footer-card{background:rgba(8,50,31,.55);backdrop-filter:blur(12px);border:1px solid rgba(255,212,0,.22);
    border-radius:18px;padding:26px 22px;margin-top:20px}
  h1{font-size:clamp(22px,4.8vw,34px);margin:0 0 8px;letter-spacing:-.01em;color:#FFD400;font-weight:700}
  p{color:rgba(253,246,227,.82);font-size:15px;margin:0 0 22px;line-height:1.6;max-width:54ch;margin-left:auto;margin-right:auto}
  a.cta{display:inline-flex;align-items:center;gap:10px;background:linear-gradient(180deg,#FFE04A,#FFD400);color:#0A3B25;
    font-weight:700;text-decoration:none;padding:14px 28px;border-radius:99px;font-size:15.5px;
    box-shadow:0 8px 26px rgba(255,212,0,.30);transition:transform .16s, box-shadow .16s}
  a.cta:hover{transform:translateY(-2px);box-shadow:0 12px 32px rgba(255,212,0,.42)}
  a.cta .icon-pill{display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;
    border-radius:50%;background:#0A3B25;color:#FFD400;font-size:12px}
  .tag{font-family:'JetBrains Mono',monospace;font-size:11.5px;letter-spacing:.14em;
    color:rgba(253,246,227,.55);margin-top:22px}
</style>
</head><body>
  <div class="wrap">
    <div><span class="status-chip">✓ OFFICIAL VERIFIED PASS</span></div>
    <div class="badge-id">SERIAL: ${esc(id)}</div>
    <div class="card-stage">
      ${image ? `<img src="${esc(image)}" alt="Hacker House Goa 2026 builder pass" />` : ""}
    </div>
    <div class="footer-card">
      <h1>Create Your Own Builder Pass</h1>
      <p>Upload a photo, get your builder class, and generate your official Hacker House Goa 2026 builder pass in 3 seconds. Works for your whole crew!</p>
      <a class="cta" href="${esc(site)}/">Create Your Pass <span class="icon-pill">&rarr;</span></a>
    </div>
    <div class="tag">#FrameInGoa · HH GOA 2026</div>
  </div>
</body></html>`);
}
