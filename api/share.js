import { put } from "@vercel/blob";
import { randomBytes } from "node:crypto";

/**
 * POST { image: "<base64 jpeg>", id?: "<12 chars>" } -> { id }
 *
 * Stores the 1200x630 share card so /s/<id> can serve it as an og:image.
 * The client sends the small share card, not the 2x download asset —
 * Vercel caps function request bodies at 4.5MB.
 *
 * The client supplies the id because the card's QR code has to encode its
 * own /s/<id> URL, and the card is rendered before it is uploaded. Ids are
 * 12 random base64url chars (~71 bits), so they are neither guessable nor
 * realistically collidable. Anything malformed is replaced server-side.
 */
const ID_RE = /^[A-Za-z0-9_-]{8,32}$/;
export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("allow", "POST");
    return res.status(405).json({ error: "POST only" });
  }

  try {
    const b64 = (req.body && req.body.image) || "";
    if (typeof b64 !== "string" || !b64) {
      return res.status(400).json({ error: "missing image" });
    }

    const data = Buffer.from(b64, "base64");
    if (!data.length) return res.status(400).json({ error: "empty image" });
    if (data.length > 3_500_000) return res.status(413).json({ error: "image too large" });

    // JPEG magic number — refuse anything that isn't actually an image
    if (data[0] !== 0xff || data[1] !== 0xd8) {
      return res.status(400).json({ error: "not a jpeg" });
    }

    const asked = (req.body && req.body.id) || "";
    const id = ID_RE.test(asked) ? asked : randomBytes(9).toString("base64url").slice(0, 12);

    await put(`frames/${id}.jpg`, data, {
      access: "public",
      contentType: "image/jpeg",
      addRandomSuffix: false,
      cacheControlMaxAge: 60 * 60 * 24 * 30,
    });

    res.setHeader("cache-control", "no-store");
    return res.status(200).json({ id });
  } catch (err) {
    // The client falls back to download + plain intent when this fails,
    // so a missing BLOB_READ_WRITE_TOKEN degrades instead of breaking.
    return res.status(500).json({ error: String((err && err.message) || err) });
  }
}
