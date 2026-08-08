# Deploy runbook

Five commits are already made locally on `main`, with `origin` set to
`https://github.com/AnuragU03/HHGoa.git`. Everything below runs from
`C:\Users\anura\Desktop\HHGoa`.

---

## 1. Push

```powershell
git push -u origin main
```

That's it — the repo, remote, commits and author identity
(`AnuragU03 <anuragugargol@gmail.com>`) are already configured.

If GitHub rejects the push because the remote already has commits:

```powershell
git pull --rebase origin main
git push -u origin main
```

---

## 2. Deploy to Vercel

The app works as a plain static site. The only reason it needs Vercel specifically
is the desktop share route (`/api/share` + `/s/<id>`), which requires Blob storage.

### Option A — dashboard (easier)

1. [vercel.com/new](https://vercel.com/new) → **Import Git Repository** → pick `AnuragU03/HHGoa`
2. Framework Preset: **Other**. Leave build command and output directory empty — there is no build step.
3. **Deploy**
4. In the project → **Storage** → **Create Database** → **Blob** → access **Public** → name it `frames`
5. Connect it to this project, with **Production**, **Preview** and **Development** all ticked. This auto-adds `BLOB_READ_WRITE_TOKEN`.
6. **Deployments** → **Redeploy** so the function picks up the new env var

### Option B — CLI

```powershell
npm i -g vercel
vercel login
vercel link          # select the AnuragU03/HHGoa project
# create the Blob store in the dashboard (step 4 above), then:
vercel env pull      # writes .env.local for local dev
vercel --prod
```

### What Vercel needs from you

| Thing | Value |
|---|---|
| Framework preset | Other (static) |
| Build command | *(none)* |
| Output directory | *(none — repo root)* |
| Install command | `npm install` (default) |
| Env var | `BLOB_READ_WRITE_TOKEN` — created automatically when you connect the Blob store |
| Node version | 20 or 22, either works |

Nothing else. No secrets in the repo, no `.env` to commit.

---

## 3. Verify after deploy

Run these against the live URL, not localhost.

```
[ ] Root loads in under 2s, no login wall, card renders immediately
[ ] Upload a photo → pass appears in well under a second
[ ] Download PNG → real file on disk, 2160×2700
[ ] Switch to Crew Frame, add 2 more photos → three passes, all names legible
[ ] Toggle Goa Green ↔ Entry Visa → both render
```

**Desktop share (the one that needs Vercel):**

```
[ ] Click "Post to X" on desktop
[ ] Button shows "Preparing…", then the X composer opens
[ ] The card preview renders in the draft tweet — YOUR card, not a generic image
[ ] Caption contains #FrameInGoa
[ ] Open the /s/<id> link directly → landing page with the card and a CTA
```

If the preview is blank or generic, the Blob store isn't connected — check
that `BLOB_READ_WRITE_TOKEN` exists in Project → Settings → Environment
Variables, and that you redeployed after adding it. Hit
`https://<your-app>/api/share` directly: it should return
`{"error":"POST only"}`, not a 404.

**On a real phone:**

```
[ ] Upload a .heic straight from the camera roll → works
[ ] Upload a sideways-shot photo → correct rotation, not rotated 90°
[ ] Share button opens the native sheet with the image attached
[ ] Layout usable one-handed, no zoom-on-focus when tapping an input
[ ] Generate 5 cards in a row → no slowdown, no white screen
```

---

## 4. Before you post

```
[ ] Replace og.png — the committed one uses synthetic test photos.
    Generate a real Crew Frame with your team, save it as og.png, commit.
[ ] Record docs/demo.gif (10–15s: upload → class appears → download → share)
    and add it to the README
[ ] Add the live URL to the README and to the repo's About field
[ ] Pin the repo on your GitHub profile
```

---

## Notes

- **Hosting elsewhere?** The app is a single `index.html` and works on Netlify,
  Cloudflare Pages or GitHub Pages with no changes. You lose only the desktop
  link preview — mobile share still attaches the real image, and desktop falls
  back to download + pre-filled composer.
- **Blob cost.** Share cards are ~200–400 KB with a 30-day cache header. Vercel's
  free tier covers this comfortably.
- **`test/out/`** is gitignored — regenerate it any time with `npm test`.
