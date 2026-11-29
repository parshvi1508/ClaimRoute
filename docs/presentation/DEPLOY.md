# Deploy for Presentation Day

Three deploy routes ranked by effort. Pick one primary and keep one backup live.

---

## Route A (primary): GitHub Pages

**Cost:** 2 minutes, free, zero maintenance.
**URL you will get:** `https://parshvi1508.github.io/ClaimRoute/`

### Enable it

1. Open `https://github.com/parshvi1508/ClaimRoute/settings/pages`
2. Source: **Deploy from a branch**
3. Branch: **master**, Folder: **/docs**
4. Click **Save**
5. Wait 60 seconds. GitHub Actions runs a `pages build and deployment` job.
6. Verify in a second browser tab (not cached):

```bash
curl -I https://parshvi1508.github.io/ClaimRoute/
# expect HTTP/2 200
curl -I https://parshvi1508.github.io/ClaimRoute/showcase/
# expect HTTP/2 200
```

If you get 404 after 2 minutes, the Actions run failed. Check:
`https://github.com/parshvi1508/ClaimRoute/actions`

### What is served

- `/` redirects to `/showcase/` (via `docs/index.html`)
- `/showcase/` is the full stakeholder page
- `/architecture.md` and `/results-2026-11-16.md` render as raw text (Pages has `.nojekyll`)

---

## Route B (backup): Claude Artifact

**Cost:** 10 seconds. Already published.
**URL:** `https://claude.ai/artifact/JgYLp46kXS1zKxZGCrpakN`

### Make it public

1. Open the URL above (you are the owner, you see the full page).
2. Click **Share** in the top-right.
3. Set to **Anyone with link can view**.
4. Copy the share link. That is what you give out.

### Trade-off

Private route by default, so anyone who refreshes without your share link will see a 404.
Use this only if Pages fails on demo day.

---

## Route C (overkill backup): Vercel

**Cost:** 60 seconds, free, zero config.

```bash
npm i -g vercel
cd /path/to/ClaimRoute/docs/showcase
vercel --prod
# follow prompts, accept defaults
```

Gives a `https://<project>.vercel.app/` URL you own.
Use this if GitHub Pages is blocked by the college WiFi (some campus firewalls do this).

---

## Pre-demo sanity script

Run this the morning of the demo on the laptop you will present from.

```bash
# 1. open the Pages URL in the browser you will present from
open https://parshvi1508.github.io/ClaimRoute/

# 2. in that tab, walk the checklist:
#    [ ] hero loads, cursive subtitle renders
#    [ ] mermaid architecture diagram shows as SVG (not raw text)
#    [ ] playground: click "Golden Gate" gallery button, see claims
#    [ ] specialists: click Run on Numerical, see steps animate
#    [ ] compare: hit "Run comparison", see 3 columns
#    [ ] results: F1 bar chart renders, McNemar bar chart renders
#    [ ] calibration: reliability diagram renders
#    [ ] McNemar tool: click "Load demo", see p = 0.3916
#    [ ] theme toggle: round button in nav flips light/dark
```

If anything fails, swap to Route B URL within 20 seconds.

---

## After demo

Branches still cluttering remote (delete via GitHub UI, API path is blocked by the agent proxy):

- `claude/gate1-l4-ablation-cleanup` (merged, safe)
- `fty` (abandoned initial fork, safe)

Open `https://github.com/parshvi1508/ClaimRoute/branches` and click the trash icon next to each.
