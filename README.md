# Floorplan2BIM — 2D floor plan → 3D BIM

A floor plan image goes in. A valid, editable **IFC4** building model comes out —
walls with centrelines and thickness, doors and windows hosted _in_ those walls,
rooms as bounded `IfcSpace` with computed areas, at correct real-world scale.

Not a mesh. Not a tracing.

```
JPG / PNG / PDF / DXF  →  clean  →  detect walls  →  vectorise + topology
                                                          ↓
        .ifc  ←  validate  ←  extrude  ←  confirm gate  ←  rooms + openings
```

---

## Results on the benchmark

Ten plans (a 2 BHK and a 1 BHK, each in five conditions: clean, rotated,
phone-photo, low-DPI, noisy scan), scored against exact ground truth.

| metric                     |                 result | target        |
| -------------------------- | ---------------------: | ------------- |
| Wall recall / precision    |      **0.967 / 0.968** | ≥ 0.90 / 0.85 |
| Wall F1                    |              **0.967** | ≥ 0.88        |
| Room area error (mean)     |              **1.9 %** | ≤ 5 %         |
| Scale error (mean abs)     |              **1.2 %** | ≤ 5 %         |
| Opening recall             |              **0.975** | ≥ 0.70        |
| Door/window classification |               **1.00** | ≥ 0.75        |
| Room naming accuracy       |               **0.78** | ≥ 0.70        |
| IFC validation score       |               **0.91** | ≥ 0.90        |
| Max junction gap           | **0 mm** on 9/10 plans | ≤ 1 mm        |
| Median wall-clock          |              **6.5 s** | —             |

Headline composite **0.909**. Nine of ten plans score above 0.90; the tenth
(`2bhk_scan`) is the honest weak case and is left in rather than tuned away.

The brief asks for 70–80 %. On clean and rotated inputs this sits at
95–100 % wall recall with room areas inside 1 %. It degrades on low-DPI scans —
see [Where it breaks first](#where-it-breaks-first), which is the honest part.

Reproduce:

```bash
make dataset && make eval
```

---

## Quick start

```bash
docker compose up --build
# web app  → http://localhost:3000
# API docs → http://localhost:8000/docs
```

Or without Docker:

```bash
# Terminal 1 — the CV/IFC service
cd services/cv && pip install -e ".[all]" && python -m plan2ifc serve

# Terminal 2 — the web app
cd apps/web && npm install && npm run dev
```

One-shot, no server:

```bash
python -m plan2ifc convert my-plan.jpg -o out/
# → out/my-plan.ifc  +  out/debug/*.png  (one render per stage)
```

---

## Deploying

The two parts deploy separately.

**Conversion API (`services/cv`) — a Docker host such as Render.** It cannot run
on Vercel: it needs Tesseract, ~640 MB of Python libraries, background job
threads and a persistent disk. `render.yaml` at the repo root sets it up as a
Render Blueprint (Docker web service + 1 GB disk at `/data`). After the first
deploy, set `P2I_CORS_ORIGINS` to the web app's URL. Railway, Fly.io or Cloud
Run work the same way with the existing `services/cv/Dockerfile`.

**Web app (`apps/web`) — Vercel.** Import the repo, set **Root Directory** to
`apps/web`, and set `NEXT_PUBLIC_API_BASE` to the API's public HTTPS URL. It is
read at build time, so redeploy after changing it. Uploads go from the browser
straight to the API, so Vercel's request-size limit does not apply.

---
