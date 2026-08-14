# plan2ifc — 2D floor plan → 3D BIM

A floor plan image goes in. A valid, editable **IFC4** building model comes out —
walls with centrelines and thickness, doors and windows hosted *in* those walls,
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

| metric | result | target |
| --- | ---: | --- |
| Wall recall / precision | **0.967 / 0.968** | ≥ 0.90 / 0.85 |
| Wall F1 | **0.967** | ≥ 0.88 |
| Room area error (mean) | **1.9 %** | ≤ 5 % |
| Scale error (mean abs) | **1.2 %** | ≤ 5 % |
| Opening recall | **0.975** | ≥ 0.70 |
| Door/window classification | **1.00** | ≥ 0.75 |
| Room naming accuracy | **0.78** | ≥ 0.70 |
| IFC validation score | **0.91** | ≥ 0.90 |
| Max junction gap | **0 mm** on 9/10 plans | ≤ 1 mm |
| Median wall-clock | **6.5 s** | — |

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

## What the output actually contains

The point of IFC is that a wall knows it is a wall. Concretely, every file this
produces has:

- **`IfcWallStandardCase` with both an `Axis` and a `Body` representation.** The
  Axis is the wall's locating line. Revit and ArchiCAD read it to make the wall
  *editable* on import instead of a dumb solid. Emitting only a Body is the most
  common way a technically-valid IFC turns out to be useless to an architect.
- **Openings that genuinely void their host** — `IfcOpeningElement` +
  `IfcRelVoidsElement`, then `IfcDoor`/`IfcWindow` attached by
  `IfcRelFillsElement`. The hole is a real boolean, so quantity takeoff nets it
  off automatically.
- **`IfcSpace` per room** with `Qto_SpaceBaseQuantities` (`NetFloorArea`,
  `GrossFloorArea`, `Perimeter`, `GrossVolume`) and `Pset_SpaceCommon`.
- **A complete spatial tree** — Project → Site → Building → Storey, aggregated
  correctly. A broken tree is why a "valid" file opens showing nothing.
- **Wall types and materials** — thicknesses snapped to standard Indian masonry
  (115 / 230 / 200 mm…) with an `IfcMaterialLayerSet`, so the walls are
  specifiable rather than arbitrary.
- **Millimetre units**, declared properly in `IfcUnitAssignment`.
- **A provenance property set** on every element: `Pset_BuildFlowProvenance`
  carries the detection confidence, which stage produced it, and the raw OCR
  text. Downstream tools can filter on "only elements we were sure about".

Validated by re-opening the written file with a fresh IfcOpenShell handle and
running schema validation — because you cannot detect "the writer produced
something the schema rejects" by inspecting the object you just wrote.

---

## How it works

Ten stages. Each one times itself, records notes and warnings, and writes a
debug render.

| # | Stage | What it does |
| --- | --- | --- |
| 1 | `ingest` | JPG/PNG/PDF/DXF → one grayscale array. DXF carries exact scale forward. |
| 2 | `preprocess` | Denoise, binarise, deskew (with a residual self-check). |
| 3 | `detect_walls` | **Thickness filter** — see below. |
| 4 | `vectorise` | Skeleton → graph → RDP → axis snap → coordinate cluster → weld → T-junctions. |
| 5 | `openings` | Bridge collinear wall gaps; classify door vs window. |
| 6 | `rooms` | Free-space components + OCR labels. |
| 7 | `calibrate` | Four ranked scale estimators, cross-checked and sanity-gated. |
| 8 | `assemble` | Pixels → millimetres, extrude, apply user corrections. |
| 9 | `write_ifc` | IFC4 via IfcOpenShell. |
| 10 | `validate` | Geometric + file-health checks with numbers, not verdicts. |

### The one idea that does most of the work

**Walls are the thick strokes, and nothing else is.**

On any architectural plan, dimension lines, extension lines, furniture, door
swings, hatching, north arrows and text are all drawn *thin*, by convention, in
every CAD office. Wall poché is drawn thick.

So instead of asking "which lines look like walls?" — Hough, which cheerfully
returns dimension lines as walls, the exact phantom-wall failure the brief warns
about — we ask **"which ink is thick?"**. The operator that answers that exactly
is a morphological opening by a disk of radius `r`: thin strokes vanish
completely, thick strokes survive at near-full thickness. One OpenCV call, fully
deterministic, ~8 ms on a 2400 px plan.

The only question is `r`, and it is measured from the drawing, not hardcoded.
See [Three bugs worth reading about](#three-bugs-worth-reading-about) — getting
`r` right was the single highest-leverage fix in the project.

### Topology: the 80 %

Detection gives you a pile of nearly-straight, nearly-aligned, nearly-touching
centrelines. Making every "nearly" into an "exactly" is the work, and the order
is not arbitrary:

1. **Simplify** each skeleton chain (RDP) — removes pixel jitter.
2. **Split** into straight segments; measure each one's thickness as the *median*
   distance-transform value along it (a mean is dragged by door frames).
3. **Snap angles** about each segment's own midpoint — fixes angle, keeps position.
4. **Cluster coordinates** in x and y independently — fixes position, keeps angle.
5. **Weld endpoints** via union-find. Where exactly two non-parallel walls meet,
   the node goes at their true line intersection, not the centroid — that is the
   difference between "close enough" and a properly mitred corner.
6. **Resolve T-junctions** by splitting the host wall at the projection point.
7. Steps 3–5 **run again to a fixed point**, because welding can re-tilt a
   segment that step 3 had already snapped flat.

After step 6, every wall endpoint is either *exactly* shared with another wall or
is a genuine free end. **The "no 3 cm gaps" requirement is satisfied by
construction, not by tolerance** — and stage 10 asserts it (measured max gap:
0.0 mm).

### Rooms close because they cannot not close

Rooms are not traced. They are what remains when you subtract the walls from the
building footprint — so a room is a closed loop *by construction*. There is no
"did the loop close?" question to fail at. The work that makes this possible
happened earlier: welded junctions (no leaks through corners) and bridged
doorways (no leaks through openings).

### Scale is resolved *late*, deliberately

The reference pipeline calibrates at step 2; this one does it at step 7. The
strongest scale reference on an Indian builder's plan is the `12'-0" X 10'-6"`
printed inside each room — it states a real size for a region we have already
measured in pixels. You cannot match that string to a room before you have rooms.

Calibrating late costs nothing (stages 3–6 are scale-free) and buys the best
evidence available. It also means correcting the scale in the UI re-runs one
cheap stage rather than the whole vision stack.

Four estimators, ranked, cross-checked against each other, and **sanity-gated**:
a scale is only admissible if it makes the measured wall thickness land in the
range real masonry occupies (60–600 mm) *and* the total floor area land in the
range dwellings occupy (10–800 m²). Both checks are independent of anything OCR
said, and they turn a bad OCR read into a *degraded* result instead of a
confident nonsense one.

---

## Three bugs worth reading about

These are in the code as comments, because the reasoning is more useful than the
fix. All three were found by the eval harness and were **invisible in the debug
renders** — which is precisely the argument for building the harness first.

**1. Otsu deleted every internal wall.**
The first thickness threshold used Otsu on the skeleton's distance-transform
values, assuming stroke widths are bimodal (thin line work vs thick poché). A
real plan has *three* modes: pen ~1 px, 115 mm partitions ~6 px, 230 mm external
walls ~13 px. Otsu, being two-class, put the split between the two **wall**
modes. Every partition vanished, all seven rooms merged into one, and the wall
mask still looked completely plausible. The fix was to stop asking "where does
the population split?" (ill-posed with three modes) and ask "how wide is the
pen?" — line weight is one CAD setting, so a low percentile estimates it robustly
and the radius sits just above it.

**2. Deskew doubled the skew.**
`atan2(dy, dx)` measures angles clockwise in image coordinates (y grows down);
`cv2.getRotationMatrix2D` takes a counter-clockwise angle. The conventions cancel,
so the correction is `+angle`, not `-angle`. With the sign wrong, a 3.4° photo
became 6.8° — still recognisable, walls still detected, and every downstream
number quietly worse. It now **re-measures the residual after rotating and
reverts if the result is worse**, so the bug cannot come back.

**3. The opening detector found zero openings on a plan full of doors.**
The obvious model — walk each wall centreline, look for gaps — fails on contact
with a real skeleton, because *the skeleton terminates at an opening*. There is
no poché in a doorway, so there is no centreline through it either. The correct
model is that an opening is not a hole *in* a wall run but **the space between
two collinear wall runs**. Rewritten that way it finds 97.5 % of openings, and it
produces better BIM: a wall with a door in it becomes *one* wall with a void,
which is what quantity takeoff and space boundaries require.

**4. A user's corrections evaporated on the next solve.**
`ReviewPatch` keys corrections by element ID, and IDs were random per run — so
renaming a room and hitting solve re-detected it under a new ID and silently
dropped the edit. IDs are now derived from **pixel-space** geometry, which is
produced by stages 1–6 and therefore independent of scale. Correcting the scale —
the most common correction — changes every millimetre coordinate while every ID
stays put, so the user's other corrections still apply.

**5. The benchmark moved under the measurement.**
Noise seeds in the plan generator came from Python's built-in `hash()`, which is
salted per process. Every `build-dataset` drew different speckle, and the harness
reported phantom regressions of up to 0.29 headline. Now SHA-256 derived; two
separate processes produce byte-identical images. That investigation also exposed
a real gap it had been masking — on a noisy photo the title block survives the
thickness filter and lands outside the building, so stage 8 now prunes walls
lying outside the footprint.

---

## The confirm gate

`ReviewPatch` is a small declarative set of corrections, stored beside the job and
re-applied to a freshly computed model on every solve. **The user edits a patch,
never the model.** Three consequences:

- **Re-runnable.** Improve the detector, re-run the job, corrections still apply.
- **Deterministic.** Patch application is a pure function of (model, patch).
- **A training signal.** Every patch is a labelled diff between what the machine
  said and what a human knows — a corpus for measuring whether a change reduces
  the corrections users have to make, which is the honest definition of "better".

The UI ranks what to look at rather than presenting a wall of geometry. "Here is
a model, please check it" gets ignored; "these six things are probably wrong, in
this order" gets fixed in ninety seconds. Confidence drives the colour, so a user
who fixes only the amber and red items has done the review.

---

## Real plans

The numbers above are the synthetic regression set. Three real drawings are also
committed under `services/cv/datasets/real/`, and
[`docs/REAL_PLANS.md`](docs/REAL_PLANS.md) records honestly where each one stands
— including what is still wrong. They cover three different drawing conventions:
filled poché, single-line walls, and a true vector CAD export.

The most valuable thing they exposed: **on a real plan, 66% of the ink that
survives the wall-thickness filter is lettering.** OCR now runs *before* wall
detection and its word boxes are used to erase text from the geometry, which is
what fixed room naming, room over-segmentation and a 40-second conversion in one
change.

## Where it breaks first

Asked directly: what would I expect to break?

1. **Single-line diagrams with no poché.** The entire method rests on walls being
   drawn thick. A plan drawn in single lines has no thickness to measure. Detected
   and reported as `thin_plan`, not silently mangled. *Fix:* let the user supply a
   wall thickness in the confirm gate and treat every line as a centreline.
2. **Low-DPI scans.** At ~3× downsampling, a 115 mm partition is 4 px and sits too
   close to the pen width; wall recall drops and OCR stops reading dimension
   strings, so scale falls back to the door-width prior (−12 % error in the eval).
   Honest degradation, but it is the weakest row in the table. *Fix:* super-resolve
   before thresholding, or detect the DPI and refuse below a floor.
3. **Perspective, not just rotation.** Deskew corrects a rotation angle. A plan
   photographed at an angle needs a homography, and estimating a wrong one destroys
   the geometry silently. Currently we correct what we can measure and flag the
   rest (`orthogonality < 0.55`). *Fix:* recover the four page corners and rectify.
4. **Curved and diagonal walls.** Everything from axis snapping to coordinate
   clustering assumes rectilinearity. Indian residential is overwhelmingly
   orthogonal, so this is the right trade today — but a curved balcony wall will
   come out as a polyline of short segments.
5. **Multi-unit sheets.** A brochure page with four flats side by side produces one
   footprint containing four dwellings. Nothing separates them yet.
6. **The room lexicon is finite.** Regional labels outside the dictionary fall back
   to the area heuristic. This is the failure the optional LLM labeller exists for.

---

## Where LLMs help, and where they do not

The brief's position is right, and this repo enforces it *architecturally* rather
than by good intentions.

**Geometry comes from geometry.** No coordinate in the output has ever passed
through a language model. The LLM path is handed **text and an area number**,
never an image, and its output is constrained to a key from a fixed lexicon —
anything off-menu is discarded. It is structurally incapable of moving a wall.

It runs **only** on rooms the deterministic path could not name, only when
explicitly enabled, at `temperature=0`, with responses cached by content hash. On
a clean plan it is never called at all, so **the default cost per conversion is
zero and the default pipeline is fully deterministic** — which is what the
"randomness only where you can bound it" non-negotiable requires.

Cost, when enabled: one Haiku-class call per conversion, batching every unnamed
room into a single request — roughly ₹0.02–0.05 per plan. Details in
[`docs/LLM_POLICY.md`](docs/LLM_POLICY.md).

---

## Production notes

- **Latency** — median 6.9 s per conversion. OCR is ~70 % of it (three Tesseract
  passes). Dropping to one pass roughly halves wall-clock and costs ~15 % of room
  naming accuracy; keeping three is the right trade while a human confirms anyway.
  Everything else is a few hundred milliseconds.
- **Cost** — CPU only, no GPU, no model weights to serve. On a 2 vCPU box that is
  ~₹0.10 of compute per conversion.
- **Determinism** — same input ⇒ same building. Enforced at three levels: frozen
  settings hashed into every job, content-derived element IDs, and IFC GlobalIds
  derived from a SHA-256 of element identity rather than `uuid4`, so two runs
  byte-compare equal apart from the timestamp. `test_conversion_is_deterministic`
  asserts it.
- **Failure handling** — nothing escapes the pipeline boundary. A failing stage is
  recorded and the run either degrades or stops *with a report*. The service always
  returns something that says what it could and could not do.
- **Crash-safe queue** — jobs live in SQLite; anything left mid-flight is re-queued
  on boot. Conversions are idempotent, so replaying a half-finished one is safe.
- **Scaling seams** — `JobStore` is the only thing that knows where bytes live
  (swap in S3 + Postgres); `JobRunner.submit` is the only thing that knows work is
  async (swap in Celery or SQS). Neither is a refactor.

Configuration is one frozen `PipelineSettings` object; every tunable lives there
with a justification, and its hash is stored on each job so you can answer "which
detector built this model?".

---

## Repository layout

```
services/cv/                    Python: vision, geometry, IFC, API, eval
  src/plan2ifc/
    domain.py                   The building model. Millimetres, y-up.
    sketch.py                   Pixel-space intermediate (why scale resolves late)
    config.py                   Every tunable, with reasons
    review.py                   ReviewPatch — the human-in-the-loop contract
    pipeline/s01..s10           One module per stage
    geometry/                   Pure 2D geometry, no I/O, unit-tested
    vision/ocr.py               Tesseract + dimension-string parsing
    semantics/                  Indian room lexicon + optional LLM labeller
    ifc/writer.py               IFC4 output
    render/debug.py             Per-stage debug images
    eval/                       Metrics, harness, synthetic plan generator
    api/                        FastAPI + SQLite job store + worker pool
  tests/                        31 tests: geometry, pipeline, HTTP round trip
apps/web/                       Next.js 15 / React 19 / TypeScript strict
  components/PlanCanvas.tsx     The confirm gate
  components/Viewer3D.tsx       three.js preview
```

## Commands

```bash
make install     # deps for both services
make dev-cv      # API on :8000
make dev-web     # UI on :3000
make test        # 31 tests
make lint        # ruff + tsc --noEmit
make dataset     # generate scored synthetic plans
make eval        # score against the committed baseline (fails CI on regression)
make convert PLAN=plan.jpg
```

## Stack

Matches what BuildFlow runs today: Next.js 15 / React 19 / TypeScript strict,
three.js viewer, Python service for IFC work with IfcOpenShell, OpenCV, Tesseract,
queue-based long-running jobs.

Two deliberate simplifications for a single-service deliverable, both behind the
seams described above: **SQLite instead of Postgres + Prisma**, and **a bounded
thread pool instead of Redis + a broker**. A conversion is 2–8 s of CPU-bound
OpenCV in one process; at founding-team queue depths a persisted SQLite queue
gives crash-safe resume without operating a broker. Both are one-class swaps.

## Further reading

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — stage-by-stage detail and data flow
- [`docs/LLM_POLICY.md`](docs/LLM_POLICY.md) — where LLMs are used, and the guardrails
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — what is measured and how
- [`services/cv/eval/baseline.json`](services/cv/eval/baseline.json) — the committed scores
