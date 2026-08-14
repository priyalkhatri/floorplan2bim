"""Pipeline orchestration.

The public entry point is :func:`convert`. It runs the ten stages, times each
one, writes debug renders and the IFC, and returns a
:class:`ConversionResult` that fully describes what happened - including the
stages that produced warnings.

Per plate, then across plates
-----------------------------
Stages 1-7 are a property of one sheet and run once per plate. Three things are
then decided **across** plates, and each of them is wrong if it is decided
per-plate:

* **The scale**, because storeys of one building are drawn at one scale. Taking
  the best of several independent reads is strictly better evidence than any one
  of them, and the disagreement between them is a free consistency check the
  single-plate pipeline could not perform (:func:`s07_calibrate.resolve_building_scale`).
* **The alignment**, because plates are drawn on sheets with different margins
  (:mod:`plan2ifc.pipeline.s07b_align`).
* **The coordinate frame**, because a per-plate origin normalises each floor
  against its own bounding box and slides floors that differ in outline
  (:func:`s08_assemble.plate_frames`).

With one plate all three collapse to what this module always did, which is why
every single-plate output is byte-identical across this change.

Two properties are enforced here rather than left to convention:

* **Nothing throws past this boundary.** A stage that fails is recorded as a
  failed stage and the pipeline either degrades or stops with a report. The
  brief's "a bad input should say 'I am not confident about this wall', not
  silently emit a broken building" is implemented as: we always return a report,
  and the report always says what we could and could not do.
* **Re-solving is cheap.** :func:`resolve` takes an existing sketch plus a review
  patch and re-runs only stages 7-10. That is what makes the confirm gate feel
  instant instead of re-running the vision stack on every keystroke.
"""

from __future__ import annotations

import statistics
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from plan2ifc.config import PipelineSettings
from plan2ifc.config import settings as default_settings
from plan2ifc.domain import BuildingModel, Point, Severity, Storey, storey_id_for
from plan2ifc.ifc.writer import write_ifc
from plan2ifc.pipeline import (
    s01_ingest,
    s01v_vector,
    s02_preprocess,
    s03_walls,
    s04_vectorise,
    s05_openings,
    s05b_layout,
    s05c_consensus,
    s06_rooms,
    s07_calibrate,
    s07b_align,
    s08_assemble,
    s08b_replicate,
    s10_validate,
)
from plan2ifc.render import debug as debug_render
from plan2ifc.review import ReviewPatch, apply_patch, summarise_for_review
from plan2ifc.semantics import lexicon
from plan2ifc.semantics.labeller import label_rooms
from plan2ifc.sketch import PlanSketch
from plan2ifc.vision.ocr import rescan_room_labels as run_ocr_room_labels
from plan2ifc.vision.ocr import run_ocr
from plan2ifc.vision.tags import extract_opening_tags, read_tag_glyphs
from plan2ifc.vision.tags import summarise as summarise_tags
from plan2ifc.vision.text import suppress_symbol_tags, suppress_text


@dataclass
class StageReport:
    name: str
    status: str  # "ok" | "warn" | "error" | "skipped"
    duration_ms: float
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 1),
            "notes": self.notes,
            "warnings": self.warnings,
            "error": self.error,
        }


@dataclass
class ConversionResult:
    ok: bool
    model: BuildingModel | None
    sketch: PlanSketch | None
    stages: list[StageReport]
    validation: s10_validate.ValidationReport | None
    ifc_path: Path | None
    debug_images: list[str]
    total_ms: float
    settings_fingerprint: str
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "error": self.error,
            "total_ms": round(self.total_ms, 1),
            "settings_fingerprint": self.settings_fingerprint,
            "stages": [s.to_dict() for s in self.stages],
            "validation": self.validation.to_dict() if self.validation else None,
            "ifc_file": self.ifc_path.name if self.ifc_path else None,
            "debug_images": self.debug_images,
            "model": self.model.model_dump(mode="json") if self.model else None,
            "review": summarise_for_review(self.model) if self.model else None,
        }


class _Timer:
    def __init__(self, name: str, stages: list[StageReport]) -> None:
        self.report = StageReport(name=name, status="ok", duration_ms=0.0)
        stages.append(self.report)
        self._start = 0.0

    def __enter__(self) -> StageReport:
        self._start = time.perf_counter()
        return self.report

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.report.duration_ms = (time.perf_counter() - self._start) * 1000.0
        if exc is not None:
            self.report.status = "error"
            self.report.error = f"{exc_type.__name__}: {exc}"
        elif self.report.warnings:
            self.report.status = "warn"
        return False


@dataclass
class _PlateRun:
    """Everything stages 2-7 learned about one plate.

    Held rather than folded into a model immediately because the scale, the
    alignment and the coordinate frame are not knowable until every plate has
    been read.
    """

    plate: s01_ingest.Plate
    sketch: PlanSketch
    base_bgr: object
    footprint: object
    calibration: s07_calibrate.CalibrationResult
    calibrate_report: StageReport
    representation: str
    level: int | None = None
    title: str | None = None
    spans: int = 1
    """Storeys this one plate stands for. >1 only when the sheet says so."""
    prep: s08_assemble.PlatePrep | None = None
    decisions: list = field(default_factory=list)
    external_flags: list[bool] = field(default_factory=list)


def convert(
    source: Path,
    output_dir: Path,
    cfg: PipelineSettings | None = None,
    patch: ReviewPatch | None = None,
    write_debug: bool = True,
    page: int | None = None,
) -> ConversionResult:
    """Run the full pipeline on one file.

    ``page`` forces a single plate out of a multi-page PDF - the escape hatch
    for a plan set whose pages are not floors.
    """
    cfg = cfg or default_settings
    patch = patch or ReviewPatch()
    output_dir.mkdir(parents=True, exist_ok=True)
    stages: list[StageReport] = []
    started = time.perf_counter()

    try:
        # -- 1. ingest ----------------------------------------------------- #
        with _Timer("ingest", stages) as report:
            ingested = s01_ingest.ingest(source, cfg, page=page)
            report.notes.extend(ingested.notes)
            report.notes.append(f"Source kind: {ingested.source_kind}")

        # -- 2-7. per plate -------------------------------------------------- #
        #
        # A plate that turns out not to be a floor plan is dropped here rather
        # than carried into stage 8. An elevation has as much line work as a plan
        # and passes the ink filter, but it is a *vertical* slice of the
        # building: assembled as a storey it drags the shared envelope, and with
        # it the alignment and the coordinate frame every other plate is placed
        # on. The sheet's own title block is what decides, and it is read in
        # stage 2b where the OCR already runs.
        read = [
            _read_plate(plate, ingested, patch, cfg, stages, len(ingested.plates))
            for plate in ingested.plates
        ]
        runs = [run for run in read if run is not None]
        if not runs:
            # Every sheet disowned itself. Refusing the file here would be worse
            # than reading the densest page: the titles may simply be misread.
            runs = [
                _read_plate(ingested.plates[0], ingested, patch, cfg, stages, 1, forced=True)
            ]
            stages[0].warnings.append(
                "no_plan_sheet: no page in this file calls itself a floor plan, so page "
                f"{ingested.plates[0].index + 1} was read anyway. Check that the model is "
                "a floor and not an elevation."
            )
        elif len(runs) < len(read):
            stages[0].notes.append(
                f"{len(read) - len(runs)} of {len(read)} pages were dropped after their "
                "title block was read; the remaining "
                f"{len(runs)} became storeys."
            )

        # Lowest floor first, from here on. Ordered before anything cross-plate
        # so that the ground plate is the alignment reference, the page the
        # review canvas draws, and storey zero - one plate, all three roles.
        runs, order_notes = _order_plates(runs)
        stages[0].notes.extend(order_notes)
        sketch = runs[0].sketch
        base_bgr = runs[0].base_bgr

        # -- 7a. one scale for the building ---------------------------------- #
        scale, scale_notes, scale_warnings = s07_calibrate.resolve_building_scale(
            [run.calibration for run in runs], [run.plate.name for run in runs], cfg
        )
        if len(runs) > 1:
            with _Timer("resolve_scale", stages) as report:
                report.notes.extend(scale_notes)
                report.warnings.extend(scale_warnings)

        # -- 7b. names, pruning, and the envelope each plate will align on ---- #
        with _Timer("label_rooms", stages) as report:
            for run in runs:
                report.notes.extend(_label_plate(run, scale, cfg, len(runs)))

        # -- 7c. put every plate in one pixel frame -------------------------- #
        offsets = [Point(x=0.0, y=0.0) for _ in runs]
        if len(runs) > 1:
            with _Timer("align_plates", stages) as report:
                envelopes = [
                    s07b_align.envelope_of(
                        run.sketch,
                        run.prep.kept_indices(len(run.sketch.walls)),
                        run.external_flags,
                        run.plate.name,
                    )
                    for run in runs
                ]
                alignments, align_notes = s07b_align.align(envelopes, scale.mm_per_px, cfg)
                offsets = [a.offset_px for a in alignments]
                report.notes.extend(align_notes)
                report.warnings.extend(
                    [n for a in alignments for n in a.notes if a.method != "envelope"]
                )

        # -- 8. assemble ---------------------------------------------------- #
        with _Timer("assemble", stages) as report:
            model = _assemble_plates(runs, offsets, scale, source.stem, patch, cfg, report)

            for stage_report in stages:
                for warning in stage_report.warnings:
                    code = warning.split(":", 1)[0] if ":" in warning else "stage_warning"
                    model.add_diagnostic(stage_report.name, code, warning, Severity.WARN)

        # -- 9. write IFC --------------------------------------------------- #
        ifc_path = output_dir / f"{_safe_stem(source.stem)}.ifc"
        with _Timer("write_ifc", stages) as report:
            write_result = write_ifc(model, ifc_path)
            report.notes.extend(write_result.notes)

        # -- 10. validate --------------------------------------------------- #
        with _Timer("validate", stages) as report:
            validation = s10_validate.validate(model, ifc_path, cfg)
            report.notes.append(
                f"{validation.status.upper()} - score {validation.score:.2f} "
                f"({validation.to_dict()['summary']})"
            )
            for check in validation.checks:
                if check.status == "fail":
                    report.warnings.append(f"{check.name}: {check.message}")

        # The page the model was built on, in the model's own (deskewed) frame.
        # Written unconditionally, not as a debug extra: the review UI needs it to
        # draw the overlay on, and it is the only form of the drawing a browser
        # can actually display when the upload was a PDF or a DXF. On a multi-plate
        # set this is the ground plate - the floor the user reviews and corrects.
        try:
            import cv2 as _cv2

            _cv2.imwrite(str(output_dir / "page.png"), base_bgr)
        except Exception:
            pass

        debug_images: list[str] = []
        if write_debug:
            with _Timer("debug_render", stages) as report:
                # The whole model over the ground plate, deliberately. Every
                # storey is drawn, so aligned floors superimpose exactly and a
                # stacking error shows up as doubled lines - which is the one
                # place in the debug set where a registration bug is visible.
                debug_images = debug_render.write_all(
                    output_dir / "debug", base_bgr, sketch, model
                )
                report.notes.append(f"Wrote {len(debug_images)} debug images")

        return ConversionResult(
            ok=True,
            model=model,
            sketch=sketch,
            stages=stages,
            validation=validation,
            ifc_path=ifc_path,
            debug_images=debug_images,
            total_ms=(time.perf_counter() - started) * 1000.0,
            settings_fingerprint=cfg.fingerprint(),
        )

    except Exception as exc:
        if stages and stages[-1].status != "error":
            stages[-1].status = "error"
            stages[-1].error = f"{exc.__class__.__name__}: {exc}"
        return ConversionResult(
            ok=False,
            model=None,
            sketch=None,
            stages=stages,
            validation=None,
            ifc_path=None,
            debug_images=[],
            total_ms=(time.perf_counter() - started) * 1000.0,
            settings_fingerprint=cfg.fingerprint(),
            error=f"{exc.__class__.__name__}: {exc}\n{traceback.format_exc(limit=4)}",
        )


# --------------------------------------------------------------------------- #
# Per plate: stages 2 - 7
# --------------------------------------------------------------------------- #
def _read_plate(
    plate: s01_ingest.Plate,
    ingested: s01_ingest.IngestResult,
    patch: ReviewPatch,
    cfg: PipelineSettings,
    stages: list[StageReport],
    plate_count: int,
    forced: bool = False,
) -> _PlateRun | None:
    """Stages 2-7 on one sheet. Nothing here knows about the other plates.

    Returns ``None`` when the sheet's own title block says it is not a floor
    plan, or when it was only kept on suspicion (:attr:`Plate.provisional`) and
    its title never confirmed it. That decision is made as soon as the text has
    been read, so a schedule sheet costs a preprocess and an OCR rather than the
    whole vision stack. ``forced`` overrides it, for the case where dropping
    every plate would leave nothing to build.
    """

    def name(stage: str) -> str:
        # Stage names are unchanged when there is one plate, which keeps every
        # report, every log and every test that reads them exactly as it was.
        return stage if plate_count == 1 else f"{stage} ({plate.name})"

    # -- 2. preprocess -------------------------------------------------- #
    with _Timer(name("preprocess"), stages) as report:
        prepared = s02_preprocess.preprocess(
            plate.gray, cfg, allow_deskew=plate.vector is None
        )
        report.notes.extend(prepared.notes)
        report.warnings.extend(prepared.warnings)

    base_bgr = _rotated_base(plate.image_bgr, prepared)
    sketch = PlanSketch(
        width=prepared.ink_mask.shape[1],
        height=prepared.ink_mask.shape[0],
        ink_mask=prepared.ink_mask,
        px_per_pt=plate.vector.px_per_pt if plate.vector is not None else None,
    )

    # -- 2b. read the text, then take it out of the geometry ------------ #
    #
    # OCR runs *before* wall detection, not after. On a real plan, lettering
    # is the largest single source of phantom walls and room
    # over-segmentation - so the most valuable thing OCR tells us is not what
    # the rooms are called, it is which ink is not a building.
    with _Timer(name("read_text"), stages) as report:
        ocr = run_ocr(
            prepared.ocr_gray if prepared.ocr_gray is not None else prepared.gray, cfg
        )
        sketch.tokens = ocr.tokens
        sketch.dimensions = ocr.dimensions
        report.notes.append(ocr.note)
        if not ocr.available:
            report.warnings.append(
                "OCR unavailable - lettering cannot be removed from the geometry, "
                "and rooms will be named by area heuristic only"
            )

        # Second look at the small isolated glyphs. A lone "V" beside a
        # toilet is ~24 px tall on this page and the page-level pass cannot
        # resolve it at any zoom we can afford across the whole sheet; the
        # ventilators were missing from every model for exactly this reason.
        # Rescanning only the candidate boxes finds them at confidence 90.
        page_tags = extract_opening_tags(ocr.tokens, cfg.opening_tag_min_confidence)
        glyph_tags = read_tag_glyphs(
            prepared.ocr_gray if prepared.ocr_gray is not None else prepared.gray,
            page_tags,
            cfg.opening_tag_min_confidence,
        )
        if glyph_tags:
            # Fold them into the token stream so they are erased from the
            # geometry as well as read: a tag left in the ink is four tiny
            # walls, which is the other half of the same problem.
            sketch.tokens = [*ocr.tokens, *(t.token for t in glyph_tags)]
            report.notes.append(
                f"Zoomed glyph rescan recovered {len(glyph_tags)} opening tags the "
                f"page-level OCR missed: "
                + ", ".join(sorted({t.code for t in glyph_tags}))
            )
        report.notes.append(summarise_tags([*page_tags, *glyph_tags]))

        # What the sheet calls itself. Read here rather than in stage 1 because
        # the OCR that finds it has already run - a second pass over the page
        # just to read a title block would double the most expensive stage in
        # the pipeline to learn one word.
        sheet = s01_ingest.read_sheet(s01_ingest.reading_order(ocr.tokens))
        if sheet.is_plan:
            plate.level, plate.label, plate.spans = sheet.level, sheet.name, sheet.spans
            report.notes.append(
                f"This sheet calls itself the {plate.label}"
                + (
                    f", which is one drawing standing for {sheet.spans} storeys"
                    if sheet.spans > 1
                    else "" if plate.level is not None else
                    ", which names no particular floor - a typical-floor plate "
                    "describes every storey above the ground and says how many "
                    "only in the confirm gate"
                )
            )

        # Whether it is a floor at all. Only ever acted on when there is another
        # plate to fall back to: on single-plate input the user handed us one
        # drawing and meant it, and a misread title is not grounds for refusing
        # the whole file.
        reject: str | None = None
        if not forced and plate_count > 1:
            if sheet.is_not_plan:
                reject = (
                    f"{plate.name} is {sheet.matched}, not a floor plan, so it is not a "
                    "storey. Assembled as one it would have pulled the building's "
                    "envelope - and every other plate's placement with it."
                )
            elif plate.provisional and not sheet.is_plan:
                reject = (
                    f"{plate.name} carries too little line work to be a plan and its "
                    "title block does not claim otherwise, so it was dropped."
                )
        if reject is not None:
            report.notes.append(reject)
            return None

        suppression = suppress_text(prepared.ink_mask, sketch.tokens, cfg)
        geometry_ink = suppress_symbol_tags(suppression.ink, sketch.tokens, cfg)
        sketch.ink_mask = geometry_ink
        sketch.text_mask = suppression.text_mask
        report.notes.extend(suppression.notes)

    # -- 3v. the CAD path, when there is one ---------------------------- #
    #
    # Stages 3, 4 and 5 exist to recover from pixels what a CAD plot states
    # outright. Where the file states it, they are skipped entirely rather than
    # run and overridden: running them would spend the time, and then the only
    # question left would be which answer to believe, which is not a question -
    # a measurement of a rendering is never better than the thing rendered.
    #
    # The raster is *not* skipped. It is what the OCR reads, what the review
    # overlay draws on, and what the debug renders show, and all three want it at
    # the resolution stage 1 chose for them.
    prior_candidates = list(ingested.scale_candidates)
    vector_result = None
    if plate.vector is not None:
        with _Timer(name("read_vectors"), stages) as report:
            vector_result = s01v_vector.build_sketch(plate.vector, cfg)
            if vector_result is None:
                report.warnings.append(
                    "vector_ingest_declined: this page's paths do not pair into a wall "
                    "schedule, so nothing here can be trusted as a floor plan. Falling "
                    "back to detecting walls in the rendering, which is what would have "
                    "happened had the file been a scan."
                )
            else:
                report.notes.extend(vector_result.notes)
                report.warnings.extend(vector_result.warnings)

    if vector_result is not None:
        sketch.representation = "vector"
        sketch.walls = vector_result.walls
        sketch.openings = vector_result.openings
        sketch.wall_mask = vector_result.wall_mask
        sketch.closed_wall_mask = vector_result.closed_wall_mask
        sketch.distance_map = vector_result.distance_map
        # A stand-in for what stage 3 would have returned, so that stage 6 and
        # everything after it keeps exactly one call signature to satisfy. The
        # alternative - branching every later call site on where the walls came
        # from - is how a second pipeline starts.
        thicknesses = [w.thickness_px for w in vector_result.walls]
        wall_result = s03_walls.WallMaskResult(
            wall_mask=vector_result.wall_mask,
            distance_map=vector_result.distance_map,
            radius_px=(max(thicknesses) / 2.0) if thicknesses else 0.0,
            modal_thickness_px=(
                float(statistics.median(thicknesses)) if thicknesses else 0.0
            ),
            coverage=float((vector_result.wall_mask > 0).mean()),
            representation="vector",
            stairs=vector_result.stairs,
        )
        # Per plate, not appended to the ingest result: on a plan set every
        # sheet reads its own schedule, and folding one sheet's prior into the
        # shared list would let it vote on the others.
        prior_candidates.extend(vector_result.scale_candidates)
    else:
        # -- 3. walls --------------------------------------------------- #
        with _Timer(name("detect_walls"), stages) as report:
            wall_result = s03_walls.detect_walls(geometry_ink, cfg)
            sketch.wall_mask = wall_result.wall_mask
            sketch.distance_map = wall_result.distance_map
            report.notes.extend(wall_result.notes)
            report.warnings.extend(wall_result.warnings)

        # -- 4. vectorise + topology ---------------------------------------- #
        with _Timer(name("vectorise"), stages) as report:
            sketch.walls, notes = s04_vectorise.vectorise(
                wall_result.wall_mask, wall_result.distance_map, cfg
            )
            report.notes.extend(notes)
            histogram = s04_vectorise.wall_angle_histogram(sketch.walls)
            report.notes.append(
                f"{histogram['orthogonal_fraction']:.0%} of wall length is orthogonal"
            )
            if not sketch.walls:
                report.warnings.append("No wall centrelines survived vectorisation")

        # -- 5. openings ---------------------------------------------------- #
        with _Timer(name("openings"), stages) as report:
            # This stage returns an updated wall list: segments either side of a
            # doorway are joined into one wall hosting the opening.
            sketch.walls, sketch.openings, notes = s05_openings.detect_openings(
                sketch.walls, wall_result.wall_mask, geometry_ink, None, cfg,
                representation=wall_result.representation,
                # The drawing's own D / D2 / MD / W / W3 / V labels. These are
                # the authority on what each opening *is*; the ink is only
                # consulted where no label is near enough to claim a gap.
                tokens=sketch.tokens,
            )
            report.notes.extend(notes)

            # Close what the opening detector left open, geometrically.
            # Runs *after* bridging so a real doorway - now an opening, not a
            # free end - can never be sealed shut by it.
            provisional = s05_openings.bridge_openings(
                wall_result.wall_mask, sketch.walls, sketch.openings
            )
            # Now that the footprint is sealed we know which side of a wall is
            # outdoors, which lets Raster-to-Vector's fallback settle the
            # openings no tag claimed. It runs only on low-confidence ink
            # guesses, so a confident swing arc onto a balcony survives.
            report.notes.extend(
                s05_openings.refine_openings_with_outside(
                    sketch.openings,
                    sketch.walls,
                    s06_rooms.outside_region(provisional),
                    cfg,
                )
            )
            sketch.walls, _extended, close_notes = s04_vectorise.close_free_ends(
                sketch.walls,
                cfg,
                max_extend_px=cfg.max_free_end_extend_fraction
                * (sketch.width**2 + sketch.height**2) ** 0.5,
                outside_mask=s06_rooms.outside_region(provisional),
            )
            report.notes.extend(close_notes)

            # Junction closure deliberately does not run here. It would attach
            # the dangling end of every door swing arc, which is exactly the
            # signal stage 8 uses to tell a symbol from a real wall. Closure is
            # the last geometric act, in stage 8, over the final wall set.

            sketch.closed_wall_mask = s05_openings.bridge_openings(
                wall_result.wall_mask, sketch.walls, sketch.openings
            )
            # Paint the extensions into the room-bounding mask too: rooms are cut
            # from the mask, not from the wall list, so an extension that exists
            # only in the geometry would not actually stop the flood.
            sketch.closed_wall_mask = s05_openings.paint_walls(
                sketch.closed_wall_mask, sketch.walls, only_noted="free end extended to meet a wall"
            )


    # -- 6. rooms ------------------------------------------------------- #
    with _Timer(name("rooms"), stages) as report:
        # Seal the footprint by a little more than the widest opening we
        # actually found, so any window the detector missed cannot leak the
        # outside world into the plan.
        # The seal is used *only* to decide inside-from-outside, never to cut
        # room boundaries, so it can be generous: it has to close the widest
        # external window or the page floods into the plan. Median rather
        # than max so one over-wide false opening cannot blow it up, and
        # clamped to a page fraction so it stays sane when no openings were
        # found at all.
        # Only *measured* openings inform the seal. An opening inserted from
        # a tag carries a conventional width, not an observed one, and
        # feeding those back in skews the statistic that decides how far to
        # seal: four inserted 900 mm doors pulled the median down far enough
        # that the 2.8 m hall window stopped being sealed, the page flooded
        # in through it, and the hall merged with the entrance at 42 m2.
        widths = sorted(
            o.width_px for o in sketch.openings
            if not o.evidence.get("inserted_from_tag")
        )
        median_opening = widths[len(widths) // 2] if widths else 0.0
        diagonal = (sketch.width**2 + sketch.height**2) ** 0.5
        seal_px = min(max(median_opening * 1.4, 0.03 * diagonal), 0.06 * diagonal)
        # NOTE: filtering the envelope by wall thickness was tried here, to
        # keep an external staircase out of the footprint. It does exclude
        # the stair - and it also loses the hall, because the real leak is a
        # missing opening in the bottom external wall, not the stair itself.
        # See docs/REAL_PLANS.md; the fix belongs in opening recall.
        room_mask, stair_block_note = s06_rooms.block_stairs(
            sketch.closed_wall_mask, wall_result.stairs
        )
        if stair_block_note:
            report.notes.append(stair_block_note)
        sketch.rooms, footprint, notes = s06_rooms.extract_rooms(
            room_mask, cfg, seal_px=seal_px,
            distance_map=wall_result.distance_map,
        )
        report.notes.extend(notes)
        report.notes.extend(s06_rooms.assign_text_to_rooms(sketch))

        # Circulation space is not a room. This runs *after* text
        # assignment, not before, because the test exempts any region the
        # drawing named - and it only knows which those are once the tokens
        # have been assigned. It only filters the room list, so it cannot
        # perturb the mask the rooms were cut from.
        sketch.rooms, passage_note = s06_rooms.reject_open_passages(
            sketch.rooms, wall_result.wall_mask, sketch.closed_wall_mask, cfg
        )
        if passage_note:
            report.notes.append(passage_note)

        # A stair well is not a room. The flights were recognised in stage 3,
        # from the one place the pattern is still legible; what is left here is
        # that the pocket they sit in still floods as free space. Dropping those
        # regions has to happen before the walls are pruned, because a wall
        # earns its place by bounding a room and a false room keeps false walls.
        stair_note = s06_rooms.reject_stair_wells(sketch, wall_result.stairs)
        if stair_note:
            report.notes.append(stair_note)

        # Inserting the openings the drawing named but we could not measure
        # happens in :func:`_label_plate`, once the building's scale is
        # resolved. It has to be after the rooms are cut - an unmeasured
        # opening must not perturb the mask they are flooded from - and it is
        # much better off after the scale as well: a conventional width is a
        # width in millimetres, and inserting at "the median of what we
        # measured" while a stair's treads were still in that median put every
        # inserted door in at 465 mm.

    # -- 7. calibrate --------------------------------------------------- #
    #
    # An estimate, not a decision. Filtering rooms by area and naming them both
    # need the scale the building will actually be built at, and on a plan set
    # that is the best of every plate's reading rather than this one's - so both
    # move to _label_plate, which runs after the scale is resolved.
    with _Timer(name("calibrate"), stages) as report:
        calibration = s07_calibrate.calibrate(
            sketch, prior_candidates, patch.scale_mm_per_px, cfg
        )
        report.notes.extend(calibration.notes)
        report.warnings.extend(calibration.warnings)

    return _PlateRun(
        plate=plate,
        sketch=sketch,
        base_bgr=base_bgr,
        footprint=footprint,
        calibration=calibration,
        calibrate_report=report,
        representation=wall_result.representation,
        level=plate.level,
        title=plate.label,
        spans=plate.spans,
    )


def _label_plate(
    run: _PlateRun, scale, cfg: PipelineSettings, plate_count: int
) -> list[str]:
    """Filter rooms, name them, and prune - all at the building's own scale."""
    prefix = "" if plate_count == 1 else f"{run.plate.name}: "
    notes: list[str] = []

    # -- 5b. openings, once the scale is known ------------------------------ #
    #
    # Three things happen here rather than in stage 5, and all three for the
    # same reason: they are metric. A 400 mm hole in a bathroom wall is a
    # ventilator and a 1.2 m one is a window; a conventional door is 900 mm;
    # a stair tread is narrower than any door. None of that can be said before
    # stage 7 resolves the scale, and saying it in pixels instead is how a
    # stair's treads ended up setting the width of every door on the sheet.
    #
    # Order matters within the three. The treads have to go before the widths
    # are learned from what was measured, and the layout rules run last, when
    # every other source of truth - tag, ink, insertion - has spoken.
    outside = (
        s06_rooms.outside_region(run.sketch.closed_wall_mask)
        if run.sketch.closed_wall_mask is not None
        else None
    )
    layout_notes = s05b_layout.drop_spurious_openings(run.sketch, scale.mm_per_px, cfg)
    layout_notes.extend(
        s05_openings.insert_openings_from_tags(
            run.sketch.openings, run.sketch.walls, run.sketch.tokens,
            scale.mm_per_px, cfg, outside_mask=outside,
            # The rooms the drawing names, so a door tag can be hosted on the
            # wall between the two rooms it joins rather than on whichever
            # segment happens to be nearest to the lettering.
            anchors=[
                (anchor.key, anchor.centre)
                for anchor in s05b_layout.room_anchors(run.sketch.tokens, cfg)
            ],
        )
    )
    # Stage 5c straddles the layout rules, and the two halves are on opposite
    # sides of them for a reason.
    #
    # The first half is about *geometry and evidence*: which openings exist,
    # how wide they are, and which printed codes can be believed. All of that is
    # input to the rules - a rule cannot type an opening nobody detected, and it
    # defers to a tag, so a tag misread onto the wrong gap silences the one rule
    # that would have got that gap right. Running consensus first means the
    # rules see every unit's full set of openings, at consistent widths, with
    # the contradictory tags already withdrawn.
    #
    # The second half runs after, and is about *conclusions*. The rules reach
    # their answer from the room names, which is the right way to reach it; what
    # they cannot see is that they answered differently in unit 3 than in unit
    # 4, because nothing tells them the two are the same room.
    layout_notes.extend(
        s05c_consensus.apply_unit_consensus(run.sketch, outside, scale.mm_per_px, cfg)
    )
    layout_notes.extend(
        s05b_layout.apply_layout_rules(run.sketch, outside, scale.mm_per_px, cfg)
    )
    layout_notes.extend(
        s05c_consensus.harmonise_opening_kinds(
            run.sketch, outside, scale.mm_per_px, cfg
        )
    )
    layout_notes.extend(s05c_consensus.harmonise_opening_widths(run.sketch, cfg))

    # After the kinds have settled, because whether a run can be a parapet
    # depends on what it ends up carrying: a window on it stands above one.
    layout_notes.extend(
        s05b_layout.mark_parapets(run.sketch, outside, scale.mm_per_px, cfg)
    )

    # Last, because every step above may lengthen a wall to host an opening it
    # asserted, and two neighbours on one run can each grow into the other.
    layout_notes.extend(s05_openings.merge_overlapping_walls(run.sketch))
    notes.extend(f"{prefix}{note}" for note in layout_notes)

    # Cutting a region at a staircase waits for the scale, unlike dropping the
    # stair well itself. Both halves have to be big enough to be spaces before
    # the cut is worth making, and "big enough" is a figure in millimetres -
    # the same reason the area filter below runs here and not in stage 6.
    stair_split = s06_rooms.split_regions_at_stairs(run.sketch, scale.mm_per_px)
    if stair_split:
        notes.append(f"{prefix}{stair_split}")

    run.sketch.rooms, filter_notes = s06_rooms.filter_rooms_by_area(
        run.sketch.rooms, scale.mm_per_px, cfg
    )
    notes.extend(f"{prefix}{note}" for note in filter_notes)

    # Room repair before naming, not after. It restores regions the flood fill
    # lost and rebuilds ones it leaked, and both have to exist as regions before
    # the labeller can put a name on them - a room added afterwards is a room
    # with no name, which the assembler drops. It reads the printed room words
    # directly for its own purposes, so it does not need the names it precedes.
    notes.extend(
        f"{prefix}{note}"
        for note in s05c_consensus.reconcile_unit_rooms(run.sketch, scale.mm_per_px, cfg)
    )

    # Last chance to read a room's name, on the rooms that still have none.
    #
    # Cheap because it is targeted: the page-level passes have already named
    # everything they can, so what is left is a handful of boxes, and each one
    # is cropped and blown up rather than the page. It is also the only step
    # that can read lettering set vertically at small size - a rotated page pass
    # fixes the orientation and not the resolution.
    nameless = [
        index
        for index, room in enumerate(run.sketch.rooms)
        if not any(
            t.text.strip().lower().strip(".,:;()[]") in lexicon.ALIAS_INDEX
            for t in room.tokens
        )
    ]
    if nameless and run.plate.gray is not None:
        found = run_ocr_room_labels(
            run.plate.gray,
            [run.sketch.rooms[i].bbox() for i in nameless],
            cfg,
        )
        recovered = 0
        for index, token in zip(nameless, found):
            if token is None:
                continue
            run.sketch.rooms[index].tokens.append(token)
            recovered += 1
        if recovered:
            notes.append(
                f"{prefix}Read {recovered} room name(s) by cropping and "
                "enlarging the rooms that had none - lettering set vertically "
                "in a narrow room is legible zoomed and invisible at page scale"
            )

    areas = [
        room.area_px2 * (scale.mm_per_px ** 2) / 1_000_000.0 for room in run.sketch.rooms
    ]
    run.decisions, label_notes = label_rooms(run.sketch.rooms, areas, cfg)
    for room, decision in zip(run.sketch.rooms, run.decisions):
        room.name = decision.name
    notes.extend(f"{prefix}{note}" for note in label_notes)

    # Pruning has to happen before the coordinate frame can be computed, because
    # the frame is derived only from geometry that survives it.
    run.prep = s08_assemble.prepare(run.sketch, run.footprint, cfg)
    run.external_flags = s08_assemble.classify_external(
        run.sketch, run.footprint, scale.mm_per_px, cfg
    )
    return notes


# --------------------------------------------------------------------------- #
# Across plates: storeys, frame, assembly
# --------------------------------------------------------------------------- #
def _order_plates(runs: list[_PlateRun]) -> tuple[list[_PlateRun], list[str]]:
    """Lowest floor first, by the drawing's own words where it has them.

    Titles win over page order - the same tag-authority principle the opening
    stage runs on. The hard case is *partial* evidence, and the rule that used
    to apply here - all titles or none - threw away good evidence to avoid a bad
    outcome: a set whose ground floor sheet is untitled and whose upper floors
    are titled "THIRD", "SECOND", "FIRST" was left in page order, so the
    building came back with its floors upside down and its storey names right.

    What is dangerous is not partial evidence, it is *unanchored* evidence: an
    untitled sheet has no level of its own, so it can only be ordered by
    something else. Page order is that something else, and it is reliable
    locally even when it is wrong globally - a sheet sits next to the sheet it
    was drawn with. So an untitled plate stays attached to the titled plate
    immediately before it, and the titled plates carry their groups into level
    order. Untitled sheets that come before every titled one sort below them
    all, which is the same reading: a set that opens with an untitled sheet and
    then says FIRST, SECOND opens with the ground floor. Two plates claiming the
    same level is the one case with no defensible answer; that keeps page order
    and says so.
    """
    notes: list[str] = []
    if len(runs) <= 1:
        return runs, notes

    named = [run for run in runs if run.title]
    levelled = [run for run in runs if run.level is not None]
    if not levelled:
        return runs, notes

    levels = [run.level for run in levelled]
    if len(set(levels)) != len(levels):
        notes.append(
            "Two sheets claim the same floor, so page order was kept rather than "
            "guessing which is which: "
            + ", ".join(f"{r.title} (page {r.plate.index + 1})" for r in levelled)
            + ". Check the storey names before trusting the levels."
        )
        return runs, notes

    # Group each untitled plate with the levelled plate it follows.
    groups: list[tuple[int, int, list[_PlateRun]]] = []
    for position, run in enumerate(runs):
        if run.level is not None or not groups:
            groups.append(
                (run.level if run.level is not None else min(levels) - 1, position, [run])
            )
        else:
            groups[-1][2].append(run)

    ordered = [run for _, _, group in sorted(groups, key=lambda g: (g[0], g[1]))
               for run in group]
    if [r.plate.index for r in ordered] == [r.plate.index for r in runs]:
        notes.append(
            "Sheet titles confirm the page order: "
            + " -> ".join(r.title or f"page {r.plate.index + 1}" for r in ordered)
        )
    else:
        notes.append(
            "Storey order taken from the sheets' own titles rather than page order: "
            + " -> ".join(
                f"{r.title or 'untitled'} (page {r.plate.index + 1})" for r in ordered
            )
        )
    if len(named) < len(runs):
        notes.append(
            f"{len(runs) - len(named)} of {len(runs)} sheets carry no readable storey "
            "title. Each was kept with the titled sheet it follows in the file rather "
            "than being sorted on evidence it does not have - check those storeys' "
            "names and levels before trusting them."
        )
    return ordered, notes


def _floor_numbers(runs: list[_PlateRun]) -> list[int]:
    """Where each plate sits in the stack, ground = 0.

    Position in the list is *not* the answer once the sheets name themselves. A
    set of GROUND / 1ST TO 4TH / TERRACE is three plates and six floors, and
    numbering it 0, 1, 2 puts the terrace at the second floor's elevation and
    the whole building four storeys short of what it says it is. The levels
    parsed from the titles are used where they exist, spans are counted, and
    anything the sheets did not say falls back to "one above the last".

    Returns consecutive numbers when nothing was parsed, which is what the code
    did before titles existed - so every single-plate and every fully-untitled
    input is unchanged.
    """
    numbers: list[int] = []
    cursor: int | None = None
    for run in runs:
        level = run.level
        if level is None or level == s01_ingest.TERRACE_LEVEL:
            # A terrace is above everything, which in a stack means "next".
            number = 0 if cursor is None else cursor + 1
        elif level == s01_ingest.BASEMENT_LEVEL:
            number = -1
        else:
            number = level
        if cursor is not None and number <= cursor:
            # The titles contradict the order they arrived in. Ordering already
            # had its say; do not let a level read here overrule it into a
            # building whose floors sit on top of each other.
            number = cursor + 1
        numbers.append(number)
        cursor = number + max(1, run.spans) - 1
    return numbers


def _storeys_for(
    runs: list[_PlateRun], patch: ReviewPatch, cfg: PipelineSettings
) -> list[Storey]:
    """One drawn storey per plate, lowest first, at the level the sheet claims."""
    floor_to_floor = (
        patch.floor_to_floor_height_mm or patch.storey_height_mm or cfg.storey_height_mm
    )
    height = patch.storey_height_mm or cfg.storey_height_mm
    numbers = _floor_numbers(runs)
    storeys: list[Storey] = []
    for index, (run, number) in enumerate(zip(runs, numbers)):
        name = run.title or s08b_replicate.storey_name(index)
        notes = [] if len(runs) == 1 else [
            f"read from page {run.plate.index + 1} of the plan set"
        ]
        if run.spans > 1:
            # This storey is the lowest floor of the range, not the range. Left
            # named "1st to 4th Floor" it would sit in the file beside a Second,
            # Third and Fourth Floor that are copies of it, and a schedule would
            # have to guess which floor it meant.
            name = s08b_replicate.storey_name(number)
            notes.append(
                f'drawn on a sheet titled "{run.title}" - one drawing standing for '
                f"{run.spans} floors, of which this is the only one that is evidence"
            )
        storeys.append(
            Storey(
                id=storey_id_for(index, name),
                name=name,
                elevation_mm=cfg.plinth_height_mm + number * floor_to_floor,
                height_mm=height,
                source="plate",
                source_page=run.plate.index,
                notes=notes,
            )
        )
    return storeys


def _assemble_plates(
    runs: list[_PlateRun],
    offsets: list[Point],
    scale,
    source_stem: str,
    patch: ReviewPatch,
    cfg: PipelineSettings,
    report: StageReport,
) -> BuildingModel:
    """Every plate into one model, on one coordinate frame."""
    preps = [run.prep for run in runs]
    frames = s08_assemble.plate_frames(
        scale.mm_per_px, preps, offsets, [run.sketch.height for run in runs]
    )
    storeys = _storeys_for(runs, patch, cfg)

    model: BuildingModel | None = None
    for run, frame, storey in zip(runs, frames, storeys):
        model, notes = s08_assemble.assemble(
            run.sketch, scale, run.decisions, run.footprint, source_stem, cfg,
            representation=run.representation,
            prep=run.prep,
            transform=frame,
            storey=storey,
            model=model,
        )
        prefix = "" if len(runs) == 1 else f"{run.plate.name} -> {storey.name}: "
        report.notes.extend(f"{prefix}{note}" for note in notes)

    assert model is not None  # runs is never empty: ingest raises before that
    # Cross-plate reconciliation before the diagnostics that read the numbers it
    # corrects: a printed dimension discarded as a misread must not then be
    # reported as an area mismatch.
    report.notes.extend(s08_assemble.reconcile_printed_areas(model, cfg))
    s08_assemble.add_scale_diagnostics(model)

    if len(runs) > 1:
        report.notes.append(
            f"{len(runs)} plates read as {len(runs)} drawn storeys, "
            f"{storeys[0].elevation_mm:.0f} to {storeys[-1].elevation_mm:.0f} mm. "
            + (
                "One of them is titled for floors it is drawn once for, so the storeys "
                "between are copies of it - the rest were drawn."
                if any(run.spans > 1 for run in runs)
                else "Every storey here was drawn - none is a copy."
            )
        )

    numbers = _floor_numbers(runs)
    if numbers[0] > 0:
        # The lowest sheet in the file names itself a first floor or higher, so
        # the storeys below it were never supplied. Better said out loud than
        # silently renumbered to grade, which would put a first-floor plan on
        # the plinth and call it the ground floor.
        model.add_diagnostic(
            stage="assemble",
            code="lower_storeys_missing",
            severity=Severity.WARN,
            message=(
                f"The lowest sheet in this file calls itself the {storeys[0].name}, so "
                f"{numbers[0]} floor(s) below it were never drawn and are not in the "
                "model. The building starts at "
                f"{storeys[0].elevation_mm:.0f} mm."
            ),
            element_ids=[storeys[0].id],
        )

    model = apply_patch(model, patch)

    floor_to_floor = (
        patch.floor_to_floor_height_mm or patch.storey_height_mm or cfg.storey_height_mm
    )

    # A sheet titled "1ST TO 4TH FLOOR PLAN" is one drawing of four floors, and
    # that is the drawing's own sentence rather than an inference from its
    # geometry - so it is allowed to set a storey count where a staircase is
    # not. It runs before the user's count so that an explicit --storeys still
    # wins on a single plate.
    model, span_notes = s08b_replicate.expand_typical(
        model,
        {
            storey.id: (run.spans, number)
            for run, storey, number in zip(runs, storeys, numbers)
        },
        floor_to_floor_mm=floor_to_floor,
        cfg=cfg,
    )
    report.notes.extend(span_notes)

    # Replication runs *after* the patch, so the plate that gets copied
    # upwards is the one the user corrected, not the one we guessed. It
    # declines outright when several plates were read: each floor already has
    # its own evidence, and copying over that would overwrite observation with
    # assumption.
    model, replica_notes = s08b_replicate.replicate(
        model,
        storey_count=patch.storeys,
        floor_to_floor_mm=floor_to_floor,
        cfg=cfg,
        base_level=numbers[0],
    )
    report.notes.extend(replica_notes)
    return model


def _rotated_base(image_bgr, prepared: s02_preprocess.PreprocessResult):
    """Match the colour image to the (possibly deskewed) mask, for overlays."""
    import cv2

    if image_bgr.shape[:2] == prepared.ink_mask.shape[:2]:
        return image_bgr
    if abs(prepared.rotation_deg) > 0.15:
        rotated = s02_preprocess._rotate(
            image_bgr, prepared.rotation_deg, border=255, interpolation=cv2.INTER_LINEAR
        )
        if rotated.shape[:2] == prepared.ink_mask.shape[:2]:
            return rotated
    return cv2.resize(
        image_bgr, (prepared.ink_mask.shape[1], prepared.ink_mask.shape[0]),
        interpolation=cv2.INTER_AREA,
    )


def _safe_stem(stem: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
    return cleaned[:60] or "model"
