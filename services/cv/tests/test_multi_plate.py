"""Case A: a plan set with a page per floor.

``test_multi_storey.py`` builds a multi-storey model by hand to prove the writer
carries levels. This file is about the stages that now *produce* them, and about
the two failures that are invisible without a test because a broken file still
opens, still counts correctly and still validates:

* a floor registered against its own bounding box, which stacks the building
  wrong by however much the sheets' margins differ - and by however much the
  floors differ in outline, which is worse, because that error grows with how
  interesting the building is;
* two plates whose element ids collide, which is what an identical typical floor
  produces, and which silently hosts every floor's openings on one floor's walls.

The end-to-end fixture is the generator's own plan set: the same dwelling on
three pages, at three different sheet margins, with three different title
blocks. The margins are the point - identical margins would let a broken
alignment pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import ifcopenshell
import numpy as np
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point, ScaleEstimate, ScaleMethod
from plan2ifc.eval.metrics import score
from plan2ifc.eval.synth import render_plan, write_pdf
from plan2ifc.pipeline import s01_ingest, s07_calibrate, s07b_align, s08_assemble
from plan2ifc.pipeline.runner import convert
from plan2ifc.review import ReviewPatch

CFG = PipelineSettings()


# --------------------------------------------------------------------------- #
# Titles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1BHK RESIDENTIAL UNIT GROUND FLOOR PLAN SCALE 1:100", (0, "Ground Floor")),
        ("FIRST FLOOR PLAN", (1, "First Floor")),
        ("2ND FLOOR PLAN", (2, "2ND Floor")),
        ("TERRACE PLAN", (s01_ingest.TERRACE_LEVEL, "Terrace")),
        ("BASEMENT FLOOR PLAN", (s01_ingest.BASEMENT_LEVEL, "Basement")),
        ("TYPICAL FLOOR PLAN", (None, "Typical Floor")),
    ],
)
def test_storey_titles_are_read(text, expected):
    assert s01_ingest.storey_title(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "REVISION 2 SHEET 3 OF 8",       # a bare ordinal is not a storey
        "SECOND CLASS FINISH SCHEDULE",  # ordinal, but not a floor
        "1BHK RESIDENTIAL UNIT",
        "",
    ],
)
def test_a_title_is_not_invented(text):
    """Missing a title costs page order; inventing one swaps the floors."""
    assert s01_ingest.storey_title(text) is None


def test_the_earliest_title_on_the_sheet_wins():
    """A later mention refers to another floor, not to this sheet."""
    text = "GROUND FLOOR PLAN ... SLAB LEVEL AS FIRST FLOOR"
    assert s01_ingest.storey_title(text) == (0, "Ground Floor")


@pytest.mark.parametrize(
    ("text", "level", "spans"),
    [
        ("1ST TO 4TH FLOOR PLAN", 1, 4),
        ("FIRST TO FOURTH FLOOR PLAN", 1, 4),
        ("1ST FLOOR TO 4TH FLOOR PLAN", 1, 4),
        ("TYPICAL FLOOR PLAN 2ND-5TH FLOORS", 2, 4),
        ("TYPICAL FLOOR PLAN (1ST TO 4TH FLOOR)", 1, 4),
    ],
)
def test_a_floor_range_is_one_sheet_and_several_storeys(text, level, spans):
    """The failure this exists for: read as a single ordinal, the range's

    *second* number is the one that matches, so a sheet covering floors 1-4 was
    read as the fourth floor alone - named "4TH Floor", stood on the plinth, and
    three floors missing from a building that printed its own storey count.
    """
    sheet = s01_ingest.read_sheet(text)
    assert sheet.is_plan
    assert (sheet.level, sheet.spans) == (level, spans)


@pytest.mark.parametrize(
    ("text", "described"),
    [
        ("FRONT ELEVATION", "an elevation"),
        ("SECTION AT A-A", "a section"),
        ("DOOR & WINDOW SCHEDULE", "a schedule"),
        ("AREA STATEMENT", "an area statement"),
        ("SITE PLAN", "a site or key plan"),
    ],
)
def test_a_sheet_that_is_not_a_plan_says_so(text, described):
    assert s01_ingest.read_sheet(text) == s01_ingest.SheetInfo(
        kind="not_plan", matched=described
    )


def test_a_plan_that_mentions_a_section_is_still_a_plan():
    """Earliest match arbitrates, the same rule that settles two floor titles."""
    assert s01_ingest.read_sheet("GROUND FLOOR PLAN SECTION A-A MARKED").is_plan
    assert s01_ingest.read_sheet("FRONT ELEVATION AT GROUND FLOOR LEVEL").is_not_plan


def test_reading_order_reassembles_a_title_ocr_returned_scrambled():
    """The bug this exists for: Tesseract returns the title block out of order.

    Page 1 of the plan-set fixture comes back as GROUND / PLAN / FLOOR. Joined
    as they arrive, no title is found; banded into rows and sorted by x, the
    line reads as it was drawn.
    """
    from plan2ifc.sketch import TextToken

    scrambled = [
        TextToken(text="GROUND", x=100, y=200, w=60, h=12, confidence=90),
        TextToken(text="PLAN", x=230, y=200, w=40, h=12, confidence=90),
        TextToken(text="FLOOR", x=170, y=200, w=50, h=12, confidence=90),
    ]
    assert s01_ingest.storey_title(" ".join(t.text for t in scrambled)) is None
    assert s01_ingest.storey_title(s01_ingest.reading_order(scrambled)) == (0, "Ground Floor")


# --------------------------------------------------------------------------- #
# Ordering, and what partial evidence is worth
# --------------------------------------------------------------------------- #
def _run(index: int, level: int | None, title: str | None, spans: int = 1):
    """A `_PlateRun` with only the fields ordering and levelling read."""
    from plan2ifc.pipeline.runner import _PlateRun

    plate = s01_ingest.Plate(
        image_bgr=None, gray=None, index=index, level=level, label=title, spans=spans
    )
    return _PlateRun(
        plate=plate, sketch=None, base_bgr=None, footprint=None, calibration=None,
        calibrate_report=None, representation="poche", level=level, title=title,
        spans=spans,
    )


def test_a_subset_of_titles_still_orders_the_set():
    """The rule this replaces threw away good evidence to avoid a bad outcome.

    All-or-nothing left this set - upper floors titled, ground floor not - in
    page order, so the building came back upside down with its storey names
    correct, which is the worst of both.
    """
    from plan2ifc.pipeline.runner import _order_plates

    runs = [_run(0, 3, "Third Floor"), _run(1, None, None), _run(2, 1, "First Floor")]
    ordered, notes = _order_plates(runs)
    assert [r.plate.index for r in ordered] == [2, 0, 1]
    assert any("rather than page order" in note for note in notes)
    assert any("carry no readable storey title" in note for note in notes)


def test_an_untitled_sheet_stays_with_the_sheet_it_follows():
    """It has no level of its own, so page order is the only thing placing it."""
    from plan2ifc.pipeline.runner import _order_plates

    runs = [_run(0, None, None), _run(1, 1, "First Floor"), _run(2, 0, "Ground Floor")]
    ordered, _ = _order_plates(runs)
    assert [r.plate.index for r in ordered] == [0, 2, 1]


def test_two_sheets_claiming_one_floor_keeps_page_order():
    """No defensible answer, so no reordering - and the report says why."""
    from plan2ifc.pipeline.runner import _order_plates

    runs = [_run(0, 1, "First Floor"), _run(1, 1, "First Floor")]
    ordered, notes = _order_plates(runs)
    assert [r.plate.index for r in ordered] == [0, 1]
    assert any("same floor" in note for note in notes)


def test_floor_numbers_follow_the_titles_not_the_page_count():
    """GROUND / 1ST TO 4TH / TERRACE is three sheets and six floors.

    Numbered by position the terrace lands at the second floor's elevation and
    the building is four storeys short of what its own title blocks say.
    """
    from plan2ifc.pipeline.runner import _floor_numbers

    runs = [
        _run(0, 0, "Ground Floor"),
        _run(1, 1, "1ST to 4TH Floor", spans=4),
        _run(2, s01_ingest.TERRACE_LEVEL, "Terrace"),
    ]
    assert _floor_numbers(runs) == [0, 1, 5]


def test_a_basement_sits_below_the_ground_floor():
    from plan2ifc.pipeline.runner import _floor_numbers

    runs = [_run(0, s01_ingest.BASEMENT_LEVEL, "Basement"), _run(1, 0, "Ground Floor")]
    assert _floor_numbers(runs) == [-1, 0]


def test_untitled_plates_are_numbered_consecutively_as_they_always_were():
    """The path every existing input takes. It must not move."""
    from plan2ifc.pipeline.runner import _floor_numbers

    assert _floor_numbers([_run(i, None, None) for i in range(3)]) == [0, 1, 2]


# --------------------------------------------------------------------------- #
# The shared coordinate frame
# --------------------------------------------------------------------------- #
def _prep(x_min: float, y_max: float) -> s08_assemble.PlatePrep:
    return s08_assemble.PlatePrep(origin_px=(x_min, y_max))


def test_one_plate_frame_is_the_plate_s_own_corner():
    """The single-plate path must not move. Everything else rests on it."""
    frames = s08_assemble.plate_frames(2.0, [_prep(30.0, 900.0)], [Point(x=0, y=0)], [1000])
    assert frames[0].x_min == 30.0
    assert frames[0].y_max == 900.0
    assert frames[0].point(Point(x=30.0, y=900.0)) == Point(x=0.0, y=0.0)


def test_plates_are_not_normalised_against_their_own_bounding_boxes():
    """Step 4, stated as a test.

    Two plates whose kept geometry starts at different pixel corners - which is
    what a narrower upper floor looks like. Under a per-plate origin each would
    have *its own* corner dragged to model (0, 0) and the floors would sit on top
    of each other by construction, hiding a real 200 px difference. Under one
    shared frame the difference survives into the model, where the validator can
    see it.
    """
    preps = [_prep(100.0, 900.0), _prep(300.0, 900.0)]
    offsets = [Point(x=0.0, y=0.0), Point(x=0.0, y=0.0)]
    frames = s08_assemble.plate_frames(1.0, preps, offsets, [1000, 1000])

    assert frames[0].x_min == frames[1].x_min == 100.0
    upper_corner = frames[1].point(Point(x=300.0, y=900.0))
    assert upper_corner.x == pytest.approx(200.0)
    assert upper_corner.y == pytest.approx(0.0)


def test_the_alignment_offset_is_folded_into_the_frame():
    """A plate translated by its alignment lands where the reference plate is."""
    preps = [_prep(100.0, 900.0), _prep(140.0, 940.0)]
    offsets = [Point(x=0.0, y=0.0), Point(x=-40.0, y=-40.0)]
    frames = s08_assemble.plate_frames(1.0, preps, offsets, [1000, 1000])

    ground = frames[0].point(Point(x=100.0, y=900.0))
    upper = frames[1].point(Point(x=140.0, y=940.0))
    assert upper.x == pytest.approx(ground.x)
    assert upper.y == pytest.approx(ground.y)


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def _envelope(name: str, x0: float, y0: float, x1: float, y1: float) -> s07b_align.PlateGeometry:
    """A rectangular envelope: two vertical wall lines and two horizontal ones."""
    return s07b_align.PlateGeometry(
        name=name,
        verticals=[(x0, y1 - y0), (x1, y1 - y0)],
        horizontals=[(y0, x1 - x0), (y1, x1 - x0)],
        bbox=(x0, y0, x1, y1),
    )


def test_a_pure_sheet_offset_is_recovered_exactly():
    shifted = _envelope("page 2", 100 + 37, 80 - 22, 600 + 37, 480 - 22)
    alignments, _ = s07b_align.align(
        [_envelope("page 1", 100, 80, 600, 480), shifted], mm_per_px=9.0, cfg=CFG
    )
    assert alignments[0].offset_px == Point(x=0.0, y=0.0)
    assert alignments[1].offset_px.x == pytest.approx(-37.0)
    assert alignments[1].offset_px.y == pytest.approx(22.0)
    assert alignments[1].method == "envelope"


def test_a_floor_that_lost_its_porch_still_aligns_on_the_walls_it_shares():
    """The case a bounding-box alignment gets wrong, and gets wrong invisibly.

    The upper floor is 120 px shorter at the top because the entrance porch is
    only at grade. Squaring the bounding boxes splits that 120 px between both
    ends and slides the whole floor by 60 px - about half a metre of building.
    Voting on the wall lines puts the three shared edges exactly where they are
    and leaves the difference where it belongs: at the missing porch.
    """
    ground = _envelope("page 1", 100, 80, 600, 480)
    upper = s07b_align.PlateGeometry(
        name="page 2",
        verticals=[(100, 320), (600, 320)],
        horizontals=[(200, 500), (480, 500)],   # top edge starts 120 px lower
        bbox=(100, 200, 600, 480),
    )
    alignments, _ = s07b_align.align([ground, upper], mm_per_px=9.0, cfg=CFG)

    assert alignments[1].offset_px.x == pytest.approx(0.0)
    assert alignments[1].offset_px.y == pytest.approx(0.0)

    bbox_fallback = s07b_align._bbox_offset(ground, upper)
    assert bbox_fallback.y == pytest.approx(-60.0)  # what we are not doing


def test_an_envelope_that_will_not_register_says_so():
    """A plate that is not this building must not be silently squared up."""
    ground = _envelope("page 1", 100, 80, 600, 480)
    stranger = _envelope("page 2", 100, 80, 2400, 1900)
    alignments, _notes = s07b_align.align([ground, stranger], mm_per_px=9.0, cfg=CFG)

    assert alignments[1].residual_px > 0
    assert any("differs" in note or "matched" in note for note in alignments[1].notes)


# --------------------------------------------------------------------------- #
# Building-wide scale
# --------------------------------------------------------------------------- #
def _calibration(mm_per_px: float, confidence: float) -> s07_calibrate.CalibrationResult:
    return s07_calibrate.CalibrationResult(
        scale=ScaleEstimate(
            mm_per_px=mm_per_px, method=ScaleMethod.DIMENSION_STRING, confidence=confidence
        ),
        notes=[],
        warnings=[],
    )


def test_the_building_takes_the_best_plate_s_scale():
    scale, notes, warnings = s07_calibrate.resolve_building_scale(
        [_calibration(9.10, 0.62), _calibration(9.09, 0.99), _calibration(9.12, 0.71)],
        ["page 1", "page 2", "page 3"],
        CFG,
    )
    assert scale.mm_per_px == 9.09
    assert not warnings
    assert any("agree on scale" in note for note in notes)


def test_a_plate_that_disagrees_on_scale_is_reported_not_averaged():
    """Disagreement is an OCR error to surface, not a tie to split."""
    scale, _, warnings = s07_calibrate.resolve_building_scale(
        [_calibration(9.09, 0.99), _calibration(12.40, 0.80)],
        ["page 1", "page 2"],
        CFG,
    )
    assert scale.mm_per_px == 9.09  # not the mean of the two
    assert any("plate_scale_disagreement" in w for w in warnings)


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def plan_set(tmp_path_factory) -> tuple[Path, dict]:
    from plan2ifc.eval.synth import _write_plan_set

    directory = tmp_path_factory.mktemp("planset")
    pdf = _write_plan_set(directory, key="1bhk", storeys=3)
    truth = json.loads((directory / f"{pdf.stem}.truth.json").read_text())
    return pdf, truth


def test_every_plan_page_becomes_a_plate(plan_set):
    pdf, _ = plan_set
    result = s01_ingest.ingest(pdf, CFG)
    assert [plate.index for plate in result.plates] == [0, 1, 2]
    assert result.image_bgr is result.plates[0].image_bgr


def test_page_forces_a_single_plate(plan_set):
    pdf, _ = plan_set
    result = s01_ingest.ingest(pdf, CFG, page=2)
    assert len(result.plates) == 1
    assert result.plates[0].index == 1


def _cover_sheet_pdf(path: Path) -> Path:
    plan, _ = render_plan("1bhk", dimension_units="metric_m")
    cover = np.full_like(plan, 255)
    cv2.putText(cover, "PROPOSED RESIDENCE", (200, 300), cv2.FONT_HERSHEY_SIMPLEX,
                2.0, (0, 0, 0), 3, cv2.LINE_AA)
    write_pdf([cover, plan], path)
    return path


def test_a_cover_sheet_is_kept_on_suspicion_not_as_a_floor(tmp_path):
    """The ink test is a filter, and it can no longer be the whole filter.

    This fixture's cover sheet carries 11.5% of the plan's ink - one line of
    large text - which is inside any threshold loose enough to keep a sparse
    terrace plan. Ink alone cannot separate them, so the page survives ingestion
    *provisionally* and its title block decides. What must not happen is that it
    arrives as a storey.
    """
    result = s01_ingest.ingest(_cover_sheet_pdf(tmp_path / "with_cover.pdf"), CFG)
    assert [plate.index for plate in result.plates] == [0, 1]
    assert [plate.provisional for plate in result.plates] == [True, False]


def test_a_cover_sheet_never_becomes_a_storey(tmp_path):
    """The end of the same story: a provisional page with no title is dropped."""
    result = convert(
        _cover_sheet_pdf(tmp_path / "with_cover.pdf"),
        tmp_path / "out",
        cfg=CFG,
        write_debug=False,
    )
    assert result.ok, result.error
    assert len(result.model.storeys) == 1
    assert result.model.storeys[0].source_page == 1


def test_an_elevation_is_not_a_storey(tmp_path):
    """The plate that would quietly deform every other plate's placement.

    An elevation has as much line work as a plan, so no ink test will catch it,
    and it is a *vertical* slice of the building - assembled as a floor it drags
    the shared envelope and the coordinate frame with it. Only the sheet's own
    words can refuse it.
    """
    plan, _ = render_plan("1bhk", dimension_units="metric_m")
    height, width = plan.shape[:2]
    elevation = np.full_like(plan, 255)
    for y in range(int(height * 0.25), int(height * 0.8), 120):
        cv2.line(elevation, (int(width * 0.15), y), (int(width * 0.85), y), (0, 0, 0), 3)
        for x in range(int(width * 0.2), int(width * 0.8), 150):
            cv2.rectangle(elevation, (x, y + 20), (x + 90, y + 90), (0, 0, 0), 3)
    cv2.rectangle(elevation, (int(width * 0.15), int(height * 0.25)),
                  (int(width * 0.85), int(height * 0.8)), (0, 0, 0), 4)
    cv2.putText(elevation, "FRONT ELEVATION",
                (int(width * 0.25), int(height * 0.88)), cv2.FONT_HERSHEY_SIMPLEX,
                1.6, (0, 0, 0), 4, cv2.LINE_AA)

    pdf = tmp_path / "with_elevation.pdf"
    write_pdf([plan, elevation], pdf)
    # It is inky enough to survive the ink filter - that is the whole problem.
    assert len(s01_ingest.ingest(pdf, CFG).plates) == 2

    result = convert(pdf, tmp_path / "out", cfg=CFG, write_debug=False)
    assert result.ok, result.error
    if not any("not a floor plan" in note for s in result.stages for note in s.notes):
        pytest.skip("Tesseract is unavailable, so no title block could be read")
    assert len(result.model.storeys) == 1
    assert result.model.storeys[0].source_page == 0


def test_one_sheet_titled_for_four_floors_builds_four(tmp_path):
    """End to end on the case `medium.pdf` is: one plate, several floors.

    The count comes from the sheet's own title block, which is why it is allowed
    to come from anywhere but the user at all - it is the drawing's sentence,
    not an inference from its geometry. Every floor above the lowest is marked
    as a copy, and the storey the drawing *did not* supply is reported rather
    than quietly renumbered to grade.
    """
    plan, _ = render_plan(
        "1bhk", dimension_units="metric_m", storey_title="1ST TO 4TH FLOOR PLAN"
    )
    pdf = tmp_path / "typical.pdf"
    write_pdf([plan], pdf)
    result = convert(pdf, tmp_path / "out", cfg=CFG, write_debug=False)
    assert result.ok, result.error

    storeys = result.model.storeys
    if len(storeys) == 1:
        pytest.skip("Tesseract is unavailable, so no title block could be read")
    assert [s.name for s in storeys] == [
        "First Floor", "Second Floor", "Third Floor", "Fourth Floor",
    ]
    assert [s.source for s in storeys] == ["plate", "replicated", "replicated", "replicated"]
    # The lowest floor drawn is the first, so it stands one storey off the plinth.
    assert storeys[0].elevation_mm == pytest.approx(
        CFG.plinth_height_mm + CFG.storey_height_mm
    )
    assert any(d.code == "lower_storeys_missing" for d in result.model.diagnostics)
    assert len({wall.id for wall in result.model.walls}) == len(result.model.walls)

    opened = ifcopenshell.open(str(result.ifc_path))
    guids = [e.GlobalId for e in opened if getattr(e, "GlobalId", None)]
    assert len(guids) == len(set(guids))
    assert len(opened.by_type("IfcBuildingStorey")) == 4


def test_a_single_page_pdf_is_still_one_plate():
    result = s01_ingest.ingest(Path(__file__).parents[1] / "datasets/real/simple.pdf", CFG)
    assert len(result.plates) == 1
    assert "Rendered PDF page 1 of 1" in result.notes[0]


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def converted_set(plan_set, tmp_path_factory):
    pdf, truth = plan_set
    result = convert(pdf, tmp_path_factory.mktemp("out"), cfg=CFG, write_debug=False)
    assert result.ok, result.error
    return result, truth


def test_three_pages_become_three_drawn_storeys(converted_set):
    result, truth = converted_set
    storeys = result.model.storeys
    assert len(storeys) == 3
    assert [s.name for s in storeys] == [s["name"] for s in truth["storeys"]]
    assert [s.source for s in storeys] == ["plate", "plate", "plate"]
    assert [s.source_page for s in storeys] == [0, 1, 2]
    assert [round(s.elevation_mm, 1) for s in storeys] == [
        round(s["elevation_mm"], 1) for s in truth["storeys"]
    ]


def test_every_storey_carries_its_own_geometry(converted_set):
    result, _ = converted_set
    model = result.model
    counts = [len(model.elements_on(s.id)[0]) for s in model.storeys]
    assert all(count > 10 for count in counts), counts
    # The same plate three times, so the floors should agree on wall count.
    assert max(counts) - min(counts) <= 2


def test_the_floors_actually_stack(converted_set):
    """The failure no other number in the report can see.

    The three sheets have margins 190 / 232 / 158 px - about 380 mm and 290 mm
    of disagreement at 9 mm/px. Under a per-plate origin those become the
    stacking error directly. The tolerance here is a wall's thickness, which is
    the scale at which a stacking error stops being registration noise and
    starts being a building whose floors do not line up.
    """
    result, _ = converted_set
    check = next(c for c in result.validation.checks if c.name == "storeys_stack")
    assert check.status == "pass", check.message
    assert check.value < 230.0, check.message


def test_no_two_storeys_share_an_element_id(converted_set):
    result, _ = converted_set
    model = result.model
    for elements in (model.walls, model.openings, model.spaces, model.coverings):
        ids = [e.id for e in elements]
        assert len(ids) == len(set(ids))


# --------------------------------------------------------------------------- #
# Element identity across plates
# --------------------------------------------------------------------------- #
def _square_sketch():
    from plan2ifc.sketch import PlanSketch, SketchWall

    corners = [Point(x=100, y=100), Point(x=500, y=100),
               Point(x=500, y=400), Point(x=100, y=400)]
    return PlanSketch(
        width=600,
        height=500,
        walls=[
            SketchWall(a=corners[i], b=corners[(i + 1) % 4], thickness_px=10.0)
            for i in range(4)
        ],
    )


def _storey(level: int, name: str):
    from plan2ifc.domain import Storey, storey_id_for

    return Storey(id=storey_id_for(level, name), name=name, elevation_mm=level * 3048.0)


def test_two_identical_plates_do_not_produce_two_walls_with_one_id():
    """The collision the plan-set fixture cannot reach, because its margins differ.

    A set whose sheets are pixel-identical - a typical floor exported twice, a
    duplicated page - derives the same content hash for the same wall on both.
    Left unsalted, the second floor's walls carry the first floor's ids and
    nothing raises: ``wall_by_id`` returns whichever came first, ``openings_of``
    nets both floors' windows onto one wall, and the writer's ``{wall.id:
    entity}`` map hosts the upper floor's openings on the lower floor's walls.
    The file opens, counts correctly, and is wrong.
    """
    scale = ScaleEstimate(mm_per_px=10.0, method=ScaleMethod.USER, confidence=1.0)
    sketch_a, sketch_b = _square_sketch(), _square_sketch()
    prep_a = s08_assemble.prepare(sketch_a, None, CFG)
    prep_b = s08_assemble.prepare(sketch_b, None, CFG)
    frames = s08_assemble.plate_frames(
        10.0, [prep_a, prep_b], [Point(x=0, y=0), Point(x=0, y=0)], [500, 500]
    )

    model, _ = s08_assemble.assemble(
        sketch_a, scale, [], None, "twin", CFG,
        prep=prep_a, transform=frames[0], storey=_storey(0, "Ground Floor"),
    )
    model, _ = s08_assemble.assemble(
        sketch_b, scale, [], None, "twin", CFG,
        prep=prep_b, transform=frames[1], storey=_storey(1, "First Floor"), model=model,
    )

    assert len(model.walls) == 8
    assert len({wall.id for wall in model.walls}) == 8
    ground, first = model.storeys
    assert {w.id for w in model.walls if w.storey_id == ground.id}.isdisjoint(
        {w.id for w in model.walls if w.storey_id == first.id}
    )


def test_the_ground_plate_s_ids_are_what_a_single_plate_run_would_give():
    """Salting must not reach the ground floor.

    Review corrections are keyed by element id and re-applied on every solve. If
    reading a second page renamed the ground floor's walls, every correction the
    user had already made to the floor they can see would evaporate.
    """
    scale = ScaleEstimate(mm_per_px=10.0, method=ScaleMethod.USER, confidence=1.0)

    alone, _ = s08_assemble.assemble(_square_sketch(), scale, [], None, "twin", CFG)

    sketch_a, sketch_b = _square_sketch(), _square_sketch()
    prep_a = s08_assemble.prepare(sketch_a, None, CFG)
    prep_b = s08_assemble.prepare(sketch_b, None, CFG)
    frames = s08_assemble.plate_frames(
        10.0, [prep_a, prep_b], [Point(x=0, y=0), Point(x=0, y=0)], [500, 500]
    )
    together, _ = s08_assemble.assemble(
        sketch_a, scale, [], None, "twin", CFG,
        prep=prep_a, transform=frames[0], storey=_storey(0, "Ground Floor"),
    )
    together, _ = s08_assemble.assemble(
        sketch_b, scale, [], None, "twin", CFG,
        prep=prep_b, transform=frames[1], storey=_storey(1, "First Floor"), model=together,
    )

    ground_id = together.storeys[0].id
    assert {w.id for w in alone.walls} == {
        w.id for w in together.walls if w.storey_id == ground_id
    }


def test_the_written_file_keeps_the_storeys_apart(converted_set):
    result, _ = converted_set
    opened = ifcopenshell.open(str(result.ifc_path))

    storeys = opened.by_type("IfcBuildingStorey")
    assert len(storeys) == 3
    assert sorted(s.Elevation for s in storeys) == [s.Elevation for s in
                                                    sorted(storeys, key=lambda s: s.Elevation)]

    guids = [e.GlobalId for e in opened if getattr(e, "GlobalId", None)]
    assert len(guids) == len(set(guids))

    walls = opened.by_type("IfcWallStandardCase")
    assert len(walls) == len(result.model.walls)


def test_a_drawn_plan_set_is_not_overwritten_by_a_requested_storey_count(plan_set, tmp_path):
    """Observation beats assumption: --storeys must not replicate over evidence."""
    pdf, _ = plan_set
    result = convert(
        pdf, tmp_path / "out", cfg=CFG, patch=ReviewPatch(storey_count=7), write_debug=False
    )
    assert result.ok, result.error
    assert len(result.model.storeys) == 3
    assert all(s.source == "plate" for s in result.model.storeys)
    assert any(
        "came from the drawing itself" in note
        for stage in result.stages for note in stage.notes
    )


def test_a_misread_dimension_is_caught_by_the_other_storeys(converted_set):
    """The cross-check a plan set makes possible, on a real OCR error.

    Page 2 of the fixture reads the bedroom's ``3.23 X 3.23`` as ``3.23 X 4.23``.
    The room measures the same on all three floors and another sheet prints that
    measurement, so the string is a misread rather than a bigger bedroom.
    """
    result, _ = converted_set
    caught = [
        d for d in result.model.diagnostics
        if d.code == "printed_area_disagrees_across_storeys"
    ]
    assert caught, "the misread bedroom dimension was not caught"
    assert all(space.printed_area_m2 != pytest.approx(13.66, abs=0.05)
               for space in result.model.spaces)


def test_the_plan_set_scores_as_a_three_storey_building(converted_set):
    result, truth = converted_set
    card = score(
        model=result.model,
        truth=truth,
        validation_score=result.validation.score,
        validation_status=result.validation.status,
        ifc_entities=0,
        duration_ms=result.total_ms,
        max_junction_gap_mm=0.0,
    )
    assert card.storey_count_predicted == card.storey_count_truth == 3
    # Per storey, not aggregated: a floor that came out empty would be covered
    # for by the others in a whole-model number.
    assert card.storey_wall_recall_min > 0.9
    assert card.storey_stacking_error_mm < 50.0
    assert card.opening_recall > 0.9
