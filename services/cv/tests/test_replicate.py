"""Stage 8b - replicating one plate to N storeys.

Two things are being asserted, and the second matters more than the first.

The first is that replication produces a plausible G+N: right number of storeys,
right elevations, openings still hosted in the walls they came from.

The second is that it is **honest about being a guess** - every replicated
element carries a note and a reduced confidence, the storey is marked
``replicated``, and nothing about an upper floor is presented as if it had been
read off a drawing. That property has no natural failure signal: a model with
confident, unannotated replicated floors is indistinguishable from a good one
until an architect opens the third floor and finds an entrance lobby.
"""

from __future__ import annotations

import ifcopenshell
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import (
    BuildingModel,
    Covering,
    LabelSource,
    Opening,
    Point,
    ScaleEstimate,
    ScaleMethod,
    Space,
    Storey,
    Wall,
    storey_id_for,
)
from plan2ifc.ifc.writer import write_ifc
from plan2ifc.pipeline.s08b_replicate import REPLICA_NOTE, replicate, replicated_elements
from plan2ifc.pipeline.s10_validate import validate
from plan2ifc.review import ReviewPatch, summarise_for_review

CFG = PipelineSettings()
SCALE = ScaleEstimate(mm_per_px=10.0, method=ScaleMethod.USER, confidence=1.0)


def ground_plate(*, staircase: bool = False) -> BuildingModel:
    """One drawn floor: four walls, a window with its chajja, one or two rooms."""
    storey = Storey(
        id=storey_id_for(0, "Ground Floor"),
        name="Ground Floor",
        elevation_mm=CFG.plinth_height_mm,
        height_mm=CFG.storey_height_mm,
        source="plate",
        source_page=0,
    )
    model = BuildingModel(source_name="plate", storeys=[storey], scale=SCALE)
    corners = [Point(x=0, y=0), Point(x=4000, y=0), Point(x=4000, y=3000), Point(x=0, y=3000)]
    for index in range(4):
        model.walls.append(
            Wall(
                id=f"wall_{index}",
                start=corners[index],
                end=corners[(index + 1) % 4],
                thickness_mm=230.0,
                height_mm=CFG.storey_height_mm,
                is_external=True,
                confidence=0.9,
                notes=["measured from ink"],
                storey_id=storey.id,
            )
        )
    model.openings.append(
        Opening(
            id="opn_0", wall_id="wall_0", kind="window",
            distance_along_mm=2000.0, width_mm=1200.0, height_mm=1200.0, sill_mm=900.0,
            confidence=0.8, storey_id=storey.id,
        )
    )
    model.coverings.append(
        Covering(
            id="cov_0", opening_id="opn_0", wall_id="wall_0",
            polygon=[Point(x=1400, y=-600), Point(x=2600, y=-600),
                     Point(x=2600, y=0), Point(x=1400, y=0)],
            elevation_mm=2100.0, thickness_mm=100.0, storey_id=storey.id,
        )
    )
    model.spaces.append(
        Space(
            id="spc_0", name="Living Room", polygon=corners,
            label_source=LabelSource.OCR_EXACT, confidence=0.95, storey_id=storey.id,
        )
    )
    if staircase:
        model.spaces.append(
            Space(
                id="spc_1", name="Staircase",
                polygon=[Point(x=0, y=0), Point(x=1200, y=0),
                         Point(x=1200, y=2400), Point(x=0, y=2400)],
                label_source=LabelSource.OCR_EXACT, confidence=0.9, storey_id=storey.id,
            )
        )
    return model


@pytest.fixture
def g_plus_3() -> BuildingModel:
    model, _ = replicate(
        ground_plate(), storey_count=4, floor_to_floor_mm=CFG.storey_height_mm, cfg=CFG
    )
    return model


# --------------------------------------------------------------------------- #
# The no-op case, which the byte-identity baseline depends on
# --------------------------------------------------------------------------- #
def test_single_storey_returns_the_same_object_untouched():
    """Not a copy. Byte-identity of the G+0 outputs hangs off this being a no-op."""
    model = ground_plate()
    before = model.model_dump()
    result, notes = replicate(model, storey_count=1, floor_to_floor_mm=3048.0, cfg=CFG)
    assert result is model
    assert notes == []
    assert result.model_dump() == before


def test_replication_refuses_to_overwrite_drawn_storeys():
    """Several plates means every floor has its own evidence. Do not guess over it."""
    model = ground_plate()
    model.storeys.append(
        Storey(id=storey_id_for(1, "First Floor"), name="First Floor",
               elevation_mm=3600.0, source="plate", source_page=1)
    )
    result, notes = replicate(model, storey_count=5, floor_to_floor_mm=3048.0, cfg=CFG)
    assert len(result.storeys) == 2
    assert "ignored" in notes[0]


def test_a_plate_that_starts_above_the_ground_names_its_copies_from_there():
    """A sheet titled "1ST TO 4TH FLOOR PLAN" is floors one to four.

    Named from zero, the same four storeys come back as Ground/First/Second/
    Third - a building that is right in every dimension and wrong about which
    floor each of them is, which is the kind of error that survives into a
    schedule.
    """
    model, _ = replicate(
        ground_plate(), storey_count=4, floor_to_floor_mm=3048.0, cfg=CFG, base_level=1
    )
    assert [s.name for s in model.storeys] == [
        "Ground Floor", "Second Floor", "Third Floor", "Fourth Floor",
    ]
    assert len({s.id for s in model.storeys}) == 4


def test_a_typical_range_expands_on_the_drawings_own_authority():
    """`expand_typical` is the plan-set half: several plates, one of them a range."""
    from plan2ifc.pipeline.s08b_replicate import expand_typical

    model = ground_plate()
    ground = model.storeys[0]
    model, notes = expand_typical(
        model, {ground.id: (3, 0)}, floor_to_floor_mm=3000.0, cfg=CFG
    )
    assert [s.source for s in model.storeys] == ["plate", "replicated", "replicated"]
    assert [s.elevation_mm for s in model.storeys] == [
        ground.elevation_mm, ground.elevation_mm + 3000.0, ground.elevation_mm + 6000.0,
    ]
    assert len({wall.id for wall in model.walls}) == len(model.walls)
    assert notes and "never drawn" in notes[0]


def test_expansion_splices_copies_in_below_the_next_drawn_floor():
    """Storeys must stay in elevation order or `storeys_stack` reads nonsense."""
    from plan2ifc.pipeline.s08b_replicate import expand_typical

    model = ground_plate()
    ground = model.storeys[0]
    terrace = Storey(
        id=storey_id_for(1, "Terrace"), name="Terrace",
        elevation_mm=ground.elevation_mm + 9000.0, source="plate", source_page=1,
    )
    model.storeys.append(terrace)
    model, _ = expand_typical(
        model, {ground.id: (3, 0), terrace.id: (1, 3)},
        floor_to_floor_mm=3000.0, cfg=CFG,
    )
    assert [s.name for s in model.storeys] == [
        "Ground Floor", "First Floor", "Second Floor", "Terrace",
    ]
    elevations = [s.elevation_mm for s in model.storeys]
    assert elevations == sorted(elevations)


def test_nothing_to_expand_is_a_no_op():
    from plan2ifc.pipeline.s08b_replicate import expand_typical

    model = ground_plate()
    before = model.model_dump()
    result, notes = expand_typical(
        model, {model.storeys[0].id: (1, 0)}, floor_to_floor_mm=3000.0, cfg=CFG
    )
    assert result is model and notes == []
    assert result.model_dump() == before


# --------------------------------------------------------------------------- #
# Shape of the replicated building
# --------------------------------------------------------------------------- #
def test_storey_count_and_naming(g_plus_3):
    assert [s.name for s in g_plus_3.storeys] == [
        "Ground Floor", "First Floor", "Second Floor", "Third Floor",
    ]


def test_elevations_step_by_floor_to_floor(g_plus_3):
    plinth = CFG.plinth_height_mm
    step = CFG.storey_height_mm
    assert [s.elevation_mm for s in g_plus_3.storeys] == pytest.approx(
        [plinth, plinth + step, plinth + 2 * step, plinth + 3 * step]
    )


def test_every_storey_gets_the_full_plate(g_plus_3):
    for storey in g_plus_3.storeys:
        walls, openings, spaces, coverings = g_plus_3.elements_on(storey.id)
        assert (len(walls), len(openings), len(spaces), len(coverings)) == (4, 1, 1, 1)


def test_only_the_ground_storey_claims_to_be_drawn(g_plus_3):
    assert [s.source for s in g_plus_3.storeys] == ["plate", "replicated", "replicated", "replicated"]
    assert g_plus_3.storeys[0].source_page == 0
    assert all(s.source_page is None for s in g_plus_3.storeys[1:])


# --------------------------------------------------------------------------- #
# Identity - the quiet failure mode
# --------------------------------------------------------------------------- #
def test_element_ids_are_unique_across_storeys(g_plus_3):
    """Reused ids would cross-wire openings between floors without raising."""
    for collection in (g_plus_3.walls, g_plus_3.openings, g_plus_3.spaces, g_plus_3.coverings):
        ids = [e.id for e in collection]
        assert len(ids) == len(set(ids))


def test_openings_are_rehosted_onto_their_own_storeys_walls(g_plus_3):
    """The bug this guards: every floor's openings hosting onto one floor's walls."""
    for storey in g_plus_3.storeys:
        walls, openings, _, _ = g_plus_3.elements_on(storey.id)
        wall_ids = {w.id for w in walls}
        assert openings and all(o.wall_id in wall_ids for o in openings)


def test_chajjas_follow_their_opening_and_wall(g_plus_3):
    for storey in g_plus_3.storeys:
        walls, openings, _, coverings = g_plus_3.elements_on(storey.id)
        assert all(c.opening_id in {o.id for o in openings} for c in coverings)
        assert all(c.wall_id in {w.id for w in walls} for c in coverings)


def test_wall_quantities_do_not_net_off_other_floors_openings(g_plus_3):
    """``openings_of`` is keyed on wall id alone; duplicate ids would triple-count."""
    for wall in g_plus_3.walls:
        assert len(g_plus_3.openings_of(wall.id)) <= 1


def test_replication_is_deterministic():
    a, _ = replicate(ground_plate(), storey_count=3, floor_to_floor_mm=3048.0, cfg=CFG)
    b, _ = replicate(ground_plate(), storey_count=3, floor_to_floor_mm=3048.0, cfg=CFG)
    assert [w.id for w in a.walls] == [w.id for w in b.walls]


# --------------------------------------------------------------------------- #
# Honesty about the assumption
# --------------------------------------------------------------------------- #
def test_every_replicated_element_says_it_was_not_drawn(g_plus_3):
    assumed = replicated_elements(g_plus_3)
    assert len(assumed) == 21  # 3 storeys x (4 walls + 1 opening + 1 space + 1 chajja)
    assert all(REPLICA_NOTE in e.notes for e in assumed)


def test_replicated_elements_keep_the_originals_notes(g_plus_3):
    replicated_walls = [w for w in replicated_elements(g_plus_3) if isinstance(w, Wall)]
    assert all("measured from ink" in w.notes for w in replicated_walls)


def test_replicated_confidence_is_never_above_the_original(g_plus_3):
    originals = {"wall": 0.9, "opn": 0.8, "spc": 0.95}
    for element in replicated_elements(g_plus_3):
        if (prefix := element.id.split("_", 1)[0]) in originals:
            assert element.confidence <= originals[prefix]


def test_replicated_elements_fall_into_the_review_net(g_plus_3):
    """At the default factor an assumed floor should surface in the confirm gate."""
    walls = [w for w in replicated_elements(g_plus_3) if isinstance(w, Wall)]
    assert all(w.confidence < 0.5 for w in walls)
    kinds = {item["kind"] for item in summarise_for_review(g_plus_3)["needs_attention"]}
    assert "wall" in kinds


def test_the_model_carries_a_diagnostic_about_the_guess(g_plus_3):
    codes = {d.code for d in g_plus_3.diagnostics}
    assert "storeys_replicated" in codes


def test_confidence_factor_of_one_trusts_the_copy():
    cfg = PipelineSettings(replicated_confidence_factor=1.0)
    model, _ = replicate(ground_plate(), storey_count=2, floor_to_floor_mm=3048.0, cfg=cfg)
    walls = [w for w in replicated_elements(model) if isinstance(w, Wall)]
    assert all(w.confidence == 0.9 for w in walls)
    assert all(REPLICA_NOTE in w.notes for w in walls)  # the note is not negotiable


# --------------------------------------------------------------------------- #
# Review contract
# --------------------------------------------------------------------------- #
def test_storey_count_defaults_to_one_and_an_unset_patch_is_empty():
    patch = ReviewPatch()
    assert patch.storeys == 1
    assert patch.is_empty()


def test_asking_for_one_storey_is_not_an_edit():
    assert ReviewPatch(storey_count=1).is_empty()
    assert ReviewPatch(storey_count=1).edit_count() == 0


def test_asking_for_more_storeys_is_an_edit():
    patch = ReviewPatch(storey_count=4)
    assert not patch.is_empty()
    assert patch.edit_count() == 1


@pytest.mark.parametrize("count", [0, 41])
def test_storey_count_is_bounded(count):
    with pytest.raises(ValueError):
        ReviewPatch(storey_count=count)


def test_a_staircase_asks_the_user_for_a_storey_count():
    review = summarise_for_review(ground_plate(staircase=True))
    storey_items = [i for i in review["needs_attention"] if i["kind"] == "storey"]
    assert len(storey_items) == 1
    assert "storey count" in storey_items[0]["message"]


def test_no_staircase_no_question():
    review = summarise_for_review(ground_plate(staircase=False))
    assert not [i for i in review["needs_attention"] if i["kind"] == "storey"]


def test_the_question_stops_once_the_building_is_multi_storey(g_plus_3):
    """Asked and answered. Re-asking after a solve is noise."""
    model, _ = replicate(
        ground_plate(staircase=True), storey_count=3,
        floor_to_floor_mm=CFG.storey_height_mm, cfg=CFG,
    )
    assert not [i for i in summarise_for_review(model)["needs_attention"] if i["kind"] == "storey"]


# --------------------------------------------------------------------------- #
# Through the writer and the validator
# --------------------------------------------------------------------------- #
@pytest.fixture
def written(g_plus_3, tmp_path):
    path = tmp_path / "g_plus_3.ifc"
    write_ifc(g_plus_3, path)
    return path, ifcopenshell.open(str(path))


def test_a_replicated_building_writes_a_valid_file(g_plus_3, written):
    path, _ = written
    report = validate(g_plus_3, path, CFG)
    by_name = {c.name: c for c in report.checks}
    assert by_name["ifc_reopen"].status == "pass"
    assert by_name["ifc_globalid_unique"].status == "pass"
    assert by_name["storeys_consistent"].status == "pass"
    assert by_name["ifc_wall_parity"].status == "pass"


def test_sixteen_walls_sixteen_guids(written):
    _, opened = written
    guids = [w.GlobalId for w in opened.by_type("IfcWallStandardCase")]
    assert len(guids) == 16
    assert len(set(guids)) == 16


def test_the_ifc_records_which_floors_were_never_drawn(written):
    _, opened = written
    described = {s.Name: s.Description for s in opened.by_type("IfcBuildingStorey")}
    assert described["Ground Floor"] is None
    assert all("not drawn" in described[n] for n in ("First Floor", "Second Floor", "Third Floor"))


def test_provenance_reaches_every_replicated_wall_in_the_file(written):
    """The note has to survive into the IFC, not stop at the report."""
    _, opened = written
    notes = []
    for rel in opened.by_type("IfcRelDefinesByProperties"):
        pset = rel.RelatingPropertyDefinition
        if not pset.is_a("IfcPropertySet") or pset.Name != "Pset_BuildFlowProvenance":
            continue
        if not any(o.is_a("IfcWallStandardCase") for o in rel.RelatedObjects):
            continue
        for prop in pset.HasProperties:
            if prop.Name == "Notes":
                notes.append(str(prop.NominalValue.wrappedValue))
    assert len(notes) == 16
    assert sum(REPLICA_NOTE in n for n in notes) == 12


def test_validator_catches_an_element_on_a_storey_that_does_not_exist(g_plus_3, tmp_path):
    g_plus_3.walls[0].storey_id = "storey_deleted"
    report = validate(g_plus_3, None, CFG)
    check = next(c for c in report.checks if c.name == "storeys_consistent")
    assert check.status == "fail"
    assert "do not exist" in check.message or "does not exist" in check.message


def test_junction_gaps_are_measured_within_a_storey_not_across_it(g_plus_3):
    """A replicated floor sits at the same x/y as the one below it.

    Compared across storeys, every wall finds its own copy at distance zero and
    the check reports "every junction is exact" no matter what. The regression it
    guards is not a crash - it is this check quietly passing forever.
    """
    # Pull one wall 20 mm along its own axis, off the corner, on the top storey
    # only. Every other storey still has the corner welded exactly.
    top = g_plus_3.storeys[-1]
    walls, *_ = g_plus_3.elements_on(top.id)
    walls[0].start = Point(x=walls[0].start.x + 20.0, y=walls[0].start.y)

    check = next(
        c for c in validate(g_plus_3, None, CFG).checks if c.name == "junction_gaps"
    )
    assert check.status != "pass"
    assert check.value == pytest.approx(20.0, abs=1.0)
    assert walls[0].id in check.element_ids


def test_space_coverage_is_measured_per_storey(g_plus_3):
    """Floor area grows with storeys; a plan bounding box does not.

    Measured over the whole model, a perfectly good G+3 reports 400% coverage and
    warns that its rooms overlap.
    """
    check = next(
        c for c in validate(g_plus_3, None, CFG).checks if c.name == "space_coverage"
    )
    assert check.status == "pass"
    assert check.value == pytest.approx(100.0, abs=1.0)


def test_space_coverage_names_the_offending_storey(g_plus_3):
    _, _, spaces, _ = g_plus_3.elements_on(g_plus_3.storeys[2].id)
    spaces[0].polygon = [Point(x=0, y=0), Point(x=400, y=0), Point(x=400, y=300), Point(x=0, y=300)]
    check = next(
        c for c in validate(g_plus_3, None, CFG).checks if c.name == "space_coverage"
    )
    assert check.status == "warn"
    assert "Second Floor" in check.message


def test_validator_catches_storeys_stacked_at_the_same_height(g_plus_3):
    g_plus_3.storeys[2].elevation_mm = g_plus_3.storeys[1].elevation_mm
    report = validate(g_plus_3, None, CFG)
    check = next(c for c in report.checks if c.name == "storeys_consistent")
    assert check.status == "fail"
    assert "increasing" in check.message
