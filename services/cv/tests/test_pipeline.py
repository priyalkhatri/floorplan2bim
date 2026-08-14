"""End-to-end tests against a generated plan with exact ground truth.

Slow-ish (a few seconds each) but they are the tests that would actually have
caught every real bug found while building this: the Otsu threshold deleting
partitions, the deskew doubling the skew, and the opening detector finding
nothing because the skeleton stops at a doorway.
"""

from __future__ import annotations

import json

import cv2
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.eval import synth
from plan2ifc.eval.metrics import score
from plan2ifc.pipeline.runner import convert
from plan2ifc.review import ReviewPatch, apply_patch

CFG = PipelineSettings()


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    directory = tmp_path_factory.mktemp("plan")
    image, truth = synth.render_plan("2bhk", dimension_units="ft_in")
    path = directory / "2bhk.png"
    cv2.imwrite(str(path), image)
    return path, truth.to_dict(), directory


@pytest.fixture(scope="module")
def converted(plan):
    path, truth, directory = plan
    result = convert(path, directory / "out", cfg=CFG)
    assert result.ok, result.error
    return result, truth


def test_pipeline_completes_every_stage(converted):
    result, _ = converted
    assert [s.name for s in result.stages][:6] == [
        "ingest", "preprocess", "read_text", "detect_walls", "vectorise", "openings",
    ]
    assert all(s.status != "error" for s in result.stages)


def test_walls_rooms_and_openings_are_found(converted):
    result, truth = converted
    model = result.model
    assert len(model.walls) >= len(truth["walls"])
    assert len(model.spaces) == len(truth["rooms"])
    assert len(model.openings) >= 10


def test_scale_is_recovered_from_printed_dimensions(converted):
    result, truth = converted
    assert result.model.scale.method.value == "dimension_string"
    error = abs(result.model.scale.mm_per_px - truth["mm_per_px"]) / truth["mm_per_px"]
    assert error < 0.05, f"scale off by {error:.1%}"


def test_room_areas_within_five_percent(converted):
    result, truth = converted
    card = score(result.model, truth, 1.0, "pass", 0, 0.0, 0.0)
    assert card.room_matched == len(truth["rooms"])
    assert card.room_area_mape < 5.0, f"mean area error {card.room_area_mape:.1f}%"


def test_walls_meet_exactly(converted):
    """The headline topology guarantee, asserted rather than hoped for."""
    result, _ = converted
    check = next(c for c in result.validation.checks if c.name == "junction_gaps")
    assert check.status == "pass", check.message


def test_every_room_is_a_closed_polygon(converted):
    result, _ = converted
    check = next(c for c in result.validation.checks if c.name == "rooms_close")
    assert check.status == "pass", check.message


def test_ifc_reopens_and_validates(converted):
    result, _ = converted
    for name in ("ifc_reopen", "ifc_spatial_tree", "ifc_schema_validation"):
        check = next(c for c in result.validation.checks if c.name == name)
        assert check.status == "pass", f"{name}: {check.message}"


def test_ifc_contains_real_bim_semantics(converted):
    """Not a mesh: walls with axes, hosted openings, spaces with quantities."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    result, _ = converted
    model = ifcopenshell.open(str(result.ifc_path))

    walls = model.by_type("IfcWallStandardCase")
    assert walls
    representations = walls[0].Representation.Representations
    identifiers = {r.RepresentationIdentifier for r in representations}
    assert "Axis" in identifiers, "walls must carry a locating line to stay editable"
    assert "Body" in identifiers

    assert model.by_type("IfcRelVoidsElement"), "openings must void their host wall"
    assert model.by_type("IfcRelFillsElement"), "doors/windows must fill their opening"

    spaces = model.by_type("IfcSpace")
    assert spaces
    quantities = [
        q
        for definition in model.by_type("IfcElementQuantity")
        for q in definition.Quantities
        if q.Name == "NetFloorArea"
    ]
    assert quantities, "every space needs a computed floor area"

    unit = model.by_type("IfcUnitAssignment")[0]
    length_units = [u for u in unit.Units if getattr(u, "UnitType", None) == "LENGTHUNIT"]
    assert length_units[0].Prefix == "MILLI"


def test_conversion_is_deterministic(plan):
    """Same input, same building - byte-for-byte apart from the timestamp."""
    path, _, directory = plan
    first = convert(path, directory / "det1", cfg=CFG, write_debug=False)
    second = convert(path, directory / "det2", cfg=CFG, write_debug=False)
    assert first.ok and second.ok

    def fingerprint(result):
        model = result.model
        return json.dumps(
            {
                "scale": round(model.scale.mm_per_px, 6),
                "walls": sorted(
                    (round(w.start.x, 3), round(w.start.y, 3),
                     round(w.end.x, 3), round(w.end.y, 3), round(w.thickness_mm, 2))
                    for w in model.walls
                ),
                "spaces": sorted((s.name, round(s.area_m2, 4)) for s in model.spaces),
                "openings": sorted(
                    (o.kind, round(o.width_mm, 2), round(o.distance_along_mm, 2))
                    for o in model.openings
                ),
            },
            sort_keys=True,
        )

    assert fingerprint(first) == fingerprint(second)


def test_review_patch_is_applied_and_pure(converted):
    result, _ = converted
    model = result.model
    space = model.spaces[0]
    wall = model.walls[0]
    patch = ReviewPatch(
        spaces={space.id: {"name": "Renamed Room"}},
        walls={wall.id: {"thickness_mm": 345.0}},
    )
    patched = apply_patch(model, patch)

    assert patched.spaces[0].name == "Renamed Room"
    assert patched.wall_by_id(wall.id).thickness_mm == 345.0
    # The original is untouched - patches are pure.
    assert model.spaces[0].name != "Renamed Room"
    assert model.wall_by_id(wall.id).thickness_mm != 345.0


def test_deleting_a_wall_removes_its_openings(converted):
    result, _ = converted
    model = result.model
    hosted = next(w for w in model.walls if model.openings_of(w.id))
    before = len(model.openings_of(hosted.id))
    assert before > 0
    patched = apply_patch(model, ReviewPatch(walls={hosted.id: {"deleted": True}}))
    assert patched.wall_by_id(hosted.id) is None
    assert patched.openings_of(hosted.id) == []


def test_degrades_gracefully_on_a_blank_image(tmp_path):
    """A bad input must report, not fabricate."""
    import numpy as np

    blank = np.full((600, 800, 3), 255, dtype=np.uint8)
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), blank)

    result = convert(path, tmp_path / "out", cfg=CFG, write_debug=False)
    # It may succeed with an empty model or fail cleanly, but it must never
    # claim a valid building and must always explain itself.
    if result.ok:
        assert result.validation.status in ("warn", "fail")
        assert len(result.model.walls) == 0 or result.model.mean_wall_confidence < 1.0
    else:
        assert result.error


def test_unsupported_format_is_rejected_clearly(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("this is not a floor plan")
    result = convert(path, tmp_path / "out", cfg=CFG, write_debug=False)
    assert not result.ok
    assert "Unsupported input format" in (result.error or "")
