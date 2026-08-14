"""Multi-storey plumbing: the data model carries levels, the writer respects them.

Nothing in the pipeline produces a second storey yet - ingestion still reads one
plate and stage 8 still emits one ``Storey``. These tests build the multi-storey
model by hand and push it through the writer, which is the only way to exercise
the plurality before the stages that will produce it exist.

The test that earns its keep is :func:`test_replicated_storeys_do_not_share_guids`.
A file with duplicate GlobalIds parses, reopens, and counts correctly; it just
quietly renders one wall where there should be three. There is no failure mode
here that looks like a failure, so it has to be asserted directly.
"""

from __future__ import annotations

import ifcopenshell
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import (
    BuildingModel,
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
from plan2ifc.pipeline.s10_validate import validate

SCALE = ScaleEstimate(mm_per_px=10.0, method=ScaleMethod.USER, confidence=1.0)
FLOOR_TO_FLOOR_MM = 3048.0


def _square_storey(model: BuildingModel, storey: Storey) -> None:
    """A 4 m x 3 m room with four walls, one window, stamped onto ``storey``.

    Element **ids are identical on every storey**, deliberately. That is what a
    replicated floor looks like - a deep copy of the plate below it - and it is
    the condition under which a GlobalId hashed from element identity alone
    collides.
    """
    corners = [Point(x=0, y=0), Point(x=4000, y=0), Point(x=4000, y=3000), Point(x=0, y=3000)]
    for index in range(4):
        wall = Wall(
            id=f"wall_{index}",
            start=corners[index],
            end=corners[(index + 1) % 4],
            thickness_mm=230.0,
            height_mm=storey.height_mm,
            is_external=True,
            storey_id=storey.id,
        )
        model.walls.append(wall)
    model.openings.append(
        Opening(
            id="opn_0",
            wall_id="wall_0",
            kind="window",
            distance_along_mm=2000.0,
            width_mm=1200.0,
            height_mm=1200.0,
            sill_mm=900.0,
            storey_id=storey.id,
        )
    )
    model.spaces.append(
        Space(id="spc_0", name="Living Room", polygon=corners, storey_id=storey.id)
    )


@pytest.fixture(scope="module")
def g_plus_2() -> BuildingModel:
    """Ground + 2, one plate replicated twice. Eight walls' worth of collision bait."""
    storeys = [
        Storey(
            id=storey_id_for(0, "Ground Floor"),
            name="Ground Floor",
            elevation_mm=457.2,
            height_mm=FLOOR_TO_FLOOR_MM,
            source="plate",
            source_page=0,
        ),
        *(
            Storey(
                id=storey_id_for(level, f"Floor {level}"),
                name=f"Floor {level}",
                elevation_mm=457.2 + level * FLOOR_TO_FLOOR_MM,
                height_mm=FLOOR_TO_FLOOR_MM,
                source="replicated",
                notes=["replicated from the ground-floor plate; this storey was not drawn"],
            )
            for level in (1, 2)
        ),
    ]
    model = BuildingModel(source_name="g_plus_2", storeys=storeys, scale=SCALE)
    for storey in storeys:
        _square_storey(model, storey)
    return model


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
def test_single_storey_is_the_default():
    model = BuildingModel(scale=SCALE)
    assert len(model.storeys) == 1
    assert model.storey is model.storeys[0]


def test_legacy_singular_storey_json_still_loads():
    """Job-store documents written before ``storeys`` existed are single-storey."""
    legacy = {
        "schema_version": 1,
        "source_name": "old",
        "storey": {"name": "Ground Floor", "elevation_mm": 457.2, "height_mm": 3048.0},
        "scale": SCALE.model_dump(),
    }
    model = BuildingModel.model_validate(legacy)
    assert len(model.storeys) == 1
    assert model.storey.elevation_mm == 457.2


def test_storey_property_is_writable_through_to_the_list():
    """The review gate's height override goes through ``model.storey``."""
    model = BuildingModel(scale=SCALE)
    model.storey.height_mm = 2700.0
    assert model.storeys[0].height_mm == 2700.0


def test_unset_storey_id_resolves_to_the_lowest_storey(g_plus_2):
    orphan = Wall(start=Point(x=0, y=0), end=Point(x=1000, y=0), thickness_mm=230.0)
    assert orphan.storey_id == ""
    assert g_plus_2.storey_of(orphan).name == "Ground Floor"


def test_unknown_storey_id_falls_back_rather_than_raising(g_plus_2):
    """A stale id should misplace one element, not refuse to write the file."""
    stale = Wall(
        start=Point(x=0, y=0), end=Point(x=1000, y=0), thickness_mm=230.0, storey_id="storey_gone"
    )
    assert g_plus_2.storey_of(stale).name == "Ground Floor"


def test_elements_on_partitions_the_model(g_plus_2):
    for storey in g_plus_2.storeys:
        walls, openings, spaces, _ = g_plus_2.elements_on(storey.id)
        assert (len(walls), len(openings), len(spaces)) == (4, 1, 1)


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def written(g_plus_2, tmp_path_factory):
    path = tmp_path_factory.mktemp("multi") / "g_plus_2.ifc"
    result = write_ifc(g_plus_2, path)
    return path, result, ifcopenshell.open(str(path))


def test_one_ifc_storey_per_model_storey(written):
    _, result, opened = written
    assert result.entity_counts["IfcBuildingStorey"] == 3
    names = [s.Name for s in opened.by_type("IfcBuildingStorey")]
    assert names == ["Ground Floor", "Floor 1", "Floor 2"]


def test_storeys_aggregate_to_the_building_through_one_relationship(written):
    """IfcRelAggregates lists all children; one relationship per storey is the bug."""
    _, _, opened = written
    building = opened.by_type("IfcBuilding")[0]
    aggregates = [
        rel for rel in opened.by_type("IfcRelAggregates") if rel.RelatingObject == building
    ]
    assert len(aggregates) == 1
    assert len(aggregates[0].RelatedObjects) == 3


def test_storey_elevations_carry_the_level_heights(written):
    _, _, opened = written
    elevations = sorted(s.Elevation for s in opened.by_type("IfcBuildingStorey"))
    assert elevations == pytest.approx([457.2, 3505.2, 6553.2])


def test_replicated_storeys_do_not_share_guids(written):
    """The check that step 2 exists for. Twelve walls, twelve GlobalIds."""
    _, _, opened = written
    guids = [e.GlobalId for e in opened.by_type("IfcWallStandardCase")]
    assert len(guids) == 12
    assert len(set(guids)) == 12


def test_no_duplicate_guids_anywhere_in_the_file(written):
    _, _, opened = written
    guids = [e.GlobalId for e in opened.by_type("IfcRoot")]
    duplicates = {g for g in guids if guids.count(g) > 1}
    assert not duplicates


def test_each_storey_contains_its_own_elements(written):
    """One IfcRelContainedInSpatialStructure per storey per element class."""
    _, _, opened = written
    by_storey: dict[str, int] = {}
    for rel in opened.by_type("IfcRelContainedInSpatialStructure"):
        walls = [e for e in rel.RelatedElements if e.is_a("IfcWallStandardCase")]
        if walls:
            by_storey[rel.RelatingStructure.Name] = len(walls)
    assert by_storey == {"Ground Floor": 4, "Floor 1": 4, "Floor 2": 4}


def test_walls_are_placed_relative_to_their_own_storey(written):
    """Level height lives in the storey placement, not in each element's z.

    This is what makes a storey movable: shift the storey and its contents go
    with it. It is also what a stacking bug would break first.
    """
    _, _, opened = written
    storey_z = {
        s.Name: s.ObjectPlacement.RelativePlacement.Location.Coordinates[2]
        for s in opened.by_type("IfcBuildingStorey")
    }
    assert storey_z == pytest.approx({"Ground Floor": 457.2, "Floor 1": 3505.2, "Floor 2": 6553.2})

    for wall in opened.by_type("IfcWallStandardCase"):
        placement = wall.ObjectPlacement
        assert placement.RelativePlacement.Location.Coordinates[2] == 0.0
        assert placement.PlacementRelTo.RelativePlacement.Location.Coordinates[2] in (
            pytest.approx(457.2),
            pytest.approx(3505.2),
            pytest.approx(6553.2),
        )


def test_replication_notes_reach_the_ifc(written):
    """An assumed storey has to say so in the file, not only in the report."""
    _, _, opened = written
    described = {
        s.Name: s.Description for s in opened.by_type("IfcBuildingStorey") if s.Description
    }
    assert set(described) == {"Floor 1", "Floor 2"}
    assert all("not drawn" in text for text in described.values())


def test_validator_reports_globalid_uniqueness(g_plus_2, written):
    path, _, _ = written
    report = validate(g_plus_2, path, PipelineSettings())
    check = next(c for c in report.checks if c.name == "ifc_globalid_unique")
    assert check.status == "pass"
    assert check.value == 0


def test_validator_catches_a_guid_collision(g_plus_2, tmp_path):
    """Break the storey keying and the check must fail.

    Asserted by mutating the file rather than the writer, because the point is
    that a collided file is otherwise indistinguishable from a good one: it
    reopens, the spatial tree is complete, and wall parity still passes.
    """
    path = tmp_path / "collided.ifc"
    write_ifc(g_plus_2, path)
    opened = ifcopenshell.open(str(path))
    walls = opened.by_type("IfcWallStandardCase")
    walls[1].GlobalId = walls[0].GlobalId
    opened.write(str(path))

    report = validate(g_plus_2, path, PipelineSettings())
    by_name = {c.name: c for c in report.checks}
    assert by_name["ifc_reopen"].status == "pass"
    assert by_name["ifc_spatial_tree"].status == "pass"
    assert by_name["ifc_wall_parity"].status == "pass"
    assert by_name["ifc_globalid_unique"].status == "fail"
