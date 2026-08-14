"""The right elevation of simple.pdf, as three executable invariants.

The drawing puts three windows and a door on one external wall and the model
emitted two windows. It took three separate faults to produce that, each of
which had made the others invisible:

1. a merged span holding a *window and a door*, which the split refused to
   consider because it required both to be the same kind;
2. a collinearity test whose lever arm grew with the length of the good wall,
   so the third window's gap could never be bridged to the corner below it;
3. a doorway whose far jamb is a crossing wall rather than a collinear run,
   which the pair search cannot see at all and which was only ever closed by
   accident, as a side effect of fault 2 leaving a hole for the free-end
   repair to notice.

Each test below is one of those, in the geometry that produced it.
"""

from __future__ import annotations

import numpy as np
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.pipeline.s05_openings import (
    _bridge_collinear_gaps,
    _split_merged_opening,
)
from plan2ifc.sketch import SketchOpening, SketchWall, TextToken
from plan2ifc.vision.tags import OpeningTag

CFG = PipelineSettings()


def _tag(code: str, kind: str, x: float, y: float) -> OpeningTag:
    return OpeningTag(
        code=code,
        kind=kind,
        family=code.rstrip("0123456789"),
        index=None,
        token=TextToken(
            text=code, x=int(x) - 10, y=int(y) - 10, w=20, h=20, confidence=91.0
        ),
    )


# --------------------------------------------------------------------------- #
# 1. A window and a door merged into one span
# --------------------------------------------------------------------------- #
def test_a_door_tag_inside_a_window_span_splits_it():
    """simple.pdf's right elevation, to the pixel.

    One measured 338 px "window" spanning [88, 427] along the wall, with the
    drawing's own D printed 139 px along it. The pier between them is real and
    was lost by the wall detector, so the span measures neither opening: each
    piece is placed at its tag, at this drawing's usual width for its kind.
    """
    openings = [
        SketchOpening(wall_index=0, kind="window", centre_along_px=257.6,
                      width_px=338.4, confidence=0.93, tag="W", source="tag"),
    ]
    typical = {"window": 184.4, "door": 107.7}

    assert _split_merged_opening(openings, _tag("D", "door", 0, 0), 0, 139.3, typical)

    assert len(openings) == 2
    door = next(o for o in openings if o.kind == "door")
    window = next(o for o in openings if o.kind == "window")

    # The door lands where the drawing says, inside the span that was measured.
    assert door.width_px == 107.7
    assert 88.0 <= door.centre_along_px - door.width_px / 2 <= 90.0
    # The window keeps the far side of the span rather than its old centre.
    assert window.width_px == 184.4
    assert abs(window.centre_along_px + window.width_px / 2 - 426.8) < 1e-6
    # Neither may still claim to be measured.
    assert door.confidence <= 0.5 and window.confidence <= 0.5
    assert all(o.evidence.get("split_from_merged") for o in openings)


def test_a_span_too_narrow_for_both_is_left_alone():
    """A stray tag near one opening is not two openings."""
    openings = [
        SketchOpening(wall_index=0, kind="window", centre_along_px=100.0,
                      width_px=200.0, confidence=0.9, tag="W", source="tag"),
    ]
    assert not _split_merged_opening(
        openings, _tag("D", "door", 0, 0), 0, 100.0, {"window": 184.4, "door": 107.7}
    )
    assert len(openings) == 1


def test_same_kind_still_divides_the_measured_span():
    """A mullioned pair keeps the old behaviour: the total is a fair measure."""
    openings = [
        SketchOpening(wall_index=0, kind="window", centre_along_px=200.0,
                      width_px=400.0, confidence=0.9, tag="W", source="tag"),
    ]
    assert _split_merged_opening(
        openings, _tag("W", "window", 0, 0), 0, 200.0, {"window": 150.0}
    )
    assert len(openings) == 2
    assert all(abs(o.width_px - 170.0) < 1e-6 for o in openings)


# --------------------------------------------------------------------------- #
# 2. Collinearity must not depend on the length of the good wall
# --------------------------------------------------------------------------- #
def _clear_gap_mask(height: int, width: int, x: int, runs: list[tuple[int, int]]):
    """A vertical wall drawn as poche runs, with clear spans between them."""
    mask = np.zeros((height, width), np.uint8)
    for y0, y1 in runs:
        mask[y0:y1, x - 16 : x + 16] = 255
    return mask


def test_a_long_wall_bridges_to_a_short_tilted_corner_fragment():
    """simple.pdf's third right-hand window.

    A 957 px external wall and the 27 px corner fragment below it are collinear
    to 0.2 px at the joint, but the fragment is drawn 6.2 degrees off vertical.
    Projecting the long wall's *far* endpoint onto the fragment's infinite line
    put it 129 px away and the bridge was refused - and the longer the wall, the
    worse that got. Only the shorter run's endpoints may be judged.
    """
    mask = _clear_gap_mask(1800, 1665, 1365, [(517, 1474), (1665, 1726)])
    walls = [
        SketchWall(a=Point(x=1365.1, y=1473.8), b=Point(x=1365.1, y=517.0),
                   thickness_px=32.0),
        SketchWall(a=Point(x=1364.9, y=1683.1), b=Point(x=1367.8, y=1709.6),
                   thickness_px=12.6),
    ]
    merged, gaps, _notes = _bridge_collinear_gaps(walls, mask, CFG)

    assert len(merged) == 1, "the two runs are one wall with a window in it"
    assert len(gaps) == 1
    _index, _centre, free_length, _raw, _th = gaps[0]
    # The measured window, not a guess: the clear span between the two poche
    # runs, which is 1474 -> 1665 px here.
    assert 160.0 <= free_length <= 200.0


def test_the_corner_fragment_does_not_dilute_the_wall_thickness():
    """The reason the bridge above must not average in the fragment.

    A 27 px fragment has no thickness of its own - it is reporting a corner. Let
    its 12.6 px into the mean and the 32 px external wall becomes 26.9 px, which
    drops MAX_GAP_RATIO * thickness below the 370 px window-and-door span higher
    up the *same* wall. That span then stops being bridged, leaving a 2.6 m hole
    in the envelope, and the 27.6 m2 hall drains out of the model.
    """
    mask = _clear_gap_mask(1800, 1665, 1365, [(517, 1474), (1665, 1726)])
    walls = [
        SketchWall(a=Point(x=1365.1, y=1473.8), b=Point(x=1365.1, y=517.0),
                   thickness_px=32.0),
        SketchWall(a=Point(x=1364.9, y=1683.1), b=Point(x=1367.8, y=1709.6),
                   thickness_px=12.6),
    ]
    merged, _gaps, _notes = _bridge_collinear_gaps(walls, mask, CFG)
    assert merged[0].thickness_px == 32.0


# --------------------------------------------------------------------------- #
# 3. A doorway whose far jamb is a crossing wall
# --------------------------------------------------------------------------- #
def test_a_tagged_doorway_against_a_crossing_wall_is_bridged():
    """The partition between Bedroom 1 and the hall on simple.pdf.

    It runs into the external wall and stops a doorway short of it. There is no
    collinear run on the far side to pair with, so the pair search finds
    nothing. The drawing prints a D across the span, and that is the authority
    the bridge runs on - geometry alone was measured and rejected.
    """
    mask = np.zeros((1200, 1600), np.uint8)
    mask[876:894, 400:1208] = 255       # the partition, ending at x=1208
    mask[400:1100, 1349:1381] = 255     # the external wall it runs into

    walls = [
        SketchWall(a=Point(x=400.0, y=885.0), b=Point(x=1208.0, y=885.0),
                   thickness_px=18.0),
        SketchWall(a=Point(x=1365.0, y=400.0), b=Point(x=1365.0, y=1100.0),
                   thickness_px=32.0),
    ]
    tags = [_tag("D", "door", 1272.5, 866.0)]

    _walls, gaps, _n = _bridge_collinear_gaps(walls, mask, CFG)
    assert gaps == [], "there is no collinear partner; the pair search must find nothing"

    from plan2ifc.pipeline.s05_openings import _bridge_gaps_to_crossing_walls

    notes = _bridge_gaps_to_crossing_walls(walls, gaps, tags, mask, CFG)
    assert notes and len(gaps) == 1
    assert abs(walls[0].b.x - 1365.0) < 1.0, "the partition now reaches the wall"


def test_an_untagged_doorway_against_a_crossing_wall_is_not_bridged():
    """Tag authority is the whole guard.

    Extending free ends on geometric evidence alone regressed two plans by 0.15
    headline and took area MAPE from 2.04 to 3.19%, because a stub partition
    inside a room also 'reaches' a wall and extending it cuts the room in two.
    """
    mask = np.zeros((1200, 1600), np.uint8)
    mask[876:894, 400:1208] = 255
    mask[400:1100, 1349:1381] = 255
    walls = [
        SketchWall(a=Point(x=400.0, y=885.0), b=Point(x=1208.0, y=885.0),
                   thickness_px=18.0),
        SketchWall(a=Point(x=1365.0, y=400.0), b=Point(x=1365.0, y=1100.0),
                   thickness_px=32.0),
    ]
    from plan2ifc.pipeline.s05_openings import _bridge_gaps_to_crossing_walls

    gaps: list = []
    assert _bridge_gaps_to_crossing_walls(walls, gaps, [], mask, CFG) == []
    assert gaps == []
    assert walls[0].b.x == 1208.0


# --------------------------------------------------------------------------- #
# 4. Circulation space is not a room
# --------------------------------------------------------------------------- #
def _regions(specs: list[tuple[int, int, int, int]]):
    """Square regions in one mask pair; each is open on its right by ``open_px``.

    ``specs`` are ``(x0, y0, side, open_px)``. The opening is bridged in the
    closed mask and absent from the wall mask, which is exactly the state the
    room extractor floods against.
    """
    from plan2ifc.sketch import SketchRoom

    wall = np.zeros((700, 1400), np.uint8)
    closed = np.zeros((700, 1400), np.uint8)
    rooms = []
    for x0, y0, side, open_px in specs:
        for mask in (wall, closed):
            mask[y0 - 8 : y0, x0 - 8 : x0 + side + 8] = 255
            mask[y0 + side : y0 + side + 8, x0 - 8 : x0 + side + 8] = 255
            mask[y0 - 8 : y0 + side + 8, x0 - 8 : x0] = 255
        gap0 = y0 + (side - open_px) // 2
        wall[y0 - 8 : gap0, x0 + side : x0 + side + 8] = 255
        wall[gap0 + open_px : y0 + side + 8, x0 + side : x0 + side + 8] = 255
        closed[y0 - 8 : y0 + side + 8, x0 + side : x0 + side + 8] = 255
        rooms.append(
            SketchRoom(
                polygon=[
                    Point(x=x0, y=y0), Point(x=x0 + side, y=y0),
                    Point(x=x0 + side, y=y0 + side), Point(x=x0, y=y0 + side),
                ],
                area_px2=float(side * side),
            )
        )
    return rooms, wall, closed


def test_the_passage_goes_and_the_smaller_room_beside_it_stays():
    """simple.pdf's actual pairing, and the reason area cannot make the call.

    The passage is *larger* than the Pooja Room - 1.52 m2 against 1.26 - so any
    area floor that rejects one rejects the other. What separates them is that
    the passage is open along a whole side and the Pooja Room has a door.
    """
    from plan2ifc.pipeline.s06_rooms import reject_open_passages

    rooms, wall, closed = _regions(
        [(200, 200, 140, 130), (600, 200, 128, 55)]  # passage, then Pooja Room
    )
    passage, pooja = rooms
    kept, note = reject_open_passages(rooms, wall, closed, CFG)

    assert kept == [pooja], "the smaller region survives and the larger does not"
    assert passage.area_px2 > pooja.area_px2
    assert note, "a drop is always reported, never silent"


def test_a_named_region_is_never_dropped():
    """A printed room name is the drawing saying this is a room, and it wins."""
    from plan2ifc.pipeline.s06_rooms import reject_open_passages

    rooms, wall, closed = _regions([(200, 200, 140, 130), (600, 200, 140, 130)])
    rooms[0].tokens = [
        TextToken(text="Pooja", x=240, y=260, w=40, h=14, confidence=90.0)
    ]
    kept, _note = reject_open_passages(rooms, wall, closed, CFG)
    assert kept == [rooms[0]]


# --------------------------------------------------------------------------- #
# 5. A run that stopped at a crossing wall has no doorway past it
# --------------------------------------------------------------------------- #
def _tee_masks(crossing_x0: int, crossing_x1: int):
    """A vertical run ending on a horizontal wall, and another 165 px below."""
    mask = np.zeros((1500, 1200), np.uint8)
    mask[876:894, crossing_x0:crossing_x1] = 255   # the horizontal wall
    mask[835:885, 783:801] = 255                   # the stub above it
    mask[1050:1400, 783:801] = 255                 # the run below
    walls = [
        SketchWall(a=Point(x=792.0, y=835.0), b=Point(x=792.0, y=885.0),
                   thickness_px=16.0),
        SketchWall(a=Point(x=792.0, y=1400.0), b=Point(x=792.0, y=1050.0),
                   thickness_px=16.0),
        SketchWall(a=Point(x=float(crossing_x0), y=885.0),
                   b=Point(x=float(crossing_x1), y=885.0), thickness_px=18.0),
    ]
    return walls, mask


def test_no_doorway_past_a_wall_the_run_died_against():
    """simple.pdf's phantom wall across the passage in front of Toilet 2.

    The Pooja Room's west wall ends on the partition below it; Bedroom 2's east
    wall starts 165 px further down. They are collinear and the span between
    them is clear, so the pair search joined them and ran masonry straight
    across open floor. The upper run did not stop at a reveal - it stopped
    because a wall crossed it.
    """
    walls, mask = _tee_masks(350, 961)
    merged, gaps, _notes = _bridge_collinear_gaps(walls, mask, CFG)
    assert gaps == [], "no opening may be invented across the junction"
    assert len(merged) == 3, "the two vertical runs stay separate walls"


def test_a_partition_that_merely_tees_in_still_allows_the_doorway():
    """The guard has to be a *crossing*, not any contact.

    Here the horizontal wall ends at the vertical run instead of continuing past
    it, which is a partition meeting a jamb - the everyday case of a door at the
    end of a wall. Refusing that would cost real doorways, and refusing every
    contact was measured doing exactly that: openings on simple.pdf halved.
    """
    walls, mask = _tee_masks(350, 792)
    _merged, gaps, _notes = _bridge_collinear_gaps(walls, mask, CFG)
    assert len(gaps) == 1, "the doorway between the two collinear runs survives"


# --------------------------------------------------------------------------- #
# 6. Nothing drawn in the gap means nothing is there
# --------------------------------------------------------------------------- #
def test_a_gap_with_no_symbol_drawn_is_a_cased_opening():
    """The Pooja Room entrance: no arc, no leaf, no pane anywhere near it."""
    from plan2ifc.pipeline.s05_openings import _classify

    wall = SketchWall(a=Point(x=0, y=200), b=Point(x=800, y=200), thickness_px=18)
    blank = np.zeros((400, 900), np.uint8)
    kind, _conf, evidence = _classify(
        wall, Point(x=400, y=200), 92.0, blank, None, CFG, tagged_drawing=True
    )
    assert kind == "opening"
    assert evidence["cased_no_symbol_drawn"] == 1.0


def test_an_untagged_drawing_still_gets_a_door():
    """Absence of a tag is only evidence on a sheet that uses tags.

    Without this guard the synthetic set - which carries no opening tags at all -
    lost two points of opening_kind_accuracy, its doors being judged on a swing
    measurement that under-reads on a scan.
    """
    from plan2ifc.pipeline.s05_openings import _classify

    wall = SketchWall(a=Point(x=0, y=200), b=Point(x=800, y=200), thickness_px=18)
    blank = np.zeros((400, 900), np.uint8)
    kind, _conf, evidence = _classify(
        wall, Point(x=400, y=200), 92.0, blank, None, CFG, tagged_drawing=False
    )
    assert kind == "door"
    assert "cased_no_symbol_drawn" not in evidence


# --------------------------------------------------------------------------- #
# One piece of masonry described twice
# --------------------------------------------------------------------------- #
def _sketch(walls, openings=()):
    from plan2ifc.sketch import PlanSketch

    sketch = PlanSketch(width=2000, height=2000)
    sketch.walls = list(walls)
    sketch.openings = list(openings)
    return sketch


def test_two_walls_that_overlap_on_one_line_become_one():
    """Neither the endpoint merge nor the duplicate filter sees this pair.

    It is not a shape any detector produces - it is made later, by the steps that
    lengthen a wall so it can host an opening asserted on it. Two neighbours on
    the same run each grow towards the other and end up sharing 600 mm of
    masonry, which reaches the writer as two coplanar solids that z-fight, with
    the window voided out of only one of them.
    """
    from plan2ifc.pipeline.s05_openings import merge_overlapping_walls

    left = SketchWall(a=Point(x=600, y=100), b=Point(x=200, y=100), thickness_px=16)
    right = SketchWall(a=Point(x=500, y=100), b=Point(x=900, y=100), thickness_px=16)
    window = SketchOpening(wall_index=1, kind="window", centre_along_px=200.0, width_px=68.0)
    sketch = _sketch([left, right], [window])

    notes = merge_overlapping_walls(sketch)

    assert len(sketch.walls) == 1
    survivor = sketch.walls[0]
    assert sorted((survivor.a.x, survivor.b.x)) == [200, 900]
    assert notes and "overlapped a collinear neighbour" in notes[0]
    # The window has not moved: it was 200 px along a wall starting at x=500.
    assert window.wall_index == 0
    centre = survivor.a + survivor.direction * window.centre_along_px
    assert centre.x == pytest.approx(700.0, abs=0.5)
    assert centre.y == pytest.approx(100.0, abs=0.5)


def test_an_opening_on_the_survivor_moves_with_it():
    """The survivor is replaced too, and its own openings have to be re-measured.

    ``centre_along_px`` is measured from the host wall's start, and the spanning
    wall can start *before* the survivor did. The absorbed wall's openings are the
    obvious half of the fix; the survivor's keep their host index and are the easy
    ones to miss.

    This is ``simple.pdf``'s master bedroom. Its doorway was bridged correctly at
    x=706, on a short run that then absorbed the long one beside it; the merged
    wall began 273 px earlier, and the door - never re-measured - was carried back
    into the solid masonry next to the toilet door. The room came out with two
    doors side by side and the toilet with none of its own.
    """
    from plan2ifc.pipeline.s05_openings import merge_overlapping_walls

    survivor = SketchWall(a=Point(x=600, y=100), b=Point(x=900, y=100), thickness_px=16)
    absorbed = SketchWall(a=Point(x=200, y=100), b=Point(x=700, y=100), thickness_px=16)
    on_survivor = SketchOpening(wall_index=0, kind="door", centre_along_px=150.0, width_px=80.0)
    on_absorbed = SketchOpening(wall_index=1, kind="door", centre_along_px=100.0, width_px=80.0)
    sketch = _sketch([survivor, absorbed], [on_survivor, on_absorbed])

    assert merge_overlapping_walls(sketch)
    assert len(sketch.walls) == 1
    merged = sketch.walls[0]
    assert sorted((merged.a.x, merged.b.x)) == [200, 900]

    for opening, expected in ((on_survivor, 750.0), (on_absorbed, 300.0)):
        assert opening.wall_index == 0
        centre = merged.a + merged.direction * opening.centre_along_px
        assert centre.x == pytest.approx(expected, abs=0.5)
        assert centre.y == pytest.approx(100.0, abs=0.5)


def test_two_walls_that_only_meet_end_to_end_are_left_alone():
    """A doorway between two runs is not an overlap, and must stay two walls."""
    from plan2ifc.pipeline.s05_openings import merge_overlapping_walls

    sketch = _sketch(
        [
            SketchWall(a=Point(x=200, y=100), b=Point(x=500, y=100), thickness_px=16),
            SketchWall(a=Point(x=560, y=100), b=Point(x=900, y=100), thickness_px=16),
        ]
    )

    assert merge_overlapping_walls(sketch) == []
    assert len(sketch.walls) == 2


def test_walls_of_different_thickness_are_a_material_change():
    """A 230 running into a 115 on the same line is two walls, whatever they share."""
    from plan2ifc.pipeline.s05_openings import merge_overlapping_walls

    sketch = _sketch(
        [
            SketchWall(a=Point(x=200, y=100), b=Point(x=600, y=100), thickness_px=32),
            SketchWall(a=Point(x=500, y=100), b=Point(x=900, y=100), thickness_px=16),
        ]
    )

    assert merge_overlapping_walls(sketch) == []
    assert len(sketch.walls) == 2


def test_parallel_walls_a_room_apart_are_not_one_wall():
    from plan2ifc.pipeline.s05_openings import merge_overlapping_walls

    sketch = _sketch(
        [
            SketchWall(a=Point(x=200, y=100), b=Point(x=900, y=100), thickness_px=16),
            SketchWall(a=Point(x=200, y=400), b=Point(x=900, y=400), thickness_px=16),
        ]
    )

    assert merge_overlapping_walls(sketch) == []
    assert len(sketch.walls) == 2
