"""Stage 5c: eight copies of one flat, correcting each other.

Every test here is a failure taken off ``medium.pdf`` - a plate of eight
identical units, four rows by two columns either side of a corridor - and each
one is a failure the detector makes *sometimes*, which is what makes it a
problem a vote can solve and a problem nothing else could.

The arrangement matters to almost every test, so it is worth stating once. Each
unit is 360 x 460 px in these fixtures. Inside it:

* the front door is in the corridor-facing wall - the **right** wall for the
  left-hand column, the **left** wall for the right-hand column;
* the toilet ventilator is in the unit's **right** wall in every unit, which is
  the corridor for the left-hand column and the elevation for the right-hand;
* the kitchen window is in the unit's **left** wall, which only exists as an
  elevation for the left-hand column - the right-hand units cannot have one.

So the same local coordinate means different things on the two sides, and a
stage that votes over all eight without noticing gets the kitchen windows and
the front doors wrong in opposite directions. Half these tests are about that.
"""

from __future__ import annotations

import numpy as np
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.pipeline import s05c_consensus as consensus
from plan2ifc.sketch import (
    DimensionString,
    PlanSketch,
    SketchOpening,
    SketchRoom,
    SketchWall,
    TextToken,
)

CFG = PipelineSettings()
MM_PER_PX = 14.4

UNIT_W = 360.0
UNIT_D = 460.0
COLS = (400.0, 860.0)
ROWS = (200.0, 660.0, 1120.0, 1580.0)


def _word(text: str, x: float, y: float, confidence: float = 96.0) -> TextToken:
    return TextToken(text=text, x=int(x) - 30, y=int(y) - 6, w=60, h=12,
                     confidence=confidence)


def _wall(x0: float, y0: float, x1: float, y1: float, thickness: float = 12.0) -> SketchWall:
    return SketchWall(a=Point(x=x0, y=y0), b=Point(x=x1, y=y1), thickness_px=thickness)


def _plate() -> PlanSketch:
    """Eight units on a 4x2 lattice with a corridor down the middle.

    Walls only - the openings are what each test puts in. The room words are
    placed where a draughtsman puts them, in the middle of the room they name,
    because that is what the lattice is found from.
    """
    sketch = PlanSketch(width=1400, height=2200)
    for x in COLS:
        for y in ROWS:
            # Unit box.
            sketch.walls.append(_wall(x, y, x + UNIT_W, y))
            sketch.walls.append(_wall(x, y + UNIT_D, x + UNIT_W, y + UNIT_D))
            sketch.walls.append(_wall(x, y, x, y + UNIT_D))
            sketch.walls.append(_wall(x + UNIT_W, y, x + UNIT_W, y + UNIT_D))
            # The wall between the front rooms and the hall.
            sketch.walls.append(_wall(x, y + 230, x + UNIT_W, y + 230))
            sketch.tokens.extend(
                [
                    _word("KITCHEN", x + 70, y + 110),
                    _word("BEDROOM", x + 250, y + 110),
                    _word("TOILET", x + 290, y + 280),
                    _word("HALL", x + 130, y + 350),
                ]
            )
    return sketch


def _opening(
    sketch: PlanSketch,
    a: tuple[float, float],
    b: tuple[float, float],
    along: float,
    *,
    kind: str = "window",
    width: float = 68.0,
    tag: str = "",
    source: str = "ink",
) -> SketchOpening:
    """Add an opening to the wall matching these endpoints."""
    index = next(
        i
        for i, w in enumerate(sketch.walls)
        if (abs(w.a.x - a[0]) < 1 and abs(w.a.y - a[1]) < 1
            and abs(w.b.x - b[0]) < 1 and abs(w.b.y - b[1]) < 1)
    )
    opening = SketchOpening(
        wall_index=index,
        kind=kind,  # type: ignore[arg-type]
        centre_along_px=along,
        width_px=width,
        tag=tag,
        source=source,  # type: ignore[arg-type]
    )
    sketch.openings.append(opening)
    return opening


def _outside_mask(sketch: PlanSketch) -> np.ndarray:
    """Everything left of the left column and right of the right column."""
    mask = np.zeros((sketch.height, sketch.width), dtype=np.uint8)
    mask[:, : int(COLS[0]) - 6] = 1
    mask[:, int(COLS[1] + UNIT_W) + 6 :] = 1
    return mask


def _local(sketch: PlanSketch, lattice: consensus.Lattice) -> list[tuple[int, int, int, str]]:
    """Every opening as ``(unit, local x, local y, kind)``, rounded."""
    from plan2ifc.pipeline.s05_openings import opening_centre

    out = []
    for opening in sketch.openings:
        wall = sketch.walls[opening.wall_index]
        centre = opening_centre(opening, wall)
        cell = consensus._nearest_cell(lattice, centre)
        if cell is None:
            continue
        local = lattice.cells[cell].to_local(centre)
        out.append((cell, round(local.x), round(local.y), opening.kind))
    return sorted(out)


# --------------------------------------------------------------------------- #
# The lattice
# --------------------------------------------------------------------------- #
def test_the_repeat_is_found_from_the_printed_room_words():
    lattice = consensus.find_lattice(_plate(), CFG)
    assert lattice is not None
    assert lattice.size == 8
    assert len({c.row for c in lattice.cells}) == 4
    assert len({c.col for c in lattice.cells}) == 2


def test_the_cell_is_the_unit_and_not_the_pitch():
    """The corridor sits between the columns and belongs to neither.

    A cell one pitch wide swallows it, and with it the neighbouring unit's front
    door - which is then voted on as if it were this unit's.
    """
    lattice = consensus.find_lattice(_plate(), CFG)
    assert lattice is not None
    assert lattice.width_px == pytest.approx(UNIT_W, abs=6)
    assert lattice.depth_px == pytest.approx(UNIT_D, abs=6)


def test_the_frame_is_the_unit_corner_not_the_room_word():
    """BEDROOM is printed in the top half of the unit, not at its centre."""
    lattice = consensus.find_lattice(_plate(), CFG)
    assert lattice is not None
    origins = sorted({(round(c.origin.x), round(c.origin.y)) for c in lattice.cells})
    assert origins == sorted(
        (round(x), round(y)) for x in COLS for y in ROWS
    )


def test_a_plan_that_does_not_repeat_is_left_alone():
    sketch = PlanSketch(width=600, height=600)
    sketch.walls = [_wall(50, 50, 550, 50), _wall(50, 50, 50, 550)]
    sketch.tokens = [_word("KITCHEN", 150, 150), _word("HALL", 400, 400)]
    assert consensus.find_lattice(sketch, CFG) is None


def test_one_word_read_twice_does_not_break_the_grid():
    """OCR returns KITCHEN nine times on a plate with eight kitchens.

    Nine is not four times two, and a stage that required the count to factor
    would abandon the strongest evidence on the sheet over its weakest reading
    of it.
    """
    sketch = _plate()
    duplicate = _word("KITCHEN", COLS[0] + 72, ROWS[0] + 112, confidence=63.0)
    sketch.tokens.append(duplicate)
    lattice = consensus.find_lattice(sketch, CFG)
    assert lattice is not None
    assert lattice.size == 8


# --------------------------------------------------------------------------- #
# The vote
# --------------------------------------------------------------------------- #
def test_a_ventilator_missed_in_two_units_is_recovered_from_the_other_six():
    sketch = _plate()
    for x in COLS:
        for y in ROWS:
            if (x, y) in ((COLS[0], ROWS[2]), (COLS[1], ROWS[3])):
                continue  # the two units the detector lost it in
            _opening(
                sketch, (x + UNIT_W, y), (x + UNIT_W, y + UNIT_D), 273,
                kind="ventilator", width=47, tag="V", source="tag",
            )
    assert len(sketch.openings) == 6

    notes = consensus.apply_unit_consensus(
        sketch, _outside_mask(sketch), MM_PER_PX, CFG
    )

    lattice = consensus.find_lattice(sketch, CFG)
    assert lattice is not None
    ventilators = [o for o in _local(sketch, lattice) if o[3] == "ventilator"]
    assert len(ventilators) == 8
    assert {v[0] for v in ventilators} == set(range(8))
    assert any("identical siblings" in note for note in notes)


def test_a_window_only_the_left_hand_units_can_have_is_not_given_to_the_others():
    """The kitchen window is in the unit's left wall.

    For the left-hand column that wall is the elevation; for the right-hand
    column it is the corridor. Four units out of eight have one, and a vote
    against a denominator of eight either deletes them or invents four more.
    """
    sketch = _plate()
    for y in ROWS:
        _opening(sketch, (COLS[0], y), (COLS[0], y + UNIT_D), 177,
                 kind="window", width=68, tag="W", source="tag")

    consensus.apply_unit_consensus(sketch, _outside_mask(sketch), MM_PER_PX, CFG)

    lattice = consensus.find_lattice(sketch, CFG)
    assert lattice is not None
    windows = [o for o in _local(sketch, lattice) if o[3] == "window"]
    assert len(windows) == 4
    # Even cells are the left-hand column: the lattice is built row-major.
    assert {w[0] for w in windows} == {0, 2, 4, 6}


def test_a_lone_disagreeing_tag_loses_its_authority_rather_than_the_argument():
    """Seven units read ``O`` at the kitchen archway and one reads ``D``.

    The stage does not decide which is right. It notices that one position of
    one unit cannot carry two different codes, concludes the lettering is not
    legible, and hands the question to the rules that read room names instead.
    """
    sketch = _plate()
    openings = []
    for i, (x, y) in enumerate((x, y) for y in ROWS for x in COLS):
        code = "D" if i == 3 else "O"
        openings.append(
            _opening(sketch, (x, y + 230), (x + UNIT_W, y + 230), 98,
                     kind="opening", width=65, tag=code, source="tag")
        )

    notes = consensus.apply_unit_consensus(
        sketch, _outside_mask(sketch), MM_PER_PX, CFG
    )

    assert all(o.tag == "" and o.source == "ink" for o in openings)
    assert any("Withdrew tag authority" in note for note in notes)


def test_a_code_read_consistently_keeps_its_authority():
    """``W`` at the kitchen window and ``W`` at the hall window is not a dispute.

    These drawings label every window ``W``. Two positions carrying the same
    code is the convention; one position carrying two codes is a misread.
    """
    sketch = _plate()
    kept = []
    for y in ROWS:
        for along in (177, 403):
            kept.append(
                _opening(sketch, (COLS[0], y), (COLS[0], y + UNIT_D), along,
                         kind="window", width=68, tag="W", source="tag")
            )

    consensus.apply_unit_consensus(sketch, _outside_mask(sketch), MM_PER_PX, CFG)

    assert all(o.tag == "W" and o.source == "tag" for o in kept)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def test_one_window_found_as_two_halves_is_rejoined():
    sketch = _plate()
    for y in ROWS:
        _opening(sketch, (COLS[0], y), (COLS[0], y + UNIT_D), 386, width=34)
        _opening(sketch, (COLS[0], y), (COLS[0], y + UNIT_D), 420, width=34)

    notes = consensus.merge_split_openings(sketch, MM_PER_PX, CFG)

    assert len(sketch.openings) == 4
    assert all(o.width_px == pytest.approx(68, abs=2) for o in sketch.openings)
    assert any("Rejoined" in note for note in notes)


def test_two_real_openings_a_pier_apart_are_not_rejoined():
    """The bedroom door and the toilet door share a wall and are both full size.

    Inserted at conventional widths they end up close enough to look adjacent,
    and merging them produces a 2.2 m doorway that is on nobody's drawing.
    """
    sketch = _plate()
    for y in ROWS:
        _opening(sketch, (COLS[0], y + 230), (COLS[0] + UNIT_W, y + 230), 195,
                 kind="door", width=74)
        _opening(sketch, (COLS[0], y + 230), (COLS[0] + UNIT_W, y + 230), 284,
                 kind="door", width=72)

    consensus.merge_split_openings(sketch, MM_PER_PX, CFG)

    assert len(sketch.openings) == 8


def test_a_window_is_measured_by_following_the_bar_the_drawing_draws():
    """A poché window symbol is solid ink; the detector finds part of it.

    The error is one-sided - the search stops at the first pale row and can
    never overshoot the symbol - so it is not something a median over eight
    units can fix. Going back to the pixels is.
    """
    sketch = _plate()
    ink = np.zeros((sketch.height, sketch.width), dtype=np.uint8)
    # A 68 px bar in the left elevation, with a one-pixel break through it.
    x = int(COLS[0])
    ink[int(ROWS[0]) + 370 : int(ROWS[0]) + 438, x - 6 : x + 7] = 255
    ink[int(ROWS[0]) + 402, x - 6 : x + 7] = 0
    sketch.ink_mask = ink
    opening = _opening(sketch, (COLS[0], ROWS[0]), (COLS[0], ROWS[0] + UNIT_D), 390,
                       width=24)

    notes = consensus.remeasure_bar_openings(sketch, CFG)

    assert opening.width_px == pytest.approx(68, abs=4)
    assert any("Re-measured" in note for note in notes)


def test_a_doorway_is_not_mistaken_for_a_bar():
    """A gap has no ink in it, so there is no bar to follow and nothing to do."""
    sketch = _plate()
    sketch.ink_mask = np.zeros((sketch.height, sketch.width), dtype=np.uint8)
    opening = _opening(sketch, (COLS[0], ROWS[0] + 230),
                       (COLS[0] + UNIT_W, ROWS[0] + 230), 195,
                       kind="door", width=65)

    assert consensus.remeasure_bar_openings(sketch, CFG) == []
    assert opening.width_px == 65


# --------------------------------------------------------------------------- #
# Rooms
# --------------------------------------------------------------------------- #
def _rooms_plate() -> PlanSketch:
    """Eight units whose rooms were all cut cleanly, bar one leak."""
    sketch = _plate()
    for x in COLS:
        for y in ROWS:
            for key, (rx, ry, rw, rh) in {
                "KITCHEN": (8, 10, 130, 210),
                "BEDROOM": (155, 10, 195, 210),
                "TOILET": (236, 237, 116, 84),
                "HALL": (8, 237, 344, 212),
            }.items():
                if (x, y) == (COLS[0], ROWS[2]) and key != "BEDROOM":
                    continue  # swallowed by the leak below
                if (x, y) == (COLS[0], ROWS[2]):
                    rx, ry, rw, rh = 8, 10, 344, 439  # the leak itself
                room = SketchRoom(polygon=[], area_px2=0.0)
                consensus._set_rectangle(room, x + rx, y + ry, rw, rh, sketch)
                sketch.rooms.append(room)
    return sketch


def test_a_room_that_leaked_is_rebuilt_and_the_rooms_it_swallowed_come_back():
    sketch = _rooms_plate()
    assert len(sketch.rooms) == 29  # 7 units x 4, plus the leak

    notes = consensus.reconcile_unit_rooms(sketch, MM_PER_PX, CFG)

    assert len(sketch.rooms) == 32
    assert any("Rebuilt" in note for note in notes)
    assert any("Restored" in note for note in notes)


def _plain_opening(kind: str, width_px: float) -> SketchOpening:
    return SketchOpening(
        wall_index=0, kind=kind, centre_along_px=100.0, width_px=width_px  # type: ignore[arg-type]
    )


def test_windows_that_already_agree_across_the_sheet_are_made_one_width():
    """One symbol, one schedule, one product - so one width.

    Slots vote only among the units that host them, so the left-hand flats'
    kitchen window and the right-hand flats' hall window never compare notes and
    each lands a pixel or two from the other.
    """
    sketch = PlanSketch(width=100, height=100)
    sketch.openings = [_plain_opening("window", w) for w in (68, 68, 68, 69, 69, 71.5, 71.5)]

    notes = consensus.harmonise_opening_widths(sketch, CFG)

    assert notes
    assert {o.width_px for o in sketch.openings} == {68.0}


def test_doors_of_genuinely_different_sizes_are_left_alone():
    """A front door really is wider than a bedroom door."""
    sketch = PlanSketch(width=100, height=100)
    widths = (65.0, 65.5, 66.0, 68.0, 76.0, 77.0, 77.5)
    sketch.openings = [_plain_opening("door", w) for w in widths]

    assert consensus.harmonise_opening_widths(sketch, CFG) == []
    assert tuple(o.width_px for o in sketch.openings) == widths


def _observation(width_px: float, *, from_bar: bool, cell: int = 0) -> consensus.Observation:
    return consensus.Observation(
        cell_index=cell,
        opening_index=cell,
        local=Point(x=0.0, y=0.0),
        width_px=width_px,
        kind="window",
        source="ink",
        tag="",
        outside=1,
        from_bar=from_bar,
    )


def test_the_longest_reading_of_a_drawn_symbol_wins_not_the_middle_one():
    """A bar reading is a sample from below, so the largest is the closest.

    The search that follows an inked window symbol stops at the first pale row,
    so it can return part of the symbol and never more than it. On medium.pdf
    the left-hand flats' hall window is read at 26 px in one unit and 69 px in
    another; a median makes every one of them 47 px - 682 mm - where the symbol
    on the sheet is 67-69 px in all eight units.
    """
    slot = consensus.Slot(horizontal_host=False, outside=1)
    slot.observations = [
        _observation(26.0, from_bar=True, cell=0),
        _observation(69.0, from_bar=True, cell=1),
        _observation(68.0, from_bar=True, cell=2),
    ]
    assert slot.width_px == pytest.approx(69.0)


def test_gap_readings_are_still_taken_at_the_median():
    """A door is a gap, pinned both ends, so its error is two-sided."""
    slot = consensus.Slot(horizontal_host=False, outside=0)
    slot.observations = [
        _observation(60.0, from_bar=False, cell=0),
        _observation(66.0, from_bar=False, cell=1),
        _observation(90.0, from_bar=False, cell=2),
    ]
    assert slot.width_px == pytest.approx(66.0)


def _dimension(raw: str, width_mm: float, height_mm: float) -> DimensionString:
    token = TextToken(text=raw, x=0.0, y=0.0, w=10.0, h=5.0, confidence=90.0)
    return DimensionString(
        raw=raw, width_mm=width_mm, height_mm=height_mm, token=token, unit="ft_in"
    )


def test_two_dimension_strings_that_contradict_each_other_are_not_averaged():
    """The median of two values is their mean, which is neither of them.

    On medium.pdf the bedroom slot collects its own 9'3"x10' and the kitchen's
    6'6"x10', read off a bedroom region whose flood reached the wrong word.
    Averaged, every bedroom in the building was rebuilt 2.40 m wide against a
    printed 2.82 - and since a rebuilt room is anchored at its left edge, the
    whole shortfall came off the right-hand side, which for the right-hand
    column of flats is the east external wall. That wall then bounded no room
    and was pruned, so four flats lost their outside wall.
    """
    members = [
        (0, 0, SketchRoom(polygon=[], area_px2=0.0)),
        (1, 1, SketchRoom(polygon=[], area_px2=0.0)),
    ]
    members[0][2].dimension = _dimension("9'3\"X10'", 2819.4, 3048.0)
    members[1][2].dimension = _dimension("6'6\"X10'", 1981.2, 3048.0)

    assert consensus._printed_size_px(members, MM_PER_PX) is None


def test_two_dimension_strings_that_agree_are_the_drawing():
    members = [
        (0, 0, SketchRoom(polygon=[], area_px2=0.0)),
        (1, 1, SketchRoom(polygon=[], area_px2=0.0)),
        (2, 2, SketchRoom(polygon=[], area_px2=0.0)),
    ]
    members[0][2].dimension = _dimension("16'3\"X10'", 4953.0, 3048.0)
    members[1][2].dimension = _dimension("16'3\"X10\"", 4953.0, 3048.0)
    # One misread among agreeing siblings must not carry the answer away.
    members[2][2].dimension = _dimension("6'6\"X10'", 1981.2, 3048.0)

    size = consensus._printed_size_px(members, MM_PER_PX)
    assert size is not None
    assert size[0] == pytest.approx(4953.0 / MM_PER_PX)
    assert size[1] == pytest.approx(3048.0 / MM_PER_PX)


def test_a_restored_hall_is_not_named_after_the_toilet_in_the_corner_of_it():
    """The toilet is carved out of the hall, so it sits inside the hall's box.

    A room rebuilt here collects the words inside it to be named from, and
    without excluding the rooms nested in it the hall comes back called TOILET.
    """
    sketch = _rooms_plate()
    before = len(sketch.rooms)
    consensus.reconcile_unit_rooms(sketch, MM_PER_PX, CFG)

    restored = [
        r for r in sketch.rooms[before:]
        if abs(r.area_px2 - 344 * 212) < 2000
    ]
    assert len(restored) == 1
    words = {t.text for t in restored[0].tokens}
    assert "HALL" in words
    assert "TOILET" not in words


# --------------------------------------------------------------------------- #
# Hosting
# --------------------------------------------------------------------------- #
def test_a_wall_grows_to_hold_an_opening_wider_than_itself():
    """An opening whose *centre* is on its wall can still overhang both ends.

    The writer builds a wall as the piers left between its openings, so an
    opening wider than its host leaves no pier and the segment disappears from
    the model, taking the window with it. That is what removed the top-left
    bedroom window from ``medium.pdf``.
    """
    wall = _wall(601, 200, 547, 200)  # 54 px, and drawn right-to-left
    along = consensus._extend_to_cover(wall, along_px=1.0, half_width_px=34.0)

    assert wall.length_px >= 68.0
    assert 34.0 <= along <= wall.length_px - 34.0
    assert any("too short to hold" in n for n in wall.notes)


def test_a_wall_long_enough_already_is_left_alone():
    wall = _wall(0, 0, 400, 0)
    before = wall.length_px
    along = consensus._extend_to_cover(wall, along_px=200.0, half_width_px=34.0)

    assert wall.length_px == before
    assert along == 200.0
    assert wall.notes == []


# --------------------------------------------------------------------------- #
# A cell of the lattice that is not a copy of the unit
# --------------------------------------------------------------------------- #
def test_every_cell_of_a_real_repeat_is_recognised_as_a_copy():
    """The eight units of the fixture are copies, and must all keep voting."""
    sketch = _plate()
    lattice = consensus.find_lattice(sketch, CFG)

    assert lattice is not None
    assert lattice.size == 8


def test_a_cell_that_is_not_the_unit_does_not_get_to_vote():
    """A repeated word says where the word repeats, not that the thing is the same.

    ``Hard.pdf`` prints VERANDAH eight times in a clean 2x4 grid and two of those
    verandahs belong to a 62 m2 Activity Area rather than to a flat. Taken as
    eight copies of one flat, the consensus asserted the flat's bedroom, kitchen
    and thirty of its openings into that hall - rooms and holes the building does
    not have. What settles it is the walls: a cell that is a copy has the copy's
    walls in it.
    """
    sketch = _plate()
    # Turn the last cell into one open hall: keep its room words, so the lattice
    # is still found from them, and replace everything inside it with a bare
    # perimeter - which is what an activity area next to a row of flats is.
    x, y = COLS[1], ROWS[3]
    sketch.walls = [
        w
        for w in sketch.walls
        if not (
            x - 1 <= min(w.a.x, w.b.x) and max(w.a.x, w.b.x) <= x + UNIT_W + 1
            and y - 1 <= min(w.a.y, w.b.y) and max(w.a.y, w.b.y) <= y + UNIT_D + 1
        )
    ]
    sketch.walls.append(_wall(x, y, x + UNIT_W, y))
    sketch.walls.append(_wall(x, y + UNIT_D, x + UNIT_W, y + UNIT_D))
    lattice = consensus.find_lattice(sketch, CFG)

    assert lattice is not None
    assert lattice.size == 7
    assert all(
        not (cell.origin.x > COLS[1] - 40 and cell.origin.y > ROWS[3] - 40)
        for cell in lattice.cells
    )


def test_a_room_is_not_asserted_into_space_another_room_holds():
    """Restoration fills a gap left by a leak; it does not overwrite a room.

    The distinction is what the occupant *is*. A room of the unit's own schedule
    sitting over the target is ordinary nesting - ``medium.pdf``'s toilet is
    carved out of its hall's corner, so the hall covers it completely - while a
    room belonging to no slot of the unit is a sign this cell is not the unit.
    """
    sketch = _plate()
    schedule = {"kitchen", "toilet", "living"}
    hall = SketchRoom(polygon=[Point(x=400, y=200), Point(x=760, y=200),
                              Point(x=760, y=660), Point(x=400, y=660)],
                      area_px2=360 * 460)
    hall.tokens = [_word("HALL", 580, 430)]
    sketch.rooms = [hall]

    # The hall is on the unit's schedule, so a toilet may still be carved out of
    # it ...
    assert not consensus._already_occupied(
        sketch, "toilet", schedule, 600.0, 500.0, 100.0, 100.0
    )
    # ... but a room that belongs to no slot of the unit blocks it.
    assert consensus._already_occupied(
        sketch, "toilet", {"kitchen"}, 600.0, 500.0, 100.0, 100.0
    )
