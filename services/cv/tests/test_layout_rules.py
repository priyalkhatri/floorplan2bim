"""Stage 5b: what an opening connects, and what that makes it.

Four rules an architect would call obvious and the pipeline had no way to state,
because until now nothing asked what was on either side of an opening. Each test
here is the failure that motivated its rule, taken off ``medium.pdf``:

* a 2.08 m gap in the left elevation, read as a door at **0.93 confidence** -
  the confidence being the reason the one rule that would have caught it
  declined to look at it;
* a toilet with a door onto the weather and a ventilator into the bedroom;
* eight kitchen archways the drawing marks ``O``, half of them read as doors;
* a front door detected twice, so the unit had two.

Plus the two failures that are not openings at all: a stair's treads read as a
row of doors, and one doorway found twice.
"""

from __future__ import annotations

import numpy as np
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.pipeline import s05b_layout
from plan2ifc.sketch import PlanSketch, SketchOpening, SketchWall, TextToken

CFG = PipelineSettings()
MM_PER_PX = 10.0


def _sketch(walls: list[SketchWall], openings: list[SketchOpening], tokens=None) -> PlanSketch:
    sketch = PlanSketch(width=1000, height=1000)
    sketch.walls = walls
    sketch.openings = openings
    sketch.tokens = tokens or []
    return sketch


def _word(text: str, x: int, y: int) -> TextToken:
    return TextToken(text=text, x=x - 20, y=y - 6, w=40, h=12, confidence=90.0)


def _h_wall(y: int, x0: int = 0, x1: int = 600) -> SketchWall:
    return SketchWall(a=Point(x=x0, y=y), b=Point(x=x1, y=y), thickness_px=12)


def _v_wall(x: int, y0: int = 0, y1: int = 600) -> SketchWall:
    return SketchWall(a=Point(x=x, y=y0), b=Point(x=x, y=y1), thickness_px=12)


def _opening(kind="door", along=300.0, width=90.0, wall=0, **kw) -> SketchOpening:
    return SketchOpening(
        wall_index=wall, kind=kind, centre_along_px=along, width_px=width, **kw
    )


def _outside_below(y: int) -> np.ndarray:
    mask = np.zeros((1000, 1000), np.uint8)
    mask[y:, :] = 255
    return mask


# --------------------------------------------------------------------------- #
# Rule 1 - the envelope
# --------------------------------------------------------------------------- #
def test_a_confident_ink_door_on_the_envelope_is_still_a_window():
    """The exact shape of the `medium.pdf` failure.

    The old rule only ran on openings already below 0.6 confidence, which reads
    as caution and is the opposite of it: ink confidence is distance from the
    classifier's boundary, not probability of being right, so the openings most
    confidently wrong were the ones exempted.
    """
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="door", width=200.0, confidence=0.93, evidence={"swing_side_ink": 0.1})],
    )
    notes = s05b_layout.apply_layout_rules(sketch, _outside_below(230), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "window"
    assert notes


def test_a_door_the_drawing_tagged_survives_the_envelope_rule():
    """Tag authority. A door onto a balcony is real and is drawn as a door."""
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="door", tag="D1", source="tag", confidence=0.9)],
    )
    s05b_layout.apply_layout_rules(sketch, _outside_below(230), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "door"


def test_an_internal_opening_is_not_touched_by_the_envelope_rule():
    sketch = _sketch([_h_wall(200)], [_opening(kind="door", confidence=0.4)])
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "door"


# --------------------------------------------------------------------------- #
# Rule 2 - the toilet
# --------------------------------------------------------------------------- #
def test_a_toilet_opening_onto_the_outside_is_a_ventilator():
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="door", width=40.0, confidence=0.8)],
        tokens=[_word("TOILET", 300, 150)],
    )
    s05b_layout.apply_layout_rules(sketch, _outside_below(230), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "ventilator"


def test_the_way_into_a_toilet_is_a_door():
    """Inside the flat there is one way into a toilet and it is not a window."""
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="window", confidence=0.5)],
        tokens=[_word("TOILET", 300, 150), _word("BEDROOM", 300, 320)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "door"


def test_a_door_the_drawing_tagged_is_not_demoted_to_a_ventilator():
    """The rule defers to a printed W and MD; a printed D is the same authority.

    On ``simple.pdf`` the master bedroom's toilet has a 702 mm ``D2`` into it and
    a ventilator beside it that measures wider. The wider one was taken as the
    entrance and the door demoted to a second vent, so the room had no way in.
    """
    sketch = _sketch(
        [_h_wall(200)],
        [
            _opening(kind="door", width=70.0, tag="D2", source="tag",
                     evidence={"tag_ocr_confidence": 91.0}),
            _opening(kind="ventilator", along=380.0, width=95.0,
                     tag="V", source="tag",
                     evidence={"tag_ocr_confidence": 96.0}),
        ],
        tokens=[_word("TOILET", 300, 150)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "door"
    assert sketch.openings[1].kind == "ventilator"


def test_a_barely_read_door_tag_does_not_veto_the_rule():
    """Tag authority is a claim about the draughtsman, not about Tesseract."""
    sketch = _sketch(
        [_h_wall(200)],
        [
            _opening(kind="door", width=70.0, tag="D2", source="tag",
                     evidence={"tag_ocr_confidence": 46.0}),
            _opening(kind="ventilator", along=380.0, width=95.0,
                     tag="V", source="tag",
                     evidence={"tag_ocr_confidence": 96.0}),
        ],
        tokens=[_word("TOILET", 300, 150)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "ventilator"


def test_a_ventilator_the_drawing_tagged_is_not_promoted_to_a_door():
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="ventilator", width=40.0, tag="V", source="tag")],
        tokens=[_word("TOILET", 300, 150)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "ventilator"


# --------------------------------------------------------------------------- #
# Rule 3 - the kitchen
# --------------------------------------------------------------------------- #
def _tagged_neighbours(n: int = 6) -> list[SketchOpening]:
    """Enough tagged openings that an *untagged* gap is a statement.

    The same two-legged guard `_classify` uses: absence of a label only means
    something on a drawing that labels things.
    """
    return [
        _opening(kind="window", along=float(50 * i), width=40.0, tag="W", source="tag")
        for i in range(1, n + 1)
    ]


def test_kitchen_to_hall_with_nothing_drawn_in_it_is_an_archway():
    sketch = _sketch(
        [_h_wall(200), _v_wall(900)],
        [_opening(kind="door", confidence=0.5, evidence={"swing_side_ink": 0.0})]
        + [_opening(kind="window", along=float(50 * i), width=40.0, wall=1,
                    tag="W", source="tag") for i in range(1, 7)],
        tokens=[_word("KITCHEN", 300, 140), _word("HALL", 300, 400)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "opening"


def test_an_untagged_drawing_keeps_its_kitchen_door():
    """Absence of a label is only evidence where labels are used at all."""
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="door", confidence=0.5, evidence={"swing_side_ink": 0.0})],
        tokens=[_word("KITCHEN", 300, 140), _word("HALL", 300, 400)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "door"


def test_a_kitchen_door_that_is_actually_drawn_stays_a_door():
    """The guard. Not every kitchen on every drawing is open to the hall."""
    sketch = _sketch(
        [_h_wall(200), _v_wall(900)],
        [_opening(kind="door", confidence=0.5, evidence={"swing_side_ink": 0.4})]
        + [_opening(kind="window", along=float(50 * i), width=40.0, wall=1,
                    tag="W", source="tag") for i in range(1, 7)],
        tokens=[_word("KITCHEN", 300, 140), _word("HALL", 300, 400)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert sketch.openings[0].kind == "door"


# --------------------------------------------------------------------------- #
# Rule 4 - one front door per unit
# --------------------------------------------------------------------------- #
def test_a_unit_keeps_one_main_door():
    sketch = _sketch(
        [_v_wall(300)],
        [
            _opening(kind="door", along=280.0, width=75.0, tag="MD", source="tag"),
            _opening(kind="door", along=340.0, width=60.0, tag="MD", source="tag"),
        ],
        tokens=[_word("HALL", 200, 300)],
    )
    notes = s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert len(sketch.openings) == 1
    assert sketch.openings[0].width_px == 75.0
    assert any("one front door" in n for n in notes)


def test_two_units_keep_two_main_doors():
    """Grouping is by the hall each door serves, so neighbours are not merged."""
    sketch = _sketch(
        [_v_wall(300)],
        [
            _opening(kind="door", along=100.0, width=75.0, tag="MD", source="tag"),
            _opening(kind="door", along=500.0, width=75.0, tag="MD", source="tag"),
        ],
        tokens=[_word("HALL", 200, 100), _word("HALL", 200, 500)],
    )
    s05b_layout.apply_layout_rules(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)
    assert len(sketch.openings) == 2


# --------------------------------------------------------------------------- #
# Hygiene - things that were never openings
# --------------------------------------------------------------------------- #
def test_a_stairs_treads_are_not_a_row_of_doors():
    """Nine 265 mm "doors" in a line is a flight of stairs crossing a wall run.

    They were also setting the width of every door on the sheet: the width for
    an opening the drawing named but the detector missed is learned from what
    was measured, and with eight treads in that median it came out at 465 mm.
    """
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="door", along=100.0 + 30 * i, width=26.0) for i in range(9)],
    )
    notes = s05b_layout.drop_spurious_openings(sketch, MM_PER_PX, CFG)
    assert sketch.openings == []
    assert any("stair" in n for n in notes)


def test_two_real_doors_in_one_wall_are_not_a_staircase():
    sketch = _sketch(
        [_h_wall(200)],
        [_opening(kind="door", along=100.0, width=90.0), _opening(kind="door", along=400.0, width=90.0)],
    )
    s05b_layout.drop_spurious_openings(sketch, MM_PER_PX, CFG)
    assert len(sketch.openings) == 2


def test_one_doorway_found_twice_is_still_one_doorway():
    sketch = _sketch(
        [_h_wall(200)],
        [
            _opening(kind="door", along=300.0, width=90.0, tag="MD", source="tag"),
            _opening(kind="window", along=315.0, width=80.0),
        ],
    )
    s05b_layout.drop_spurious_openings(sketch, MM_PER_PX, CFG)
    assert len(sketch.openings) == 1
    assert sketch.openings[0].tag == "MD"


def test_the_rules_are_a_no_op_without_a_scale():
    sketch = _sketch([_h_wall(200)], [_opening(kind="door", confidence=0.4)])
    assert s05b_layout.apply_layout_rules(sketch, _outside_below(230), None, CFG) == []
    assert sketch.openings[0].kind == "door"


def test_the_rules_can_be_turned_off():
    cfg = PipelineSettings(enable_layout_rules=False)
    sketch = _sketch([_h_wall(200)], [_opening(kind="door", confidence=0.93)])
    assert s05b_layout.apply_layout_rules(sketch, _outside_below(230), MM_PER_PX, cfg) == []
    assert sketch.openings[0].kind == "door"


# --------------------------------------------------------------------------- #
# Reading the room names
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("word", "key"),
    [("KITCHEN", "kitchen"), ("TOILET", "toilet"), ("HALL", "living"), ("BEDROOM", "bedroom")],
)
def test_room_words_resolve_through_the_same_lexicon_the_labeller_uses(word, key):
    anchors = s05b_layout.room_anchors([_word(word, 10, 10)], CFG)
    assert [a.key for a in anchors] == [key]


def test_a_dimension_is_not_a_room():
    assert s05b_layout.room_anchors([_word("16'3\"X10'", 10, 10), _word("D1", 20, 20)], CFG) == []


# --------------------------------------------------------------------------- #
# Rule 2 again - a wet core is not a cubicle
# --------------------------------------------------------------------------- #
#
# `Hard.pdf` draws six of these and `medium.pdf` draws none, which is why the
# rule was written for the cubicle and got the core wrong. A cubicle is one room
# with one door and one vent; a core is a lobby with a WC off one side, a bath
# area off another, and its own way out to the living room. Three doorways, three
# walls, three different pairs of rooms - and two of those pairs contain no
# toilet at all.
#
# All three are 750 mm, so a widest-wins contest between them is decided by a
# millimetre. It demoted the two losers to ventilators, which left the WC with no
# door and sealed the lobby off from the flat behind a vent.
_CORE_ROOMS = {
    "bath": (100, 100, 285, 220),
    "wc": (100, 240, 200, 380),
    "lobby": (215, 240, 285, 380),
    "living": (305, 240, 590, 500),
}


def _wet_core(*, with_regions: bool = True) -> PlanSketch:
    """A lobby, a WC off one side, a bath area off another, a living room beyond."""
    from plan2ifc.sketch import SketchRoom

    walls = [
        _h_wall(230, 94, 291),   # 0: bath area over the lobby and the WC
        _v_wall(207, 230, 386),  # 1: WC beside the lobby
        _v_wall(295, 94, 386),   # 2: lobby onto the living room
    ]
    openings = [
        _opening(kind="door", along=156.0, width=75.0, wall=0, confidence=0.9),
        _opening(kind="door", along=80.0, width=75.0, wall=1, confidence=0.9),
        _opening(kind="opening", along=216.0, width=75.0, wall=2, confidence=0.9),
    ]
    # Where the words actually fall, which is what makes all three doorways
    # resolve to the *same* toilet: BATH AREA is printed in the middle of the big
    # room and the door out of it is in the far corner, so the WC's label - two
    # thirds of a metre away across the partition - is the nearer of the two.
    sketch = _sketch(
        walls,
        openings,
        tokens=[_word("BATH", 170, 155), _word("WC", 185, 300), _word("LOBBY", 250, 300)],
    )
    mask = np.zeros((1000, 1000), np.uint8)
    for wall in walls:
        x0, x1 = sorted((wall.a.x, wall.b.x))
        y0, y1 = sorted((wall.a.y, wall.b.y))
        half = wall.thickness_px / 2
        mask[int(y0 - half):int(y1 + half) + 1, int(x0 - half):int(x1 + half) + 1] = 255
    sketch.closed_wall_mask = mask
    if with_regions:
        # Inset from the wall faces, as a region cut from the mask actually is.
        # A probe that stops at the face lands in no region at all, which is the
        # second half of what had to be got right here.
        sketch.rooms = [
            SketchRoom(
                polygon=[
                    Point(x=x0 + 3, y=y0 + 3), Point(x=x1 - 3, y=y0 + 3),
                    Point(x=x1 - 3, y=y1 - 3), Point(x=x0 + 3, y=y1 - 3),
                ],
                area_px2=float((x1 - x0 - 6) * (y1 - y0 - 6)),
            )
            for x0, y0, x1, y1 in _CORE_ROOMS.values()
        ]
    return sketch


def test_a_wet_core_has_a_door_into_each_of_its_two_compartments():
    """Two compartments off one lobby is two entrances, not one.

    Bucketing by the nearest printed toilet word puts the WC's door and the bath
    area's door in the same contest, because on this core the two words are
    600 mm apart. Only one can win it, and the loser is retyped as a vent.
    """
    sketch = _wet_core()

    notes = s05b_layout.apply_layout_rules(sketch, None, MM_PER_PX, CFG)

    assert [o.kind for o in sketch.openings[:2]] == ["door", "door"], notes


def test_the_wet_core_lobby_keeps_its_way_out_to_the_flat():
    """An opening between a lobby and a living room is not a toilet opening.

    It sits inside the toilet radius of both the WC and the bath area - the whole
    core is 1.8 m across - so the rule reached it, found it was not the widest,
    and lit the lobby with it. The regions either side say plainly that no toilet
    is involved.
    """
    sketch = _wet_core()

    notes = s05b_layout.apply_layout_rules(sketch, None, MM_PER_PX, CFG)

    assert sketch.openings[2].kind == "opening", notes
    assert any("regions either side of them are not toilets" in n for n in notes)


def test_without_regions_the_rule_falls_back_to_the_printed_words():
    """Regions are better evidence, not required evidence.

    A plate whose wall network never closed has no regions to ask, and there the
    words are still the best answer available. Silence from the regions has to
    leave the old behaviour alone - which is what confines this change to the
    sheets that have the shape it is about, and is why `simple.pdf` and
    `medium.pdf` come out of it unchanged, opening for opening.

    The words cannot separate three doorways 600 mm apart, so the fallback still
    demotes one of them. That is the point: what improved is the evidence, not
    the arithmetic.
    """
    asked, silent = _wet_core(), _wet_core(with_regions=False)

    s05b_layout.apply_layout_rules(asked, None, MM_PER_PX, CFG)
    s05b_layout.apply_layout_rules(silent, None, MM_PER_PX, CFG)

    assert [o.kind for o in asked.openings] == ["door", "door", "opening"]
    assert [o.kind for o in silent.openings] != [o.kind for o in asked.openings]
    assert "ventilator" in [o.kind for o in silent.openings]


def test_a_plain_cubicle_still_has_exactly_one_way_in():
    """The shape the rule was written for, now asked of the regions instead.

    One toilet region, a door from the bedroom and a narrow slot onto the
    corridor. The slot lights it; it does not enter it.
    """
    from plan2ifc.sketch import SketchRoom

    walls = [_h_wall(230, 94, 291), _v_wall(295, 94, 386)]
    sketch = _sketch(
        walls,
        [
            _opening(kind="door", along=156.0, width=99.0, wall=0, confidence=0.9),
            _opening(kind="door", along=216.0, width=60.0, wall=1, confidence=0.9),
        ],
        tokens=[_word("BEDROOM", 190, 160), _word("TOILET", 250, 300)],
    )
    mask = np.zeros((1000, 1000), np.uint8)
    mask[224:237, 88:298] = 255
    mask[88:393, 289:302] = 255
    sketch.closed_wall_mask = mask
    sketch.rooms = [
        SketchRoom(
            polygon=[
                Point(x=x0 + 3, y=y0 + 3), Point(x=x1 - 3, y=y0 + 3),
                Point(x=x1 - 3, y=y1 - 3), Point(x=x0 + 3, y=y1 - 3),
            ],
            area_px2=float((x1 - x0 - 6) * (y1 - y0 - 6)),
        )
        for x0, y0, x1, y1 in ((100, 100, 285, 220), (100, 240, 285, 380), (305, 240, 590, 500))
    ]

    s05b_layout.apply_layout_rules(sketch, None, MM_PER_PX, CFG)

    assert sketch.openings[0].kind == "door"
    assert sketch.openings[1].kind == "ventilator"


# --------------------------------------------------------------------------- #
# Parapets - the verandah's open edge
# --------------------------------------------------------------------------- #
#
# A verandah is open to the weather. What closes its outward edge is a short
# protective wall you can see over, not masonry to the underside of the slab -
# and `Hard.pdf` letters the height beside every run of it. Extruded like every
# other wall, each of these balconies comes out as a sealed box with a door into
# it, and the elevation the drawing is about is not in the model at all.
def _verandah(*, opening=None, tokens=True, label="1200") -> PlanSketch:
    """A verandah in the building's top-left corner: two faces out, two in."""
    from plan2ifc.sketch import SketchRoom

    walls = [
        _v_wall(200, 195, 400),   # 0: west face   - outward
        _h_wall(200, 195, 400),   # 1: north face  - outward
        _v_wall(400, 195, 400),   # 2: to the kitchen
        _h_wall(400, 195, 620),   # 3: to the living room
    ]
    words = [_word("VERANDAH", 300, 300), _word("KITCHEN", 500, 300)]
    if tokens:
        words += [_word(label, 250, 120), _word("MM", 300, 120), _word("HIGH", 340, 120),
                  _word("PARAPET", 260, 145), _word("WALL", 320, 145)]
    sketch = _sketch(walls, [opening] if opening else [], tokens=words)
    mask = np.zeros((1000, 1000), np.uint8)
    for wall in walls:
        x0, x1 = sorted((wall.a.x, wall.b.x))
        y0, y1 = sorted((wall.a.y, wall.b.y))
        h = wall.thickness_px / 2
        mask[int(y0 - h):int(y1 + h) + 1, int(x0 - h):int(x1 + h) + 1] = 255
    mask[194:800, 394:407] = 255      # the kitchen's far side, so it is enclosed
    mask[594:607, 394:620] = 255
    sketch.closed_wall_mask = mask
    sketch.rooms = [
        SketchRoom(
            polygon=[Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)],
            area_px2=float((x1 - x0) * (y1 - y0)),
        )
        for x0, y0, x1, y1 in ((209, 209, 391, 391), (409, 209, 591, 591))
    ]
    return sketch


def _outside_of_the_corner() -> np.ndarray:
    """Open air north and west of the building."""
    mask = np.zeros((1000, 1000), np.uint8)
    mask[:194, :] = 255
    mask[:, :194] = 255
    return mask


def test_a_verandahs_outward_faces_become_parapets():
    """Two faces give onto the weather, two give onto rooms. Only two change."""
    sketch = _verandah()

    notes = s05b_layout.mark_parapets(
        sketch, _outside_of_the_corner(), MM_PER_PX, CFG
    )

    heights = [w.parapet_height_mm for w in sketch.walls]
    assert heights == [1200.0, 1200.0, None, None], notes
    assert notes and "parapets rather than walls" in notes[0]


def test_the_parapet_height_is_the_drawings_own_number():
    """A figure the draughtsman wrote beats one we chose."""
    sketch = _verandah(label="900")

    s05b_layout.mark_parapets(sketch, _outside_of_the_corner(), MM_PER_PX, CFG)

    assert sketch.walls[0].parapet_height_mm == 900.0


def test_the_room_dimension_beside_the_label_is_not_a_height():
    """``VERANDAH 1335 X 1390`` is in range, is real, and is not the parapet.

    Anchoring on the word PARAPET and taking the nearest plausible number reads
    the balcony's own width off the room the label points into, and builds every
    parapet on the sheet 135 mm too tall. What makes a number a height is the
    word HIGH after it.
    """
    sketch = _verandah()
    sketch.tokens += [_word("1335", 280, 300), _word("X", 310, 300), _word("1390", 340, 300)]

    s05b_layout.mark_parapets(sketch, _outside_of_the_corner(), MM_PER_PX, CFG)

    assert sketch.walls[0].parapet_height_mm == 1200.0


def test_without_a_printed_height_the_convention_is_used():
    sketch = _verandah(tokens=False)

    notes = s05b_layout.mark_parapets(
        sketch, _outside_of_the_corner(), MM_PER_PX, CFG
    )

    assert sketch.walls[0].parapet_height_mm == CFG.parapet_height_mm
    assert any("assumed" in n for n in notes)


def test_a_measured_window_on_the_run_keeps_it_full_height():
    """A parapet carries nothing. Glazing that would stand above it says so."""
    window = _opening(kind="window", along=100.0, width=60.0, wall=0)
    sketch = _verandah(opening=window)

    notes = s05b_layout.mark_parapets(
        sketch, _outside_of_the_corner(), MM_PER_PX, CFG
    )

    assert sketch.walls[0].parapet_height_mm is None
    assert sketch.walls[1].parapet_height_mm == 1200.0
    assert any("left at full height" in n for n in notes)


def test_an_opening_asserted_from_a_tag_does_not_veto_a_parapet():
    """The weakest evidence the pipeline produces must not overrule the plan.

    An opening placed at a piece of lettering because no gap was measurable is
    flagged for review in the same breath. On `Hard.pdf` one misread ``O`` puts a
    900 mm window on the fourth verandah's east edge, where the vector layers
    carry no glazing at all - and deferring to it left that one balcony boxed in
    to the ceiling while its seven identical siblings were not.
    """
    window = _opening(
        kind="window", along=100.0, width=60.0, wall=0,
        evidence={"inserted_from_tag": 1.0},
    )
    sketch = _verandah(opening=window)

    s05b_layout.mark_parapets(sketch, _outside_of_the_corner(), MM_PER_PX, CFG)

    assert sketch.walls[0].parapet_height_mm == 1200.0


def test_a_room_that_is_not_a_verandah_has_no_parapet():
    """The rule is about balconies, not about every wall with weather on it."""
    sketch = _verandah()
    sketch.tokens = [t for t in sketch.tokens if t.text != "VERANDAH"] + [
        _word("BEDROOM", 300, 300)
    ]

    assert s05b_layout.mark_parapets(
        sketch, _outside_of_the_corner(), MM_PER_PX, CFG
    ) == []
    assert all(w.parapet_height_mm is None for w in sketch.walls)


def test_a_door_a_tag_asserted_into_a_parapet_is_dropped():
    """The other half of not letting a tag decide a wall's height.

    Having declined to take an asserted opening as evidence *against* the
    parapet, the rule cannot then leave it standing in one: a 2133 mm door in a
    1200 mm wall is a slab floating in mid-air with nothing round it, which is
    the only place it is visible at all.

    This is `Hard.pdf`'s activity-area verandah. One ``D`` read at 49% confidence
    off the lettering beside it put a 900 mm door through the parapet on its west
    edge - a run with no gap in it and no door symbol anywhere near, whose own
    note says the width and position want checking.
    """
    door = _opening(
        kind="door", along=100.0, width=90.0, wall=0,
        tag="D", source="tag", evidence={"inserted_from_tag": 1.0},
    )
    sketch = _verandah(opening=door)

    notes = s05b_layout.mark_parapets(
        sketch, _outside_of_the_corner(), MM_PER_PX, CFG
    )

    assert sketch.walls[0].parapet_height_mm == 1200.0
    assert sketch.openings == []
    assert any("asserted into a parapet" in n for n in notes)


def test_a_measured_opening_in_a_parapet_run_is_kept_and_the_wall_is_not_lowered():
    """A drawn gap is the drawing speaking, and it keeps both itself and its wall."""
    window = _opening(kind="window", along=100.0, width=60.0, wall=0)
    sketch = _verandah(opening=window)

    s05b_layout.mark_parapets(sketch, _outside_of_the_corner(), MM_PER_PX, CFG)

    assert sketch.walls[0].parapet_height_mm is None
    assert len(sketch.openings) == 1


def test_the_wall_between_a_shaft_and_the_passage_is_a_parapet():
    """The same question inverted: you are on the walkway, the drop is the well.

    `Hard.pdf` letters ``1200 MM HIGH PARAPET WALL`` on both sides of its
    1500 mm passage, at the two 2155 x 2155 shafts it runs between. What picks
    those out is the far side, not the thickness - the activity area's own walls
    to the same shaft are 155 mm and carry its four ventilators, while the run
    the label points at has the passage behind it. A guard goes where people walk
    past a drop, not where a room merely abuts one.
    """
    from plan2ifc.sketch import SketchRoom

    walls = [
        _h_wall(200, 100, 400),   # 0: shaft | passage  - the guard
        _h_wall(400, 100, 400),   # 1: shaft | activity area
        _v_wall(100, 200, 400),
        _v_wall(400, 200, 400),
    ]
    sketch = _sketch(
        walls, [],
        tokens=[_word("PASSAGE", 250, 130), _word("SHAFT", 250, 300),
                _word("ACTIVITY", 250, 480)],
    )
    mask = np.zeros((1000, 1000), np.uint8)
    for wall in walls:
        x0, x1 = sorted((wall.a.x, wall.b.x))
        y0, y1 = sorted((wall.a.y, wall.b.y))
        h = wall.thickness_px / 2
        mask[int(y0 - h):int(y1 + h) + 1, int(x0 - h):int(x1 + h) + 1] = 255
    mask[54:607, 94:107] = 255
    mask[54:607, 394:407] = 255
    mask[54:67, 94:407] = 255
    mask[594:607, 94:407] = 255
    sketch.closed_wall_mask = mask
    sketch.rooms = [
        SketchRoom(
            polygon=[Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)],
            area_px2=float((x1 - x0) * (y1 - y0)),
        )
        for x0, y0, x1, y1 in ((109, 69, 391, 191), (109, 209, 391, 391), (109, 409, 391, 591))
    ]

    notes = s05b_layout.mark_parapets(sketch, np.zeros((1000, 1000), np.uint8), MM_PER_PX, CFG)

    assert sketch.walls[0].parapet_height_mm == 1200.0, notes
    assert sketch.walls[1].parapet_height_mm is None
    assert any("walks past" in n for n in walls[0].notes)
