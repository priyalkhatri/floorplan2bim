"""The drawing's own labels, and what happens when we cannot honour them.

These guard the rule the whole opening stage now rests on: a tag printed beside
an opening is authority, ink is only evidence. The bug that motivated it was a
main door emitted as a window because the swing arc scored below the window
lines next to it - so the first test is that exact situation.
"""

from __future__ import annotations

import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.pipeline.s05_openings import (
    _apply_tags,
    refine_openings_with_outside,
    unmatched_tag_notes,
)
from plan2ifc.sketch import SketchOpening, SketchWall, TextToken
from plan2ifc.vision.tags import extract_opening_tags

CFG = PipelineSettings()


def _token(text: str, x: int, y: int, confidence: float = 90.0) -> TextToken:
    return TextToken(text=text, x=x, y=y, w=20, h=20, confidence=confidence)


def _wall() -> SketchWall:
    return SketchWall(a=Point(x=0, y=0), b=Point(x=400, y=0), thickness_px=12)


# --------------------------------------------------------------------------- #
# Reading tags
# --------------------------------------------------------------------------- #
def test_reads_the_five_tag_families():
    tags = extract_opening_tags(
        [_token(t, 10 * i, 0) for i, t in enumerate(["MD", "D2", "W3", "V", "O"])]
    )
    assert [t.kind for t in tags] == ["door", "door", "window", "ventilator", "opening"]
    assert [t.code for t in tags] == ["MD", "D2", "W3", "V", "O"]
    assert tags[1].index == 2


def test_room_names_are_not_mistaken_for_tags():
    """``DINING`` is not a door and ``WC`` is not a window."""
    tags = extract_opening_tags(
        [_token(t, 0, 0) for t in ["DINING", "WC", "Bed", "OTS", "D22", ""]]
    )
    assert tags == []


def test_low_confidence_tags_are_still_read():
    """A tag we reject becomes an opening we have to guess at from pixels."""
    assert extract_opening_tags([_token("W3", 0, 0, confidence=38.0)])
    assert not extract_opening_tags([_token("W3", 0, 0, confidence=38.0)], min_confidence=50.0)


# --------------------------------------------------------------------------- #
# Tag authority
# --------------------------------------------------------------------------- #
def test_main_door_tag_overrules_ink_that_said_window():
    """The reported bug: MD next to a W, both emitted as windows."""
    walls = [_wall()]
    openings = [
        SketchOpening(wall_index=0, kind="window", centre_along_px=100.0,
                      width_px=40.0, confidence=0.8),
        SketchOpening(wall_index=0, kind="window", centre_along_px=300.0,
                      width_px=40.0, confidence=0.8),
    ]
    centres = [Point(x=100, y=0), Point(x=300, y=0)]
    tags = extract_opening_tags([_token("W", 100, 30), _token("MD", 300, 30, 96.0)])

    _apply_tags(openings, centres, tags, walls, mm_per_px=10.0, cfg=CFG)

    assert openings[0].kind == "window" and openings[0].tag == "W"
    assert openings[1].kind == "door" and openings[1].tag == "MD"
    assert all(o.source == "tag" for o in openings)
    assert any("ink evidence had read it as a window" in n for n in openings[1].notes)


def test_each_tag_claims_at_most_one_opening():
    """Two tags on one wall must not both land on the nearer gap."""
    walls = [_wall()]
    openings = [
        SketchOpening(wall_index=0, kind="door", centre_along_px=c, width_px=40.0)
        for c in (100.0, 130.0)
    ]
    centres = [Point(x=100, y=0), Point(x=130, y=0)]
    tags = extract_opening_tags([_token("MD", 100, 20), _token("W", 130, 20)])

    _apply_tags(openings, centres, tags, walls, mm_per_px=10.0, cfg=CFG)

    assert {o.tag for o in openings} == {"MD", "W"}


def test_a_distant_tag_does_not_claim_an_opening():
    walls = [_wall()]
    openings = [SketchOpening(wall_index=0, kind="window", centre_along_px=100.0, width_px=40.0)]
    tags = extract_opening_tags([_token("MD", 100, 5000)])

    _apply_tags(openings, [Point(x=100, y=0)], tags, walls, mm_per_px=10.0, cfg=CFG)

    assert openings[0].tag == ""
    assert openings[0].source == "ink"


def test_ventilator_tag_produces_a_ventilator():
    walls = [_wall()]
    openings = [SketchOpening(wall_index=0, kind="window", centre_along_px=100.0, width_px=40.0)]
    tags = extract_opening_tags([_token("V", 100, 25)])

    _apply_tags(openings, [Point(x=100, y=0)], tags, walls, mm_per_px=10.0, cfg=CFG)

    assert openings[0].kind == "ventilator"


# --------------------------------------------------------------------------- #
# Telling the user what we could not honour
# --------------------------------------------------------------------------- #
def test_unmatched_tags_are_counted_not_set_membership():
    """Eight W tags and six windows means two are missing, not none."""
    tags = extract_opening_tags([_token("W", 10 * i, 0) for i in range(8)])
    openings = [
        SketchOpening(wall_index=0, kind="window", centre_along_px=0.0, width_px=10.0, tag="W")
        for _ in range(6)
    ]
    notes = unmatched_tag_notes(tags, openings)
    assert notes and "2 opening(s)" in notes[0]


def test_nothing_reported_when_every_tag_was_placed():
    tags = extract_opening_tags([_token("V", 0, 0)])
    openings = [
        SketchOpening(wall_index=0, kind="ventilator", centre_along_px=0.0,
                      width_px=10.0, tag="V")
    ]
    assert unmatched_tag_notes(tags, openings) == []


# --------------------------------------------------------------------------- #
# The outside-facing fallback
# --------------------------------------------------------------------------- #
def _envelope_wall() -> SketchWall:
    """An external wall, well inside the page.

    At ``y=0`` - where this fixture used to sit - the sheet's own edge is one
    probe away on the far side, and off the page reads as outdoors. So the
    fixture had outdoors on *both* sides and was only testing the one-sided
    rule by accident: the old probe reached 18 px, which was not far enough to
    notice the page edge. It is now, so the fixture has to mean what it says.
    """
    return SketchWall(a=Point(x=0, y=100), b=Point(x=400, y=100), thickness_px=12)


def _outside_mask() -> np.ndarray:
    """Everything below the wall (y > 120) is outdoors."""
    mask = np.zeros((400, 500), np.uint8)
    mask[120:, :] = 255
    return mask


def test_outside_facing_opening_becomes_a_window():
    walls = [_envelope_wall()]
    openings = [
        SketchOpening(wall_index=0, kind="door", centre_along_px=100.0,
                      width_px=40.0, confidence=0.4),
        SketchOpening(wall_index=0, kind="door", centre_along_px=300.0,
                      width_px=40.0, confidence=0.4),
    ]
    refine_openings_with_outside(openings, walls, _outside_mask(), CFG)
    assert [o.kind for o in openings] == ["window", "window"]


def test_the_strongest_swing_on_the_envelope_stays_a_door():
    """Liu et al.'s carve-out. Without it every front door becomes a window."""
    walls = [_envelope_wall()]
    openings = [
        SketchOpening(wall_index=0, kind="door", centre_along_px=100.0, width_px=40.0,
                      confidence=0.4, evidence={"swing_side_ink": 0.31}),
        SketchOpening(wall_index=0, kind="door", centre_along_px=300.0, width_px=40.0,
                      confidence=0.4, evidence={"swing_side_ink": 0.0}),
    ]
    refine_openings_with_outside(openings, walls, _outside_mask(), CFG)
    assert openings[0].kind == "door"
    assert openings[1].kind == "window"


def test_the_rule_never_overrules_a_tag():
    walls = [_envelope_wall()]
    openings = [
        SketchOpening(wall_index=0, kind="door", centre_along_px=100.0, width_px=40.0,
                      confidence=0.4, tag="MD", source="tag"),
    ]
    refine_openings_with_outside(openings, walls, _outside_mask(), CFG)
    assert openings[0].kind == "door"
    assert openings[0].source == "tag"


def test_an_internal_opening_is_left_alone():
    """Both sides indoors: the rule has nothing to say and must stay silent."""
    # A partition well inside the page, so neither probe falls off the sheet.
    walls = [_envelope_wall()]
    openings = [
        SketchOpening(wall_index=0, kind="door", centre_along_px=100.0,
                      width_px=40.0, confidence=0.4),
    ]
    refine_openings_with_outside(openings, walls, np.zeros((400, 500), np.uint8), CFG)
    assert openings[0].kind == "door"
    assert openings[0].source == "ink"
