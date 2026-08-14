"""A staircase crossing a region divides it.

Taken off ``medium.pdf``'s entrance lobby, which comes back as one 22 m2 region
with the flight floating inside it and a labelled W.C. hidden in the strip on
the far side. The W.C. is 650 mm wide and the drawing gives it no wall of its
own - the stair *is* the division - so no wall detector will ever cut it, and
nothing else in the pipeline can.
"""

from __future__ import annotations

from dataclasses import dataclass

from plan2ifc.domain import Point
from plan2ifc.pipeline import s06_rooms
from plan2ifc.sketch import PlanSketch, SketchRoom, TextToken

MM_PER_PX = 14.4


@dataclass
class _Flight:
    bbox: tuple[float, float, float, float]


def _region(x0, y0, x1, y1, tokens=()) -> SketchRoom:
    room = SketchRoom(
        polygon=[Point(x=x0, y=y0), Point(x=x1, y=y0),
                 Point(x=x1, y=y1), Point(x=x0, y=y1)],
        area_px2=(x1 - x0) * (y1 - y0),
    )
    room.tokens = list(tokens)
    return room


def _sketch(rooms, flights) -> PlanSketch:
    sketch = PlanSketch(width=1600, height=2400)
    sketch.rooms = rooms
    sketch.stairs = flights
    return sketch


def test_a_flight_crossing_a_region_splits_it_at_its_own_edges():
    word = TextToken(text="TOILET", x=1190, y=2130, w=20, h=40, confidence=95.0)
    sketch = _sketch(
        [_region(404, 2074, 1218, 2211, [word])],
        [_Flight((929, 2074, 1177, 2211))],
    )

    note = s06_rooms.split_regions_at_stairs(sketch, MM_PER_PX)

    assert "Split 1 region" in note
    assert len(sketch.rooms) == 2
    lobby, wc = sorted(sketch.rooms, key=lambda r: -r.area_px2)
    assert lobby.bbox() == (404.0, 2074.0, 929.0, 2211.0)
    assert wc.bbox() == (1177.0, 2074.0, 1218.0, 2211.0)
    # The label goes with the piece it was printed in.
    assert [t.text for t in wc.tokens] == ["TOILET"]
    assert lobby.tokens == []


def test_a_flight_that_stops_short_leaves_one_room():
    """Floor that joins round the end of a flight is one space - a stair in a hall."""
    sketch = _sketch(
        [_region(404, 2074, 1218, 2211)],
        [_Flight((929, 2074, 1177, 2160))],
    )

    assert s06_rooms.split_regions_at_stairs(sketch, MM_PER_PX) == ""
    assert len(sketch.rooms) == 1


def test_a_flight_against_one_edge_leaves_one_room():
    """Nothing on the far side means nothing to separate."""
    sketch = _sketch(
        [_region(404, 2074, 1218, 2211)],
        [_Flight((1000, 2074, 1218, 2211))],
    )

    assert s06_rooms.split_regions_at_stairs(sketch, MM_PER_PX) == ""
    assert len(sketch.rooms) == 1


def test_a_plate_with_no_stair_is_untouched():
    sketch = _sketch([_region(404, 2074, 1218, 2211)], [])
    assert s06_rooms.split_regions_at_stairs(sketch, MM_PER_PX) == ""


# --------------------------------------------------------------------------- #
# A flight drawn at annotation weight
# --------------------------------------------------------------------------- #
def _drawing_with_a_stair(tread_weight: int, wall_weight: int = 14):
    """A room with thick poché walls and a flight ruled across the front of it."""
    import numpy as np

    ink = np.zeros((600, 600), np.uint8)
    ink[60:60 + wall_weight, 60:540] = 255          # four poché walls
    ink[380 - wall_weight:380, 60:540] = 255
    ink[60:380, 60:60 + wall_weight] = 255
    ink[60:380, 540 - wall_weight:540] = 255
    # Nine treads across the front, plus the two stringers that close them.
    ink[420:420 + tread_weight, 100:460] = 255
    ink[540 - tread_weight:540, 100:460] = 255
    for x in range(100, 461, 40):
        ink[420:540, x:x + tread_weight] = 255
    return ink


def test_a_flight_ruled_at_annotation_weight_is_still_a_staircase():
    """On a poché drawing the treads never reach the wall mask.

    Which is why ``simple.pdf``'s entrance stair - nine treads in plain sight at
    the front of the building - was missing from the model entirely: the flight
    detector ran on the wall mask, and the thickness filter had already thrown
    the treads away as annotation.
    """
    from plan2ifc.config import PipelineSettings
    from plan2ifc.pipeline.s03_walls import detect_walls

    result = detect_walls(_drawing_with_a_stair(tread_weight=2), PipelineSettings())

    assert result.representation == "poche"
    assert len(result.stairs) == 1
    flight = result.stairs[0]
    assert flight.tread_count >= 6
    assert flight.going_px == 40.0
    # Recognition only: nothing was taken out of the walls to find it.
    assert result.wall_mask.sum() > 0


def test_a_drawing_with_no_flight_reports_none():
    import numpy as np

    from plan2ifc.config import PipelineSettings
    from plan2ifc.pipeline.s03_walls import detect_walls

    ink = np.zeros((600, 600), np.uint8)
    ink[60:74, 60:540] = 255
    ink[366:380, 60:540] = 255
    ink[60:380, 60:74] = 255
    ink[60:380, 526:540] = 255

    result = detect_walls(ink, PipelineSettings())

    assert result.stairs == []
