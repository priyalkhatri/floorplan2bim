"""Stage 8: which side of an external wall a chajja projects from.

A sunshade needs one fact the drawing never states - which way is *out*. Stage 8
reads it off the building footprint, and the footprint is not the masonry: it is
the wall mask sealed with a morphological close, so it stands proud of the wall
face by however far the seal had to reach to bridge the gaps in it, and by
different amounts in different places.

That is what broke ``medium.pdf``. The test was "sample one point 1.5 wall
thicknesses to each side and take the one that reads outside". The seal bridged
the gap to the plot line drawn above the rear elevation, so along that stretch
the footprint ran 16 px past a wall face the probe only reached 15 px past.
Every chajja on the two side elevations cleared the boundary by a few pixels and
every one on the rear elevation fell a pixel short: eight rear windows came out
with no sunshade while their identical siblings around the corner had one.
Nothing in the model said so - it is only visible in the 3-D view.

Note that this is not the same question as ``classify_external``, which measures
from the wall's *midpoint*. A rear elevation 12 m long can sit on the boundary at
its midpoint and still have the sealed footprint standing well proud of it over
the window - so a wall is correctly external and its window still loses its
shade. How far the footprint is from any particular opening is not knowable
here, so the rule cannot depend on it. Comparing the two sides' signed distance
to the contour asks the question that does have an answer - which side is nearer
the outside - and gets it right whatever the probe reaches.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point, ScaleEstimate, ScaleMethod
from plan2ifc.pipeline import s08_assemble
from plan2ifc.sketch import PlanSketch, SketchOpening, SketchWall

CFG = PipelineSettings()
SCALE = ScaleEstimate(mm_per_px=10.0, method=ScaleMethod.USER, confidence=1.0)

#: A 400 x 300 px box. Wall 0 is the top one, and they run clockwise from there.
_CORNERS = [Point(x=100, y=100), Point(x=500, y=100), Point(x=500, y=400), Point(x=100, y=400)]
_THICKNESS = 10.0


def _box(window_on: int = 0) -> PlanSketch:
    """The box, with one window a quarter of the way along one of its walls."""
    sketch = PlanSketch(width=600, height=500)
    sketch.walls = [
        SketchWall(a=_CORNERS[i], b=_CORNERS[(i + 1) % 4], thickness_px=_THICKNESS)
        for i in range(4)
    ]
    sketch.openings = [
        SketchOpening(
            wall_index=window_on,
            kind="window",
            centre_along_px=sketch.walls[window_on].length_px * 0.25,
            width_px=40.0,
            confidence=0.9,
        )
    ]
    return sketch


def _footprint(sketch: PlanSketch, bulge_px: float) -> np.ndarray:
    """The box sealed, standing ``bulge_px`` proud of the wall over the window only.

    Proud *there* and nowhere else, which is the shape that made this bug so hard
    to see: the wall is on the boundary where ``classify_external`` measures it,
    and off the boundary where the chajja probes it.
    """
    mask = np.zeros((500, 600), np.uint8)
    cv2.rectangle(mask, (100, 100), (500, 400), 255, -1)
    if bulge_px > 0:
        opening = sketch.openings[0]
        wall = sketch.walls[opening.wall_index]
        centre = wall.a + wall.direction * opening.centre_along_px
        out = wall.direction.perp() * bulge_px
        # Whichever way perp() points, the bulge belongs on the far side from
        # the box's middle.
        if (centre + out).distance_to(Point(x=300, y=250)) < centre.distance_to(
            Point(x=300, y=250)
        ):
            out = out * -1.0
        along = wall.direction * (opening.width_px * 1.5)
        corners = [centre - along, centre + along, centre + along + out, centre - along + out]
        cv2.fillPoly(mask, [np.array([[int(p.x), int(p.y)] for p in corners], np.int32)], 255)
    return mask


def _assemble(sketch: PlanSketch, footprint: np.ndarray | None):
    return s08_assemble.assemble(sketch, SCALE, [], footprint, "box", CFG)


@pytest.mark.parametrize("bulge", [0.0, 4.0, 12.0, 40.0])
def test_a_footprint_standing_proud_of_the_wall_still_gets_a_chajja(bulge: float):
    """Past about 10 px of bulge the old point probe read inside on both sides.

    It reached 15 px from the centreline - 10 px past a face that is 5 px out -
    and said nothing rather than guess when neither side came back outside. So
    the window silently lost its sunshade. The wall is external and the drawing
    has not changed, so the answer must not change either, at any bulge.
    """
    sketch = _box()
    model, _ = _assemble(sketch, _footprint(sketch, bulge))

    assert model.walls[0].is_external, "fixture: the wall must still read external"
    assert len(model.coverings) == 1, f"no chajja over a footprint {bulge:.0f} px proud"
    assert model.coverings[0].opening_id == model.openings[0].id


@pytest.mark.parametrize("wall_index", [0, 1, 2, 3])
def test_the_chajja_projects_outwards_on_every_elevation(wall_index: int):
    """Out is away from the building, on all four sides, in model coordinates.

    The affine transform flips y, so a normal taken after it points the opposite
    way on two of these four walls - which is why the side is decided in pixel
    space. A chajja on the wrong side is a shelf in the bedroom.
    """
    sketch = _box(wall_index)
    model, _ = _assemble(sketch, _footprint(sketch, 40.0))

    assert len(model.coverings) == 1
    points = [p for wall in model.walls for p in (wall.start, wall.end)]
    middle = Point(
        x=sum(p.x for p in points) / len(points), y=sum(p.y for p in points) / len(points)
    )
    slab = model.coverings[0].polygon
    slab_centre = Point(
        x=sum(p.x for p in slab) / len(slab), y=sum(p.y for p in slab) / len(slab)
    )
    opening = model.openings[0]
    wall = next(w for w in model.walls if w.id == opening.wall_id)
    on_wall = wall.start + (wall.end - wall.start).normalised() * opening.distance_along_mm

    assert slab_centre.distance_to(middle) > on_wall.distance_to(middle)


def test_no_footprint_means_no_guess():
    """Without a footprint there is no outside, and a shelf in the bedroom is worse."""
    model, _ = _assemble(_box(), None)

    assert model.coverings == []


def test_an_internal_wall_gets_no_chajja():
    """A chajja is weather protection, and an internal opening has no weather."""
    sketch = _box()
    sketch.walls.append(
        SketchWall(a=Point(x=300, y=100), b=Point(x=300, y=400), thickness_px=_THICKNESS)
    )
    sketch.openings = [
        SketchOpening(wall_index=4, kind="window", centre_along_px=150.0, width_px=40.0)
    ]

    model, _ = _assemble(sketch, _footprint(_box(), 0.0))

    assert model.coverings == []


def test_a_cased_opening_is_a_hole_between_two_rooms():
    """``O`` on this drawing is an archway. Nothing to shade."""
    sketch = _box()
    sketch.openings[0].kind = "opening"

    model, _ = _assemble(sketch, _footprint(sketch, 0.0))

    assert model.coverings == []
