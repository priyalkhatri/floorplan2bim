"""The brief's headline topology target, as an executable invariant.

    "Walls actually join at corners and T-junctions. No 3 cm gaps.
     Every room is a closed loop."

Welding during regularisation is exact wherever it fires, but a repair that
usually fires is a heuristic. These tests pin the stronger property: after
closure, **every wall end is in exactly one of two states** - lying on another
wall at distance zero, or further from every wall than the closure radius. The
in-between state is the 3 cm gap, and it must be empty.
"""

from __future__ import annotations

import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.geometry.primitives import point_segment_distance
from plan2ifc.pipeline.s04_vectorise import enforce_junction_closure
from plan2ifc.sketch import SketchWall

CFG = PipelineSettings()


def worst_near_miss(walls: list[SketchWall], cfg: PipelineSettings = CFG) -> float:
    """Largest gap that is neither exact nor a deliberate free end."""
    worst = 0.0
    for wall in walls:
        for endpoint in (wall.a, wall.b):
            best = min(
                (
                    point_segment_distance(endpoint, other.a, other.b)
                    for other in walls
                    if other is not wall
                ),
                default=float("inf"),
            )
            if 1e-6 < best <= cfg.junction_closure_radius_px:
                worst = max(worst, best)
    return worst


def test_a_near_miss_corner_is_closed_exactly():
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=300, y=0), thickness_px=12),
        SketchWall(a=Point(x=318, y=14), b=Point(x=318, y=300), thickness_px=12),
    ]
    closed, dropped, _ = enforce_junction_closure(walls, CFG)
    assert dropped == set()
    assert worst_near_miss(closed) == 0.0


def test_a_deliberate_free_end_is_left_alone():
    """A parapet end far from anything is not a gap and must not be dragged."""
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=300, y=0), thickness_px=12),
        SketchWall(a=Point(x=0, y=0), b=Point(x=0, y=300), thickness_px=12),
        SketchWall(a=Point(x=900, y=900), b=Point(x=900, y=1200), thickness_px=12),
    ]
    closed, dropped, _ = enforce_junction_closure(walls, CFG)
    assert dropped == set()
    far = closed[2]
    assert far.a == Point(x=900, y=900)
    assert far.b == Point(x=900, y=1200)


def test_a_fragment_too_short_to_close_is_dropped_not_left_open():
    """The case that kept the check red through several attempts.

    A 16 px fragment sitting 18 px off a long wall cannot be snapped without
    collapsing to nothing, so an earlier version skipped it - and skipping left
    a permanent 140 mm violation. It is not a wall; it goes.
    """
    # Both ends within the closure radius and only ~7 px apart: snapping the
    # first end is fine, but snapping the second would leave 6 px of wall.
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=1000, y=0), thickness_px=20),
        SketchWall(a=Point(x=500, y=10), b=Point(x=506, y=14), thickness_px=8),
    ]
    closed, dropped, notes = enforce_junction_closure(walls, CFG)
    assert dropped == {1}
    assert len(closed) == 1
    assert any("too short to join" in n for n in notes)
    assert worst_near_miss(closed) == 0.0


def test_dropped_indices_are_reported_against_the_input_numbering():
    """The caller keys openings by wall index, so the mapping must survive."""
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=1000, y=0), thickness_px=20),
        SketchWall(a=Point(x=500, y=10), b=Point(x=506, y=14), thickness_px=8),
        SketchWall(a=Point(x=0, y=0), b=Point(x=0, y=600), thickness_px=20),
    ]
    closed, dropped, _ = enforce_junction_closure(walls, CFG)
    assert dropped == {1}
    # Index 2 survives and is still the vertical wall, not shifted into slot 1.
    assert closed[1].b == Point(x=0, y=600)


def test_closure_is_idempotent():
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=400, y=0), thickness_px=14),
        SketchWall(a=Point(x=413, y=11), b=Point(x=413, y=400), thickness_px=14),
        SketchWall(a=Point(x=200, y=9), b=Point(x=200, y=380), thickness_px=14),
    ]
    once, _, _ = enforce_junction_closure(walls, CFG)
    twice, dropped, _ = enforce_junction_closure(once, CFG)
    assert dropped == set()
    for before, after in zip(once, twice):
        assert before.a.distance_to(after.a) == pytest.approx(0.0, abs=1e-9)
        assert before.b.distance_to(after.b) == pytest.approx(0.0, abs=1e-9)


def test_a_tee_junction_lands_on_the_host_not_near_it():
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=600, y=0), thickness_px=16),
        SketchWall(a=Point(x=300, y=19), b=Point(x=300, y=500), thickness_px=16),
    ]
    closed, _dropped, _ = enforce_junction_closure(walls, CFG)
    assert point_segment_distance(closed[1].a, closed[0].a, closed[0].b) == pytest.approx(0.0)


def test_a_ladder_of_near_misses_all_close():
    """Several gaps at once, since closing one can open another."""
    walls = [SketchWall(a=Point(x=0, y=0), b=Point(x=1200, y=0), thickness_px=16)]
    for i in range(6):
        x = 150.0 + i * 150.0
        walls.append(
            SketchWall(a=Point(x=x, y=13 + i), b=Point(x=x + 2, y=400), thickness_px=16)
        )
    closed, _dropped, _ = enforce_junction_closure(walls, CFG)
    assert worst_near_miss(closed) == 0.0
