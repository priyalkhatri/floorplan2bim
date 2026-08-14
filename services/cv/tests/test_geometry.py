"""Unit tests for the pure geometry layer.

These are the cheapest tests in the repo and they guard the invariants the whole
pipeline rests on: that snapping preserves length, that clustering is
order-independent, and that welding produces *identical* coordinates rather than
merely close ones.
"""

from __future__ import annotations

import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point, ensure_ccw, polygon_signed_area
from plan2ifc.geometry.primitives import (
    cluster_1d,
    line_intersection,
    point_segment_distance,
    rdp,
    rectangularity,
    snap_angle_to_axes,
    undirected_angle_deg,
)
from plan2ifc.pipeline.s04_vectorise import _regularise, _weld_endpoints
from plan2ifc.sketch import SketchWall

CFG = PipelineSettings()


def test_rdp_keeps_endpoints_and_removes_collinear_noise():
    points = [Point(x=float(i), y=0.05 * ((-1) ** i)) for i in range(50)]
    simplified = rdp(points, epsilon=0.5)
    assert simplified[0] == points[0]
    assert simplified[-1] == points[-1]
    assert len(simplified) == 2


def test_rdp_preserves_a_genuine_corner():
    points = [Point(x=0, y=0), Point(x=5, y=0), Point(x=10, y=0), Point(x=10, y=10)]
    simplified = rdp(points, epsilon=0.5)
    assert Point(x=10, y=0) in simplified


def test_snap_preserves_length_and_midpoint():
    a, b = Point(x=0, y=0), Point(x=100, y=6)  # 3.4 degrees off horizontal
    sa, sb = snap_angle_to_axes(a, b, tolerance_deg=8.0)
    assert sa.y == pytest.approx(sb.y)  # now horizontal
    assert sa.distance_to(sb) == pytest.approx(a.distance_to(b), rel=1e-9)
    assert (sa.x + sb.x) / 2 == pytest.approx((a.x + b.x) / 2)
    assert (sa.y + sb.y) / 2 == pytest.approx((a.y + b.y) / 2)


def test_snap_leaves_genuine_diagonals_alone():
    a, b = Point(x=0, y=0), Point(x=100, y=100)
    sa, sb = snap_angle_to_axes(a, b, tolerance_deg=8.0)
    assert (sa, sb) == (a, b)


def test_cluster_is_order_independent():
    values = [10.0, 10.4, 10.9, 40.0, 40.3]
    forward = cluster_1d(values, tolerance=1.0)
    backward = cluster_1d(list(reversed(values)), tolerance=1.0)
    assert forward == backward
    assert len({forward[v] for v in (10.0, 10.4, 10.9)}) == 1
    assert forward[10.0] != forward[40.0]


def test_line_intersection_and_parallel_case():
    hit = line_intersection(
        Point(x=0, y=0), Point(x=10, y=0), Point(x=5, y=-5), Point(x=5, y=5)
    )
    assert hit is not None
    assert (hit.x, hit.y) == pytest.approx((5.0, 0.0))
    assert line_intersection(
        Point(x=0, y=0), Point(x=10, y=0), Point(x=0, y=1), Point(x=10, y=1)
    ) is None


def test_welding_produces_identical_coordinates_not_merely_close():
    """The zero-gap guarantee: two walls meeting at a corner share exact floats."""
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=100, y=0), thickness_px=10),
        SketchWall(a=Point(x=103, y=4), b=Point(x=103, y=100), thickness_px=10),
    ]
    welded, count = _weld_endpoints(walls, CFG)
    assert count >= 1
    corner_a = welded[0].b
    corner_b = welded[1].a
    assert corner_a.x == corner_b.x
    assert corner_a.y == corner_b.y


def test_regularise_is_idempotent():
    """A second pass must not move anything, or the fixed point does not exist."""
    walls = [
        SketchWall(a=Point(x=0, y=0), b=Point(x=200, y=5), thickness_px=12),
        SketchWall(a=Point(x=201, y=3), b=Point(x=198, y=150), thickness_px=12),
        SketchWall(a=Point(x=0, y=1), b=Point(x=2, y=151), thickness_px=12),
    ]
    once, _ = _regularise(walls, CFG)
    twice, _ = _regularise(once, CFG)
    for before, after in zip(once, twice):
        assert before.a.distance_to(after.a) < 1e-6
        assert before.b.distance_to(after.b) < 1e-6


def test_polygon_area_and_winding():
    square = [Point(x=0, y=0), Point(x=10, y=0), Point(x=10, y=10), Point(x=0, y=10)]
    assert polygon_signed_area(square) == pytest.approx(100.0)
    assert polygon_signed_area(list(reversed(square))) == pytest.approx(-100.0)
    assert polygon_signed_area(ensure_ccw(list(reversed(square)))) > 0


def test_rectangularity():
    square = [Point(x=0, y=0), Point(x=10, y=0), Point(x=10, y=10), Point(x=0, y=10)]
    assert rectangularity(square) == pytest.approx(1.0)
    ell = [
        Point(x=0, y=0), Point(x=10, y=0), Point(x=10, y=5),
        Point(x=5, y=5), Point(x=5, y=10), Point(x=0, y=10),
    ]
    assert rectangularity(ell) == pytest.approx(0.75)


def test_point_segment_distance_clamps_to_endpoints():
    a, b = Point(x=0, y=0), Point(x=10, y=0)
    assert point_segment_distance(Point(x=5, y=3), a, b) == pytest.approx(3.0)
    assert point_segment_distance(Point(x=-4, y=0), a, b) == pytest.approx(4.0)


def test_undirected_angle_treats_reversed_segments_as_equal():
    u = Point(x=1, y=0)
    assert undirected_angle_deg(u, Point(x=-1, y=0)) == pytest.approx(0.0, abs=1e-6)
    assert undirected_angle_deg(u, Point(x=0, y=1)) == pytest.approx(90.0)
