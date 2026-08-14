"""Pure 2D geometry. No OpenCV, no IFC, no I/O - so it is trivially unit-testable.

These are the operations the brief lists under "comfort with 2D geometry":
projection, intersection, simplification, snapping and polygon predicates.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from plan2ifc.domain import Point

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Point / segment relations
# --------------------------------------------------------------------------- #
def project_point_on_segment(p: Point, a: Point, b: Point) -> tuple[Point, float, float]:
    """Project ``p`` onto segment ``ab``.

    Returns ``(foot, t, distance)`` where ``t`` is the clamped parameter in
    ``[0, 1]`` and ``distance`` is from ``p`` to the clamped foot.
    """
    ab = b - a
    denom = ab.dot(ab)
    if denom < EPS:
        return a, 0.0, p.distance_to(a)
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    foot = a + ab * t
    return foot, t, p.distance_to(foot)


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    return project_point_on_segment(p, a, b)[2]


def line_intersection(a1: Point, a2: Point, b1: Point, b2: Point) -> Point | None:
    """Intersection of two *infinite* lines. ``None`` if near-parallel.

    Used to pull two wall centrelines that nearly meet onto their exact shared
    corner, which is the mechanism behind the zero-gap guarantee.
    """
    d1 = a2 - a1
    d2 = b2 - b1
    denom = d1.cross(d2)
    if abs(denom) < 1e-7:
        return None
    t = (b1 - a1).cross(d2) / denom
    return a1 + d1 * t


def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> Point | None:
    """Proper intersection of two *finite* segments, or ``None``."""
    d1 = a2 - a1
    d2 = b2 - b1
    denom = d1.cross(d2)
    if abs(denom) < 1e-7:
        return None
    t = (b1 - a1).cross(d2) / denom
    u = (b1 - a1).cross(d1) / denom
    if -EPS <= t <= 1 + EPS and -EPS <= u <= 1 + EPS:
        return a1 + d1 * t
    return None


def angle_between_deg(u: Point, v: Point) -> float:
    """Unsigned angle in ``[0, 180]``."""
    nu, nv = u.normalised(), v.normalised()
    c = max(-1.0, min(1.0, nu.dot(nv)))
    return math.degrees(math.acos(c))


def undirected_angle_deg(u: Point, v: Point) -> float:
    """Unsigned angle in ``[0, 90]``, treating a segment and its reverse as equal."""
    a = angle_between_deg(u, v)
    return min(a, 180.0 - a)


def snap_angle_to_axes(a: Point, b: Point, tolerance_deg: float) -> tuple[Point, Point]:
    """Rotate a segment onto the nearest axis if it is within ``tolerance_deg``.

    The segment is rotated about its midpoint so its length is preserved and it
    does not drift away from the pixels it was derived from. Non-orthogonal
    walls (genuine diagonals) are returned untouched.
    """
    d = b - a
    if d.norm() < EPS:
        return a, b
    ang = math.degrees(math.atan2(d.y, d.x)) % 180.0
    for target in (0.0, 90.0):
        if abs(ang - target) <= tolerance_deg or abs(ang - target - 180.0) <= tolerance_deg:
            mid = (a + b) * 0.5
            half = d.norm() / 2.0
            sign = 1.0 if (d.x if target == 0.0 else d.y) >= 0 else -1.0
            if target == 0.0:
                return (
                    Point(x=mid.x - sign * half, y=mid.y),
                    Point(x=mid.x + sign * half, y=mid.y),
                )
            return (
                Point(x=mid.x, y=mid.y - sign * half),
                Point(x=mid.x, y=mid.y + sign * half),
            )
    return a, b


def is_axis_aligned(a: Point, b: Point, tolerance_deg: float = 1.0) -> bool:
    d = b - a
    if d.norm() < EPS:
        return False
    ang = math.degrees(math.atan2(d.y, d.x)) % 90.0
    return ang <= tolerance_deg or ang >= 90.0 - tolerance_deg


# --------------------------------------------------------------------------- #
# Polyline simplification
# --------------------------------------------------------------------------- #
def rdp(points: Sequence[Point], epsilon: float) -> list[Point]:
    """Ramer-Douglas-Peucker, iterative to avoid recursion limits on long skeletons."""
    n = len(points)
    if n < 3:
        return list(points)

    keep = [False] * n
    keep[0] = keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        max_d, index = -1.0, first
        a, b = points[first], points[last]
        for i in range(first + 1, last):
            d = point_segment_distance(points[i], a, b)
            if d > max_d:
                max_d, index = d, i
        if max_d > epsilon:
            keep[index] = True
            stack.append((first, index))
            stack.append((index, last))

    return [p for p, k in zip(points, keep) if k]


def merge_collinear(points: Sequence[Point], angle_tolerance_deg: float = 3.0) -> list[Point]:
    """Drop interior vertices whose incoming and outgoing directions agree."""
    if len(points) < 3:
        return list(points)
    out = [points[0]]
    for i in range(1, len(points) - 1):
        prev_dir = points[i] - out[-1]
        next_dir = points[i + 1] - points[i]
        if prev_dir.norm() < EPS or next_dir.norm() < EPS:
            continue
        if angle_between_deg(prev_dir, next_dir) > angle_tolerance_deg:
            out.append(points[i])
    out.append(points[-1])
    return out


def cluster_1d(values: Iterable[float], tolerance: float) -> dict[float, float]:
    """Single-linkage 1D clustering; returns ``{original: representative}``.

    Applied independently to all x and all y coordinates, this is what turns
    "seven walls that are each roughly at x=412" into "seven walls at x=412".
    Deterministic: input is sorted before clustering, and the representative is
    the cluster mean, so ordering of the input does not affect the output.
    """
    vals = sorted(set(values))
    if not vals:
        return {}
    mapping: dict[float, float] = {}
    group = [vals[0]]
    for v in vals[1:]:
        if v - group[-1] <= tolerance:
            group.append(v)
        else:
            rep = sum(group) / len(group)
            mapping.update({g: rep for g in group})
            group = [v]
    rep = sum(group) / len(group)
    mapping.update({g: rep for g in group})
    return mapping


# --------------------------------------------------------------------------- #
# Polygon predicates
# --------------------------------------------------------------------------- #
def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    """Ray casting, boundary treated as inside-ish (good enough for label tests)."""
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a.y > p.y) != (b.y > p.y):
            x_cross = (b.x - a.x) * (p.y - a.y) / (b.y - a.y + EPS) + a.x
            if p.x < x_cross:
                inside = not inside
    return inside


def polygon_perimeter(poly: Sequence[Point]) -> float:
    return sum(poly[i].distance_to(poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def bounding_box(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def rectangularity(poly: Sequence[Point]) -> float:
    """Polygon area divided by its axis-aligned bounding-box area, in ``[0, 1]``.

    Near 1.0 means the room really is a rectangle, which raises confidence in a
    printed ``12'-0" X 10'-6"`` dimension string matching that room.
    """
    from plan2ifc.domain import polygon_signed_area

    if len(poly) < 3:
        return 0.0
    x0, y0, x1, y1 = bounding_box(poly)
    bbox_area = (x1 - x0) * (y1 - y0)
    if bbox_area < EPS:
        return 0.0
    return min(1.0, abs(polygon_signed_area(poly)) / bbox_area)
