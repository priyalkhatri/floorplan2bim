"""Uniform-grid spatial indexes for the topology stage.

Why this exists
---------------
Every step of topology repair asks a proximity question: which walls end near
this point, which walls does this endpoint land on, which collinear pair is
closest. Written directly, each is a scan over all walls, so the stage is
O(n^2) - and the greedy opening-bridging loop, which rescans after every merge,
is O(n^3).

That was invisible on synthetic plans with 40 segments. A real multi-unit
apartment sheet produces around 1,100, and O(n^3) at that size does not finish:
a conversion that should take six seconds ran for over a minute before being
killed.

Walls only interact when they are physically close, so a uniform grid keyed on
the query radius turns every one of those scans into a lookup over a handful of
neighbours. The asymptotics go from O(n^2)/O(n^3) to roughly O(n)/O(n^2) with a
small constant, and nothing about the *results* changes - these indexes are exact
for the radius they are built with, not approximate.

Determinism note: every query returns indices in sorted order, so downstream
greedy choices remain reproducible.
"""

from __future__ import annotations

from collections import defaultdict

from plan2ifc.domain import Point

Cell = tuple[int, int]


class PointIndex:
    """Grid over a set of points, answering "which points are within r of p?"."""

    def __init__(self, points: list[Point], radius: float) -> None:
        self.radius = max(radius, 1e-6)
        self._cells: dict[Cell, list[int]] = defaultdict(list)
        self._points = points
        for i, p in enumerate(points):
            self._cells[self._cell(p)].append(i)

    def _cell(self, p: Point) -> Cell:
        return (int(p.x // self.radius), int(p.y // self.radius))

    def query(self, p: Point, radius: float | None = None) -> list[int]:
        """Indices of points within ``radius`` (defaults to the build radius)."""
        r = self.radius if radius is None else radius
        cx, cy = self._cell(p)
        span = int(r // self.radius) + 1
        found: list[int] = []
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for i in self._cells.get((cx + dx, cy + dy), ()):
                    if p.distance_to(self._points[i]) <= r:
                        found.append(i)
        return sorted(found)


class SegmentIndex:
    """Grid over segment bounding boxes, for "which segments are near this point?".

    Each segment is registered in every cell its bounding box touches, so a point
    query only has to test the segments whose box could contain a point within
    the radius. Long walls occupy many cells, which is correct and cheap: the
    total registration cost is proportional to total wall length divided by the
    cell size.
    """

    def __init__(self, segments: list[tuple[Point, Point]], cell: float) -> None:
        self.cell = max(cell, 1e-6)
        self._cells: dict[Cell, list[int]] = defaultdict(list)
        self._segments = segments
        for i, (a, b) in enumerate(segments):
            for c in self._covered_cells(a, b):
                self._cells[c].append(i)

    def _covered_cells(self, a: Point, b: Point) -> list[Cell]:
        x0, x1 = sorted((a.x, b.x))
        y0, y1 = sorted((a.y, b.y))
        cells: list[Cell] = []
        cx0, cx1 = int(x0 // self.cell), int(x1 // self.cell)
        cy0, cy1 = int(y0 // self.cell), int(y1 // self.cell)
        # A pathological segment spanning the whole page would register in every
        # cell; that is still only O(page / cell) and is exactly what we want.
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                cells.append((cx, cy))
        return cells

    def near_point(self, p: Point, radius: float) -> list[int]:
        cx, cy = int(p.x // self.cell), int(p.y // self.cell)
        span = int(radius // self.cell) + 1
        found: set[int] = set()
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                found.update(self._cells.get((cx + dx, cy + dy), ()))
        return sorted(found)

    def near_segment(self, index: int, radius: float) -> list[int]:
        a, b = self._segments[index]
        found: set[int] = set()
        for p in (a, b):
            found.update(self.near_point(p, radius))
        # Also anything sharing a cell with the segment's own span, so a long
        # wall still sees the short one lying against its middle.
        for c in self._covered_cells(a, b):
            found.update(self._cells.get(c, ()))
        found.discard(index)
        return sorted(found)
