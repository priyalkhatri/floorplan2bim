"""Pixel-space intermediate representation.

Why a separate representation from :mod:`plan2ifc.domain`?

Because **scale is resolved late**. The brief's reference pipeline calibrates at
step 2, but the strongest scale evidence in an Indian builder's plan is the
``12'-0" X 10'-6"`` string printed inside each room - and you cannot match that
string to a room until you have detected rooms. So stages 1-6 work entirely in
pixels, stage 7 resolves the scale using everything learned so far, and stage 8
converts once.

The practical payoff: when a user corrects the scale in the confirm gate, only
stage 8 onwards re-runs. Re-detection is not needed, so the correction is
instant and cannot change which walls were found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from plan2ifc.domain import Point


@dataclass
class SketchWall:
    """A wall centreline in pixel space."""

    a: Point
    b: Point
    thickness_px: float
    confidence: float = 1.0
    notes: list[str] = field(default_factory=list)

    parapet_height_mm: float | None = None
    """Set when this run is a parapet rather than a wall: a short protective
    wall at a verandah's open edge, which stops at about waist height and
    carries nothing. ``None`` means an ordinary wall, extruded to the storey
    height like every other one."""

    @property
    def length_px(self) -> float:
        return self.a.distance_to(self.b)

    @property
    def direction(self) -> Point:
        return (self.b - self.a).normalised()


@dataclass
class SketchOpening:
    """A gap found in a wall run, still in pixel space."""

    wall_index: int
    kind: Literal["door", "window", "ventilator", "opening"]
    centre_along_px: float
    width_px: float
    confidence: float = 1.0
    evidence: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    tag: str = ""
    """The tag printed beside this opening on the drawing (``MD``, ``W3``, ...).

    Empty when no tag was found near enough to claim it, in which case ``kind``
    came from ink evidence and the outside-facing rule instead.
    """

    source: Literal["tag", "outside_rule", "ink"] = "ink"
    """Where ``kind`` came from, in descending order of trustworthiness."""


@dataclass
class TextToken:
    """One OCR token with its pixel bounding box."""

    text: str
    x: int
    y: int
    w: int
    h: int
    confidence: float

    @property
    def centre(self) -> Point:
        return Point(x=self.x + self.w / 2.0, y=self.y + self.h / 2.0)


@dataclass
class DimensionString:
    """A parsed ``A x B`` room dimension, normalised to millimetres."""

    raw: str
    width_mm: float
    height_mm: float
    token: TextToken
    unit: Literal["ft_in", "metric_m", "metric_mm"]

    @property
    def area_mm2(self) -> float:
        return self.width_mm * self.height_mm


@dataclass
class SketchRoom:
    """A closed free-space region in pixel space."""

    polygon: list[Point]
    area_px2: float
    tokens: list[TextToken] = field(default_factory=list)
    dimension: DimensionString | None = None
    name: str = ""
    notes: list[str] = field(default_factory=list)

    def bbox(self) -> tuple[float, float, float, float]:
        xs = [p.x for p in self.polygon]
        ys = [p.y for p in self.polygon]
        return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class PlanSketch:
    """Everything the vision + geometry stages know, before scale is applied."""

    width: int
    height: int
    walls: list[SketchWall] = field(default_factory=list)
    openings: list[SketchOpening] = field(default_factory=list)
    rooms: list[SketchRoom] = field(default_factory=list)
    stairs: list = field(default_factory=list)
    """Flights found in this plate, as :class:`~plan2ifc.pipeline.s06b_stairs.StairFlight`.

    Untyped to keep this module free of pipeline imports - ``sketch`` is the
    vocabulary the stages share, so it must not depend on any of them.
    """
    tokens: list[TextToken] = field(default_factory=list)
    dimensions: list[DimensionString] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    representation: str = "poche"
    """How the drawing draws walls: filled poche, thin lines, or ``vector``.

    ``vector`` means the geometry was read from a CAD PDF's paths rather than
    detected in pixels. Downstream that matters in exactly one place today -
    stage 7 will only apply its wall-thickness sanity check where thickness was
    *measured*, and on this path it was not merely measured but stated - but it
    is the honest label for where the numbers came from.
    """

    px_per_pt: float | None = None
    """Plate pixels per PDF point, when this plate came from a vector plot.

    ``None`` on every raster input. It exists so stage 7 can convert the plot
    ratio printed in the title block into millimetres: a PDF point is 1/72 inch
    of paper, so "1:50" plus this number is a scale with nothing measured in it.
    """

    # Masks are kept for later stages and for debug rendering. They are numpy
    # arrays and deliberately excluded from any serialisation.
    ink_mask: np.ndarray | None = None
    text_mask: np.ndarray | None = None
    wall_mask: np.ndarray | None = None
    closed_wall_mask: np.ndarray | None = None
    distance_map: np.ndarray | None = None

    def openings_of(self, wall_index: int) -> list[SketchOpening]:
        return [o for o in self.openings if o.wall_index == wall_index]
