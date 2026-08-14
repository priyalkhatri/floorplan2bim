"""Domain model for the floor-plan -> IFC pipeline.

Coordinate systems
------------------
Two spaces exist and are never mixed:

* **image space** - pixels, origin top-left, ``y`` grows downwards. Everything
  produced by the vision stages lives here.
* **model space** - millimetres, origin at the building's lower-left bounding
  corner, ``y`` grows upwards (the BIM convention). Everything from the
  vectorisation stage onwards lives here.

The single conversion happens in :mod:`plan2ifc.pipeline.s04_vectorise` using the
``ScaleEstimate`` produced by stage 2. Keeping the conversion in exactly one
place is what makes the scale correctable in the human-in-the-loop gate without
re-running the vision stages.

Every geometric object carries a ``confidence`` in ``[0, 1]``. The pipeline is
explicitly allowed to emit a low-confidence element - it is *not* allowed to
emit a high-confidence element it cannot justify. The review UI keys its
colouring off this field, which is how the system "admits where it is unsure"
instead of silently emitting a broken building.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Sequence
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


def new_id(prefix: str) -> str:
    """Fallback identifier for objects created outside the pipeline (tests, UI)."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def stable_id(prefix: str, *parts: object) -> str:
    """Content-derived identifier.

    Element ids must be **stable across re-runs**, because the whole
    human-in-the-loop design hangs off them: a ``ReviewPatch`` keys corrections
    by id, and the pipeline re-runs from scratch on every solve. With random
    ids, the user renames a room, hits solve, the room is re-detected with a new
    id, and the correction silently evaporates. (It did. That is why this
    function exists and why ``test_full_round_trip`` asserts the rename
    survives.)

    Ids are derived from **pixel-space** geometry, not model-space, and that
    choice is load-bearing: pixel geometry is produced by stages 1-6, none of
    which depend on the scale. So a user correcting the scale - the single most
    common correction - changes every millimetre coordinate in the model while
    every id stays put, and their other corrections still apply.
    """
    digest = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return f"{prefix}_{digest[:12]}"


#: An element whose ``storey_id`` is unset belongs to the building's first
#: storey. This is not a nullable foreign key by accident: models arrive from
#: three places that predate storeys - review patches, hand-built test fixtures,
#: and JSON written by an earlier version - and all three mean "the only floor
#: there is". :meth:`BuildingModel.storey_of` is the single place that resolves
#: it, so the fallback exists once rather than at every call site.
STOREY_ID_UNSET = ""


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
class Point(BaseModel):
    """A 2D point. Units depend on the containing object (px or mm)."""

    model_config = ConfigDict(frozen=True)

    x: float
    y: float

    def __add__(self, other: Point) -> Point:
        return Point(x=self.x + other.x, y=self.y + other.y)

    def __sub__(self, other: Point) -> Point:
        return Point(x=self.x - other.x, y=self.y - other.y)

    def __mul__(self, k: float) -> Point:
        return Point(x=self.x * k, y=self.y * k)

    __rmul__ = __mul__

    def dot(self, other: Point) -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: Point) -> float:
        return self.x * other.y - self.y * other.x

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def normalised(self) -> Point:
        n = self.norm()
        if n < 1e-12:
            return Point(x=0.0, y=0.0)
        return Point(x=self.x / n, y=self.y / n)

    def perp(self) -> Point:
        """90 degrees counter-clockwise."""
        return Point(x=-self.y, y=self.x)

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def rounded(self, ndigits: int = 3) -> Point:
        return Point(x=round(self.x, ndigits), y=round(self.y, ndigits))


# --------------------------------------------------------------------------- #
# Scale
# --------------------------------------------------------------------------- #
class ScaleMethod(str, Enum):
    """How a scale candidate was derived, best evidence first."""

    USER = "user"
    """Supplied through the confirm gate. Always wins."""

    DIMENSION_STRING = "dimension_string"
    """OCR'd ``10'-6" X 12'-0"`` style room dimension matched to a detected room."""

    DIMENSION_LINE = "dimension_line"
    """OCR'd number sitting on a witness/dimension line of measurable pixel length."""

    PLOT_SCALE = "plot_scale"
    """The plot ratio printed in the title block, applied to the PDF's own units.

    Only available on a vector PDF, and the best evidence there is short of the
    user. A CAD plot's point is a physical length on paper - 1/72 inch, exactly -
    so "1:50" converts it to millimetres on site with no measurement at all.
    Every other method here measures something and inherits its error; this one
    reads two numbers and multiplies. On ``Hard.pdf`` it lands within 0.34% of
    the drawing's own dimension chains.
    """

    WALL_MODULE_PRIOR = "wall_module_prior"
    """Two measured wall thicknesses matching a standard module in proportion.

    A prior, but a narrower one than the door leaf below it: it has to match a
    *pair* of values in the right ratio before it will say anything.
    """

    DOOR_WIDTH_PRIOR = "door_width_prior"
    """Median detected door opening assumed to be a 900 mm leaf."""

    FOOTPRINT_PRIOR = "footprint_prior"
    """Whole-plan extent assumed to be a typical dwelling. Last resort."""


class ScaleCandidate(BaseModel):
    """One hypothesis for the drawing's real-world scale."""

    method: ScaleMethod
    mm_per_px: float = Field(gt=0)
    confidence: float = Field(ge=0.0, le=1.0)
    support: int = Field(default=1, description="Number of independent observations.")
    detail: str = ""


class ScaleEstimate(BaseModel):
    """The chosen scale plus every rejected alternative, for auditability."""

    mm_per_px: float = Field(gt=0)
    method: ScaleMethod
    confidence: float = Field(ge=0.0, le=1.0)
    candidates: list[ScaleCandidate] = Field(default_factory=list)

    @property
    def px_per_mm(self) -> float:
        return 1.0 / self.mm_per_px


# --------------------------------------------------------------------------- #
# Building elements
# --------------------------------------------------------------------------- #
class Wall(BaseModel):
    """A wall as a centreline segment plus a thickness.

    Invariants maintained from stage 4 onwards:

    * ``start`` and ``end`` are exact copies of shared junction coordinates, so
      two walls meeting at a corner are numerically identical, not merely close.
      This is what stops the 3 cm gaps the brief calls out.
    * ``thickness_mm`` is the median local width sampled along the centreline,
      not the width at one arbitrary point.
    """

    id: str = Field(default_factory=lambda: new_id("wall"))
    start: Point
    end: Point
    thickness_mm: float = Field(gt=0)
    height_mm: float = Field(default=3000.0, gt=0)
    is_external: bool = False
    is_parapet: bool = False
    """A short protective wall at an open edge - a verandah's outward face -
    rather than masonry to the underside of the slab. It carries nothing, so it
    is written as a non-load-bearing ``PARAPET`` and its ``height_mm`` is the
    figure the drawing letters beside it rather than the storey height."""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)
    storey_id: str = STOREY_ID_UNSET

    @property
    def length_mm(self) -> float:
        return self.start.distance_to(self.end)

    @property
    def direction(self) -> Point:
        return (self.end - self.start).normalised()

    @property
    def angle_deg(self) -> float:
        d = self.end - self.start
        return math.degrees(math.atan2(d.y, d.x))

    def point_at(self, distance_mm: float) -> Point:
        return self.start + self.direction * distance_mm

    def footprint(self) -> list[Point]:
        """The wall's rectangular plan footprint (centreline extruded sideways)."""
        n = self.direction.perp() * (self.thickness_mm / 2.0)
        return [self.start + n, self.end + n, self.end - n, self.start - n]


#: ``ventilator`` is a separate kind, not a small window, because it is
#: geometrically distinct in a way the model has to carry: it sits at a high
#: sill (above door head) and is short. Collapsing it into ``window`` puts a
#: 450 mm ventilator at a 900 mm sill in the middle of a toilet wall, which is
#: visibly wrong in the 3D view and wrong in the IFC. ``opening`` is a cased
#: void with no leaf - the ``O`` tag on Indian plans.
OpeningKind = Literal["door", "window", "ventilator", "opening"]


class Opening(BaseModel):
    """A door or window, hosted *in* a wall.

    ``distance_along_mm`` is measured from ``wall.start`` to the opening's
    centre. Storing it parametrically rather than as an absolute coordinate
    means a HITL edit that moves the host wall drags its openings along
    automatically - the opening cannot detach from its wall.
    """

    id: str = Field(default_factory=lambda: new_id("opn"))
    wall_id: str
    kind: OpeningKind
    distance_along_mm: float = Field(ge=0)
    width_mm: float = Field(gt=0)
    height_mm: float = Field(gt=0)
    sill_mm: float = Field(default=0.0, ge=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)
    storey_id: str = STOREY_ID_UNSET


class LabelSource(str, Enum):
    OCR_EXACT = "ocr_exact"
    OCR_FUZZY = "ocr_fuzzy"
    LLM = "llm"
    AREA_HEURISTIC = "area_heuristic"
    USER = "user"
    UNKNOWN = "unknown"


class Space(BaseModel):
    """A room: a closed polygon in model space with a name and an area."""

    id: str = Field(default_factory=lambda: new_id("spc"))
    name: str = "Room"
    long_name: str = ""
    suggested_name: str = ""
    """A name we can offer but not justify from the drawing.

    Separate from :attr:`name` so an area-band guess reaches the review panel as
    a one-click fix without being asserted as fact in the IFC.
    """
    polygon: list[Point]
    label_source: LabelSource = LabelSource.UNKNOWN
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    ocr_text: list[str] = Field(default_factory=list)
    printed_area_m2: float | None = Field(
        default=None,
        description="Area implied by a dimension string printed inside the room, if any.",
    )
    notes: list[str] = Field(default_factory=list)
    storey_id: str = STOREY_ID_UNSET

    @property
    def area_mm2(self) -> float:
        return abs(polygon_signed_area(self.polygon))

    @property
    def area_m2(self) -> float:
        return self.area_mm2 / 1_000_000.0

    @property
    def centroid(self) -> Point:
        return polygon_centroid(self.polygon)


class Storey(BaseModel):
    """One level of the building.

    ``source`` is the honest part. A storey is either **drawn** - there was a
    plate for it and its geometry is evidence - or **replicated** from another
    plate, in which case nothing about it was observed and the only thing we
    really know is that a staircase left the floor below. The distinction has to
    survive into the IFC, because a replicated upper floor is exactly the kind of
    wrong that looks right.
    """

    id: str = Field(default_factory=lambda: stable_id("storey", 0, "Ground Floor"))
    name: str = "Ground Floor"
    elevation_mm: float = 0.0
    height_mm: float = Field(default=3000.0, gt=0)
    source: Literal["plate", "replicated"] = "plate"
    source_page: int | None = Field(
        default=None, description="Index of the input plate this storey was read from."
    )
    notes: list[str] = Field(default_factory=list)


def storey_id_for(index: int, name: str) -> str:
    """The deterministic id of the *index*-th storey.

    Storey ids feed IFC GlobalIds, so they must be stable across re-runs for the
    same reason element ids are: a re-solve that renumbers storeys would rewrite
    every GlobalId in the file and orphan any downstream reference to it.
    """
    return stable_id("storey", index, name)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
class Severity(str, Enum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class Diagnostic(BaseModel):
    """A machine-readable complaint. Rendered in the UI next to the element."""

    stage: str
    code: str
    severity: Severity = Severity.WARN
    message: str
    element_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #
class Covering(BaseModel):
    """A chajja: the projecting sunshade slab over an external opening.

    Every opening on these drawings carries one - the plan draws them as the
    dashed rectangles outside the envelope, and the modelling steps supplied
    with the plans call for them explicitly. They are the reason two tags
    sometimes sit almost on top of each other, since one chajja is often shared
    between a window and the door beside it.

    A chajja carries **no independent evidence**: nothing about it is measured.
    It is a convention applied to an opening we did detect, so it is derived at
    assembly time from that opening's width, head height and outward face rather
    than detected, and it holds a reference back to the opening it shades. If
    the opening moves under review, the chajja is rebuilt with it.
    """

    id: str = Field(default_factory=lambda: new_id("cov"))
    opening_id: str
    wall_id: str
    polygon: list[Point] = Field(min_length=3)
    """Plan outline of the slab, in model millimetres."""
    elevation_mm: float
    """Underside, above the storey datum - the opening's head height."""
    thickness_mm: float = Field(gt=0)
    notes: list[str] = Field(default_factory=list)
    storey_id: str = STOREY_ID_UNSET


class Stair(BaseModel):
    """A flight of stairs, found from the treads the drawing rules across it.

    A staircase is the one thing on these plans that is *drawn as a pattern
    rather than as an object*: a dozen parallel lines a tread apart, inside a
    pocket. Nothing else on a residential sheet looks like that, which makes it
    easy to recognise and, until it is, disastrous to leave alone - the treads
    are long straight axis-aligned runs, so the wall detector keeps them, and
    then a stair becomes a wall, its pocket becomes rooms, and the walls that
    bound those rooms survive the prune that should have removed them.

    The treads are the evidence and the count is the useful number: risers are
    what a quantity surveyor asks for, and they are countable off the drawing
    exactly. Going and rise follow from the flight's own length and the storey
    height rather than from any assumption about comfort.
    """

    id: str = Field(default_factory=lambda: new_id("stair"))
    polygon: list[Point] = Field(min_length=3)
    """Plan outline of the flight, in model millimetres."""
    tread_count: int = Field(ge=1)
    going_mm: float = Field(gt=0)
    """Tread-to-tread spacing along the direction of travel."""
    rise_mm: float = Field(gt=0)
    """Storey height divided between the risers."""
    width_mm: float = Field(gt=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)
    storey_id: str = STOREY_ID_UNSET


class BuildingModel(BaseModel):
    """The single artefact that flows from stage 4 to the IFC writer.

    Everything is in millimetres, y-up. This object round-trips to JSON, which
    is what the review UI edits and what the eval harness scores.
    """

    schema_version: Literal[1] = 1
    source_name: str = "plan"
    storeys: list[Storey] = Field(default_factory=lambda: [Storey()], min_length=1)
    """The building's levels, lowest first.

    A list even when there is one of them. Everything downstream - the writer,
    the validator, the review gate - reads this rather than a single storey, so
    that the day a second plate arrives nothing has to change shape.
    """
    scale: ScaleEstimate
    walls: list[Wall] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    spaces: list[Space] = Field(default_factory=list)
    coverings: list[Covering] = Field(default_factory=list)
    stairs: list[Stair] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    image_size_px: tuple[int, int] = (0, 0)
    image_to_model: list[float] = Field(
        default_factory=lambda: [1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        description="Row-major 2x3 affine mapping image px -> model mm. Lets the "
        "UI draw model geometry back on top of the source image.",
    )

    # -- storeys ------------------------------------------------------------ #
    @model_validator(mode="before")
    @classmethod
    def _accept_single_storey(cls, data: object) -> object:
        """Read the pre-multi-storey ``storey`` key as a one-element ``storeys``.

        Model JSON is persisted by the job store and edited by the review UI, so
        documents written before this field existed are still in flight. They are
        single-storey by construction, which makes the migration a one-liner
        rather than a schema version bump.
        """
        if isinstance(data, dict) and "storey" in data and "storeys" not in data:
            data = dict(data)
            storey = data.pop("storey")
            if storey is not None:
                data["storeys"] = [storey]
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def storey(self) -> Storey:
        """The lowest storey.

        Serialised as well as read, which is what keeps the web app's
        ``model.storey.height_mm`` working while ``storeys`` lands. Mutating it
        mutates ``storeys[0]``, so the review gate's height override still bites.
        """
        return self.storeys[0]

    def storey_by_id(self, storey_id: str) -> Storey | None:
        return next((s for s in self.storeys if s.id == storey_id), None)

    def storey_of(self, element: Wall | Opening | Space | Covering) -> Storey:
        """The storey an element sits on.

        The one place ``STOREY_ID_UNSET`` is resolved, and the one place an
        unrecognised id is absorbed. Falling back rather than raising is
        deliberate: a stale ``storey_id`` should misplace one element, not refuse
        to write the file.
        """
        if element.storey_id:
            found = self.storey_by_id(element.storey_id)
            if found is not None:
                return found
        return self.storeys[0]

    def elements_on(self, storey_id: str) -> tuple[list[Wall], list[Opening], list[Space], list[Covering]]:
        """Every element belonging to one storey, in model order."""
        return (
            [w for w in self.walls if self.storey_of(w).id == storey_id],
            [o for o in self.openings if self.storey_of(o).id == storey_id],
            [s for s in self.spaces if self.storey_of(s).id == storey_id],
            [c for c in self.coverings if self.storey_of(c).id == storey_id],
        )

    # -- queries ----------------------------------------------------------- #
    def wall_by_id(self, wall_id: str) -> Wall | None:
        return next((w for w in self.walls if w.id == wall_id), None)

    def openings_of(self, wall_id: str) -> list[Opening]:
        return [o for o in self.openings if o.wall_id == wall_id]

    @property
    def total_floor_area_m2(self) -> float:
        return sum(s.area_m2 for s in self.spaces)

    @property
    def mean_wall_confidence(self) -> float:
        return sum(w.confidence for w in self.walls) / len(self.walls) if self.walls else 0.0

    def bounds_mm(self) -> tuple[float, float, float, float]:
        pts: list[Point] = []
        for w in self.walls:
            pts.extend([w.start, w.end])
        for s in self.spaces:
            pts.extend(s.polygon)
        if not pts:
            return (0.0, 0.0, 0.0, 0.0)
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def add_diagnostic(
        self,
        stage: str,
        code: str,
        message: str,
        severity: Severity = Severity.WARN,
        element_ids: Sequence[str] = (),
    ) -> None:
        self.diagnostics.append(
            Diagnostic(
                stage=stage,
                code=code,
                severity=severity,
                message=message,
                element_ids=list(element_ids),
            )
        )


# --------------------------------------------------------------------------- #
# Polygon helpers (kept here so the domain model is self-contained)
# --------------------------------------------------------------------------- #
def polygon_signed_area(poly: Sequence[Point]) -> float:
    """Shoelace. Positive for counter-clockwise winding."""
    if len(poly) < 3:
        return 0.0
    total = 0.0
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        total += a.x * b.y - b.x * a.y
    return total / 2.0


def polygon_centroid(poly: Sequence[Point]) -> Point:
    """Area centroid, with a vertex-average fallback for degenerate polygons."""
    area = polygon_signed_area(poly)
    if abs(area) < 1e-9:
        if not poly:
            return Point(x=0.0, y=0.0)
        return Point(
            x=sum(p.x for p in poly) / len(poly),
            y=sum(p.y for p in poly) / len(poly),
        )
    cx = cy = 0.0
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        cross = a.x * b.y - b.x * a.y
        cx += (a.x + b.x) * cross
        cy += (a.y + b.y) * cross
    return Point(x=cx / (6.0 * area), y=cy / (6.0 * area))


def ensure_ccw(poly: list[Point]) -> list[Point]:
    """IFC profiles want counter-clockwise outer boundaries."""
    return poly if polygon_signed_area(poly) >= 0 else list(reversed(poly))
