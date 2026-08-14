"""Stage 1v - Read a CAD PDF as geometry instead of as a picture.

Why this stage exists
---------------------
``Hard.pdf`` is not a scan and not a raster export. It is 24,542 path objects
with exact coordinates, no text layer and no images: a CAD plot. Every number
the rest of the pipeline works to *recover* - where a wall face is, how thick
the masonry is, how wide an opening is - is already in the file to five decimal
places.

Rasterising it and re-detecting with morphology threw all of that away, and the
result was the worst of the three real plans: 11 rooms against ~40, one 226 m2
blob, and a footprint covering 87% of the page. Both causes were measured
(``docs/REAL_PLANS.md``) and neither is a tuning problem:

1. the outer dimension chain is a closed loop of ink enclosing the whole sheet,
   so the sealed footprint is the page rather than the building;
2. at 28.75 m across 2400 px the drawing is ~12 mm/px, so a 110 mm partition is
   9 px and a 50 mm annotation line is 4 px - too little separation for the
   thickness logic the rest of the pipeline rests on.

Reading the paths makes both disappear. The dimension chain is *a different
colour from the walls*, so it is never in the geometry to begin with; and
resolution stops being a variable because the geometry is no longer sampled.

What this stage does *not* do
-----------------------------
It does not replace OCR. There is no text layer - the lettering is drawn as
filled glyph outlines - so room names and dimension strings still have to be
read off a raster, exactly as before. What changes is that the raster can be
rendered at whatever resolution the OCR wants, because nothing downstream is
measuring it any more.

It also does not hardcode this sheet's colours. Red-is-walls is true of this
drawing and of nothing in general; the next office's CAD standard will differ.
Every layer role here is *derived* from a property that is true of the thing
regardless of its colour - a wall layer is the one whose parallel faces pair
into two or three tight thickness classes, glazing is drawn as evenly spaced
parallel runs inside those pairs' gaps, a door is an arc anchored in a gap. The
colours of ``Hard.pdf`` appear once in this repository, in
``tests/test_vector_ingest.py``, as the answer the derivation has to reach.

Coordinate frames
-----------------
Three, and they must not be confused:

* **PDF points**, origin bottom-left, y up. What the file stores.
* **Plate pixels**, origin top-left, y down. What :mod:`plan2ifc.sketch` means
  by a coordinate, what the web overlay draws on, and what every stage from 6
  onwards reads. The conversion is a scale and a y-flip, both exact.
* **Millimetres**, resolved in stage 7 and applied in stage 8, unchanged.

Geometry is carried in *float* plate pixels. The raster resolution therefore
bounds only the masks - which are painted from the exact coordinates, so they
are clean by construction - and never the wall centrelines themselves.
"""

from __future__ import annotations

import collections
import ctypes
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point, ScaleCandidate, ScaleMethod
from plan2ifc.sketch import SketchOpening, SketchWall

# --------------------------------------------------------------------------- #
# Reading the file
# --------------------------------------------------------------------------- #

#: pdfium's path-segment type codes.
_SEG_LINE = 0
_SEG_BEZIER = 1
_SEG_MOVE = 2

#: pdfium's page-object type codes.
_OBJ_PATH = 2

#: Subdivisions per cubic bezier. A door swing arc is already flattened to
#: polylines in ``Hard.pdf`` - there is not one bezier in the file - but a CAD
#: plot from another writer will emit real curves, and an arc is only ever
#: needed here to within a millimetre or two: it is evidence that a gap is a
#: door, not a dimension anybody builds from.
_BEZIER_STEPS = 8

#: A coordinate is on-axis when it moves by less than this many points off it.
#: CAD output is exact, so this is a float-noise tolerance and nothing more -
#: measured on ``Hard.pdf``, every one of the 531 wall segments is axis-aligned
#: to better than 1e-4 pt. It is deliberately not a "nearly horizontal" slop:
#: admitting a 0.5 degree line would admit the dimension witness lines.
_AXIS_TOL_PT = 1e-3


@dataclass(frozen=True)
class Segment:
    """One straight run of a path, in plate pixels.

    ``colour`` is the source layer. It carries no meaning here - it is an
    identity, used to group segments that were drawn together, in the same way
    a DXF layer name would be. The meaning is assigned by :func:`classify_layers`
    from what the group turns out to be.
    """

    x0: float
    y0: float
    x1: float
    y1: float
    colour: tuple[int, int, int]

    @property
    def horizontal(self) -> bool:
        return abs(self.y1 - self.y0) < self._tol and abs(self.x1 - self.x0) >= self._tol

    @property
    def vertical(self) -> bool:
        return abs(self.x1 - self.x0) < self._tol and abs(self.y1 - self.y0) >= self._tol

    @property
    def _tol(self) -> float:
        return _AXIS_TOL_PT

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)


@dataclass
class Layer:
    """Every segment drawn in one colour, plus what it measures.

    The measurements are the whole point: they are what :func:`classify_layers`
    decides a role from, and they are all reported in the stage notes so a wrong
    call can be seen rather than guessed at.
    """

    colour: tuple[int, int, int]
    segments: list[Segment] = field(default_factory=list)
    role: str = "annotation"

    @property
    def total_length(self) -> float:
        return sum(s.length for s in self.segments)

    @property
    def axis_fraction(self) -> float:
        """Fraction of drawn length lying exactly on an axis.

        A wall layer is ~1.0. A door layer is ~0.1 (the leaf is on-axis, the arc
        is not). A dimension layer sits between, because witness lines are
        on-axis and arrowheads are not.
        """
        total = self.total_length
        if total <= 0:
            return 0.0
        on_axis = sum(s.length for s in self.segments if s.horizontal or s.vertical)
        return on_axis / total

    def bbox(self) -> tuple[float, float, float, float]:
        xs = [c for s in self.segments for c in (s.x0, s.x1)]
        ys = [c for s in self.segments for c in (s.y0, s.y1)]
        if not xs:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class VectorPage:
    """One PDF page read as geometry, in plate pixels."""

    layers: dict[tuple[int, int, int], Layer]
    width_px: int
    height_px: int
    px_per_pt: float
    page_width_pt: float
    page_height_pt: float
    object_count: int
    notes: list[str] = field(default_factory=list)

    @property
    def segments(self) -> list[Segment]:
        return [s for layer in self.layers.values() for s in layer.segments]

    def layer_with_role(self, role: str) -> Layer | None:
        for layer in self.layers.values():
            if layer.role == role:
                return layer
        return None


def read_vector_page(
    path: Path, page_index: int, px_per_pt: float, cfg: PipelineSettings
) -> VectorPage | None:
    """Read one page's path objects, or ``None`` if the page has no usable ones.

    Returning ``None`` rather than raising is deliberate: a PDF that turns out
    to be a scan is the normal case, not an error, and the caller's response is
    simply to carry on down the raster path.
    """
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as raw
    except ImportError:  # pragma: no cover - dependency is declared for [pdf]
        return None

    doc = pdfium.PdfDocument(path)
    if not 0 <= page_index < len(doc):
        return None
    page = doc[page_index]
    page_w, page_h = page.get_size()
    crop_left, crop_top = _crop_origin(page, page_w, page_h)

    count = raw.FPDFPage_CountObjects(page)
    if count < cfg.vector_min_path_objects:
        return None

    layers: dict[tuple[int, int, int], Layer] = {}
    paths_seen = 0

    for index in range(count):
        obj = raw.FPDFPage_GetObject(page, index)
        if raw.FPDFPageObj_GetType(obj) != _OBJ_PATH:
            continue
        paths_seen += 1

        colour = _object_colour(raw, obj)
        if colour is None:
            continue
        matrix = _object_matrix(raw, obj)
        layer = layers.get(colour)
        if layer is None:
            layer = layers[colour] = Layer(colour=colour)

        for x0, y0, x1, y1 in _object_segments(raw, obj, matrix, _BEZIER_STEPS):
            # Two changes of frame at once, and they must both happen here.
            #
            # The origin moves to the crop box, because that is the rectangle
            # pdfium *renders* and therefore the rectangle every pixel coordinate
            # in this codebase is measured from. Path coordinates are in the
            # page's own user space, which starts at the media box.
            #
            # Then y flips: PDF y is up from the bottom, every pixel frame here is
            # down from the top.
            layer.segments.append(
                Segment(
                    x0=(x0 - crop_left) * px_per_pt,
                    y0=(crop_top - y0) * px_per_pt,
                    x1=(x1 - crop_left) * px_per_pt,
                    y1=(crop_top - y1) * px_per_pt,
                    colour=colour,
                )
            )

    if not layers:
        return None

    return VectorPage(
        layers=layers,
        width_px=int(round(page_w * px_per_pt)),
        height_px=int(round(page_h * px_per_pt)),
        px_per_pt=px_per_pt,
        page_width_pt=page_w,
        page_height_pt=page_h,
        object_count=paths_seen,
    )


def _crop_origin(page, page_w: float, page_h: float) -> tuple[float, float]:
    """The crop box's left edge and top edge, in the page's own user space.

    A PDF page has two rectangles and they are routinely not the same one. Path
    coordinates are in user space, which is anchored at the **media** box; what a
    renderer hands back is the **crop** box, and every pixel coordinate in this
    codebase is measured from the top-left of that. ``Hard.pdf``'s media box is
    2384 x 1684 pt and its crop box is 1935 x 1447 pt at (77.0, 89.8), so reading
    the paths without this put the whole building 159 px right and 186 px up of
    the drawing it was rendered from - 1.4 m of it, at this sheet's scale.

    Nothing measured *inside* the geometry noticed, because a translation is not
    a distortion: the walls were the right lengths and the right thicknesses in
    the wrong place. What noticed was everything that has to meet the raster.
    Room names, dimension strings and opening tags are all read by OCR off the
    rendering, so every one of them was attributed to whatever room sits 1.4 m
    up and to the left of the room it labels.

    Falls back to the media-box origin when the crop box cannot be read, which
    is the same thing on the overwhelming majority of files - crop and media
    coincide - and is what this did before.
    """
    try:
        left, bottom, right, top = page.get_cropbox()
    except Exception:
        return (0.0, page_h)
    # A crop box that does not describe the page we were handed is not one we can
    # correct by; the rendered size is the authority on which rectangle was used.
    if (
        None in (left, bottom, right, top)
        or abs((right - left) - page_w) > 1.0
        or abs((top - bottom) - page_h) > 1.0
    ):
        return (0.0, page_h)
    return (float(left), float(top))


def _object_colour(raw, obj) -> tuple[int, int, int] | None:
    """Stroke colour, falling back to fill.

    Stroke first because a plotted CAD drawing is strokes: the pen colour is the
    layer. Fill is the fallback for the filled shapes a plot does carry - a door
    leaf, a glyph outline, a solid arrowhead - and those are annotation or
    symbols either way, so getting one of them slightly wrong costs nothing.
    """
    for getter in (raw.FPDFPageObj_GetStrokeColor, raw.FPDFPageObj_GetFillColor):
        r, g, b, a = (ctypes.c_uint() for _ in range(4))
        if getter(obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)):
            if a.value == 0:
                continue
            return (r.value, g.value, b.value)
    return None


def _object_matrix(raw, obj) -> tuple[float, float, float, float, float, float]:
    """The object's own transform, identity when it has none.

    All 24,542 objects in ``Hard.pdf`` are identity, so this looks like dead
    code on that file. It is not: a plot assembled from blocks - which is what
    a title block, a north arrow or a repeated furniture symbol usually is -
    carries the block's placement here, and ignoring it puts the geometry
    thousands of points off the page. The first probe of this file did exactly
    that and reported an annotation bbox running to x = -11293.
    """
    matrix = raw.FS_MATRIX()
    if raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(matrix)):
        return (matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f)
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _object_segments(raw, obj, matrix, bezier_steps: int):
    """Yield ``(x0, y0, x1, y1)`` in page points, beziers flattened."""
    a, b, c, d, e, f = matrix

    def transform(px: float, py: float) -> tuple[float, float]:
        return (a * px + c * py + e, b * px + d * py + f)

    count = raw.FPDFPath_CountSegments(obj)
    if count <= 0:
        return
    previous: tuple[float, float] | None = None
    control: list[tuple[float, float]] = []
    for index in range(count):
        segment = raw.FPDFPath_GetPathSegment(obj, index)
        if not segment:
            continue
        x, y = ctypes.c_float(), ctypes.c_float()
        if not raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y)):
            continue
        point = transform(x.value, y.value)
        kind = raw.FPDFPathSegment_GetType(segment)

        if kind == _SEG_MOVE:
            previous, control = point, []
            continue
        if kind == _SEG_LINE:
            if previous is not None:
                yield (previous[0], previous[1], point[0], point[1])
            previous, control = point, []
            continue
        if kind == _SEG_BEZIER:
            control.append(point)
            if len(control) == 3 and previous is not None:
                for start, end in _flatten_bezier(previous, *control, bezier_steps):
                    yield (start[0], start[1], end[0], end[1])
                previous, control = control[2], []
            continue


def _flatten_bezier(p0, p1, p2, p3, steps: int):
    previous = p0
    for step in range(1, steps + 1):
        t = step / steps
        u = 1.0 - t
        point = (
            u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0],
            u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1],
        )
        yield previous, point
        previous = point


# --------------------------------------------------------------------------- #
# Face runs - the shared primitive
# --------------------------------------------------------------------------- #


@dataclass
class FaceRun:
    """A maximal collinear run of one layer's segments on one axis.

    A wall face arrives cut into pieces: at every junction, at every opening
    reveal, and wherever the draughtsman happened to release the mouse. Merging
    them back into maximal runs before pairing is what makes the pairing see a
    wall rather than the fragments of one.
    """

    coord: float
    """x for a vertical run, y for a horizontal one."""

    start: float
    end: float
    horizontal: bool

    @property
    def length(self) -> float:
        return self.end - self.start


def merge_face_runs(
    segments: list[Segment], horizontal: bool, tol_px: float, join_px: float
) -> list[FaceRun]:
    """Collinear segments on one axis, merged into maximal runs.

    ``join_px`` closes the hairline break CAD writers leave where two collinear
    entities meet. It must stay far below an opening: a doorway is bridged by
    the *opening* logic, which knows what it is doing, and closing one here
    would delete it silently.
    """
    buckets: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
    for segment in segments:
        if horizontal and not segment.horizontal:
            continue
        if not horizontal and not segment.vertical:
            continue
        if horizontal:
            coord = (segment.y0 + segment.y1) / 2.0
            lo, hi = sorted((segment.x0, segment.x1))
        else:
            coord = (segment.x0 + segment.x1) / 2.0
            lo, hi = sorted((segment.y0, segment.y1))
        buckets[int(round(coord / tol_px))].append((lo, hi))

    runs: list[FaceRun] = []
    for key, spans in buckets.items():
        coord = key * tol_px
        spans.sort()
        current_lo, current_hi = spans[0]
        for lo, hi in spans[1:]:
            if lo <= current_hi + join_px:
                current_hi = max(current_hi, hi)
            else:
                runs.append(FaceRun(coord, current_lo, current_hi, horizontal))
                current_lo, current_hi = lo, hi
        runs.append(FaceRun(coord, current_lo, current_hi, horizontal))
    return runs


@dataclass
class FacePair:
    """Two parallel face runs with masonry between them: one wall body."""

    horizontal: bool
    centre: float
    """The centreline's off-axis coordinate."""

    start: float
    end: float
    thickness: float

    @property
    def length(self) -> float:
        return self.end - self.start


def pair_faces(
    runs: list[FaceRun],
    min_thickness_px: float,
    max_thickness_px: float,
    min_overlap_ratio: float,
) -> list[FacePair]:
    """Pair parallel runs into wall bodies.

    Two guards, both found by getting them wrong first:

    * **A third face between the pair disqualifies it.** Without this, the two
      outer faces of a back-to-back pair of walls pair with each other and
      report one wall of twice the thickness straddling the party line.
    * **The overlap must exceed the separation by ``min_overlap_ratio``.**
      A wall's *end cap* is a segment perpendicular to its faces and exactly one
      thickness long, so it is parallel to the faces of any wall it butts into
      and sits a plausible thickness away from them. Measured on ``Hard.pdf``,
      dropping this guard invents 84 walls, every one of them exactly one
      thickness long. A real wall is many times longer than it is thick; a cap
      is exactly as long as the wall is thick, so the ratio separates them
      cleanly and without a length constant that would have to know the scale.
    """
    by_axis = collections.defaultdict(list)
    for run in runs:
        by_axis[run.horizontal].append(run)

    pairs: list[FacePair] = []
    for horizontal, group in by_axis.items():
        group.sort(key=lambda r: (r.coord, r.start))
        coords = sorted({r.coord for r in group})
        for index, coord in enumerate(coords):
            near = [r for r in group if r.coord == coord]
            for other_coord in coords[index + 1 :]:
                separation = other_coord - coord
                if separation < min_thickness_px:
                    continue
                if separation > max_thickness_px:
                    break
                far = [r for r in group if r.coord == other_coord]
                between = [c for c in coords if coord < c < other_coord]
                for a in near:
                    for b in far:
                        start = max(a.start, b.start)
                        end = min(a.end, b.end)
                        overlap = end - start
                        if overlap < separation * min_overlap_ratio:
                            continue
                        if _face_between(group, between, start, end):
                            continue
                        pairs.append(
                            FacePair(
                                horizontal=horizontal,
                                centre=(coord + other_coord) / 2.0,
                                start=start,
                                end=end,
                                thickness=separation,
                            )
                        )
    return pairs


def _face_between(group: list[FaceRun], between: list[float], start: float, end: float) -> bool:
    """True when another face of the same orientation runs through the strip."""
    if not between:
        return False
    span = end - start
    for run in group:
        if run.coord not in between:
            continue
        covered = min(run.end, end) - max(run.start, start)
        if covered > 0.5 * span:
            return True
    return False


def class_tolerance(value: float, tol_px: float) -> float:
    """How far a measurement may sit from a class centre and still belong to it.

    Absolute *and* relative, because the two errors have different sources. The
    absolute leg is float noise in the file, which does not grow with the value;
    the relative leg covers a draughtsman drawing the same wall type at 154.9 and
    155.1, which does. Using only the absolute leg is what fragmented Hard.pdf's
    155 mm class into three - 8.70, 8.75 and 8.80 pt - and a class that has
    fragmented is worse than no class at all: it breaks every wall chain keyed on
    it, which breaks the openings, which floods the rooms together.
    """
    return max(3.0 * tol_px, 0.02 * abs(value))


def cluster_values(
    samples: list[tuple[float, float]], tol_px: float, max_gap: float | None = None
) -> list[tuple[float, float]]:
    """Weighted 1-D clustering. Returns ``(centre, weight)`` per cluster.

    Single-link on a sorted list, which is the right linkage here: the classes
    are separated by 40% of their own size and the members of one are separated
    by float noise, so there is no ambiguity for a cleverer method to resolve.

    ``max_gap`` overrides the default link distance and is required whenever the
    samples are **positions** rather than sizes. The default is
    :func:`class_tolerance`, which is 2% of the value - the right allowance for a
    draughtsman drawing the same 155 mm wall at 154.9 and 155.1, and a
    meaningless one for a coordinate, where it says two wall lines are the same
    line if they are within 2% of their distance from the page corner. Half way
    down ``Hard.pdf`` that is 240 mm, enough to collapse a room's two opposite
    walls onto one centreline, and it grows the further from the origin you look.
    """
    if not samples:
        return []
    ordered = sorted(samples)
    clusters: list[list[tuple[float, float]]] = [[ordered[0]]]
    for value, weight in ordered[1:]:
        reach = max_gap if max_gap is not None else class_tolerance(value, tol_px)
        if value - clusters[-1][-1][0] <= reach:
            clusters[-1].append((value, weight))
        else:
            clusters.append([(value, weight)])
    out: list[tuple[float, float]] = []
    for members in clusters:
        total = sum(w for _, w in members)
        centre = (
            sum(v * w for v, w in members) / total
            if total > 0
            else sum(v for v, _ in members) / len(members)
        )
        out.append((centre, total))
    return out


def thickness_classes(
    pairs: list[FacePair], tol_px: float, min_share: float, max_schedule_ratio: float = 3.0
) -> list[float]:
    """The two or three thicknesses this building is built from.

    A building has a wall *schedule*, not a distribution: it is drawn from a
    handful of standard modules and every wall on the sheet is one of them.
    That is a much stronger statement than "walls are between 100 and 300 mm",
    and it is the thing that makes a face pair verifiable rather than merely
    plausible - a separation that matches no class is not a thin wall, it is not
    a wall.

    Measured on ``Hard.pdf``: 155 mm carrying 61% of paired wall length and
    110 mm carrying 38%, with nothing else above 0.4%.
    """
    if not pairs:
        return []
    clusters = cluster_values([(p.thickness, p.length) for p in pairs], tol_px)
    total = sum(weight for _, weight in clusters)
    if total <= 0:
        return []
    kept = sorted(
        (centre, weight)
        for centre, weight in clusters
        if weight / total >= min_share
    )
    if not kept:
        return []

    # A schedule spans a narrow range, and that is true without knowing the
    # scale. Real ones run 110/155, 115/230, 100/200 - a factor of two, at most
    # two and a half. So a "class" several times the thinnest is not the
    # building's heaviest wall, it is two faces of different walls that happen to
    # face each other across a small room. On Hard.pdf that is eight bodies
    # 5.5x the 110 module and 3.6% of paired length: enough to clear any share
    # threshold, and wrong.
    thinnest = kept[0][0]
    return [
        centre for centre, _ in kept if centre <= thinnest * max_schedule_ratio
    ]


def snap_to_class(value: float, classes: list[float], tol_px: float) -> float | None:
    """The class ``value`` belongs to, or ``None`` if it belongs to none."""
    for centre in classes:
        if abs(value - centre) <= class_tolerance(centre, tol_px):
            return centre
    return None


# --------------------------------------------------------------------------- #
# Layer roles, derived
# --------------------------------------------------------------------------- #

#: Roles this stage can assign. Everything not assigned one is annotation, which
#: is the safe default: annotation is simply not read.
ROLE_WALL = "wall"
ROLE_GLAZING = "glazing"
ROLE_DOOR = "door"
ROLE_HATCH = "hatch"
ROLE_STAIR = "stair"
ROLE_ANNOTATION = "annotation"


@dataclass
class LayerEvidence:
    """What each candidate measured, kept so the choice can be audited."""

    colour: tuple[int, int, int]
    role: str
    segments: int
    total_length: float
    axis_fraction: float
    classes: list[float]
    class_share: float
    enclosed_area: float
    detail: str = ""


def classify_layers(
    page: VectorPage, cfg: PipelineSettings
) -> tuple[list[LayerEvidence], list[str]]:
    """Assign a role to each layer from what it measures, never from its colour.

    The wall layer is chosen first because every other role is defined relative
    to it - glazing sits in its gaps, a door arc is anchored in its gaps, hatch
    lies between its faces. Choosing it wrong therefore fails loudly (nothing
    else classifies) rather than quietly, which is the behaviour we want from a
    derivation that will meet CAD standards this file cannot anticipate.
    """
    notes: list[str] = []
    evidence: list[LayerEvidence] = []

    tol = cfg.vector_face_tolerance_px * page.px_per_pt
    join = cfg.vector_face_join_px * page.px_per_pt
    min_t = cfg.vector_min_wall_thickness_pt * page.px_per_pt
    max_t = cfg.vector_max_wall_thickness_pt * page.px_per_pt

    # -- the wall layer ------------------------------------------------- #
    best: tuple[float, Layer, list[float], list[FacePair]] | None = None
    for layer in page.layers.values():
        if len(layer.segments) < cfg.vector_min_layer_segments:
            continue
        if layer.axis_fraction < cfg.vector_wall_axis_fraction:
            continue
        runs = merge_face_runs(layer.segments, True, tol, join)
        runs += merge_face_runs(layer.segments, False, tol, join)
        pairs = pair_faces(runs, min_t, max_t, cfg.vector_min_overlap_ratio)
        classes = thickness_classes(
            pairs, tol, cfg.vector_min_class_share, cfg.vector_max_schedule_ratio
        )
        if not classes:
            continue
        paired = sum(p.length for p in pairs)
        in_class = sum(
            p.length for p in pairs if snap_to_class(p.thickness, classes, tol) is not None
        )
        share = in_class / paired if paired > 0 else 0.0
        x0, y0, x1, y1 = layer.bbox()
        area = max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
        # Score: how completely this layer's pairings collapse onto a small
        # schedule of thicknesses, weighted by how much building it encloses.
        # A dimension layer pairs too (witness lines are parallel) but its
        # separations are room widths, not a schedule, so its share collapses.
        score = share * math.sqrt(max(area, 1.0))
        evidence.append(
            LayerEvidence(
                colour=layer.colour,
                role=ROLE_ANNOTATION,
                segments=len(layer.segments),
                total_length=layer.total_length,
                axis_fraction=layer.axis_fraction,
                classes=classes,
                class_share=share,
                enclosed_area=area,
                detail=f"score {score:.0f}",
            )
        )
        if best is None or score > best[0]:
            best = (score, layer, classes, pairs)

    if best is None:
        notes.append(
            "No layer on this page pairs into a wall schedule, so it is not a "
            "vector plan this stage can read; the raster path stands."
        )
        return evidence, notes

    _, wall_layer, classes, wall_pairs = best
    wall_layer.role = ROLE_WALL
    for item in evidence:
        if item.colour == wall_layer.colour:
            item.role = ROLE_WALL
    notes.append(
        f"Wall layer chosen by measurement, not by colour: RGB{wall_layer.colour} carries "
        f"{len(wall_layer.segments)} segments, {wall_layer.axis_fraction:.0%} of their length "
        f"exactly on-axis, pairing into {len(classes)} thickness "
        f"class{'es' if len(classes) != 1 else ''} "
        f"({', '.join(f'{c / page.px_per_pt:.2f} pt' for c in classes)})."
    )

    # -- everything else, relative to the wall gaps --------------------- #
    #
    # Assigned as a competition, not by threshold. A threshold per role says
    # "this layer looks enough like a door", and on a nine-layer CAD plot four
    # layers cleared it at once - the lettering, the poche, the tag bubbles and
    # the actual doors - because each role's evidence is a *tendency* and a big
    # enough layer exhibits every tendency somewhere. A drawing has one door
    # layer, so the question is which layer is most like one, and the threshold
    # is only there to refuse the whole role when nothing is.
    slack = cfg.vector_symbol_slack_pt * page.px_per_pt
    in_class = [p for p in wall_pairs if snap_to_class(p.thickness, classes, tol) is not None]
    gaps = _wall_gaps(in_class, classes, tol, join)
    gap_index = _GapIndex(_gap_boxes(gaps, slack), slack * 4)
    body_index = _GapIndex(_body_boxes(in_class), max(classes))
    # The clustering radius is the thickest wall, because that is the size of the
    # thing being clustered: a glazing symbol spans its reveal and a swing arc
    # hinges on one. Using a fixed 3 pt instead split every one of Hard.pdf's 38
    # windows into a pair and two singletons - its four glazing lines are 4.6,
    # 8.9 and 4.6 px apart, and the middle gap is wider than any constant small
    # enough to keep two adjacent windows apart.
    radius = max(classes)

    scored = {
        layer.colour: _score_roles(layer, gap_index, body_index, gaps, radius, page, cfg)
        for layer in page.layers.values()
        if layer.role != ROLE_WALL
    }
    for role, key, floor in (
        (ROLE_HATCH, "hatch", cfg.vector_hatch_inside_fraction),
        (ROLE_GLAZING, "glazing", 1.0),
        (ROLE_DOOR, "door", float(cfg.vector_min_door_symbols)),
        (ROLE_STAIR, "stair", float(cfg.vector_min_treads)),
    ):
        taken = {c for c, layer in page.layers.items() if layer.role != ROLE_ANNOTATION}
        candidates = [
            (scores[key], colour)
            for colour, scores in scored.items()
            if colour not in taken and scores[key] >= floor
        ]
        if not candidates:
            continue
        _, colour = max(candidates)
        page.layers[colour].role = role
        notes.append(f"RGB{colour} reads as {role}: {scored[colour]['detail_' + key]}")

    for layer in page.layers.values():
        if layer.role == ROLE_WALL:
            continue
        detail = scored[layer.colour].get(f"detail_{layer.role}", "")
        # A layer that was considered for the wall role already has a row here.
        # Overwrite it rather than adding a second: the evidence table is read to
        # audit a decision, and a layer appearing twice with two different roles
        # is the one thing it must never say.
        existing = next((e for e in evidence if e.colour == layer.colour), None)
        if existing is not None:
            existing.role, existing.detail = layer.role, detail or existing.detail
            continue
        evidence.append(
            LayerEvidence(
                colour=layer.colour,
                role=layer.role,
                segments=len(layer.segments),
                total_length=layer.total_length,
                axis_fraction=layer.axis_fraction,
                classes=[],
                class_share=0.0,
                enclosed_area=0.0,
                detail=detail,
            )
        )
    return evidence, notes


@dataclass
class WallGap:
    """A break in a run of masonry: an opening, before it is typed."""

    horizontal: bool
    centre: float
    start: float
    end: float
    thickness: float

    @property
    def width(self) -> float:
        return self.end - self.start

    def contains(self, x: float, y: float, slack: float) -> bool:
        along, across = (x, y) if self.horizontal else (y, x)
        if not (self.start - slack <= along <= self.end + slack):
            return False
        return abs(across - self.centre) <= self.thickness / 2.0 + slack


def _wall_gaps(
    pairs: list[FacePair], classes: list[float], tol: float, join: float
) -> list[WallGap]:
    """The spaces *between* collinear wall bodies of the same thickness.

    An opening is not a hole punched in a wall; it is the interval between two
    runs of masonry that would otherwise be one wall. Reading it that way is
    what the raster pipeline's ``bridge_openings`` does by inference and what
    this can do by measurement - the reveals are drawn, so the width is the
    drawing's number rather than ours.
    """
    gaps: list[WallGap] = []
    kept = [p for p in pairs if snap_to_class(p.thickness, classes, tol) is not None]
    crossings = _CrossingIndex(kept)
    for _, _, merged in collinear_chains(kept, classes, tol, join):
        for first, second in zip(merged, merged[1:]):
            gap = WallGap(
                horizontal=first.horizontal,
                centre=first.centre,
                start=first.end,
                end=second.start,
                thickness=first.thickness,
            )
            if crossings.is_junction(gap):
                continue
            gaps.append(gap)
    return gaps


#: How much of a break must be filled by crossing masonry before the break is a
#: junction rather than a hole. A junction is filled *completely* by
#: construction - the crossed wall's faces stop at the crossing wall's faces and
#: resume the other side - so this is a float-noise allowance and not a
#: judgement. It is deliberately not lower: at 0.5 a doorway with a wall butting
#: into one of its reveals reads as a junction and the door disappears.
_JUNCTION_COVERAGE = 0.9


class _CrossingIndex:
    """Answers "is this break filled by a wall running across it?".

    A wall's faces stop where another wall crosses them, so a T or an X junction
    leaves a break in the crossed wall's face lines exactly one crossing-wall
    thick. Read naively, every junction in the building is a doorway: on
    ``Hard.pdf`` that was 29 openings of 100 and 150 mm - which are not door
    sizes, they are the two wall modules, which is the tell.

    Width alone cannot separate them, because a 155 mm break is a junction and a
    900 mm break is a window whatever wall they are in. What separates them is
    what is *in* the break: a junction has masonry running across it, and a
    doorway has air. So the question asked here is the direct one.
    """

    def __init__(self, pairs: list[FacePair]):
        self.boxes = _body_boxes(pairs)
        self.index = _GapIndex(self.boxes, cell=64.0)
        self.horizontal = [p.horizontal for p in pairs]

    def is_junction(self, gap: WallGap) -> bool:
        """Is this break filled, end to end, by walls of the other orientation?

        The question is *coverage*, not presence, and the difference is the whole
        behaviour of the test. Asking only whether crossing masonry exists
        somewhere in the break - which is what asking at the break's midpoint
        amounts to - says yes to any break long enough to have a wall land in it.
        On ``Hard.pdf`` that welded the two verandah parapets, 1335 mm each and
        9885 mm apart, into one 12.5 m wall straight across four bedrooms and two
        kitchens, because the bedroom party walls cross the line between them.
        Every one of those rooms was then cut in half, and the strip above them
        flooded as a room of its own. Six walls on the sheet were built that way.

        A junction, by contrast, is filled *completely*: the crossed wall's faces
        stop at the crossing wall's near face and resume at its far one, so the
        break is exactly as wide as the crossing wall is thick. Measuring how much
        of the break is masonry therefore separates the two without a length
        constant, and without having to know the scale.

        The strip is a *box* rather than the centreline, and that part has to
        stay. A crossing wall's body stops at the crossed wall's face - that is
        what drawing a junction means - so it never reaches the crossed wall's
        centreline, where the break lies. Asking on the line alone found 9 of
        ``Hard.pdf``'s junctions and left 25 reporting themselves as 100 and
        150 mm doorways.
        """
        width = gap.end - gap.start
        if width <= 0:
            return True
        return _union_length(self.crossing_spans(gap)) >= width * _JUNCTION_COVERAGE

    def crossing_spans(self, gap: WallGap) -> list[tuple[float, float]]:
        """The parts of this break that are filled by walls running across it.

        Worth having separately from the yes/no answer because a break that is
        *partly* crossed is the common case and the crossed part is not a hole:
        a bedroom door followed one wall-thickness later by the bathroom wall
        reads as a 1010 mm break, of which the last 110 mm is the bathroom wall.
        Taking the crossed part out leaves the drawn 900 mm door.
        """
        half = gap.thickness
        if gap.horizontal:
            query = (gap.start, gap.centre - half, gap.end, gap.centre + half)
        else:
            query = (gap.centre - half, gap.start, gap.centre + half, gap.end)
        qx0, qy0, qx1, qy1 = query

        spans: list[tuple[float, float]] = []
        seen: set[int] = set()
        for gx in range(int(qx0 // self.index.cell), int(qx1 // self.index.cell) + 1):
            for gy in range(int(qy0 // self.index.cell), int(qy1 // self.index.cell) + 1):
                for index in self.index.grid.get((gx, gy), ()):
                    if index in seen or self.horizontal[index] == gap.horizontal:
                        continue
                    seen.add(index)
                    x0, y0, x1, y1 = self.boxes[index]
                    if not (qx0 <= x1 and x0 <= qx1 and qy0 <= y1 and y0 <= qy1):
                        continue
                    lo, hi = (x0, x1) if gap.horizontal else (y0, y1)
                    spans.append((max(lo, gap.start), min(hi, gap.end)))
        return spans


def _union_length(spans: list[tuple[float, float]]) -> float:
    """Total length covered by a set of possibly overlapping intervals."""
    if not spans:
        return 0.0
    total = 0.0
    spans.sort()
    lo, hi = spans[0]
    for start, end in spans[1:]:
        if start > hi:
            total += hi - lo
            lo, hi = start, end
        else:
            hi = max(hi, end)
    return total + hi - lo


def collinear_chains(
    pairs: list[FacePair],
    classes: list[float],
    tol_px: float,
    join_px: float,
    face_runs: list[FaceRun] | None = None,
) -> list[tuple[bool, float, list[FacePair]]]:
    """Wall bodies grouped into collinear same-thickness chains, touching runs merged.

    Grouping used to bin the centreline coordinate with ``int(round(c / tol))``,
    which is a trap on exactly the values it matters for: two bodies of one wall
    whose centres differ by float noise land in different bins whenever the noise
    straddles a bin edge, and the wall silently becomes two with a phantom
    opening between them. Clustering asks the question the binning was trying to
    ask - are these the same line? - without a grid to fall off.

    ``face_runs`` re-reads each chain's masonry off the two faces once the chain
    is known, and it exists because :func:`pair_faces`' end-cap guard is too
    coarse to apply *within* a wall. That guard refuses a pair whose faces run
    alongside each other for less than 1.6 times their separation, which is the
    right question to ask of a candidate wall and the wrong one to ask of a
    **pier**: the 220 mm nib of masonry between ``Hard.pdf``'s two shaft
    ventilators is real, load-bearing and shorter than the wall is thick, so it
    was thrown away and the two 600 mm ventilators became one 1530 mm hole. Eight
    of them on the sheet.

    Once the chain exists there is nothing left to guard against - both faces are
    known, so masonry is simply where both of them are drawn, and no length
    threshold is involved at all.
    """
    by_kind: dict[tuple[bool, float], list[FacePair]] = collections.defaultdict(list)
    for pair in pairs:
        centre_class = snap_to_class(pair.thickness, classes, tol_px)
        if centre_class is None:
            continue
        by_kind[(pair.horizontal, centre_class)].append(pair)

    chains: list[tuple[bool, float, list[FacePair]]] = []
    for (horizontal, thickness), group in by_kind.items():
        # How far two bodies' centrelines may sit apart and still be one wall,
        # scaled by the wall's own thickness rather than by where it is on the
        # page - see :func:`cluster_values`.
        reach = class_tolerance(thickness, tol_px)
        lines = cluster_values([(p.centre, p.length) for p in group], tol_px, max_gap=reach)
        for centre, _ in lines:
            members = [p for p in group if abs(p.centre - centre) <= reach]
            if not members:
                continue
            members.sort(key=lambda p: p.start)
            spans = [(p.start, p.end) for p in members]
            if face_runs is not None:
                refined = _masonry_from_faces(
                    face_runs, horizontal, centre, thickness, tol_px, join_px
                )
                # Only where the faces actually confirm the chain. A chain whose
                # faces cannot be found again is not evidence of an empty wall.
                if refined:
                    lo = min(s for s, _ in spans)
                    hi = max(e for _, e in spans)
                    spans = [(s, e) for s, e in refined if e > lo and s < hi]
            merged: list[FacePair] = []
            for start, end in _merge_spans(spans, join_px):
                merged.append(FacePair(horizontal, centre, start, end, thickness))
            if merged:
                chains.append((horizontal, centre, merged))
    return chains


def _merge_spans(spans: list[tuple[float, float]], join: float) -> list[tuple[float, float]]:
    """Sorted intervals, with anything closer than ``join`` run together."""
    if not spans:
        return []
    ordered = sorted(spans)
    out = [ordered[0]]
    for start, end in ordered[1:]:
        if start <= out[-1][1] + join:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _intersect_spans(
    left: list[tuple[float, float]], right: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            out.append((start, end))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return out


def _masonry_from_faces(
    runs: list[FaceRun],
    horizontal: bool,
    centre: float,
    thickness: float,
    tol_px: float,
    join_px: float,
) -> list[tuple[float, float]]:
    """Where this wall line has masonry: where *both* of its faces are drawn."""
    half = thickness / 2.0
    reach = class_tolerance(thickness, tol_px)
    sides: list[list[tuple[float, float]]] = []
    for face in (centre - half, centre + half):
        spans = [
            (run.start, run.end)
            for run in runs
            if run.horizontal == horizontal and abs(run.coord - face) <= reach
        ]
        sides.append(_merge_spans(spans, join_px))
    if not sides[0] or not sides[1]:
        return []
    return _intersect_spans(sides[0], sides[1])


@dataclass(frozen=True)
class Reveal:
    """A segment the draughtsman drew to close a wall across its thickness.

    This is the single most useful thing a CAD plan states about an opening and
    the pipeline was not reading it. A doorway, a window and the free end of a
    wall are all terminated the same way - a short segment perpendicular to the
    faces, running from one to the other and no further. Where a wall merely
    *stops at another wall* nothing is drawn, because the crossing wall's own
    face already closes it.

    So "is there a reveal here" separates a hole in a wall from an absence of
    wall, exactly, with no width threshold and no scale. Measured on
    ``Hard.pdf``: all 60 real openings carry one, and all 46 of the breaks that
    are not openings - the twelve places a wall stops at the central passage, the
    3200 mm recess in the north elevation - carry none.

    It also *measures* the opening, which the break between two runs of masonry
    does not. A break is bounded by where the wall body resumes, and where a
    doorway is followed by a junction that is one wall thickness too far: the
    bedroom doors came back 1010 mm against a drawn 900, the verandah doors
    905 against 750. Bounded by their reveals instead, both are exact.
    """

    horizontal: bool
    """Orientation of the wall this closes, not of the segment itself."""

    centre: float
    thickness: float
    along: float


def find_reveals(segments: list[Segment]) -> list[Reveal]:
    """Every wall-layer segment, read as the reveal it would be.

    Whether each one *is* a reveal is not decided here: a segment is a reveal of
    a wall whose centreline it straddles and whose thickness it matches, and
    both of those are questions about a particular wall. Read this way a face
    line simply becomes a reveal of an implausible wall and never matches one.
    """
    reveals: list[Reveal] = []
    for segment in segments:
        if segment.horizontal:
            lo, hi = sorted((segment.x0, segment.x1))
            reveals.append(Reveal(False, (lo + hi) / 2.0, hi - lo, segment.y0))
        elif segment.vertical:
            lo, hi = sorted((segment.y0, segment.y1))
            reveals.append(Reveal(True, (lo + hi) / 2.0, hi - lo, segment.x0))
    return reveals


class _RevealIndex:
    """Reveals, addressable by the wall they close."""

    def __init__(self, reveals: list[Reveal], tol_px: float):
        self.tol = tol_px
        self.by_line: dict[tuple[bool, int], list[Reveal]] = collections.defaultdict(list)
        self.cell = max(tol_px * 8.0, 1.0)
        for reveal in reveals:
            key = int(reveal.centre // self.cell)
            for neighbour in (key - 1, key, key + 1):
                self.by_line[(reveal.horizontal, neighbour)].append(reveal)

    def within(
        self, horizontal: bool, centre: float, thickness: float, start: float, end: float
    ) -> list[float]:
        """Positions along the wall where it is closed across, inside ``[start, end]``."""
        reach = class_tolerance(thickness, self.tol)
        found = [
            reveal.along
            for reveal in self.by_line.get((horizontal, int(centre // self.cell)), ())
            if abs(reveal.centre - centre) <= reach
            and abs(reveal.thickness - thickness) <= reach
            and start - reach <= reveal.along <= end + reach
        ]
        merged: list[float] = []
        for value in sorted(found):
            if not merged or value - merged[-1] > reach:
                merged.append(value)
        return merged


def _score_roles(
    layer: Layer,
    gaps: _GapIndex,
    bodies: _GapIndex,
    gap_list: list[WallGap],
    radius: float,
    page: VectorPage,
    cfg: PipelineSettings,
) -> dict[str, float | str]:
    """How much this layer looks like each role, as four independent numbers.

    Each score is a count or a fraction of a thing drawn in a place nothing else
    is drawn:

    * **hatch** - the fraction of it lying *between* two wall faces. Only poche
      goes there.
    * **glazing** - how many separate symbols it makes of three or more parallel
      lines sitting in a wall gap. Only a window is drawn that way.
    * **door** - how many separate symbols hinge on a gap *and* are about the
      size of it. Only a swing arc is.
    * **stair** - the length of its longest field of equally spaced, equal-length
      parallel lines.

    None of them is a verdict. :func:`classify_layers` compares them across
    layers, which is the only way to be right about a sheet where the poche, the
    lettering and the tag bubbles all look a bit like doors.
    """
    scores: dict[str, float | str] = {
        "hatch": 0.0, "glazing": 0.0, "door": 0.0, "stair": 0.0,
        "detail_hatch": "", "detail_glazing": "", "detail_door": "",
        "detail_stair": "", "detail_annotation": "",
    }
    if not layer.segments:
        return scores

    inside = bodies.fraction_containing(layer.segments)
    scores["hatch"] = inside
    scores["detail_hatch"] = (
        f"{inside:.0%} of it lies between a pair of wall faces, which is where poche "
        "goes and nothing else does"
    )

    clusters = _cluster_segments(layer.segments, radius)

    if layer.axis_fraction >= cfg.vector_wall_axis_fraction:
        groups = [
            c
            for c in clusters
            if gaps.overlaps_box(_cluster_bbox(c)) and _parallel_count(c) >= 3
        ]
        if groups:
            sizes = collections.Counter(_parallel_count(g) for g in groups)
            common, count = sizes.most_common(1)[0]
            scores["glazing"] = float(len(groups))
            scores["detail_glazing"] = (
                f"{len(groups)} symbols of parallel lines sitting in wall gaps, most of "
                f"them {common} lines wide ({count} of {len(groups)})"
            )

    # A door is the one symbol that is mostly *not* on-axis: the swing arc.
    #
    # Counted per *symbol*, not per segment, and this is the whole difference
    # between the test working and not. A swing arc sweeps a quarter circle into
    # the room, so by construction most of a door's ink is a door-width away from
    # the opening it belongs to: measured on ``Hard.pdf``, 5% of the door layer's
    # segments have their midpoint in a gap, which is indistinguishable from a
    # layer that has nothing to do with the walls.
    #
    # The size test beside it is what keeps lettering out. A swing arc is struck
    # at the door's own width, so the symbol is about as big as the hole it fills;
    # a letter beside a gap is a fraction of it, and a dimension chain running
    # past one is many times it.
    if layer.axis_fraction <= cfg.vector_door_axis_fraction:
        anchored = 0
        for cluster in clusters:
            box = _cluster_bbox(cluster)
            gap = _gap_under(gap_list, box)
            if gap is None:
                continue
            size = max(box[2] - box[0], box[3] - box[1])
            if 0.5 * gap.width <= size <= 3.0 * gap.width:
                anchored += 1
        scores["door"] = float(anchored)
        scores["detail_door"] = (
            f"{anchored} of its {len(clusters)} symbols hinge on a wall gap and are about "
            f"as wide as it, and only {layer.axis_fraction:.0%} of its length is on-axis - "
            "the rest is swing arc"
        )

    # A stair is the one thing on a plan drawn as a texture: many parallel lines
    # of near-equal length at a near-constant pitch. This is the same test
    # s03_walls applies to the raster, asked of exact coordinates - and with the
    # same requirement, that the lines be *one field* rather than merely present
    # somewhere on the sheet. Without that requirement a page of lettering
    # answers yes: sort 221,628 glyph strokes by position and some sixty of them
    # will lie at a constant pitch by chance alone, which is how Hard.pdf's
    # annotation layer first came back as a staircase.
    treads = _tread_field(layer.segments, cfg.vector_min_treads)
    if treads is not None:
        scores["stair"] = float(treads.count)
        scores["detail_stair"] = (
            f"{treads.count} parallel lines of equal length in one field at a "
            f"{treads.pitch / page.px_per_pt:.2f} pt pitch varying by {treads.spread:.1%}"
        )
    return scores


def _parallel_count(cluster: list[Segment]) -> int:
    """The larger of the horizontal and vertical counts in one symbol."""
    horizontal = sum(1 for s in cluster if s.horizontal)
    vertical = sum(1 for s in cluster if s.vertical)
    return max(horizontal, vertical)


def _gap_under(
    gaps: list[WallGap], box: tuple[float, float, float, float]
) -> WallGap | None:
    x0, y0, x1, y1 = box
    for gap in gaps:
        half = gap.thickness / 2.0
        if gap.horizontal:
            gx0, gy0, gx1, gy1 = gap.start, gap.centre - half, gap.end, gap.centre + half
        else:
            gx0, gy0, gx1, gy1 = gap.centre - half, gap.start, gap.centre + half, gap.end
        if x0 <= gx1 and gx0 <= x1 and y0 <= gy1 and gy0 <= y1:
            return gap
    return None


class _GapIndex:
    """A uniform grid over axis-aligned boxes, for "is this point in one?".

    Built because the naive form of that question is quadratic and this stage
    asks it of every segment on every layer: 221,628 annotation segments against
    ~700 gaps is 155 million containment tests, and it was two thirds of the
    stage's runtime.
    """

    def __init__(self, boxes: list[tuple[float, float, float, float]], cell: float):
        self.cell = max(cell, 1.0)
        self.boxes = boxes
        self.grid: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for index, (x0, y0, x1, y1) in enumerate(boxes):
            for gx in range(int(x0 // self.cell), int(x1 // self.cell) + 1):
                for gy in range(int(y0 // self.cell), int(y1 // self.cell) + 1):
                    self.grid[(gx, gy)].append(index)

    def contains(self, x: float, y: float) -> bool:
        for index in self.grid.get((int(x // self.cell), int(y // self.cell)), ()):
            x0, y0, x1, y1 = self.boxes[index]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
        return False

    def fraction_containing(self, segments: list[Segment]) -> float:
        if not segments:
            return 0.0
        hits = sum(1 for s in segments if self.contains(*s.midpoint))
        return hits / len(segments)

    def overlaps_box(self, box: tuple[float, float, float, float]) -> bool:
        ax0, ay0, ax1, ay1 = box
        seen: set[int] = set()
        for gx in range(int(ax0 // self.cell), int(ax1 // self.cell) + 1):
            for gy in range(int(ay0 // self.cell), int(ay1 // self.cell) + 1):
                for index in self.grid.get((gx, gy), ()):
                    if index in seen:
                        continue
                    seen.add(index)
                    bx0, by0, bx1, by1 = self.boxes[index]
                    if ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1:
                        return True
        return False


def _cluster_bbox(segments: list[Segment]) -> tuple[float, float, float, float]:
    xs = [c for s in segments for c in (s.x0, s.x1)]
    ys = [c for s in segments for c in (s.y0, s.y1)]
    return (min(xs), min(ys), max(xs), max(ys))


class _BoxIndex(_GapIndex):
    """The same grid over :class:`_Anchor` boxes, returning the anchor that hit."""

    def __init__(self, anchors: list[_Anchor], slack: float):
        self.anchors = anchors
        boxes = [
            (a.x0 - slack, a.y0 - slack, a.x1 + slack, a.y1 + slack) for a in anchors
        ]
        cell = max((b[2] - b[0] + b[3] - b[1]) / 2.0 for b in boxes) if boxes else 1.0
        super().__init__(boxes, cell)

    def hit(self, x: float, y: float) -> _Anchor | None:
        for index in self.grid.get((int(x // self.cell), int(y // self.cell)), ()):
            x0, y0, x1, y1 = self.boxes[index]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return self.anchors[index]
        return None


def _gap_boxes(gaps: list[WallGap], slack: float) -> list[tuple[float, float, float, float]]:
    boxes = []
    for gap in gaps:
        half = gap.thickness / 2.0 + slack
        if gap.horizontal:
            boxes.append((gap.start - slack, gap.centre - half, gap.end + slack, gap.centre + half))
        else:
            boxes.append((gap.centre - half, gap.start - slack, gap.centre + half, gap.end + slack))
    return boxes


def _body_boxes(pairs: list[FacePair]) -> list[tuple[float, float, float, float]]:
    boxes = []
    for pair in pairs:
        half = pair.thickness / 2.0
        if pair.horizontal:
            boxes.append((pair.start, pair.centre - half, pair.end, pair.centre + half))
        else:
            boxes.append((pair.centre - half, pair.start, pair.centre + half, pair.end))
    return boxes


def _parallel_repeat_groups(
    segments: list[Segment], slack: float
) -> list[list[Segment]]:
    """Clusters of parallel, closely spaced segments: one glazing symbol each.

    This is what a glazing symbol is: N parallel lines spanning the reveal, one
    per pane line. Counting them is more robust than measuring any one of them,
    because the count is a property of the symbol and the length is a property
    of the wall it happens to be in.

    The grouping is **spatial first**. Sorting the whole layer by its across-axis
    coordinate and walking it - which is what this did first - interleaves every
    window on the same wall line: on ``Hard.pdf`` all ten bedroom windows sit at
    the same y, so the sorted order is window A line 1, window B line 1, window A
    line 2, and consecutive pairs fail the adjacency test. Every group came back
    one segment long and the glazing layer read as annotation, on a layer whose
    152 segments are 38 windows drawn four lines each.
    """
    groups: list[list[Segment]] = []
    for cluster in _cluster_segments(segments, slack):
        for horizontal in (True, False):
            pool = [s for s in cluster if (s.horizontal if horizontal else s.vertical)]
            if len(pool) >= 3:
                groups.append(pool)
    return groups


@dataclass(frozen=True)
class TreadField:
    """A flight, as the run of treads that gave it away. Plate pixels."""

    count: int
    pitch: float
    spread: float
    horizontal: bool
    """True when the treads run left-right, i.e. the flight climbs the page."""

    x0: float
    y0: float
    x1: float
    y1: float


#: How far apart two segments' across-coordinates may be and still be the same
#: tread, as a fraction of the pitch. A tread is one line; the several segments
#: that draw it are exactly collinear, so this only has to survive float noise
#: and is nowhere near half a pitch.
_TREAD_SAME_LINE = 0.2


def _tread_field(segments: list[Segment], min_treads: int) -> TreadField | None:
    """One field of equally spaced parallel lines of equal length, or ``None``.

    Three requirements, and all three are load-bearing:

    * **consecutive**, so the run is a field rather than a coincidence gathered
      from across the sheet;
    * **equal length**, which is what a flight is and what a paragraph of text
      is not;
    * **constant pitch**, the going.

    An earlier version required only the third, computed over every segment on
    the layer sorted by position. ``Hard.pdf``'s annotation layer answered yes
    with 59 "treads" at a 0.24 pt pitch - which is not a staircase, it is the
    stroke spacing of lettering.

    Segments are gathered onto their tread **line** before any of that is asked,
    because a tread is not a segment. ``Hard.pdf``'s stair is a dog-leg: the
    flight below the cut plane is dashed, so each of its treads is eleven 60 mm
    dashes, and every one of them sits at the same y as the solid tread of the
    flight beside it. Walking the segments in order of position therefore stepped
    sideways twelve times per tread at a pitch of zero, the run reset at every
    step, and the longest field on the sheet's one unmistakable staircase was two.
    """
    best: TreadField | None = None
    for horizontal in (True, False):
        pool = [s for s in segments if (s.horizontal if horizontal else s.vertical)]
        if len(pool) < min_treads:
            continue
        across = (lambda s: s.midpoint[1]) if horizontal else (lambda s: s.midpoint[0])
        along = (lambda s: s.midpoint[0]) if horizontal else (lambda s: s.midpoint[1])

        lines = _tread_lines(pool, across, along)
        if len(lines) < min_treads:
            continue
        run: list[tuple[float, float, float, list[Segment]]] = [lines[0]]
        for line in lines[1:]:
            previous = run[-1]
            pitch = line[0] - previous[0]
            same_length = (
                min(line[2], previous[2]) > 0
                and abs(line[2] - previous[2]) / max(line[2], previous[2]) <= 0.1
            )
            aligned = abs(line[1] - previous[1]) <= previous[2]
            consistent = (
                len(run) < 2
                or abs(pitch - (run[-1][0] - run[-2][0])) <= 0.1 * max(pitch, 1e-9)
            )
            if pitch > 0 and same_length and aligned and consistent:
                run.append(line)
                continue
            best = _better_field(best, run, min_treads, horizontal)
            run = [line]
        best = _better_field(best, run, min_treads, horizontal)
    return best


def _tread_lines(pool: list[Segment], across, along):
    """Segments gathered onto the lines they draw, in order across the flight.

    Returns ``(across, along of the longest segment, its length, members)`` per
    line. The longest segment stands for the line because a dashed tread is
    drawn beside a solid one at the same coordinate, and it is the solid one
    that measures the flight.
    """
    pool = sorted(pool, key=across)
    spacings = [
        b - a
        for a, b in zip([across(s) for s in pool], [across(s) for s in pool][1:])
        if b - a > 0
    ]
    if not spacings:
        return []
    reach = sorted(spacings)[len(spacings) // 2] * _TREAD_SAME_LINE

    lines: list[tuple[float, float, float, list[Segment]]] = []
    group: list[Segment] = [pool[0]]
    for segment in pool[1:]:
        if across(segment) - across(group[-1]) <= reach:
            group.append(segment)
        else:
            lines.append(_tread_line(group, across, along))
            group = [segment]
    lines.append(_tread_line(group, across, along))
    return lines


def _tread_line(group: list[Segment], across, along):
    longest = max(group, key=lambda s: s.length)
    return (across(longest), along(longest), longest.length, group)


def _better_field(best, run, min_treads: int, horizontal: bool):
    if len(run) < min_treads:
        return best
    pitches = [b[0] - a[0] for a, b in zip(run, run[1:])]
    median = sorted(pitches)[len(pitches) // 2]
    if median <= 0:
        return best
    spread = (max(pitches) - min(pitches)) / median
    if best is not None and best.count >= len(run):
        return best
    members = [s for line in run for s in line[3]]
    xs = [c for s in members for c in (s.x0, s.x1)]
    ys = [c for s in members for c in (s.y0, s.y1)]
    return TreadField(
        count=len(run),
        pitch=median,
        spread=spread,
        horizontal=horizontal,
        x0=min(xs),
        y0=min(ys),
        x1=max(xs),
        y1=max(ys),
    )


# --------------------------------------------------------------------------- #
# From layers to a sketch
# --------------------------------------------------------------------------- #


@dataclass
class VectorSketchResult:
    """What this stage hands the runner in place of stages 3, 4 and 5."""

    walls: list[SketchWall]
    openings: list[SketchOpening]
    wall_mask: np.ndarray
    closed_wall_mask: np.ndarray
    ink_mask: np.ndarray
    distance_map: np.ndarray
    thickness_classes_px: list[float]
    scale_candidates: list[ScaleCandidate] = field(default_factory=list)
    evidence: list[LayerEvidence] = field(default_factory=list)
    stairs: list = field(default_factory=list)
    """:class:`~plan2ifc.pipeline.s03_walls.StairField` per flight."""
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def build_sketch(page: VectorPage, cfg: PipelineSettings) -> VectorSketchResult | None:
    """Exact walls and openings from a classified vector page.

    Returns ``None`` when the page carries no wall layer, which is the caller's
    signal to fall back to the raster path rather than to fail.
    """
    evidence, notes = classify_layers(page, cfg)
    wall_layer = page.layer_with_role(ROLE_WALL)
    if wall_layer is None:
        return None

    warnings: list[str] = []
    tol = cfg.vector_face_tolerance_px * page.px_per_pt
    join = cfg.vector_face_join_px * page.px_per_pt
    min_t = cfg.vector_min_wall_thickness_pt * page.px_per_pt
    max_t = cfg.vector_max_wall_thickness_pt * page.px_per_pt

    runs = merge_face_runs(wall_layer.segments, True, tol, join)
    runs += merge_face_runs(wall_layer.segments, False, tol, join)
    pairs = pair_faces(runs, min_t, max_t, cfg.vector_min_overlap_ratio)
    classes = thickness_classes(
        pairs, tol, cfg.vector_min_class_share, cfg.vector_max_schedule_ratio
    )
    if not classes:
        return None

    # Now that the schedule is known, pair again and let short masonry in.
    #
    # The end-cap guard is a filter on *candidates*, and its whole job is to keep
    # the thickness classes above clean - a cap pairs at a plausible separation,
    # and 84 of them would drag the clusters. Once the classes exist there is a
    # far better test than length available: a separation that *is* one of this
    # building's two wall modules. Applied first, the guard also throws away real
    # masonry shorter than 1.6 times its own thickness, which is not a rare shape
    # - it is every pier between two openings and every nib beside a window.
    #
    # Measured on ``Hard.pdf``: the guard rejects eight in-class pairs and all
    # eight are real - the two 150 mm nibs holding the W2 window at each end of
    # the central passage, the 220 mm piers between the shaft ventilators, the
    # 140 mm nibs beside the lobby's W1. Losing the passage-end walls opened the
    # corridor to the outside, and with the corridor outdoors every door on it
    # was retyped as a window: 86 windows on a building that has 38.
    pairs = pair_faces(runs, min_t, max_t, cfg.vector_min_overlap_ratio_in_class)

    # Snap each body to its class, and drop the bodies that match none. The
    # separations are already exact; snapping removes the drafting jitter between
    # one 155 wall and the next, and means every wall of a kind reports one
    # number rather than a cluster - which is what lets the IFC carry a wall
    # *type* rather than 178 near-duplicate types.
    snapped: list[FacePair] = []
    for pair in pairs:
        centre = snap_to_class(pair.thickness, classes, tol)
        if centre is None:
            continue
        snapped.append(FacePair(pair.horizontal, pair.centre, pair.start, pair.end, centre))
    if not snapped:
        return None

    walls, openings, chain_notes = _chain_walls(snapped, page, cfg)
    notes.extend(chain_notes)

    notes.extend(_doors_at_free_ends(walls, openings, snapped, page, cfg))

    typed_notes = _type_openings(openings, walls, page, cfg)
    notes.extend(typed_notes)

    wall_mask = _paint(page, [(w, False) for w in walls])
    closed = _paint(page, [(w, True) for w in walls])
    ink_mask = _paint_segments(page, page.segments)
    distance_map = _distance_map(wall_mask)

    candidates, scale_notes = _scale_from_wall_module(classes, page, cfg)
    notes.extend(scale_notes)

    stairs, stair_notes = _stairs_from_layer(page, cfg)
    notes.extend(stair_notes)

    thicknesses = collections.Counter(round(w.thickness_px, 3) for w in walls)
    notes.append(
        "Wall thickness is read from the file, not measured off pixels: "
        + ", ".join(
            f"{count} walls at {value / page.px_per_pt:.2f} pt"
            for value, count in sorted(thicknesses.items())
        )
        + "."
    )
    if len(classes) > 3:
        warnings.append(
            f"vector_wall_schedule: {len(classes)} thickness classes were found. A building "
            "is normally drawn from two or three, so either this sheet mixes disciplines or "
            "a non-wall layer has been read as walls - check the layer evidence."
        )

    return VectorSketchResult(
        walls=walls,
        openings=openings,
        wall_mask=wall_mask,
        closed_wall_mask=closed,
        ink_mask=ink_mask,
        distance_map=distance_map,
        thickness_classes_px=classes,
        scale_candidates=candidates,
        evidence=evidence,
        stairs=stairs,
        notes=notes,
        warnings=warnings,
    )


def _stairs_from_layer(page: VectorPage, cfg: PipelineSettings) -> tuple[list, list[str]]:
    """The flights on the stair layer, as the rest of the pipeline expects them.

    Only the *drawn* flight is emitted, and on a dog-leg that is the one below
    the break line as well as the one above it - both are treads of this
    staircase, and the going is the same. What must not happen is the pocket
    being left as free floor: it floods like a room, is named like one, and keeps
    the walls around it alive for bounding it. On ``Hard.pdf`` that added 15.6 m2
    of staircase to the central passage and called the result one 58 m2 space.
    """
    from plan2ifc.pipeline.s03_walls import StairField

    layer = page.layer_with_role(ROLE_STAIR)
    if layer is None:
        return [], []
    field_ = _tread_field(layer.segments, cfg.vector_min_treads)
    if field_ is None:
        return [], []
    width = (field_.y1 - field_.y0) if field_.horizontal else (field_.x1 - field_.x0)
    return (
        [
            StairField(
                bbox=(
                    int(round(field_.x0)),
                    int(round(field_.y0)),
                    int(round(field_.x1)),
                    int(round(field_.y1)),
                ),
                tread_count=field_.count,
                going_px=field_.pitch,
                width_px=width,
                horizontal=field_.horizontal,
                notes=["treads read from the stair layer's own path coordinates"],
            )
        ],
        [
            f"Staircase: {field_.count} treads at a "
            f"{field_.pitch / page.px_per_pt:.2f} pt going, read from the paths."
        ],
    )


def _chain_walls(
    pairs: list[FacePair], page: VectorPage, cfg: PipelineSettings
) -> tuple[list[SketchWall], list[SketchOpening], list[str]]:
    """Collinear bodies into one wall each, with the breaks between them as openings.

    Merging across a break is the whole question here, and it is not free. The
    north elevation of ``Hard.pdf`` runs 28750 mm and is broken twice by a
    3200 mm recess cut into the building outline - not an opening, an absence of
    building. Merging across it would assert a 3.2 m hole in an external wall and
    then flood the room behind it into the site. Twelve more places on that sheet
    are walls stopping either side of the central passage, 1810 mm apart.

    What separates the two is what the draughtsman drew. A hole in a wall is
    *closed across* at each end - a reveal, one wall-thickness long, joining the
    two faces - and a wall that merely stops where another wall crosses it is
    not, because the crossing wall's own face closes it. So the question asked
    here is that one, and it needs no width, no ratio and no scale: measured on
    ``Hard.pdf``, all 60 real openings carry a reveal and all 46 non-openings
    carry none, with nothing in between to tune.

    Width is a poor substitute for it and was tried first. Every real opening on
    this sheet is 4.8 to 11.6 times its wall's thickness and the passage
    crossings are 11.7, so no ratio separates them; the ratio survives only as a
    backstop for a break with no reveal *and* a window or door symbol drawn
    across it, which is how a plan that does not draw its reveals still reads.
    """
    notes: list[str] = []
    tol = cfg.vector_face_tolerance_px * page.px_per_pt
    join = cfg.vector_face_join_px * page.px_per_pt
    classes = sorted({p.thickness for p in pairs})
    face_runs = merge_face_runs(
        page.layer_with_role(ROLE_WALL).segments, True, tol, join
    ) + merge_face_runs(page.layer_with_role(ROLE_WALL).segments, False, tol, join)
    reveals = _RevealIndex(
        find_reveals(page.layer_with_role(ROLE_WALL).segments), tol
    )
    slack = cfg.vector_symbol_slack_pt * page.px_per_pt
    anchors = _symbol_anchors(page, cfg)
    crossings = _CrossingIndex(pairs)

    chains = sorted(
        collinear_chains(pairs, classes, tol, join, face_runs=face_runs),
        key=lambda c: (c[0], c[1]),
    )

    # Does this drawing draw its reveals? Asked once, of the whole sheet, before
    # any break is judged - see :func:`_openings_in_break`.
    closed_breaks = sum(
        1
        for horizontal, _c, merged in chains
        for first, second in zip(merged, merged[1:])
        if reveals.within(horizontal, first.centre, first.thickness, first.end, second.start)
    )
    drawn_reveals = closed_breaks >= cfg.vector_min_reveals
    if drawn_reveals:
        notes.append(
            f"{closed_breaks} breaks in this sheet's walls are closed across by a drawn "
            "reveal, so a break without one is an absence of wall rather than a hole in "
            "one, and the opening widths are the reveals' own."
        )

    walls: list[SketchWall] = []
    openings: list[SketchOpening] = []
    refused = 0
    junctions = 0
    for horizontal, centre, merged in chains:
        # The whole wall line, end to end, as an alternating account of what is
        # there: masonry, holes in it, and the stretches where there is no wall
        # at all. Reading a break as one verdict - "opening" or "not" - cannot
        # describe the common case, which is a break that is partly both. The
        # kitchen threshold sits at one end of an 8.4 m break in ``Hard.pdf``'s
        # y=2510 line and the other 7.4 m of it is two bedrooms; accepting the
        # break because it contained *an* opening ran a wall through both of them.
        profile: list[tuple[str, float, float]] = []
        for index, pair in enumerate(merged):
            if index:
                previous = merged[index - 1]
                span = WallGap(
                    horizontal, centre, previous.end, pair.start, pair.thickness
                )
                parts = _read_break(
                    span, crossings, reveals, anchors, slack, join, cfg, drawn_reveals
                )
                if all(kind != _VOID for kind, _a, _b in parts):
                    junctions += 1 if all(kind == _SOLID for kind, _a, _b in parts) else 0
                else:
                    refused += 1
                profile.extend(parts)
            profile.append((_SOLID, pair.start, pair.end))

        thickness = merged[0].thickness
        start: float | None = None
        end = 0.0
        holes: list[tuple[float, float]] = []

        def emit(start=None, end=0.0, holes=(), horizontal=horizontal, centre=centre,
                 thickness=thickness) -> None:
            """One run of wall, with its holes, as a centreline and its openings.

            The defaults bind the loop's variables at definition time rather than
            at call time. They are the same objects either way today - ``emit`` is
            only ever called inside the iteration that made them - but a late
            binding here is a bug waiting for someone to move the call.
            """
            if start is None or end <= start:
                return
            walls.append(_wall_from_span(horizontal, centre, start, end, thickness))
            index = len(walls) - 1
            for hole_start, hole_end in holes:
                openings.append(
                    SketchOpening(
                        wall_index=index,
                        kind="opening",
                        centre_along_px=(hole_start + hole_end) / 2.0 - start,
                        width_px=hole_end - hole_start,
                        confidence=1.0,
                        evidence={"vector_exact": 1.0},
                        notes=["width measured between the drawn reveals"],
                    )
                )

        for kind, a, b in profile:
            if kind == _VOID:
                emit(start, end, holes)
                start, end, holes = None, 0.0, []
                continue
            if start is None:
                if kind == _HOLE:
                    # A hole with no wall before it is not this wall's hole.
                    continue
                start = a
            end = b
            if kind == _HOLE:
                holes.append((a, b))
        emit(start, end, holes)

    if junctions:
        notes.append(
            f"{junctions} break{'s' if junctions != 1 else ''} in a wall's faces had another "
            "wall running across them - a junction, not a doorway - so the wall was carried "
            "straight through without an opening."
        )
    if refused:
        notes.append(
            f"{refused} break{'s' if refused != 1 else ''} between collinear walls "
            "were not closed across by a reveal and carried no window or door symbol, so "
            "the wall ends there rather than the break being asserted as a hole."
        )
    notes.append(
        f"{len(walls)} wall centrelines and {len(openings)} openings, straight from the "
        "path coordinates - no skeletonisation, no morphology, no thresholds."
    )
    return walls, openings, notes


#: What one stretch of a wall line turns out to be.
_SOLID = "solid"
"""Masonry: either the wall itself or a wall crossing it."""

_HOLE = "hole"
"""A hole in the wall: a door, a window, an archway."""

_VOID = "void"
"""No wall here at all: a passage crossing, a recess, the end of the building."""


def _read_break(
    gap: WallGap,
    crossings: _CrossingIndex,
    reveals: _RevealIndex,
    anchors: list[_Anchor],
    slack: float,
    join: float,
    cfg: PipelineSettings,
    drawn_reveals: bool,
) -> list[tuple[str, float, float]]:
    """Read one break between two runs of masonry, end to end.

    Returns a partition of the break, never a single verdict, because a break is
    routinely more than one thing. It is read in three steps:

    1. **Take the crossing walls out.** They are masonry, and they are also why a
       break is often wider than the hole in it: a break bounded by a junction one
       wall-thickness beyond the real reveal measures one thickness too wide,
       which is where 900 mm bedroom doors came back as 1010 and 750 mm verandah
       doors as 905.
    2. **Of what is left, keep what a reveal closes.** This is the test that
       decides whether a stretch is a hole in a wall or an absence of wall - see
       :class:`Reveal`.
    3. **Trim each hole to its reveals.** Where two of them close the same
       stretch, they are the drawn edges of the hole and the masonry either side
       may stop anywhere; the reveals are the dimension.

    ``drawn_reveals`` says whether this sheet draws them at all. It has to be a
    property of the sheet rather than of this break, because "no reveal here" only
    means "no opening here" on a drawing that would have drawn one - and a CAD
    standard that omits them is not thereby a building with no doors.
    """
    crossed = _merge_spans(crossings.crossing_spans(gap), 0.0)
    parts: list[tuple[str, float, float]] = []
    for start, end in crossed:
        parts.append((_SOLID, start, end))
    for start, end in _subtract((gap.start, gap.end), crossed):
        if end - start <= join:
            # A sliver between two crossing walls is the drafting tolerance
            # between them, not a gap in the building.
            parts.append((_SOLID, start, end))
            continue
        parts.append(
            (
                _HOLE if _is_opening(gap, start, end, reveals, anchors, slack, cfg,
                                     drawn_reveals) else _VOID,
                start,
                end,
            )
        )
    parts.sort(key=lambda part: part[1])
    return _trim_to_reveals(gap, parts, reveals)


def _is_opening(
    gap: WallGap,
    start: float,
    end: float,
    reveals: _RevealIndex,
    anchors: list[_Anchor],
    slack: float,
    cfg: PipelineSettings,
    drawn_reveals: bool,
) -> bool:
    """Is this uncrossed stretch of a break a hole in the wall?"""
    if reveals.within(gap.horizontal, gap.centre, gap.thickness, start, end):
        return True
    if drawn_reveals:
        # This drawing does draw its reveals, so the absence of one here is
        # evidence and not a gap in what we can see.
        return False

    # A drawing that does not draw them can still say what a break is by drawing
    # a window or a door across it, and the symbol has to *span* the break to be
    # saying that: ``Hard.pdf``'s north lobby window sits 110 mm from an unrelated
    # 13.5 m wall line and claimed a break in it as an 11,320 mm window until this
    # asked how much of the break the symbol actually covers.
    width = end - start
    if width <= 0:
        return False
    if gap.horizontal:
        box = (start, gap.centre - gap.thickness, end, gap.centre + gap.thickness)
    else:
        box = (gap.centre - gap.thickness, start, gap.centre + gap.thickness, end)
    for anchor in anchors:
        if not (
            box[0] <= anchor.x1 + slack
            and anchor.x0 - slack <= box[2]
            and box[1] <= anchor.y1 + slack
            and anchor.y0 - slack <= box[3]
        ):
            continue
        lo, hi = (anchor.x0, anchor.x1) if gap.horizontal else (anchor.y0, anchor.y1)
        if min(hi, end) - max(lo, start) >= width * cfg.vector_symbol_span_fraction:
            return True
    return width <= gap.thickness * cfg.vector_max_opening_thickness_ratio


def _trim_to_reveals(
    gap: WallGap, parts: list[tuple[str, float, float]], reveals: _RevealIndex
) -> list[tuple[str, float, float]]:
    """Pull each hole back to the reveals that close it, keeping the break covered.

    What a hole gives up here becomes masonry rather than disappearing: the wall
    runs to its reveal and the reveal is where the hole starts.
    """
    out: list[tuple[str, float, float]] = []
    for kind, start, end in parts:
        if kind != _HOLE:
            out.append((kind, start, end))
            continue
        marks = reveals.within(gap.horizontal, gap.centre, gap.thickness, start, end)
        if len(marks) < 2:
            out.append((kind, start, end))
            continue
        first, last = max(start, marks[0]), min(end, marks[-1])
        if last <= first:
            out.append((kind, start, end))
            continue
        if first > start:
            out.append((_SOLID, start, first))
        out.append((_HOLE, first, last))
        if last < end:
            out.append((_SOLID, last, end))
    return out


def _subtract(
    span: tuple[float, float], holes: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """``span`` with ``holes`` (sorted, disjoint) removed."""
    out: list[tuple[float, float]] = []
    cursor = span[0]
    for start, end in holes:
        if start > cursor:
            out.append((cursor, min(start, span[1])))
        cursor = max(cursor, end)
        if cursor >= span[1]:
            break
    if cursor < span[1]:
        out.append((cursor, span[1]))
    return [(a, b) for a, b in out if b > a]


def _doors_at_free_ends(
    walls: list[SketchWall],
    openings: list[SketchOpening],
    pairs: list[FacePair],
    page: VectorPage,
    cfg: PipelineSettings,
) -> list[str]:
    """Carry a wall across the door that consumed the last of its masonry.

    Everything up to here reads an opening as the break *between* two runs of
    masonry, which cannot see the case where a doorway takes the whole run. Then
    there is no break, only a wall that stops - and the two rooms either side of
    it become one region.

    ``Hard.pdf``'s wet core is that case twice over. The lobby's north wall runs
    1845 mm and 750 of it is the bath door; its east partition runs 1400 and 750
    of that is the WC door. So in three of the six flats the bath area, the lobby
    and the WC flooded together as one 4.7 m2 space carrying the bath's printed
    1845 x 1200 - a 118% area miss, and the worst number in the report.

    Three things have to agree before a wall is carried across the gap, and each
    rules out a different way of being wrong:

    * the wall must **end at a reveal**, which is the jamb - a wall that simply
      runs out has nothing drawn at its end;
    * something must be **on the other side** for it to reach, within a door's
      width - otherwise this is a free end and the drawing means it;
    * a door or window symbol must **span** the gap, which is the drawing saying
      what the gap is. A swing arc is struck at the door's own width, so a real
      one covers its opening and a symbol merely nearby does not.
    """
    if not walls:
        return []
    tol = cfg.vector_face_tolerance_px * page.px_per_pt
    slack = cfg.vector_symbol_slack_pt * page.px_per_pt
    reveals = _RevealIndex(
        find_reveals(page.layer_with_role(ROLE_WALL).segments), tol
    )
    anchors = _symbol_anchors(page, cfg)
    boxes = _body_boxes(pairs)
    added = 0

    for index, wall in enumerate(walls):
        horizontal = abs(wall.b.x - wall.a.x) >= abs(wall.b.y - wall.a.y)
        centre = wall.a.y if horizontal else wall.a.x
        thickness = wall.thickness_px
        lo = min(wall.a.x, wall.b.x) if horizontal else min(wall.a.y, wall.b.y)
        hi = max(wall.a.x, wall.b.x) if horizontal else max(wall.a.y, wall.b.y)
        reach = thickness * cfg.vector_max_opening_thickness_ratio

        for direction in (-1, 1):
            end = hi if direction > 0 else lo
            if not reveals.within(horizontal, centre, thickness, end, end):
                continue
            far = _nearest_masonry(boxes, horizontal, centre, thickness, end, direction, reach)
            if far is None:
                continue
            start, stop = sorted((end, far))
            if stop - start <= tol:
                continue
            if not _spanned_by_symbol(
                horizontal, centre, thickness, start, stop, anchors, slack, cfg
            ):
                continue

            if horizontal:
                wall.a = Point(x=min(lo, start), y=centre)
                wall.b = Point(x=max(hi, stop), y=centre)
            else:
                wall.a = Point(x=centre, y=min(lo, start))
                wall.b = Point(x=centre, y=max(hi, stop))
            wall.notes.append(
                "carried across a doorway that had taken the whole of its masonry"
            )
            new_lo = min(lo, start)
            for existing in openings:
                if existing.wall_index == index:
                    existing.centre_along_px += lo - new_lo
            openings.append(
                SketchOpening(
                    wall_index=index,
                    kind="opening",
                    centre_along_px=(start + stop) / 2.0 - new_lo,
                    width_px=stop - start,
                    confidence=1.0,
                    evidence={"vector_exact": 1.0},
                    notes=[
                        "a door drawn across the whole width of this wall run; the "
                        "wall was carried over it rather than left as a free end"
                    ],
                )
            )
            lo, hi = new_lo, max(hi, stop)
            added += 1

    if not added:
        return []
    return [
        f"{added} wall run(s) ended at a jamb with a door drawn beyond it and no "
        "masonry left to break - the wall was carried across, so the rooms either "
        "side of it are two spaces rather than one"
    ]


def _nearest_masonry(
    boxes: list[tuple[float, float, float, float]],
    horizontal: bool,
    centre: float,
    thickness: float,
    end: float,
    direction: int,
    reach: float,
) -> float | None:
    """The near face of the first wall this one would reach, or ``None``."""
    best: float | None = None
    half = thickness / 2.0
    for x0, y0, x1, y1 in boxes:
        across_lo, across_hi = (y0, y1) if horizontal else (x0, x1)
        if across_hi < centre - half or across_lo > centre + half:
            continue
        along_lo, along_hi = (x0, x1) if horizontal else (y0, y1)
        edge = along_lo if direction > 0 else along_hi
        gap = (edge - end) * direction
        if gap <= 0 or gap > reach:
            continue
        if best is None or gap < abs(best - end):
            best = edge
    return best


def _spanned_by_symbol(
    horizontal: bool,
    centre: float,
    thickness: float,
    start: float,
    stop: float,
    anchors: list[_Anchor],
    slack: float,
    cfg: PipelineSettings,
) -> bool:
    """Is a door or window symbol drawn across this stretch of the wall line?"""
    width = stop - start
    if width <= 0:
        return False
    if horizontal:
        box = (start, centre - thickness, stop, centre + thickness)
    else:
        box = (centre - thickness, start, centre + thickness, stop)
    for anchor in anchors:
        if not (
            box[0] <= anchor.x1 + slack
            and anchor.x0 - slack <= box[2]
            and box[1] <= anchor.y1 + slack
            and anchor.y0 - slack <= box[3]
        ):
            continue
        lo, hi = (anchor.x0, anchor.x1) if horizontal else (anchor.y0, anchor.y1)
        if min(hi, stop) - max(lo, start) >= width * cfg.vector_symbol_span_fraction:
            return True
    return False


def _wall_from(first: FacePair, last: FacePair, horizontal: bool) -> SketchWall:
    return _wall_from_span(
        horizontal, first.centre, first.start, last.end, first.thickness
    )


def _wall_from_span(
    horizontal: bool, centre: float, start: float, end: float, thickness: float
) -> SketchWall:
    if horizontal:
        a = Point(x=start, y=centre)
        b = Point(x=end, y=centre)
    else:
        a = Point(x=centre, y=start)
        b = Point(x=centre, y=end)
    return SketchWall(
        a=a,
        b=b,
        thickness_px=thickness,
        confidence=1.0,
        notes=["centreline and thickness read from vector paths"],
    )


@dataclass
class _Anchor:
    """A symbol's footprint, used only to confirm that a break is an opening."""

    x0: float
    y0: float
    x1: float
    y1: float
    role: str

    def contains(self, x: float, y: float, slack: float) -> bool:
        return (
            self.x0 - slack <= x <= self.x1 + slack
            and self.y0 - slack <= y <= self.y1 + slack
        )


def _symbol_anchors(page: VectorPage, cfg: PipelineSettings) -> list[_Anchor]:
    """Bounding boxes of the glazing and door symbols, clustered per symbol."""
    anchors: list[_Anchor] = []
    slack = cfg.vector_symbol_slack_pt * page.px_per_pt
    for role in (ROLE_GLAZING, ROLE_DOOR):
        layer = page.layer_with_role(role)
        if layer is None:
            continue
        for cluster in _cluster_segments(layer.segments, slack * 2.0):
            xs = [c for s in cluster for c in (s.x0, s.x1)]
            ys = [c for s in cluster for c in (s.y0, s.y1)]
            anchors.append(_Anchor(min(xs), min(ys), max(xs), max(ys), role))
    return anchors


def _cluster_segments(segments: list[Segment], radius: float) -> list[list[Segment]]:
    """Single-link clustering of segments by midpoint, on a uniform grid.

    A door swing is one symbol drawn as hundreds of tiny arc segments, so the
    clustering has to be near-linear or it dominates the stage. The grid makes
    it so: 38,641 segments cluster in well under a second.
    """
    if not segments:
        return []
    cell = max(radius, 1e-6)
    buckets: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for index, segment in enumerate(segments):
        mx, my = segment.midpoint
        buckets[(int(mx // cell), int(my // cell))].append(index)

    seen = [False] * len(segments)
    clusters: list[list[Segment]] = []
    for start in range(len(segments)):
        if seen[start]:
            continue
        stack, members = [start], []
        seen[start] = True
        while stack:
            current = stack.pop()
            members.append(segments[current])
            cx, cy = segments[current].midpoint
            gx, gy = int(cx // cell), int(cy // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in buckets.get((gx + dx, gy + dy), ()):
                        if seen[other]:
                            continue
                        ox, oy = segments[other].midpoint
                        if math.hypot(ox - cx, oy - cy) <= radius:
                            seen[other] = True
                            stack.append(other)
        clusters.append(members)
    return clusters


def _type_openings(
    openings: list[SketchOpening],
    walls: list[SketchWall],
    page: VectorPage,
    cfg: PipelineSettings,
) -> list[str]:
    """Say what each opening is, from the symbol drawn in it.

    This is the vector equivalent of the raster pipeline's tag authority, and it
    is stronger: a tag is a label that OCR may misread, whereas the symbol *is*
    the thing. A door is drawn as a leaf and an arc; a window is drawn as parallel
    glazing lines. Where a break carries neither, it is an opening with no leaf -
    an archway or a threshold - and saying so is more honest than guessing a door.

    Ventilator versus window is deliberately *not* decided here. Both are drawn
    with the same glazing symbol and differ only in where they sit and how big
    they are, which is exactly the judgement ``s05b_layout`` already makes with
    the room names in hand.
    """
    slack = cfg.vector_symbol_slack_pt * page.px_per_pt
    anchors = _symbol_anchors(page, cfg)
    counts: collections.Counter[str] = collections.Counter()

    for opening in openings:
        wall = walls[opening.wall_index]
        horizontal = abs(wall.b.y - wall.a.y) < abs(wall.b.x - wall.a.x)
        along = min(wall.a.x, wall.b.x) if horizontal else min(wall.a.y, wall.b.y)
        centre = along + opening.centre_along_px
        x, y = (centre, wall.a.y) if horizontal else (wall.a.x, centre)

        hit = next((a for a in anchors if a.contains(x, y, slack)), None)
        if hit is None:
            counts["opening"] += 1
            opening.notes.append("no window or door symbol is drawn in this break")
            continue
        opening.kind = "window" if hit.role == ROLE_GLAZING else "door"
        opening.source = "ink"
        opening.evidence["vector_symbol"] = 1.0
        opening.notes.append(
            "typed from the symbol drawn in the break, not from a tag or from ink evidence"
        )
        counts[opening.kind] += 1

    return [
        "Openings typed from the symbols drawn in them: "
        + ", ".join(f"{count} {kind}" for kind, count in sorted(counts.items()))
        + "."
    ]


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #


def _blank(page: VectorPage) -> np.ndarray:
    return np.zeros((page.height_px, page.width_px), dtype=np.uint8)


def _paint(page: VectorPage, walls: list[tuple[SketchWall, bool]]) -> np.ndarray:
    """Wall bodies as a mask.

    Painted from the exact centrelines at the exact thickness, so the mask is
    clean by construction: no speckle, no bridging artefacts, no doorway painted
    half shut. Its only inexactness is the pixel grid it lands on, and nothing
    downstream measures it - stage 6 uses it to decide inside from outside, which
    is a topological question, and every dimension in the model comes from the
    centrelines instead.
    """
    import cv2

    mask = _blank(page)
    for wall, _closed in walls:
        thickness = max(int(round(wall.thickness_px)), 1)
        cv2.line(
            mask,
            (int(round(wall.a.x)), int(round(wall.a.y))),
            (int(round(wall.b.x)), int(round(wall.b.y))),
            255,
            thickness,
        )
    return mask


def _paint_segments(page: VectorPage, segments: list[Segment]) -> np.ndarray:
    import cv2

    mask = _blank(page)
    for segment in segments:
        cv2.line(
            mask,
            (int(round(segment.x0)), int(round(segment.y0))),
            (int(round(segment.x1)), int(round(segment.y1))),
            255,
            1,
        )
    return mask


def _distance_map(wall_mask: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.distanceTransform(wall_mask, cv2.DIST_L2, 3)


# --------------------------------------------------------------------------- #
# Scale
# --------------------------------------------------------------------------- #

#: Wall modules Indian residential practice builds to, in millimetres. Each is a
#: brick or block dimension plus its plaster, or a precast/monolithic panel.
#: Used only as a *ratio* test - see :func:`_scale_from_wall_module`.
_WALL_MODULES: tuple[tuple[float, ...], ...] = (
    (110.0, 155.0),   # monolithic formwork / precast, as here
    (115.0, 230.0),   # 4.5" and 9" brick
    (100.0, 200.0),   # 100/200 block
    (150.0, 230.0),
    (125.0, 250.0),
)


def _scale_from_wall_module(
    classes: list[float], page: VectorPage, cfg: PipelineSettings
) -> tuple[list[ScaleCandidate], list[str]]:
    """A scale from the wall schedule, offered only when the *ratio* matches.

    This is a prior and it is ranked as one. What makes it worth having at all
    is that it is not the usual prior: the usual one assumes a single value (a
    900 mm door leaf) and is therefore a guess dressed as a measurement, whereas
    this one has to match a *pair* of values in the right proportion before it
    says anything. Two thicknesses at 1.409:1 is a much narrower coincidence than
    one thickness near 150.

    It stays below the OCR'd dimension estimators because a matching ratio still
    cannot tell 110/155 from a hypothetical 220/310, and it is capped in
    confidence for the same reason.
    """
    notes: list[str] = []
    if len(classes) < 2:
        return [], notes

    thin, thick = classes[0], classes[-1]
    if thin <= 0:
        return [], notes
    observed = thick / thin

    best: tuple[float, tuple[float, ...]] | None = None
    for module in _WALL_MODULES:
        expected = module[-1] / module[0]
        error = abs(observed - expected) / expected
        if best is None or error < best[0]:
            best = (error, module)
    if best is None or best[0] > cfg.vector_wall_module_tolerance:
        notes.append(
            f"The wall schedule is {observed:.3f}:1, which matches no standard module within "
            f"{cfg.vector_wall_module_tolerance:.0%}, so no scale is claimed from it."
        )
        return [], notes

    error, module = best
    mm_per_px = module[-1] / thick
    notes.append(
        f"Wall schedule {observed:.3f}:1 matches the {module[0]:.0f}/{module[-1]:.0f} mm module "
        f"to {error:.1%}, which puts the drawing at {mm_per_px:.3f} mm/px. Offered as a prior, "
        "not as a measurement - the ratio cannot distinguish this module from a scaled copy of it."
    )
    return (
        [
            ScaleCandidate(
                method=ScaleMethod.WALL_MODULE_PRIOR,
                mm_per_px=mm_per_px,
                confidence=cfg.vector_wall_module_confidence,
                support=len(classes),
                detail=(
                    f"Two wall thicknesses in {observed:.3f}:1 proportion, matching the "
                    f"{module[0]:.0f}/{module[-1]:.0f} mm module"
                ),
            )
        ],
        notes,
    )


def overall_span_px(page: VectorPage) -> tuple[float, float] | None:
    """The wall layer's bounding span, which is the building's external envelope.

    Worth having separately from anything else here because it is the one
    quantity a vector plan gives that a raster plan cannot: the extent of the
    *walls*, with the dimension chains, the title block and the north arrow
    already excluded because they are not on this layer. On ``Hard.pdf`` that is
    the difference between a footprint covering 87% of the page and one covering
    the building.
    """
    layer = page.layer_with_role(ROLE_WALL)
    if layer is None or not layer.segments:
        return None
    x0, y0, x1, y1 = layer.bbox()
    return (x1 - x0, y1 - y0)
