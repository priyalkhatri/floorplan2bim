"""Stage 7b - Put every plate in one pixel frame.

The problem
-----------
Plates are drawn on different sheets. The same building sits 40 px further left
on the first-floor sheet because the title block is wider, or 15 px higher
because the dimension chain above it has one more row. Nothing about that is an
error in the drawing, and nothing downstream can see it: by the time the plates
are millimetres they are a stack of floors that look plausible and are half a
metre out of register.

The tempting fix is to normalise each plate against its own bounding box, which
is what deriving the origin per-plate did. It is wrong, and it is wrong in the
direction that hides itself: the bounding box is a function of *content*, so an
upper floor that drops the entrance porch has a shorter envelope, and squaring
its corner to the ground floor's corner slides the entire floor sideways by the
depth of a porch that is not there. Every wall then stacks wrongly by the same
amount and every number in the report still reads clean.

What is aligned instead
-----------------------
The external envelope, as ``docs/MULTI_STOREY.md`` §3.4 asks - but by its *wall
lines*, not its bounding box. Exterior walls are continuous up a building, so a
vertical external wall at pixel x on the ground floor is at the same x on the
first floor plus whatever the sheet offset is. Collect those coordinates, and
the translation is the one that makes the most external wall length agree.

The search is a vote rather than a fit. Every difference between a reference
coordinate and a plate coordinate is a candidate translation; each candidate is
scored by how much external wall length lands within tolerance of a reference
line at that translation. The winner is the translation most of the envelope
agrees on, which is exactly the quantity a draughtsman means by "the floors line
up". A least-squares fit over the same points would be pulled by the walls that
genuinely differ between floors - which are the ones we most want ignored.

Two degrees of freedom only: no rotation, because both plates are already
deskewed by stage 2, and no scale, because stage 7 resolved one scale for the
whole building. Adding either would let a bad alignment absorb a real
disagreement between the sheets, and that disagreement is information - if the
envelopes do not match after translating, the plates may be different buildings,
or one may be a section rather than a plan, and the report has to say so.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.sketch import PlanSketch

#: A wall counts as axis-aligned for the purpose of contributing a coordinate if
#: it is within this of an axis. The same 8 degrees stage 4 snaps to.
_AXIS_TOLERANCE = 0.99  # |direction component| along the axis


@dataclass
class PlateGeometry:
    """The external envelope of one plate, in that plate's own pixels."""

    name: str
    #: ``(x, length)`` for every near-vertical external wall.
    verticals: list[tuple[float, float]] = field(default_factory=list)
    #: ``(y, length)`` for every near-horizontal external wall.
    horizontals: list[tuple[float, float]] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None

    @property
    def external_length(self) -> float:
        return sum(w for _, w in self.verticals) + sum(w for _, w in self.horizontals)


@dataclass
class Alignment:
    """Where one plate sits in the reference plate's pixel frame."""

    offset_px: Point
    agreement: float = 1.0
    """Fraction of this plate's external wall length that met a reference line."""

    method: str = "reference"
    residual_px: float = 0.0
    """Worst corner disagreement between the two envelopes after translating."""

    notes: list[str] = field(default_factory=list)


def envelope_of(
    sketch: PlanSketch,
    kept_indices: list[int],
    external_flags: list[bool],
    name: str,
) -> PlateGeometry:
    """Extract the alignment reference from one prepared plate.

    External walls if there are enough of them, every kept wall otherwise. The
    fallback matters more than it looks: on a sparse terrace plan the footprint
    mask can fail to close and nothing is classified external, and aligning a
    terrace on its internal partitions is far better than not aligning it.
    """
    external = [i for i in kept_indices if external_flags[i]]
    indices = external if len(external) >= 4 else kept_indices

    geometry = PlateGeometry(name=name)
    points: list[Point] = []
    for index in indices:
        wall = sketch.walls[index]
        direction = wall.direction
        length = wall.length_px
        if length <= 0:
            continue
        points.extend((wall.a, wall.b))
        if abs(direction.x) >= _AXIS_TOLERANCE:
            geometry.horizontals.append(((wall.a.y + wall.b.y) / 2.0, length))
        elif abs(direction.y) >= _AXIS_TOLERANCE:
            geometry.verticals.append(((wall.a.x + wall.b.x) / 2.0, length))

    if points:
        geometry.bbox = (
            min(p.x for p in points), min(p.y for p in points),
            max(p.x for p in points), max(p.y for p in points),
        )
    return geometry


def align(
    plates: list[PlateGeometry], mm_per_px: float, cfg: PipelineSettings
) -> tuple[list[Alignment], list[str]]:
    """Translate every plate onto ``plates[0]``.

    The first plate is the reference and is never moved: it is the floor the
    user sees in the review canvas, and moving it would move the drawing out
    from under their corrections.
    """
    if not plates:
        return [], []
    tolerance_px = max(cfg.plate_align_tolerance_mm / max(mm_per_px, 1e-6), 2.0)

    alignments = [Alignment(offset_px=Point(x=0.0, y=0.0), method="reference")]
    notes: list[str] = []
    reference = plates[0]

    for plate in plates[1:]:
        alignment = _align_one(reference, plate, tolerance_px)
        alignments.append(alignment)
        notes.extend(alignment.notes)

    if len(plates) > 1:
        moved = [
            f"{p.name} by ({a.offset_px.x:+.0f}, {a.offset_px.y:+.0f}) px"
            for p, a in zip(plates[1:], alignments[1:])
        ]
        notes.insert(
            0,
            f"Aligned {len(plates) - 1} plate(s) onto {reference.name} by external "
            f"envelope: " + "; ".join(moved),
        )
    return alignments, notes


# --------------------------------------------------------------------------- #
def _align_one(
    reference: PlateGeometry, plate: PlateGeometry, tolerance_px: float
) -> Alignment:
    dx, x_agreement = _best_translation(reference.verticals, plate.verticals, tolerance_px)
    dy, y_agreement = _best_translation(reference.horizontals, plate.horizontals, tolerance_px)

    # Weighted by which axis actually carried evidence: a plate whose vertical
    # walls all matched and whose horizontals did not should not be reported as
    # half-aligned overall, it should be reported as aligned in x.
    vertical_length = sum(w for _, w in plate.verticals)
    horizontal_length = sum(w for _, w in plate.horizontals)
    total = vertical_length + horizontal_length
    agreement = (
        (x_agreement * vertical_length + y_agreement * horizontal_length) / total
        if total > 0 else 0.0
    )

    method = "envelope"
    notes: list[str] = []
    if dx is None or dy is None or agreement < 0.25:
        # Too little of the envelope agreed for the vote to mean anything. Fall
        # back to squaring the bounding boxes - which is the weaker method, and
        # is stated to be, because it is the one that slides a floor when the
        # floors differ. Better than leaving a plate in its own sheet frame,
        # which slides it by the whole margin.
        fallback = _bbox_offset(reference, plate)
        if fallback is None:
            return Alignment(
                offset_px=Point(x=0.0, y=0.0),
                agreement=0.0,
                method="none",
                notes=[
                    f"{plate.name} could not be aligned to {reference.name} - neither "
                    "plate has a usable envelope. It is placed at its own sheet "
                    "coordinates, so it may not stack."
                ],
            )
        notes.append(
            f"{plate.name}: only {agreement:.0%} of the external envelope matched "
            f"{reference.name}, so it was squared up by bounding box instead. If the "
            "floors differ in outline this stacks them by the difference - check it "
            "in 3D."
        )
        offset = fallback
        method = "bbox"
    else:
        offset = Point(x=dx, y=dy)

    residual = _corner_residual(reference, plate, offset)
    if residual is not None and residual > tolerance_px:
        notes.append(
            f"{plate.name}: after aligning, its envelope still differs from "
            f"{reference.name} by {residual:.0f} px at the worst corner - more than a "
            "wall's thickness. The floors genuinely have different outlines, or one "
            "of these plates is not a plan of this building."
        )
    return Alignment(
        offset_px=offset,
        agreement=round(agreement, 4),
        method=method,
        residual_px=round(residual or 0.0, 2),
        notes=notes,
    )


def _best_translation(
    reference: list[tuple[float, float]],
    plate: list[tuple[float, float]],
    tolerance_px: float,
) -> tuple[float | None, float]:
    """The 1-D shift that puts the most of ``plate``'s wall length on a reference line.

    Every reference-minus-plate difference is a candidate, which is a complete
    enumeration rather than a search: the optimum must put at least one plate
    line exactly on a reference line, so no better translation exists outside
    this set. Both lists are the external walls of one floor, so this is a few
    hundred candidates at worst.
    """
    if not reference or not plate:
        return None, 0.0

    total = sum(w for _, w in plate)
    if total <= 0:
        return None, 0.0

    best_shift, best_score = None, -1.0
    for reference_coord, _ in reference:
        for plate_coord, _ in plate:
            shift = reference_coord - plate_coord
            score = sum(
                weight
                for coord, weight in plate
                if any(abs(coord + shift - r) <= tolerance_px for r, _ in reference)
            )
            # Ties go to the smaller movement. Two floors of one building are
            # drawn on sheets whose margins differ by a little, so of two shifts
            # that explain the envelope equally well the small one is the true
            # one - and a large tie is usually a repeating bay claiming its
            # neighbour's line.
            if score > best_score or (
                score == best_score and best_shift is not None and abs(shift) < abs(best_shift)
            ):
                best_shift, best_score = shift, score
    return best_shift, (best_score / total if total else 0.0)


def _bbox_offset(reference: PlateGeometry, plate: PlateGeometry) -> Point | None:
    if reference.bbox is None or plate.bbox is None:
        return None
    rx0, ry0, rx1, ry1 = reference.bbox
    px0, py0, px1, py1 = plate.bbox
    # Centres, not corners. With corners the whole error of a differing outline
    # lands on the far side of the building; with centres it is split, which is
    # the least-wrong placement available when we do not know which edge moved.
    return Point(
        x=((rx0 + rx1) - (px0 + px1)) / 2.0,
        y=((ry0 + ry1) - (py0 + py1)) / 2.0,
    )


def _corner_residual(
    reference: PlateGeometry, plate: PlateGeometry, offset: Point
) -> float | None:
    """Worst corner disagreement between the two envelopes after translating."""
    if reference.bbox is None or plate.bbox is None:
        return None
    rx0, ry0, rx1, ry1 = reference.bbox
    px0, py0, px1, py1 = plate.bbox
    return max(
        abs(px0 + offset.x - rx0),
        abs(py0 + offset.y - ry0),
        abs(px1 + offset.x - rx1),
        abs(py1 + offset.y - ry1),
    )
