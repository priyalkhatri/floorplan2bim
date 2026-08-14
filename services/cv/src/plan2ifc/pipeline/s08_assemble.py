"""Stage 8 - Pixels to millimetres, and extrude to a storey.

One affine transform, applied once, to everything:

    model_x = (px_x - x_min) * mm_per_px
    model_y = (y_max - px_y) * mm_per_px      <- the y flip: image y grows down,
                                                 BIM y grows up

The origin is placed at the building's lower-left bounding corner so the model
sits in positive coordinates near zero, which is what every BIM viewer expects
and what keeps float precision comfortable.

One frame for the whole building, not one per plate
---------------------------------------------------
That origin used to be derived from *this* sketch. With one plate that is the
same thing; with several it is the bug most likely to produce a plausible, wrong
model. Two sheets with different margins produce two origins, each plate's
lower-left corner is dragged to model (0, 0) independently, and the floors slide
relative to each other - walls that should stack end up half a metre apart, and
nothing in the file looks wrong. Worse, the amount they slide by depends on
*content*: an upper floor without the entrance porch has a narrower envelope, so
normalising its own bounding box shifts the whole floor sideways by the depth of
a porch that is not there.

So the frame is computed once, over every plate, after alignment
(:mod:`plan2ifc.pipeline.s07b_align` puts the plates in a common pixel frame
first). :func:`prepare` does the pruning that decides which geometry counts,
:func:`plate_frames` turns those per-plate origins into one shared frame, and
:func:`assemble` applies it. With a single plate all three collapse to exactly
what this stage did before, down to the byte.

This stage also decides which walls are external, because that is the one
classification that needs the whole plan in view: a wall is external if it lies
on the footprint boundary, not if it happens to be thick.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import (
    BuildingModel,
    Covering,
    LabelSource,
    Opening,
    Point,
    ScaleEstimate,
    Severity,
    Space,
    Stair,
    Storey,
    Wall,
    ensure_ccw,
    polygon_centroid,
    stable_id,
    storey_id_for,
)
from plan2ifc.pipeline.s04_vectorise import (
    enforce_junction_closure,
    off_axis_symbol_indices,
)
from plan2ifc.semantics.labeller import LabelDecision
from plan2ifc.sketch import PlanSketch, SketchOpening, SketchWall

#: Standard masonry thicknesses in Indian residential construction, in mm.
#: 115 is a half-brick partition, 230 a full-brick external wall, 150/200 are
#: the common AAC/concrete-block sizes, 75/100 are lightweight partitions.
STANDARD_WALL_THICKNESSES_MM = (75.0, 100.0, 115.0, 150.0, 200.0, 230.0, 300.0, 350.0)
_THICKNESS_SNAP_TOLERANCE = 0.14


def snap_thickness(measured_mm: float) -> tuple[float, bool]:
    """Snap a measured thickness to the nearest standard size, if close enough.

    A pixel measurement of a 230 mm wall lands somewhere in 205-245 mm depending
    on where the poche edge got anti-aliased. Leaving it there produces an IFC
    full of ``WAL-213`` and ``WAL-227`` types that no one can specify or price,
    and it inflates the type count for no information gain. Snapping within 14%
    turns them into ``WAL-230``, which is a real product.

    Anything outside the tolerance is left exactly as measured - we do not
    fabricate a standard thickness for a wall that genuinely is not one.
    """
    if measured_mm <= 0:
        return measured_mm, False
    nearest = min(STANDARD_WALL_THICKNESSES_MM, key=lambda s: abs(s - measured_mm))
    if abs(nearest - measured_mm) / nearest <= _THICKNESS_SNAP_TOLERANCE:
        return nearest, True
    return round(measured_mm, 1), False


class ImageToModel:
    """The single px -> mm transform. Also exposed to the UI for overlay drawing."""

    def __init__(self, mm_per_px: float, x_min: float, y_max: float) -> None:
        self.mm_per_px = mm_per_px
        self.x_min = x_min
        self.y_max = y_max

    def point(self, p: Point) -> Point:
        return Point(
            x=round((p.x - self.x_min) * self.mm_per_px, 3),
            y=round((self.y_max - p.y) * self.mm_per_px, 3),
        )

    def length(self, value_px: float) -> float:
        return round(value_px * self.mm_per_px, 3)

    def as_affine(self) -> list[float]:
        """Row-major 2x3: ``[a, b, tx, c, d, ty]``."""
        s = self.mm_per_px
        return [s, 0.0, -self.x_min * s, 0.0, -s, self.y_max * s]

    def inverse_affine(self) -> list[float]:
        s = self.mm_per_px
        return [1.0 / s, 0.0, self.x_min, 0.0, -1.0 / s, self.y_max]


@dataclass
class PlatePrep:
    """What pruning decided about one plate, before any millimetre exists.

    Split out of :func:`assemble` because the shared coordinate frame cannot be
    computed until *every* plate has been pruned: the origin is derived only
    from geometry that survives, so a title-block wall that is about to be
    dropped must not be allowed to vote on where the building's corner is - on
    any plate.

    ``sketch.walls`` is mutated in place by the junction closure, exactly as it
    was when this ran inside ``assemble``.
    """

    outside: set[int] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    origin_px: tuple[float, float] | None = None
    """``(x_min, y_max)`` over kept geometry, in this plate's own pixels."""

    def kept_indices(self, wall_count: int) -> list[int]:
        return [i for i in range(wall_count) if i not in self.outside]


def prepare(
    sketch: PlanSketch, footprint_mask: np.ndarray | None, cfg: PipelineSettings
) -> PlatePrep:
    """Decide which of a plate's walls are real, and where its corner is."""
    notes: list[str] = []

    outside = (
        _walls_outside_footprint(sketch, footprint_mask)
        | _walls_bounding_no_room(sketch, cfg)
        | _walls_thicker_than_masonry(sketch, cfg, notes)
        | _walls_inside_a_stair(sketch, notes)
    )

    # Door swings, leaves and other short diagonals. Removed here rather than in
    # stage 4 because they seal their own doorways while rooms are being flooded
    # - see the note in s04_vectorise.vectorise. By this point the rooms and the
    # scale are already settled, so dropping them can only improve the output.
    symbols, symbol_notes = off_axis_symbol_indices(
        sketch.walls, (sketch.height, sketch.width), cfg
    )
    # Never drop a wall that hosts an opening: the drawing told us there is a
    # door there, and a door needs something to sit in.
    hosting = {o.wall_index for o in sketch.openings}
    symbols -= hosting
    outside |= symbols
    notes.extend(symbol_notes)

    # Closing the junctions is the last geometric act, over exactly the wall set
    # that will be written. Doing it earlier would let the drops above reopen a
    # gap that had already been closed.
    kept_indices = [i for i in range(len(sketch.walls)) if i not in outside]
    if kept_indices:
        closed, closure_dropped, closure_notes = enforce_junction_closure(
            [sketch.walls[i] for i in kept_indices], cfg
        )
        survivors = [i for slot, i in enumerate(kept_indices) if slot not in closure_dropped]
        for slot, index in enumerate(survivors):
            sketch.walls[index] = closed[slot]
        outside |= {kept_indices[slot] for slot in closure_dropped}
        notes.extend(closure_notes)

    # The origin is derived only from geometry we are going to keep, so a pruned
    # title-block wall cannot shift the whole model's coordinate frame.
    all_px = [
        p
        for index, wall in enumerate(sketch.walls)
        if index not in outside
        for p in (wall.a, wall.b)
    ]
    all_px += [p for room in sketch.rooms for p in room.polygon]
    origin_px = (
        None if not all_px
        else (min(p.x for p in all_px), max(p.y for p in all_px))
    )
    return PlatePrep(outside=outside, notes=notes, origin_px=origin_px)


def plate_frames(
    mm_per_px: float,
    preps: list[PlatePrep],
    offsets: list[Point],
    fallback_heights: list[int],
) -> list[ImageToModel]:
    """One transform per plate, all sharing a single model origin.

    ``offsets`` are the alignment translations that carry each plate into the
    reference plate's pixel frame (see :mod:`plan2ifc.pipeline.s07b_align`); the
    reference plate's own offset is zero. A plate's transform is then the shared
    origin shifted back by its own offset, so the model-space result is the same
    as translating the pixels first and applying one transform to all of them -
    and no plate's coordinates are normalised against its own bounding box.

    With one plate this returns exactly what deriving the origin from that
    sketch returned before, which is what makes the change a no-op on every
    single-plate input.
    """
    corners = [
        (prep.origin_px[0] + offset.x, prep.origin_px[1] + offset.y)
        for prep, offset in zip(preps, offsets)
        if prep.origin_px is not None
    ]
    if corners:
        x_min = min(c[0] for c in corners)
        y_max = max(c[1] for c in corners)
    else:
        # No plate kept any geometry. Fall back to the page itself rather than
        # refusing: an empty model in the right frame is reviewable, and the
        # validator will say plainly that no walls were found.
        x_min, y_max = 0.0, float(max(fallback_heights, default=0))
    return [
        ImageToModel(mm_per_px, x_min=x_min - offset.x, y_max=y_max - offset.y)
        for offset in offsets
    ]


def assemble(
    sketch: PlanSketch,
    scale: ScaleEstimate,
    labels: list[LabelDecision],
    footprint_mask: np.ndarray | None,
    source_name: str,
    cfg: PipelineSettings,
    representation: str = "poche",
    *,
    prep: PlatePrep | None = None,
    transform: ImageToModel | None = None,
    storey: Storey | None = None,
    model: BuildingModel | None = None,
) -> tuple[BuildingModel, list[str]]:
    """Turn one pruned plate into model geometry on one storey.

    The four keyword arguments are what multi-plate needs and single-plate does
    not. Left unset they reproduce the old behaviour exactly: prune this sketch,
    derive the frame from it alone, put everything on a freshly-made Ground
    Floor, and return a new model. The runner supplies all four when there is
    more than one plate, so that the pruning is not repeated, the frame is
    shared, the storey is the one this plate describes, and every plate
    accumulates into the same :class:`BuildingModel`.
    """
    if prep is None:
        prep = prepare(sketch, footprint_mask, cfg)
    outside = prep.outside
    notes: list[str] = list(prep.notes)

    if transform is None:
        transform = plate_frames(
            scale.mm_per_px, [prep], [Point(x=0.0, y=0.0)], [sketch.height]
        )[0]

    if storey is None:
        # The ground floor sits on the plinth, not on the ground. Relative
        # geometry is unaffected - everything is placed relative to the storey -
        # but the model now stands at the height the drawing says it stands at.
        storey = Storey(
            id=storey_id_for(0, "Ground Floor"),
            name="Ground Floor",
            elevation_mm=cfg.plinth_height_mm,
            height_mm=cfg.storey_height_mm,
            source="plate",
            source_page=0,
        )
    if model is None:
        model = BuildingModel(
            source_name=source_name,
            storeys=[storey],
            scale=scale,
            image_size_px=(sketch.width, sketch.height),
            image_to_model=transform.as_affine(),
        )
    elif model.storey_by_id(storey.id) is None:
        model.storeys.append(storey)

    # -- walls -------------------------------------------------------------- #
    if outside:
        notes.append(
            f"Dropped {len(outside)} walls lying outside the building footprint "
            "(title block / dimension chain surviving as poche)"
        )

    external_flags = classify_external(sketch, footprint_mask, scale.mm_per_px, cfg)

    # Element ids are content-derived from *pixel* geometry, which is what keeps
    # a review correction alive across a re-solve. Two plates of one building
    # are drawn alike, though, and a typical floor repeated is drawn
    # identically - so on the second plate onwards that derivation collides with
    # the floor below and produces two walls with one id. Nothing raises:
    # ``wall_by_id`` returns whichever came first, ``openings_of`` nets three
    # floors of windows onto one wall, and the writer's ``{wall.id: entity}``
    # map hosts every floor's openings onto the topmost floor's walls. The file
    # opens. So the storey joins the derivation - but only from the second
    # storey on, so that a single-plate run's ids, and the review patches keyed
    # to them, are exactly what they always were.
    salt: tuple[str, ...] = () if model.storeys[0].id == storey.id else (storey.id,)

    def element_id(prefix: str, *parts: object) -> str:
        return stable_id(prefix, *parts, *salt)

    plate_walls: list[Wall] = []
    plate_openings: list[Opening] = []
    plate_spaces: list[Space] = []
    plate_coverings: list[Covering] = []

    wall_ids: list[str] = []
    snapped_count = 0
    for index, sketch_wall in enumerate(sketch.walls):
        if index in outside:
            wall_ids.append("")
            continue

        if representation == "line":
            # Nothing in a line drawing measures wall thickness - two rooms share
            # one stroke. Assume by role rather than inventing a measurement:
            # one brick externally, half a brick internally, which is what the
            # drawing means even though it does not draw it.
            thickness_mm = (
                cfg.assumed_external_thickness_mm
                if external_flags[index]
                else cfg.assumed_internal_thickness_mm
            )
            snapped = False
            measured_mm = thickness_mm
        else:
            measured_mm = max(50.0, transform.length(sketch_wall.thickness_px))
            thickness_mm, snapped = snap_thickness(measured_mm)
        snapped_count += int(snapped)
        wall = Wall(
            id=element_id(
                "wall",
                round(sketch_wall.a.x, 1), round(sketch_wall.a.y, 1),
                round(sketch_wall.b.x, 1), round(sketch_wall.b.y, 1),
            ),
            start=transform.point(sketch_wall.a),
            end=transform.point(sketch_wall.b),
            thickness_mm=thickness_mm,
            height_mm=sketch_wall.parapet_height_mm or cfg.wall_height_mm,
            is_external=external_flags[index],
            is_parapet=sketch_wall.parapet_height_mm is not None,
            confidence=round(sketch_wall.confidence, 3),
            notes=list(sketch_wall.notes)
            + ([f"measured {measured_mm:.0f}mm, snapped to standard"] if snapped else [])
            + (["thickness assumed (line drawing, not measurable)"]
               if representation == "line" else []),
        )
        model.walls.append(wall)
        plate_walls.append(wall)
        wall_ids.append(wall.id)
    if snapped_count:
        notes.append(
            f"{snapped_count}/{len(plate_walls)} walls snapped to a standard masonry thickness"
        )

    # -- openings ----------------------------------------------------------- #
    # Zipped against *this plate's* walls, not the model's. On the second plate
    # the model already holds the floor below, and indexing into it would host
    # every opening on the wrong storey's wall.
    by_index = {i: w for i, w in zip(
        [i for i in range(len(sketch.walls)) if i not in outside], plate_walls
    )}
    for sketch_opening in sketch.openings:
        wall = by_index.get(sketch_opening.wall_index)
        if wall is None:
            continue  # its host was pruned as being outside the building
        width_mm = transform.length(sketch_opening.width_px)
        distance_mm = transform.length(sketch_opening.centre_along_px)

        # Clamp so the void always lies wholly inside its host. An opening that
        # pokes out of the end of a wall produces an invalid boolean in IFC and
        # is the classic reason a file opens with errors in Revit.
        half = width_mm / 2.0
        if wall.length_mm <= width_mm + 20.0:
            model.add_diagnostic(
                "assemble", "opening_wider_than_wall",
                f"Discarded a {width_mm:.0f} mm opening that is wider than its "
                f"{wall.length_mm:.0f} mm host wall",
                Severity.WARN, [wall.id],
            )
            continue
        distance_mm = float(np.clip(distance_mm, half + 10.0, wall.length_mm - half - 10.0))

        # The tag also constrains the width. A main door is a 3'-6" leaf; a gap
        # measured at 1.5 m there means the detector swallowed the adjacent
        # window reveal, not that the house has a double front door. This is the
        # first point in the pipeline where a millimetre exists, so it is the
        # first point the sanity check can be made.
        width_mm, width_note = _width_from_tag(sketch_opening.tag, width_mm, cfg)
        height_mm, sill_mm = _vertical_extent(sketch_opening.kind, cfg)
        notes = [f"{k}={v}" for k, v in sketch_opening.evidence.items()]
        if sketch_opening.tag:
            # Put the label first: when a reviewer opens this element the thing
            # they need to see is what the drawing called it.
            notes.insert(0, f"tag={sketch_opening.tag}")
        notes.append(f"kind_source={sketch_opening.source}")
        notes.extend(sketch_opening.notes)
        if width_note:
            notes.append(width_note)

        opening = Opening(
            id=element_id("opn", wall.id, round(sketch_opening.centre_along_px, 1)),
            wall_id=wall.id,
            kind=sketch_opening.kind,
            distance_along_mm=round(distance_mm, 2),
            width_mm=round(width_mm, 2),
            height_mm=height_mm,
            sill_mm=sill_mm,
            confidence=round(sketch_opening.confidence, 3),
            notes=notes,
        )
        model.openings.append(opening)
        plate_openings.append(opening)

        chajja = _chajja_for(
            opening, wall, sketch.walls[sketch_opening.wall_index], sketch_opening,
            transform, footprint_mask, cfg, element_id,
        )
        if chajja is not None:
            model.coverings.append(chajja)
            plate_coverings.append(chajja)

    # -- spaces ------------------------------------------------------------- #
    for room, decision in zip(sketch.rooms, labels):
        polygon = ensure_ccw([transform.point(p) for p in room.polygon])
        px_centroid = polygon_centroid(room.polygon)
        space = Space(
            id=element_id("spc", round(px_centroid.x, 1), round(px_centroid.y, 1)),
            name=decision.name,
            long_name=decision.detail,
            suggested_name=decision.suggestion,
            polygon=polygon,
            label_source=decision.source,
            confidence=round(decision.confidence, 3),
            ocr_text=[t.text for t in room.tokens][:8],
            notes=list(room.notes),
        )
        if room.dimension is not None:
            space.printed_area_m2 = round(room.dimension.area_mm2 / 1_000_000.0, 3)
        model.spaces.append(space)
        plate_spaces.append(space)

    # -- stairs ------------------------------------------------------------- #
    plate_stairs: list[Stair] = []
    # A dog-leg is one staircase drawn as two flights with a landing between
    # them, so the storey is climbed by *all* of its risers, not by each flight's
    # separately. Dividing per flight gave medium.pdf a 218 mm rise on one half
    # and 277 mm on the other, for a stair whose two halves plainly climb the
    # same floor. The plan cannot show a rise at all - that is in the section -
    # so this is the one number here that is inferred, and it says so in the file.
    total_risers = sum(flight.tread_count for flight in sketch.stairs)
    for flight in sketch.stairs:
        x0, y0, x1, y1 = flight.bbox
        corners = [Point(x=x0, y=y0), Point(x=x1, y=y0), Point(x=x1, y=y1), Point(x=x0, y=y1)]
        polygon = ensure_ccw([transform.point(p) for p in corners])
        stair = Stair(
            id=element_id("stair", round(x0, 1), round(y0, 1)),
            polygon=polygon,
            tread_count=flight.tread_count,
            going_mm=round(transform.length(flight.going_px), 1),
            rise_mm=round(storey.height_mm / max(total_risers, 1), 1),
            width_mm=round(transform.length(flight.width_px), 1),
            confidence=0.8,
            notes=list(flight.notes),
        )
        model.stairs.append(stair)
        plate_stairs.append(stair)
    if plate_stairs:
        notes.append(
            f"{len(plate_stairs)} staircase(s): "
            + ", ".join(
                f"{s.tread_count} treads at {s.going_mm:.0f}mm going, "
                f"{s.rise_mm:.0f}mm rise" for s in plate_stairs
            )
        )

    # One plate, one storey, and everything this call produced sits on it.
    # Stamped over the plate's own elements rather than the model's, so that on
    # the second plate the floor below is not silently relabelled - which would
    # collapse the whole building onto its top storey without raising anything.
    for element in (
        *plate_walls, *plate_openings, *plate_spaces, *plate_coverings, *plate_stairs
    ):
        element.storey_id = storey.id

    notes.append(
        f"Assembled {len(plate_walls)} walls, {len(plate_openings)} openings, "
        f"{len(plate_spaces)} spaces at {scale.mm_per_px:.3f} mm/px"
    )
    return model, notes


# --------------------------------------------------------------------------- #
def _width_from_tag(
    tag: str, measured_mm: float, cfg: PipelineSettings
) -> tuple[float, str]:
    """Clamp a tagged opening's width to what that tag can plausibly be.

    Only ``MD`` and ``D2`` are clamped, and only when the measurement is outside
    a wide band. Plain ``D`` and the window tags carry no reliable width prior on
    these plans - a ``W`` is anything from a 2'-6" toilet light to an 8'-6" hall
    window - so imposing one there would replace a measurement with a guess.

    The exceptions are the tags whose width the schedule fixes: ``MD`` is a
    single 3'-6" leaf, and ``D1``/``D2`` are the narrow 2'-6" toilet and store
    door.
    For ``MD`` the error being corrected is the detector merging the door with
    the window reveal next to it, which is what produced a 1.5 m front door.
    """
    conventional = {
        "MD": cfg.main_door_width_mm,
        # D1 and D2 are the same door on these sheets - the narrow 2'-6" leaf on
        # a toilet or a store. simple.pdf numbers it D2, medium.pdf numbers it
        # D1, and both mean the schedule's small door rather than the 3'-0" D.
        "D1": cfg.narrow_door_width_mm,
        "D2": cfg.narrow_door_width_mm,
    }.get(tag)
    if conventional is None:
        return measured_mm, ""
    lo, hi = conventional * 0.65, conventional * 1.30
    if lo <= measured_mm <= hi:
        return measured_mm, ""
    return (
        conventional,
        f"width taken from the {tag} convention ({conventional:.0f} mm); "
        f"the measured gap was {measured_mm:.0f} mm, outside the plausible range",
    )


@lru_cache(maxsize=4)
def _outline_of(key: tuple, mask_bytes: bytes, shape: tuple) -> np.ndarray | None:
    mask = np.frombuffer(mask_bytes, np.uint8).reshape(shape)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea).astype(np.float32)


def _footprint_outline(footprint_mask: np.ndarray) -> np.ndarray | None:
    """The building's outer contour, traced once per plate.

    Every opening on a plate asks the same question of the same mask, and
    tracing a 1653 x 2339 contour per opening is 55 traces for one answer.
    """
    binary = np.ascontiguousarray((footprint_mask > 0).astype(np.uint8))
    return _outline_of(
        (binary.shape, int(binary.sum())), binary.tobytes(), binary.shape
    )


def _chajja_for(
    opening: Opening,
    wall: Wall,
    sketch_wall: SketchWall,
    sketch_opening: SketchOpening,
    transform,
    footprint_mask: np.ndarray | None,
    cfg: PipelineSettings,
    element_id=stable_id,
) -> Covering | None:
    """The projecting sunshade over one external opening, or None.

    Three conditions, and each is a real one rather than a filter for its own
    sake. The wall must be **external** - a chajja is weather protection and an
    internal door has no weather. The opening must not be a cased ``O``, which
    is a hole between two rooms. And we must be able to tell which way is
    *out*: the slab projects from the outer face, so a chajja on the wrong side
    would be a shelf in the bedroom.

    Which way is out is decided in pixel space against the footprint mask, for
    the same reason stage 8 does everything else there first - the affine
    transform flips y, so a normal computed after the transform points the
    opposite way, and probing the mask sidesteps the question entirely.

    It is decided by *comparing* the two sides, not by testing each against the
    boundary. Asking "is this point outside yet" needs a probe distance that
    clears the footprint's edge, and nothing here knows where that edge is: the
    footprint is sealed with a morphological close, so it stands proud of the
    masonry by however much the seal had to reach - 16 px past the face on
    ``medium.pdf``, against a probe of 22.6. Every chajja on the two side
    elevations cleared that by five pixels and every one on the rear elevation
    missed it by one, so the eight rear windows came out unshaded while their
    identical siblings around the corner were fine. Signed distance to the
    contour has no such threshold in it: out is simply the side that is nearer
    the boundary, and the answer does not depend on how far the probe reaches.
    """
    if not wall.is_external or opening.kind == "opening" or footprint_mask is None:
        return None

    outline = _footprint_outline(footprint_mask)
    if outline is None:
        return None

    centre_px = sketch_wall.a + sketch_wall.direction * sketch_opening.centre_along_px
    normal_px = sketch_wall.direction.perp()
    probe = max(sketch_wall.thickness_px * 1.5, 4.0)

    ahead = centre_px + normal_px * probe
    behind = centre_px - normal_px * probe
    # Positive inside, negative outside. Out is the smaller of the two.
    depth_ahead = cv2.pointPolygonTest(outline, (float(ahead.x), float(ahead.y)), True)
    depth_behind = cv2.pointPolygonTest(outline, (float(behind.x), float(behind.y)), True)

    # At a corner, or on a wall the contour does not follow, the two sides read
    # alike and there is no answer to give. A wall square to the boundary
    # separates them by the full 2 x probe; half of that is a wide margin and
    # still refuses the ambiguous cases.
    if abs(depth_ahead - depth_behind) < probe:
        return None
    outward_px = ahead if depth_ahead < depth_behind else behind

    centre_mm = transform.point(centre_px)
    outward = (transform.point(outward_px) - centre_mm).normalised()
    along = (transform.point(sketch_wall.b) - transform.point(sketch_wall.a)).normalised()

    half = opening.width_mm / 2.0 + cfg.chajja_overhang_mm
    inner = centre_mm - outward * (wall.thickness_mm / 2.0)
    outer = centre_mm + outward * (wall.thickness_mm / 2.0 + cfg.chajja_projection_mm)

    return Covering(
        id=element_id("cov", opening.id),
        opening_id=opening.id,
        wall_id=wall.id,
        polygon=[
            inner - along * half,
            outer - along * half,
            outer + along * half,
            inner + along * half,
        ],
        # The underside sits on the lintel, which is the opening's head.
        elevation_mm=round(opening.sill_mm + opening.height_mm, 2),
        thickness_mm=cfg.chajja_thickness_mm,
        notes=[
            f"chajja over {opening.kind} {opening.id}; projection and thickness are "
            "the drawing's convention, not a measurement"
        ],
    )


def _vertical_extent(kind: str, cfg: PipelineSettings) -> tuple[float, float]:
    """Height and sill for each opening kind, in millimetres.

    The sill is what actually distinguishes these in three dimensions. A
    ventilator emitted as a window - same 1200 mm height at a 900 mm sill -
    looks like a bathroom with a picture window, which is the artefact that
    made the toilets read wrongly in the 3D view.
    """
    if kind == "door":
        return cfg.default_door_height_mm, 0.0
    if kind == "opening":
        # A cased opening: door-height void, no leaf, no sill.
        return cfg.default_door_height_mm, 0.0
    if kind == "ventilator":
        return cfg.ventilator_height_mm, cfg.ventilator_sill_mm
    return cfg.default_window_height_mm, cfg.default_window_sill_mm


def _walls_inside_a_stair(sketch: PlanSketch, notes: list[str]) -> set[int]:
    """Drop segments lying within a flight. Nothing inside a stair is a wall.

    Clearing the treads out of the mask leaves a pocket whose boundary the
    vectoriser still traces, and the diagonals it draws across the corners of
    that pocket are not treads, not walls and not anything else - they are what
    a skeleton does at the corner of an empty box. The flight is already
    modelled, as an ``IfcStair``; there is nothing left inside it to keep.
    """
    if not sketch.stairs:
        return set()

    def within(index: int) -> bool:
        wall = sketch.walls[index]
        for flight in sketch.stairs:
            x0, y0, x1, y1 = flight.bbox
            if all(
                x0 <= point.x <= x1 and y0 <= point.y <= y1
                for point in (wall.a, wall.b)
            ):
                return True
        return False

    inside = {index for index in range(len(sketch.walls)) if within(index)}
    if inside:
        notes.append(
            f"Dropped {len(inside)} segments lying inside a staircase - the flight is "
            "an IfcStair, and nothing within it is a wall"
        )
    return inside


def _walls_thicker_than_masonry(
    sketch: PlanSketch, cfg: PipelineSettings, notes: list[str]
) -> set[int]:
    """Drop segments reporting a thickness no masonry has.

    Thickness is measured by how far the centreline sits from the edge of the
    ink, which is a sound question to ask of a wall and a meaningless one to ask
    of a *field* of ink. A stair's treads are a dozen parallel lines a tread
    apart; skeletonise that and the ridge runs diagonally through the middle of
    the field, a long way from any edge, so it comes back as a single wall
    reported at 1.2 to 2.4 m thick. Four of them cross ``medium.pdf``'s
    staircase.

    ``wall_thickness_max_px`` already states the rule - nothing in a dwelling is
    thicker than this - it was simply never applied to the vectorised walls, only
    to the mask. A segment over it is not a thick wall; it is not a wall.
    """
    if sketch.representation == "line":
        return set()  # nothing was measured, so there is nothing to disbelieve
    fat = {
        index
        for index, wall in enumerate(sketch.walls)
        if wall.thickness_px > cfg.wall_thickness_max_px
    }
    if fat:
        notes.append(
            f"Dropped {len(fat)} segments measuring over {cfg.wall_thickness_max_px}px "
            "thick - no masonry is, and a skeleton run through a field of hatching "
            "reports exactly this"
        )
    return fat


def _walls_bounding_no_room(sketch: PlanSketch, cfg: PipelineSettings) -> set[int]:
    """Indices of walls that do not bound any detected room.

    The footprint test alone is not enough. A staircase drawn *outside* the
    building - treads, side rails, an arrow - is line work thick enough to
    survive the poché filter, and because its rails touch the bottom external
    wall, sealing the footprint swallows the whole stair into the "enclosed"
    region. On the first real plan this stretched the model from 10.1 m to
    14.6 m tall and left a bare slab of wall standing in front of the house.

    A stronger rule, and a more meaningful one for BIM: **a wall earns its place
    by bounding a space.** Rooms are the one thing we know is enclosed, since
    they are extracted as closed regions by construction. Anything running past
    them - a stair, a section line, a north arrow, a boundary wall drawn for
    context - contributes nothing to the model and is dropped.

    A genuine wall bounding a room we failed to detect is dropped too. That is
    the right trade: a wall with no space on either side adds no quantity, no
    space boundary and no clash geometry.
    """
    if not sketch.rooms or not sketch.walls:
        return set()

    height, width = sketch.height, sketch.width
    room_mask = np.zeros((height, width), dtype=np.uint8)
    for room in sketch.rooms:
        polygon = np.array([p.as_tuple() for p in room.polygon], dtype=np.int32)
        cv2.fillPoly(room_mask, [polygon], 255)

    # How far a wall may sit from a room and still be said to bound it. A fixed
    # dilation by twice the thickest wall on the sheet was the bug: it is a
    # global number applied to a local question, so a thin stair rail 40 px from
    # the hall counted as bounding it because some *other* wall on the page was
    # 30 px thick. The reach has to be the wall's own thickness - masonry
    # touches the room it encloses.
    room_distance = cv2.distanceTransform(
        np.where(room_mask > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 3
    )

    # A floor under the reach, from how this drawing draws walls rather than
    # from this wall's own measurement.
    #
    # The reach is the wall's thickness because masonry touches what it
    # encloses - which is right, and assumes the thickness is right. It is a
    # measurement like any other, and where it under-reads the wall is judged
    # against a reach too short to arrive at the room it plainly bounds. On
    # `medium.pdf` the entrance lobby's side wall measured 6 px against 14-16 px
    # for every other external wall on the sheet, and was dropped for sitting
    # 8 px from a room: the lobby lost the wall on one side and the model came
    # out open at the corner.
    #
    # The median is the defensible floor. It is a statement about the drawing -
    # this is what a wall looks like here - where the maximum, which an earlier
    # version of this test used, is a statement about its single worst outlier.
    typical = float(np.median([w.thickness_px for w in sketch.walls]))

    orphans: set[int] = set()
    samples = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)
    for index, wall in enumerate(sketch.walls):
        direction = wall.direction
        reach = max(6.0, wall.thickness_px * 1.25, typical * 0.75)
        hits = 0
        # Sample along the wall, not just the midpoint: a long external wall may
        # bound a room over only part of its run.
        for t in samples:
            p = wall.a + direction * (wall.length_px * t)
            xi, yi = int(round(p.x)), int(round(p.y))
            if 0 <= yi < height and 0 <= xi < width and room_distance[yi, xi] <= reach:
                hits += 1
        # One sample is enough, now that the reach is the wall's own thickness.
        # Tightening the reach and demanding a majority of samples were two
        # fixes for the same bug, and applying both together over-corrected:
        # real external wall was dropped and the building came out 6% short.
        # The reach is the honest half of the pair - it encodes "masonry touches
        # what it encloses" - so the sample count stays permissive, which keeps
        # wall recall high where the brief asks for it.
        if hits < 1:
            orphans.add(index)

    # Never prune the majority - if rooms went wrong, this test is meaningless.
    if len(orphans) >= len(sketch.walls) * 0.6:
        return set()
    return orphans


def _walls_outside_footprint(sketch: PlanSketch, footprint_mask: np.ndarray | None) -> set[int]:
    """Indices of walls that lie outside the building.

    A title block, a scale bar or a dimension chain drawn with a heavy pen -
    which happens on a noisy phone photo, where sensor noise and JPEG ringing
    thicken every stroke - can survive the thickness filter and arrive here as
    walls. They are usually *outside* the building outline, and the damage is out
    of proportion to their number: one of them stretches the model's bounding box
    by a metre and drags every coordinate with it.

    The building outline is already known by this stage, so the test is simply
    "is the wall's midpoint outside it by more than its own thickness". Walls on
    the boundary (external walls, balcony parapets) have distance ~0 and are kept.
    """
    if footprint_mask is None or not sketch.walls:
        return set()

    contours, _ = cv2.findContours(
        (footprint_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return set()
    outline = max(contours, key=cv2.contourArea).astype(np.float32)

    outside: set[int] = set()
    for index, wall in enumerate(sketch.walls):
        mid = (wall.a + wall.b) * 0.5
        # Negative outside, positive inside.
        signed = cv2.pointPolygonTest(outline, (float(mid.x), float(mid.y)), True)
        if signed < -max(wall.thickness_px * 1.5, 6.0):
            outside.add(index)
    # Never prune everything - if the footprint is wrong we would erase the model.
    if len(outside) >= len(sketch.walls) // 2:
        return set()
    return outside


def classify_external(
    sketch: PlanSketch, footprint_mask: np.ndarray | None, mm_per_px: float, cfg: PipelineSettings
) -> list[bool]:
    """A wall is external if its centreline sits on the footprint boundary.

    Public because alignment needs it too: the external envelope is the one
    thing continuous up a building, so it is what plates are registered against
    (``docs/MULTI_STOREY.md`` §3.4), and that has to be known before the
    coordinate frame exists.

    Measured as the signed distance from the wall midpoint to the footprint
    contour: within half its own thickness of the boundary means it *is* the
    boundary. Thickness alone is not sufficient - a 230 mm party wall between two
    bedrooms is thick and internal.
    """
    if footprint_mask is None or not sketch.walls:
        return [w.thickness_px * mm_per_px >= cfg.external_wall_min_thickness_mm
                for w in sketch.walls]

    contours, _ = cv2.findContours(
        (footprint_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return [False] * len(sketch.walls)
    outline = max(contours, key=cv2.contourArea).astype(np.float32)

    flags: list[bool] = []
    for wall in sketch.walls:
        mid = (wall.a + wall.b) * 0.5
        # Positive inside, negative outside, zero on the contour.
        distance = abs(cv2.pointPolygonTest(outline, (float(mid.x), float(mid.y)), True))
        flags.append(distance <= max(wall.thickness_px, 3.0))
    return flags


def reconcile_printed_areas(model: BuildingModel, cfg: PipelineSettings) -> list[str]:
    """Cross-check each room's printed dimensions against the same room upstairs.

    The same argument as building-wide scale resolution, applied to the other
    number the drawing prints. A plan set draws one room on several sheets, and
    the printed dimension is meant to be the same on all of them - so when one
    sheet's string disagrees with the rest, that is not a room that changed size
    between floors, it is one OCR read that went wrong. It is the misread we can
    actually catch, because we have the same measurement three times.

    This is only possible because every plate is in one coordinate frame: the
    room on the first floor is identified as *the same room* by sitting inside
    the ground floor's polygon, which is only true once the floors are
    registered to each other. On the plan-set fixture it catches a bedroom whose
    ``3.23 X 3.23`` came back as ``3.23 X 4.23`` on one page out of three.

    The test is not a vote between the printed strings - with two sheets
    disagreeing a vote has no majority - it is whether a string agrees with what
    the room *measures*. One sheet prints a number that matches the measurement
    on its own floor; another prints one that contradicts it; and the room
    measures the same on every floor. Two independent lines of evidence then say
    which string is wrong, and neither of them is available from one plate.

    The guard is that last clause. If the measurements *disagree* across the
    floors, then the floors may genuinely differ - a bigger bedroom upstairs is
    a real thing to draw - and discarding the drawing's own number would be
    overruling the drawing on no evidence. So nothing is touched unless the
    geometry says the rooms are the same room.
    """
    if len(model.storeys) < 2:
        return []

    from plan2ifc.geometry.primitives import point_in_polygon

    tolerance = cfg.area_tolerance_pct / 100.0
    ground_id = model.storeys[0].id
    _, _, ground_spaces, _ = model.elements_on(ground_id)
    if not ground_spaces:
        return []

    upper = [s for s in model.spaces if model.storey_of(s).id != ground_id]
    groups: dict[str, list[Space]] = {s.id: [s] for s in ground_spaces}
    for space in upper:
        centroid = space.centroid
        match = next(
            (g for g in ground_spaces if point_in_polygon(centroid, g.polygon)), None
        )
        if match is None:
            match = min(
                ground_spaces,
                key=lambda g: g.centroid.distance_to(centroid),
                default=None,
            )
            if match is None or match.centroid.distance_to(centroid) > 1500.0:
                continue
        groups[match.id].append(space)

    notes: list[str] = []
    corrected = 0
    for members in groups.values():
        if len(members) < 2:
            continue

        # Is this the same room on every floor? Measured, not printed - the
        # printed numbers are what is on trial here.
        measured = [space.area_m2 for space in members if space.area_m2 > 0]
        if len(measured) < 2:
            continue
        consensus = sorted(measured)[len(measured) // 2]
        if consensus <= 0:
            continue
        if max(abs(area - consensus) for area in measured) / consensus > tolerance:
            continue  # the floors genuinely differ here; the drawing wins

        printed = [space for space in members if space.printed_area_m2]
        confirming = [
            space for space in printed
            if abs(space.printed_area_m2 - consensus) / consensus <= tolerance
        ]
        contradicting = [space for space in printed if space not in confirming]
        if not confirming or not contradicting:
            continue

        for space in contradicting:
            was = space.printed_area_m2
            space.printed_area_m2 = None
            space.notes.append(
                f"printed dimension read as {was:.2f} m2 here, but this room measures "
                f"{space.area_m2:.2f} m2 on every storey and another sheet prints that - "
                "treated as a misread and discarded"
            )
            corrected += 1
            model.add_diagnostic(
                stage="assemble",
                code="printed_area_disagrees_across_storeys",
                severity=Severity.INFO,
                message=(
                    f'"{space.name}" on {model.storey_of(space).name} prints '
                    f"{was:.2f} m2, but measures {space.area_m2:.2f} m2 - and the same "
                    f"room measures {consensus:.2f} m2 on every storey, which "
                    f"{len(confirming)} other sheet(s) print. The dimension string on "
                    "this sheet was misread; it is not being used."
                ),
                element_ids=[space.id],
            )

    if corrected:
        notes.append(
            f"Discarded {corrected} printed room dimension(s) that disagreed with the "
            "same room on other storeys - a cross-check only a plan set makes possible"
        )
    return notes


def add_scale_diagnostics(model: BuildingModel) -> None:
    """Complaints about scale, printed areas and unnamed rooms.

    Called by the runner once the last plate is assembled rather than by
    :func:`assemble` itself, because every one of these is a statement about the
    whole building: the scale is resolved once for all plates, and reporting
    "9 of 27 spaces could not be named" three times, once per floor, is three
    rows in the review list where the user needs one.
    """
    if model.scale.confidence < 0.45:
        model.add_diagnostic(
            "calibrate", "low_scale_confidence",
            f"Scale confidence is {model.scale.confidence:.0%} "
            f"(method: {model.scale.method.value}). Set the scale in the review step "
            "before using these quantities for anything costed.",
            Severity.ERROR,
        )

    for space in model.spaces:
        if space.printed_area_m2:
            error = abs(space.area_m2 - space.printed_area_m2) / space.printed_area_m2
            if error > 0.05:
                model.add_diagnostic(
                    "assemble", "area_mismatch",
                    f'"{space.name}": measured {space.area_m2:.2f} m2 vs printed '
                    f"{space.printed_area_m2:.2f} m2 ({error:.1%} apart)",
                    Severity.WARN if error < 0.15 else Severity.ERROR,
                    [space.id],
                )

    unnamed = [s for s in model.spaces if s.label_source in
               (LabelSource.UNKNOWN, LabelSource.AREA_HEURISTIC)]
    if unnamed:
        model.add_diagnostic(
            "semantics", "unnamed_spaces",
            f"{len(unnamed)} of {len(model.spaces)} spaces could not be named from the drawing",
            Severity.WARN, [s.id for s in unnamed],
        )
