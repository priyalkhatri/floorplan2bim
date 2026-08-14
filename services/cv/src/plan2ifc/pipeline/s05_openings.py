"""Stage 5 - Doors and windows, by bridging collinear wall gaps.

The model that does not work, and why
------------------------------------
The obvious approach is: walk each wall centreline and look for interior gaps in
the wall mask. It fails on contact with a real skeleton, because **the skeleton
terminates at an opening**. There is no poche in a doorway, so there is no
centreline through it either. Walking "along the wall" never enters the gap - the
wall ended at the reveal. Implemented that way, the detector finds exactly zero
openings on a plan full of doors, which is what it did.

The model that does work
------------------------
An opening is not a hole *in* a wall run; it is the **space between two collinear
wall runs**. So we look for pairs of wall segments that

  * point the same way (within 8 degrees),
  * lie on the same line (perpendicular offset under half a wall thickness),
  * have comparable thickness (within 50%),
  * have facing free ends separated by a plausible gap, and
  * have no wall poche anywhere in that gap.

Those are joined into one continuous wall, and the gap becomes an
``IfcOpeningElement`` hosted in it. That is also the correct BIM outcome: a wall
with a door in it is *one* wall with a void, not two walls with a coincidental
space between them. Quantity takeoff, wall schedules and space boundaries all
depend on it being one.

The gap bounds are expressed in wall thicknesses rather than millimetres,
because scale is not resolved until stage 7. An opening is between 1.2 and 12
wall thicknesses wide - which covers a 600 mm toilet window in a 230 mm external
wall (2.6x) and a 1200 mm balcony door in a 115 mm partition (10.4x), while
refusing to bridge the 5 m gap between two unrelated collinear walls.

Classifying door vs window
--------------------------
Three independent pieces of evidence, combined into a score:

* **Inside-band ink** - a window is drawn as 2-4 thin lines spanning the opening
  *within* the wall thickness. A door's opening is empty inside the band.
* **Swing-side ink** - a door has a leaf and a quarter-circle arc drawn to one
  side. A window has nothing there, or something symmetric.
* **Width prior** - Indian residential doors are 750-1200 mm, windows typically
  1200-1800 mm. Weak alone, decisive as a tie-break.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.geometry.index import PointIndex, SegmentIndex
from plan2ifc.geometry.primitives import (
    line_intersection,
    project_point_on_segment,
    undirected_angle_deg,
)
from plan2ifc.sketch import PlanSketch, SketchOpening, SketchWall, TextToken
from plan2ifc.vision.tags import OpeningTag, extract_opening_tags

#: Gap bounds as a multiple of the host wall's thickness. See module docstring.
MIN_GAP_RATIO = 1.2
MAX_GAP_RATIO = 12.0

#: Ink density at which each classifier channel counts as fully drawn. A window
#: reads ~14% inside the wall band (2-4 thin lines across the reveal); a door
#: reads ~10% on its swing side (the leaf and the arc). Normalising by these
#: makes the two channels comparable, which is what lets their sum stand for
#: "how much has been drawn here at all" - see :func:`_classify`.
_INSIDE_INK_SATURATION = 0.14
_SWING_INK_SATURATION = 0.10


def detect_openings(
    walls: list[SketchWall],
    wall_mask: np.ndarray,
    ink_mask: np.ndarray,
    mm_per_px_hint: float | None,
    cfg: PipelineSettings,
    representation: str = "poche",
    tokens: list[TextToken] | None = None,
) -> tuple[list[SketchWall], list[SketchOpening], list[str]]:
    """Bridge collinear gaps into openings, then name them from the drawing.

    Returns the *updated* wall list - shorter than the input, because segments
    either side of a doorway have been joined - along with the openings hosted
    in it.

    Type is decided by a strict precedence, most trustworthy first:

    1. **the tag printed beside the opening** (``MD``, ``D2``, ``W3``, ``V``).
       The drawing states the answer; we are not entitled to overrule it.
    2. **the outside-facing rule** - an untagged opening with one side outside
       the building is a window. Raster-to-Vector's fallback.
    3. **ink evidence** - swing arc versus window lines. Only where the first
       two are silent, because at this the literature's best is a coin flip.
    """
    notes: list[str] = []
    if len(walls) < 2:
        return walls, [], notes

    tags = extract_opening_tags(tokens or [], cfg.opening_tag_min_confidence)

    walls, gaps, bridge_notes = _bridge_collinear_gaps(
        walls, wall_mask, cfg, representation
    )
    notes.extend(bridge_notes)
    notes.extend(
        _bridge_gaps_to_crossing_walls(walls, gaps, tags, wall_mask, cfg, representation)
    )
    gaps, duplicate_note = _one_gap_per_doorway(gaps)
    notes.extend(duplicate_note)

    # Thin ink = everything drawn that is not wall poche: door arcs, window
    # lines, furniture, dimension lines, text.
    thin_ink = cv2.bitwise_and(ink_mask, cv2.bitwise_not(wall_mask))

    openings: list[SketchOpening] = []
    centres: list[Point] = []
    for wall_index, centre, free_length, raw_gap, pair_thickness in gaps:
        wall = walls[wall_index]
        # Two independent estimates of the opening width, and we take the larger:
        #
        # * the measured poché-free span, which is exact when the mask is clean;
        # * the endpoint distance less one wall thickness, which is the
        #   skeleton-retreat correction.
        #
        # The free span is the better measure at working resolution, but on a
        # low-DPI scan speckle inside the gap chops the run into pieces and it
        # under-reads badly - which is exactly what regressed the low-DPI cases
        # when the free span was used alone. The endpoint estimate degrades
        # gracefully there, so the maximum of the two is stable across both.
        endpoint_estimate = max(raw_gap - pair_thickness, 0.0)
        width_px = max(free_length, endpoint_estimate, 2.0)
        along = _distance_along(wall, centre)
        kind, confidence, evidence = _classify(
            wall, centre, width_px, thin_ink, mm_per_px_hint, cfg,
            # Whether this drawing labels its openings at all. Only then does
            # the *absence* of a label beside a gap carry any information.
            tagged_drawing=len(tags) >= cfg.min_tags_before_absence_is_evidence,
        )
        openings.append(
            SketchOpening(
                wall_index=wall_index,
                kind=kind,
                centre_along_px=along,
                width_px=width_px,
                confidence=confidence,
                evidence=evidence,
            )
        )
        centres.append(centre)

    # An opening is not always a gap. On a double-line drawing the window
    # symbol is drawn *inside* the masonry, so the wall never breaks and the
    # gap scan above cannot see it at all.
    if representation == "double_line":
        symbols, symbol_notes = _inked_masonry_openings(
            walls, wall_mask, ink_mask, openings, cfg
        )
        notes.extend(symbol_notes)
        for opening in symbols:
            openings.append(opening)
            centres.append(opening_centre(opening, walls[opening.wall_index]))

    # -- naming, in precedence order ---------------------------------------- #
    tag_notes = _apply_tags(openings, centres, tags, walls, mm_per_px_hint, cfg)
    notes.extend(tag_notes)

    # The outside-facing rule needs a footprint, which needs the openings sealed
    # first, so it cannot run here. The runner calls
    # :func:`refine_openings_with_outside` once it has that mask.
    # Openings named by a tag but never measured are *not* inserted here. Rooms
    # are flooded from a mask that stage 5 seals using these openings, so adding
    # unmeasured ones perturbs the seal and the room extraction that depends on
    # it - measured, that merged the hall with the entrance at 42 m2 and took
    # the printed-dimension scale match down with it. The runner calls
    # :func:`insert_openings_from_tags` after stage 6, when nothing downstream
    # can be disturbed. Same lesson as the off-axis symbols: do it late.
    notes.extend(_summarise_kinds(openings))
    notes.extend(unmatched_tag_notes(tags, openings))

    low = [o for o in openings if o.confidence < 0.55]
    if low:
        notes.append(f"{len(low)} openings are low confidence and flagged for review")
    return walls, openings, notes


#: A wall's masonry is hollow along its length and inked where a symbol sits in
#: it. Measured on medium.pdf: a plain stretch of a 15 px band carries its two
#: face lines and nothing else, ~40% ink across the section; a window stretch is
#: drawn solid and runs 90-100%. The threshold sits well clear of both.
_INKED_MASONRY_FRACTION = 0.72
#: Sampling step along the wall, in pixels. Fine enough to place a 600 mm
#: ventilator's ends within a few centimetres at any working resolution.
_SYMBOL_STEP_PX = 2.0


def _inked_masonry_openings(
    walls: list[SketchWall],
    wall_mask: np.ndarray,
    ink_mask: np.ndarray,
    existing: list[SketchOpening],
    cfg: PipelineSettings,
) -> tuple[list[SketchOpening], list[str]]:
    """Openings drawn *into* the masonry rather than as a break in it.

    Every other detector in this stage looks for a hole. That is the right
    question for a doorway, which really is a gap in the wall, and the wrong one
    for a window on a drawing that renders its walls as two faces: the window is
    drawn as a set of lines **between** those faces, and the wall runs
    unbroken past it. On ``medium.pdf`` the consequence was total - all fourteen
    windows were invisible to the gap scan, and the only ones that reached the
    model were the eight whose ``W`` label OCR happened to read, placed at the
    label with a conventional width rather than measured.

    The discriminator falls out of what makes the drawing a double-line drawing
    in the first place. A wall's masonry is *paper* - that is the cavity stage 3
    fills. A window's masonry is *ink*. So walk the wall, measure across it, and
    ask what fraction of its section was drawn on. A plain stretch answers with
    its two face lines and little else; a window answers with everything.

    Two guards keep junctions and jambs out. A crossing wall inks the section
    just as thoroughly as a window symbol does, and so does the cap drawn across
    a doorway's reveal - but both are about one wall thick, so anything shorter
    than a real opening is discarded. And a stretch overlapping an opening the
    gap scan already found is that opening, not a second one.
    """
    if not walls:
        return [], []

    height, width = wall_mask.shape[:2]
    thicknesses = [w.thickness_px for w in walls if w.thickness_px > 0]
    reference = _median(thicknesses) if thicknesses else 1.0
    min_gap, max_gap = _gap_bounds(reference, wall_mask, "double_line")
    taken = {index: [] for index in range(len(walls))}  # type: dict[int, list[tuple[float, float]]]
    for opening in existing:
        taken[opening.wall_index].append(
            (opening.centre_along_px - opening.width_px / 2.0,
             opening.centre_along_px + opening.width_px / 2.0)
        )

    found: list[SketchOpening] = []
    for index, wall in enumerate(walls):
        length = wall.length_px
        if length < min_gap:
            continue
        direction = wall.direction
        normal = direction.perp()
        half = max(wall.thickness_px, reference) / 2.0 + 1.0
        offsets = np.arange(-half, half + 0.5, 1.0)

        inked: list[bool] = []
        steps = int(length / _SYMBOL_STEP_PX)
        for step in range(steps + 1):
            base = wall.a + direction * (step * _SYMBOL_STEP_PX)
            band = symbol = 0
            for offset in offsets:
                probe = base + normal * float(offset)
                xi, yi = int(round(probe.x)), int(round(probe.y))
                if not (0 <= yi < height and 0 <= xi < width):
                    continue
                if wall_mask[yi, xi]:
                    band += 1
                    symbol += int(ink_mask[yi, xi] > 0)
            inked.append(band > 0 and symbol / band >= _INKED_MASONRY_FRACTION)

        for start, stop in _true_runs(inked):
            begin = start * _SYMBOL_STEP_PX
            end = stop * _SYMBOL_STEP_PX
            span = end - begin
            if not (min_gap <= span <= max_gap):
                continue
            centre_along = (begin + end) / 2.0
            if any(lo < end and begin < hi for lo, hi in taken[index]):
                continue
            found.append(
                SketchOpening(
                    wall_index=index,
                    kind="window",
                    centre_along_px=centre_along,
                    width_px=span,
                    confidence=cfg.layout_rule_confidence,
                    evidence={"inked_masonry": 1.0},
                    notes=[
                        "the masonry is drawn inked here and hollow either side, which on "
                        "this drawing is a window symbol set into an unbroken wall"
                    ],
                )
            )
            taken[index].append((begin, end))

    if not found:
        return [], []
    return found, [
        f"Found {len(found)} openings drawn into the masonry rather than as a gap - "
        "window symbols in a wall that never breaks"
    ]


def _true_runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Maximal ``[start, stop)`` index ranges where ``flags`` is true."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs


def _summarise_kinds(openings: list[SketchOpening]) -> list[str]:
    if not openings:
        return ["no openings detected"]
    counts: dict[str, int] = {}
    for opening in openings:
        counts[opening.kind] = counts.get(opening.kind, 0) + 1
    listed = ", ".join(f"{n} {k}{'s' if n != 1 else ''}" for k, n in sorted(counts.items()))
    from_tag = sum(1 for o in openings if o.source == "tag")
    note = f"{len(openings)} openings ({listed})"
    if from_tag:
        note += f"; {from_tag} named by the drawing's own tag"
    return [note]


# --------------------------------------------------------------------------- #
# Tag authority - ABGS nearest-symbol pairing
# --------------------------------------------------------------------------- #
def _apply_tags(
    openings: list[SketchOpening],
    centres: list[Point],
    tags: list[OpeningTag],
    walls: list[SketchWall],
    mm_per_px: float | None,
    cfg: PipelineSettings,
) -> list[str]:
    """Claim each opening by its nearest tag, and let the tag win.

    Assignment is greedy over *globally* sorted (tag, opening) distances rather
    than per-tag nearest, so two tags on the same wall cannot both claim the
    same gap and leave the other unnamed. That is the failure that put a window
    where the main door is: the front wall carries a ``W`` and an ``MD`` about a
    metre apart, and whichever we resolved first took both.
    """
    if not tags or not openings:
        return []

    # Radius in pixels. Before scale calibration mm_per_px is unknown, so fall
    # back to a multiple of the host wall thickness - the only length in the
    # drawing we can measure without knowing the scale.
    def radius_for(index: int) -> float:
        if mm_per_px:
            return cfg.opening_tag_search_radius_mm / mm_per_px
        return max(walls[openings[index].wall_index].thickness_px * 9.0, 40.0)

    pairs: list[tuple[float, int, int]] = []
    for ti, tag in enumerate(tags):
        for oi, centre in enumerate(centres):
            distance = (tag.centre - centre).norm()
            if distance <= radius_for(oi):
                pairs.append((distance, ti, oi))
    pairs.sort()

    claimed_tags: set[int] = set()
    claimed_openings: set[int] = set()
    notes: list[str] = []
    for distance, ti, oi in pairs:
        if ti in claimed_tags or oi in claimed_openings:
            continue
        claimed_tags.add(ti)
        claimed_openings.add(oi)

        tag = tags[ti]
        opening = openings[oi]
        was = opening.kind
        opening.kind = tag.kind
        opening.tag = tag.code
        opening.source = "tag"
        # Confidence now comes from how well we *read* the tag, not from how the
        # ink scored. A tag at OCR 96 is a near-certainty; one at 54 is not, and
        # should still reach the review list.
        opening.confidence = float(np.clip(0.55 + 0.45 * (tag.token.confidence / 100.0), 0.5, 0.98))
        opening.evidence["tag_ocr_confidence"] = round(tag.token.confidence, 1)
        opening.evidence["tag_distance_px"] = round(distance, 1)
        if was != tag.kind:
            opening.notes.append(
                f"drawing labels this {tag.code}; ink evidence had read it as a {was}"
            )
        if tag.notes:
            opening.notes.extend(tag.notes)

        # A main door is a wider leaf than an internal door. If the measured gap
        # came out door-sized but narrow, the tag tells us which prior to use.
        if tag.is_main_door and mm_per_px:
            measured_mm = opening.width_px * mm_per_px
            if measured_mm < cfg.main_door_width_mm * 0.7:
                opening.width_px = cfg.main_door_width_mm / mm_per_px
                opening.notes.append(
                    f"main door widened to {cfg.main_door_width_mm:.0f} mm from a measured "
                    f"{measured_mm:.0f} mm"
                )

    overruled = sum(
        1 for o in openings if o.source == "tag" and any("ink evidence had read" in n for n in o.notes)
    )
    if claimed_openings:
        note = f"{len(claimed_openings)} of {len(openings)} openings named from the drawing"
        if overruled:
            note += f"; {overruled} corrected against the ink"
        notes.append(note)
    return notes


#: Width in millimetres for an opening we know exists but could not measure,
#: by tag family. Indian residential convention: 3'-0" internal door, 4'-0"
#: window, 2'-0" ventilator, 3'-0" cased opening.
_ASSUMED_WIDTH_MM = {"door": 900.0, "window": 1200.0, "ventilator": 600.0, "opening": 900.0}


def insert_openings_from_tags(
    openings: list[SketchOpening],
    walls: list[SketchWall],
    tokens: list[TextToken] | None,
    mm_per_px: float | None,
    cfg: PipelineSettings,
    outside_mask: np.ndarray | None = None,
    anchors: list[tuple[str, Point]] | None = None,
) -> list[str]:
    """Place the openings the drawing named but the gap detector missed.

    Reporting a miss is better than hiding one, but it is not the end of the
    job: a door the drawing plainly draws, with a ``D`` written next to it,
    belongs in the model. The detector misses these when the doorway is bridged
    by a symbol - a swing arc drawn across the reveal leaves no poché-free span
    to measure - or when two openings sit close enough that the merge swallows
    one.

    So the tag becomes the *evidence of existence*, and the geometry falls back
    to convention: host it on the nearest wall at the tag's own position, with a
    conventional width. Confidence is set below the review threshold on purpose.
    The model then says "there is a door here, I could not measure it", which is
    what the brief asks for, rather than either silence or false precision.

    Called by the runner *after* rooms exist, so an unmeasured opening can no
    longer influence the mask those rooms are cut from.
    """
    if not cfg.insert_openings_from_unmatched_tags:
        return []
    tags = extract_opening_tags(tokens or [], cfg.opening_tag_min_confidence)
    if not tags:
        return []

    # Which tag *instances* went unused. An opening records its code, not the
    # tag object that claimed it, so identity matching does not work when two
    # tags share a code. Count per code instead: the surplus tags are unmatched.
    used: dict[str, int] = {}
    for opening in openings:
        if opening.tag:
            used[opening.tag] = used.get(opening.tag, 0) + 1

    pending: list[OpeningTag] = []
    seen: dict[str, int] = {}
    for tag in tags:
        seen[tag.code] = seen.get(tag.code, 0) + 1
        if seen[tag.code] > used.get(tag.code, 0):
            pending.append(tag)
    if not pending:
        return []

    # A host must be long enough to actually contain the opening, so the search
    # needs to know the width before it picks the wall. Estimating from what we
    # already measured on this drawing beats any constant: if every window here
    # came out 1.8 m, the one we missed is probably 1.8 m too.
    typical = {
        kind: _median(_plausible_widths(kind, openings, mm_per_px, walls))
        for kind in _ASSUMED_WIDTH_MM
    }

    inserted = 0
    split = 0
    skipped_no_wall = 0
    skipped_internal = 0
    for tag in pending:
        needed = typical.get(tag.kind) or 0.0
        host_index, along = _host_for_tag(
            tag, walls, cfg, min_length_px=needed * 1.1, anchors=anchors
        )
        if host_index is None:
            skipped_no_wall += 1
            continue

        wall = walls[host_index]

        # A W or V tag names an *exterior* opening on these plans - every window
        # in this drawing's own schedule is on an external wall, and a
        # ventilator is a light over a toilet, also external. Inserting one into
        # an internal partition put a window in the middle of the passage, in a
        # region that is open space rather than a room. If we can tell inside
        # from outside, require it.
        if (
            tag.kind in ("window", "ventilator")
            and outside_mask is not None
            and not _wall_faces_outside(wall, outside_mask)
        ):
            skipped_internal += 1
            continue

        # Two tags inside one measured opening means the detector merged them.
        # On the right elevation of simple.pdf the bedroom's two windows are
        # drawn close together and came back as a single 2.63 m opening, so the
        # second W had nowhere to go and was dropped. Splitting is better than
        # inserting: the total span was measured, only the division was missed.
        if _split_merged_opening(openings, tag, host_index, along, typical):
            split += 1
            continue

        width_mm = _ASSUMED_WIDTH_MM.get(tag.kind, 900.0)
        width_px = _assumed_width_px(
            tag.kind, width_mm, openings, wall, mm_per_px, family=tag.family
        )

        # Do not stack an inserted opening on top of a detected one. The margin
        # is half a width rather than a full one: openings on these plans sit
        # close together - a window and the door beside it are often less than
        # one window apart - and a full-width guard silently swallowed the third
        # window on the right elevation, which is the case that prompted this.
        if any(
            o.wall_index == host_index and abs(o.centre_along_px - along) < width_px * 0.5
            for o in openings
        ):
            continue
        # Nor let it hang off the end of its host.
        if wall.length_px <= width_px * 1.1:
            skipped_no_wall += 1
            continue
        along = float(np.clip(along, width_px / 2.0 + 2.0, wall.length_px - width_px / 2.0 - 2.0))

        openings.append(
            SketchOpening(
                wall_index=host_index,
                kind=tag.kind,
                centre_along_px=along,
                width_px=width_px,
                confidence=cfg.inserted_opening_confidence,
                evidence={
                    "tag_ocr_confidence": round(tag.token.confidence, 1),
                    "inserted_from_tag": 1.0,
                },
                notes=[
                    f"the drawing labels a {tag.code} here but no gap was measurable; "
                    f"placed at the tag with a conventional {width_mm:.0f} mm width "
                    "- check the width and position"
                ],
                tag=tag.code,
                source="tag",
            )
        )
        inserted += 1

    notes: list[str] = []
    if inserted:
        notes.append(
            f"Inserted {inserted} openings the drawing labelled but the detector missed, "
            "at conventional widths and flagged for review"
        )
    if skipped_no_wall:
        notes.append(
            f"{skipped_no_wall} labelled openings have no wall near enough to host them "
            "and are reported but not modelled"
        )
    if split:
        notes.append(
            f"Divided {split} merged openings the drawing tags as two"
        )
    if skipped_internal:
        notes.append(
            f"{skipped_internal} labelled windows/ventilators were not placed because the "
            "nearest wall is internal - a W on this drawing is an exterior opening"
        )

    notes.extend(_separate_overlapping_openings(openings, walls))
    return notes


def _split_merged_opening(
    openings: list[SketchOpening],
    tag: OpeningTag,
    host_index: int,
    along: float,
    typical: dict[str, float],
) -> bool:
    """Divide one over-wide opening into two when a second tag lands inside it.

    The bridging detector joins a run of clear wall into a single opening, so
    two openings separated by a narrow mullion or a short pier come back as one.
    The drawing knows better - it prints a tag over each.

    **Two openings of the same kind** are a mullioned pair. The pier between
    them is genuinely thin, so the measured total is still a fair measure of the
    pair, and it is divided: the span is measured, the division is inferred.

    **Two openings of different kinds** are a different fault, and the original
    version of this routine could not see it at all - it required the tag's kind
    to match the opening's, on the assumption that a merge could only ever be a
    pair of windows. On simple.pdf's right elevation the 2.6 m "window" is a
    window *and the door beside it*: the 43 px masonry pier between them is
    plainly black on the drawing and simply absent from the wall mask, so the
    detector bridged straight across both. A ``D`` tag lands squarely inside
    that span, 139 px along it, and was being thrown away by the kind test - the
    door was then re-inserted at a conventional width somewhere nearby and
    nudged clear of the window it was supposed to be beside.

    Where the two kinds differ, the total is *not* a measurement of either part,
    because it includes a pier we know we lost. So neither piece inherits it:
    each is placed at its own tag, at the width this drawing's other openings of
    that kind measure, anchored inside the span that was observed. On the case
    above that puts the door at [88, 196] px against a true [89, 207] and the
    window at [242, 427] against a true [254, 427] - both better than any
    arithmetic on a span that contains a wall.

    Returns True if a split happened.
    """
    typical_px = typical.get(tag.kind, 0.0)
    if typical_px <= 0:
        return False
    for opening in openings:
        if opening.wall_index != host_index:
            continue
        half = opening.width_px / 2.0
        low, high = opening.centre_along_px - half, opening.centre_along_px + half
        if not (low <= along <= high):
            continue

        if opening.kind != tag.kind:
            piece = _split_across_lost_pier(
                opening, tag, host_index, along, typical, low, high
            )
            if piece is None:
                continue
            openings.append(piece)  # safe: we return without advancing the loop
            return True
        # Only if it is wide enough to be two. A 1.6x threshold keeps a single
        # wide hall window whole and splits a genuine pair.
        if opening.width_px < typical_px * 1.6:
            continue

        piece = opening.width_px / 2.0
        left = opening.centre_along_px - piece / 2.0
        right = opening.centre_along_px + piece / 2.0
        note = (
            f"the drawing prints two {tag.code} tags across this span, so one measured "
            f"{opening.width_px:.0f}px opening was divided in two - the span is measured, "
            "the division is inferred"
        )
        openings.append(
            SketchOpening(
                wall_index=host_index, kind=opening.kind,
                centre_along_px=right, width_px=piece * 0.85,
                confidence=min(opening.confidence, 0.5),
                evidence={**opening.evidence, "split_from_merged": 1.0},
                notes=[note], tag=tag.code, source="tag",
            )
        )
        opening.centre_along_px = left
        opening.width_px = piece * 0.85
        opening.confidence = min(opening.confidence, 0.5)
        opening.notes.append(note)
        return True
    return False


def _split_across_lost_pier(
    opening: SketchOpening,
    tag: OpeningTag,
    host_index: int,
    along: float,
    typical: dict[str, float],
    low: float,
    high: float,
) -> SketchOpening | None:
    """Two kinds inside one span: recover both at their tags. See the caller.

    Mutates ``opening`` in place and returns the *new* piece for the caller to
    append, which keeps the list mutation out of the loop that is walking it.
    """
    new_width = typical.get(tag.kind, 0.0)
    kept_width = typical.get(opening.kind, 0.0)
    if new_width <= 0 or kept_width <= 0:
        return None
    # It has to be able to hold both, or this is one opening with a stray tag
    # near it rather than two openings with a pier lost between them.
    if opening.width_px < new_width + kept_width:
        return None

    note = (
        f"the drawing prints a {tag.code} and a {opening.tag or opening.kind} across one "
        f"measured {opening.width_px:.0f}px span, so the pier between them was not detected; "
        "each is placed at its own tag at this drawing's usual width for its kind, inside "
        "the span that was measured - the count and the kinds are the drawing's, the widths "
        "are conventional"
    )

    new_centre = min(max(along, low + new_width / 2.0), high - new_width / 2.0)
    # The opening that was already here keeps the far side of the span - the new
    # one has taken the side its tag points at.
    kept_centre = (
        high - kept_width / 2.0
        if new_centre <= opening.centre_along_px
        else low + kept_width / 2.0
    )

    piece = SketchOpening(
        wall_index=host_index, kind=tag.kind,
        centre_along_px=new_centre, width_px=new_width,
        confidence=min(opening.confidence, 0.5),
        evidence={**opening.evidence, "split_from_merged": 1.0,
                  "tag_ocr_confidence": round(tag.token.confidence, 1)},
        notes=[note], tag=tag.code, source="tag",
    )
    opening.centre_along_px = kept_centre
    opening.width_px = kept_width
    opening.confidence = min(opening.confidence, 0.5)
    opening.evidence["split_from_merged"] = 1.0
    opening.notes.append(note)
    return piece


def _separate_overlapping_openings(
    openings: list[SketchOpening], walls: list[SketchWall]
) -> list[str]:
    """Two openings must not occupy the same run of wall.

    The chajja convention is what makes this necessary. A single dashed sunshade
    is often drawn spanning a window *and* the door beside it - the drawing's own
    breakdown calls it a "combined dashed box" - so the two tags sit close
    together, project onto nearly the same point, and both get placed there. In
    the 3D view the door and window then interpenetrate.

    Where two overlap, the one that was actually *measured* keeps its place and
    the inserted one is nudged clear along the wall. If there is no room to nudge
    it, it is dropped: an opening we cannot place without overlapping another is
    worse than an opening reported as unplaced.
    """
    by_wall: dict[int, list[SketchOpening]] = {}
    for opening in openings:
        by_wall.setdefault(opening.wall_index, []).append(opening)

    moved, dropped = 0, []
    for wall_index, group in by_wall.items():
        if len(group) < 2 or not 0 <= wall_index < len(walls):
            continue
        wall = walls[wall_index]
        # Measured openings first, so they hold their ground and the inserted
        # ones are the ones that move.
        group.sort(key=lambda o: (bool(o.evidence.get("inserted_from_tag")), o.centre_along_px))
        placed: list[SketchOpening] = []
        for opening in group:
            clash = next(
                (
                    p for p in placed
                    if abs(p.centre_along_px - opening.centre_along_px)
                    < (p.width_px + opening.width_px) / 2.0
                ),
                None,
            )
            if clash is None:
                placed.append(opening)
                continue
            if not opening.evidence.get("inserted_from_tag"):
                placed.append(opening)   # never move something we measured
                continue

            need = (clash.width_px + opening.width_px) / 2.0 + 4.0
            lo = opening.width_px / 2.0 + 2.0
            hi = wall.length_px - opening.width_px / 2.0 - 2.0
            for candidate in (clash.centre_along_px + need, clash.centre_along_px - need):
                if lo <= candidate <= hi and not any(
                    abs(p.centre_along_px - candidate) < (p.width_px + opening.width_px) / 2.0
                    for p in placed
                ):
                    opening.centre_along_px = candidate
                    opening.notes.append(
                        "moved clear of the opening beside it; the drawing shares one "
                        "sunshade between them so the tags sit almost on top of each other"
                    )
                    moved += 1
                    placed.append(opening)
                    break
            else:
                dropped.append(opening)

    for opening in dropped:
        openings.remove(opening)

    notes = []
    if moved:
        notes.append(f"Separated {moved} inserted openings that overlapped a measured one")
    if dropped:
        notes.append(
            f"{len(dropped)} labelled openings could not be placed without overlapping "
            "another and are reported rather than modelled"
        )
    return notes


def probe_outward(
    target: np.ndarray,
    centre: Point,
    normal: Point,
    sign: int,
    max_px: float,
    run_px: float = 5.0,
) -> Point | None:
    """Step out from a wall centreline looking for ``target``.

    Returns the first point that begins an uninterrupted run of ``run_px``
    pixels inside ``target``, or ``None`` if the walk never finds one. Pass the
    outside mask to ask "does this side reach outdoors"; pass free space to ask
    "which room is on this side".

    This replaces ``centre + normal * (thickness * 1.5)``, which was wrong twice
    over and wrong silently both times. ``thickness_px`` is the *measured* pole
    of the centreline, and on these sheets it reads 5-7 px for a wall whose ink
    is 14 px across - so 1.5x it lands inside the poché, where every mask reads
    "not outside". And an external wall is commonly drawn as two lines with a
    cavity between them, so the first free pixel found on the way out is inside
    the wall rather than beyond it; only a *run* of free pixels means the walk
    has actually left the building.

    Everything downstream of "is this side outside" was resting on that probe:
    :func:`_wall_faces_outside` refused every ``W`` and ``V`` tag on
    ``medium.pdf`` as internal (twelve of them), :func:`refine_openings_with_outside`
    found both sides "inside" and so said nothing about any opening on the
    envelope, and the windows on the left elevation came back as doors - a 2.08 m
    one among them - because the ink was then the only voice left in the room.
    """
    limit = int(max(max_px, 1.0))
    run = 0
    for i in range(1, limit + 1):
        point = centre + normal * (float(i) * sign)
        if not _mask_at(target, point):
            run = 0
            continue
        run += 1
        if run >= run_px:
            return centre + normal * (float(i - run + 1) * sign)
    return None


def _probe_span(wall: SketchWall) -> float:
    """How far a probe may walk before giving up.

    Generous, because it has to clear a cavity wall drawn as two lines and the
    reveal beside an opening, and because walking too far can only ever find
    free space that is genuinely reachable in a straight line from the wall.
    """
    return max(wall.thickness_px * 6.0, 24.0)


def opening_centre(opening: SketchOpening, wall: SketchWall) -> Point:
    """The opening's pixel centre, rebuilt from its parametric position.

    Lets any later stage locate an opening without the detector's local
    variables - which is what makes the layout rules in
    :mod:`plan2ifc.pipeline.s05b_layout` possible at all.
    """
    t = opening.centre_along_px / max(wall.length_px, 1e-6)
    return wall.a + (wall.b - wall.a) * float(np.clip(t, 0.0, 1.0))


def outside_sides(
    opening: SketchOpening, wall: SketchWall, outside_mask: np.ndarray
) -> int:
    """How many of this opening's two sides reach outdoors: 0, 1 or 2."""
    centre = opening_centre(opening, wall)
    normal = wall.direction.perp()
    return sum(
        probe_outward(outside_mask, centre, normal, sign, _probe_span(wall)) is not None
        for sign in (1, -1)
    )


def _wall_faces_outside(wall: SketchWall, outside_mask: np.ndarray) -> bool:
    """True if either side of the wall is outdoors at its midpoint."""
    centre = wall.a + (wall.b - wall.a) * 0.5
    normal = wall.direction.perp()
    return any(
        probe_outward(outside_mask, centre, normal, sign, _probe_span(wall)) is not None
        for sign in (1, -1)
    )


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


#: What a measured opening of each kind may plausibly be, in millimetres, when
#: deciding what to learn from. Deliberately wider than the classifier's own
#: ranges: the point is to exclude nonsense, not to re-run the decision.
_PLAUSIBLE_WIDTH_MM = {
    "door": (600.0, 1500.0),
    "window": (450.0, 3000.0),
    "ventilator": (200.0, 1200.0),
    "opening": (450.0, 3600.0),
}


def _plausible_widths(
    kind: str,
    openings: list[SketchOpening],
    mm_per_px: float | None,
    walls: list[SketchWall] | None = None,
) -> list[float]:
    same = [o.width_px for o in openings if o.kind == kind]
    if mm_per_px:
        lo, hi = _PLAUSIBLE_WIDTH_MM.get(kind, (0.0, math.inf))
        within = [w for w in same if lo <= w * mm_per_px <= hi]
        return within or same
    if walls and kind in ("door", "opening"):
        # No scale yet, so measure against the only length this drawing gives
        # us for free: its own wall thickness. A doorway is several times the
        # wall it sits in; a stair tread is not much wider than one.
        thickness = _median([w.thickness_px for w in walls])
        if thickness > 0:
            within = [w for w in same if w >= thickness * _DOOR_MIN_WALL_MULTIPLE]
            return within or same
    return same


#: A doorway is at least this many wall thicknesses wide. 900 mm in a 150 mm
#: partition is six; the stair treads that poisoned the median were 1.7.
_DOOR_MIN_WALL_MULTIPLE = 2.5


def _assumed_width_px(
    kind: str,
    width_mm: float,
    openings: list[SketchOpening],
    wall: SketchWall,
    mm_per_px: float | None,
    family: str = "",
) -> float:
    """Width for an opening we know exists but never measured.

    Preference order: what this drawing's other openings of the same kind
    measure, then the convention converted through a known scale, then a
    multiple of the wall thickness. Scale is usually still unknown at this
    stage, which is why the first option matters.

    The median is taken over *plausible* widths only. A stair crossing a wall
    run comes back as a row of 265 mm "doors", and on ``medium.pdf`` there were
    eight of them - enough to drag the median door width to 465 mm, so every
    door the drawing labelled and the detector missed was then inserted at half
    a door. Learning from this drawing's own openings is right; learning from
    its detection failures is not, and a door narrower than a door is a
    detection failure by definition.
    """
    # Same tag family first. ``D`` and ``MD`` are both doors and are not the
    # same width - a main door is a wider leaf, by definition and by schedule -
    # so a median taken across the kind put every internal door on this drawing
    # in at the main door's 1052 mm.
    if family:
        same_family = _median(
            [o.width_px for o in openings if o.tag and _family_of(o.tag) == family]
        )
        if same_family > 0:
            return same_family
    if mm_per_px:
        return width_mm / mm_per_px
    measured = _median(_plausible_widths(kind, openings, mm_per_px, [wall]))
    if measured > 0:
        return measured
    return max(wall.thickness_px * 4.0, 12.0)


def _family_of(code: str) -> str:
    return "MD" if code.startswith("MD") else code[:1]


def _host_for_tag(
    tag: OpeningTag,
    walls: list[SketchWall],
    cfg: PipelineSettings,
    min_length_px: float = 0.0,
    anchors: list[tuple[str, Point]] | None = None,
) -> tuple[int | None, float]:
    """Nearest suitable wall, and where the tag projects onto it.

    Skipping walls that are too short matters: the nearest segment to a tag is
    often a 40 px stub beside the reveal, and picking it means the insertion is
    then abandoned for want of room. The wall the draughtsman meant is the long
    one just behind it.

    Two preferences beyond distance, because nearest-wall alone puts doors in
    places no one would build them:

    * **Square walls win.** These sheets are drawn orthogonally, so a diagonal
      segment in the wall set is an artefact - most often the chord of a door
      swing arc that survived vectorisation. Hosting a door tag on one produced
      exactly what it sounds like: toilet doors lying at thirty degrees across
      the corner of a 1.7 m room.
    * **A wall that separates the right two rooms wins.** A ``D`` printed
      between TOILET and BEDROOM names the door between them, and of the four
      walls near that tag only one has those two rooms on opposite sides. This
      is the difference between a door that opens from the bedroom into the
      toilet, which is how the flat is built, and one that opens from the
      toilet into the shaft, which is what nearest-wall chose.

    Both are *preferences*, applied as a distance discount rather than as a
    filter, so a tag whose only nearby wall is diagonal still gets hosted.
    """
    limit = cfg.inserted_opening_search_px

    def search(square_only: bool, right_rooms: bool) -> tuple[int | None, float]:
        best_index, best_score, best_along = None, math.inf, 0.0
        for index, wall in enumerate(walls):
            if wall.length_px < min_length_px:
                continue
            if square_only and not _is_axis_aligned(wall):
                continue
            point, t, distance = project_point_on_segment(tag.centre, wall.a, wall.b)
            if distance >= limit:
                continue
            if right_rooms and not _separates_expected_rooms(tag, wall, point, anchors):
                continue
            if distance < best_score:
                best_index, best_score, best_along = index, distance, t * wall.length_px
        return best_index, best_along

    # Escalating, not scoring. A discount was tried and is not enough: the wall
    # the tag is nearest to is very often the wrong one - the letters ``D1`` are
    # printed inside the toilet, so the nearest wall to them is whichever of the
    # toilet's four walls the draughtsman had room beside, and only one of those
    # four is the one with the bedroom on the other side. Distance decides
    # *within* a class of candidates, never between classes.
    for square_only, right_rooms in ((True, True), (True, False), (False, False)):
        if right_rooms and not anchors:
            continue
        index, along = search(square_only, right_rooms)
        if index is not None:
            return index, along
    return None, 0.0


#: cos(2.5 degrees). Deliberately tight. At the 10-degree tolerance stage 4
#: snaps to, four of this drawing's toilet doors were hosted on walls tilted
#: 5-6 degrees - segments square enough to pass a wall test and visibly askew
#: when a 900 mm leaf is drawn on them.
_SQUARE_COS = 0.999


def _is_axis_aligned(wall: SketchWall) -> bool:
    direction = wall.direction
    return max(abs(direction.x), abs(direction.y)) >= _SQUARE_COS


#: Which two rooms each tag family sits between. Only the families that are
#: *internal* by definition are listed: a ``W`` or a ``V`` is decided by the
#: envelope test that already exists, and asking a room-pair rule about an
#: external wall gets the wrong answer confidently - an external wall has rooms
#: on one side of it and weather on the other.
_BEDROOMS = frozenset({"bedroom", "master_bedroom"})
_TAG_ROOM_PAIRS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    # The attached toilet's door. Keyed by *code*, not family, because that is
    # what the sheet distinguishes: ``D1`` beside a toilet is the door into it,
    # and it is in the wall the toilet shares with the room it opens off.
    "D1": (frozenset({"toilet"}), _BEDROOMS | {"living"}),
    "O": (frozenset({"kitchen"}), frozenset({"living"})),
    "MD": (frozenset({"living"}), frozenset()),
    # A plain internal door opens off the circulation space. In a flat this
    # size that is the hall: the bedroom is entered from the hall, so anyone
    # arriving through the front door can walk into it. Hosting one on the
    # kitchen/bedroom partition instead - which is what nearest-wall chose,
    # because that partition is where the lettering fitted - gives a bedroom
    # you can only reach through the kitchen.
    "D": (frozenset({"living"}), _BEDROOMS | {"kitchen", "toilet"}),
}
_INTERNAL_TAG_FAMILIES = frozenset({"D", "MD", "O"})


def _separates_expected_rooms(
    tag: OpeningTag,
    wall: SketchWall,
    at: Point,
    anchors: list[tuple[str, Point]] | None,
) -> bool:
    """True if the rooms this tag sits between are on opposite sides of the wall.

    Measured at ``at`` - where the tag projects onto the wall - rather than at
    the wall's midpoint. A hall's wall runs the width of the flat and the rooms
    beside it change along its length, so the midpoint answers a question about
    a different doorway.
    """
    if not anchors or tag.family not in _INTERNAL_TAG_FAMILIES:
        return False
    near = _nearest_by_side(wall, at, anchors)
    pair = _TAG_ROOM_PAIRS.get(tag.code) or _TAG_ROOM_PAIRS.get(tag.family)
    if pair is None:
        # A plain internal door: any wall with a *different* room on each side
        # beats one with the same room on both, which is what a wall inside one
        # room - a stub, an arc chord - always is.
        return bool(near[0] and near[1] and near[0] != near[1])
    wanted_a, wanted_b = pair
    if not wanted_b:
        # One-sided: the main door has a hall behind it and a corridor in front,
        # and the corridor is the one space on these plans nobody labels.
        return near[0] in wanted_a or near[1] in wanted_a
    return (near[0] in wanted_a and near[1] in wanted_b) or (
        near[1] in wanted_a and near[0] in wanted_b
    )


def _nearest_by_side(
    wall: SketchWall, centre: Point, anchors: list[tuple[str, Point]]
) -> tuple[str | None, str | None]:
    """The nearest room name on each side of a wall, by perpendicular sign."""
    normal = wall.direction.perp()
    best: dict[int, tuple[float, str]] = {}
    for key, point in anchors:
        offset = point - centre
        side = 1 if (offset.x * normal.x + offset.y * normal.y) >= 0 else -1
        distance = offset.norm()
        if side not in best or distance < best[side][0]:
            best[side] = (distance, key)
    return (
        best.get(1, (0.0, None))[1],
        best.get(-1, (0.0, None))[1],
    )


def unmatched_tag_notes(
    tags: list[OpeningTag], openings: list[SketchOpening]
) -> list[str]:
    """Tags the drawing printed that we found no opening for.

    ABGS ignores this case and records the better behaviour only as a
    recommendation. The brief requires the recommendation: an opening the
    drawing named and we did not find is a *detection failure we have been told
    about*, and it belongs in the review list under its own name.
    """
    # Counted per code, not as a set: a plan with eight W tags and six windows
    # is missing two windows, and a set membership test says it is missing none.
    printed: dict[str, int] = {}
    for tag in tags:
        printed[tag.code] = printed.get(tag.code, 0) + 1
    matched: dict[str, int] = {}
    for opening in openings:
        if opening.tag:
            matched[opening.tag] = matched.get(opening.tag, 0) + 1

    missing = {
        code: n - matched.get(code, 0)
        for code, n in printed.items()
        if n - matched.get(code, 0) > 0
    }
    if not missing:
        return []
    listed = ", ".join(f"{code}x{n}" if n > 1 else code for code, n in sorted(missing.items()))
    return [
        f"the drawing labels {sum(missing.values())} opening(s) we did not find: {listed} "
        f"- these are missing from the model, not absent from the building"
    ]


# --------------------------------------------------------------------------- #
# Outside-facing fallback - Raster-to-Vector's rule
# --------------------------------------------------------------------------- #
def refine_openings_with_outside(
    openings: list[SketchOpening],
    walls: list[SketchWall],
    outside_mask: np.ndarray,
    cfg: PipelineSettings,
) -> list[str]:
    """An untagged opening with one side outside the building is a window.

    Liu et al. reach ~92% opening precision without ever separating doors from
    windows by appearance, because on a floor plan the two symbols genuinely
    are the same mark. They use exactly this rule instead, with the main door
    carved out - and the main door here is already handled, because it carries
    an ``MD`` tag and was claimed above.

    Only applied where no tag spoke, and only to *upgrade* a low-confidence ink
    guess: a confident swing arc still wins, because a door onto a balcony is
    real and does face outside.
    """
    if not cfg.enable_outside_facing_window_rule:
        return []

    candidates: list[SketchOpening] = []
    for opening in openings:
        if opening.source == "tag" or opening.confidence >= 0.6:
            continue
        if not 0 <= opening.wall_index < len(walls):
            continue
        wall = walls[opening.wall_index]
        if outside_sides(opening, wall, outside_mask) != 1:
            continue  # both sides inside, or both outside - the rule says nothing
        candidates.append(opening)

    if not candidates:
        return []

    # Liu et al.'s carve-out, and it is not optional: "we treat an opening as a
    # window if one side of the opening is outside ... **except for the main
    # door which sits next to the entrance**." Every dwelling has a front door,
    # and a front door faces outside, so applying the rule without the
    # exemption converts it into a window every time. On a tagged drawing this
    # never arises because the front door carries MD and was claimed already -
    # which is exactly why the exemption has to be here, for the drawings that
    # carry no tag at all.
    main_door = max(candidates, key=lambda o: o.evidence.get("swing_side_ink", 0.0))
    if main_door.evidence.get("swing_side_ink", 0.0) >= _MAIN_DOOR_MIN_SWING:
        candidates.remove(main_door)
        main_door.kind = "door"
        main_door.source = "outside_rule"
        main_door.confidence = max(main_door.confidence, 0.6)
        main_door.notes.append(
            "faces outside but carries the strongest door swing on the envelope, "
            "so it is taken as the main door rather than a window"
        )

    changed = 0
    for opening in candidates:
        if opening.kind != "window":
            opening.notes.append(
                "one side of this opening is outside the building, so it is taken as a window"
            )
        opening.kind = "window"
        opening.source = "outside_rule"
        opening.confidence = max(opening.confidence, 0.62)
        opening.evidence["faces_outside"] = 1.0
        changed += 1
    return [f"{changed} untagged openings resolved by the outside-facing rule"] if changed else []


#: Minimum swing-arc ink for an outside-facing opening to be exempted as the
#: main door. Below this there is no arc drawn at all and the opening is a
#: window whatever else is true of it.
_MAIN_DOOR_MIN_SWING = 0.02


def _mask_at(mask: np.ndarray, point: Point) -> bool:
    x, y = int(round(point.x)), int(round(point.y))
    if y < 0 or x < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
        return True  # off the page is unambiguously outside
    return bool(mask[y, x])


# --------------------------------------------------------------------------- #
# Bridging
# --------------------------------------------------------------------------- #
def _gap_bounds(
    thickness: float, wall_mask: np.ndarray, representation: str
) -> tuple[float, float]:
    """Plausible opening width, in pixels.

    On a poche drawing, wall thickness is the natural yardstick: an opening is
    1.2 to 12 wall thicknesses wide, which covers a 600 mm toilet window in a
    230 mm wall and a 1200 mm balcony door in a 115 mm partition.

    On a **line** drawing there is no thickness - every wall is one pen stroke -
    so that yardstick collapses to a couple of pixels and no doorway is ever wide
    enough to be bridged. There we fall back to the page, which is a decent proxy
    because a residential plan fills its sheet: a 900 mm door is roughly 3% of a
    10 m plan's diagonal.
    """
    if representation == "line":
        page_diagonal = float(np.hypot(*wall_mask.shape[:2]))
        return 0.006 * page_diagonal, 0.055 * page_diagonal
    return max(MIN_GAP_RATIO * thickness, 3.0), MAX_GAP_RATIO * thickness


def _bridge_collinear_gaps(
    walls: list[SketchWall],
    wall_mask: np.ndarray,
    cfg: PipelineSettings,
    representation: str = "poche",
) -> tuple[list[SketchWall], list[tuple[int, Point, float, float, float]], list[str]]:
    """Repeatedly join the best-scoring collinear pair until none remain.

    Greedy smallest-gap-first, one merge per pass, so the result does not depend
    on list order - a requirement for the deterministic-output guarantee.
    """
    walls = [
        SketchWall(a=w.a, b=w.b, thickness_px=w.thickness_px,
                   confidence=w.confidence, notes=list(w.notes))
        for w in walls
    ]
    # Openings are tracked in absolute coordinates while merging, because a
    # merge changes every distance-along on the walls it touches.
    absolute_gaps: list[tuple[int, Point, float, float, float]] = []
    merges = 0

    for _ in range(len(walls) + 4):
        best = _best_merge(walls, wall_mask, cfg, representation)
        if best is None:
            break
        i, j, centre, free_length, raw_gap, pair_thickness = best

        wi, wj = walls[i], walls[j]
        endpoints = [wi.a, wi.b, wj.a, wj.b]
        far_a, far_b = max(
            ((p, q) for idx, p in enumerate(endpoints) for q in endpoints[idx + 1:]),
            key=lambda pair: pair[0].distance_to(pair[1]),
        )
        merged = SketchWall(
            a=far_a,
            b=far_b,
            thickness_px=_merged_thickness(wi, wj),
            confidence=min(wi.confidence, wj.confidence),
            notes=sorted({*wi.notes, *wj.notes, "bridged across an opening"}),
        )

        keep = [k for k in range(len(walls)) if k not in (i, j)]
        remap = {old: new for new, old in enumerate(keep)}
        new_walls = [walls[k] for k in keep]
        new_walls.append(merged)
        merged_index = len(new_walls) - 1

        rebased: list[tuple[int, Point, float, float, float]] = []
        for host, point, free_len, raw, th in absolute_gaps:
            rebased.append(
                (merged_index if host in (i, j) else remap[host], point, free_len, raw, th)
            )
        rebased.append((merged_index, centre, free_length, raw_gap, pair_thickness))

        walls, absolute_gaps = new_walls, rebased
        merges += 1

    notes = [f"Bridged {merges} collinear gaps into openings; {len(walls)} walls remain"]
    return walls, absolute_gaps, notes


def _best_merge(
    walls: list[SketchWall],
    wall_mask: np.ndarray,
    cfg: PipelineSettings,
    representation: str = "poche",
) -> tuple[int, int, Point, float, float, float] | None:
    best: tuple[float, int, int, Point, float, float, float] | None = None

    # Only walls whose free ends are close to each other can ever bridge, so an
    # endpoint grid replaces the all-pairs scan. This loop runs once per merge,
    # so the naive version was O(n^3) and did not finish on a real apartment
    # sheet with ~1,100 segments.
    thicknesses = [w.thickness_px for w in walls] or [1.0]
    _, global_max_gap = _gap_bounds(max(thicknesses), wall_mask, representation)
    endpoints: list[Point] = []
    owner: list[int] = []
    for i, wall in enumerate(walls):
        endpoints.extend([wall.a, wall.b])
        owner.extend([i, i])
    grid = PointIndex(endpoints, max(global_max_gap, 4.0))
    junctions = SegmentIndex([(w.a, w.b) for w in walls], cell=max(global_max_gap, 16.0))
    weld = cfg.junction_weld_radius_px

    for i in range(len(walls)):
        neighbours = {
            owner[k]
            for p in (walls[i].a, walls[i].b)
            for k in grid.query(p, global_max_gap)
        }
        for j in sorted(neighbours):
            if j <= i:
                continue
            wi, wj = walls[i], walls[j]
            if undirected_angle_deg(wi.b - wi.a, wj.b - wj.a) > 8.0:
                continue

            thickness = (wi.thickness_px + wj.thickness_px) / 2.0
            # Thickness agreement is a sanity check, not an identity test. The
            # two sides of one doorway are the same wall, but the *measured*
            # thickness either side differs whenever a door swing, a window
            # symbol or a perpendicular wall widens the poche near one reveal.
            # At a 50% tolerance real doorways were being refused, and each
            # refusal merged two rooms. 0.6 recovers those without letting a
            # 115 mm partition bridge to a 230 mm external wall running collinear
            # past it - which 0.8 did, and which cost 9 points of wall F1.
            #
            # It is also only a test when both sides actually measured
            # something. Thickness is estimated across a *run* of poche, so a
            # fragment shorter than the wall is thick has no run to measure - it
            # is reporting a corner, a jamb return or a skeleton stub, and its
            # number is an artefact rather than evidence. simple.pdf's
            # bottom-right corner fragment is 27 px long beside a 32 px wall and
            # reads 12.6 px thick; refusing to bridge to it on that basis cost
            # the third window of the right elevation. Where the fragment is too
            # short to have a thickness, the gap, offset and free-span tests are
            # what stand between us and a false bridge.
            measured = _thickness_is_measured(wi, wj) and _thickness_is_measured(wj, wi)
            if measured and abs(wi.thickness_px - wj.thickness_px) > 0.6 * max(
                wi.thickness_px, wj.thickness_px
            ):
                continue

            min_gap, max_gap = _gap_bounds(thickness, wall_mask, representation)

            pair = min(
                (
                    (p.distance_to(q), p, q)
                    for p in (wi.a, wi.b)
                    for q in (wj.a, wj.b)
                ),
                key=lambda t: t[0],
            )
            gap, pi, pj = pair
            if not (min_gap <= gap <= max_gap):
                continue

            # Both ends being joined must be **free**. An opening is the space
            # between two reveals, and a reveal is a wall run that stopped
            # because there is a hole. A run whose end already sits on another
            # wall stopped because that wall was in the way: the space past it
            # is the far side of a T-junction, not a doorway in this wall, and
            # bridging from it invents masonry across open floor.
            #
            # simple.pdf: the Pooja Room's west wall ends on the partition below
            # it at (792, 885), and Bedroom 2's east wall begins 165 px further
            # down at (792, 1050). They are collinear, the span between them is
            # clear, and 165 px reads as a plausible 1.3 m opening - so the pair
            # search joined them and ran a wall straight across the open passage
            # in front of Toilet 2, with a phantom opening in it. The give-away
            # is in the classifier's own evidence: 0.0 pane ink, 0.0 swing ink,
            # score exactly 0.0. Nothing at all is drawn there, because there is
            # nothing there.
            #
            # This is the exact complement of _bridge_gaps_to_crossing_walls,
            # which bridges a *free* end up to a wall crossing in front of it.
            # A free end reaching a crossing wall is a doorway; an end already
            # on one is a junction. Both rules turn on the same distinction.
            bridge = pj - pi
            if _stopped_at_a_crossing_wall(
                pi, bridge, i, j, walls, junctions, weld
            ) or _stopped_at_a_crossing_wall(pj, bridge, i, j, walls, junctions, weld):
                continue
            # And the same question asked of the mask, which is not affected by
            # where the crossing wall happens to have been split into segments.
            if _masonry_crosses(pi, bridge, thickness, wall_mask) or _masonry_crosses(
                pj, bridge, thickness, wall_mask
            ):
                continue

            # Collinear: the *shorter* run's endpoints must sit on the longer
            # one's **infinite line**, within half a thickness. Distance to the
            # finite segment is the wrong measure here - the whole point is that
            # the endpoints are far apart along the line, which is the gap we
            # are trying to find.
            #
            # Measuring this symmetrically, as a max over all four endpoint-line
            # pairs, looks more rigorous and is in fact backwards. A segment's
            # direction is only known to within the pixel noise on its two ends,
            # so a short segment's infinite line pivots freely; projecting the
            # *other* wall's far endpoint onto it multiplies that pivot by the
            # lever arm between them. On simple.pdf's right elevation the 957 px
            # external wall and the 27 px corner fragment below it are collinear
            # to 0.2 px at the joint, yet the fragment's 6.2 deg tilt threw the
            # wall's far endpoint 129 px off its line against a 13 px allowance,
            # and the third window was never bridged. The longer the wall - the
            # better we know its direction - the more certainly the old test
            # refused it, which is exactly the wrong way round. Direction
            # disagreement is already bounded by the 8 deg angle test above; all
            # this test has to establish is that the two runs share one line,
            # and the longer run is the one entitled to define it.
            longer, shorter = (wi, wj) if wi.length_px >= wj.length_px else (wj, wi)
            offset = max(
                _perpendicular_offset(shorter.a, longer),
                _perpendicular_offset(shorter.b, longer),
            )
            if offset > max(2.0, 0.6 * thickness):
                continue

            # The two segments must face each other, not overlap. If the far end
            # of one projects inside the other, they are parallel duplicates.
            if _overlaps(wi, wj):
                continue

            free_fraction, centre, free_length = _free_span_in_gap(
                wall_mask, pi, pj, thickness
            )
            if free_fraction < _MIN_FREE_SPAN:
                continue
            if free_length < min_gap:
                continue

            score = gap / max(thickness, 1.0)
            if best is None or (score, i, j) < (best[0], best[1], best[2]):
                best = (score, i, j, centre, free_length, gap, thickness)

    if best is None:
        return None
    _, i, j, centre, free_length, raw_gap, thickness = best
    return i, j, centre, free_length, raw_gap, thickness


def _bridge_gaps_to_crossing_walls(
    walls: list[SketchWall],
    gaps: list[tuple[int, Point, float, float, float]],
    tags: list[OpeningTag],
    wall_mask: np.ndarray,
    cfg: PipelineSettings,
    representation: str = "poche",
) -> list[str]:
    """Bridge a doorway whose far reveal is a **crossing** wall, not a collinear one.

    The module's model - "an opening is the space between two collinear wall
    runs" - has one blind spot, and it is a common plan: the doorway at the
    *end* of a partition, where the far jamb is formed by the external wall the
    partition runs into. There is no collinear run on the far side to pair with,
    because the far side is a wall crossing at 90 degrees. The pair search finds
    nothing, the doorway is never bridged, and the partition is left dangling in
    mid-air a doorway short of the wall it meets.

    On simple.pdf that is the door between Bedroom 1 and the hall, and until now
    it was being closed *by accident*: :func:`s04_vectorise.close_free_ends`
    extends a dangling end, but only where the end sits on a leak path, and that
    end was on a leak path solely because the third right-hand window was also
    missing. Bridging that window sealed the leak, the extension stopped firing,
    and Bedroom 1 merged with the hall at 42 m2 - one bug hiding another, in a
    stage three removes away. Repairing a hole should not depend on there being
    a second hole elsewhere.

    So the doorway is bridged here instead, where openings belong: the wall is
    extended to the crossing wall and the span it crossed becomes an
    ``IfcOpeningElement``, which is both the right BIM answer and self-sealing
    for the room flood.

    **Only where the drawing says so.** The guard is tag authority, not
    geometry. Extending free ends on geometric evidence alone is measured and
    rejected: with the leak-path test removed, area MAPE went 2.04 -> 3.19% and
    two plans regressed by 0.15 headline, because a stub partition inside a room
    also "reaches" a wall and extending it cuts the room in two. A ``D`` printed
    across the span is not a guess about what is there, and a plan with no tag
    near the span gets no bridge.
    """
    if not tags:
        return []

    claimed = [centre for _index, centre, _free, _raw, _th in gaps]
    bridged = 0

    for index, wall in enumerate(walls):
        thickness = wall.thickness_px
        min_gap, max_gap = _gap_bounds(thickness, wall_mask, representation)
        for which in ("a", "b"):
            point = wall.a if which == "a" else wall.b
            ray = wall.direction * (-1.0 if which == "a" else 1.0)

            # A free end only - but "free" means *not run into the side of
            # something*, which is not the same as "touching nothing".
            #
            # A wall that dies against the flank of another has the far side of
            # a T-junction beyond it, and there is no doorway to find there. A
            # wall that ends where another wall also ends has turned a corner,
            # and a corner is the commonest place on any plan to put a door
            # beside. On medium.pdf that is every flat's bedroom door: the
            # hall/bedroom wall stops at the foot of the kitchen partition, the
            # D is printed immediately east of it, and the far jamb is the
            # toilet's west wall 84 px away. Refusing every touching end left
            # all eight of them unbridged, and with them the bedroom flooded
            # into the hall in all eight flats - 24 rooms for 32.
            if _masonry_crosses(point, ray, wall.thickness_px, wall_mask):
                continue

            # The nearest wall this end is pointing squarely at.
            hit_point, hit_distance = None, None
            for other in walls:
                if other is wall:
                    continue
                if undirected_angle_deg(wall.b - wall.a, other.b - other.a) < 60.0:
                    continue
                crossing = line_intersection(point, point + ray, other.a, other.b)
                if crossing is None:
                    continue
                # Forward along the ray, and inside the crossing wall's own
                # extent - a wall that ends before the ray reaches it is not a
                # reveal, it is a coincidence of two infinite lines.
                distance = (crossing - point).dot(ray)
                if not min_gap <= distance <= max_gap:
                    continue
                _p, t, offset = project_point_on_segment(crossing, other.a, other.b)
                if not (0.0 <= t <= 1.0) or offset > max(2.0, other.thickness_px):
                    continue
                if hit_distance is None or distance < hit_distance:
                    hit_point, hit_distance = crossing, distance
            if hit_point is None:
                continue

            # The span has to be empty. Same measure the collinear search uses,
            # so a pier or a return in the way disqualifies it identically.
            free_fraction, centre, free_length = _free_span_in_gap(
                wall_mask, point, hit_point, thickness
            )
            if free_fraction < _MIN_FREE_SPAN or free_length < min_gap:
                continue

            # Tag authority: the drawing has to name an opening *here*, and here
            # has to mean beside this span rather than somewhere within a door's
            # width of it. The looser test scales the wrong way: it is satisfied
            # more easily the longer the span, because a long span's centre is
            # no further from a distant tag than a short one's - so the biggest
            # extensions, which are the ones most likely to be wrong, faced the
            # weakest test.
            #
            # On ``medium.pdf`` that let each corridor wall run 2.2 m on into the
            # entrance lobby, where the drawing has no wall at all, on the
            # strength of an ``MD`` printed against the flat above. The lobby
            # then had two walls through the middle of it and two 2 m doorways
            # in them, and the walls were kept alive by the doorways.
            reach = free_length * 0.5 + thickness * 2.0
            if not any(tag.centre.distance_to(centre) <= reach for tag in tags):
                continue
            # And it must not be a span the collinear pass already claimed.
            if any(centre.distance_to(other) <= max_gap * 0.5 for other in claimed):
                continue

            if which == "a":
                wall.a = hit_point
            else:
                wall.b = hit_point
            wall.notes.append("extended to a crossing wall across a tagged doorway")
            gaps.append((index, centre, free_length, hit_distance, thickness))
            claimed.append(centre)
            bridged += 1
            break  # one repair per wall; the other end is re-judged next pass

    if not bridged:
        return []
    return [
        f"Bridged {bridged} tagged doorway(s) whose far jamb is a crossing wall "
        "rather than a collinear run"
    ]


def _masonry_crosses(
    point: Point, along: Point, thickness: float, wall_mask: np.ndarray
) -> bool:
    """Does masonry run across this point, athwart the direction we want to bridge?

    Both bridges need this and both used to ask it of the *wall list*: does this
    end land inside another wall's extent? That answer depends on where the
    other wall happens to have been split, and on a real sheet it is split at
    every junction. ``medium.pdf``'s corridor walls are cut into one segment per
    storey-row, so each party wall meets one exactly at a **segment end**, the
    interior test says "not a crossing", and the two flats' party walls - which
    are collinear, 100 px apart, and well inside the gap bounds - get bridged
    into a single wall straight across the building's only corridor, with a
    front door in it. Nine corridor segments instead of one corridor, in a
    building whose every flat opens off it.

    The mask cannot be split. Probe perpendicular to the bridge direction, out
    past the wall's own thickness, on both sides:

    * **ink both sides** - something runs across here and this end died against
      it. What lies beyond belongs to the far side of that wall, not to a
      doorway in this one.
    * **ink on one side, or neither** - the masonry turns or simply stops, and
      this end is a reveal. That is every flat's bedroom door on this sheet: the
      hall/bedroom wall stops at the foot of the kitchen partition, and the
      partition comes down from the north without continuing south.
    """
    normal = along.perp().normalised()
    reach = max(thickness, 3.0)
    return all(
        any(
            _mask_at(wall_mask, point + normal * (sign * reach * step))
            for step in (1.0, 1.5, 2.0)
        )
        for sign in (1.0, -1.0)
    )


def _stopped_at_a_crossing_wall(
    point: Point,
    along: Point,
    i: int,
    j: int,
    walls: list[SketchWall],
    junctions: SegmentIndex,
    weld: float,
) -> bool:
    """Did this run stop at a wall *crossing* it, rather than at a reveal?

    Three conditions, and all three are needed. Merely *touching* another wall
    is not enough - that was tried, and it halved the opening count: after
    welding, skeletonisation leaves short stubs at almost every jamb, so a
    perfectly ordinary doorway reveal touches something too.

    What makes this end a junction rather than a reveal is that the wall it
    touches (a) runs **across** the direction we want to bridge in, (b) actually
    contains the point within its own masonry, and (c) **continues past it on
    both sides**. That last one is what separates a crossing from a tee-in: a
    partition that ends at a door jamb stops there, and its far end is the jamb;
    a wall that the run died against carries on either side of the meeting
    point, and the space beyond it belongs to whatever is on the other side.
    """
    for k in junctions.near_point(point, weld):
        if k in (i, j):
            continue
        other = walls[k]
        if undirected_angle_deg(along, other.b - other.a) < 60.0:
            continue
        _p, t, distance = project_point_on_segment(point, other.a, other.b)
        if distance <= max(other.thickness_px / 2.0, 2.0) and 0.05 < t < 0.95:
            return True
    return False


def _thickness_is_measured(wall: SketchWall, against: SketchWall) -> bool:
    """Did this segment actually measure a thickness, or just report a corner?

    Thickness is estimated across a *run* of poche. A segment shorter than the
    wall is thick has no run: it is a corner block, a jamb return or a skeleton
    stub, and the number it carries is an artefact of where the skeleton
    happened to stop rather than evidence about the masonry. simple.pdf's
    bottom-right corner fragment is 27 px long beside a 32 px external wall and
    reports 12.6 px thick, which is not a thin wall - it is not a wall at all,
    it is the corner of a thick one.

    Used in exactly two places, and it has to be the same test in both: whether
    a thickness *disagreement* may veto a bridge, and whether that thickness may
    be averaged into the bridged wall. Letting those two drift apart is what
    broke this the first time - see :func:`_merged_thickness`.
    """
    return wall.length_px >= max(wall.thickness_px, against.thickness_px)


def _merged_thickness(wi: SketchWall, wj: SketchWall) -> float:
    """Thickness of the wall formed by bridging ``wi`` and ``wj``.

    Length-weighted when both sides measured something, which is the honest
    average of two independent estimates. But a fragment we just refused to
    judge on thickness must not be averaged in either - if its number is not
    evidence for the comparison it is not evidence for the mean.

    That asymmetry was not hypothetical. Bridging simple.pdf's third right-hand
    window pulled the external wall's thickness from 32.0 to 26.9 px, because
    the 27 px corner fragment on the far side of the window was averaged in at
    its artefactual 12.6. ``MAX_GAP_RATIO * thickness`` then fell to 353 px -
    just under the 370 px window-and-door span further up the *same* wall, which
    stopped being bridged as a result. That left a 2.6 m hole in the envelope,
    the flood escaped through it, and the 27.6 m2 hall vanished from the model:
    one window recovered, one room lost, several stages downstream of the cause.
    """
    if _thickness_is_measured(wi, wj) == _thickness_is_measured(wj, wi):
        total = (wi.length_px + wj.length_px) or 1.0
        return (wi.thickness_px * wi.length_px + wj.thickness_px * wj.length_px) / total
    return wi.thickness_px if _thickness_is_measured(wi, wj) else wj.thickness_px


def _corrected_width(gap_px: float, wall: SketchWall) -> float:
    """Subtract the skeleton's retreat from each reveal.

    Measuring an opening as the distance between two wall *centreline* endpoints
    systematically overestimates it. Skeletonisation pulls a free end back from
    the physical wall face by roughly half the wall's thickness (the medial axis
    of a rectangle stops short of its end by exactly that), and it happens at
    both reveals - so the measured gap is about one full wall thickness too wide.

    Measured on the benchmark plan before this correction: a 900 mm door read as
    1011 mm, a 1500 mm window as 1775 mm, a 2000 mm window as 2285 mm. The
    over-reads are 111, 275 and 285 mm against wall thicknesses of 115, 230 and
    230 mm - one thickness, as predicted. After correcting, the same three read
    896, 1545 and 2055 mm, all inside 3%.
    """
    return max(gap_px * 0.35, gap_px - wall.thickness_px)


def _perpendicular_offset(point: Point, wall: SketchWall) -> float:
    """Distance from ``point`` to the infinite line through ``wall``."""
    direction = wall.direction
    if direction.norm() < 1e-9:
        return point.distance_to(wall.a)
    return abs((point - wall.a).cross(direction))


def _overlaps(wi: SketchWall, wj: SketchWall) -> bool:
    """True if the two collinear segments cover any common along-axis extent."""
    direction = wi.direction
    origin = wi.a
    ti = sorted(((wi.a - origin).dot(direction), (wi.b - origin).dot(direction)))
    tj = sorted(((wj.a - origin).dot(direction), (wj.b - origin).dot(direction)))
    return min(ti[1], tj[1]) - max(ti[0], tj[0]) > 1.0


#: Corridor fraction, at each end, excluded from the poche test. The
#: morphological opening in stage 3 rounds wall ends, so the ~1 thickness of
#: corridor next to each reveal is genuinely ambiguous - it reads as poche
#: whether or not there is an opening. Sampling it made every real window look
#: 15-30% "occupied" and rejected the bridge. We test the middle instead.
_CORRIDOR_MARGIN = 0.15
_MAX_POCHE_IN_GAP = 0.12
#: A gap counts as an opening when at least this fraction of it is clear of
#: poché. Below 0.6 a wall running past another wall would qualify; above ~0.8
#: a doorway whose reveal is fragmented by a window jamb is refused, which is
#: exactly the failure that lost a house's main entrance.
_MIN_FREE_SPAN = 0.55


def _free_span_in_gap(
    wall_mask: np.ndarray, p1: Point, p2: Point, thickness: float
) -> tuple[float, Point, float]:
    """Longest poché-free run inside the corridor between two wall ends.

    Returns ``(free_fraction, centre_of_run, run_length_px)``.

    This replaces a simple "is there any poché in the gap?" veto, which was
    rejecting real doorways. The reason is worth stating because it is not
    obvious: **the skeleton does not end where the wall ends.** Where a window
    jamb or a return fragments the poché near a wall's end, skeletonisation
    stops early and the centreline can finish 80-90 px - three wall thicknesses -
    short of the actual masonry. The corridor between two such endpoints then
    contains a stub of real wall at one side, the veto measured 24% occupancy,
    and the main entrance door of a house was silently discarded. Losing that one
    opening punched a hole in the external wall, which let the room flood escape,
    which dragged an outdoor staircase into the building and merged the hall with
    a bedroom.

    Measuring the longest *free* run instead is both more forgiving and more
    precise: a stub attached to one reveal no longer disqualifies the opening,
    a genuine pier in the middle of the gap still does (it splits the run in
    two), and the run itself measures the opening between its true reveals -
    which is a better width than endpoint distance minus a fudge factor.
    """
    length = p1.distance_to(p2)
    steps = max(8, int(length))
    direction = (p2 - p1).normalised()
    normal = direction.perp()
    height, width = wall_mask.shape[:2]

    covered: list[bool] = []
    for i in range(steps + 1):
        t = i / steps
        base = Point(x=p1.x + (p2.x - p1.x) * t, y=p1.y + (p2.y - p1.y) * t)
        hit = False
        for offset in (-thickness * 0.25, 0.0, thickness * 0.25):
            probe = base + normal * offset
            xi, yi = int(round(probe.x)), int(round(probe.y))
            if 0 <= yi < height and 0 <= xi < width and wall_mask[yi, xi] > 0:
                hit = True
                break
        covered.append(hit)

    best_start = best_end = -1
    run_start = None
    for i, is_covered in enumerate([*covered, True]):
        if not is_covered and run_start is None:
            run_start = i
        elif is_covered and run_start is not None:
            if best_start < 0 or (i - run_start) > (best_end - best_start):
                best_start, best_end = run_start, i
            run_start = None

    if best_start < 0:
        return 0.0, (p1 + p2) * 0.5, 0.0

    t0 = best_start / steps
    t1 = best_end / steps
    centre = Point(
        x=p1.x + (p2.x - p1.x) * (t0 + t1) / 2,
        y=p1.y + (p2.y - p1.y) * (t0 + t1) / 2,
    )
    return (t1 - t0), centre, (t1 - t0) * length


def _wall_ink_in_gap(wall_mask: np.ndarray, p1: Point, p2: Point, thickness: float) -> float:
    """Fraction of the gap corridor's *middle* covered by wall poche.

    A genuine opening is empty of poche. If poche is present, the two segments
    are separated by something real - a pier, a column, a perpendicular wall -
    and must not be bridged.
    """
    h, w = wall_mask.shape[:2]
    length = p1.distance_to(p2)
    steps = max(6, int(length))
    direction = (p2 - p1).normalised()
    normal = direction.perp()
    hits = total = 0
    for i in range(steps + 1):
        t = i / steps
        if t < _CORRIDOR_MARGIN or t > 1.0 - _CORRIDOR_MARGIN:
            continue
        base = Point(x=p1.x + (p2.x - p1.x) * t, y=p1.y + (p2.y - p1.y) * t)
        for offset in (-thickness * 0.25, 0.0, thickness * 0.25):
            probe = base + normal * offset
            xi, yi = int(round(probe.x)), int(round(probe.y))
            if 0 <= yi < h and 0 <= xi < w:
                total += 1
                if wall_mask[yi, xi] > 0:
                    hits += 1
    return hits / total if total else 1.0


def _distance_along(wall: SketchWall, point: Point) -> float:
    _, t, _ = project_point_on_segment(point, wall.a, wall.b)
    return t * wall.length_px


#: How close two bridged gaps' centres must be before they are the same doorway,
#: as a fraction of the wall's own thickness. Two real openings are separated by
#: a pier; the duplicates this catches are a fifth of a pixel apart.
_SAME_DOORWAY = 0.5


def _one_gap_per_doorway(
    gaps: list[tuple[int, Point, float, float, float]],
) -> tuple[list[tuple[int, Point, float, float, float]], list[str]]:
    """Drop gaps that are a second reading of a doorway already bridged.

    A wall arrives from the vectoriser as several collinear runs, and a doorway
    with a stub either side of it can be bridged by more than one pairing of
    them. Both bridges are correct about the doorway and both produce a merged
    wall, so the drawing ends up with two walls on one line - one inside the
    other - and the same hole recorded twice.

    That is worse than a duplicate opening, because the two copies are then
    measured along *different* walls. On ``simple.pdf`` the master bedroom's
    doorway was bridged at x=706.5 and again at x=706.7; the second copy was
    filed against the shorter of the two walls, and its distance-along - correct
    for that wall - put it 273 px away, inside the toilet. The model came out
    with two doors into a 1.7 m² cubicle, one of them in unbroken masonry.

    Compared on the *absolute* centre, which is the one quantity that survives
    every merge and every re-hosting, and therefore the only place the two are
    still recognisably the same hole.
    """
    kept: list[tuple[int, Point, float, float, float]] = []
    dropped = 0
    for gap in gaps:
        _index, centre, _free, _raw, thickness = gap
        reach = max(thickness * _SAME_DOORWAY, 1.0)
        if any(centre.distance_to(other[1]) <= reach for other in kept):
            dropped += 1
            continue
        kept.append(gap)
    if not dropped:
        return gaps, []
    return kept, [
        f"Dropped {dropped} gap(s) that were a second bridge across a doorway already "
        "found - one doorway, two pairings of the wall runs either side of it"
    ]


#: How much two collinear walls of one thickness must share before they are one
#: wall. A couple of pixels covers the rounding where two runs were welded at a
#: junction; anything more is one piece of masonry described twice.
_WALL_OVERLAP_PX = 2.0

#: How far apart two walls' centrelines may sit and still be the same line.
#: Deliberately small - these are walls that were the *same* run, so their
#: centrelines differ by weld rounding and nothing else.
_WALL_COLLINEAR_PX = 2.0


def merge_overlapping_walls(sketch: PlanSketch) -> list[str]:
    """Two collinear walls of one thickness that overlap are one wall.

    The topology repair in stage 4 joins walls that share an *endpoint*, and the
    duplicate filter beside it removes walls that are exactly equal. Neither sees
    the case where one wall runs into the middle of another, because that pair
    shares no node and is not a duplicate - so it survives to the writer as two
    overlapping solids on one line.

    It is not a shape any detector produces. It is made later, by the steps that
    *lengthen* a wall so it can host an opening asserted on it: two neighbours on
    the same run each grow towards the other and end up sharing 600 mm of
    masonry. On ``medium.pdf`` that happens three times, and every symptom of it
    is visible in the 3-D view rather than in any number:

    * the two solids z-fight along the overlap, which is the flicker the model
      shows on the rear elevation;
    * the window is a void in one of them only, so the other wall stands solid
      *through* the glass and the opening reads at the wrong size.

    Merging is the whole fix. The openings move with their wall - re-measured
    from the survivor's own start, because ``centre_along_px`` is relative to it -
    and nothing else in the model changes.
    """
    walls = sketch.walls
    if len(walls) < 2:
        return []

    # The survivor is *replaced* by the wall spanning both, so its own geometry
    # changes too. Keep the originals: they are the only frame in which an
    # opening's stored distance-along still means what it meant when it was
    # measured, and both sides of a merge need them.
    original = list(walls)

    absorbed: dict[int, int] = {}
    for i, first in enumerate(walls):
        if i in absorbed:
            continue
        for j in range(i + 1, len(walls)):
            if j in absorbed:
                continue
            second = walls[j]
            if not _same_line(first, second):
                continue
            if not _overlaps_by(first, second, _WALL_OVERLAP_PX):
                continue
            walls[i] = first = _spanning(first, second)
            absorbed[j] = i

    if not absorbed:
        return []

    # Openings first, while every wall they were measured against still exists.
    #
    # Both sides of a merge move. The absorbed wall's openings change host, which
    # is the obvious half. The survivor's openings keep their host and are the
    # easy ones to miss - but ``_spanning`` can start the merged wall *before*
    # the survivor did, and ``centre_along_px`` is measured from that start. On
    # ``simple.pdf`` the survivor grew backwards by 273 px, and the master
    # bedroom's door - correctly bridged at x=706 - was carried back to x=433,
    # into the solid masonry beside the toilet door, giving the room two doors
    # and the toilet none of its own. Re-measure whenever the host's geometry is
    # not the geometry the opening was measured against.
    for opening in sketch.openings:
        host = opening.wall_index
        survivor = absorbed.get(host, host)
        if survivor == host and walls[host] is original[host]:
            continue
        centre = opening_centre(opening, original[host])
        opening.wall_index = survivor
        opening.centre_along_px = _distance_along(walls[survivor], centre)

    keep = [index for index in range(len(walls)) if index not in absorbed]
    remap = {old: new for new, old in enumerate(keep)}
    for opening in sketch.openings:
        opening.wall_index = remap[opening.wall_index]
    sketch.walls = [walls[index] for index in keep]
    return [
        f"Merged {len(absorbed)} wall(s) that overlapped a collinear neighbour of "
        "the same thickness - one piece of masonry described twice, which shows in "
        "the model as two solids z-fighting and a window voided out of only one"
    ]


def _same_line(first: SketchWall, second: SketchWall) -> bool:
    if undirected_angle_deg(first.b - first.a, second.b - second.a) > 2.0:
        return False
    thickest = max(first.thickness_px, second.thickness_px)
    if abs(first.thickness_px - second.thickness_px) > 0.30 * max(thickest, 1e-6):
        return False
    return abs(_perpendicular_offset(second.a, first)) <= _WALL_COLLINEAR_PX and (
        abs(_perpendicular_offset(second.b, first)) <= _WALL_COLLINEAR_PX
    )


def _overlaps_by(first: SketchWall, second: SketchWall, minimum: float) -> bool:
    direction = first.direction
    origin = first.a
    ti = sorted(((first.a - origin).dot(direction), (first.b - origin).dot(direction)))
    tj = sorted(((second.a - origin).dot(direction), (second.b - origin).dot(direction)))
    return min(ti[1], tj[1]) - max(ti[0], tj[0]) > minimum


def _spanning(first: SketchWall, second: SketchWall) -> SketchWall:
    """One wall covering both, keeping the longer one's direction."""
    points = [first.a, first.b, second.a, second.b]
    a, b = max(
        ((p, q) for index, p in enumerate(points) for q in points[index + 1 :]),
        key=lambda pair: pair[0].distance_to(pair[1]),
    )
    if (b - a).dot(first.direction) < 0:
        a, b = b, a
    return SketchWall(
        a=a,
        b=b,
        thickness_px=_merged_thickness(first, second),
        confidence=min(first.confidence, second.confidence),
        notes=[*dict.fromkeys([*first.notes, *second.notes])],
    )


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def _classify(
    wall: SketchWall,
    centre: Point,
    width_px: float,
    thin_ink: np.ndarray,
    mm_per_px: float | None,
    cfg: PipelineSettings,
    tagged_drawing: bool = False,
) -> tuple[str, float, dict[str, float]]:
    direction = wall.direction
    normal = direction.perp()
    half_w = width_px / 2.0
    band_half = max(1.5, wall.thickness_px / 2.0)

    inside = _region_density(thin_ink, centre, direction, normal, half_w * 0.85, band_half)
    side_reach = max(width_px * 0.9, wall.thickness_px * 2.0)
    left = _region_density(
        thin_ink, centre + normal * (band_half + side_reach / 2.0),
        direction, normal, half_w, side_reach / 2.0,
    )
    right = _region_density(
        thin_ink, centre - normal * (band_half + side_reach / 2.0),
        direction, normal, half_w, side_reach / 2.0,
    )
    swing = max(left, right)
    asymmetry = abs(left - right) / max(left + right, 1e-6)

    width_mm = width_px * mm_per_px if mm_per_px else None

    # Each channel saturates at the level a clearly-drawn symbol reaches, so the
    # two normalised terms are comparable and can be summed into one number that
    # means "how much has been drawn here at all".
    pane_evidence = min(inside / _INSIDE_INK_SATURATION, 1.0)
    leaf_evidence = min(swing / _SWING_INK_SATURATION, 1.0)

    # Score in [-inf, inf]: positive means window, negative means door.
    score = 0.0
    score += 1.4 * pane_evidence
    score -= 1.2 * leaf_evidence * (0.4 + 0.6 * asymmetry)
    if width_mm is not None:
        lo_d, hi_d = cfg.door_width_range_mm
        lo_w, hi_w = cfg.window_width_range_mm
        if lo_d <= width_mm <= hi_d:
            score -= 0.45
        if width_mm > hi_d and lo_w <= width_mm <= hi_w:
            score += 0.45

    # A gap with neither a leaf nor a pane drawn in it is a **cased opening**,
    # and until now there was no way to say so: the last line of this function
    # was `"window" if score > 0 else "door"`, a forced binary choice, so a hole
    # with nothing whatsoever drawn in it fell out as a door at confidence 0.35.
    # That is what put a door across the Pooja Room, which the drawing leaves
    # open - there is no arc, no leaf and no pane anywhere near it, and the
    # honest reading of "nothing is drawn" is "nothing is there".
    #
    # Measured at that opening: 0.00 pane, 0.24 leaf, total 0.24. At the D
    # doorway a metre away, which does have an arc: 0.25 and 0.41, total 0.67.
    # The floor sits between them. The `opening` kind is already carried end to
    # end for the drawing's own `O` tag - a leafless void with
    # OperationType=NOTDEFINED - so this reuses a path that exists rather than
    # inventing a third outcome.
    #
    # A tag always overrules this, because `_apply_tags` runs afterwards: if the
    # drawing printed a D here, there is a door here whatever the ink shows.
    #
    # And it only applies to a drawing that **labels its openings**, because the
    # inference has two legs and the ink is only one of them: nothing is drawn
    # here, *and* the draughtsman who tagged nineteen other openings on this
    # sheet did not tag this one. On a sheet with no tags anywhere the second
    # leg is missing, absence of a tag says nothing, and the rule is off. That
    # is not a convenience: without the guard the synthetic set lost two points
    # of opening_kind_accuracy, because it carries no tags at all and its doors
    # are then judged on a swing measurement that under-reads on a scan.
    if tagged_drawing and pane_evidence + leaf_evidence < cfg.min_ink_evidence_for_leaf:
        return (
            "opening",
            float(np.clip(cfg.inserted_opening_confidence + 0.1, 0.2, 0.6)),
            {
                "inside_band_ink": round(inside, 4),
                "swing_side_ink": round(swing, 4),
                "swing_asymmetry": round(asymmetry, 4),
                "ink_evidence": round(pane_evidence + leaf_evidence, 4),
                "score": round(score, 4),
                "cased_no_symbol_drawn": 1.0,
            },
        )

    kind = "window" if score > 0 else "door"
    # Confidence is the distance from the decision boundary, squashed. A gap
    # with no evidence either way lands near 0.35 and is flagged for review.
    confidence = float(np.clip(0.35 + 0.65 * math.tanh(abs(score) * 1.3), 0.2, 0.97))

    evidence = {
        "inside_band_ink": round(inside, 4),
        "swing_side_ink": round(swing, 4),
        "swing_asymmetry": round(asymmetry, 4),
        "score": round(score, 4),
    }
    if width_mm is not None:
        evidence["width_mm"] = round(width_mm, 1)
    return kind, confidence, evidence


def _region_density(
    mask: np.ndarray, centre: Point, u: Point, v: Point, half_u: float, half_v: float
) -> float:
    """Fraction of ``mask`` set inside an oriented rectangle.

    Sampled on a fixed 13x13 lattice in the rectangle's own frame rather than
    rasterised: allocation-free, orientation-exact, and gives the same answer
    for a wall at 0 and at 90 degrees (a bounding-box approximation would not).
    """
    if half_u <= 0.5 or half_v <= 0.5:
        return 0.0
    h, w = mask.shape[:2]
    n = 13
    hits = total = 0
    for i in range(n):
        su = (2.0 * i / (n - 1) - 1.0) * half_u
        for j in range(n):
            sv = (2.0 * j / (n - 1) - 1.0) * half_v
            p = centre + u * su + v * sv
            xi, yi = int(round(p.x)), int(round(p.y))
            if 0 <= yi < h and 0 <= xi < w:
                total += 1
                if mask[yi, xi] > 0:
                    hits += 1
    return hits / total if total else 0.0


# --------------------------------------------------------------------------- #
def paint_walls(
    mask: np.ndarray, walls: list[SketchWall], only_noted: str | None = None
) -> np.ndarray:
    """Draw wall bands into a copy of ``mask``.

    Used to realise geometric repairs in the raster the room extractor actually
    reads. A wall that was extended in the wall *list* but not in the *mask*
    stops nothing, because rooms are connected components of the mask.
    """
    painted = mask.copy()
    for wall in walls:
        if only_noted is not None and only_noted not in wall.notes:
            continue
        direction = wall.direction
        normal = direction.perp()
        half = max(wall.thickness_px / 2.0, 1.5)
        corners = np.array(
            [
                (wall.a + normal * half).as_tuple(),
                (wall.b + normal * half).as_tuple(),
                (wall.b - normal * half).as_tuple(),
                (wall.a - normal * half).as_tuple(),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(painted, [corners], 255)
    return painted


def bridge_openings(
    wall_mask: np.ndarray, walls: list[SketchWall], openings: list[SketchOpening]
) -> np.ndarray:
    """Return a copy of the wall mask with every opening filled in.

    Rooms must be bounded by *unbroken* walls or the flood fill leaks through
    every doorway and the whole flat becomes one space. The physical building has
    a door there, but the space boundary does not: IfcSpace is bounded by the
    wall face, doorway included. Bridging here is therefore correct BIM, not a
    hack - and it happens on a copy, so detection itself is unaffected.
    """
    bridged = wall_mask.copy()

    # A blanket directional close was tried here and is a trap worth recording.
    # It does seal the doorways the detector missed - but a close long enough to
    # bridge a 1.5 m opening also fills a 1.2 m toilet solid, and it welds the
    # dashes of a dashed window-schedule box into a closed rectangle that then
    # reads as a room. On a real plan it deleted the kitchen and both toilets and
    # invented three rooms floating above the building.
    #
    # Sealing must therefore stay *targeted*: only where two collinear wall ends
    # genuinely face each other across an empty gap, which is what the pair scan
    # already finds. The fix for missed openings belongs in that scan's
    # tolerances, not in a morphological hammer.
    for opening in openings:
        if not (0 <= opening.wall_index < len(walls)):
            continue
        wall = walls[opening.wall_index]
        direction = wall.direction
        normal = direction.perp()
        # Bridge the *physical* gap, not the corrected opening width: the reveal
        # retreat that _corrected_width removes is real missing mask, and the
        # room flood fill leaks straight through it if we do not cover it.
        half_w = (opening.width_px + wall.thickness_px) / 2.0 + 2.0
        half_t = wall.thickness_px / 2.0 + 1.0
        centre = wall.a + direction * opening.centre_along_px
        corners = np.array(
            [
                (centre + direction * half_w + normal * half_t).as_tuple(),
                (centre + direction * half_w - normal * half_t).as_tuple(),
                (centre - direction * half_w - normal * half_t).as_tuple(),
                (centre - direction * half_w + normal * half_t).as_tuple(),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(bridged, [corners], 255)
    return bridged
