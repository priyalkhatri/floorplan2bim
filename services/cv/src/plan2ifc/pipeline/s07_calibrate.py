"""Stage 7 - Resolve real-world scale.

Deliberately placed *after* detection, not before
-------------------------------------------------
The brief's reference pipeline calibrates at step 2. We do it at step 7, and the
reason is evidence quality. The strongest scale reference on an Indian builder's
plan is the ``12'-0" X 10'-6"`` printed inside each room - it states a real size
for a region we can measure in pixels. But you cannot match a string to a room
before you have rooms.

Calibrating late costs nothing (stages 3-6 are scale-free; they only need
relative thickness) and buys the best evidence available. It also means a user
correcting the scale in the confirm gate re-runs one cheap stage, not the vision
stack.

Four independent estimators, ranked
-----------------------------------
Each returns a candidate with a confidence, and they are *cross-checked against
each other* rather than blindly ranked - agreement between two independent
methods is stronger evidence than either alone, and disagreement is reported to
the user instead of hidden.

1. ``DIMENSION_STRING`` - printed room dimensions vs measured room pixels.
   Best. Uses the median over all matched rooms, so one OCR error cannot move it.
2. ``DIMENSION_LINE``   - a number sitting on a long thin line of measurable length.
3. ``DOOR_WIDTH_PRIOR`` - median detected door gap assumed to be 900 mm.
4. ``FOOTPRINT_PRIOR``  - whole-plan extent assumed to be a typical flat. A guess,
   and labelled as one (confidence 0.2), because the alternative is refusing to
   produce a model at all.
"""

from __future__ import annotations

import collections
import math
import re
import statistics
from dataclasses import dataclass

import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import ScaleCandidate, ScaleEstimate, ScaleMethod
from plan2ifc.geometry.primitives import rectangularity
from plan2ifc.sketch import PlanSketch
from plan2ifc.vision.ocr import parse_single_length

#: A 900 mm leaf is the Indian residential standard for an internal door.
STANDARD_DOOR_WIDTH_MM = 900.0
#: A 2 BHK in India is typically 55-110 m2 built-up; 75 m2 is the median.
TYPICAL_FLAT_AREA_M2 = 75.0
#: Ceiling on the overall-dimension-chain estimator's confidence, so a printed
#: room dimension always outranks it. See _from_overall_dimensions.
_OVERALL_MAX_CONFIDENCE = 0.78


@dataclass
class CalibrationResult:
    scale: ScaleEstimate
    notes: list[str]
    warnings: list[str]


def calibrate(
    sketch: PlanSketch,
    prior_candidates: list[ScaleCandidate],
    user_mm_per_px: float | None,
    cfg: PipelineSettings,
) -> CalibrationResult:
    notes: list[str] = []
    warnings: list[str] = []
    candidates: list[ScaleCandidate] = list(prior_candidates)

    if user_mm_per_px is not None:
        candidates.append(
            ScaleCandidate(
                method=ScaleMethod.USER,
                mm_per_px=user_mm_per_px,
                confidence=1.0,
                detail="Supplied in the confirm gate",
            )
        )

    for estimator in (
        _from_plot_scale,
        _from_dimension_strings,
        _from_overall_dimensions,
        _from_dimension_lines,
        _from_door_widths,
        _from_footprint,
    ):
        candidate = estimator(sketch, cfg)
        if candidate is not None:
            candidates.append(candidate)

    candidates, rejected = _apply_physical_sanity(candidates, sketch, cfg)
    notes.extend(rejected)

    if not candidates:
        warnings.append(
            "no_scale_evidence: nothing in this drawing indicates real-world size. "
            "Defaulting to 10 mm/px - all dimensions in the IFC will be wrong until "
            "the scale is set in the review step."
        )
        candidates.append(
            ScaleCandidate(
                method=ScaleMethod.FOOTPRINT_PRIOR, mm_per_px=10.0, confidence=0.05,
                detail="Arbitrary fallback",
            )
        )

    candidates.sort(key=lambda c: (-c.confidence, c.method.value))
    chosen = candidates[0]

    chosen, corroboration = _prefer_corroborated(chosen, candidates, cfg)
    notes.extend(corroboration)

    # Cross-check: two independent methods agreeing within 8% is a strong signal
    # and lifts confidence; disagreement is surfaced rather than swallowed.
    others = [c for c in candidates[1:] if c.method != chosen.method]
    confidence = chosen.confidence
    for other in others:
        ratio = other.mm_per_px / chosen.mm_per_px
        if 0.92 <= ratio <= 1.08:
            confidence = min(0.99, confidence + 0.06)
            notes.append(
                f"{other.method.value} agrees with {chosen.method.value} within "
                f"{abs(1 - ratio):.1%}; confidence raised to {confidence:.2f}"
            )
            break
    else:
        if others:
            worst = max(others, key=lambda c: abs(math.log(c.mm_per_px / chosen.mm_per_px)))
            disagreement = abs(1 - worst.mm_per_px / chosen.mm_per_px)
            if disagreement > 0.25 and worst.confidence > 0.3:
                warnings.append(
                    f"scale_disagreement: {chosen.method.value} says "
                    f"{chosen.mm_per_px:.2f} mm/px but {worst.method.value} says "
                    f"{worst.mm_per_px:.2f} mm/px ({disagreement:.0%} apart). "
                    "Confirm the scale before trusting the quantities."
                )
                confidence = min(confidence, 0.5)

    notes.append(
        f"Scale {chosen.mm_per_px:.3f} mm/px via {chosen.method.value} "
        f"({chosen.detail}); {len(candidates)} candidates considered"
    )

    return CalibrationResult(
        scale=ScaleEstimate(
            mm_per_px=chosen.mm_per_px,
            method=chosen.method,
            confidence=round(confidence, 3),
            candidates=candidates,
        ),
        notes=notes,
        warnings=warnings,
    )


#: Estimators that *measure* the drawing rather than assume something about it.
#: A corroboration made of assumptions alone is not evidence, however well the
#: assumptions happen to agree.
_MEASURED_METHODS = frozenset(
    {
        ScaleMethod.USER,
        ScaleMethod.PLOT_SCALE,
        ScaleMethod.DIMENSION_STRING,
        ScaleMethod.DIMENSION_LINE,
    }
)


def _prefer_corroborated(
    chosen: ScaleCandidate, candidates: list[ScaleCandidate], cfg: PipelineSettings
) -> tuple[ScaleCandidate, list[str]]:
    """Take a corroborated reading over a more-confident lone one.

    Confidence here is a prior on the *method* - printed room dimensions are
    normally the best evidence a plan offers, and they are ranked accordingly.
    What that ranking cannot see is a method failing on a particular drawing, and
    the room estimator has a failure mode it cannot detect in itself: it compares
    a printed clear dimension against a measured room polygon, so any systematic
    difference between the two - a polygon that lands on the wall centreline
    rather than its face - becomes a systematic error in the scale.

    Two other estimators agreeing to a fraction of a percent is the check that
    sees it. On ``Hard.pdf`` the overall dimension chain reads 8.5572 mm/px and
    the wall schedule's 110/155 module reads 8.5567 - independent measurements,
    agreeing to six parts in a hundred thousand - while 22 printed room
    dimensions say 8.6808. The room estimator was 1.4% high, which is half a wall
    thickness on a 3 m room, and it carried the whole building with it.

    Deliberately hard to trigger. It needs **two** other candidates, at least one
    of which measured something rather than assumed it, agreeing far more closely
    with each other than the leader agrees with either. Chance agreement at this
    tolerance is not a realistic worry: these estimators read different things.
    """
    others = [c for c in candidates if c is not chosen]
    if len(others) < 2:
        return chosen, []

    tolerance = cfg.scale_corroboration_pct / 100.0
    best: tuple[float, list[ScaleCandidate]] | None = None
    for anchor in others:
        agreeing = [
            c for c in others
            if abs(c.mm_per_px / anchor.mm_per_px - 1.0) <= tolerance
        ]
        if len(agreeing) < 2:
            continue
        if not any(c.method in _MEASURED_METHODS for c in agreeing):
            continue
        spread = max(c.mm_per_px for c in agreeing) / min(c.mm_per_px for c in agreeing) - 1.0
        if best is None or len(agreeing) > len(best[1]) or spread < best[0]:
            best = (spread, agreeing)
    if best is None:
        return chosen, []

    spread, agreeing = best
    consensus = statistics.median(c.mm_per_px for c in agreeing)
    drift = abs(consensus / chosen.mm_per_px - 1.0)
    if drift <= tolerance:
        return chosen, []

    leader = max(agreeing, key=lambda c: c.confidence)
    replacement = ScaleCandidate(
        method=leader.method,
        mm_per_px=consensus,
        confidence=round(min(0.95, leader.confidence + 0.1), 3),
        support=sum(c.support for c in agreeing),
        detail=(
            f"{leader.detail}; corroborated to {spread:.2%} by "
            + " and ".join(sorted(c.method.value for c in agreeing if c is not leader))
        ),
    )
    return replacement, [
        f"{len(agreeing)} independent estimators agree to {spread:.2%} on "
        f"{consensus:.3f} mm/px, and {chosen.method.value} sits {drift:.1%} away at "
        f"{chosen.mm_per_px:.3f} - the corroborated reading was taken. "
        + ", ".join(f"{c.method.value} {c.mm_per_px:.3f}" for c in agreeing)
    ]


def resolve_building_scale(
    per_plate: list[CalibrationResult],
    plate_names: list[str],
    cfg: PipelineSettings,
) -> tuple[ScaleEstimate, list[str], list[str]]:
    """One scale for the whole building, from every plate's estimate.

    Storeys of one building are drawn at one scale. That is not a convenience
    assumption - it is a property of how a plan set is produced, and it turns a
    multi-plate input into something the single-plate pipeline could never do:
    **a free consistency check**. Four independent reads of the same number,
    from four different sheets' printed dimensions.

    So the plates do not each keep their own scale. The highest-confidence
    estimate is taken for the building, and disagreement beyond
    ``plate_scale_disagreement_pct`` is *not* a tie to be broken by averaging -
    averaging a good read with a bad one produces a scale that is wrong
    everywhere instead of right on three floors. A disagreement means one of the
    reads is wrong, and the only honest thing to do with that is report it,
    which is what the warning here does.

    Returns ``(scale, notes, warnings)``.
    """
    if not per_plate:
        raise ValueError("resolve_building_scale needs at least one plate")

    notes: list[str] = []
    warnings: list[str] = []
    if len(per_plate) == 1:
        return per_plate[0].scale, notes, warnings

    ranked = sorted(
        range(len(per_plate)),
        key=lambda i: (-per_plate[i].scale.confidence, per_plate[i].scale.method.value, i),
    )
    winner = ranked[0]
    chosen = per_plate[winner].scale

    readings = ", ".join(
        f"{name} {result.scale.mm_per_px:.3f} ({result.scale.confidence:.0%})"
        for name, result in zip(plate_names, per_plate)
    )
    notes.append(
        f"Scale resolved once for the building: {chosen.mm_per_px:.3f} mm/px from "
        f"{plate_names[winner]} via {chosen.method.value}, applied to all "
        f"{len(per_plate)} plates. Readings: {readings}"
    )

    tolerance = cfg.plate_scale_disagreement_pct / 100.0
    outliers = [
        (name, result)
        for name, result in zip(plate_names, per_plate)
        if abs(result.scale.mm_per_px - chosen.mm_per_px) / chosen.mm_per_px > tolerance
    ]
    if outliers:
        worst_name, worst = max(
            outliers,
            key=lambda pair: abs(pair[1].scale.mm_per_px - chosen.mm_per_px),
        )
        spread = abs(worst.scale.mm_per_px - chosen.mm_per_px) / chosen.mm_per_px
        warnings.append(
            f"plate_scale_disagreement: {worst_name} reads {worst.scale.mm_per_px:.3f} mm/px "
            f"but the building is being built at {chosen.mm_per_px:.3f} ({spread:.1%} apart). "
            "Storeys of one building are drawn at one scale, so one of these dimension "
            "strings was misread. Check the printed dimensions on both sheets before "
            "trusting any quantity."
        )
    else:
        spread = max(
            abs(result.scale.mm_per_px - chosen.mm_per_px) / chosen.mm_per_px
            for result in per_plate
        )
        notes.append(
            f"All {len(per_plate)} plates agree on scale to within {spread:.1%} - "
            "an independent confirmation no single-plate run can make."
        )
    return chosen, notes, warnings


# --------------------------------------------------------------------------- #
#: A masonry wall is between 60 mm (a stud partition drawn thin) and 600 mm
#: (a stone external wall). Nothing in a dwelling is outside this.
_PLAUSIBLE_WALL_MM = (60.0, 600.0)
#: A dwelling floor plate. Generous on both ends - a 1 RK is ~18 m2, a large
#: bungalow floor ~600 m2 - but a factor of ten tighter than the errors this
#: catches.
_PLAUSIBLE_TOTAL_AREA_M2 = (10.0, 800.0)


def _apply_physical_sanity(
    candidates: list[ScaleCandidate], sketch: PlanSketch, cfg: PipelineSettings
) -> tuple[list[ScaleCandidate], list[str]]:
    """Reject scale candidates that imply an impossible building.

    This is the guard that turns a bad OCR read into a *degraded* result instead
    of a nonsensical one. The ``dimension_line`` estimator in particular can
    associate a number with the wrong extension line and produce a scale twenty
    times too large; every downstream number is then garbage, and the file still
    validates because it is internally consistent.

    The check is cheap and very hard to fool: a scale is only admissible if it
    makes the *measured* wall thickness land in the range real masonry occupies,
    and makes the total detected floor area land in the range dwellings occupy.
    Both are independent of anything the OCR said.

    A ``USER`` scale is never rejected. If someone tells us the drawing is at a
    strange scale, they are right and we are wrong.
    """
    if not candidates:
        return candidates, []

    thicknesses = [w.thickness_px for w in sketch.walls if w.thickness_px > 0]
    modal_thickness_px = float(statistics.median(thicknesses)) if thicknesses else 0.0
    total_area_px2 = sum(room.area_px2 for room in sketch.rooms)

    kept: list[ScaleCandidate] = []
    notes: list[str] = []
    for candidate in candidates:
        if candidate.method is ScaleMethod.USER:
            kept.append(candidate)
            continue

        reasons: list[str] = []
        # The wall-thickness leg only means anything where thickness was
        # *measured*. On a line drawing every wall is one pen stroke, so
        # `thickness_px` is the width of the pen and not of the masonry, and
        # multiplying it by a candidate scale asks whether the pen is a
        # plausible wall. It never is. On medium.pdf that rejected every real
        # candidate - "implies a 36 mm wall" - and dropped the drawing to the
        # arbitrary 10 mm/px default, which is the one outcome this guard exists
        # to avoid. The stage says so itself two stages earlier: "this drawing
        # has no wall poche, so thickness is assumed, not measured".
        thickness_is_measured = sketch.representation != "line"
        if modal_thickness_px > 0 and thickness_is_measured:
            thickness_mm = modal_thickness_px * candidate.mm_per_px
            if not (_PLAUSIBLE_WALL_MM[0] <= thickness_mm <= _PLAUSIBLE_WALL_MM[1]):
                reasons.append(f"implies a {thickness_mm:.0f} mm wall")
        if total_area_px2 > 0:
            area_m2 = total_area_px2 * candidate.mm_per_px ** 2 / 1_000_000.0
            if not (_PLAUSIBLE_TOTAL_AREA_M2[0] <= area_m2 <= _PLAUSIBLE_TOTAL_AREA_M2[1]):
                reasons.append(f"implies a {area_m2:.0f} m2 dwelling")

        if reasons:
            notes.append(
                f"Rejected {candidate.method.value} at {candidate.mm_per_px:.2f} mm/px: "
                + " and ".join(reasons)
            )
        else:
            kept.append(candidate)

    return kept, notes


#: How far a room's two axis ratios may disagree and still be taken as that
#: room's label. Generous for a room that is square, because shape has already
#: vouched for it; tight for one that is not, because then the agreement is the
#: only evidence there is.
_DIMENSION_AXIS_TOLERANCE = 0.12
_DIMENSION_AXIS_TOLERANCE_RAGGED = 0.03


#: "SCALE 1:50", "SCALE - 1:100", "1:50 @ A1". The ratio is what matters and the
#: word around it varies by office, so only the ratio is required. Anchored on a
#: word boundary either side so a drawing number like "AR-A102-1:50" - or a time
#: of day - cannot supply one.
_PLOT_RATIO = re.compile(r"\b1\s*[:;]\s*(\d{1,4})\b")

#: Plot ratios an architectural sheet is actually drawn at. A ratio outside this
#: is a rebar spacing, a slope, a scale bar on a location plan, or an OCR misread
#: of something else entirely - and unlike most misreads this one would be
#: believed, because the method's confidence is high by construction.
_PLOT_RATIOS = (20, 25, 50, 75, 100, 125, 150, 200, 250, 500)

#: One PDF point, in millimetres of paper. Exact: PostScript defines the point as
#: 1/72 inch and the inch as 25.4 mm.
_MM_PER_POINT = 25.4 / 72.0


def _from_plot_scale(sketch: PlanSketch, cfg: PipelineSettings) -> ScaleCandidate | None:
    """The plot ratio printed on the sheet, applied to the file's own units.

    This is the only estimator here that does not measure anything. Every other
    one finds a feature in pixels, decides what it is worth in millimetres, and
    carries the error of both; this one reads "1:50" and multiplies it by a
    constant, because a PDF point *is* 1/72 inch of paper and a CAD plot is
    plotted at a stated ratio. There is no pixel in the calculation.

    It is therefore ranked directly below the user and above the dimension
    strings - but only on a vector plate, where ``px_per_pt`` is known to be the
    relationship between the page and the paper. On a scan the same number is
    meaningless: the page has been photographed at an arbitrary magnification and
    the printed ratio no longer says anything about the pixels.

    Measured on ``Hard.pdf``: 1:50 gives 17.639 mm per point against the 17.699
    the drawing's own two orthogonal dimension chains agree on - 0.34% out, which
    is the plot fudge between the CAD frame and the sheet. That is better than
    any OCR'd room dimension on any of the three real plans, and it is why the
    confidence here is high without being 1.0.
    """
    if sketch.px_per_pt is None or sketch.px_per_pt <= 0:
        return None
    if not sketch.tokens:
        return None

    ratios: list[int] = []
    for token in sketch.tokens:
        if token.confidence < cfg.ocr_min_confidence:
            continue
        for match in _PLOT_RATIO.finditer(token.text):
            value = int(match.group(1))
            if value in _PLOT_RATIOS:
                ratios.append(value)
    if not ratios:
        return None

    # A sheet states one plot ratio, so several distinct readings mean one of
    # them is a misread and there is no way to tell which. Detail plots on the
    # same sheet are the honest version of the same ambiguity. Either way the
    # method has lost the property that makes it worth ranking this high, so it
    # withdraws rather than voting.
    counts = collections.Counter(ratios)
    if len(counts) > 1 and counts.most_common(2)[0][1] == counts.most_common(2)[1][1]:
        return None
    ratio, support = counts.most_common(1)[0]

    mm_per_px = _MM_PER_POINT * ratio / sketch.px_per_pt
    return ScaleCandidate(
        method=ScaleMethod.PLOT_SCALE,
        mm_per_px=mm_per_px,
        confidence=0.9,
        support=support,
        detail=(
            f"Plotted at 1:{ratio}, and a PDF point is exactly 1/72 inch of paper, "
            f"so one point of this page is {_MM_PER_POINT * ratio:.3f} mm on site"
        ),
    )


def _from_dimension_strings(sketch: PlanSketch, cfg: PipelineSettings) -> ScaleCandidate | None:
    """Match each printed ``A x B`` to the pixel size of the room containing it.

    We compare the *longer* printed side to the longer measured side and the
    shorter to the shorter, which makes the match orientation-independent - the
    drafter may have written width-first or height-first, and on a rotated label
    we cannot tell.

    Which rooms are allowed to answer
    ---------------------------------
    Rectangularity used to be a hard gate at 0.88, on the reasoning that the
    printed dimensions of an L-shaped living room describe its bounding box
    rather than its area. That reasoning does not apply to what this function
    actually does: **it compares bounding boxes.** A doorway recess costs a room
    several points of rectangularity and changes its bounding box not at all, so
    the gate was throwing away exactly the rooms that a plan with plenty of
    doorways has. On ``medium.pdf`` the halls read 14.36 and 14.32 mm/px on
    their two axes - agreeing with each other to 0.3% - and every one of them
    was refused at 0.83, leaving the whole drawing's scale resting on a single
    kitchen.

    The test that a label belongs to a room is the **agreement between its two
    axes**, and that is far more discriminating than shape: two independent
    ratios landing within a few percent of each other is not something a
    mismatched label does. So rectangularity is now a *fallback* standard - a
    room that is square enough is admitted on the old tolerance, and a room that
    is not must agree much more tightly to earn its place.
    """
    ratios: list[float] = []
    used = 0
    for room in sketch.rooms:
        if room.dimension is None:
            continue
        x0, y0, x1, y1 = room.bbox()
        measured = sorted([x1 - x0, y1 - y0])
        printed = sorted([room.dimension.width_mm, room.dimension.height_mm])
        if measured[0] < 8 or measured[1] < 8:
            continue
        r1 = printed[0] / measured[0]
        r2 = printed[1] / measured[1]
        # Both axes must agree, or the label does not belong to this room.
        disagreement = abs(r1 - r2) / max(r1, r2)
        square = rectangularity(room.polygon) >= cfg.dimension_room_rectangularity
        tolerance = (
            _DIMENSION_AXIS_TOLERANCE if square else _DIMENSION_AXIS_TOLERANCE_RAGGED
        )
        if disagreement > tolerance:
            continue
        ratios.extend([r1, r2])
        used += 1

    if used == 0:
        return None

    median = float(statistics.median(ratios))
    spread = float(np.std(ratios) / median) if len(ratios) > 2 else 0.0
    confidence = min(0.97, 0.70 + 0.09 * used) * (1.0 - min(spread * 2.0, 0.4))
    return ScaleCandidate(
        method=ScaleMethod.DIMENSION_STRING,
        mm_per_px=median,
        confidence=round(confidence, 3),
        support=used,
        detail=f"{used} rooms with printed dimensions, spread {spread:.1%}",
    )


def _from_overall_dimensions(sketch: PlanSketch, cfg: PipelineSettings) -> ScaleCandidate | None:
    """Match the biggest numbers on the sheet to the building's own extent.

    Almost every plan carries an overall dimension chain outside the envelope:
    ``27'-7½"`` across the top, ``33'-2½"`` down the side, or ``28750`` and
    ``14361`` in millimetres. Those two numbers *are* the building's width and
    height, and we can measure the building's width and height in pixels from the
    wall mask. One division gives the scale.

    This turns out to be more reliable than the per-room dimension strings on
    real drawings, for a mundane reason: the overall numbers are large, printed
    in clear space away from line work, and set in bigger type, so OCR reads them
    correctly far more often than it reads ``11'-4½" x 9'-10"`` squeezed inside a
    bedroom. And because there are *two* of them describing two perpendicular
    extents, they check each other - agreement between the width and height
    ratios is strong evidence that both were read correctly and that the chain
    really does span the building.
    """
    if sketch.wall_mask is None:
        return None

    ys, xs = np.nonzero(sketch.wall_mask)
    if xs.size == 0:
        return None
    width_px = float(xs.max() - xs.min() + 1)
    height_px = float(ys.max() - ys.min() + 1)
    if min(width_px, height_px) < 50:
        return None

    # An overall building dimension is at least 5 m. Without this floor the
    # estimator happily paired two *room* dimensions (3.0 m and 3.05 m) against
    # the whole envelope, because their ratio matched by coincidence, and
    # produced a scale forty times too small.
    lengths = sorted(
        {
            value
            for token in sketch.tokens
            if (value := parse_single_length(token.text)) is not None
            and value >= cfg.min_overall_dimension_mm
        },
        reverse=True,
    )
    if not lengths:
        return None

    # Try every pair of large values as (long extent, short extent) and keep the
    # pairing whose two implied scales agree best. A single value can still be
    # used, at lower confidence, by assuming it spans the longer side.
    long_px, short_px = max(width_px, height_px), min(width_px, height_px)
    best: tuple[float, float, str] | None = None  # (disagreement, mm_per_px, detail)

    for i, first in enumerate(lengths[:6]):
        for second in lengths[i + 1 : 7]:
            ratio_long = first / long_px
            ratio_short = second / short_px
            disagreement = abs(ratio_long - ratio_short) / max(ratio_long, ratio_short)
            if disagreement > 0.08:
                continue
            mm_per_px = (first + second) / (long_px + short_px)
            detail = (
                f"overall chain {first:.0f}mm x {second:.0f}mm against a "
                f"{long_px:.0f}x{short_px:.0f}px envelope, axes agree to {disagreement:.1%}"
            )
            if best is None or disagreement < best[0]:
                best = (disagreement, mm_per_px, detail)

    if best is not None:
        disagreement, mm_per_px, detail = best
        # Deliberately capped below `dimension_string`, because an overall chain
        # carries a one-wall-thickness ambiguity that a room dimension does not:
        # some drafters dimension outer face to outer face, others centreline to
        # centreline, and the difference is a systematic 2-3% on a 10 m plan.
        # (That bias showed up as a consistent -3% scale error across the whole
        # regression set the moment this estimator started outranking room
        # dimensions.) Room dimensions have no such ambiguity - they are inner
        # face to inner face, which is exactly what an IfcSpace polygon measures
        # - so they must win whenever they exist.
        confidence = _OVERALL_MAX_CONFIDENCE - min(disagreement * 3.0, 0.25)
        return ScaleCandidate(
            method=ScaleMethod.DIMENSION_LINE,
            mm_per_px=mm_per_px,
            confidence=round(confidence, 3),
            support=2,
            detail=detail,
        )

    # Single-value fallback. With no second axis to cross-check against, the
    # question is only *which* extent this number spans - and the drawing
    # answers it. **A dimension string is written along the thing it measures**:
    # set horizontally above a width, rotated ninety degrees beside a height.
    # So the token's own shape says which axis it belongs to, and reading that
    # beats assuming the long side.
    #
    # It is not a subtle difference. medium.pdf prints one usable overall
    # dimension, 39'-6" across the top, and the building is markedly taller than
    # it is wide - 2019 px against 865. Assuming the long side gave 5.96 mm/px
    # instead of 13.92, a factor of 2.3 wrong on every quantity in the file, and
    # the plausibility gate below then rejected it and fell through to the
    # arbitrary 10 mm/px default.
    largest = lengths[0]
    token = next(
        (
            t for t in sketch.tokens
            if parse_single_length(t.text) is not None
            and abs(parse_single_length(t.text) - largest) < 1.0
        ),
        None,
    )
    if token is not None and token.w != token.h:
        horizontal = token.w > token.h
        span_px = width_px if horizontal else height_px
        axis = "width" if horizontal else "height"
        return ScaleCandidate(
            method=ScaleMethod.DIMENSION_LINE,
            mm_per_px=largest / span_px,
            confidence=0.45,
            support=1,
            detail=f"printed length {largest:.0f}mm read against the building's "
                   f"{span_px:.0f}px {axis}, because the text is written "
                   f"{'across' if horizontal else 'down'} that axis",
        )

    mm_per_px = largest / long_px
    return ScaleCandidate(
        method=ScaleMethod.DIMENSION_LINE,
        mm_per_px=mm_per_px,
        confidence=0.40,
        support=1,
        detail=f"largest printed length {largest:.0f}mm assumed to span the "
               f"{long_px:.0f}px long side (no second axis to cross-check)",
    )


def _from_dimension_lines(sketch: PlanSketch, cfg: PipelineSettings) -> ScaleCandidate | None:
    """A bare number near a long horizontal/vertical run of thin ink.

    Weaker than a room dimension because associating the number with the right
    extension-line span is genuinely ambiguous on a dense drawing; we only accept
    it when at least three numbers agree.
    """
    if sketch.ink_mask is None or sketch.wall_mask is None:
        return None

    numeric: list[tuple[float, float, float]] = []  # (value_mm, cx, cy)
    for token in sketch.tokens:
        text = token.text.strip().replace(",", "")
        if not text.replace(".", "").isdigit():
            continue
        try:
            value = float(text)
        except ValueError:
            continue
        # Plausible as a millimetre dimension on a residential plan.
        if not (450.0 <= value <= 20000.0):
            continue
        numeric.append((value, token.centre.x, token.centre.y))

    if len(numeric) < 3:
        return None

    thin = np.asarray(sketch.ink_mask, dtype=np.uint8).copy()
    thin[np.asarray(sketch.wall_mask, dtype=np.uint8) > 0] = 0
    h, w = thin.shape[:2]

    ratios: list[float] = []
    for value, cx, cy in numeric:
        span = _measure_free_span(thin, cx, cy, h, w)
        if span is None or span < 12:
            continue
        ratios.append(value / span)

    if len(ratios) < 3:
        return None

    median = float(statistics.median(ratios))
    spread = float(np.std(ratios) / median)
    if spread > 0.30:
        return None
    return ScaleCandidate(
        method=ScaleMethod.DIMENSION_LINE,
        mm_per_px=median,
        confidence=round(min(0.75, 0.45 + 0.05 * len(ratios)) * (1 - spread), 3),
        support=len(ratios),
        detail=f"{len(ratios)} dimension numbers, spread {spread:.1%}",
    )


def _measure_free_span(thin: np.ndarray, cx: float, cy: float, h: int, w: int) -> float | None:
    """Length of the thin-ink run passing nearest to a dimension number.

    A dimension number is written above (or beside) its own dimension line, so
    we scan a short perpendicular corridor for the nearest continuous thin run
    and measure it between its tick marks.
    """
    xi, yi = int(round(cx)), int(round(cy))
    best: float | None = None
    for offset in range(-18, 19, 3):
        row = yi + offset
        if 0 <= row < h:
            span = _run_length(thin[row, :], xi)
            if span and (best is None or span > best):
                best = span
        col = xi + offset
        if 0 <= col < w:
            span = _run_length(thin[:, col], yi)
            if span and (best is None or span > best):
                best = span
    return best


def _run_length(line: np.ndarray, index: int) -> float | None:
    """Length of the contiguous non-zero run nearest ``index`` in a 1D slice."""
    n = line.shape[0]
    if not (0 <= index < n):
        return None
    centre = index
    if line[centre] == 0:
        found = False
        for delta in range(1, 25):
            for probe in (centre - delta, centre + delta):
                if 0 <= probe < n and line[probe] > 0:
                    centre, found = probe, True
                    break
            if found:
                break
        if not found:
            return None
    left = centre
    while left > 0 and line[left - 1] > 0:
        left -= 1
    right = centre
    while right < n - 1 and line[right + 1] > 0:
        right += 1
    return float(right - left + 1)


def _from_door_widths(sketch: PlanSketch, cfg: PipelineSettings) -> ScaleCandidate | None:
    """Assume the median detected door is a standard 900 mm leaf.

    Robust because doors are the most standardised element in a dwelling, and
    because it uses the *median* of many observations rather than any single
    door. Independent of all text, so it works on an unlabelled drawing and acts
    as a sanity check on OCR-derived scales.
    """
    doors = [o for o in sketch.openings if o.kind == "door" and o.confidence >= 0.5]
    if len(doors) < 2:
        return None
    widths = sorted(o.width_px for o in doors)
    median_px = float(statistics.median(widths))
    if median_px < 4:
        return None
    spread = float(np.std(widths) / median_px) if len(widths) > 2 else 0.25
    confidence = min(0.62, 0.34 + 0.06 * len(doors)) * (1.0 - min(spread, 0.5))
    return ScaleCandidate(
        method=ScaleMethod.DOOR_WIDTH_PRIOR,
        mm_per_px=STANDARD_DOOR_WIDTH_MM / median_px,
        confidence=round(confidence, 3),
        support=len(doors),
        detail=f"{len(doors)} doors, median {median_px:.1f}px assumed to be "
               f"{STANDARD_DOOR_WIDTH_MM:.0f}mm, spread {spread:.0%}",
    )


def _from_footprint(sketch: PlanSketch, cfg: PipelineSettings) -> ScaleCandidate | None:
    """Last resort: assume the whole plan is a typical flat.

    Deliberately low confidence. It exists so that a completely unlabelled,
    door-less drawing still produces a *shaped* model the user can rescale in one
    click, rather than an error page.
    """
    if not sketch.rooms:
        return None
    total_px2 = sum(room.area_px2 for room in sketch.rooms)
    if total_px2 < 1000:
        return None
    # area_mm2 = area_px2 * (mm_per_px)^2  ->  mm_per_px = sqrt(area_mm2/area_px2)
    mm_per_px = math.sqrt(TYPICAL_FLAT_AREA_M2 * 1_000_000.0 / total_px2)
    return ScaleCandidate(
        method=ScaleMethod.FOOTPRINT_PRIOR,
        mm_per_px=mm_per_px,
        confidence=0.20,
        support=len(sketch.rooms),
        detail=f"Assumed a {TYPICAL_FLAT_AREA_M2:.0f} m2 flat across {len(sketch.rooms)} rooms",
    )
