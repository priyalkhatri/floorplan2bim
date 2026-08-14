"""Stage 3 - Wall detection by local stroke thickness.

The core idea, and the reason this stage is ~60 lines instead of a trained model
--------------------------------------------------------------------------------
On an architectural floor plan, *walls are the thick strokes and nothing else
is*. Dimension lines, extension lines, leader lines, furniture symbols, door
swings, hatching, north arrows, text - all of it is drawn thin, by convention,
on every plan produced by every Indian CAD office. Wall poche is drawn thick.

So instead of asking "which lines look like walls?" (Hough, which cheerfully
returns dimension lines as walls - the exact phantom-wall failure the brief
calls out), we ask "which ink is thick?".

The operator that answers that exactly is the **morphological opening by a disk
of radius r**: a pixel survives if and only if a disk of radius ``r`` fits
inside the ink and covers it. Thin strokes vanish completely, thick strokes
survive at near-full thickness. It is one OpenCV call, it is deterministic, it
is O(n), and it costs about 8 ms on a 2400 px plan.

The only real question is what ``r`` should be, and we do not hardcode it - see
:func:`estimate_wall_radius`.

Where this fails, honestly
--------------------------
* Plans drawn as single-line diagrams (no poche at all) - there is no thickness
  to measure. Detected via the ``thin_plan`` diagnostic, which tells the user to
  supply a wall thickness manually instead of silently returning nothing.
* Heavily furnished plans where a sofa is drawn as a filled blob. Filtered by
  the shape test in :func:`_reject_blobs`, because walls are elongated and
  furniture blobs are not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

from plan2ifc.config import PipelineSettings

Representation = Literal["poche", "line", "double_line"]
"""How a drawing renders its masonry.

``poche``
    Filled black bands. Thickness is the ink's own width.
``line``
    One pen stroke per wall, shared by the rooms on both sides. There is no
    thickness in the image at all, so it has to be assumed downstream.
``double_line``
    The wall's two *faces* are drawn and the paper shows through between them.
    This looks like ``line`` to the stroke-thickness test - every stroke is one
    pen wide - but it is not, and the difference matters twice over: the masonry
    between the faces is real and measurable, and until it is filled in, every
    stage that asks "what is not wall?" counts the inside of the wall as room.
"""


@dataclass
class WallMaskResult:
    wall_mask: np.ndarray
    distance_map: np.ndarray
    radius_px: float
    modal_thickness_px: float
    coverage: float
    representation: Representation = "poche"
    """How this drawing draws its walls. Decides the detector and, later, whether
    wall thickness was *measured* or *assumed*."""
    stairs: list[StairField] = field(default_factory=list)
    """Flights recognised from their tread pattern and taken out of the mask."""
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class StairField:
    """A flight, as the run of treads that gave it away. Pixel space."""

    bbox: tuple[int, int, int, int]
    """``(x0, y0, x1, y1)`` of the tread field."""
    tread_count: int
    going_px: float
    width_px: float
    horizontal: bool
    """True when the treads run left-right, i.e. the flight climbs up the page."""
    notes: list[str] = field(default_factory=list)


def classify_representation(
    solid: np.ndarray, distance: np.ndarray, cfg: PipelineSettings
) -> tuple[Representation, float, str]:
    """Is this drawing's masonry filled poche, or single/double thin lines?

    Both conventions are completely standard in Indian practice and they need
    opposite detectors:

    * **Poche.** Walls are filled black bands, 6-30 px at working resolution.
      Everything else on the page is drawn thin, so "keep the thick ink" isolates
      the walls exactly. This is the method the pipeline was built around.
    * **Line.** Walls are single strokes the same weight as everything else -
      two rooms share one line. There is no thickness to filter on at all;
      applying the poche detector to a line drawing keeps almost nothing and
      returns an empty model, which is what it did on the first such plan.

    The discriminator is what fraction of stroke length is meaningfully thicker
    than the pen. On a poche drawing the filled bands dominate; on a line drawing
    essentially nothing exceeds the pen width.
    """
    ridge = skeletonize(solid > 0)
    samples = distance[ridge]
    samples = samples[samples >= 1.0]
    if samples.size < 50:
        return "line", 0.0, "Too little ink to classify; assuming a line drawing"

    pen = float(np.percentile(samples, 15))
    thick_fraction = float((samples >= max(pen * 2.0, pen + 1.5)).mean())

    if thick_fraction >= cfg.poche_thick_fraction_threshold:
        return "poche", thick_fraction, (
            f"Filled-poche drawing: {thick_fraction:.0%} of stroke length is at least "
            f"twice the {pen * 2:.1f}px pen width"
        )
    return "line", thick_fraction, (
        f"Line drawing: only {thick_fraction:.0%} of stroke length exceeds the "
        f"{pen * 2:.1f}px pen width, so walls are drawn as strokes, not filled bands. "
        "Wall thickness will be assumed, not measured."
    )


def detect_walls(ink_mask: np.ndarray, cfg: PipelineSettings) -> WallMaskResult:
    notes: list[str] = []
    warnings: list[str] = []

    # Hatched (non-solid) walls must be solidified first or their local
    # thickness measures as the hatch stroke width, not the wall width.
    solid = cv2.morphologyEx(
        ink_mask, cv2.MORPH_CLOSE, _disk(cfg.hatch_close_px), iterations=1
    )

    # Radius of the largest disk centred on each ink pixel that stays in the ink.
    # For a stroke of width w, ridge pixels have distance ~ w/2.
    distance = cv2.distanceTransform((solid > 0).astype(np.uint8), cv2.DIST_L2, 5)

    representation, thick_fraction, representation_note = classify_representation(
        solid, distance, cfg
    )
    notes.append(representation_note)

    if representation == "line":
        return _detect_walls_line_mode(
            solid, distance, ink_mask, thick_fraction, cfg, notes, warnings
        )

    radius, modal_thickness, radius_note = estimate_wall_radius(solid, distance, cfg)
    notes.append(radius_note)

    if radius < cfg.wall_thickness_min_px / 2.0:
        radius = cfg.wall_thickness_min_px / 2.0

    wall_mask = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _disk(int(round(radius))), iterations=1)
    wall_mask = _reject_blobs(wall_mask, cfg, notes)

    ink_area = float((ink_mask > 0).sum())
    coverage = float((wall_mask > 0).sum()) / ink_area if ink_area else 0.0
    notes.append(f"Wall mask keeps {coverage:.1%} of the ink")

    # Stairs are looked for in the *ink*, not in the wall mask, and nothing is
    # taken out of either. On a poché drawing the walls are filled bands and the
    # treads are ruled at annotation weight, so a flight never reaches the wall
    # mask - which is why ``simple.pdf``'s entrance stair, nine treads across the
    # front of the building, was missing from the model entirely. Recognising it
    # is all that is needed: the treads were never mistaken for walls here, and
    # what the flight is for downstream is an ``IfcStair`` and a pocket that does
    # not flood as a room.
    stairs = _stair_fields(ink_mask, cfg)
    if stairs:
        notes.append(
            f"{len(stairs)} staircase(s) recognised in the ink from "
            + "; ".join(
                f"{f.tread_count} lines {f.going_px:.1f}px apart" for f in stairs
            )
            + " - drawn at annotation weight, so they were never in the wall mask"
        )

    if coverage < 0.05:
        warnings.append(
            f"low_wall_coverage: only {coverage:.1%} of ink survived the thickness filter. "
            "Expect missing walls."
        )
    elif coverage > 0.75:
        warnings.append(
            f"high_wall_coverage: {coverage:.1%} of ink was classified as wall. The drawing may be "
            "a filled render or a photo rather than a line plan; expect phantom walls."
        )

    return WallMaskResult(
        representation="poche",
        wall_mask=wall_mask,
        distance_map=distance,
        radius_px=radius,
        modal_thickness_px=modal_thickness,
        coverage=coverage,
        stairs=stairs,
        notes=notes,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
def estimate_wall_radius(
    solid: np.ndarray, distance: np.ndarray, cfg: PipelineSettings
) -> tuple[float, float, str]:
    """Choose the opening radius: just above the drawing's pen width.

    A bug worth recording, because the fix is the whole method
    ---------------------------------------------------------
    The first version used Otsu on the skeleton's distance-transform values, on
    the theory that stroke half-widths are bimodal - thin line work versus thick
    wall poche. That is wrong in a specific and instructive way. A real plan has
    **three** modes, not two:

        pen strokes ~1 px  |  115 mm partitions ~6 px  |  230 mm external ~13 px

    Otsu, being a two-class method, put its threshold between the two *wall*
    modes. Every internal partition was deleted, all seven rooms merged into one
    region, and the wall mask still looked entirely plausible in the debug
    render - only the room count gave it away. This is exactly why stage 6
    reports region counts and why the eval harness scores wall recall: the
    failure was invisible in the image and obvious in the numbers.

    The fix is to stop asking "where does the population split?" (three modes, so
    the question is ill-posed) and ask the question we can actually answer:
    **how wide is the pen?** Line weight is the tightest, most reliable
    distribution on any drawing - it is one setting in the CAD file, so nearly
    all of the thin population sits within a pixel of it. A low percentile of the
    ridge half-widths estimates it robustly, and the radius is set just above:

        radius = percentile(half_widths, 15) x 1.7

    Anything the pen drew (dimension lines, hatching, furniture, text, door
    swings) has a half-width at or below the pen and is removed. Anything drawn
    as poche - which is every wall, by drafting convention - survives. The 1.7
    multiplier is the only free parameter and it is bounded on both sides: below
    ~1.4 anti-aliased pen strokes start surviving, above ~2.5 the thinnest
    partitions start dying.

    A retention guard then catches the pathological cases: if the chosen radius
    keeps almost nothing, the estimate was too aggressive and we step down.
    """
    ridge = skeletonize(solid > 0)
    samples = distance[ridge]
    samples = samples[samples >= 1.0]

    lo, hi = cfg.wall_thickness_min_px / 2.0, cfg.wall_thickness_max_px / 2.0

    if samples.size < 50:
        return lo, lo * 2, "Too little ink to measure stroke thickness; used the floor value"

    if float(samples.max() - samples.min()) < 1.0:
        value = float(np.median(samples))
        return value, value * 2, (
            f"Uniform stroke half-width {value:.1f}px - this drawing has no wall poche at all "
            "(single-line diagram); wall thickness cannot be measured from the image"
        )

    pen_half_width = float(np.percentile(samples, 15))
    radius = float(np.clip(pen_half_width * 1.7, lo, hi))

    ink_area = float((solid > 0).sum()) or 1.0
    trace: list[str] = []
    retained = 0.0
    for _ in range(4):
        mask = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _disk(int(round(radius))), iterations=1)
        retained = float((mask > 0).sum()) / ink_area
        trace.append(f"r={radius:.1f}->{retained:.0%}")
        if retained >= 0.08 or radius <= lo + 1e-6:
            break
        radius = max(lo, radius * 0.6)  # too aggressive; step down and retry

    # Otsu is still useful as a *reported* diagnostic - a large gap between it
    # and the chosen radius is the signature of the trimodal case above.
    otsu = float(threshold_otsu(samples))
    thick = samples[samples >= radius]
    modal_thickness = float(np.median(thick)) * 2.0 if thick.size else radius * 2.0

    note = (
        f"Pen half-width {pen_half_width:.2f}px (p15 of {samples.size} ridge samples) "
        f"-> opening radius {radius:.1f}px, retaining {retained:.0%} of ink "
        f"[{', '.join(trace)}]; Otsu would have said {otsu:.1f}px; "
        f"modal wall thickness {modal_thickness:.1f}px"
    )
    return radius, modal_thickness, note


def _detect_walls_line_mode(
    solid: np.ndarray,
    distance: np.ndarray,
    ink_mask: np.ndarray,
    thick_fraction: float,
    cfg: PipelineSettings,
    notes: list[str],
    warnings: list[str],
) -> WallMaskResult:
    """Wall detection for drawings whose walls are strokes, not filled bands.

    There is no thickness signal to exploit, so the discriminator has to be
    *shape and extent* instead: a wall is a long, straight, axis-aligned run of
    ink that participates in the network enclosing the plan. Furniture outlines,
    leader lines, hatching and stair treads are short, or curved, or isolated.

    The filter is deliberately geometric rather than clever:

    1. Keep only components long enough to be a wall run (the same page-relative
       diagonal test used in poche mode, which the arrowheads and dashes fail).
    2. Extract long axis-aligned runs with a morphological open along each axis
       separately, then union them. A 3 m wall survives a 40-px horizontal
       structuring element; a door swing arc, a stair tread and the letter "H"
       do not.
    3. Add back the junction pixels where the two families cross, so corners stay
       connected - opening along one axis erases the other axis's contribution at
       a corner, and losing corners would break every room loop.

    Why step 2 closes before it opens
    ---------------------------------
    A wall is not the same thing as an unbroken run of ink, because **a wall's
    own doorways cut it into pieces**, and the open in step 2 measures the
    pieces. On ``medium.pdf`` the wall between each flat's hall and its
    kitchen/bedroom strip is 356 px long and is interrupted twice - by the
    kitchen archway and by the bedroom door - leaving solid segments of 60, 35
    and 45 px against a 100 px threshold. Every one of them was erased, in all
    eight flats. What followed did not look like a wall-detection failure: the
    toilet lost the wall its door hangs in, the hall flooded into the bedroom and
    the kitchen so eight regions came back for thirty-two, and the D/D1/O tags -
    read correctly off the drawing - were inserted onto whatever wall happened to
    be nearest, which put the bedroom's door inside the kitchen.

    So the run test is applied to the ink **closed along the axis being tested**
    first, by just over a door width. That asks "is this pixel part of a long
    wall line, allowing for the openings in it?" rather than "is this pixel part
    of a long unbroken stroke?". The result is then intersected back with the
    original ink, so the closing decides *what to keep* and never *what to draw*:
    a bridged doorway is not painted into the wall mask, and stage 5 still finds
    the gap and calls it an opening.

    The bridge is bounded above by the thing it must not do - join two walls that
    merely face each other. At 1.15 m it is wider than any leaf or archway on
    these sheets and far narrower than the 1.45 m corridor, which is the closest
    pair of walls on the plan.
    """
    page_diagonal = float(np.hypot(*solid.shape[:2]))
    run_length = max(12, int(cfg.line_mode_min_run_fraction * page_diagonal))
    bridge = max(1, int(cfg.line_mode_doorway_bridge_fraction * page_diagonal))

    horizontal = _axis_runs(solid, (run_length, 1), (bridge, 1))
    vertical = _axis_runs(solid, (1, run_length), (1, bridge))
    runs = cv2.bitwise_or(horizontal, vertical)

    # Reconnect corners: dilate the runs a little and intersect with the original
    # ink, which restores the few pixels at each junction that both opens dropped.
    bridged = cv2.bitwise_and(
        cv2.dilate(runs, _disk(max(2, int(run_length * 0.06)))), solid
    )
    wall_mask = cv2.bitwise_or(runs, bridged)
    wall_mask = _reject_blobs(wall_mask, cfg, notes)
    wall_mask = _reject_line_mode_annotation(wall_mask, notes)

    ink_area = float((ink_mask > 0).sum())
    coverage = float((wall_mask > 0).sum()) / ink_area if ink_area else 0.0
    notes.append(
        f"Line mode: kept axis-aligned runs of at least {run_length}px "
        f"({coverage:.1%} of ink)"
    )

    outline_width = _stroke_width(wall_mask)
    wall_mask, stairs, stair_note = _remove_stair_treads(wall_mask, cfg)
    if stair_note:
        notes.append(stair_note)
    filled, cavity_note = _fill_wall_cavities(wall_mask, cfg, stairs)
    hollow_share = float((filled > 0).sum()) / max(coverage * ink_area, 1.0) - 1.0
    if cavity_note and hollow_share >= _DOUBLE_LINE_MIN_CAVITY_SHARE:
        notes.append(cavity_note)
        result = _solid_walls_from_outlines(
            filled, ink_mask, outline_width, hollow_share, notes, warnings
        )
        result.stairs = stairs
        return result

    warnings.append(
        "assumed_wall_thickness: this drawing has no wall poche, so thickness is "
        "assumed from the external/internal classification rather than measured. "
        "Set it in the review step if the quantities matter."
    )
    if coverage < 0.05:
        warnings.append(
            f"low_wall_coverage: only {coverage:.1%} of ink survived. Expect missing walls."
        )

    return WallMaskResult(
        representation="line",
        wall_mask=wall_mask,
        distance_map=distance,
        radius_px=1.0,
        modal_thickness_px=0.0,
        coverage=coverage,
        notes=notes,
        warnings=warnings,
    )


#: How much a drawing's wall ink must grow when its outlines are filled before we
#: call it a double-line drawing rather than a single-line one. A genuine
#: single-stroke plan encloses nothing and grows by ~0%; medium.pdf grows by 34%,
#: because a third of every wall bar is the paper inside it.
_DOUBLE_LINE_MIN_CAVITY_SHARE = 0.15


def _stroke_width(mask: np.ndarray) -> float:
    """Median full width of the strokes in a mask, in pixels."""
    ridge = skeletonize(mask > 0)
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    samples = distance[ridge]
    samples = samples[samples >= 0.5]
    return float(np.median(samples)) * 2.0 if samples.size else 0.0


def _solid_walls_from_outlines(
    wall_mask: np.ndarray,
    ink_mask: np.ndarray,
    outline_width: float,
    hollow_share: float,
    notes: list[str],
    warnings: list[str],
) -> WallMaskResult:
    """Finish a drawing whose walls turned out to be outlines, not strokes.

    Once the outlines are filled the mask is, for every purpose downstream,
    poche - so it is measured like poche rather than assumed like a line
    drawing. That is worth doing rather than skipping: the thickness is *in the
    drawing*, and the alternative is to assume one brick externally and half a
    brick internally, which on medium.pdf would have been wrong for both (its
    walls measure 9" and 6").

    It also fixes the geometry, not just the number. Skeletonising a hollow bar
    gives two centrelines, one per face, half a wall apart; skeletonising the
    filled bar gives one, down the middle, where a wall centreline belongs.

    Why the filled bar is then eroded by half a pen width
    ----------------------------------------------------
    **A wall's face is the centre of the line that draws it, not the outer edge
    of that line's ink.** The filled bar runs from the far edge of one face line
    to the far edge of the other, so it overstates the masonry by one pen width
    and understates every room by the same amount. It is a small number and a
    systematic one, which is the combination that does damage: on medium.pdf the
    kitchen measured 135 x 211 px against a true 140 x 216, and since the scale
    is a printed dimension divided by that span, a 3.6% under-measure came back
    as a 3.6% over-estimate of the whole building.

    The correction is measured, not assumed - the outline's own stroke width is
    taken off the filled bar, half from each face.
    """
    # Half the stroke, and no half-pixel correction. Taking one off - on the
    # argument that the distance transform reports half-width plus a half pixel -
    # was measured and is wrong: it leaves the masonry a pixel proud on each
    # face, and medium.pdf's 6" partitions then come out 173 mm instead of the
    # 150 they measure at this inset. The wall thickness is the check that
    # settles it, because the drawing is dimensioned in whole inches.
    # Half the stroke, and no half-pixel correction. Taking one off - on the
    # argument that the distance transform reports half-width plus a half pixel -
    # was measured and is wrong: it leaves the masonry a pixel proud on each
    # face, and medium.pdf's 6" partitions then come out 173 mm instead of the
    # 150 they measure at this inset. The wall thickness is the check that
    # settles it, because the drawing is dimensioned in whole inches.
    #
    # A run drawn as a *single* stroke is erased outright by this, being only as
    # wide as the erosion. That is the right outcome and was worth proving:
    # sparing such runs was tried, to keep the one wall dividing medium.pdf's
    # common W.C. from the staircase, and it cost more than it bought. A
    # single-stroke wall is solid along its whole length, so it reads to the
    # inked-masonry test as a window symbol with hollow wall either side, and
    # four phantom windows of 345-2101 mm appeared on the three such runs. The
    # W.C. keeps its enclosure for a better reason anyway - see the cavity
    # outlier test in _fill_wall_cavities - so nothing here needs sparing.
    inset = int(round(outline_width / 2.0))
    if inset >= 1:
        wall_mask = cv2.erode(wall_mask, _disk(inset), iterations=1)
        notes.append(
            f"Trimmed {inset}px from each wall face: the face is the centre of the line "
            f"that draws it, and that line is {outline_width:.1f}px wide"
        )

    distance = cv2.distanceTransform((wall_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ridge = skeletonize(wall_mask > 0)
    samples = distance[ridge]
    samples = samples[samples >= 1.0]
    modal_thickness = float(np.median(samples)) * 2.0 if samples.size else 0.0

    ink_area = float((ink_mask > 0).sum())
    coverage = float((wall_mask > 0).sum()) / ink_area if ink_area else 0.0
    notes.append(
        f"Double-line drawing: filling the wall outlines added {hollow_share:.0%} to the "
        f"wall ink, so the masonry is drawn and can be measured - modal thickness "
        f"{modal_thickness:.1f}px. Thickness is measured here, not assumed."
    )
    return WallMaskResult(
        representation="double_line",
        wall_mask=wall_mask,
        distance_map=distance,
        radius_px=max(1.0, modal_thickness / 2.0),
        modal_thickness_px=modal_thickness,
        coverage=coverage,
        notes=notes,
        warnings=warnings,
    )


def _remove_stair_treads(
    mask: np.ndarray, cfg: PipelineSettings
) -> tuple[np.ndarray, list[StairField], str]:
    """Recognise a flight of stairs by its treads, and take them out of the mask.

    A staircase is the one thing on a residential plan drawn as a **texture**
    rather than as an object. Every other mark means something on its own - this
    line is a wall face, this arc is a door swing. A flight is a dozen parallel
    lines a tread apart, and no single one of them means anything: the meaning is
    entirely in the repetition.

    That is why it used to go wrong in so many ways at once. A tread is a long
    straight axis-aligned run of ink, which is exactly what the line-mode
    detector looks for, so treads became walls. Their pocket became rooms, and
    those rooms then justified keeping the walls, which is how a stair survived a
    prune written to remove precisely this. And once the cavities were filled,
    the gaps between treads - 18 px on ``medium.pdf``, well inside what counts as
    the hollow middle of a wall - were filled too, welding the flight into one
    block whose skeleton ran diagonally through the middle and reported itself as
    a 2.4 m thick wall.

    So it is recognised **here**, before the fill, which is the last moment the
    pattern is still visible. And it is recognised from the **gaps** rather than
    from the treads, because a gap between two nosings is a closed slot of paper
    and is therefore its own connected component, whereas the treads are welded
    to the stringers and to the rest of the building - on this sheet every wall
    in the plan is one component, so nothing about a tread is locally
    measurable, while the slots beside it are.

    The test is the repetition, and nothing else on a residential sheet comes
    near passing it: a flight's going is one number repeated a dozen times, while
    the spacings between a building's walls vary by an order of magnitude.

    What is removed is the treads, not the pocket. The walls enclosing the
    stairwell are real walls and stay; the lines ruled across it do not.
    """
    fields = _stair_fields(mask, cfg)
    if not fields:
        return mask, [], ""

    cleared = mask.copy()
    for field_ in fields:
        x0, y0, x1, y1 = field_.bbox
        # Clear the treads and the paper between them, but stop short of the
        # pocket's own boundary - the stairwell's walls are walls.
        cleared[y0 + 1 : y1, x0 + 1 : x1] = 0
    note = "; ".join(
        f"{f.tread_count} lines {f.going_px:.1f}px apart" for f in fields
    )
    return cleared, fields, (
        f"Removed {len(fields)} run(s) of evenly-spaced parallel lines ({note}) - "
        "that is a staircase drawn as treads, not a row of walls"
    )


def _stair_fields(mask: np.ndarray, cfg: PipelineSettings) -> list[StairField]:
    """The flights in this mask, found from the slots between their treads.

    Separated from the removal above because on a **poché** drawing there is
    nothing to remove. There the walls are filled bands and the treads are ruled
    at annotation weight, so they never reach the wall mask in the first place -
    which is why ``simple.pdf``'s entrance stair, nine treads in plain sight at
    the front of the building, was not in the model. On that drawing this runs
    over the ink instead, and is pure recognition: the flight is reported so it
    can become an ``IfcStair`` and stop its pocket flooding as a room, and the
    wall mask is not touched at all.
    """
    background = (mask == 0).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(background, 4)
    if count <= 1:
        return []

    border = np.zeros(count, dtype=bool)
    for edge in (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]):
        border[np.unique(edge)] = True

    slots: list[tuple[float, float, int, int, int, int]] = []
    for index in range(1, count):
        if border[index]:
            continue
        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        w = int(stats[index, cv2.CC_STAT_WIDTH])
        h = int(stats[index, cv2.CC_STAT_HEIGHT])
        if min(w, h) > cfg.stair_max_going_px:
            continue
        if max(w, h) < cfg.stair_min_tread_length_px:
            continue
        slots.append((float(centroids[index][0]), float(centroids[index][1]), x, y, w, h))
    if len(slots) < cfg.stair_min_treads:
        return []

    fields = _merge_adjacent_flights(
        [
            run
            for horizontal in (False, True)
            for run in _tread_slot_runs(slots, horizontal, cfg)
        ],
        cfg,
    )
    return [_grown_to_its_treads(field_, slots, cfg) for field_ in fields]


#: A void this much wider than the drawing's typical one is a room rather
#: than the hollow middle of a wall. A building draws two or three wall
#: thicknesses and draws them everywhere, so its cavities are a tight
#: population and an outlier stands well clear of it.
_CAVITY_OUTLIER_RATIO = 2.5


#: How much larger than the flight's own treads a slot may be and still be
#: taken as another of them. Generous, because a tread cut short by a landing is
#: a real tread; the thing it has to exclude is a room.
_TREAD_SHAPE_TOLERANCE = 1.6


def _grown_to_its_treads(
    field_: StairField,
    slots: list[tuple[float, float, int, int, int, int]],
    cfg: PipelineSettings,
) -> StairField:
    """Extend a flight to cover every tread slot that belongs to it.

    Finding the *pattern* and finding its *extent* are different jobs, and the
    run search is built for the first. It needs consecutive slots to be an even
    step apart, so it stops wherever a landing, a stringer or a break line
    interrupts the rhythm - which on a dog-leg is halfway up. The footprint that
    comes out then covers part of the well, and the parts it misses stay behind
    as a room and as the diagonals a skeleton draws across an empty box.

    Once the flight is known to *be* a flight, extent is a much easier question:
    any slot of the same shape sitting against it is another of its treads. So
    grow the box over the slots that touch it until it stops growing.
    """
    x0, y0, x1, y1 = field_.bbox
    # Bounded three ways, because growth is iterative and the slot list holds
    # every wall cavity on the sheet, so one wrong step walks the box across the
    # building. A candidate has to be touching the box already, and it has to
    # look like one of *this flight's own* treads - in **both** directions.
    #
    # Matching only the narrow direction is not enough, and the case that shows
    # why is on medium.pdf: the common W.C. beside the stair contains a 15 x 78
    # px slot. It is as narrow as a tread (12-14 px) and it sits against the
    # flight, so a width-only test absorbs it, the box grows across the W.C.'s
    # only wall, and clearing the box then deletes that wall - taking the room
    # with it. Across the flight it is nothing like a tread: the treads are cut
    # by their stringers at 21-34 px and it runs 78.
    own = [
        (sw, sh)
        for _cx, _cy, sx, sy, sw, sh in slots
        if x0 <= sx and sx + sw <= x1 and y0 <= sy and sy + sh <= y1
    ]
    if not own:
        return field_
    tread_w = float(np.median([w for w, _ in own])) * _TREAD_SHAPE_TOLERANCE
    tread_h = float(np.median([h for _, h in own])) * _TREAD_SHAPE_TOLERANCE

    reach = field_.going_px
    absorbed = True
    while absorbed:
        absorbed = False
        for _cx, _cy, sx, sy, sw, sh in slots:
            if sw > tread_w or sh > tread_h:
                continue
            if not _boxes_near((sx, sy, sx + sw, sy + sh), (x0, y0, x1, y1), reach):
                continue
            grown = (min(x0, sx), min(y0, sy), max(x1, sx + sw), max(y1, sy + sh))
            if grown != (x0, y0, x1, y1):
                x0, y0, x1, y1 = grown
                absorbed = True
    return StairField(
        bbox=(x0, y0, x1, y1),
        tread_count=field_.tread_count,
        going_px=field_.going_px,
        width_px=float(x1 - x0 if field_.horizontal else y1 - y0),
        horizontal=field_.horizontal,
        notes=field_.notes,
    )


def _merge_adjacent_flights(
    fields: list[StairField], cfg: PipelineSettings
) -> list[StairField]:
    """Join the runs that are one staircase.

    A dog-leg is a single stair drawn as two flights either side of a landing,
    and a plan cuts each flight's treads into further runs wherever a stringer
    or a break line crosses them. Left separate, each run's footprint covers
    only part of the well - which matters, because the well is identified by
    *area*: on medium.pdf the four partial runs covered 46% of the stair pocket
    and the 50% test that should have stopped it being a room just failed.

    Runs that touch, or sit within a going of one another, are the same stair.
    """
    if not fields:
        return []
    remaining = list(fields)
    merged: list[StairField] = []
    reach = cfg.stair_max_going_px
    while remaining:
        group = [remaining.pop()]
        changed = True
        while changed:
            changed = False
            for candidate in list(remaining):
                if any(_boxes_near(candidate.bbox, member.bbox, reach) for member in group):
                    group.append(candidate)
                    remaining.remove(candidate)
                    changed = True
        x0 = min(f.bbox[0] for f in group)
        y0 = min(f.bbox[1] for f in group)
        x1 = max(f.bbox[2] for f in group)
        y1 = max(f.bbox[3] for f in group)
        horizontal = max(group, key=lambda f: f.tread_count).horizontal
        merged.append(
            StairField(
                bbox=(x0, y0, x1, y1),
                tread_count=sum(f.tread_count for f in group),
                going_px=float(np.median([f.going_px for f in group])),
                width_px=float(x1 - x0 if horizontal else y1 - y0),
                horizontal=horizontal,
                notes=[note for f in group for note in f.notes],
            )
        )
    return merged


def _boxes_near(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int], reach: float
) -> bool:
    return (
        a[0] - reach <= b[2] and b[0] - reach <= a[2]
        and a[1] - reach <= b[3] and b[1] - reach <= a[3]
    )


def _tread_slot_runs(
    slots: list[tuple[float, float, int, int, int, int]],
    horizontal: bool,
    cfg: PipelineSettings,
) -> list[StairField]:
    """Runs of evenly-spaced slots, which is what the gaps between treads are.

    ``horizontal`` selects treads running left-right, so the slots stack up the
    page and it is their *y* centres that must be evenly spaced.
    """
    # A slot between two treads is long across the flight and short along it.
    members = [
        s for s in slots
        if (s[5] > s[4]) is not horizontal and max(s[4], s[5]) >= cfg.stair_min_tread_length_px
    ]
    if len(members) < cfg.stair_min_treads:
        return []

    axis = 1 if horizontal else 0          # the direction the going runs in
    other = 0 if horizontal else 1

    # Band across the flight first. A dog-legged stair has two or three rows of
    # treads stacked up the page, and sorting the whole set by the going axis
    # interleaves them - two slots at the same x from different rows come out
    # adjacent with a step of zero, which breaks the run at every tread.
    reach = float(np.median([max(s[4], s[5]) for s in members])) * 0.6
    members.sort(key=lambda s: s[other])
    bands: list[list[tuple[float, float, int, int, int, int]]] = [[members[0]]]
    for slot in members[1:]:
        if slot[other] - bands[-1][-1][other] <= reach:
            bands[-1].append(slot)
        else:
            bands.append([slot])

    runs: list[list[tuple[float, float, int, int, int, int]]] = []
    for band in bands:
        if len(band) < cfg.stair_min_treads:
            continue
        band.sort(key=lambda s: s[axis])
        runs.append([band[0]])
        for slot in band[1:]:
            step = slot[axis] - runs[-1][-1][axis]
            if cfg.stair_min_going_px <= step <= cfg.stair_max_going_px:
                runs[-1].append(slot)
            else:
                runs.append([slot])

    fields: list[StairField] = []
    for run in runs:
        if len(run) < cfg.stair_min_treads:
            continue
        goings = [b[axis] - a[axis] for a, b in zip(run, run[1:])]
        going = float(np.median(goings))
        if not going:
            continue
        spread = float(np.std(goings)) / going
        if spread > cfg.stair_going_spread:
            continue
        x0 = min(s[2] for s in run)
        y0 = min(s[3] for s in run)
        x1 = max(s[2] + s[4] for s in run)
        y1 = max(s[3] + s[5] for s in run)
        fields.append(
            StairField(
                bbox=(x0, y0, x1, y1),
                tread_count=len(run) + 1,   # n slots are cut by n+1 treads
                going_px=going,
                # The flight's width is measured across the going, not along it:
                # treads running vertically means the stair climbs left-to-right,
                # so its width is the vertical extent.
                width_px=float(x1 - x0 if horizontal else y1 - y0),
                horizontal=horizontal,
                notes=[
                    f"{len(run) + 1} parallel lines {going:.1f}px apart, spacing "
                    f"varying by {spread:.1%} - a flight of stairs, not a row of walls"
                ],
            )
        )
    return fields


def _fill_wall_cavities(
    mask: np.ndarray, cfg: PipelineSettings, stairs: list[StairField] | None = None
) -> tuple[np.ndarray, str]:
    """Fill voids enclosed by wall ink and too narrow to be a room.

    A wall drawn as two faces encloses paper, and that paper is masonry. Left
    unfilled it is free space: the room flood pours into it through the bar's
    open ends and doorways, and every room comes back one wall thicker than it
    is. Measured on ``medium.pdf``, the top-left kitchen has a true clear span
    of 140 x 216 px and the flood returned 147 x 233 - which, divided into the
    printed ``6'6"X10'``, put the whole drawing at 13.27 mm/px against a true
    13.9. Five percent low on every quantity in the file, and reported at 90%
    confidence, because both axes were inflated alike and so agreed with each
    other beautifully.

    What separates a cavity from a room is size, by a wide margin: a cavity is
    as wide as a wall, a room is as wide as a room. Filling every enclosed void
    whose largest inscribed disk fits inside the thickest masonry the pipeline
    admits leaves rooms alone - the narrowest room on these plans is a 1.2 m
    toilet at ~43 px inscribed radius, against a 30 px ceiling.
    """
    background = (mask == 0).astype(np.uint8)
    count, labels = cv2.connectedComponents(background, connectivity=4)
    if count <= 1:
        return mask, ""

    # Anything the page border reaches is outdoors, not a cavity.
    border = np.zeros(count, dtype=bool)
    for edge in (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]):
        border[np.unique(edge)] = True

    # One distance transform for the whole background; a component's largest
    # inscribed disk is simply the largest distance value inside it.
    distance = cv2.distanceTransform(background, cv2.DIST_L2, 5)
    peak = np.zeros(count, dtype=np.float32)
    np.maximum.at(peak, labels.ravel(), distance.ravel())

    fill = (peak <= cfg.wall_thickness_max_px / 2.0) & ~border
    fill[0] = False

    # A stairwell whose treads have just been taken out is an empty pocket the
    # size of a small room, and on medium.pdf its inscribed radius lands right on
    # the ceiling above - so it was filled solid, and the flight came back as a
    # 3 m block of masonry. It is not a wall cavity; it is the void the stair
    # occupies, and stage 8 writes an IfcStair into it.
    if stairs:
        inside = np.zeros(mask.shape[:2], dtype=bool)
        for flight in stairs:
            x0, y0, x1, y1 = flight.bbox
            inside[y0:y1 + 1, x0:x1 + 1] = True
        for index in np.unique(labels[inside]):
            fill[index] = False

    # A void far wider than the drawing's other voids is a room, not a wall.
    #
    # ``wall_thickness_max_px`` is a bound on any wall on any drawing, so half of
    # it admits a void 60 px across - which is a small room. medium.pdf's common
    # W.C. beside the staircase is exactly that: 60 px wide, an inscribed disk of
    # 20.6 px, and it was being filled in solid. The drawing's only W.C. became a
    # block of masonry, and the 3D view showed a blank corner where the sheet
    # says TOILET.
    #
    # What separates them is not the absolute width - at some width a wall and a
    # cupboard are the same - but that **a building has two or three wall
    # thicknesses and draws them everywhere**. The cavities of one drawing are
    # therefore a tight population, and this one's are: every genuine cavity on
    # medium.pdf peaks between 7.0 and 8.0 px, against the W.C.'s 20.6. So the
    # limit is taken from the drawing rather than from the constant, and the
    # constant stays as the ceiling it was meant to be.
    #
    # The drawing's own word for the room would settle it better still, and
    # cannot: ``TOILET`` there is set vertically in a 60 px slot and no OCR pass
    # reads it until the region has been cut and enlarged, which is several
    # stages after this one and cannot happen if the region was filled in here.
    candidates = np.flatnonzero(fill)
    if candidates.size:
        typical = float(np.median(peak[candidates]))
        limit = max(typical * _CAVITY_OUTLIER_RATIO, float(cfg.wall_thickness_min_px))
        fill &= peak <= limit

    if not fill.any():
        return mask, ""

    filled = mask.copy()
    filled[fill[labels]] = 255
    return filled, (
        f"Filled {int(fill.sum())} voids enclosed by wall ink and narrower than "
        f"{cfg.wall_thickness_max_px}px - the hollow middles of walls drawn as two faces"
    )


def _axis_runs(
    solid: np.ndarray, run: tuple[int, int], bridge: tuple[int, int]
) -> np.ndarray:
    """Ink belonging to a long run along one axis, doorways allowed.

    Close by ``bridge`` so a wall's openings do not count as its ends, open by
    ``run`` to keep only what is genuinely long, then intersect with the input so
    only real ink is returned. The intersection is the important line: without it
    the closing would paint every doorway shut and stage 5 would have no gap left
    to find.
    """
    closed = cv2.morphologyEx(
        solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, bridge)
    )
    opened = cv2.morphologyEx(
        closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, run)
    )
    return cv2.bitwise_and(opened, solid)


#: A component keeping this little of its ink away from its own bbox edges is an
#: outline and nothing else - a rectangle with hollow middle. 6% inset, 10% ink.
_OUTLINE_INSET = 0.06
_OUTLINE_INTERIOR_INK = 0.10
#: Never let this filter take more than this share of the wall ink. If it wants
#: to, the assumption that the largest component is the building was wrong.
_MAX_ANNOTATION_SHARE = 0.40


def _reject_line_mode_annotation(mask: np.ndarray, notes: list[str]) -> np.ndarray:
    """Drop the drawing's *annotation frame* from a line-mode wall mask.

    On a poché drawing the stroke-thickness filter does this for free: a
    dimension chain is drawn with a hairline and a wall is not, so the chains
    never reach the wall mask at all. **A line drawing has no such distinction.**
    Every wall is one pen stroke, and so is every dimension line, witness line,
    plot boundary and north arrow - they survive the axis-aligned-run opening
    exactly as well as the masonry does, because they are long straight lines,
    which is precisely what that opening looks for.

    The consequences are not confined to a wrong wall count. On medium.pdf the
    surviving frame took the wall mask's bounding box out to the sheet edge, and
    that bounding box is what the overall-dimension-chain estimator measures
    ``39'-6"`` and ``92'-9"`` against - so every scale candidate came out wrong,
    the sane ones were rejected by the plausibility gate, and the drawing fell
    back to 10 mm/px at 5% confidence with every dimension in the IFC wrong by a
    third. The plot rectangle also trapped the room flood in the gap between
    itself and the building, inventing three "rooms" of 38, 54 and 47 m2.

    Two tests, both purely geometric, and both anchored on the observation that
    **the building is the largest connected run of wall ink**:

    * *Outside it.* A component that does not touch the building's bounding box
      at all is not part of the building. That is the dimension chains down the
      left and across the top, and the north arrow.
    * *Around it.* A component whose bounding box **contains** the building's and
      whose own ink is a bare outline - almost nothing away from its own edges -
      is a plot or setback line. A building has partitions inside it; a boundary
      line is four sides and a hole. Measured on medium.pdf: the plot rectangle
      keeps 1.6% of its bbox as ink with essentially none of it inland, the
      building keeps 5.1% spread throughout.
    """
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 2:
        return mask

    total_ink = float(binary.sum())
    building = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    bx, by = stats[building, cv2.CC_STAT_LEFT], stats[building, cv2.CC_STAT_TOP]
    bw, bh = stats[building, cv2.CC_STAT_WIDTH], stats[building, cv2.CC_STAT_HEIGHT]
    margin = 0.02 * max(bw, bh)

    outside, frames, dropped_ink = [], [], 0.0
    for index in range(1, count):
        if index == building:
            continue
        x, y = stats[index, cv2.CC_STAT_LEFT], stats[index, cv2.CC_STAT_TOP]
        w, h = stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]
        area = float(stats[index, cv2.CC_STAT_AREA])

        disjoint = (
            x > bx + bw + margin or x + w < bx - margin
            or y > by + bh + margin or y + h < by - margin
        )
        if disjoint:
            outside.append(index)
            dropped_ink += area
            continue

        surrounds = (
            x <= bx + margin and y <= by + margin
            and x + w >= bx + bw - margin and y + h >= by + bh - margin
        )
        if surrounds and _is_bare_outline(labels, index, x, y, w, h, area):
            frames.append(index)
            dropped_ink += area

    if not outside and not frames:
        return mask
    if dropped_ink / max(total_ink, 1.0) > _MAX_ANNOTATION_SHARE:
        notes.append(
            "Line mode: the annotation filter wanted "
            f"{dropped_ink / total_ink:.0%} of the wall ink, which means the largest "
            "component is not the building - left the mask alone and kept everything"
        )
        return mask

    cleaned = mask.copy()
    for index in outside + frames:
        cleaned[labels == index] = 0
    notes.append(
        f"Line mode: dropped {len(outside)} annotation runs lying outside the building "
        f"and {len(frames)} boundary outline(s) enclosing it "
        f"({dropped_ink / total_ink:.0%} of wall ink) - dimension chains, plot lines"
    )
    return cleaned


def _is_bare_outline(
    labels: np.ndarray, index: int, x: int, y: int, w: int, h: int, area: float
) -> bool:
    """Is this component only the edges of its own bounding box?"""
    inset_x, inset_y = int(w * _OUTLINE_INSET), int(h * _OUTLINE_INSET)
    if w - 2 * inset_x < 3 or h - 2 * inset_y < 3:
        return False
    interior = labels[y + inset_y : y + h - inset_y, x + inset_x : x + w - inset_x]
    inland = float((interior == index).sum())
    return inland / max(area, 1.0) < _OUTLINE_INTERIOR_INK


def _reject_blobs(mask: np.ndarray, cfg: PipelineSettings, notes: list[str]) -> np.ndarray:
    """Drop components that cannot be a wall run.

    Three independent tests, each aimed at a specific thing real drawings are
    full of:

    * **Too small to be anything.** A component whose bounding diagonal is under
      ~2.5% of the page diagonal is not a wall at any scale. This is what removes
      dimension-line arrowheads, the dashes of a dashed roof outline, and the
      boxed ``D``/``W`` opening tags - all of which are thick enough to survive
      the stroke-width filter and were each becoming a phantom wall.
    * **Compact.** A solid blob that fills its bounding box and is not elongated
      is furniture or a filled symbol, not masonry.
    * **Below the absolute area floor**, as before.

    Doing this on the *mask*, before skeletonisation, matters for more than
    correctness: the topology stage is superlinear in segment count, and the junk
    these tests remove was the difference between an 18-second and a 2-second
    conversion on a real plan.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if count <= 1:
        return mask

    page_diagonal = float(np.hypot(*mask.shape[:2]))
    min_diagonal = cfg.min_wall_component_diagonal_fraction * page_diagonal

    keep = np.zeros(count, dtype=bool)
    dropped_small = dropped_tiny = dropped_blob = 0
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.wall_min_area_px:
            dropped_small += 1
            continue
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if float(np.hypot(w, h)) < min_diagonal:
            dropped_tiny += 1
            continue
        fill = area / float(max(1, w * h))
        elongation = max(w, h) / float(max(1, min(w, h)))
        if fill > 0.85 and elongation < 3.0:
            dropped_blob += 1
            continue
        keep[i] = True

    if dropped_small or dropped_blob or dropped_tiny:
        notes.append(
            f"Rejected {dropped_small} sub-minimum, {dropped_tiny} too-short "
            f"(arrowheads / dashes / tags) and {dropped_blob} solid-blob components"
        )
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)


def _disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
