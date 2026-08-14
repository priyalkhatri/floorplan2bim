"""Stage 5c - The units correct each other.

A builder's floor plate is not a drawing of eight flats. It is a drawing of one
flat, printed eight times. The draughtsman drew the unit once and arrayed it;
the sheet is a lattice with a cell in it. Every stage before this one throws
that away and detects each of the eight independently, so eight independent
detections make eight independent mistakes - and they do. On ``medium.pdf`` the
ventilator over the toilet is found in three units and missed in five, the
window in the hall is found in six and missed in two, and the archway into the
kitchen comes back as an archway, a window, a door and nothing at all in four
units that are the same unit.

None of those are hard problems in isolation. They are all the same problem:
**the detector is being asked to read a 40-pixel mark eight times, and it gets
it right most of the time.** Most of the time is exactly what a vote needs.

So this stage finds the repeat, maps every opening into the coordinates of the
cell rather than of the page, and lets the copies outvote each other. A slot
that six units agree on is asserted in all eight. A ventilator missed in unit 3
is recovered not because the ink was re-examined but because six of its
siblings have one 60 mm from the same place.

Why this is not cheating
------------------------
The template is not written down anywhere. It is *derived from the drawing*, by
this run, from the detections this pipeline made - and if the sheet is not a
repeated plan, no lattice is found and the stage returns without touching
anything. What is hard-coded is the belief that repeated things repeat, which
is the same belief :mod:`~plan2ifc.pipeline.s08b_replicate` already applies up
the storeys. This is that argument turned through ninety degrees.

Eligibility, and why the denominator is not eight
-------------------------------------------------
The eight units are identical but they are not identically placed, and the
difference matters. A left-hand unit's left wall is the west elevation; a
right-hand unit's left wall is the corridor. So the left-hand units have a
kitchen window that the right-hand units cannot have, and only the top row has
an external wall above the bedroom at all.

A vote over all eight would delete both, because both lose 4-2. So a slot is
voted on only by the units that **could** have it: the ones with a wall on that
local line, in the same relation to outdoors. Support is measured against that
set. The left-hand kitchen window is then 4 out of 4 eligible rather than 4 out
of 8, and the right-hand units never get one. No rule about left and right
appears anywhere below; it falls out of asking whether the wall is external.

Tag authority
-------------
The rest of the pipeline holds that a code the draughtsman printed beats any
inference. That survives here with one amendment: a *majority of printed tags*
beats a single printed tag. Where seven units read ``O`` at the kitchen and one
reads ``W``, the one is an OCR failure, and deferring to it in the name of tag
authority defers to the noise rather than to the draughtsman. Consensus never
overrules tags in general - it overrules a tag that its own siblings contradict,
and says so in the note.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.geometry.primitives import cluster_1d
from plan2ifc.pipeline.s05_openings import (
    _probe_span,
    opening_centre,
    probe_outward,
)
from plan2ifc.semantics import lexicon
from plan2ifc.sketch import PlanSketch, SketchOpening, SketchRoom, SketchWall

#: What one unit's reading is worth when the units disagree.
#:
#: Not a config knob because it is an ordering, not a threshold, and the order
#: is an argument about which part of the drawing was read rather than about how
#: sure any classifier felt:
#:
#: * a legible printed code, and a layout rule, rank equally at the top. Both
#:   are the draughtsman speaking - one through the tag beside the opening, one
#:   through the room names either side of it - and on these sheets the room
#:   names are the more legible of the two by a wide margin;
#: * an illegible printed code ranks below both. It is still evidence that
#:   *something* is labelled there, and no longer evidence of what;
#: * the outside-facing inference, then the raw ink, rank below that.
_WEIGHT_STRONG = 3.0
_WEIGHT_WEAK_TAG = 1.5
_SOURCE_WEIGHT = {"tag": _WEIGHT_STRONG, "outside_rule": 2.0, "ink": 1.0}


# --------------------------------------------------------------------------- #
# The lattice
# --------------------------------------------------------------------------- #
@dataclass
class UnitCell:
    """One instance of the repeated dwelling, and the frame it is read in."""

    row: int
    col: int
    origin: Point
    """Top-left corner of the cell, snapped to this unit's own bounding walls.

    Snapped per-cell rather than stepped off a pitch, because a pitch times
    four accumulates every rounding in the row spacing, and a drawing that is
    5 px wider on the right-hand column - as this one is - would put the last
    unit's openings half a slot out.
    """

    def to_local(self, p: Point) -> Point:
        return Point(x=p.x - self.origin.x, y=p.y - self.origin.y)

    def to_page(self, local: Point) -> Point:
        return Point(x=local.x + self.origin.x, y=local.y + self.origin.y)


@dataclass
class Lattice:
    """The repeat found on this plate."""

    cells: list[UnitCell]
    width_px: float
    depth_px: float
    """The unit's own extent - **not** the lattice pitch.

    On a plan with a central corridor the two are different, and confusing them
    is the difference between reading a plate correctly and reading half of it
    into the wrong frame. The pitch from one unit's left wall to the next is the
    unit plus the corridor; a cell that wide swallows the corridor and its
    neighbour's front door, and every opening on that boundary is then filed
    under a unit it is not in. So the extent is measured separately: the
    furthest bounding wall, short of the pitch, that every repeat has.
    """

    anchor_key: str
    """The room word the lattice was found from - reported, so a wrong lattice
    is traceable to the wrong word rather than being an unexplained result."""

    @property
    def size(self) -> int:
        return len(self.cells)


def _wall_lines(
    walls: list[SketchWall], horizontal: bool
) -> list[tuple[float, float, float]]:
    """Axis-aligned wall runs as ``(line, span_start, span_end)``.

    ``line`` is the constant coordinate - y for a horizontal wall, x for a
    vertical one - and the span is the extent along the other axis.
    """
    out: list[tuple[float, float, float]] = []
    for wall in walls:
        dx = abs(wall.b.x - wall.a.x)
        dy = abs(wall.b.y - wall.a.y)
        if horizontal and dx > dy:
            out.append(((wall.a.y + wall.b.y) / 2.0, min(wall.a.x, wall.b.x),
                        max(wall.a.x, wall.b.x)))
        elif not horizontal and dy >= dx:
            out.append(((wall.a.x + wall.b.x) / 2.0, min(wall.a.y, wall.b.y),
                        max(wall.a.y, wall.b.y)))
    return out


def find_lattice(sketch: PlanSketch, cfg: PipelineSettings) -> Lattice | None:
    """Find the repeated cell, or return ``None`` and leave the plate alone.

    The evidence is the drawing's own room words, for the reason
    :mod:`~plan2ifc.pipeline.s05b_layout` gives: on a plate whose flood fill
    leaks between units, the extracted room polygons are the pipeline's worst
    output and the printed lettering is its best. ``KITCHEN`` appears once per
    unit whether or not the kitchen was cut correctly.
    """
    anchors_by_key: dict[str, list[Point]] = defaultdict(list)
    for token in sketch.tokens:
        text = token.text.strip().lower().strip(".,:;()[]")
        if not text or text in lexicon.STOPWORDS:
            continue
        room = lexicon.ALIAS_INDEX.get(text)
        if room is None:
            continue
        if token.confidence < cfg.layout_room_word_min_confidence:
            continue
        anchors_by_key[room.key].append(token.centre)

    tol = cfg.consensus_lattice_tolerance_px
    anchors_by_key = {
        key: _dedupe(points, tol) for key, points in anchors_by_key.items()
    }
    if not anchors_by_key:
        return None

    # Try the room words most-repeated first and take the first that resolves to
    # a grid. Not just the most-repeated one: OCR reads KITCHEN nine times on a
    # plate with eight kitchens - the ninth is the same word found twice by two
    # passes at slightly different boxes - and a stage that gave up there would
    # give up on the strongest evidence the sheet has because of its weakest.
    # BEDROOM, at eight, then answers the question.
    ranked = sorted(anchors_by_key, key=lambda k: (-len(anchors_by_key[k]), k))
    found: tuple[str, list[Point], list[float], list[float]] | None = None
    for candidate in ranked:
        points = anchors_by_key[candidate]
        if len(points) < cfg.consensus_min_units:
            # Sorted by count, so nothing after this one has enough either.
            break
        grid = _as_grid(points, tol)
        if grid is None:
            continue
        found = (candidate, points, grid[0], grid[1])
        break
    if found is None:
        return None
    key, points, rows, cols = found

    col_pitch = _median_gap(cols)
    row_pitch = _median_gap(rows)
    if len(cols) > 1 and col_pitch <= 0:
        return None
    if len(rows) > 1 and row_pitch <= 0:
        return None
    width = col_pitch if len(cols) > 1 else _extent(points, axis="x") * 1.4
    depth = row_pitch if len(rows) > 1 else _extent(points, axis="y") * 1.4

    # The frame the units are read in comes from the *walls*, not from the
    # lettering - the word sits wherever it fitted, and BEDROOM in particular
    # sits in the top half of its unit, so a cell centred on it is half a room
    # out. What is wanted is the wall that bounds each repeat, and the way to
    # find it is that it is the wall which itself repeats at the lattice pitch.
    horizontals = _wall_lines(sketch.walls, horizontal=True)
    verticals = _wall_lines(sketch.walls, horizontal=False)
    row_origins = _repeating_line(horizontals, rows, depth)
    col_origins = _repeating_line(verticals, cols, width)

    # The pitch is how often the unit occurs; the extent is how big it is. They
    # differ by whatever sits between the repeats - here, a 5 ft corridor.
    depth = _repeating_extent(horizontals, row_origins, depth)
    width = _repeating_extent(verticals, col_origins, width)

    cells = [
        UnitCell(row=r, col=c, origin=Point(x=col_origins[c], y=row_origins[r]))
        for r in range(len(rows))
        for c in range(len(cols))
    ]
    cells = _cells_that_are_copies(sketch, cells, width, depth, cfg)
    if len(cells) < cfg.consensus_min_units:
        return None
    return Lattice(cells=cells, width_px=width, depth_px=depth, anchor_key=key)


def _cells_that_are_copies(
    sketch: PlanSketch,
    cells: list[UnitCell],
    width: float,
    depth: float,
    cfg: PipelineSettings,
) -> list[UnitCell]:
    """Keep the cells whose walls are the repeated unit's walls.

    A grid found from a repeated room word says where the word repeats, not that
    everything at those positions is the same thing. On ``Hard.pdf`` the word is
    VERANDAH, it is printed eight times in a clean 2 x 4 grid, and only six of
    those verandahs belong to a flat: the other two are the porches of a 62 m2
    Activity Area occupying the whole south-west quadrant. Taken as eight copies
    of one flat, the consensus asserted that quadrant's missing bedroom, kitchen
    and windows into it - thirty openings the building does not have.

    So the cells are checked against each other before they are allowed to vote,
    on the one thing that is not in question: the walls, which this pipeline
    reads exactly. A cell that is a copy has the copy's walls in it.

    Mirroring is tried because a mirrored flat is still a copy - almost every
    plate of repeated units is drawn as handed pairs about a party wall, and a
    check that could not see that would reject half of every plate it was given.
    """
    if len(cells) < 2:
        return cells
    grids = [_wall_grid(sketch, cell.origin, width, depth) for cell in cells]
    agreement: list[float] = []
    for index, grid in enumerate(grids):
        scores = [
            max(_grid_iou(grid, _mirrored(other, flip_x, flip_y))
                for flip_x in (False, True)
                for flip_y in (False, True))
            for position, other in enumerate(grids)
            if position != index
        ]
        agreement.append(float(np.median(scores)) if scores else 1.0)

    # No fallback to the unverified grid. Too few cells agreeing is not a failure
    # of the check, it is the answer: this plate has no repeated unit that these
    # cells describe, and the caller drops the lattice rather than letting it
    # vote. ``Hard.pdf``'s grid puts its fourth column off the edge of the sheet
    # and makes each cell 11 m across, and every cell scores under 0.2.
    return [
        cell
        for cell, score in zip(cells, agreement)
        if score >= cfg.consensus_cell_agreement
    ]


#: Resolution of the per-cell wall sketch compared above. Coarse on purpose: the
#: question is "is this the same plan", not "are these walls in the same place to
#: the millimetre", and a fine grid would answer no to two units that differ by a
#: draughtsman's 45 mm.
_CELL_GRID = 24


def _wall_grid(
    sketch: PlanSketch, origin: Point, width: float, depth: float
) -> np.ndarray:
    """Which parts of this cell have a wall running through them."""
    grid = np.zeros((_CELL_GRID, _CELL_GRID), dtype=bool)
    if width <= 0 or depth <= 0:
        return grid
    step = max(min(width, depth) / (2 * _CELL_GRID), 1e-6)
    for wall in sketch.walls:
        length = math.hypot(wall.b.x - wall.a.x, wall.b.y - wall.a.y)
        steps = int(length / step) + 1
        for index in range(steps + 1):
            t = index / steps
            gx = int((wall.a.x + (wall.b.x - wall.a.x) * t - origin.x) / width * _CELL_GRID)
            gy = int((wall.a.y + (wall.b.y - wall.a.y) * t - origin.y) / depth * _CELL_GRID)
            if 0 <= gx < _CELL_GRID and 0 <= gy < _CELL_GRID:
                grid[gy, gx] = True
    return grid


def _mirrored(grid: np.ndarray, flip_x: bool, flip_y: bool) -> np.ndarray:
    if flip_x:
        grid = grid[:, ::-1]
    if flip_y:
        grid = grid[::-1, :]
    return grid


def _grid_iou(left: np.ndarray, right: np.ndarray) -> float:
    """Agreement between two cells' walls; zero if either has none.

    An empty cell is not a copy of anything, and two of them are not copies of
    each other. Scoring empty-against-empty as a perfect match let ``Hard.pdf``'s
    two off-the-page cells vouch for each other and carry the whole bad lattice.
    """
    if not left.any() or not right.any():
        return 0.0
    union = int(np.count_nonzero(left | right))
    return float(np.count_nonzero(left & right)) / union if union else 0.0


def _repeating_extent(
    lines: list[tuple[float, float, float]],
    origins: list[float],
    pitch: float,
) -> float:
    """How far the unit runs from its origin, as far as every repeat agrees.

    Walks candidate far walls from the pitch inwards and takes the first offset
    at which *every* repeat has a wall. The pitch itself usually qualifies for
    all but the last repeat - the left-hand column's far wall at one pitch is
    the right-hand column's near wall - and it is the last repeat, with nothing
    beyond it, that rejects the wrong answer. Which is why this asks all of
    them and not just the first.
    """
    if len(origins) < 2:
        return pitch
    tolerance = pitch * 0.04
    candidates = sorted(
        {
            line - origins[0]
            for line, _, _ in lines
            if pitch * 0.3 <= line - origins[0] <= pitch * 1.02
        },
        reverse=True,
    )
    for offset in candidates:
        if all(
            _nearest_line(lines, origin + offset, tolerance) is not None
            for origin in origins
        ):
            return offset
    return pitch


def _repeating_line(
    lines: list[tuple[float, float, float]],
    centres: list[float],
    pitch: float,
) -> list[float]:
    """One bounding line per repeat, chosen so that the choice itself repeats.

    Several walls repeat at the unit pitch - on a plan of eight flats, the wall
    above each unit does, and so does the wall under each toilet. Both score
    equally on "is there a wall here in every unit", which is why the tie is
    broken on how far the line runs: the wall that bounds a unit crosses it,
    the wall under a toilet crosses a corner of it.

    Falls back to stepping off the pitch for any repeat with no wall near the
    line the others agreed on, so one missing wall costs that unit's precision
    and not the whole lattice.
    """
    if not lines or not centres:
        return [c - pitch / 2.0 for c in centres]

    tolerance = pitch * 0.18
    best: tuple[int, float, float, list[float]] | None = None
    for candidate, _, _ in lines:
        # Only lines that could be the *first* repeat's boundary: somewhere in
        # the unit ahead of the first anchor word.
        if not (centres[0] - pitch <= candidate <= centres[0]):
            continue
        hits = 0
        span = 0.0
        residual = 0.0
        origins: list[float] = []
        for index in range(len(centres)):
            target = candidate + index * pitch
            match = _nearest_line(lines, target, tolerance)
            if match is None:
                origins.append(target)
                continue
            hits += 1
            span += match[1]
            residual += abs(match[0] - target)
            origins.append(match[0])
        key = (hits, span, -residual)
        if best is None or key > (best[0], best[1], -best[2]):
            best = (hits, span, residual, origins)
    if best is None:
        return [c - pitch / 2.0 for c in centres]
    return best[3]


def _nearest_line(
    lines: list[tuple[float, float, float]], target: float, tolerance: float
) -> tuple[float, float] | None:
    """The line nearest ``target``, as ``(position, total span at that position)``.

    Span is summed over every wall run sharing the line, because a unit
    boundary is commonly drawn as several segments broken by the doors in it,
    and the longest *single* run would rank a solid short wall above a long one
    with a doorway.
    """
    grouped: dict[float, float] = defaultdict(float)
    for line, span_lo, span_hi in lines:
        if abs(line - target) <= tolerance:
            grouped[line] += span_hi - span_lo
    if not grouped:
        return None
    # Nearest first, then longest - a tie on distance is broken by substance.
    position = min(grouped, key=lambda p: (abs(p - target), -grouped[p]))
    return position, grouped[position]


def _dedupe(points: list[Point], tolerance_px: float) -> list[Point]:
    """Collapse the same word found twice by two OCR passes.

    Two readings of one label land within a character's width of each other;
    two rooms of the same type never do. Kept as the mean so a pair of slightly
    disagreeing boxes does not bias the lattice towards whichever was read
    first.
    """
    out: list[list[Point]] = []
    for p in sorted(points, key=lambda q: (q.x, q.y)):
        for group in out:
            c = group[0]
            if math.hypot(p.x - c.x, p.y - c.y) <= tolerance_px:
                group.append(p)
                break
        else:
            out.append([p])
    return [
        Point(
            x=sum(q.x for q in g) / len(g),
            y=sum(q.y for q in g) / len(g),
        )
        for g in out
    ]


def _as_grid(
    points: list[Point], tolerance_px: float
) -> tuple[list[float], list[float]] | None:
    """Row and column lines, if these points are a complete rectangular grid.

    Complete is the test that matters. Rows times columns has to account for
    every anchor: a plan whose units are staggered, rotated, or of two different
    types produces a partial grid, and a partial grid mapped as if it were whole
    puts a unit's openings in its neighbour's frame. Failing here means the
    plate is read the way it was before this stage existed, which is a worse
    result and not a wrong one.
    """
    col_map = cluster_1d((p.x for p in points), tolerance_px * 4)
    row_map = cluster_1d((p.y for p in points), tolerance_px * 4)
    cols = sorted(set(col_map.values()))
    rows = sorted(set(row_map.values()))
    if not cols or not rows:
        return None
    if len(cols) * len(rows) != len(points):
        return None
    # One row of two units is a pair, not a lattice; the repeat has to run in at
    # least one direction far enough to outvote a bad reading.
    if len(cols) < 2 and len(rows) < 2:
        return None
    # Every cell occupied exactly once.
    occupied = {(row_map[p.y], col_map[p.x]) for p in points}
    if len(occupied) != len(points):
        return None
    return rows, cols


def _median_gap(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    gaps = [b - a for a, b in zip(values, values[1:])]
    return float(np.median(gaps))


def _extent(points: list[Point], axis: str) -> float:
    vals = [getattr(p, axis) for p in points]
    return max(vals) - min(vals) if vals else 0.0


# --------------------------------------------------------------------------- #
# Slots: one opening of the typical unit
# --------------------------------------------------------------------------- #
@dataclass
class Observation:
    """One unit's reading of one slot."""

    cell_index: int
    opening_index: int
    local: Point
    width_px: float
    kind: str
    source: str
    tag: str
    outside: int
    tag_confidence: float = 100.0
    by_rule: bool = False
    """True when a layout rule settled this reading from the rooms either side."""

    from_bar: bool = False
    """True when the width was taken by following the drawn symbol end to end."""

    def weight(self, tag_floor: float) -> float:
        if self.by_rule:
            return _WEIGHT_STRONG
        if self.source == "tag":
            return (
                _WEIGHT_STRONG if self.tag_confidence >= tag_floor else _WEIGHT_WEAK_TAG
            )
        return _SOURCE_WEIGHT.get(self.source, 1.0)


@dataclass
class Slot:
    """An opening of the typical unit, as the units collectively describe it."""

    horizontal_host: bool
    """True when the host wall runs across the page. Slots on walls of different
    orientation are never the same slot however close their centres."""

    outside: int = 0
    """How many sides reach outdoors. Part of the slot's identity, not a
    property of it, and this is the line that makes the whole stage work on a
    plan with a corridor down the middle.

    The toilet ventilator sits on the unit's right-hand wall in every unit. In
    the left-hand column that wall is the corridor; in the right-hand column it
    is the east elevation. Same local coordinate, same element, opposite
    relation to outdoors - and if they are one slot, the four units on each side
    outvote nothing and the eligibility test then quietly picks a side. Split on
    the probe and each column votes on its own.
    """

    observations: list[Observation] = field(default_factory=list)

    @property
    def local(self) -> Point:
        return Point(
            x=float(np.median([o.local.x for o in self.observations])),
            y=float(np.median([o.local.y for o in self.observations])),
        )

    @property
    def width_px(self) -> float:
        """The agreed width - from the units that measured the symbol, if any did.

        The median over every reading is the wrong statistic here, and it is
        worth being precise about why, because the fix looks like cherry-picking
        and is not. A door is a gap, and a gap's extent is pinned on both sides
        by the masonry either end of it, so mismeasuring one is as likely to run
        long as short: the error is two-sided and the median is exactly right.

        A window on these sheets is not a gap. It is a bar inked between the
        wall's faces, found by noticing that a stretch of wall was drawn on, and
        that search stops at the first pale row. It can therefore return part of
        the symbol and never more than the symbol - the error is **one-sided**,
        and a median over a mix of whole readings and partial ones lands
        somewhere between the two, which is a width that is on nobody's drawing.

        So where any unit followed the bar end to end, those units set the
        width and the rest are corrected to it. Where none did, there is nothing
        to prefer and the median is used as before.

        And among the bar readings it is the **longest** that is right, not the
        middle one. That follows from the same one-sidedness: a reading that
        stopped early returns part of the symbol, a reading that ran to the end
        returns the symbol, and no reading returns more - so the readings are
        samples of a quantity from below, and the largest is the closest to it.
        A median over them splits the difference between a good reading and a
        bad one. Measured on ``medium.pdf``: the left-hand flats' hall windows
        are read at 26 px in one unit and 69 px in another, the median made
        every one of them 682 mm, and the symbol on the sheet is 67-69 px in all
        eight - 976 mm. The over-read that would make a maximum dangerous is
        already impossible upstream, where a bar reading is refused if it
        exceeds three times the gap it was measured from.
        """
        measured = [o.width_px for o in self.observations if o.from_bar]
        if measured:
            return float(max(measured))
        return float(np.median([o.width_px for o in self.observations]))

    @property
    def kind(self) -> str:
        """What the units call this slot, by weight of numbers."""
        counts = Counter(o.kind for o in self.observations)
        return counts.most_common(1)[0][0] if counts else ""

    @property
    def units(self) -> set[int]:
        return {o.cell_index for o in self.observations}

    def vote(self, tag_floor: float) -> tuple[str, float, bool]:
        """The agreed type, the weight behind it, and whether a legible tag said so.

        The weight is what makes borrowing between the two sides of a plan safe.
        Without it the borrow is symmetric - each side finds the other and each
        adopts the other's answer - and which one wins is then decided by
        whichever happened to be visited first. With it, evidence only ever
        flows downhill.
        """
        score: dict[str, float] = defaultdict(float)
        tagged: dict[str, float] = defaultdict(float)
        for o in self.observations:
            score[o.kind] += o.weight(tag_floor)
            if o.source == "tag" and o.tag_confidence >= tag_floor:
                tagged[o.kind] += 1.0
        winner = max(sorted(score), key=lambda k: score[k])
        return winner, score[winner], tagged.get(winner, 0.0) > 0.0

    def consensus_kind(self, tag_floor: float = 0.0) -> tuple[str, bool]:
        """The agreed type, and whether printed tags decided it.

        Votes are weighted by where each reading came from, so one legible ``V``
        printed on the sheet outweighs two guesses from ink - and eight guesses
        from ink still outweigh one ``V``, which is the case this exists to
        handle.
        """
        score: dict[str, float] = defaultdict(float)
        tagged: dict[str, float] = defaultdict(float)
        for o in self.observations:
            score[o.kind] += o.weight(tag_floor)
            if o.source == "tag" and o.tag_confidence >= tag_floor:
                tagged[o.kind] += 1.0
        winner = max(sorted(score), key=lambda k: score[k])
        return winner, tagged.get(winner, 0.0) > 0.0


def harmonise_opening_widths(sketch: PlanSketch, cfg: PipelineSettings) -> list[str]:
    """Openings of one kind that already agree are one product; make them equal.

    A slot votes only among the units that host *it*, which is right for
    position and type and leaves one thing on the table. The window on the
    left-hand flats' kitchen wall and the window on the right-hand flats' hall
    wall are different slots and can never compare notes - but on this drawing
    they are the same window, ordered from one schedule and drawn with one
    symbol, and each slot independently lands a pixel or two from the others.

    Where the openings of one kind already agree across the whole sheet to
    within a few per cent, the honest reading is that they are one product
    measured many times rather than several products of near-identical size. So
    they are pooled and set to the **commonest** measurement, which with twenty
    readings is a far better estimate than any one slot's four. On
    ``medium.pdf`` the windows come out 976 mm seven times, 991 three times,
    1005 once and 1027 three times, against a symbol that measures 976 mm
    everywhere on the sheet.

    The tolerance is what stops this reaching too far, and the doors on this
    same plate are what it stops it reaching: they run 933 to 1114 mm because a
    front door genuinely is wider than a bedroom door, so they fail it and are
    left alone. This may only tighten an agreement that is already there, never
    manufacture one.

    Runs last, after the types have settled - early on, a window still typed as
    a ventilator drags its family's spread past the tolerance and nothing is
    harmonised at all.
    """
    if not cfg.enable_unit_consensus or not sketch.openings:
        return []

    families: dict[str, list[SketchOpening]] = defaultdict(list)
    for opening in sketch.openings:
        families[opening.kind].append(opening)

    notes: list[str] = []
    for kind, family in sorted(families.items()):
        if len(family) < cfg.consensus_min_units:
            continue
        widths = [o.width_px for o in family]
        typical = float(np.median(widths))
        if typical <= 0:
            continue
        limit = typical * cfg.consensus_one_product_tolerance
        if max(abs(w - typical) for w in widths) > limit:
            continue  # genuinely different sizes; leave them alone

        agreed = float(Counter(round(w, 1) for w in widths).most_common(1)[0][0])
        if abs(agreed - typical) > limit:
            continue
        moved = 0
        for opening in family:
            if abs(opening.width_px - agreed) <= 0.5:
                continue
            opening.notes.append(
                f"every {kind} on this sheet measures within "
                f"{cfg.consensus_one_product_tolerance:.0%} of {agreed:.0f}px, so they are "
                "one product read many times; set to the commonest reading"
            )
            opening.width_px = agreed
            moved += 1
        if moved:
            notes.append(
                f"Set {moved} of {len(family)} {kind}s to the one width the whole "
                f"sheet agrees on - openings of a kind are ordered from one schedule"
            )
    return notes


def _group_into_slots(
    observations: list[Observation], radius_px: float, horizontal_host: bool, outside: int
) -> list[Slot]:
    """Greedy grouping of one wall class's observations by unit-local position.

    Greedy nearest-first rather than k-means: the number of slots is not known
    ahead of time, and the thing being clustered is a handful of points that are
    either on top of each other or a door's width apart. Sorted first so the
    result does not depend on detection order.

    A unit contributes at most one reading to a slot. A second reading from a
    unit already in the slot does not join it and is not discarded either - it
    is offered to the next slot, and starts one of its own if none takes it.
    Discarding it, as this first did, deletes the evidence that the unit has two
    openings there and makes the unit look like it is missing one.
    """
    slots: list[Slot] = []
    for obs in sorted(observations, key=lambda o: (o.local.x, o.local.y, o.cell_index)):
        for slot in slots:
            centre = slot.local
            if math.hypot(obs.local.x - centre.x, obs.local.y - centre.y) > radius_px:
                continue
            if obs.cell_index in slot.units:
                continue
            slot.observations.append(obs)
            break
        else:
            slots.append(
                Slot(
                    horizontal_host=horizontal_host,
                    outside=outside,
                    observations=[obs],
                )
            )
    return slots


# --------------------------------------------------------------------------- #
# One mark read as two
# --------------------------------------------------------------------------- #
def merge_split_openings(
    sketch: PlanSketch, mm_per_px: float | None, cfg: PipelineSettings
) -> list[str]:
    """Rejoin an opening the detector cut in half.

    A window drawn as a poché bar between two wall faces is found by measuring
    how much of a wall section was drawn on, and a bar with a mullion in it - or
    a scan with a pale row through it - reads as two short sections with a
    hairline between. Both halves survive stage 5b's duplicate test, because
    they do not overlap; they are adjacent, which is a different relation and
    the one that matters here. The result is a 1.2 m window modelled as two
    0.5 m windows with a pier between them that is not on the drawing.

    Adjacency is judged against the parts' own size rather than an absolute
    figure, so it scales with the sheet: two sections separated by less than a
    third of their own width were one mark. Two real openings in one wall are
    never that close - there is a pier between them, and a pier is masonry, not
    a hairline.
    """
    if not cfg.enable_unit_consensus or not mm_per_px or not sketch.openings:
        return []

    # Grouped by the *line* the opening sits on, not by the wall object. The two
    # halves of one window are routinely hosted on two different wall segments,
    # because the detector broke the wall at the same place it broke the window
    # - it is one failure, read twice - and a merge keyed on the wall index is
    # then blind to exactly the case it exists for.
    lines: dict[bool, list[float]] = {True: [], False: []}
    axis: dict[int, tuple[float, float]] = {}
    placement: list[tuple[bool, float]] = []
    for index, opening in enumerate(sketch.openings):
        wall = sketch.walls[opening.wall_index]
        horizontal = abs(wall.b.x - wall.a.x) > abs(wall.b.y - wall.a.y)
        centre = opening_centre(opening, wall)
        line = centre.y if horizontal else centre.x
        lines[horizontal].append(line)
        placement.append((horizontal, line))
        axis[index] = (centre.x if horizontal else centre.y, opening.width_px)

    # Clustered rather than bucketed. Rounding a coordinate to a divisor puts
    # two segments of one wall in different buckets whenever the divisor differs
    # between them - which it does, because it was the measured thickness, and
    # the two halves of a broken wall measure differently. Single-linkage on the
    # coordinate itself has no divisor to disagree about.
    span = float(np.median([w.thickness_px for w in sketch.walls])) if sketch.walls else 6.0
    tolerance = max(span, 4.0)
    maps = {
        horizontal: cluster_1d(values, tolerance) for horizontal, values in lines.items()
    }
    groups: dict[tuple[bool, float], list[int]] = defaultdict(list)
    for index, (horizontal, line) in enumerate(placement):
        groups[(horizontal, maps[horizontal][line])].append(index)

    # A fragment is, by definition, less than the whole. So the parts have to be
    # narrower than an opening on this sheet normally is - which the sheet
    # itself says, in the widths already measured. Without this the rule eats
    # its own tail: the conventional widths that stage 5 inserts from tags leave
    # the bedroom door and the toilet door 200 mm apart, close enough to look
    # adjacent, and merging those produces a 2.2 m doorway that is not on the
    # drawing and is wider than anything that is.
    typical = float(np.median([o.width_px for o in sketch.openings]))

    drop: set[int] = set()
    merged = 0
    for indices in sorted(groups.values()):
        ordered = sorted(indices, key=lambda i: axis[i][0])
        for first, second in zip(ordered, ordered[1:]):
            if first in drop or second in drop:
                continue
            a = sketch.openings[first]
            b = sketch.openings[second]
            if a.kind != b.kind:
                continue
            # Two printed tags mean two openings, whatever the geometry says.
            if a.tag and b.tag and a.tag != b.tag:
                continue
            a_pos, a_width = axis[first]
            b_pos, b_width = axis[second]
            gap = (b_pos - b_width / 2.0) - (a_pos + a_width / 2.0)
            mean_width = (a_width + b_width) / 2.0
            if gap < 0:
                # They overlap. Two openings cannot occupy the same masonry, so
                # this is one opening found twice, and its size is not evidence
                # about anything - the width guards below are for *adjacent*
                # pieces, where the question is whether they are two things.
                pass
            else:
                # A margin above the median, not the median itself. The median
                # is drawn from the same population being tested, so on a plate
                # where most openings are halves it sits at half width and the
                # test excludes every one of them - the guard is strictest
                # exactly where the rule is most needed.
                if a_width >= typical * 1.05 or b_width >= typical * 1.05:
                    continue
                if gap > mean_width * cfg.consensus_merge_gap_fraction:
                    continue
                # The cap on the result is in millimetres, not in multiples of
                # the median. Both guards above are relative to the population
                # being tested and both therefore soften when most of the
                # population is broken; something has to be absolute, and the
                # width of an opening a building can actually have is the only
                # thing here that is.
                union_px = (b_pos + b_width / 2.0) - (a_pos - a_width / 2.0)
                if union_px * mm_per_px > cfg.consensus_merge_max_width_mm:
                    continue

            # The union, expressed on whichever wall is going to carry it. The
            # survivor is the one that already reaches furthest into the union,
            # so the least extension is needed.
            union_start = min(a_pos - a_width / 2.0, b_pos - b_width / 2.0)
            union_end = max(a_pos + a_width / 2.0, b_pos + b_width / 2.0)
            keeper, other = (first, second) if a_width >= b_width else (second, first)
            kept = sketch.openings[keeper]
            wall = sketch.walls[kept.wall_index]
            centre_axis = (union_start + union_end) / 2.0
            width = union_end - union_start
            along = _along_for(wall, centre_axis)
            kept.centre_along_px = _extend_to_cover(wall, along, width / 2.0)
            kept.width_px = width
            kept.tag = kept.tag or sketch.openings[other].tag
            kept.confidence = max(a.confidence, b.confidence)
            kept.notes.append(
                "rejoined with the section beside it - one opening drawn with a "
                "break in it, not two openings with a pier between them"
            )
            axis[keeper] = (centre_axis, width)
            drop.add(other)
            merged += 1

    if not merged:
        return []
    sketch.openings = [o for i, o in enumerate(sketch.openings) if i not in drop]
    return [f"Rejoined {merged} opening(s) that were found as two adjacent halves"]


def remeasure_bar_openings(
    sketch: PlanSketch, cfg: PipelineSettings
) -> list[str]:
    """Measure a window by following the bar the drawing draws it as.

    On a double-line sheet a window is not a hole. The wall runs unbroken past
    it and the symbol is a solid bar inked between the wall's two faces, so the
    opening is found by noticing that a stretch of wall was *drawn on* rather
    than by noticing a gap. That detection succeeds where the bar is darkest and
    stops at the first pale row - a mullion, a scanner artefact, the edge of a
    JPEG block - so what comes back is a piece of the bar rather than the bar:
    on ``medium.pdf`` the hall windows measure 380 mm against a drawn 980, and
    380 mm is then under the width at which an opening stops being a window and
    becomes a ventilator. The type follows the measurement over the cliff.

    Rejoining the halves fixes it only where two halves were found. Where the
    detector kept one, there is nothing to rejoin, and the answer is to go back
    to the pixels and ask how far the bar actually runs - which is cheap, since
    by now we know exactly where to look and which way to walk.

    Only openings that *are* a bar are touched: the test is that the drawing has
    inked the wall solidly at the opening's own centre, which is true of a
    poché window symbol and false of every gap.
    """
    ink = sketch.ink_mask
    if ink is None or not cfg.enable_unit_consensus:
        return []

    height, width = ink.shape[:2]

    def density(point: Point, normal: Point, half: float) -> float:
        """Fraction of the wall's own thickness that is inked, here."""
        hits = 0
        total = 0
        for offset in np.linspace(-half, half, 9):
            probe = point + normal * float(offset)
            xi = int(round(probe.x))
            yi = int(round(probe.y))
            if not (0 <= yi < height and 0 <= xi < width):
                continue
            total += 1
            hits += int(ink[yi, xi] > 0)
        return hits / total if total else 0.0

    grown = 0
    # A bar is drawn solid but does not scan solid: a pale row where the printer
    # ran dry, or a JPEG block edge, breaks it for a pixel or two. Stopping at
    # the first one measures the distance to the first artefact rather than the
    # length of the bar, so the walk steps over a short break and stops only at
    # a sustained one.
    tolerance_px = 3
    for opening in sketch.openings:
        wall = sketch.walls[opening.wall_index]
        centre = opening_centre(opening, wall)
        direction = wall.direction
        normal = direction.perp()
        # Judged against the opening's own centre rather than against an
        # absolute figure. The wall's two drawn faces are ink whatever lies
        # between them, so "how much of this cross-section is inked" has no
        # fixed meaning - it depends on the thickness, on how well the
        # centreline was fitted, and on how heavily the sheet was printed. What
        # does have meaning is how that number changes as you walk: it is high
        # over the symbol and drops off the end of it. So the middle of the
        # symbol sets the reference, and the walk stops where the ink falls well
        # below what the symbol itself reads.
        half = max(wall.thickness_px * 0.45, 2.0)
        reference = density(centre, normal, half)
        if reference < 0.7:
            continue
        floor = reference * 0.75

        limit = opening.width_px * 3.0 + 8.0
        reach: list[float] = []
        for sign in (1.0, -1.0):
            step = 0.0
            last_solid = 0.0
            broken = 0
            while step < limit:
                step += 1.0
                if density(centre + direction * (sign * step), normal, half) >= floor:
                    last_solid = step
                    broken = 0
                    continue
                broken += 1
                if broken > tolerance_px:
                    break
            reach.append(last_solid)
        measured = reach[0] + reach[1] + 1.0
        if measured <= opening.width_px * 1.15 or measured >= limit:
            continue

        shift = (reach[0] - reach[1]) / 2.0
        opening.centre_along_px += shift
        opening.width_px = measured
        opening.evidence["bar_measured_px"] = round(measured, 1)
        opening.notes.append(
            f"the wall is inked solidly for {measured:.0f} px here and the "
            "detector had measured only part of it; width taken from the bar"
        )
        grown += 1

    return (
        [f"Re-measured {grown} window symbol(s) by following the bar the drawing draws"]
        if grown
        else []
    )


def _along_for(wall: SketchWall, position: float) -> float:
    """Where a point at ``position`` on the wall's own axis falls along it.

    Signed, and deliberately unclamped: a negative result means the point is off
    the wall's start, which is what :func:`_extend_to_cover` is given to fix.
    """
    horizontal = abs(wall.b.x - wall.a.x) > abs(wall.b.y - wall.a.y)
    start = wall.a.x if horizontal else wall.a.y
    end = wall.b.x if horizontal else wall.b.y
    return position - start if end >= start else start - position


# --------------------------------------------------------------------------- #
# Eligibility
# --------------------------------------------------------------------------- #
@dataclass
class Host:
    """Where a slot lands in one particular unit."""

    wall_index: int
    along_px: float
    overshoot_px: float = 0.0
    """How far past the wall's end the slot sits.

    Non-zero means the wall stops short of where the opening has to go. That is
    not a missing wall - it is the same wall with the piece beside the opening
    never detected, which happens exactly where the opening was never detected
    either, because both are read from the same ink. Extending the wall to cover
    it is how ``bridge_openings`` treats the case it does catch, applied to the
    case it does not.
    """


def _host_for(
    cell: UnitCell,
    slot: Slot,
    walls: list[SketchWall],
    tolerance_px: float,
    reach_px: float = 0.0,
) -> Host | None:
    """This unit's counterpart of the slot's host wall, and where along it.

    ``None`` when the unit has no wall on that line at all - which is the whole
    eligibility test. A unit with no wall on the line is not a unit that lost
    the opening; it is a unit that was never going to have one, and counting it
    as a missing vote is what would delete the left-hand column's kitchen window
    on the strength of the right-hand column not having one.

    ``reach_px`` allows a wall that stops short of the slot to claim it anyway,
    reporting the shortfall. Zero when the question being asked is "could this
    unit have one" - eligibility must not invent walls - and a fraction of the
    opening's width when the question is "where do I put it".
    """
    target = cell.to_page(slot.local)
    best: tuple[float, Host] | None = None
    for index, wall in enumerate(walls):
        dx = abs(wall.b.x - wall.a.x)
        dy = abs(wall.b.y - wall.a.y)
        if slot.horizontal_host != (dx > dy):
            continue
        along = wall.b - wall.a
        length = wall.length_px
        if length < 1e-6:
            continue
        delta = target - wall.a
        raw = (delta.x * along.x + delta.y * along.y) / (length ** 2)
        clamped = float(np.clip(raw, 0.0, 1.0))
        foot = wall.a + along * clamped
        # Perpendicular distance to the wall's *line*, and separately how far
        # past its end the target sits. Keeping them apart is what lets the
        # reach be spent only on running along a wall, never on drifting off it.
        overshoot = abs(raw - clamped) * length
        if overshoot > reach_px:
            continue
        perpendicular = math.hypot(target.x - foot.x, target.y - foot.y)
        perpendicular = max(perpendicular - overshoot, 0.0)
        if perpendicular > tolerance_px:
            continue
        rank = perpendicular + overshoot
        candidate = Host(
            wall_index=index,
            along_px=raw * length,
            overshoot_px=overshoot,
        )
        if best is None or rank < best[0]:
            best = (rank, candidate)
    return None if best is None else best[1]


def _extend_to_cover(wall: SketchWall, along_px: float, half_width_px: float) -> float:
    """Lengthen a wall so an opening at ``along_px`` fits inside it.

    Mutates the wall, which is the point: the model has to contain a wall for
    the opening to be a hole in, and a hole that runs off the end of its wall is
    not a hole. The jamb allowance keeps the opening off the very end, because
    an opening flush with a wall's end is a corner, not a doorway.

    What is tested is the opening's **extent**, not its centre. Testing the
    centre was the first version and it is not the same question: a 1 m window
    whose centre sits 20 mm inside a 780 mm scrap of wall passes that test and
    still overhangs both ends by 100 mm. Downstream that is not a near miss -
    the writer builds a wall as the piers left over between its openings, so an
    opening wider than its host leaves no pier at all, and the segment vanishes
    from the model along with the window in it. That is what removed the
    top-left bedroom window on ``medium.pdf``: it was found, typed, measured,
    and then hosted on a fragment too short to hold it.
    """
    jamb = max(half_width_px * 0.25, 2.0)
    direction = wall.direction
    grew = False

    before = half_width_px + jamb - along_px
    if before > 0:
        wall.a = wall.a - direction * before
        along_px += before
        grew = True

    after = along_px + half_width_px + jamb - wall.length_px
    if after > 0:
        wall.b = wall.b + direction * after
        grew = True

    if grew:
        wall.notes.append("extended to carry an opening it was too short to hold")
    return along_px


def _outside_sides(
    wall: SketchWall, centre: Point, outside_mask: np.ndarray | None
) -> int:
    if outside_mask is None:
        return 0
    normal = wall.direction.perp()
    return sum(
        probe_outward(outside_mask, centre, normal, sign, _probe_span(wall)) is not None
        for sign in (1, -1)
    )


def _resolve_tag_disputes(
    sketch: PlanSketch, slots: list[Slot], radius_px: float
) -> list[str]:
    """One printed code, one slot. Where it claims two, the weaker claim goes.

    On ``medium.pdf`` the wall between the front rooms and the hall carries
    three labels - ``O`` for the kitchen passage, ``D`` for the bedroom door,
    ``D1`` for the toilet - and Tesseract, given three isolated capitals about
    twenty pixels tall, returns ``D`` for the first of them about as often as it
    returns ``O``. The result is not a wrong type here and there. It is tag
    *authority* granted to a misreading, which then overrules the one rule that
    would have got it right: the kitchen passage stays a door precisely because
    the sheet was believed.

    Reading the sheet as a repeat makes the contradiction visible without having
    to decide who is right. One position of one unit carries one printed code,
    and eight copies of that position are eight readings of the same ink. Where
    those readings do not agree, the ink is not legible - whichever reading is
    correct - and an illegible label is not authority. So the tag is withdrawn
    from that position in every unit, and the opening falls back to being typed
    by what it connects, which is what the layout rules do from the room names
    and what they were always better placed to do.

    Note what this deliberately does *not* do. It does not compare one position
    with another: ``W`` appearing at both the kitchen window and the hall window
    is not a dispute, because these drawings label every window ``W`` and both
    readings agree with themselves. And it never changes a type - only whether
    the drawing is taken to have named one.
    """
    notes: list[str] = []
    demoted = 0
    disputed: set[str] = set()
    for slot in slots:
        codes = {o.tag for o in slot.observations if o.source == "tag" and o.tag}
        if len(codes) < 2:
            continue
        for obs in slot.observations:
            if obs.source != "tag" or not obs.tag:
                continue
            opening = sketch.openings[obs.opening_index]
            opening.notes.append(
                "the units disagree about the code printed at this position "
                f"({', '.join(sorted(codes))}); the lettering is not legible, so "
                "this opening is typed by what it connects instead"
            )
            opening.tag = ""
            opening.source = "ink"
            obs.tag = ""
            obs.source = "ink"
            demoted += 1
        disputed.update(codes)

    if demoted:
        notes.append(
            f"Withdrew tag authority from {demoted} opening(s): the repeated "
            f"units read the same lettering as {', '.join(sorted(disputed))}, "
            "so it cannot be relied on wherever it says"
        )
    return notes


# --------------------------------------------------------------------------- #
# The stage
# --------------------------------------------------------------------------- #
def apply_unit_consensus(
    sketch: PlanSketch,
    outside_mask: np.ndarray | None,
    mm_per_px: float | None,
    cfg: PipelineSettings,
) -> list[str]:
    """Let the repeated units correct each other's openings. Mutates in place."""
    if not cfg.enable_unit_consensus or not mm_per_px or not sketch.walls:
        return []
    lattice = find_lattice(sketch, cfg)
    if lattice is None or lattice.size < cfg.consensus_min_units:
        return []

    # Measurement before voting: the median of eight readings is only as good as
    # the readings, and a bias every unit shares is a bias the median keeps.
    notes = remeasure_bar_openings(sketch, cfg)
    notes.extend(merge_split_openings(sketch, mm_per_px, cfg))
    notes.append(
        f"Read the plate as {lattice.size} copies of one unit "
        f"({len(set(c.row for c in lattice.cells))} rows x "
        f"{len(set(c.col for c in lattice.cells))} columns, found from the "
        f"{lattice.anchor_key} printed in each) - the copies now vote"
    )

    radius_px = cfg.consensus_slot_radius_mm / mm_per_px
    # A wall line the unit shares with its neighbour must not be claimed by
    # both, so the search across to a host wall is far tighter than the search
    # along it: half a wall thickness plus a few pixels of jitter.
    host_tolerance_px = max(radius_px * 0.25, 8.0)

    observations: dict[tuple[bool, int], list[Observation]] = defaultdict(list)
    for index, opening in enumerate(sketch.openings):
        wall = sketch.walls[opening.wall_index]
        centre = opening_centre(opening, wall)
        cell_index = _nearest_cell(lattice, centre)
        if cell_index is None:
            continue
        cell = lattice.cells[cell_index]
        horizontal = abs(wall.b.x - wall.a.x) > abs(wall.b.y - wall.a.y)
        outside = _outside_sides(wall, centre, outside_mask)
        observations[(horizontal, outside)].append(
            Observation(
                cell_index=cell_index,
                opening_index=index,
                local=cell.to_local(centre),
                width_px=opening.width_px,
                kind=opening.kind,
                source=opening.source,
                tag=opening.tag,
                outside=outside,
                tag_confidence=float(
                    opening.evidence.get("tag_ocr_confidence", 100.0)
                ),
                by_rule=bool(opening.evidence.get("layout_rule")),
                from_bar=bool(opening.evidence.get("bar_measured_px")),
            )
        )

    slots: list[Slot] = []
    for (horizontal, outside), group in sorted(observations.items()):
        slots.extend(_group_into_slots(group, radius_px, horizontal, outside))

    notes.extend(_resolve_tag_disputes(sketch, slots, radius_px))

    inserted = 0
    retyped = 0
    resized = 0
    dropped: set[int] = set()
    tag_overruled: list[str] = []

    for slot in slots:
        eligible: dict[int, Host] = {}
        for cell_index, cell in enumerate(lattice.cells):
            # The reach here is what separates "this unit has no wall there"
            # from "this unit's wall stops just short". The first is a unit that
            # was never going to have the opening and must not be counted as
            # missing it; the second is the detector losing the masonry beside a
            # gap it also lost, which is the commonest way a unit ends up
            # apparently featureless. One opening's width tells them apart: a
            # wall broken by a failed detection resumes within a doorway of the
            # break, and a wall that is not there does not resume at all.
            #
            # It is safe to be generous because wall presence is not what
            # excludes the cases that must be excluded. The right-hand units do
            # have a wall where the left-hand units' kitchen window goes, and
            # every row has one where the top row's bedroom window goes; both
            # are ruled out by the probe below, on the ground that the wall is
            # internal, and neither depends on this test at all.
            host = _host_for(
                cell, slot, sketch.walls, host_tolerance_px, reach_px=slot.width_px
            )
            if host is None:
                continue
            wall = sketch.walls[host.wall_index]
            if _outside_sides(wall, cell.to_page(slot.local), outside_mask) != slot.outside:
                continue
            eligible[cell_index] = host

        # A slot no unit can host is a slot on a wall that is not part of the
        # repeat - a corridor, a lobby, a stair enclosure. Left alone.
        if not eligible:
            continue
        seen = slot.units & set(eligible)

        if len(seen) / len(eligible) < cfg.consensus_min_support:
            if (
                cfg.consensus_drop_singletons
                and len(seen) == 1
                and len(eligible) >= cfg.consensus_min_units
                and all(o.source != "tag" for o in slot.observations)
            ):
                dropped.update(o.opening_index for o in slot.observations)
            continue

        kind, from_tags = slot.consensus_kind(cfg.tag_authority_min_confidence)
        target_local = slot.local
        target_width = slot.width_px

        for cell_index in sorted(eligible):
            cell = lattice.cells[cell_index]
            # Re-found with a reach this time: a unit that lost the opening
            # commonly lost the scrap of wall beside it too, and the wall is
            # extended to carry what its siblings all have.
            host = _host_for(
                cell, slot, sketch.walls, host_tolerance_px, reach_px=target_width
            )
            if host is None:
                continue
            wall = sketch.walls[host.wall_index]
            along_px = host.along_px
            if host.overshoot_px > 0:
                along_px = _extend_to_cover(wall, along_px, target_width / 2.0)

            existing = next(
                (o for o in slot.observations if o.cell_index == cell_index), None
            )
            if existing is None:
                sketch.openings.append(
                    SketchOpening(
                        wall_index=host.wall_index,
                        kind=kind,  # type: ignore[arg-type]
                        centre_along_px=along_px,
                        width_px=target_width,
                        confidence=cfg.consensus_inserted_confidence,
                        evidence={"unit_consensus": float(len(seen))},
                        notes=[
                            f"nothing measurable here, but {len(seen)} of "
                            f"{len(eligible)} identical units have a {kind} at "
                            "this position - asserted from them, check it"
                        ],
                        source="outside_rule",
                    )
                )
                inserted += 1
                continue

            opening = sketch.openings[existing.opening_index]
            if opening.kind != kind:
                if existing.source == "tag" and from_tags:
                    tag_overruled.append(existing.tag or opening.kind)
                opening.notes.append(
                    f"read here as {opening.kind}; {len(seen)} identical units "
                    f"read {kind} at the same position - taking theirs"
                )
                opening.kind = kind  # type: ignore[assignment]
                opening.evidence["unit_consensus"] = float(len(seen))
                opening.confidence = max(
                    opening.confidence, cfg.consensus_inserted_confidence
                )
                retyped += 1

            # Position and width come from the siblings whatever the type did,
            # because a reveal measured off a 40-pixel mark is the least
            # reliable number in the model, and the median of eight of them is
            # the most reliable one available.
            drift = abs(opening.width_px - target_width) / max(target_width, 1e-6)
            moved = math.hypot(
                existing.local.x - target_local.x, existing.local.y - target_local.y
            )
            if drift > 0.08 or moved > 2.0:
                opening.width_px = target_width
                opening.centre_along_px = along_px
                opening.notes.append(
                    "width and position taken from the median of "
                    f"{len(seen)} identical units"
                )
                resized += 1

    if dropped:
        sketch.openings = [
            o for i, o in enumerate(sketch.openings) if i not in dropped
        ]

    if inserted:
        notes.append(
            f"Asserted {inserted} opening(s) the detector missed in one unit but "
            "found in its identical siblings"
        )
    if retyped:
        notes.append(f"Retyped {retyped} opening(s) to match the other units")
    if tag_overruled:
        notes.append(
            f"Overruled {len(tag_overruled)} printed tag(s) "
            f"({', '.join(sorted(set(tag_overruled)))}) that the same tag on "
            "every other unit contradicts - a lone disagreeing tag is a misread"
        )
    if resized:
        notes.append(
            f"Snapped {resized} opening(s) to the width and position the units agree on"
        )
    if dropped:
        notes.append(
            f"Dropped {len(dropped)} untagged opening(s) found in one unit alone"
        )
    return notes


def _nearest_cell(lattice: Lattice, p: Point) -> int | None:
    """Which unit this point belongs to.

    Distance to the cell's *area*, not to its origin: an opening in the far
    corner of one unit is nearer the next unit's origin than its own, and keying
    on origins alone puts every opening on a unit boundary in the wrong frame.
    """
    best: tuple[float, int] | None = None
    for index, cell in enumerate(lattice.cells):
        dx = max(cell.origin.x - p.x, 0.0, p.x - (cell.origin.x + lattice.width_px))
        dy = max(cell.origin.y - p.y, 0.0, p.y - (cell.origin.y + lattice.depth_px))
        distance = math.hypot(dx, dy)
        if best is None or distance < best[0]:
            best = (distance, index)
    if best is None:
        return None
    # Outside every cell by more than the jitter in the cell frames themselves,
    # this is corridor or lobby - not a unit that lost something. The margin is
    # small on purpose: an opening in a unit's own boundary wall is *on* the
    # box, at distance zero, so nothing legitimate needs slack here, and slack
    # is what files a front door in the flat across the landing.
    if best[0] > min(lattice.width_px, lattice.depth_px) * 0.08:
        return None
    return best[1]


# --------------------------------------------------------------------------- #
# After the rules: one type per slot
# --------------------------------------------------------------------------- #
def harmonise_opening_kinds(
    sketch: PlanSketch,
    outside_mask: np.ndarray | None,
    mm_per_px: float | None,
    cfg: PipelineSettings,
) -> list[str]:
    """Make the same opening the same type in every copy of the unit.

    Runs after the layout rules rather than instead of them, and the division of
    labour is the point. The rules know *why* an opening is what it is - it
    faces outdoors, it serves a toilet, it joins the kitchen to the hall - and
    they reach that answer from the room names, which are read reliably. What
    they cannot do is notice that they reached a different answer in unit 3 than
    in unit 4, because nothing tells them the two are the same room. This does
    only that: it takes the answer the rules gave most often and gives it to the
    rest.

    Votes are pooled strictly within a slot, and a slot is per side of the plan.
    An earlier version let the two sides lend each other a type - the ``V`` over
    the toilet is legible against the east elevation and not against the
    corridor, and it is the same ventilator - and it was wrong, for a reason
    worth recording. The unit's right-hand wall carries the ventilator in all
    eight units, but in the left-hand column it also carries the front door
    while in the right-hand column it carries the hall window, and those two sit
    within a few pixels of each other in unit coordinates. Lending across the
    sides made the front doors windows. Sameness of position in the cell is not
    sameness of element once the two copies face different things, which is the
    same reason the sides are voted separately in the first place.
    """
    if not cfg.enable_unit_consensus or not mm_per_px or not sketch.walls:
        return []
    lattice = find_lattice(sketch, cfg)
    if lattice is None or lattice.size < cfg.consensus_min_units:
        return []

    radius_px = cfg.consensus_slot_radius_mm / mm_per_px
    observations: dict[tuple[bool, int], list[Observation]] = defaultdict(list)
    for index, opening in enumerate(sketch.openings):
        wall = sketch.walls[opening.wall_index]
        centre = opening_centre(opening, wall)
        cell_index = _nearest_cell(lattice, centre)
        if cell_index is None:
            continue
        cell = lattice.cells[cell_index]
        horizontal = abs(wall.b.x - wall.a.x) > abs(wall.b.y - wall.a.y)
        outside = _outside_sides(wall, centre, outside_mask)
        observations[(horizontal, outside)].append(
            Observation(
                cell_index=cell_index,
                opening_index=index,
                local=cell.to_local(centre),
                width_px=opening.width_px,
                kind=opening.kind,
                source=opening.source,
                tag=opening.tag,
                outside=outside,
                tag_confidence=float(
                    opening.evidence.get("tag_ocr_confidence", 100.0)
                ),
                by_rule=bool(opening.evidence.get("layout_rule")),
                from_bar=bool(opening.evidence.get("bar_measured_px")),
            )
        )

    slots: list[Slot] = []
    for (horizontal, outside), group in sorted(observations.items()):
        slots.extend(_group_into_slots(group, radius_px, horizontal, outside))

    floor = cfg.tag_authority_min_confidence
    changed = 0
    for slot in slots:
        if len(slot.observations) < 2:
            continue
        kind, _, _ = slot.vote(floor)
        for obs in slot.observations:
            opening = sketch.openings[obs.opening_index]
            if opening.kind == kind:
                continue
            opening.notes.append(
                f"read here as {opening.kind}; the same opening in the other "
                f"units is a {kind}"
            )
            opening.kind = kind  # type: ignore[assignment]
            opening.evidence["unit_consensus"] = float(len(slot.observations))
            opening.confidence = max(
                opening.confidence, cfg.consensus_inserted_confidence
            )
            changed += 1

    notes: list[str] = []
    if changed:
        notes.append(f"Made {changed} opening(s) agree with their copies in the other units")
    return notes


# --------------------------------------------------------------------------- #
# Rooms
# --------------------------------------------------------------------------- #
@dataclass
class RoomSlot:
    """One room of the typical unit, as the units that cut cleanly describe it."""

    key: str
    members: list[tuple[int, int, SketchRoom]] = field(default_factory=list)
    """``(cell_index, room_index, room)``, at most one per cell."""

    local: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Consensus bounding box in unit-local pixels."""

    @property
    def cells(self) -> set[int]:
        return {cell for cell, _, _ in self.members}


def reconcile_unit_rooms(
    sketch: PlanSketch,
    mm_per_px: float | None,
    cfg: PipelineSettings,
) -> list[str]:
    """Repair rooms that leaked, from the same rooms in the other units.

    The flood fill's failure mode on a repeated plate is a leak: one missing
    pixel in one wall and three rooms in one unit come back as a single region
    of three times the area, while the other seven units cut cleanly. On
    ``medium.pdf`` that is exactly what happens to unit 3 - its kitchen, bedroom
    and hall arrive as one 28 m2 space named "Bedroom 6" - and it is a condition
    that can be *detected* here and nowhere else, because here there are seven
    correct answers to compare against.

    The comparison has to be made carefully, though, and the obvious way does
    not work. A leaked region's centre is not the leaked room's centre - it has
    moved into the rooms it swallowed - so a slot keyed on where the region sits
    files it under the wrong room or under none. What is stable is the *type*:
    each of these units has one kitchen, one bedroom, one hall and one toilet,
    so the room's name is its slot, and position is used only to check that
    reading rather than to produce it.

    Two things then follow, and only the second needs the geometry:

    * a region whose area is far outside what the other units record for its
      type has leaked, and is replaced by the rectangle they agree on;
    * a unit missing a room the others all have is missing it *because* of that
      leak, and gets it back at the same place.

    Printed dimensions win where the units agree on them, per the drawing's own
    numbers. Where one room's dimension string disagrees with the string read on
    the same room in the other units, it is a misread and is discarded rather
    than modelled - on this sheet the kitchen's ``6'6"X10'`` is read once as the
    *bedroom's*, and a bedroom built to a kitchen's dimensions is an error that
    validates as a 42% area miss with no explanation attached.
    """
    if not cfg.enable_unit_consensus or not mm_per_px or not sketch.rooms:
        return []
    lattice = find_lattice(sketch, cfg)
    if lattice is None or lattice.size < cfg.consensus_min_units:
        return []

    placed: list[tuple[int, int, SketchRoom, str]] = []
    for index, room in enumerate(sketch.rooms):
        key = _room_key(room)
        if not key:
            continue
        x0, y0, x1, y1 = room.bbox()
        centre = Point(x=(x0 + x1) / 2.0, y=(y0 + y1) / 2.0)
        cell_index = _nearest_cell(lattice, centre)
        if cell_index is None:
            continue
        placed.append((cell_index, index, room, key))

    slots: dict[str, RoomSlot] = {}
    for cell_index, index, room, key in placed:
        slot = slots.setdefault(key, RoomSlot(key=key))
        # One room of each type per unit. A second is the leak's own remains or
        # a region the flood cut twice; the larger is the one to keep looking
        # at, since a leak is what this is here to find.
        existing = next((m for m in slot.members if m[0] == cell_index), None)
        if existing is None:
            slot.members.append((cell_index, index, room))
        elif room.area_px2 > existing[2].area_px2:
            slot.members[slot.members.index(existing)] = (cell_index, index, room)

    # Two passes. Every slot's rectangle has to be known before any room is
    # rebuilt, because a rebuilt room collects the words inside it and on this
    # plan the toilet is carved out of the hall - so the hall's rectangle
    # contains the word TOILET, and a hall rebuilt in one pass comes back named
    # after the cubicle in the corner of it.
    templates: dict[str, tuple[tuple[float, float, float, float], float, float, str]] = {}
    for key in sorted(slots):
        slot = slots[key]
        if len(slot.members) < cfg.consensus_min_units:
            continue
        typical_area = float(np.median([room.area_px2 for _, _, room in slot.members]))
        # The template is built only from the units that cut cleanly, so a leak
        # cannot contribute its own bloated rectangle to the shape it is about
        # to be measured against.
        clean = [
            (cell, index, room)
            for cell, index, room in slot.members
            if abs(room.area_px2 - typical_area) / max(typical_area, 1.0)
            <= cfg.consensus_room_area_tolerance
        ]
        if len(clean) < cfg.consensus_min_units:
            continue
        boxes = []
        for cell, _, room in clean:
            x0, y0, x1, y1 = room.bbox()
            origin = lattice.cells[cell].origin
            boxes.append((x0 - origin.x, y0 - origin.y, x1 - origin.x, y1 - origin.y))
        local = tuple(float(np.median([b[i] for b in boxes])) for i in range(4))
        printed = _printed_size_px(clean, mm_per_px)
        target_w = printed[0] if printed else local[2] - local[0]
        target_h = printed[1] if printed else local[3] - local[1]
        if target_w <= 0 or target_h <= 0:
            continue
        templates[key] = (
            local,  # type: ignore[arg-type]
            target_w,
            target_h,
            "printed dimensions" if printed else "the size they agree on",
        )

    def carve(
        key: str, x: float, y: float, w: float, h: float
    ) -> list[tuple[float, float, float, float]]:
        """Rectangles of *other* rooms that sit inside this one.

        Mostly inside, not strictly inside. The toilet is carved out of the
        hall's corner and the two share two of their four edges, so with
        rectangles taken from different sources - the hall's from a printed
        dimension, the toilet's from the median of eight measurements - the
        shared edges land a pixel apart and strict containment fails by that
        pixel. Sixty per cent of the smaller room is not a near-miss.
        """
        out = []
        for other, (other_local, ow, oh, _) in templates.items():
            if other == key or ow <= 0 or oh <= 0:
                continue
            ox = x + other_local[0] - templates[key][0][0]
            oy = y + other_local[1] - templates[key][0][1]
            overlap = (
                max(0.0, min(ox + ow, x + w) - max(ox, x))
                * max(0.0, min(oy + oh, y + h) - max(oy, y))
            )
            if overlap >= 0.6 * ow * oh:
                out.append((ox, oy, ox + ow, oy + oh))
        return out

    notes: list[str] = []
    rebuilt = 0
    inserted = 0
    dimensions_dropped = 0

    for key in sorted(templates):
        slot = slots[key]
        local, target_w, target_h, source = templates[key]

        for cell, _, room in slot.members:
            origin = lattice.cells[cell].origin
            x0, y0, _, _ = room.bbox()
            error = abs(room.area_px2 - target_w * target_h) / (target_w * target_h)
            if error > cfg.consensus_room_area_tolerance:
                x, y = origin.x + local[0], origin.y + local[1]
                _set_rectangle(room, x, y, target_w, target_h, sketch,
                               carve(key, x, y, target_w, target_h))
                room.notes.append(
                    f"area disagreed with the same room in the other units by "
                    f"{error * 100:.0f}%; the flood fill leaked here, and the "
                    f"room has been rebuilt to {source}"
                )
                rebuilt += 1
            elif source == "printed dimensions":
                _set_rectangle(room, x0, y0, target_w, target_h)

            if room.dimension is not None:
                drawn = room.dimension.width_mm * room.dimension.height_mm
                agreed = target_w * target_h * (mm_per_px ** 2)
                if abs(drawn - agreed) / max(agreed, 1.0) > cfg.consensus_room_area_tolerance:
                    room.notes.append(
                        f"the dimension string read here ({room.dimension.raw}) is "
                        "not the one read on this room in the other units; "
                        "discarded as a misread rather than modelled"
                    )
                    room.dimension = None
                    dimensions_dropped += 1

    # Restoring runs only once every leak has been rebuilt, and that ordering is
    # what makes the occupancy test below mean anything. A leaked region is
    # exactly the thing that sits on top of the rooms it swallowed, so asked
    # before the rebuild it says "occupied" about every room this is here to
    # restore; asked after, the leak has been pulled back to its own rectangle
    # and the space it was covering is free again.
    occupied = 0
    schedule = set(templates)
    for key in sorted(templates):
        slot = slots[key]
        local, target_w, target_h = templates[key][:3]
        for cell in sorted(set(range(lattice.size)) - slot.cells):
            origin = lattice.cells[cell].origin
            x, y = origin.x + local[0], origin.y + local[1]
            if _already_occupied(sketch, key, schedule, x, y, target_w, target_h):
                occupied += 1
                continue
            room = SketchRoom(polygon=[], area_px2=0.0)
            _set_rectangle(room, x, y, target_w, target_h, sketch,
                           carve(key, x, y, target_w, target_h))
            room.notes.append(
                f"no {key} was cut in this unit, but the other {len(slot.members)} "
                "all have one here - it was lost to a flood fill that leaked "
                "through a wall, and is asserted from them"
            )
            sketch.rooms.append(room)
            inserted += 1

    if occupied:
        notes.append(
            f"Declined to assert {occupied} room(s) the repeated unit would put in "
            "space another room already occupies - a lattice cell that is not a copy "
            "of the unit, not a copy with a missing room"
        )
    if rebuilt:
        notes.append(
            f"Rebuilt {rebuilt} room(s) whose flood fill leaked, from the "
            "identical rooms in the other units"
        )
    if inserted:
        notes.append(
            f"Restored {inserted} room(s) swallowed by a leak in their own unit"
        )
    if dimensions_dropped:
        notes.append(
            f"Discarded {dimensions_dropped} printed dimension(s) that the same "
            "room in the other units contradicts"
        )
    return notes


#: How much of a restored room's footprint another room may already cover before
#: the restoration is refused. Well above what nesting produces - a toilet carved
#: out of a hall's corner is a third of it at most - and well below what a
#: different room in the same place produces, which is nearly all of it.
_OCCUPIED_FRACTION = 0.6


def _already_occupied(
    sketch: PlanSketch,
    key: str,
    schedule: set[str],
    x: float,
    y: float,
    width: float,
    height: float,
) -> bool:
    """Is a room that is *not part of this unit* standing where this one would go?

    The repeated-unit machinery assumes every cell of the lattice is a copy of
    the unit, and on a plate where that is not true it does not merely fail to
    help, it invents rooms. ``Hard.pdf``'s eight verandahs make a clean 2 x 4
    lattice and only six of those cells are flats: the south-west quadrant is a
    62 m2 Activity Area, and the unit's bedroom, kitchen and living room were all
    asserted inside it - three rooms the building does not have, in the middle of
    a room it does.

    ``schedule`` is what keeps this from refusing the restorations it exists to
    allow. Rooms of one unit overlap each other all the time - ``medium.pdf``'s
    toilet is carved out of its hall's corner, so the hall covers the toilet's
    rectangle completely - and a room of the unit's own schedule sitting there is
    that, not an intruder. What disqualifies a cell is being occupied by
    something the unit does not contain: a room of a type no other cell has, or
    an unnamed region belonging to no slot at all.
    """
    target = width * height
    if target <= 0:
        return False
    for room in sketch.rooms:
        if not room.polygon:
            continue
        other = _room_key(room)
        if other == key or (other and other in schedule):
            continue
        rx0, ry0, rx1, ry1 = room.bbox()
        overlap = (
            max(0.0, min(rx1, x + width) - max(rx0, x))
            * max(0.0, min(ry1, y + height) - max(ry0, y))
        )
        if overlap >= _OCCUPIED_FRACTION * target:
            return True
    return False


def _set_rectangle(
    room: SketchRoom,
    x: float,
    y: float,
    width: float,
    height: float,
    sketch: PlanSketch | None = None,
    holes: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Replace a region with a rectangle, and re-collect the words inside it.

    The words matter as much as the geometry. Room names are assigned by
    ``assign_text_to_rooms`` from the tokens each region contains, and that ran
    long before this - so a region rebuilt here keeps the three room words the
    leak swallowed, and a region *created* here has none at all and comes out of
    the labeller as "Unnamed Space". Re-collecting is two lines and is the
    difference between restoring a kitchen and restoring a 6 m2 anonymity.
    """
    room.polygon = [
        Point(x=x, y=y),
        Point(x=x + width, y=y),
        Point(x=x + width, y=y + height),
        Point(x=x, y=y + height),
    ]
    room.area_px2 = width * height
    if sketch is not None:
        def outside_holes(px: float, py: float) -> bool:
            return not any(
                hx0 <= px <= hx1 and hy0 <= py <= hy1
                for hx0, hy0, hx1, hy1 in (holes or ())
            )

        room.tokens = [
            token
            for token in sketch.tokens
            if x <= token.centre.x <= x + width
            and y <= token.centre.y <= y + height
            and outside_holes(token.centre.x, token.centre.y)
        ]


def _room_key(room: SketchRoom) -> str:
    """Which room of the unit this region is, from the words printed inside it.

    The *nearest* word to the region's centre, not the first one found. On a
    region that was cut correctly there is only one room word in it and the two
    give the same answer. On a region that leaked there are three, and taking
    whichever the token list happened to list first makes the answer depend on
    raster scan order - so the same leak is a kitchen on one run and a hall on
    the next, and nothing downstream is reproducible. The nearest word is at
    least a statement about the drawing.
    """
    if room.name:
        entry = lexicon.ALIAS_INDEX.get(room.name.strip().lower())
        if entry is not None:
            return entry.key
    if not room.polygon:
        return ""
    x0, y0, x1, y1 = room.bbox()
    centre = Point(x=(x0 + x1) / 2.0, y=(y0 + y1) / 2.0)
    best: tuple[float, str] | None = None
    for token in room.tokens:
        entry = lexicon.ALIAS_INDEX.get(token.text.strip().lower().strip(".,:;()[]"))
        if entry is None:
            continue
        distance = (token.centre - centre).norm()
        if best is None or distance < best[0]:
            best = (distance, entry.key)
    return "" if best is None else best[1]


#: How far two readings of the same room's dimension string may differ and
#: still be the same reading. Tight, because these are printed numbers rather
#: than measurements: OCR either reads ``16'3"`` or it does not, and the failure
#: mode being guarded against here is not noise but the *wrong room's* string.
_PRINTED_AGREEMENT = 0.06


def _printed_size_px(
    members: list[tuple[int, int, SketchRoom]], mm_per_px: float
) -> tuple[float, float] | None:
    """The dimension string these rooms print, in pixels, if they agree on one.

    Taken across the whole slot rather than per room, because the point of
    reading it here is to give a room whose *own* string was misread the number
    its siblings read correctly - and, symmetrically, to refuse a number that
    only one room read. Two agreeing readings are the drawing; one reading is a
    reading, and on a sheet with eight of everything a lone one is more often
    the neighbouring room's string picked up by the wrong region.

    **Agreeing** is the operative word, and taking a median does not establish
    it. The median of two values is their mean, so two readings that flatly
    contradict each other average into a third number that neither room prints
    and that is wrong for both. On ``medium.pdf`` the bedroom slot collects
    exactly two: its own ``9'3"X10'`` and the kitchen's ``6'6"X10'``, picked up
    by a bedroom region whose flood reached the word. Averaged, every bedroom in
    the building was rebuilt 2.40 m wide against a printed 2.82 - and because a
    rebuilt room is a rectangle anchored at its left edge, the whole 0.42 m
    shortfall came off the right-hand side, which for the right-hand column of
    flats is the **east external wall**. That wall then bounded no room, the
    prune that drops walls bounding nothing removed it, and four flats lost
    their outside wall: 16 m of external wall modelled out of 28.6.

    So the readings are clustered and a cluster has to win outright. Where no
    two agree there is no consensus to report, and the caller falls back to the
    size the units *measure*, which is evidence of a different kind but is at
    least evidence.
    """
    sizes = [
        (room.dimension.width_mm, room.dimension.height_mm)
        for _, _, room in members
        if room.dimension is not None
    ]
    if len(sizes) < 2:
        return None

    def agrees(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return all(
            abs(u - v) <= _PRINTED_AGREEMENT * max(u, v) for u, v in zip(a, b)
        )

    best: list[tuple[float, float]] = []
    for candidate in sizes:
        cluster = [other for other in sizes if agrees(candidate, other)]
        if len(cluster) > len(best):
            best = cluster
    if len(best) < 2:
        return None

    width_mm = float(np.median([s[0] for s in best]))
    height_mm = float(np.median([s[1] for s in best]))
    if width_mm <= 0 or height_mm <= 0:
        return None
    return width_mm / mm_per_px, height_mm / mm_per_px


__all__ = [
    "Lattice",
    "UnitCell",
    "apply_unit_consensus",
    "find_lattice",
    "harmonise_opening_kinds",
    "merge_split_openings",
    "reconcile_unit_rooms",
]
