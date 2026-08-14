"""Scoring a converted model against ground truth.

Design notes on the two metrics that are easy to get wrong
----------------------------------------------------------
**Wall recall must not be per-object.** Ground truth stores one wall per
architectural run; the pipeline emits walls split at every T-junction and joined
across every doorway. A 1:1 object match would score a *correct* result at ~40%
purely because the segmentation differs. So walls are scored by **length
coverage**: sample both sets at a fixed interval and ask what fraction of each
lies within tolerance of the other. That is invariant to how the runs are cut up,
which is the property we want, and it degrades smoothly rather than falling off a
cliff.

**Room matching must be by overlap, not by name.** A room the pipeline names
"Pooja Room" when the drawing says "Passage" is a *labelling* error worth
counting separately from an *area* error. Rooms are matched geometrically by
best polygon overlap, then area accuracy and naming accuracy are reported as two
independent numbers.

Everything returns a plain float so the harness can diff two runs and say which
change moved which number.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from plan2ifc.domain import BuildingModel, Point
from plan2ifc.geometry.primitives import point_in_polygon, point_segment_distance

#: Sampling interval along wall centrelines, in millimetres.
WALL_SAMPLE_MM = 50.0
#: A sample counts as covered if a wall of the other set passes this close.
WALL_MATCH_TOLERANCE_MM = 150.0
#: An opening matches if its centre is this close and the width is within 40%.
OPENING_MATCH_TOLERANCE_MM = 500.0


@dataclass
class Scorecard:
    plan: str
    ok: bool = True
    error: str | None = None

    scale_error_pct: float = 0.0
    wall_recall: float = 0.0
    wall_precision: float = 0.0
    wall_f1: float = 0.0
    max_junction_gap_mm: float = 0.0

    room_count_truth: int = 0
    room_count_predicted: int = 0
    room_matched: int = 0
    room_area_mape: float = 0.0
    room_area_worst_pct: float = 0.0
    room_name_accuracy: float = 0.0
    total_area_error_pct: float = 0.0

    opening_recall: float = 0.0
    opening_precision: float = 0.0
    opening_kind_accuracy: float = 0.0

    storey_count_truth: int = 1
    storey_count_predicted: int = 1
    storey_wall_recall_min: float = 0.0
    storey_stacking_error_mm: float = 0.0

    validation_score: float = 0.0
    validation_status: str = ""
    ifc_entities: int = 0
    duration_ms: float = 0.0
    low_confidence_fraction: float = 0.0

    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def headline(self) -> float:
        """One number for regression gating.

        Weighted towards the things the brief says it checks: walls present and
        joined, rooms closed with the right areas, file health. Naming and
        opening classification matter but are cheap for a user to correct in the
        confirm gate, so they carry less weight.
        """
        return round(
            0.30 * self.wall_f1
            + 0.25 * _clamp(1.0 - self.room_area_mape / 10.0)
            + 0.15 * _clamp(1.0 - abs(self.scale_error_pct) / 10.0)
            + 0.15 * self.opening_recall
            + 0.15 * self.validation_score,
            4,
        )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


# --------------------------------------------------------------------------- #
def score(
    model: BuildingModel,
    truth: dict,
    validation_score: float,
    validation_status: str,
    ifc_entities: int,
    duration_ms: float,
    max_junction_gap_mm: float,
) -> Scorecard:
    card = Scorecard(plan=truth.get("name", "?"))
    card.validation_score = validation_score
    card.validation_status = validation_status
    card.ifc_entities = ifc_entities
    card.duration_ms = duration_ms
    card.max_junction_gap_mm = max_junction_gap_mm

    # -- scale -------------------------------------------------------------- #
    truth_mm_per_px = float(truth["mm_per_px"])
    card.scale_error_pct = round(
        (model.scale.mm_per_px - truth_mm_per_px) / truth_mm_per_px * 100.0, 3
    )

    # -- geometric registration --------------------------------------------- #
    truth_walls = [
        (Point(x=w["x1"], y=w["y1"]), Point(x=w["x2"], y=w["y2"]))
        for w in truth["walls"]
    ]
    predicted_walls = [(w.start, w.end) for w in model.walls]
    offset = _register(truth_walls, predicted_walls)
    predicted_walls = [(a + offset, b + offset) for a, b in predicted_walls]

    # -- walls -------------------------------------------------------------- #
    card.wall_recall = round(_coverage(truth_walls, predicted_walls), 4)
    card.wall_precision = round(_coverage(predicted_walls, truth_walls), 4)
    denominator = card.wall_recall + card.wall_precision
    card.wall_f1 = round(
        2 * card.wall_recall * card.wall_precision / denominator if denominator else 0.0, 4
    )

    # -- rooms -------------------------------------------------------------- #
    truth_rooms = truth["rooms"]
    card.room_count_truth = len(truth_rooms)
    card.room_count_predicted = len(model.spaces)

    errors: list[float] = []
    correct_names = 0.0
    # One-to-one: a predicted space may satisfy at most one ground-truth room.
    # Without this, two truth rooms that the pipeline merged into a single space
    # both "match" it, and a leak that halved the room count still scores 4/4.
    claimed: set[str] = set()
    for room in truth_rooms:
        centre = Point(
            x=(room["x0"] + room["x1"]) / 2.0, y=(room["y0"] + room["y1"]) / 2.0
        )
        match = _find_space(model, centre, offset, exclude=claimed)
        if match is None:
            continue
        claimed.add(match.id)
        card.room_matched += 1
        truth_area = float(room["area_m2"])
        error = abs(match.area_m2 - truth_area) / truth_area * 100.0
        errors.append(error)
        # Full credit for naming it, half for offering the right name as a
        # suggestion the user accepts with one click.
        #
        # This changed when the labeller stopped inventing names. A region with
        # no legible text used to be *asserted* as "Pooja Room 2" on an area
        # band alone, which scored 1.0 here and put a room in the building that
        # does not exist. It is now called "Unnamed Space" and carries the band
        # as a suggestion - honest, and it scored 0.0, which pushed the metric
        # below its own target. The metric was wrong: what matters is whether
        # the user ends up with the right name, and a suggestion they accept
        # gets them there. Asserting it unprompted is still worth more, hence
        # half rather than full.
        if _names_agree(match.name, room["name"]):
            correct_names += 1
        elif match.suggested_name and _names_agree(match.suggested_name, room["name"]):
            correct_names += 0.5

    if errors:
        card.room_area_mape = round(sum(errors) / len(errors), 3)
        card.room_area_worst_pct = round(max(errors), 3)
    if card.room_matched:
        card.room_name_accuracy = round(correct_names / card.room_matched, 4)

    truth_total = sum(float(r["area_m2"]) for r in truth_rooms)
    if truth_total > 0:
        card.total_area_error_pct = round(
            (model.total_floor_area_m2 - truth_total) / truth_total * 100.0, 3
        )

    # -- openings ------------------------------------------------------------ #
    truth_openings = _truth_opening_points(truth)
    predicted_openings = [
        (
            (model.wall_by_id(o.wall_id).point_at(o.distance_along_mm) + offset)
            if model.wall_by_id(o.wall_id) else Point(x=1e9, y=1e9),
            o.width_mm,
            o.kind,
        )
        for o in model.openings
    ]
    matched, kind_hits = _match_openings(truth_openings, predicted_openings)
    card.opening_recall = round(matched / len(truth_openings), 4) if truth_openings else 0.0
    card.opening_precision = (
        round(matched / len(predicted_openings), 4) if predicted_openings else 0.0
    )
    card.opening_kind_accuracy = round(kind_hits / matched, 4) if matched else 0.0

    _score_storeys(model, truth, card, offset, truth_walls)

    elements = len(model.walls) + len(model.openings) + len(model.spaces)
    low = (
        sum(1 for w in model.walls if w.confidence < 0.5)
        + sum(1 for o in model.openings if o.confidence < 0.5)
        + sum(1 for s in model.spaces if s.confidence < 0.5)
    )
    card.low_confidence_fraction = round(low / elements, 4) if elements else 0.0
    return card


def _score_storeys(model: BuildingModel, truth: dict, card: Scorecard, offset, truth_walls) -> None:
    """Per-storey recall, and how far the floors are from stacking.

    Two numbers, and the second is the one that earns its keep. Wall recall
    measured on the whole model cannot see a floor that came out empty or one
    that landed in the wrong place - the other floors cover the truth for it,
    and the aggregate reads clean. So recall is measured **per storey** and the
    worst is reported.

    Stacking error is measured against the storey below rather than against any
    ground truth, and needs none: whatever a floor plate contains, the walls it
    shares with the floor below are in the same place or the building is wrong.
    The registration translation that best fits one storey onto the ground
    storey is therefore zero for a correct model, and its magnitude is exactly
    how far the floors have slid apart. That is the failure ``docs/MULTI_STOREY.md``
    §3.3 warns is invisible in every other number here.
    """
    card.storey_count_predicted = len(model.storeys)
    declared = truth.get("storeys")
    card.storey_count_truth = len(declared) if declared else 1

    by_storey = [
        [(w.start, w.end) for w in model.walls if model.storey_of(w).id == storey.id]
        for storey in model.storeys
    ]
    present = [walls for walls in by_storey if walls]
    if not present:
        return

    card.storey_wall_recall_min = round(
        min(_coverage(truth_walls, [(a + offset, b + offset) for a, b in walls])
            for walls in present),
        4,
    )

    ground = present[0]
    worst = 0.0
    for walls in present[1:]:
        # _register returns the translation that best fits `walls` onto
        # `ground`. On a correctly stacked model there is nothing to correct.
        worst = max(worst, _register(ground, walls).norm())
    card.storey_stacking_error_mm = round(worst, 2)


# --------------------------------------------------------------------------- #
def _register(truth_walls, predicted_walls) -> Point:
    """Translation aligning the predicted wall set onto ground truth.

    Both frames put the origin at the wall-network's lower-left corner, so the
    offset is normally near zero. But a single spurious wall - one surviving
    title-block glyph outside the building - moves the bounding box by a metre
    and shifts every coordinate with it, which would report a *correct* model as
    44% wall recall. That happened, and it is exactly the kind of measurement
    artefact that sends you debugging the wrong stage.

    So three candidate translations are tried (bounding-box minima, centroids,
    and coordinate medians, the last being robust to outliers) and the one that
    scores highest is used. The metric measures the model, not the outlier.
    """
    if not truth_walls or not predicted_walls:
        return Point(x=0.0, y=0.0)

    def points(walls) -> list[Point]:
        return [p for a, b in walls for p in (a, b)]

    truth_points = points(truth_walls)
    predicted_points = points(predicted_walls)

    def bbox_min(pts) -> Point:
        return Point(x=min(p.x for p in pts), y=min(p.y for p in pts))

    def centroid(pts) -> Point:
        return Point(
            x=sum(p.x for p in pts) / len(pts), y=sum(p.y for p in pts) / len(pts)
        )

    def median(pts) -> Point:
        xs = sorted(p.x for p in pts)
        ys = sorted(p.y for p in pts)
        return Point(x=xs[len(xs) // 2], y=ys[len(ys) // 2])

    candidates = [
        Point(x=f(truth_points).x - f(predicted_points).x,
              y=f(truth_points).y - f(predicted_points).y)
        for f in (bbox_min, centroid, median)
    ]

    def coverage_at(offset: Point) -> float:
        shifted = [(a + offset, b + offset) for a, b in predicted_walls]
        return _coverage(truth_walls, shifted, stride=4)

    best, best_score = candidates[0], -1.0
    for offset in candidates:
        value = coverage_at(offset)
        if value > best_score:
            best, best_score = offset, value

    # Coordinate descent to polish the winner. A deskewed input leaves a small
    # residual rotation, which reads as a translation over the plan's extent;
    # without this the metric reported ~0.48 wall recall on models whose room
    # areas were accurate to 0.2%, i.e. it was measuring its own registration
    # rather than the model. Subsampled coverage keeps this at a few
    # milliseconds.
    step = 200.0
    while step >= 25.0:
        improved = True
        while improved:
            improved = False
            for delta in (
                Point(x=step, y=0.0), Point(x=-step, y=0.0),
                Point(x=0.0, y=step), Point(x=0.0, y=-step),
            ):
                trial = best + delta
                value = coverage_at(trial)
                if value > best_score + 1e-6:
                    best, best_score, improved = trial, value, True
        step /= 2.0
    return best


def _coverage(source, target, stride: int = 1) -> float:
    """Fraction of ``source`` wall length lying within tolerance of ``target``.

    ``stride`` subsamples the walk; used by the registration search, where a
    coarse estimate is enough and the loop runs a few hundred times.
    """
    if not source:
        return 0.0
    if not target:
        return 0.0
    covered = total = 0
    for a, b in source:
        length = a.distance_to(b)
        steps = max(1, int(length / WALL_SAMPLE_MM))
        for i in range(0, steps + 1, stride):
            t = i / steps
            point = Point(x=a.x + (b.x - a.x) * t, y=a.y + (b.y - a.y) * t)
            total += 1
            best = min(
                point_segment_distance(point, ta, tb) for ta, tb in target
            )
            if best <= WALL_MATCH_TOLERANCE_MM:
                covered += 1
    return covered / total if total else 0.0


def _find_space(model: BuildingModel, centre: Point, offset: Point, exclude: set[str]):
    """The unclaimed predicted space containing the ground-truth room's centre."""
    shifted = Point(x=centre.x - offset.x, y=centre.y - offset.y)
    for space in model.spaces:
        if space.id in exclude:
            continue
        if point_in_polygon(shifted, space.polygon):
            return space
    # Fall back to nearest centroid within 1.5 m - covers a room whose polygon
    # shrank slightly past its own ground-truth centre.
    best, best_distance = None, 1500.0
    for space in model.spaces:
        if space.id in exclude:
            continue
        distance = space.centroid.distance_to(shifted)
        if distance < best_distance:
            best, best_distance = space, distance
    return best


def _names_agree(predicted: str, truth: str) -> bool:
    """Compare names up to the disambiguating suffix and the lexicon's synonyms."""
    from plan2ifc.semantics import lexicon

    p = lexicon.normalise(predicted).rstrip(" 0123456789")
    t = lexicon.normalise(truth).rstrip(" 0123456789")
    if p == t:
        return True
    p_type = lexicon.ALIAS_INDEX.get(p)
    t_type = lexicon.ALIAS_INDEX.get(t)
    return p_type is not None and p_type is t_type


def _truth_opening_points(truth: dict) -> list[tuple[Point, float, str]]:
    walls = truth["walls"]
    points: list[tuple[Point, float, str]] = []
    for opening in truth["openings"]:
        wall = walls[opening["wall_index"]]
        a = Point(x=wall["x1"], y=wall["y1"])
        b = Point(x=wall["x2"], y=wall["y2"])
        direction = (b - a).normalised()
        centre = a + direction * float(opening["distance_along_mm"])
        points.append((centre, float(opening["width_mm"]), opening["kind"]))
    return points


def _match_openings(truth_openings, predicted_openings) -> tuple[int, int]:
    """Greedy nearest-first matching; each prediction is used at most once."""
    used: set[int] = set()
    matched = kind_hits = 0
    for centre, width, kind in truth_openings:
        best_index, best_distance = None, OPENING_MATCH_TOLERANCE_MM
        for index, (p_centre, p_width, _) in enumerate(predicted_openings):
            if index in used:
                continue
            distance = centre.distance_to(p_centre)
            if distance > best_distance:
                continue
            if width > 0 and abs(p_width - width) / width > 0.40:
                continue
            best_index, best_distance = index, distance
        if best_index is not None:
            used.add(best_index)
            matched += 1
            if predicted_openings[best_index][2] == kind:
                kind_hits += 1
    return matched, kind_hits
