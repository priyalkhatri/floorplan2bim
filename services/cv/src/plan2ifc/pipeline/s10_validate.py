"""Stage 10 - Validation. The only thing that counts.

Two independent families of check, because they catch different bugs:

**Geometric** - run on the ``BuildingModel``. Does the *building* make sense?
Walls meeting at corners, rooms closing, openings inside their hosts, areas
agreeing with what the drawing printed.

**File health** - run on the written ``.ifc`` by *re-opening it from disk* with a
fresh IfcOpenShell handle. This deliberately does not trust the in-memory model:
the failure mode we are guarding against is "the writer produced something the
schema rejects", and you cannot detect that by inspecting the object you just
wrote. Re-reading is the cheapest available proxy for "does it open in Revit".

Every check returns a ``CheckResult`` with a pass/warn/fail status and a
*number*, not a verdict. The eval harness aggregates those numbers into the
scorecard, which is how "better" becomes measurable rather than a feeling.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import BuildingModel, Wall, polygon_signed_area
from plan2ifc.geometry.primitives import point_segment_distance, polygon_perimeter

Status = Literal["pass", "warn", "fail"]

#: ``ifcopenshell.validate.validate`` is not thread-safe, and it fails in the
#: way that wastes the most time: it does not raise, it *reports schema errors
#: that are not there*. Measured directly - one file, one set of bytes, opened
#: and validated four times sequentially and four times from a thread pool. All
#: four sequential runs report zero issues; two of the four concurrent runs
#: report twelve "Attribute is derived in subtype" errors on the same bytes.
#:
#: The eval harness runs conversions in a thread pool, so this surfaced as a
#: plan intermittently scoring 0.94 instead of 1.00 with nothing in the model or
#: the file to explain it - a flaky gate, which is worse than a slow one because
#: it teaches people to re-run rather than to look. It is more likely on a
#: multi-storey file simply because there are more entities to race over.
#:
#: Serialising the call costs about 200 ms of a 16-second conversion. Everything
#: else in this module - reopening the file, counting entities, checking
#: GlobalIds - is fine concurrently and stays outside the lock.
_SCHEMA_VALIDATION_LOCK = threading.Lock()


@dataclass
class CheckResult:
    name: str
    status: Status
    value: float | None = None
    target: str = ""
    message: str = ""
    element_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "value": self.value,
            "target": self.target,
            "message": self.message,
            "element_ids": self.element_ids[:20],
        }


@dataclass
class ValidationReport:
    checks: list[CheckResult] = field(default_factory=list)
    entity_counts: dict[str, int] = field(default_factory=dict)

    @property
    def status(self) -> Status:
        if any(c.status == "fail" for c in self.checks):
            return "fail"
        if any(c.status == "warn" for c in self.checks):
            return "warn"
        return "pass"

    @property
    def score(self) -> float:
        """Fraction of checks passing, warnings counting half. 0-1."""
        if not self.checks:
            return 0.0
        points = sum(1.0 if c.status == "pass" else 0.5 if c.status == "warn" else 0.0
                     for c in self.checks)
        return round(points / len(self.checks), 4)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "score": self.score,
            "checks": [c.to_dict() for c in self.checks],
            "entity_counts": self.entity_counts,
            "summary": {
                "passed": sum(1 for c in self.checks if c.status == "pass"),
                "warnings": sum(1 for c in self.checks if c.status == "warn"),
                "failures": sum(1 for c in self.checks if c.status == "fail"),
            },
        }


def validate(model: BuildingModel, ifc_path: Path | None, cfg: PipelineSettings) -> ValidationReport:
    report = ValidationReport()
    report.checks.extend(
        [
            _check_walls_exist(model),
            _check_junction_gaps(model, cfg),
            _check_wall_lengths(model),
            _check_rooms_close(model),
            _check_room_areas(model, cfg),
            _check_openings_hosted(model),
            _check_space_coverage(model),
            _check_scale_confidence(model),
            _check_confidence_distribution(model),
            _check_storeys_consistent(model),
            _check_storeys_stack(model, cfg),
        ]
    )
    if ifc_path is not None and ifc_path.exists():
        file_checks, counts = _check_ifc_file(ifc_path, model)
        report.checks.extend(file_checks)
        report.entity_counts = counts
    return report


# --------------------------------------------------------------------------- #
# Geometric checks
# --------------------------------------------------------------------------- #
def _check_walls_exist(model: BuildingModel) -> CheckResult:
    n = len(model.walls)
    if n == 0:
        return CheckResult("walls_detected", "fail", 0, ">= 4",
                           "No walls were detected. The drawing has no measurable wall poche.")
    if n < 4:
        return CheckResult("walls_detected", "warn", n, ">= 4",
                           f"Only {n} walls - too few to enclose a dwelling.")
    return CheckResult("walls_detected", "pass", n, ">= 4", f"{n} walls detected.")


def _check_junction_gaps(model: BuildingModel, cfg: PipelineSettings) -> CheckResult:
    """The headline topology check: does every wall end actually meet something?

    For each wall endpoint we find the closest point on any *other* wall. A
    genuine free end (the edge of a balcony parapet, an unfinished plan) is
    allowed; what is not allowed is an endpoint that is *nearly* touching -
    that is the 3 cm gap the brief calls out, and it means the loop is open.
    """
    if len(model.walls) < 2:
        return CheckResult("junction_gaps", "warn", None, f"<= {cfg.max_junction_gap_mm} mm",
                           "Too few walls to check junctions.")

    near_miss_threshold = 200.0  # anything closer than this was meant to touch
    worst_gap = 0.0
    offenders: list[str] = []
    free_ends = 0

    # Compared **within a storey**, never across. Walls are stored with model x/y
    # and no z - the level lives in the storey placement - so a replicated upper
    # floor sits at exactly the same coordinates as the floor below it. Comparing
    # across storeys, every wall would find its own copy at distance zero and
    # report as perfectly welded, and this check would pass unconditionally on
    # any multi-storey model. That is worse than removing it: it would keep
    # reporting "every wall junction is exact" while silently testing nothing.
    by_storey: dict[str, list[Wall]] = {}
    for wall in model.walls:
        by_storey.setdefault(model.storey_of(wall).id, []).append(wall)

    for walls in by_storey.values():
        for wall in walls:
            for endpoint in (wall.start, wall.end):
                best = float("inf")
                for other in walls:
                    if other.id == wall.id:
                        continue
                    best = min(best, point_segment_distance(endpoint, other.start, other.end))
                if best == float("inf"):
                    continue
                if best <= cfg.max_junction_gap_mm:
                    continue  # welded exactly - the normal case
                if best > near_miss_threshold:
                    free_ends += 1     # a deliberate free end, not a gap
                    continue
                worst_gap = max(worst_gap, best)
                if wall.id not in offenders:
                    offenders.append(wall.id)

    if not offenders:
        return CheckResult(
            "junction_gaps", "pass", 0.0, f"<= {cfg.max_junction_gap_mm} mm",
            f"Every wall junction is exact. {free_ends} deliberate free ends.",
        )
    status: Status = "warn" if worst_gap <= 30.0 else "fail"
    return CheckResult(
        "junction_gaps", status, round(worst_gap, 2), f"<= {cfg.max_junction_gap_mm} mm",
        f"{len(offenders)} walls have an unwelded near-miss junction; worst gap {worst_gap:.1f} mm.",
        offenders,
    )


def _check_wall_lengths(model: BuildingModel) -> CheckResult:
    tiny = [w.id for w in model.walls if w.length_mm < 150.0]
    if not tiny:
        return CheckResult("wall_lengths", "pass", 0, "no wall < 150 mm", "No degenerate walls.")
    return CheckResult(
        "wall_lengths", "warn", len(tiny), "no wall < 150 mm",
        f"{len(tiny)} walls are shorter than 150 mm and are probably skeleton spurs.", tiny,
    )


def _check_rooms_close(model: BuildingModel) -> CheckResult:
    """Every space polygon must be a simple, positively-oriented closed ring."""
    broken: list[str] = []
    for space in model.spaces:
        if len(space.polygon) < 3:
            broken.append(space.id)
            continue
        if abs(polygon_signed_area(space.polygon)) < 1000.0:  # < 1000 mm2
            broken.append(space.id)
            continue
        perimeter = polygon_perimeter(space.polygon)
        if perimeter <= 0 or space.area_mm2 / (perimeter ** 2) < 0.002:
            # Sliver: enormous perimeter for its area, i.e. a leaked region
            broken.append(space.id)
    if not model.spaces:
        return CheckResult("rooms_close", "fail", 0, "every room a closed loop",
                           "No rooms were extracted.")
    if broken:
        return CheckResult(
            "rooms_close", "fail", len(broken), "every room a closed loop",
            f"{len(broken)} of {len(model.spaces)} spaces are degenerate or slivers.", broken,
        )
    return CheckResult(
        "rooms_close", "pass", len(model.spaces), "every room a closed loop",
        f"All {len(model.spaces)} spaces are closed, simple polygons.",
    )


def _check_room_areas(model: BuildingModel, cfg: PipelineSettings) -> CheckResult:
    """Measured area vs the dimensions printed on the drawing - the scale check.

    This is the only check that compares the model against the *drawing's own
    stated truth* rather than against internal consistency, which makes it the
    most valuable one in the report.
    """
    compared = [(s, abs(s.area_m2 - s.printed_area_m2) / s.printed_area_m2)
                for s in model.spaces if s.printed_area_m2]
    if not compared:
        return CheckResult(
            "room_areas", "warn", None, f"within +/-{cfg.area_tolerance_pct}%",
            "No printed room dimensions were found, so area accuracy cannot be verified "
            "against the drawing.",
        )
    worst_space, worst = max(compared, key=lambda pair: pair[1])
    mean_error = sum(e for _, e in compared) / len(compared)
    tolerance = cfg.area_tolerance_pct / 100.0
    status: Status = "pass" if worst <= tolerance else "warn" if worst <= tolerance * 3 else "fail"
    return CheckResult(
        "room_areas", status, round(mean_error * 100, 2), f"within +/-{cfg.area_tolerance_pct}%",
        f"{len(compared)} rooms checked against printed dimensions: mean error {mean_error:.1%}, "
        f'worst {worst:.1%} on "{worst_space.name}".',
        [worst_space.id],
    )


def _check_openings_hosted(model: BuildingModel) -> CheckResult:
    problems: list[str] = []
    for opening in model.openings:
        wall = model.wall_by_id(opening.wall_id)
        if wall is None:
            problems.append(opening.id)
            continue
        half = opening.width_mm / 2.0
        if opening.distance_along_mm - half < -1.0 or opening.distance_along_mm + half > wall.length_mm + 1.0 or opening.width_mm >= wall.length_mm:
            problems.append(opening.id)
    if not model.openings:
        return CheckResult("openings_hosted", "warn", 0, "all openings inside their host",
                           "No openings were detected. A dwelling with no doors is unlikely.")
    if problems:
        return CheckResult(
            "openings_hosted", "fail", len(problems), "all openings inside their host",
            f"{len(problems)} openings fall outside their host wall and would produce an "
            "invalid boolean.", problems,
        )
    return CheckResult(
        "openings_hosted", "pass", len(model.openings), "all openings inside their host",
        f"All {len(model.openings)} openings lie wholly within their host wall.",
    )


def _check_space_coverage(model: BuildingModel) -> CheckResult:
    """Do the rooms plus the walls account for the building footprint?

    A large shortfall means regions were dropped (rooms missing); a large excess
    means regions overlap (a leak merged two rooms and both were emitted).

    Measured **per storey**, and reported for the worst one. The envelope is a
    plan bounding box, so it does not grow with the building's height while the
    floor area does: on a G+3 a whole-model ratio is four times the real one, and
    a correct model would report 400% and cry "rooms are probably overlapping"
    every time. Getting this wrong does not break the file - it breaks trust in
    the check, which is worse, because the next person turns it off.
    """
    if not model.spaces or not model.walls:
        return CheckResult("space_coverage", "warn", None, "60-100% of footprint",
                           "Not enough geometry to assess coverage.")

    worst: tuple[float, float, float, str] | None = None  # ratio, area, envelope, storey
    for storey in model.storeys:
        _, _, spaces, _ = model.elements_on(storey.id)
        walls = [w for w in model.walls if model.storey_of(w).id == storey.id]
        if not spaces or not walls:
            continue
        points = [p for w in walls for p in (w.start, w.end)]
        points += [p for s in spaces for p in s.polygon]
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        envelope_m2 = (max(xs) - min(xs)) * (max(ys) - min(ys)) / 1_000_000.0
        if envelope_m2 <= 0:
            continue
        area_m2 = sum(s.area_m2 for s in spaces)
        ratio = area_m2 / envelope_m2
        # "Worst" is distance from the healthy band, not the largest number: a
        # floor at 20% is as wrong as one at 180% and reporting only excess would
        # hide every missing room.
        if worst is None or abs(ratio - 0.735) > abs(worst[0] - 0.735):
            worst = (ratio, area_m2, envelope_m2, storey.name)

    if worst is None:
        return CheckResult("space_coverage", "warn", None, "60-100% of footprint",
                           "Degenerate bounding box.")

    ratio, area_m2, envelope_m2, storey_name = worst
    status: Status = "pass" if 0.45 <= ratio <= 1.02 else "warn"
    where = "" if len(model.storeys) == 1 else f"On {storey_name}, s"
    lead = "Spaces total" if len(model.storeys) == 1 else "paces total"
    return CheckResult(
        "space_coverage", status, round(ratio * 100, 1), "45-102% of bounding envelope",
        f"{where}{lead} {area_m2:.1f} m2 against a "
        f"{envelope_m2:.1f} m2 envelope ({ratio:.0%}). "
        + ("" if status == "pass" else "Rooms are probably missing or overlapping."),
    )


def _check_scale_confidence(model: BuildingModel) -> CheckResult:
    confidence = model.scale.confidence
    status: Status = "pass" if confidence >= 0.7 else "warn" if confidence >= 0.4 else "fail"
    return CheckResult(
        "scale_confidence", status, round(confidence, 3), ">= 0.70",
        f"Scale {model.scale.mm_per_px:.3f} mm/px from {model.scale.method.value} "
        f"at {confidence:.0%} confidence.",
    )


def _check_confidence_distribution(model: BuildingModel) -> CheckResult:
    """Does the model admit where it is unsure, as the brief requires?

    A model that claims 100% confidence everywhere is not trustworthy, it is
    uncalibrated. What we assert is the useful property: the *proportion* of
    low-confidence elements is small enough to review by hand.
    """
    elements = len(model.walls) + len(model.openings) + len(model.spaces)
    if elements == 0:
        return CheckResult("confidence_calibration", "fail", 0, "< 30% low confidence",
                           "Model is empty.")
    low = (
        sum(1 for w in model.walls if w.confidence < 0.5)
        + sum(1 for o in model.openings if o.confidence < 0.5)
        + sum(1 for s in model.spaces if s.confidence < 0.5)
    )
    fraction = low / elements
    status: Status = "pass" if fraction < 0.30 else "warn" if fraction < 0.55 else "fail"
    return CheckResult(
        "confidence_calibration", status, round(fraction * 100, 1), "< 30% low confidence",
        f"{low} of {elements} elements are below 50% confidence and are flagged for review.",
    )


def _check_storeys_consistent(model: BuildingModel) -> CheckResult:
    """Storeys are declared, distinct, ordered, and every element sits on one.

    Three failures folded into one check because they share a cause - a storey
    list and an element set that disagree - and because each of them produces a
    file that opens. Elements with a dangling ``storey_id`` are silently absorbed
    onto the ground floor by ``BuildingModel.storey_of``, which is the right
    behaviour at write time (misplace one element rather than refuse the file)
    and the wrong thing to stay quiet about. Elevations that do not increase mean
    two floors occupy the same z, which in a viewer looks like one floor with
    doubled geometry.
    """
    problems: list[str] = []
    offenders: list[str] = []

    declared = {s.id for s in model.storeys}
    if len(declared) != len(model.storeys):
        problems.append("two storeys share an id")

    elevations = [s.elevation_mm for s in model.storeys]
    if any(b <= a for a, b in zip(elevations, elevations[1:])):
        problems.append(
            "storey elevations are not strictly increasing "
            f"({', '.join(f'{e:.0f}' for e in elevations)} mm)"
        )

    orphans = [
        element
        for element in (*model.walls, *model.openings, *model.spaces, *model.coverings)
        if element.storey_id and element.storey_id not in declared
    ]
    if orphans:
        problems.append(f"{len(orphans)} elements name a storey that does not exist")
        offenders = [e.id for e in orphans]

    return CheckResult(
        "storeys_consistent",
        "pass" if not problems else "fail",
        len(model.storeys),
        "distinct ids, increasing elevations, no orphans",
        f"{len(model.storeys)} storey(s); every element belongs to one."
        if not problems
        else "; ".join(problems).capitalize() + ".",
        element_ids=offenders,
    )


def _check_storeys_stack(model: BuildingModel, cfg: PipelineSettings) -> CheckResult:
    """Do the floors sit on top of each other, or beside each other?

    This is the check for the one multi-storey bug that no other number in this
    report can see. Every storey is placed relative to its own
    ``IfcLocalPlacement``, so a floor registered against the wrong origin is
    still a valid file: it reopens, it counts correctly, every wall is welded,
    every room closes, and the model is a spiral staircase of floors each shifted
    half a metre from the one below. ``docs/MULTI_STOREY.md`` §3.3 calls this the
    gotcha most likely to produce a plausible, wrong model, and it is right - the
    only existing way to catch it is to open the file in a viewer and look.

    What is measured is the **external envelope's corner**, per storey, against
    the storey below. Envelopes, not every wall: the floors of a real building
    genuinely differ inside - a different unit mix, a lobby only at grade - and
    demanding that the partitions line up would fail correct buildings. The
    external wall is the thing that is continuous by construction.

    A single-storey model passes trivially and says so, rather than warning: it
    has nothing to stack, and a warn here would drag every single-storey
    validation score down for a property it satisfies vacuously.
    """
    if len(model.storeys) < 2:
        return CheckResult(
            "storeys_stack", "pass", 0.0, f"<= {cfg.plate_align_tolerance_mm:.0f} mm",
            "One storey, so nothing to stack.",
        )

    def envelope(storey_id: str) -> tuple[float, float, float, float] | None:
        walls = [w for w in model.walls if model.storey_of(w).id == storey_id]
        external = [w for w in walls if w.is_external] or walls
        points = [p for w in external for p in (w.start, w.end)]
        if not points:
            return None
        xs = [p.x for p in points]
        ys = [p.y for p in points]
        return (min(xs), min(ys), max(xs), max(ys))

    envelopes = [(s, envelope(s.id)) for s in model.storeys]
    measured = [(s, e) for s, e in envelopes if e is not None]
    if len(measured) < 2:
        return CheckResult(
            "storeys_stack", "warn", None, f"<= {cfg.plate_align_tolerance_mm:.0f} mm",
            "Fewer than two storeys carry walls, so stacking cannot be assessed.",
        )

    base_storey, base = measured[0]
    worst = 0.0
    worst_name = base_storey.name
    for storey, box in measured[1:]:
        # Both corners, so a floor that is merely *smaller* than the one below
        # is not confused with one that has slid: a shrunken envelope moves one
        # corner, a slid one moves both by the same amount and the same sign.
        shift = min(
            max(abs(box[0] - base[0]), abs(box[1] - base[1])),
            max(abs(box[2] - base[2]), abs(box[3] - base[3])),
        )
        if shift > worst:
            worst, worst_name = shift, storey.name

    # Twice the alignment tolerance is the band where a shift could still be a
    # real setback drawn on the upper floor rather than a registration error.
    # Past that it is a quarter of a metre of building in the wrong place, which
    # is not something a drawing does by accident.
    tolerance = cfg.plate_align_tolerance_mm
    status: Status = "pass" if worst <= tolerance else "warn" if worst <= tolerance * 2 else "fail"
    if status == "pass":
        message = (
            f"All {len(measured)} storeys stack within {worst:.0f} mm at the envelope."
        )
    else:
        message = (
            f'"{worst_name}" sits {worst:.0f} mm out of register with '
            f'"{base_storey.name}" at both envelope corners, so it is offset rather '
            "than merely a different shape. In a viewer the floors will not line up."
        )
    return CheckResult(
        "storeys_stack", status, round(worst, 1), f"<= {tolerance:.0f} mm", message,
    )


# --------------------------------------------------------------------------- #
# File-health checks
# --------------------------------------------------------------------------- #
def _check_ifc_file(path: Path, model: BuildingModel) -> tuple[list[CheckResult], dict[str, int]]:
    checks: list[CheckResult] = []
    counts: dict[str, int] = {}
    try:
        import ifcopenshell
    except ImportError:
        return [CheckResult("ifc_reopen", "warn", None, "reopens cleanly",
                            "ifcopenshell not installed; file health not verified.")], counts

    try:
        reopened = ifcopenshell.open(str(path))
    except Exception as exc:
        return [CheckResult("ifc_reopen", "fail", None, "reopens cleanly",
                            f"The written file does not reopen: {exc}")], counts

    for entity_type in (
        "IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey",
        "IfcWallStandardCase", "IfcDoor", "IfcWindow", "IfcSpace",
        "IfcOpeningElement", "IfcRelVoidsElement", "IfcRelFillsElement",
        "IfcRelContainedInSpatialStructure", "IfcRelAggregates",
        "IfcElementQuantity", "IfcPropertySet",
    ):
        counts[entity_type] = len(reopened.by_type(entity_type))

    checks.append(
        CheckResult("ifc_reopen", "pass", len(list(reopened)), "reopens cleanly",
                    f"File reopens as {reopened.schema} with {len(list(reopened))} entities.")
    )

    # Spatial tree completeness - the usual cause of "opens but shows nothing".
    tree_ok = all(counts.get(t, 0) >= 1 for t in
                  ("IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey"))
    checks.append(
        CheckResult(
            "ifc_spatial_tree", "pass" if tree_ok else "fail",
            counts.get("IfcBuildingStorey", 0), "Project > Site > Building > Storey",
            "Spatial hierarchy is complete." if tree_ok
            else "Spatial hierarchy is incomplete; viewers will show an empty model.",
        )
    )

    # GlobalId uniqueness. IFC requires it across the whole file, and nothing
    # else in this report would notice it failing: a file with two entities
    # sharing a GlobalId parses, reopens, counts correctly, and renders one of
    # them. The failure has no symptom until a viewer or a downstream tool
    # silently drops the duplicate, which is why it is checked here and not
    # left to the schema validator - IfcOpenShell's does not flag it either.
    #
    # It becomes load-bearing the moment a storey is replicated: an upper floor
    # is a deep copy, so its walls carry the ground floor's element ids, and a
    # GlobalId hashed from element identity alone would collapse a G+7 onto one
    # set of ids.
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for entity in reopened:
        try:
            guid = entity.GlobalId
        except (AttributeError, RuntimeError):
            continue  # not a rooted entity; GlobalId does not apply
        if guid is None:
            continue
        if guid in seen:
            duplicates.append(f"{guid} ({seen[guid]} and {entity.is_a()})")
        else:
            seen[guid] = entity.is_a()
    checks.append(
        CheckResult(
            "ifc_globalid_unique", "pass" if not duplicates else "fail",
            len(duplicates), "== 0 duplicate GlobalIds",
            f"{len(seen)} rooted entities, all with distinct GlobalIds."
            if not duplicates
            else f"{len(duplicates)} duplicated GlobalIds, first: {duplicates[0]}. "
            "Elements will be silently merged or dropped downstream.",
        )
    )

    # Element parity with the model we intended to write.
    expected_walls = len(model.walls)
    actual_walls = counts.get("IfcWallStandardCase", 0)
    checks.append(
        CheckResult(
            "ifc_wall_parity", "pass" if actual_walls == expected_walls else "fail",
            actual_walls, f"== {expected_walls}",
            f"{actual_walls} walls in the file against {expected_walls} in the model.",
        )
    )

    expected_spaces = len(model.spaces)
    actual_spaces = counts.get("IfcSpace", 0)
    checks.append(
        CheckResult(
            "ifc_space_parity", "pass" if actual_spaces == expected_spaces else "fail",
            actual_spaces, f"== {expected_spaces}",
            f"{actual_spaces} IfcSpace entities against {expected_spaces} rooms.",
        )
    )

    voids = counts.get("IfcRelVoidsElement", 0)
    fills = counts.get("IfcRelFillsElement", 0)
    # Every opening must void its host, but not every opening is *filled*. A
    # cased opening - the drawing's `O` tag, or a gap with no leaf and no pane
    # drawn in it - is a void with nothing in it, which is exactly an
    # IfcOpeningElement carrying no IfcRelFillsElement. Counting those as a
    # shortfall would penalise the file for being right.
    cased = sum(1 for o in model.openings if o.kind == "opening")
    expected_fills = len(model.openings) - cased
    ok = voids == len(model.openings) and fills == expected_fills
    checks.append(
        CheckResult(
            "ifc_openings_bound", "pass" if ok else "warn",
            voids, f"voids == {len(model.openings)}, fills == {expected_fills}",
            f"{voids} openings void a wall and {fills} are filled by a door or window"
            + (f"; {cased} are cased openings, deliberately unfilled." if cased else "."),
        )
    )

    # Schema validation proper.
    try:
        import ifcopenshell.validate

        logger = ifcopenshell.validate.json_logger()
        with _SCHEMA_VALIDATION_LOCK:
            ifcopenshell.validate.validate(reopened, logger)
        issues = list(getattr(logger, "statements", []))
        status: Status = "pass" if not issues else "warn" if len(issues) < 10 else "fail"
        checks.append(
            CheckResult(
                "ifc_schema_validation", status, len(issues), "0 schema issues",
                "No schema issues." if not issues
                else f"{len(issues)} schema issues, first: {str(issues[0])[:160]}",
            )
        )
    except Exception as exc:
        checks.append(
            CheckResult("ifc_schema_validation", "warn", None, "0 schema issues",
                        f"Schema validation could not run: {exc.__class__.__name__}")
        )

    return checks, counts
