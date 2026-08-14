"""Stage 4 - Vectorise and repair topology.

This is the 80% the brief warns about. Detection gives you a pile of nearly
straight, nearly axis-aligned, nearly-touching centrelines. Turning that into a
building means making every "nearly" into an "exactly", in an order that does
not undo itself.

The order matters and is not arbitrary:

  1. **Simplify** each skeleton chain (RDP) - removes pixel jitter.
  2. **Split** chains into straight segments and measure each one's thickness.
  3. **Axis-snap** each segment about its own midpoint - fixes angle, keeps position.
  4. **Cluster coordinates** in x and in y independently - fixes position,
     keeps angle. Doing this *after* snapping is essential: an unsnapped
     segment has two different x values at its ends and cannot be clustered.
  5. **Weld endpoints** into shared nodes via union-find - makes corners exact.
  6. **Resolve T-junctions** by splitting the host wall at the projection point.
     A T is not a shared endpoint, so steps 4-5 cannot fix it; it needs an
     explicit split or the room loop on one side never closes.
  7. **Merge collinear** walls that now share a degree-2 node and the same
     direction and thickness - undoes over-segmentation from step 2.
  8. **Prune** stubs and zero-length degenerates.

After step 6 every wall endpoint is either shared exactly with another wall or
is a genuine free end. That is a structural guarantee, not a tolerance: the
"no 3 cm gaps" requirement is satisfied by construction, and stage 10 asserts it.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace

import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point
from plan2ifc.geometry.index import PointIndex, SegmentIndex
from plan2ifc.geometry.primitives import (
    cluster_1d,
    line_intersection,
    point_segment_distance,
    project_point_on_segment,
    rdp,
    snap_angle_to_axes,
    undirected_angle_deg,
)
from plan2ifc.geometry.skeleton_graph import build_skeleton_graph, prune_short_spurs
from plan2ifc.sketch import SketchWall


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def vectorise(
    wall_mask: np.ndarray, distance_map: np.ndarray, cfg: PipelineSettings
) -> tuple[list[SketchWall], list[str]]:
    notes: list[str] = []

    graph = build_skeleton_graph(wall_mask)
    graph = prune_short_spurs(graph, cfg.min_wall_length_px)
    notes.append(f"Skeleton graph: {len(graph.nodes)} nodes, {len(graph.chains)} chains")

    # 1-3: simplify, split, measure thickness, snap angle.
    walls: list[SketchWall] = []
    for chain in graph.chains:
        polyline = [Point(x=float(c), y=float(r)) for r, c in chain.pixels]
        simplified = rdp(polyline, cfg.rdp_epsilon_px)
        for a, b in zip(simplified, simplified[1:]):
            if a.distance_to(b) < 1.0:
                continue
            thickness, support = _measure_thickness(a, b, distance_map)
            sa, sb = snap_angle_to_axes(a, b, cfg.axis_snap_tolerance_deg)
            walls.append(
                SketchWall(a=sa, b=sb, thickness_px=thickness, confidence=support)
            )
    notes.append(f"{len(walls)} raw segments after simplification")

    if not walls:
        return [], notes

    # 4-5, then again after the corner repairs. Welding moves endpoints onto
    # shared nodes, which can re-tilt a segment that step 3 had already snapped
    # flat - so snapping once is not enough. Running snap/cluster/weld to a fixed
    # point is: after the first pass the walls are axis-aligned, so the welded
    # node lands on an exact axis intersection and the second pass is a no-op.
    # Skipping this left one external wall at 3 degrees, which stopped its
    # doorway from being recognised as a collinear gap and lost the whole room
    # behind it. Cheap step, expensive omission.
    walls, weld_count = _regularise(walls, cfg)
    walls, tee_count = _resolve_tee_junctions(walls, cfg)  # 6
    walls, chamfers = _remove_corner_chamfers(walls, cfg)
    walls, _ = _regularise(walls, cfg)
    walls = _merge_collinear(walls, cfg)              # 7
    walls = _drop_degenerate(walls, cfg)              # 8
    walls, orphans = _drop_isolated_stubs(walls, wall_mask.shape, cfg)
    if orphans:
        notes.append(f"Dropped {orphans} isolated stubs (surviving bold text glyphs / symbols)")
    if chamfers:
        notes.append(f"Removed {chamfers} corner chamfers left by the poche rounding")

    # Off-axis symbols are *not* rejected here, and the reason is worth stating
    # because doing it here is the obvious thing and it is wrong. A door swing
    # arc incidentally seals its own doorway, and room extraction floods through
    # the wall mask: remove the arcs at this stage and the hall leaks out
    # through the front door into the entrance steps, merging two rooms and
    # taking the printed-dimension scale match with it (measured: hall 27.6 m2
    # became 42.4 m2 and the scale fell back to the door-width prior at 48%).
    # The symbols are dropped in stage 8 instead, after rooms exist.
    #
    # Junction closure is not run here either, and for a related reason: closure
    # snaps dangling ends onto whatever they are near, which *attaches* a door
    # swing at both ends and so disguises it as a junction connector. Run it
    # early and the symbol filter downstream finds nothing to remove. Closure is
    # the last geometric act in stage 8, over the final wall set.
    notes.append(f"Welded {weld_count} endpoint clusters, split {tee_count} T-junctions")
    notes.append(f"{len(walls)} walls after topology repair")
    return walls, notes


# --------------------------------------------------------------------------- #
# Off-axis symbol rejection
# --------------------------------------------------------------------------- #
def off_axis_symbol_indices(
    walls: list[SketchWall], shape: tuple[int, ...], cfg: PipelineSettings
) -> tuple[set[int], list[str]]:
    """Drop short diagonals from an otherwise orthogonal drawing.

    This is Cambeiro Barreiro et al. (2023) §2.4, whose vectoriser computes a
    Hough orientation histogram of the wall mask and then "implements a
    validation algorithm that removes tilted walls ... calculates a minimum-area
    rotated bounding box of a wall and uses this angle to determine whether the
    wall is tilted and should be removed". We work on the already-vectorised
    segments rather than the mask, so the angle is read directly off the
    segment and the histogram is length-weighted over the walls themselves.

    What it removes, measured on ``simple.pdf``: **35 of 74 segments**, every
    one of them a door leaf or a swing arc, 128-577 mm long and 13-43 degrees
    off axis. Those are the "phantom walls from ... furniture symbols" the brief
    rules out, and because they are short and dangling they were also the source
    of every near-miss junction in the model.

    Two guards keep this honest:

    * it only runs when the drawing is *measurably* orthogonal, so a plan with
      genuine splayed walls is left alone;
    * it only removes segments shorter than about a metre, so a real diagonal -
      a bay window, a cut corner - survives at any angle.
    """
    if len(walls) < 4:
        return set(), []

    axial_length = sum(w.length_px for w in walls if _off_axis_deg(w) <= cfg.axis_snap_tolerance_deg)
    total_length = sum(w.length_px for w in walls)
    if total_length <= 0:
        return set(), []
    manhattan = axial_length / total_length
    if manhattan < cfg.manhattan_length_fraction:
        return set(), [
            f"Drawing is only {manhattan:.0%} axis-aligned, so off-axis segments are "
            "kept - they may be real angled walls"
        ]

    diagonal = float((shape[0] ** 2 + shape[1] ** 2) ** 0.5)
    limit = cfg.max_off_axis_symbol_fraction * diagonal
    index = SegmentIndex(
        [(w.a, w.b) for w in walls], cell=max(16.0, cfg.junction_weld_radius_px * 2)
    )

    symbols: set[int] = set()
    longest = 0.0
    for position, wall in enumerate(walls):
        if _off_axis_deg(wall) <= cfg.axis_snap_tolerance_deg or wall.length_px >= limit:
            continue

        # The discriminator, arrived at after two wrong ones.
        #
        # Not "does it dangle" - a door swing does *not* dangle. Leaf and arc
        # together form a triangle closed against the wall, so both ends are
        # attached and that test removed nothing.
        #
        # Not "how far is it from a room boundary" either - measured, the
        # distributions overlap almost completely.
        #
        # What actually separates them is **what they connect**. A skeleton
        # connector is the diagonal the medial axis leaves where two walls meet
        # at a corner, so its two ends land on walls that are roughly
        # perpendicular. A door swing starts and finishes on the *same* wall, or
        # on the two collinear stubs either side of the doorway it swings
        # through. Same host, or hosts on the same line: a symbol.
        host_a = _nearest_host(walls, index, position, wall.a, cfg.junction_weld_radius_px)
        host_b = _nearest_host(walls, index, position, wall.b, cfg.junction_weld_radius_px)
        if host_a is None or host_b is None:
            symbols.add(position)          # dangles: a leader line or an arrow
            longest = max(longest, wall.length_px)
            continue
        if host_a == host_b or _hosts_collinear(walls[host_a], walls[host_b]):
            symbols.add(position)
            longest = max(longest, wall.length_px)

    if not symbols:
        return set(), []
    return symbols, [
        f"Rejected {len(symbols)} dangling off-axis segments as door swings and symbols "
        f"(drawing is {manhattan:.0%} orthogonal; longest removed {longest:.0f}px "
        f"of {limit:.0f}px allowed)"
    ]


def _nearest_host(
    walls: list[SketchWall],
    index: SegmentIndex,
    position: int,
    point: Point,
    radius: float,
) -> int | None:
    """Index of the closest wall this endpoint sits on, or None if it dangles."""
    best, best_distance = None, radius
    for other in index.near_point(point, radius):
        if other == position:
            continue
        distance = point_segment_distance(point, walls[other].a, walls[other].b)
        if distance <= best_distance:
            best, best_distance = other, distance
    return best


def _hosts_collinear(a: SketchWall, b: SketchWall) -> bool:
    """Two walls running the same way - the stubs either side of a doorway."""
    return undirected_angle_deg(a.direction, b.direction) < 20.0


def _off_axis_deg(wall: SketchWall) -> float:
    """Degrees away from the nearer of horizontal and vertical, 0-45."""
    dx = abs(wall.b.x - wall.a.x)
    dy = abs(wall.b.y - wall.a.y)
    angle = math.degrees(math.atan2(dy, dx))
    return min(angle, abs(90.0 - angle))


# --------------------------------------------------------------------------- #
# Junction closure - the brief's headline topology requirement
# --------------------------------------------------------------------------- #
def enforce_junction_closure(
    walls: list[SketchWall], cfg: PipelineSettings, passes: int = 4
) -> tuple[list[SketchWall], set[int], list[str]]:
    """Guarantee that no wall end is *nearly* touching another wall.

    The brief is specific: "Walls actually join at corners and T-junctions. No
    3 cm gaps." Welding during regularisation is exact wherever it fires, but a
    repair that fires most of the time is a heuristic, not an invariant. This
    pass closes the difference by classifying every endpoint into exactly one of
    three states and leaving nothing in between:

    * **joined** - already lying on another wall, distance zero;
    * **near-miss** - within :attr:`junction_closure_radius_px` of another wall,
      which on a drawing means it was meant to touch. Snapped exactly onto the
      closest point of that wall;
    * **free** - further away than that, so it is a deliberate open end (a
      balcony parapet, a plan that stops at the page edge) and is left alone.

    The middle state is the 3 cm gap, and after this pass it is empty.

    There is a fourth case, and leaving it out is what kept the check failing
    through several attempts: a segment so short that snapping its end would
    consume the whole segment. Refusing to move it leaves the gap; moving it
    produces a zero-length wall. The resolution is that such a thing is not a
    wall at all - on ``simple.pdf`` the two survivors were 126 mm and 139 mm
    skeleton fragments sitting 93 mm and 139 mm off a 7.9 m external wall - so
    it is **dropped and reported** rather than kept as a permanent violation.

    Iterated, because moving one endpoint onto a host can pull that wall's other
    end into a new near-miss. The loop exits early when nothing moves.
    """
    if len(walls) < 2:
        return list(walls), set(), []

    # Positions are tracked against the *caller's* indexing so the caller can
    # drop the same walls from anything keyed by index (openings, for one).
    live = list(range(len(walls)))
    walls = list(walls)
    snapped_total = 0
    discarded: list[SketchWall] = []
    dropped_original: set[int] = set()

    for _ in range(passes):
        snapped = 0
        doomed: set[int] = set()
        for index, wall in enumerate(walls):
            if index in doomed:
                continue
            for is_start in (True, False):
                endpoint = wall.a if is_start else wall.b
                best_point, best_distance = None, float("inf")
                for other_index, other in enumerate(walls):
                    if other_index == index or other_index in doomed:
                        continue
                    point, _t, distance = project_point_on_segment(
                        endpoint, other.a, other.b
                    )
                    if distance < best_distance:
                        best_point, best_distance = point, distance

                if best_point is None:
                    continue
                if best_distance <= _EXACT_TOUCH_PX:
                    continue
                if best_distance > cfg.junction_closure_radius_px:
                    continue  # a deliberate free end

                far_end = wall.b if is_start else wall.a
                if best_point.distance_to(far_end) < cfg.min_wall_length_px:
                    # Cannot be closed without collapsing. Not a wall.
                    doomed.add(index)
                    break

                walls[index] = (
                    replace(wall, a=best_point) if is_start else replace(wall, b=best_point)
                )
                wall = walls[index]
                snapped += 1

        if doomed:
            discarded.extend(walls[i] for i in sorted(doomed))
            dropped_original.update(live[i] for i in doomed)
            walls = [w for i, w in enumerate(walls) if i not in doomed]
            live = [p for i, p in enumerate(live) if i not in doomed]
        snapped_total += snapped
        if snapped == 0 and not doomed:
            break

    notes: list[str] = []
    if snapped_total:
        notes.append(
            f"Closed {snapped_total} near-miss wall junctions exactly "
            f"(within {cfg.junction_closure_radius_px:.0f}px were meant to touch)"
        )
    if discarded:
        notes.append(
            f"Discarded {len(discarded)} fragments too short to join anything "
            f"(longest {max(w.length_px for w in discarded):.0f}px) - "
            "skeleton noise, not walls"
        )
    if not notes:
        notes.append("Every wall end already joins exactly; no junction closure needed")
    return walls, dropped_original, notes


#: Distance under which two coordinates are the same point. Sub-pixel, because
#: welding writes identical floats and anything else is a genuine gap.
_EXACT_TOUCH_PX = 1e-6


# --------------------------------------------------------------------------- #
# 2. thickness
# --------------------------------------------------------------------------- #
def _measure_thickness(a: Point, b: Point, distance_map: np.ndarray) -> tuple[float, float]:
    """Median local thickness along the centreline, plus a support score.

    Median, not mean: a single sample taken where a door frame or a perpendicular
    wall widens the poche would drag a mean badly. The support score is the
    fraction of samples close to the median, i.e. "how uniform is this wall?".

    **Only the middle of the wall is sampled.** Every wall in a real building
    ends at a junction, and at a junction the poche is locally twice as thick
    because the perpendicular wall's material is there too. Sampling the full
    centreline therefore penalises walls for being *properly connected*: on a
    real plan it reported 30-40% confidence for most of the wall network and
    buried the review list under a dozen identical "this may be a dimension line"
    warnings that were nothing of the kind. Trimming the end fifth measures the
    wall itself rather than its corners.
    """
    length = a.distance_to(b)
    count = max(3, int(length / 2))
    h, w = distance_map.shape[:2]

    # Trim proportionally, but never so much that a short wall has no samples.
    trim = 0.2 if count >= 10 else 0.0

    samples: list[float] = []
    for i in range(count + 1):
        t = i / count
        if t < trim or t > 1.0 - trim:
            continue
        x = a.x + (b.x - a.x) * t
        y = a.y + (b.y - a.y) * t
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < h and 0 <= xi < w:
            samples.append(float(distance_map[yi, xi]))
    if not samples:
        return 2.0, 0.2
    arr = np.asarray(samples)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 2.0, 0.2
    median = float(np.median(arr))
    support = float(np.mean(np.abs(arr - median) <= 0.40 * max(median, 1e-6)))
    return max(1.0, median * 2.0), float(np.clip(support, 0.05, 1.0))


# --------------------------------------------------------------------------- #
# 3-5. regularisation, run to a fixed point
# --------------------------------------------------------------------------- #
def _regularise(walls: list[SketchWall], cfg: PipelineSettings) -> tuple[list[SketchWall], int]:
    """Snap angles, then coordinates, then weld endpoints - in that order.

    Order is not interchangeable. Snapping fixes *angle* while preserving
    position; clustering fixes *position* while preserving angle; welding makes
    junctions exact. Cluster before snap and a tilted segment has two different
    x values at its ends and cannot be clustered at all.
    """
    snapped = [
        SketchWall(
            a=snap_angle_to_axes(w.a, w.b, cfg.axis_snap_tolerance_deg)[0],
            b=snap_angle_to_axes(w.a, w.b, cfg.axis_snap_tolerance_deg)[1],
            thickness_px=w.thickness_px,
            confidence=w.confidence,
            notes=list(w.notes),
        )
        for w in walls
    ]
    clustered = _cluster_coordinates(snapped, cfg)
    return _weld_endpoints(clustered, cfg)


def _remove_corner_chamfers(
    walls: list[SketchWall], cfg: PipelineSettings
) -> tuple[list[SketchWall], int]:
    """Delete the little 45-degree segment the poche rounding leaves at corners.

    The morphological opening in stage 3 rounds every external corner by the
    structuring element's radius. Skeletonising a rounded corner produces a short
    diagonal joining the two walls instead of a sharp vertex. Left in, it is a
    phantom wall, it stops the two real walls from meeting exactly, and its
    endpoints tilt the neighbours away from the axis.

    A chamfer is identified structurally, not by angle: it is short relative to
    its own thickness, and its two ends attach to two walls that are
    near-perpendicular to each other. Removing it and extending those two walls
    to their true line intersection reconstructs the sharp corner the drawing
    actually has.
    """
    radius = cfg.junction_weld_radius_px
    removed = 0
    alive = list(walls)

    for _ in range(3):
        target = None
        for i, wall in enumerate(alive):
            if wall.length_px > 2.5 * max(wall.thickness_px, 1.0):
                continue
            partners_a = _touching(alive, i, wall.a, radius)
            partners_b = _touching(alive, i, wall.b, radius)
            for ja in partners_a:
                for jb in partners_b:
                    if ja == jb:
                        continue
                    wa, wb = alive[ja], alive[jb]
                    if undirected_angle_deg(wa.b - wa.a, wb.b - wb.a) < 60.0:
                        continue
                    corner = line_intersection(wa.a, wa.b, wb.a, wb.b)
                    if corner is None or corner.distance_to(wall.a) > 6 * radius:
                        continue
                    target = (i, ja, jb, corner)
                    break
                if target:
                    break
            if target:
                break

        if target is None:
            break

        i, ja, jb, corner = target
        for index in (ja, jb):
            w = alive[index]
            if w.a.distance_to(corner) <= w.b.distance_to(corner):
                alive[index] = SketchWall(a=corner, b=w.b, thickness_px=w.thickness_px,
                                          confidence=w.confidence, notes=list(w.notes))
            else:
                alive[index] = SketchWall(a=w.a, b=corner, thickness_px=w.thickness_px,
                                          confidence=w.confidence, notes=list(w.notes))
        alive.pop(i)
        removed += 1

    return alive, removed


def _touching(walls: list[SketchWall], skip: int, point: Point, radius: float) -> list[int]:
    index = _endpoint_owner_index(walls, radius)
    return [
        j for j in index(point, radius)
        if j != skip
        and min(point.distance_to(walls[j].a), point.distance_to(walls[j].b)) <= radius
    ]


def _endpoint_owner_index(walls: list[SketchWall], radius: float):
    endpoints: list[Point] = []
    owner: list[int] = []
    for i, wall in enumerate(walls):
        endpoints.extend([wall.a, wall.b])
        owner.extend([i, i])
    index = PointIndex(endpoints, radius)
    return lambda p, r: sorted({owner[k] for k in index.query(p, r)})


# --------------------------------------------------------------------------- #
# 4. coordinate clustering
# --------------------------------------------------------------------------- #
def _cluster_coordinates(walls: list[SketchWall], cfg: PipelineSettings) -> list[SketchWall]:
    """Collapse near-equal x and y values onto shared representatives.

    Only the *constant* coordinate of an axis-aligned wall is clustered. Its
    along-axis extent is left alone, because clustering that would shorten or
    lengthen walls arbitrarily. Diagonal walls are skipped entirely - there is no
    constant coordinate to snap.
    """
    tol = cfg.coord_cluster_tolerance_px
    xs: list[float] = []
    ys: list[float] = []
    for wall in walls:
        if abs(wall.a.x - wall.b.x) < 0.5:      # vertical -> constant x
            xs.append(wall.a.x)
        if abs(wall.a.y - wall.b.y) < 0.5:      # horizontal -> constant y
            ys.append(wall.a.y)

    xmap = cluster_1d(xs, tol)
    ymap = cluster_1d(ys, tol)

    out: list[SketchWall] = []
    for wall in walls:
        a, b = wall.a, wall.b
        if abs(a.x - b.x) < 0.5 and a.x in xmap:
            x = xmap[a.x]
            a, b = Point(x=x, y=a.y), Point(x=x, y=b.y)
        if abs(a.y - b.y) < 0.5 and a.y in ymap:
            y = ymap[a.y]
            a, b = Point(x=a.x, y=y), Point(x=b.x, y=y)
        out.append(SketchWall(a=a, b=b, thickness_px=wall.thickness_px, confidence=wall.confidence,
                              notes=list(wall.notes)))
    return out


# --------------------------------------------------------------------------- #
# 5. endpoint welding
# --------------------------------------------------------------------------- #
def _weld_endpoints(walls: list[SketchWall], cfg: PipelineSettings) -> tuple[list[SketchWall], int]:
    """Union-find over all endpoints, then move each cluster to one point.

    Where a cluster contains exactly two non-parallel walls we place the node at
    their true line intersection rather than at the centroid. That is the
    difference between a corner that is 'close enough' and a corner that is
    mitred exactly where the two wall centrelines actually cross - which is what
    keeps room polygons square and areas accurate.
    """
    endpoints: list[Point] = []
    for wall in walls:
        endpoints.extend([wall.a, wall.b])

    n = len(endpoints)
    uf = UnionFind(n)
    radius = cfg.junction_weld_radius_px

    # Spatial hash keeps this O(n) rather than O(n^2) on plans with many walls.
    cell = max(1.0, radius)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, p in enumerate(endpoints):
        buckets[(int(p.x // cell), int(p.y // cell))].append(i)

    for i, p in enumerate(endpoints):
        cx, cy = int(p.x // cell), int(p.y // cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((cx + dx, cy + dy), ()):
                    if j > i and p.distance_to(endpoints[j]) <= radius:
                        uf.union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    positions: dict[int, Point] = {}
    for root, members in clusters.items():
        wall_indices = {m // 2 for m in members}
        target: Point | None = None
        if len(wall_indices) == 2:
            w1, w2 = (walls[i] for i in sorted(wall_indices))
            if undirected_angle_deg(w1.b - w1.a, w2.b - w2.a) > 20.0:
                target = line_intersection(w1.a, w1.b, w2.a, w2.b)
        if target is None:
            target = Point(
                x=sum(endpoints[m].x for m in members) / len(members),
                y=sum(endpoints[m].y for m in members) / len(members),
            )
        # A cluster whose intersection lands far outside the cluster means the
        # two walls are nearly parallel; fall back to the centroid.
        centroid = Point(
            x=sum(endpoints[m].x for m in members) / len(members),
            y=sum(endpoints[m].y for m in members) / len(members),
        )
        if target.distance_to(centroid) > 2.5 * radius:
            target = centroid
        positions[root] = target

    out: list[SketchWall] = []
    for i, wall in enumerate(walls):
        a = positions[uf.find(2 * i)]
        b = positions[uf.find(2 * i + 1)]
        out.append(SketchWall(a=a, b=b, thickness_px=wall.thickness_px,
                              confidence=wall.confidence, notes=list(wall.notes)))
    welded = sum(1 for members in clusters.values() if len(members) > 1)
    return out, welded


# --------------------------------------------------------------------------- #
# 6. T-junctions
# --------------------------------------------------------------------------- #
def _resolve_tee_junctions(
    walls: list[SketchWall], cfg: PipelineSettings
) -> tuple[list[SketchWall], int]:
    """Split a host wall wherever another wall's free end lands on its interior.

    Without this, a partition wall meeting an external wall leaves the external
    wall as one unbroken segment. The geometry looks fine, but the *graph* has no
    vertex there, so the two rooms either side of the partition trace back into
    a single loop and the room split is lost. IFC does not care, but the space
    boundaries and areas do.

    Iterated to a fixed point (bounded) because splitting one wall can create a
    new endpoint that lands on a third wall.
    """
    radius = cfg.junction_weld_radius_px
    splits = 0

    for _ in range(4):
        cut_points: dict[int, list[float]] = defaultdict(list)
        index = SegmentIndex([(w.a, w.b) for w in walls], cell=max(radius, 8.0))
        for i, wall in enumerate(walls):
            for endpoint in (wall.a, wall.b):
                for j in index.near_point(endpoint, radius):
                    if i == j:
                        continue
                    host = walls[j]
                    if undirected_angle_deg(wall.b - wall.a, host.b - host.a) < 20.0:
                        continue  # parallel-ish: an overlap, not a T
                    _foot, t, dist = project_point_on_segment(endpoint, host.a, host.b)
                    if dist > radius:
                        continue
                    along = t * host.length_px
                    # Ignore projections that land on the host's own endpoints -
                    # those are corners and were already welded.
                    if along < radius or (host.length_px - along) < radius:
                        continue
                    cut_points[j].append(t)

        if not cut_points:
            break

        new_walls: list[SketchWall] = []
        for j, wall in enumerate(walls):
            ts = sorted({0.0, 1.0, *(round(t, 6) for t in cut_points.get(j, []))})
            merged = [ts[0]]
            for t in ts[1:]:
                if (t - merged[-1]) * wall.length_px > radius:
                    merged.append(t)
            if merged[-1] < 1.0:
                merged[-1] = 1.0
            if len(merged) <= 2:
                new_walls.append(wall)
                continue
            for t0, t1 in zip(merged, merged[1:]):
                a = Point(x=wall.a.x + (wall.b.x - wall.a.x) * t0,
                          y=wall.a.y + (wall.b.y - wall.a.y) * t0)
                b = Point(x=wall.a.x + (wall.b.x - wall.a.x) * t1,
                          y=wall.a.y + (wall.b.y - wall.a.y) * t1)
                new_walls.append(SketchWall(a=a, b=b, thickness_px=wall.thickness_px,
                                            confidence=wall.confidence, notes=list(wall.notes)))
                splits += 1
        if len(new_walls) == len(walls):
            break
        walls = new_walls

    # Now pull the T-stem's free end exactly onto the host centreline so the
    # shared vertex is numerically identical on both sides.
    walls = _snap_free_ends_to_hosts(walls, cfg)
    return walls, splits


def _snap_free_ends_to_hosts(walls: list[SketchWall], cfg: PipelineSettings) -> list[SketchWall]:
    radius = cfg.junction_weld_radius_px
    index = SegmentIndex([(w.a, w.b) for w in walls], cell=max(radius, 8.0))
    out: list[SketchWall] = []
    for i, wall in enumerate(walls):
        a, b = wall.a, wall.b
        for which in ("a", "b"):
            point = a if which == "a" else b
            best: tuple[float, Point] | None = None
            for j in index.near_point(point, radius):
                if i == j:
                    continue
                host = walls[j]
                if undirected_angle_deg(wall.b - wall.a, host.b - host.a) < 20.0:
                    continue
                foot, _, dist = project_point_on_segment(point, host.a, host.b)
                if dist <= radius and (best is None or dist < best[0]):
                    best = (dist, foot)
            if best is not None and best[0] > 1e-9:
                if which == "a":
                    a = best[1]
                else:
                    b = best[1]
        out.append(SketchWall(a=a, b=b, thickness_px=wall.thickness_px,
                              confidence=wall.confidence, notes=list(wall.notes)))
    return out


# --------------------------------------------------------------------------- #
# 7-8. cleanup
# --------------------------------------------------------------------------- #
def _merge_collinear(walls: list[SketchWall], cfg: PipelineSettings) -> list[SketchWall]:
    """Rejoin walls split by step 2 that share a degree-2 node and a direction.

    Guarded on thickness: a 230 mm external wall running into a 115 mm partition
    in the same direction is a real material change and must stay two walls, or
    the IFC quantities are wrong.
    """
    key = lambda p: (round(p.x, 3), round(p.y, 3))  # noqa: E731
    incident: dict[tuple[float, float], list[int]] = defaultdict(list)
    for i, wall in enumerate(walls):
        incident[key(wall.a)].append(i)
        incident[key(wall.b)].append(i)

    merged_into: dict[int, int] = {}
    alive = {i: SketchWall(a=w.a, b=w.b, thickness_px=w.thickness_px,
                           confidence=w.confidence, notes=list(w.notes))
             for i, w in enumerate(walls)}

    for _node, indices in incident.items():
        live = [i for i in indices if i in alive and i not in merged_into]
        if len(live) != 2:
            continue
        i, j = live
        wi, wj = alive[i], alive[j]
        if undirected_angle_deg(wi.b - wi.a, wj.b - wj.a) > 2.0:
            continue
        if abs(wi.thickness_px - wj.thickness_px) > 0.30 * max(wi.thickness_px, wj.thickness_px):
            continue
        pts = [wi.a, wi.b, wj.a, wj.b]
        far = max(
            ((p, q) for idx, p in enumerate(pts) for q in pts[idx + 1:]),
            key=lambda pair: pair[0].distance_to(pair[1]),
        )
        length_i, length_j = wi.length_px, wj.length_px
        total = length_i + length_j or 1.0
        alive[i] = SketchWall(
            a=far[0], b=far[1],
            thickness_px=(wi.thickness_px * length_i + wj.thickness_px * length_j) / total,
            confidence=min(wi.confidence, wj.confidence),
            notes=list({*wi.notes, *wj.notes}),
        )
        merged_into[j] = i
        del alive[j]

    return [alive[i] for i in sorted(alive)]


def _drop_degenerate(walls: list[SketchWall], cfg: PipelineSettings) -> list[SketchWall]:
    """Remove zero-length walls and exact duplicates.

    Duplicates appear when welding collapses two parallel skeleton branches
    (which happens where a wall is thick enough that skeletonisation forks).
    """
    seen: set[tuple[float, float, float, float]] = set()
    out: list[SketchWall] = []
    for wall in walls:
        if wall.length_px < 1e-6:
            continue
        a = (round(wall.a.x, 2), round(wall.a.y, 2))
        b = (round(wall.b.x, 2), round(wall.b.y, 2))
        signature = (*a, *b) if a <= b else (*b, *a)
        if signature in seen:
            continue
        seen.add(signature)
        out.append(wall)
    return out


def _drop_isolated_stubs(
    walls: list[SketchWall], shape: tuple[int, ...], cfg: PipelineSettings
) -> tuple[list[SketchWall], int]:
    """Remove short segments that touch nothing.

    Bold text (a title block, a large room label) is drawn with a stroke wide
    enough to survive the thickness filter in stage 3, and each surviving glyph
    becomes a tiny disconnected wall. Real walls are part of a network: they
    share at least one endpoint with another wall, or they are long.

    Two independent tests, because either alone leaks:

    * **short and isolated** - under 3% of the image diagonal and touching
      nothing. Cannot bound a room even if it were real.
    * **thin and isolated** - under 60% of the plan's dominant wall thickness
      and under 10% of the diagonal. This is the one that catches a title block:
      a run of capitals merges into a segment long enough to pass the first test,
      but its stroke is nowhere near masonry thickness. Left in, it stretches the
      model's bounding box and drags every coordinate off the drawing.
    """
    if not walls:
        return walls, 0

    diagonal = math.hypot(float(shape[0]), float(shape[1]))
    modal_thickness = dominant_thickness_px(walls)
    radius = cfg.junction_weld_radius_px

    # Index endpoints once: "is this stub connected to anything?" is otherwise a
    # full scan per wall, which dominates on plans with a thousand segments.
    endpoints: list[Point] = []
    owner: list[int] = []
    for i, wall in enumerate(walls):
        endpoints.extend([wall.a, wall.b])
        owner.extend([i, i])
    raw_index = PointIndex(endpoints, radius)

    class _OwnerIndex:
        def query(self, p: Point, r: float) -> list[int]:
            return [owner[k] for k in raw_index.query(p, r)]

    endpoint_index = _OwnerIndex()

    kept: list[SketchWall] = []
    dropped = 0
    for i, wall in enumerate(walls):
        short = wall.length_px < 0.03 * diagonal
        thin = (
            wall.thickness_px < 0.6 * modal_thickness
            and wall.length_px < 0.10 * diagonal
        )
        if not (short or thin):
            kept.append(wall)
            continue
        connected = any(
            j != i
            and min(
                wall.a.distance_to(walls[j].a), wall.a.distance_to(walls[j].b),
                wall.b.distance_to(walls[j].a), wall.b.distance_to(walls[j].b),
            ) <= radius
            for j in set(endpoint_index.query(wall.a, radius))
            | set(endpoint_index.query(wall.b, radius))
        )
        if connected:
            kept.append(wall)
        else:
            dropped += 1
    return kept, dropped


def close_free_ends(
    walls: list[SketchWall],
    cfg: PipelineSettings,
    max_extend_px: float,
    outside_mask: np.ndarray | None = None,
) -> tuple[list[SketchWall], int, list[str]]:
    """Extend dangling wall ends along their own axis until they meet a wall.

    Why this is needed, and why morphology could not do it
    ------------------------------------------------------
    After opening detection, the wall network still has holes: a window the
    detector declined, a run broken by a symbol, a corner the poché filter
    rounded away. Any one hole lets the room flood escape to the page, and the
    room it was meant to bound is then discarded as "outside".

    Sealing that with a morphological close is a losing trade, measured: a close
    small enough to spare a 1.2 m toilet leaves the hall open, and one large
    enough to seal the hall swallows an outdoor staircase into the building. The
    two requirements are irreconcilable because a disk has no sense of direction.

    Extending free ends does have that sense. A wall in a building does not stop
    in mid-air - a free end is nearly always a detection failure - and extending
    it *along its own axis* can only ever close a gap that a wall was already
    pointing at. It cannot wander into a staircase, and it cannot fill a room,
    because it adds a line and not a disk. This is the "extend/trim" operation
    every CAD draughtsman uses by hand, and the same wall-graph closing step that
    raster-to-vector floor-plan pipelines apply after their segmentation stage.

    Doorways are bridged into openings *before* this runs, so a genuine doorway
    is no longer a free end and cannot be sealed shut by it.

    ``outside_mask`` is the decisive guard. Only a free end that is **reachable
    from the page border** - that is, one sitting on an actual leak path - is
    extended. An interior free end (a balcony parapet, a stub partition) is
    enclosed already, seals nothing, and is left exactly where the drawing put
    it. Without this test the step fired on well-formed plans too and cost three
    points of area accuracy on the regression set for no benefit; with it, the
    step is a no-op unless there is a hole to close.
    """
    if len(walls) < 2:
        return walls, 0, []

    radius = cfg.junction_weld_radius_px
    notes: list[str] = []
    extended = 0

    for _ in range(2):
        index = SegmentIndex([(w.a, w.b) for w in walls], cell=max(radius * 4, 16.0))
        changed = False

        for i, wall in enumerate(walls):
            direction = wall.direction
            for which in ("a", "b"):
                point = wall.a if which == "a" else wall.b
                # Outward along the wall's own axis.
                ray = direction * (-1.0 if which == "a" else 1.0)

                # Already meeting something? Then it is not a free end.
                touching = False
                for j in index.near_point(point, radius):
                    if j == i:
                        continue
                    if point_segment_distance(point, walls[j].a, walls[j].b) <= radius:
                        touching = True
                        break
                if touching:
                    continue

                # Only repair ends that are on a leak path.
                if outside_mask is not None:
                    xi, yi = int(round(point.x)), int(round(point.y))
                    h, w = outside_mask.shape[:2]
                    lo_y, hi_y = max(0, yi - 3), min(h, yi + 4)
                    lo_x, hi_x = max(0, xi - 3), min(w, xi + 4)
                    if lo_y >= hi_y or lo_x >= hi_x:
                        continue
                    if not outside_mask[lo_y:hi_y, lo_x:hi_x].any():
                        continue

                # Cast along the ray for the nearest wall it would hit.
                best_distance = None
                best_hit: Point | None = None
                probe_far = point + ray * max_extend_px
                for j in index.near_point(probe_far, max_extend_px):
                    if j == i:
                        continue
                    other = walls[j]
                    if undirected_angle_deg(wall.b - wall.a, other.b - other.a) < 20.0:
                        continue  # parallel: extending would never meet it squarely
                    hit = line_intersection(point, point + ray, other.a, other.b)
                    if hit is None:
                        continue
                    along = (hit - point).dot(ray)
                    if along <= 0.5 or along > max_extend_px:
                        continue  # behind us, or too far to be a detection failure
                    # The hit must land on the host segment, not on its extension.
                    _, t, distance = project_point_on_segment(hit, other.a, other.b)
                    if distance > radius or not (-0.02 <= t <= 1.02):
                        continue
                    if best_distance is None or along < best_distance:
                        best_distance, best_hit = along, hit

                if best_hit is None:
                    continue

                if which == "a":
                    walls[i] = SketchWall(a=best_hit, b=wall.b, thickness_px=wall.thickness_px,
                                          confidence=wall.confidence,
                                          notes=[*wall.notes, "free end extended to meet a wall"])
                else:
                    walls[i] = SketchWall(a=wall.a, b=best_hit, thickness_px=wall.thickness_px,
                                          confidence=wall.confidence,
                                          notes=[*wall.notes, "free end extended to meet a wall"])
                wall = walls[i]
                extended += 1
                changed = True

        if not changed:
            break

    if extended:
        notes.append(
            f"Extended {extended} dangling wall ends to meet a wall "
            f"(limit {max_extend_px:.0f}px), closing holes the opening detector left"
        )
    return walls, extended, notes


def dominant_thickness_px(walls: list[SketchWall]) -> float:
    if not walls:
        return 0.0
    weights = np.asarray([w.length_px for w in walls])
    values = np.asarray([w.thickness_px for w in walls])
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    if cumulative[-1] <= 0:
        return float(np.median(values))
    return float(values[int(np.searchsorted(cumulative, cumulative[-1] / 2.0))])


def wall_angle_histogram(walls: list[SketchWall]) -> dict[str, float]:
    """Diagnostic: how much wall length is orthogonal vs diagonal."""
    ortho = diagonal = 0.0
    for wall in walls:
        d = wall.b - wall.a
        ang = math.degrees(math.atan2(d.y, d.x)) % 90.0
        if ang <= 2.0 or ang >= 88.0:
            ortho += wall.length_px
        else:
            diagonal += wall.length_px
    total = ortho + diagonal or 1.0
    return {"orthogonal_fraction": ortho / total, "diagonal_fraction": diagonal / total}
