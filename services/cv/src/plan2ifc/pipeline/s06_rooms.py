"""Stage 6 - Rooms as closed regions, then names.

Rooms are not traced. They are what is left when you subtract the walls from the
building footprint, which means a room is a closed loop *by construction* -
there is no "did the loop close?" question to fail at, because a connected
component of free space is always bounded.

That is the whole trick, and it is why this stage is short. The work that makes
it possible happened in stages 4 and 5: welded junctions (no leaks through
corners) and bridged openings (no leaks through doorways).

Naming is a separate, lower-stakes problem, handled by
:mod:`plan2ifc.semantics.labeller`.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import Point, polygon_signed_area
from plan2ifc.geometry.primitives import (
    cluster_1d,
    point_in_polygon,
    point_segment_distance,
    rdp,
)
from plan2ifc.sketch import PlanSketch, SketchRoom


def extract_rooms(
    closed_wall_mask: np.ndarray,
    cfg: PipelineSettings,
    seal_px: float = 0.0,
    envelope_mask: np.ndarray | None = None,
    distance_map: np.ndarray | None = None,
) -> tuple[list[SketchRoom], np.ndarray, list[str]]:
    """Return rooms in pixel space plus the filled building footprint mask.

    ``envelope_mask`` is an optional, *thicker-only* version of the wall mask
    used to decide what is inside the building. Room boundaries are always cut
    from ``closed_wall_mask``, so this only affects inside-from-outside.
    """
    notes: list[str] = []

    if seal_px <= 0:
        seal_px = 0.02 * float(np.hypot(*closed_wall_mask.shape[:2]))
    footprint, footprint_note = building_footprint(
        envelope_mask if envelope_mask is not None else closed_wall_mask, seal_px
    )
    notes.append(footprint_note)
    if footprint is None:
        notes.append("No enclosing footprint found; cannot extract rooms")
        return [], np.zeros_like(closed_wall_mask), notes

    interior = cv2.bitwise_and(footprint, cv2.bitwise_not(closed_wall_mask))

    # A 1 px erosion/dilation pair removes the hairline links that survive where
    # two wall runs pass within a pixel of each other, which would otherwise
    # merge two rooms into one component.
    kernel = np.ones((3, 3), np.uint8)
    interior = cv2.morphologyEx(interior, cv2.MORPH_OPEN, kernel, iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats((interior > 0).astype(np.uint8), 4)
    rooms: list[SketchRoom] = []
    rejected_small = 0

    for index in range(1, count):
        area_px = int(stats[index, cv2.CC_STAT_AREA])
        if area_px < 40:
            rejected_small += 1
            continue
        component = (labels == index).astype(np.uint8) * 255
        # Dilate back by the amount the opening removed so the polygon sits on
        # the wall face rather than one pixel inside it.
        component = cv2.dilate(component, kernel, iterations=1)
        component = cv2.bitwise_and(component, interior)

        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        polygon = _contour_to_polygon(contour, cfg)
        if len(polygon) < 3:
            continue
        rooms.append(
            SketchRoom(polygon=polygon, area_px2=abs(polygon_signed_area(polygon)))
        )

    rooms = _snap_room_coordinates(rooms, cfg)
    notes.append(f"{len(rooms)} candidate regions ({rejected_small} below the pixel-area floor)")

    # Boundary thickness is measured on the raw ink, and samples that find *no*
    # ink are discarded rather than counted as zero. A room's perimeter includes
    # its own doorways and windows, which have no material in them at all;
    # scoring those as zero thickness dragged the median down and deleted a hall
    # with several wide openings - the room most obviously bounded by masonry was
    # the one the masonry test threw away. The question is not "how much of this
    # perimeter is solid" but "of the material that does bound it, how thick is
    # it".
    rooms, thin_note = reject_annotation_bounded(
        rooms, distance_map if distance_map is not None else cv2.distanceTransform(
            (closed_wall_mask > 0).astype(np.uint8), cv2.DIST_L2, 5
        ), cfg
    )
    if thin_note:
        notes.append(thin_note)

    return rooms, footprint, notes


def reject_stair_wells(sketch: PlanSketch, stairs: list) -> str:
    """Drop the regions a stair well floods as, and record the flights.

    The flights themselves were recognised in stage 3, from their treads, which
    is the only place the pattern is still legible. What survives to here is
    that the pocket the flight sits in is empty floor once its treads have been
    taken out, so it floods like a room and is then named like one - and, worse,
    the walls around it are kept for bounding it.
    """
    sketch.stairs = list(stairs)
    if not stairs:
        return ""

    def inside(room: SketchRoom) -> bool:
        # By overlapped area, not by centroid. A stairwell's region wraps around
        # the flight and out past the bottom of it, so its centroid can sit
        # outside every flight's box while the region is plainly the stair.
        x0 = min(p.x for p in room.polygon)
        y0 = min(p.y for p in room.polygon)
        x1 = max(p.x for p in room.polygon)
        y1 = max(p.y for p in room.polygon)
        area = max((x1 - x0) * (y1 - y0), 1.0)
        covered = 0.0
        for flight in stairs:
            fx0, fy0, fx1, fy1 = flight.bbox
            width = max(0.0, min(x1, fx1) - max(x0, fx0))
            height = max(0.0, min(y1, fy1) - max(y0, fy0))
            covered += width * height
        return covered / area >= 0.5

    before = len(sketch.rooms)
    sketch.rooms[:] = [room for room in sketch.rooms if not inside(room)]
    dropped = before - len(sketch.rooms)
    if not dropped:
        return ""
    return (
        f"Dropped {dropped} region(s) inside a staircase - a stair well is not a room, "
        "and a false room keeps the false walls that bound it alive"
    )


def block_stairs(mask: np.ndarray, stairs: list) -> tuple[np.ndarray, str]:
    """Add the flights to the mask the rooms are cut from.

    A staircase is solid in plan - you cannot walk through it - so the floor
    stops at it in exactly the way it stops at a wall, and a flood fill that does
    not know this walks straight through. It is not a wall and is not modelled as
    one: this only ever touches the mask the regions are cut from, so the flight
    obstructs the flood and appears in the model as the ``IfcStair`` it already
    was.

    It matters most where the flight sits in the *side* of a region rather than
    across it. ``Hard.pdf``'s central passage runs the full 28.4 m of the
    building and the stair bay opens off the middle of it, so the passage came
    back at 58 m2 against a drawn 42.7 - the extra being the staircase, flooded
    into the corridor and then named part of it. Neither dropping the region
    (the stair is a quarter of it) nor splitting it (the flight crosses nothing)
    applies; the flight is simply not floor.
    """
    if not stairs:
        return mask, ""
    blocked = mask.copy()
    for flight in stairs:
        x0, y0, x1, y1 = flight.bbox
        blocked[max(int(y0), 0) : int(y1) + 1, max(int(x0), 0) : int(x1) + 1] = 255
    return (
        blocked,
        f"{len(stairs)} staircase(s) blocked off before the rooms were cut - a "
        "flight is solid in plan, and the floor stops at it",
    )


def split_regions_at_stairs(sketch: PlanSketch, mm_per_px: float | None) -> str:
    """A region a staircase runs clean through is two spaces, not one.

    A stair is solid in plan. The floor on one side of it and the floor on the
    other are separate spaces, joined in the model only because the flood fill
    walked across the treads after they were removed - which is a property of
    the removal, not of the building.

    On ``medium.pdf`` the entrance lobby is one such region. The stair sits in
    it, and against the east wall beyond the stair there is a W.C. the drawing
    labels ``TOILET``: 650 mm wide, its only division from the lobby being the
    flight itself. The drawing gives it no wall - so no wall detector will ever
    find one - and the pipeline returned the lobby and the W.C. as a single
    22 m2 space with the staircase floating inside it.

    The stair is the divider, and the stair is already in the model as an
    ``IfcStair``. Cutting at its own edges asserts nothing that was not
    detected: it is the flight the treads were measured from, used as the
    obstruction it is.

    Only a flight that crosses the region **completely** splits it. One that
    stops short leaves the floor connected round the end of it, which is a
    stair in a hall rather than a stair between two spaces, and those really are
    one room.
    """
    if not sketch.stairs or not sketch.rooms or not mm_per_px:
        return ""

    min_side_px = 400.0 / mm_per_px  # narrower than this is a gap, not a space
    produced: list[SketchRoom] = []
    split = 0

    for room in sketch.rooms:
        rx0, ry0, rx1, ry1 = room.bbox()
        pieces: list[tuple[float, float, float, float]] | None = None
        for flight in sketch.stairs:
            fx0, fy0, fx1, fy1 = flight.bbox
            spans_y = fy0 <= ry0 + min_side_px and fy1 >= ry1 - min_side_px
            spans_x = fx0 <= rx0 + min_side_px and fx1 >= rx1 - min_side_px
            if spans_y and fx0 - rx0 > min_side_px and rx1 - fx1 > min_side_px:
                pieces = [(rx0, ry0, fx0, ry1), (fx1, ry0, rx1, ry1)]
            elif spans_x and fy0 - ry0 > min_side_px and ry1 - fy1 > min_side_px:
                pieces = [(rx0, ry0, rx1, fy0), (rx0, fy1, rx1, ry1)]
            if pieces:
                break

        if pieces is None:
            produced.append(room)
            continue

        split += 1
        # Read off before writing any of it back. The first piece *is* the
        # original region - reusing it keeps whatever else was attached to it -
        # so filling in its tokens overwrites the list the second piece is about
        # to be filtered from, and the second piece comes out empty. Which is
        # the piece with the label in it.
        original_tokens = list(room.tokens)
        original_notes = list(room.notes)
        for index, (x0, y0, x1, y1) in enumerate(pieces):
            part = room if index == 0 else SketchRoom(polygon=[], area_px2=0.0)
            part.polygon = [
                Point(x=x0, y=y0), Point(x=x1, y=y0),
                Point(x=x1, y=y1), Point(x=x0, y=y1),
            ]
            part.area_px2 = (x1 - x0) * (y1 - y0)
            part.tokens = [
                t for t in original_tokens
                if x0 <= t.centre.x <= x1 and y0 <= t.centre.y <= y1
            ]
            part.notes = [
                *original_notes,
                "a staircase crosses this region from side to side; the floor "
                "either side of a flight is two spaces, and the flood fill "
                "joined them only because the treads had been taken out",
            ]
            produced.append(part)

    if not split:
        return ""
    sketch.rooms[:] = produced
    return (
        f"Split {split} region(s) a staircase runs clean through - the floor on "
        "either side of a flight is not one room"
    )


def reject_annotation_bounded(
    rooms: list[SketchRoom], distance_map: np.ndarray, cfg: PipelineSettings
) -> tuple[list[SketchRoom], str]:
    """Drop regions whose boundary is annotation rather than masonry.

    A closed region is not automatically a room. On a real drawing, plenty of
    things enclose space without being a building: a staircase drawn outside the
    plan, the box formed by a dimension chain and its extension lines, a window
    schedule, a title block, a section marker. Each of those is a genuine closed
    loop of ink, and the free-space extractor cannot tell them from a bedroom -
    it only knows the loop closed.

    What separates them is **what the boundary is made of**. A room is bounded by
    masonry: 115 mm partitions and 230 mm external walls. A stair pocket is
    bounded by 50 mm rails; a dimension box by hairlines. Sampling the distance
    transform around each region's boundary measures exactly that, and the two
    populations are far apart - roughly 13-30 px of half-width for masonry
    against 3 px for annotation on a typical sheet.

    This is what stops annotation geometry from becoming rooms, and with it the
    stray wall slabs those false rooms used to justify: a wall is kept because it
    bounds a room, so a false room keeps false walls alive.
    """
    if not rooms:
        return rooms, ""

    height, width = distance_map.shape[:2]

    def boundary_thickness(room: SketchRoom) -> float:
        samples: list[float] = []
        polygon = room.polygon
        for i, a in enumerate(polygon):
            b = polygon[(i + 1) % len(polygon)]
            length = a.distance_to(b)
            if length < 2:
                continue
            steps = max(2, int(length / 6))
            direction = (b - a).normalised()
            normal = direction.perp()
            for k in range(1, steps):
                t = k / steps
                base = Point(x=a.x + (b.x - a.x) * t, y=a.y + (b.y - a.y) * t)
                # Probe just *outside* the polygon edge, where the bounding
                # material lives.
                best = 0.0
                for offset in (2.0, 4.0, 7.0, -2.0, -4.0, -7.0):
                    probe = base + normal * offset
                    xi, yi = int(round(probe.x)), int(round(probe.y))
                    if 0 <= yi < height and 0 <= xi < width:
                        best = max(best, float(distance_map[yi, xi]))
                if best > 0.0:
                    samples.append(best)
        if not samples:
            return 0.0
        return float(np.median(samples))

    measured = [(room, boundary_thickness(room)) for room in rooms]
    solid = [t for _, t in measured if t > 0]
    if not solid:
        return rooms, ""

    # Compare against the drawing's own masonry, not an absolute pixel count, so
    # this works at any resolution.
    reference = float(np.median(solid))
    floor = max(1.5, reference * cfg.min_room_boundary_thickness_ratio)

    kept = [room for room, thickness in measured if thickness >= floor]
    dropped = len(rooms) - len(kept)

    # Never prune most of the plan on this test alone.
    if dropped and dropped < len(rooms) * 0.6:
        return kept, (
            f"Dropped {dropped} regions bounded by annotation rather than masonry "
            f"(boundary under {floor:.1f}px against a {reference:.1f}px reference) - "
            "stair pockets, dimension boxes, schedules"
        )
    return rooms, ""


def reject_open_passages(
    rooms: list[SketchRoom],
    wall_mask: np.ndarray,
    closed_wall_mask: np.ndarray,
    cfg: PipelineSettings,
) -> tuple[list[SketchRoom], str]:
    """Drop regions that are circulation space rather than rooms.

    The flood extractor cuts a region wherever the mask encloses one, and the
    mask is closed at every *opening* as well as every wall - it has to be, or
    the whole flat is one space. So the passage between rooms comes back looking
    exactly like a room: closed, plausibly sized, reasonably compact.

    **Area cannot separate them.** On simple.pdf the passage is 1.52 m2 and the
    Pooja Room beside it is 1.26 m2; any floor that rejects the passage rejects
    a real room the drawing names and dimensions.

    What separates them is what a room *is*: enclosure. A room is masonry with a
    door in it, so its widest unbroken opening is a doorway - small against the
    room. A passage is not entered, it is simply *open* along a whole side, so
    its widest opening is the size of the passage itself. Measuring the longest
    run of boundary that lies on bridged opening rather than wall, against the
    region's own ``sqrt(area)``, puts the two populations in different places
    and keeps working at any scale, because the ratio is dimensionless:

    ======================  =======  ============  =====
    region                  area m2  widest open   ratio
    ======================  =======  ============  =====
    Kitchen                    7.37       892 mm    0.33
    Master Bedroom            10.71      1318 mm    0.40
    Hall                      27.65      2609 mm    0.50
    Toilet 2                   2.41       835 mm    0.54
    Pooja Room                 1.27       726 mm    0.64
    **the passage**            1.52      1145 mm    **0.93**
    ======================  =======  ============  =====

    Note the Hall: its widest opening is 2.6 m, twice the passage's, and it is
    still obviously a room. An absolute width threshold gets that backwards -
    the ratio is doing the work.

    A named region is never dropped. A printed room name is the drawing stating
    that this is a room, and the same authority that lets a ``D`` tag overrule
    the ink applies here.
    """
    if not rooms:
        return rooms, ""

    bridged = (closed_wall_mask > 0) & (wall_mask == 0)
    height, width = wall_mask.shape[:2]

    def widest_open_span(room: SketchRoom) -> float:
        """Longest contiguous run of boundary bounded by opening, not masonry."""
        open_flags: list[bool] = []
        lengths: list[float] = []
        polygon = room.polygon
        for i, a in enumerate(polygon):
            b = polygon[(i + 1) % len(polygon)]
            edge = a.distance_to(b)
            if edge < 2:
                continue
            steps = max(2, int(edge / 3))
            normal = (b - a).normalised().perp()
            for k in range(steps):
                t = (k + 0.5) / steps
                base = Point(x=a.x + (b.x - a.x) * t, y=a.y + (b.y - a.y) * t)
                on_wall = on_bridge = False
                for offset in (2.0, 4.0, 7.0, 10.0, -2.0, -4.0, -7.0, -10.0):
                    probe = base + normal * offset
                    xi, yi = int(round(probe.x)), int(round(probe.y))
                    if 0 <= yi < height and 0 <= xi < width:
                        if wall_mask[yi, xi] > 0:
                            on_wall = True
                        elif bridged[yi, xi]:
                            on_bridge = True
                # Masonry anywhere in the probe wins: a reveal is wall.
                open_flags.append(on_bridge and not on_wall)
                lengths.append(edge / steps)

        if not open_flags:
            return 0.0
        # Twice round, so a run that straddles the polygon's closing edge is
        # measured whole rather than as two shorter ones.
        perimeter = sum(lengths)
        longest = run = 0.0
        for i in range(2 * len(open_flags)):
            run = run + lengths[i % len(lengths)] if open_flags[i % len(open_flags)] else 0.0
            longest = max(longest, run)
        return min(longest, perimeter)

    kept: list[SketchRoom] = []
    dropped = 0
    for room in rooms:
        area = abs(polygon_signed_area(room.polygon))
        named = bool(room_tokens_text(room))
        if area <= 0 or named:
            kept.append(room)
            continue
        if widest_open_span(room) > cfg.max_room_open_span_ratio * math.sqrt(area):
            dropped += 1
            continue
        kept.append(room)

    # Never prune most of the plan on this test alone - the same guard the
    # annotation-boundary test carries, for the same reason.
    if dropped and dropped < len(rooms) * 0.6:
        return kept, (
            f"Dropped {dropped} unnamed regions open along a whole side rather than "
            "entered through a door - passage and circulation space, not rooms"
        )
    return rooms, ""


def outside_region(closed_wall_mask: np.ndarray) -> np.ndarray:
    """Background reachable from the page border - i.e. genuinely outdoors.

    Used to tell a wall end that is leaking from one that is merely free.
    """
    padded = cv2.copyMakeBorder(closed_wall_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = (padded == 0).astype(np.uint8) * 255
    flood_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 128)
    return (flood[1:-1, 1:-1] == 128).astype(np.uint8) * 255


def building_footprint(
    closed_wall_mask: np.ndarray, seal_px: float
) -> tuple[np.ndarray | None, str]:
    """Everything enclosed by the wall network, by sealing then flooding.

    The previous approach - fill the largest external contour - assumed the
    outline was closed. On a real plan it never is: every window the opening
    detector missed is a hole in the external wall, and ``findContours`` happily
    walks straight through one, so the "footprint" came back as a fragment. On
    the first real plan it covered 13% of the page and three quarters of the
    rooms simply vanished.

    Sealing and flooding is robust to that:

    1. **Seal** with a closing whose radius exceeds the widest opening, so every
       doorway and window is temporarily bricked up. The radius is derived from
       the openings actually detected rather than guessed.
    2. **Flood the background inward from the page border.** Whatever the flood
       cannot reach is inside the building - which is exact for any shape,
       concave or not, and needs no contour tracing.
    3. Keep the largest such region, dropping detached islands (a title block
       box, a north-arrow circle).

    The sealed mask is used *only* to decide inside-from-outside. Room boundaries
    are then cut from the original unsealed mask, so no room inherits the fake
    thickness the closing added.
    """
    height, width = closed_wall_mask.shape[:2]
    seal = max(3, int(round(seal_px)))

    sealed = cv2.morphologyEx(
        closed_wall_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seal + 1, 2 * seal + 1)),
    )

    # Pad by one pixel of guaranteed background so the flood always has a seed
    # even when the drawing runs to the edge of the page.
    padded = cv2.copyMakeBorder(sealed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = (padded == 0).astype(np.uint8) * 255
    flood_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 128)
    outside = (flood[1:-1, 1:-1] == 128)

    enclosed = (~outside).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed, 8)
    if count <= 1:
        return None, "Nothing is enclosed by the wall network"

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    footprint = ((labels == largest) * 255).astype(np.uint8)
    fraction = float((footprint > 0).sum()) / float(height * width)

    islands = int((stats[1:, cv2.CC_STAT_AREA] >= 0.05 * stats[largest, cv2.CC_STAT_AREA]).sum()) - 1
    note = (
        f"Footprint sealed at {seal}px covers {fraction:.0%} of the page"
        + (f"; ignored {islands} detached enclosed regions" if islands > 0 else "")
    )
    return footprint, note


def _building_footprint(closed_wall_mask: np.ndarray) -> np.ndarray | None:
    """Largest filled outer contour of the wall network.

    Filling the *outer* contour and not the whole mask is what separates
    "inside the flat" from "the page around it", which is what stops the
    background from becoming a 400 m2 living room.

    The fallback matters as much as the main path. If any external wall is still
    broken - an undetected opening, a wall that ran off the edge of a photo - the
    largest external contour is a single wall run rather than the building
    outline, and the footprint silently collapses to a sliver. So the result is
    sanity-checked against the wall mask's own bounding box, and if it fails we
    retry on a heavily closed copy, which bridges whatever gap was left.
    """
    filled = _fill_outer_contour(closed_wall_mask)
    envelope = _mask_bbox_area(closed_wall_mask)
    if filled is not None and envelope > 0 and float((filled > 0).sum()) >= 0.5 * envelope:
        return filled

    # Retry: close by roughly a doorway's width so a missed opening cannot break
    # the outline. Only used to establish the *envelope*; room boundaries still
    # come from the un-closed mask.
    span = int(max(closed_wall_mask.shape[:2]) * 0.06) | 1
    closed = cv2.morphologyEx(
        closed_wall_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (span, span)),
    )
    retried = _fill_outer_contour(closed)
    if retried is None:
        return filled
    return retried


def _fill_outer_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    outer = max(contours, key=cv2.contourArea)
    if cv2.contourArea(outer) < 500:
        return None
    filled = np.zeros(mask.shape[:2], dtype=np.uint8)
    cv2.drawContours(filled, [outer], -1, 255, thickness=cv2.FILLED)
    return filled


def _mask_bbox_area(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0.0
    return float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))


def _contour_to_polygon(contour: np.ndarray, cfg: PipelineSettings) -> list[Point]:
    epsilon = cfg.room_polygon_epsilon_px
    approx = cv2.approxPolyDP(contour, epsilon, closed=True)
    points = [Point(x=float(p[0][0]), y=float(p[0][1])) for p in approx]
    if len(points) > 3:
        points = rdp(points + [points[0]], epsilon)[:-1]
    return points


def _snap_room_coordinates(rooms: list[SketchRoom], cfg: PipelineSettings) -> list[SketchRoom]:
    """Share x/y coordinates across *all* rooms, not just within one room.

    Two rooms either side of a partition should report the same wall face
    coordinate. Clustering globally makes their areas add up to the footprint
    instead of drifting by a pixel each, which is what keeps the total-area check
    in stage 10 meaningful.
    """
    if not rooms:
        return rooms
    tol = cfg.coord_cluster_tolerance_px
    xs = [p.x for room in rooms for p in room.polygon]
    ys = [p.y for room in rooms for p in room.polygon]
    xmap = cluster_1d(xs, tol)
    ymap = cluster_1d(ys, tol)

    out: list[SketchRoom] = []
    for room in rooms:
        snapped = [Point(x=xmap.get(p.x, p.x), y=ymap.get(p.y, p.y)) for p in room.polygon]
        deduped: list[Point] = []
        for p in snapped:
            if not deduped or p.distance_to(deduped[-1]) > 0.5:
                deduped.append(p)
        if len(deduped) > 2 and deduped[0].distance_to(deduped[-1]) < 0.5:
            deduped.pop()
        if len(deduped) < 3:
            continue
        out.append(
            SketchRoom(
                polygon=deduped,
                area_px2=abs(polygon_signed_area(deduped)),
                tokens=list(room.tokens),
                dimension=room.dimension,
                name=room.name,
                notes=list(room.notes),
            )
        )
    return out


# --------------------------------------------------------------------------- #
def assign_text_to_rooms(sketch: PlanSketch) -> list[str]:
    """Attach every OCR token and dimension string to the room that contains it.

    Containment first, not nearest-neighbour: a label printed just outside a
    small toilet belongs to nothing, and guessing would put "TOILET" on the
    adjacent bedroom.

    But pure containment is too strict on real plans, where a label routinely
    sits *on* the wall it names ("TOILET" printed across the partition of a 1.2 m
    W.C., which is too narrow to hold the word). So a token that lands in no room
    is offered to the nearest room whose boundary it is practically touching -
    within a fraction of that room's own size, so a title-block line 300 mm
    outside the building still belongs to nothing.
    """
    notes: list[str] = []
    for room in sketch.rooms:
        room.tokens = []
        room.dimension = None

    if not sketch.rooms:
        return ["No rooms to attach text to"]

    contained = orphaned = adopted = 0
    for token in sketch.tokens:
        room = _room_containing(sketch.rooms, token.centre)
        if room is not None:
            room.tokens.append(token)
            contained += 1
            continue
        room = _nearest_room(sketch.rooms, token.centre)
        if room is not None:
            room.tokens.append(token)
            adopted += 1
        else:
            orphaned += 1

    for dimension in sketch.dimensions:
        best = _room_containing(sketch.rooms, dimension.token.centre)
        if best is None:
            best = _nearest_room(sketch.rooms, dimension.token.centre)
        if best is None:
            continue
        # If a room already has a dimension string, keep the one with the
        # higher OCR confidence - duplicates come from the merged-token pass.
        if best.dimension is None or dimension.token.confidence > best.dimension.token.confidence:
            best.dimension = dimension

    matched = sum(1 for r in sketch.rooms if r.dimension is not None)
    notes.append(
        f"Text assigned: {contained} tokens inside a room, {adopted} adopted from a "
        f"boundary, {orphaned} left unassigned; {matched}/{len(sketch.rooms)} rooms "
        "have a printed dimension"
    )
    return notes


def _room_containing(rooms: list[SketchRoom], point: Point) -> SketchRoom | None:
    for room in rooms:
        if point_in_polygon(point, room.polygon):
            return room
    return None


def _nearest_room(rooms: list[SketchRoom], point: Point) -> SketchRoom | None:
    """Nearest room whose boundary the point is practically touching.

    The tolerance scales with the room, not with the page: a label may sit on the
    wall of a small toilet, but a note in the margin belongs to no room however
    close the nearest one happens to be.
    """
    best: SketchRoom | None = None
    best_distance = float("inf")
    for room in rooms:
        distance = min(
            point_segment_distance(point, room.polygon[i], room.polygon[(i + 1) % len(room.polygon)])
            for i in range(len(room.polygon))
        )
        x0, y0, x1, y1 = room.bbox()
        tolerance = 0.18 * min(x1 - x0, y1 - y0)
        if distance <= tolerance and distance < best_distance:
            best, best_distance = room, distance
    return best


def room_tokens_text(room: SketchRoom) -> list[str]:
    return [t.text for t in room.tokens]


def filter_rooms_by_area(
    rooms: list[SketchRoom], mm_per_px: float, cfg: PipelineSettings
) -> tuple[list[SketchRoom], list[str]]:
    """Drop regions that are not rooms once we finally know the scale.

    Runs after calibration, deliberately: before we know mm/px there is no way
    to tell a 1.2 m2 W.C. from a 0.02 m2 gap between two wall runs.
    """
    notes: list[str] = []
    keep: list[SketchRoom] = []
    too_small = too_big = 0
    for room in rooms:
        area_m2 = room.area_px2 * (mm_per_px ** 2) / 1_000_000.0
        if area_m2 < cfg.min_room_area_m2:
            too_small += 1
            continue
        if area_m2 > cfg.max_room_area_m2:
            too_big += 1
            room.notes.append(
                f"Region of {area_m2:.1f} m2 exceeds the {cfg.max_room_area_m2} m2 ceiling; "
                "probably unclosed walls letting two rooms merge"
            )
            keep.append(room)
            continue
        keep.append(room)
    if too_small:
        notes.append(f"Dropped {too_small} regions under {cfg.min_room_area_m2} m2 (cavities/noise)")
    if too_big:
        notes.append(f"{too_big} regions exceed {cfg.max_room_area_m2} m2 and are flagged for review")
    return keep, notes
