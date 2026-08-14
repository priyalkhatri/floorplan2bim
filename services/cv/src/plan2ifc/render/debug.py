"""Per-stage debug renders.

"Ability to debug visually - you render intermediate output rather than guessing
from logs" is in the brief's must-have list, so this is not a nicety. Every run
writes a numbered PNG per stage into the job directory, and the API serves them.
When a conversion goes wrong the question is always *which stage* went wrong, and
these images answer it in one glance:

* ``01_source``    - what we actually loaded (catches the wrong PDF page)
* ``02_ink``       - binarisation (catches over/under-thresholding)
* ``03_walls``     - the thickness filter (catches phantom walls immediately)
* ``04_topology``  - centrelines and junctions (catches unwelded corners)
* ``05_openings``  - gaps and their classification (catches doors read as windows)
* ``06_rooms``     - the closed regions and their labels (catches leaks)
* ``09_model``     - the final model drawn back over the source image
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from plan2ifc.domain import BuildingModel, Point
from plan2ifc.sketch import PlanSketch

# BGR. Chosen to stay distinguishable when printed greyscale.
COLOUR_WALL = (60, 180, 75)
COLOUR_WALL_LOW = (0, 165, 255)
COLOUR_JUNCTION = (255, 80, 40)
COLOUR_DOOR = (0, 0, 220)
COLOUR_WINDOW = (220, 140, 0)
COLOUR_ROOM = (200, 120, 255)
COLOUR_TEXT = (20, 20, 20)


def render_source(image_bgr: np.ndarray) -> np.ndarray:
    return image_bgr.copy()


def render_mask(mask: np.ndarray, tint: tuple[int, int, int] = (40, 40, 40)) -> np.ndarray:
    canvas = np.full((*mask.shape[:2], 3), 255, dtype=np.uint8)
    canvas[mask > 0] = tint
    return canvas


def render_walls(ink_mask: np.ndarray, wall_mask: np.ndarray) -> np.ndarray:
    """Wall poche in green over the rejected ink in grey - the phantom-wall check."""
    canvas = np.full((*ink_mask.shape[:2], 3), 255, dtype=np.uint8)
    canvas[ink_mask > 0] = (205, 205, 205)
    canvas[wall_mask > 0] = COLOUR_WALL
    return canvas


def render_topology(sketch: PlanSketch, base: np.ndarray | None = None) -> np.ndarray:
    """Centrelines, thickness bands and welded junctions."""
    canvas = _base_canvas(sketch, base)
    for wall in sketch.walls:
        colour = COLOUR_WALL if wall.confidence >= 0.6 else COLOUR_WALL_LOW
        half = max(1, int(wall.thickness_px / 2))
        normal = wall.direction.perp()
        band = np.array(
            [
                (wall.a + normal * half).as_tuple(),
                (wall.b + normal * half).as_tuple(),
                (wall.b - normal * half).as_tuple(),
                (wall.a - normal * half).as_tuple(),
            ],
            dtype=np.int32,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [band], colour)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
        cv2.line(canvas, _pt(wall.a), _pt(wall.b), colour, 2, cv2.LINE_AA)

    # Junctions: any coordinate shared by two or more endpoints.
    counts: dict[tuple[int, int], int] = {}
    for wall in sketch.walls:
        for endpoint in (wall.a, wall.b):
            key = (round(endpoint.x, 1), round(endpoint.y, 1))
            counts[key] = counts.get(key, 0) + 1
    for (x, y), count in counts.items():
        if count >= 2:
            cv2.circle(canvas, (int(x), int(y)), 5, COLOUR_JUNCTION, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (int(x), int(y)), 4, (0, 0, 255), 1, cv2.LINE_AA)
    return canvas


def render_openings(sketch: PlanSketch, base: np.ndarray | None = None) -> np.ndarray:
    canvas = _base_canvas(sketch, base)
    for wall in sketch.walls:
        cv2.line(canvas, _pt(wall.a), _pt(wall.b), (190, 190, 190), 1, cv2.LINE_AA)
    for opening in sketch.openings:
        wall = sketch.walls[opening.wall_index]
        direction = wall.direction
        normal = direction.perp()
        centre = wall.a + direction * opening.centre_along_px
        half = opening.width_px / 2.0
        thick = max(2.0, wall.thickness_px / 2.0 + 2.0)
        colour = COLOUR_DOOR if opening.kind == "door" else COLOUR_WINDOW
        box = np.array(
            [
                (centre + direction * half + normal * thick).as_tuple(),
                (centre + direction * half - normal * thick).as_tuple(),
                (centre - direction * half - normal * thick).as_tuple(),
                (centre - direction * half + normal * thick).as_tuple(),
            ],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [box], True, colour, 2, cv2.LINE_AA)
        _label(
            canvas,
            f"{opening.kind[0].upper()} {opening.confidence:.0%}",
            (int(centre.x) + 6, int(centre.y) - 6),
            colour,
        )
    return canvas


def render_rooms(sketch: PlanSketch, base: np.ndarray | None = None) -> np.ndarray:
    canvas = _base_canvas(sketch, base)
    overlay = canvas.copy()
    for index, room in enumerate(sketch.rooms):
        polygon = np.array([p.as_tuple() for p in room.polygon], dtype=np.int32)
        shade = _palette(index)
        cv2.fillPoly(overlay, [polygon], shade)
        cv2.polylines(canvas, [polygon], True, COLOUR_ROOM, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0, canvas)

    for room in sketch.rooms:
        x0, y0, x1, y1 = room.bbox()
        centre = (int((x0 + x1) / 2) - 40, int((y0 + y1) / 2))
        text = room.name or "?"
        if room.dimension:
            text += f"  [{room.dimension.raw}]"
        _label(canvas, text, centre, COLOUR_TEXT)
    return canvas


def render_model(model: BuildingModel, base: np.ndarray) -> np.ndarray:
    """Final model drawn back onto the source image using the inverse transform.

    This is the single most useful image in the set, because it is the only one
    where a human can compare *what we will export* against *what was drawn*.
    """
    canvas = base.copy()
    a, b, tx, c, d, ty = model.image_to_model
    # Invert the 2x3 affine to map model mm back into image px.
    det = a * d - b * c
    if abs(det) < 1e-12:
        return canvas
    ia, ib = d / det, -b / det
    ic, idd = -c / det, a / det
    itx = -(ia * tx + ib * ty)
    ity = -(ic * tx + idd * ty)

    def to_px(p: Point) -> tuple[int, int]:
        return (int(ia * p.x + ib * p.y + itx), int(ic * p.x + idd * p.y + ity))

    for space in model.spaces:
        polygon = np.array([to_px(p) for p in space.polygon], dtype=np.int32)
        cv2.polylines(canvas, [polygon], True, COLOUR_ROOM, 2, cv2.LINE_AA)
        centroid = to_px(space.centroid)
        _label(canvas, f"{space.name} {space.area_m2:.1f}m2", (centroid[0] - 45, centroid[1]), COLOUR_TEXT)

    for wall in model.walls:
        colour = COLOUR_WALL if wall.confidence >= 0.6 else COLOUR_WALL_LOW
        cv2.line(canvas, to_px(wall.start), to_px(wall.end), colour, 3, cv2.LINE_AA)

    for opening in model.openings:
        wall = model.wall_by_id(opening.wall_id)
        if wall is None:
            continue
        centre = wall.point_at(opening.distance_along_mm)
        colour = COLOUR_DOOR if opening.kind == "door" else COLOUR_WINDOW
        cv2.circle(canvas, to_px(centre), 6, colour, -1, cv2.LINE_AA)
    return canvas


# --------------------------------------------------------------------------- #
def write_all(
    directory: Path,
    image_bgr: np.ndarray,
    sketch: PlanSketch,
    model: BuildingModel | None,
) -> list[str]:
    """Write every debug image and return the filenames written."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def save(name: str, image: np.ndarray) -> None:
        cv2.imwrite(str(directory / name), image)
        written.append(name)

    save("01_source.png", render_source(image_bgr))
    if sketch.ink_mask is not None:
        save("02_ink.png", render_mask(sketch.ink_mask))
    if sketch.ink_mask is not None and sketch.wall_mask is not None:
        save("03_walls.png", render_walls(sketch.ink_mask, sketch.wall_mask))
    save("04_topology.png", render_topology(sketch))
    save("05_openings.png", render_openings(sketch))
    save("06_rooms.png", render_rooms(sketch))
    if model is not None:
        save("09_model.png", render_model(model, image_bgr))
    return written


def _base_canvas(sketch: PlanSketch, base: np.ndarray | None) -> np.ndarray:
    if base is not None:
        canvas = base.copy()
        return cv2.addWeighted(canvas, 0.35, np.full_like(canvas, 255), 0.65, 0)
    canvas = np.full((sketch.height, sketch.width, 3), 255, dtype=np.uint8)
    if sketch.ink_mask is not None:
        canvas[sketch.ink_mask > 0] = (225, 225, 225)
    return canvas


def _pt(p: Point) -> tuple[int, int]:
    return (int(round(p.x)), int(round(p.y)))


def _label(canvas: np.ndarray, text: str, org: tuple[int, int], colour) -> None:
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)


def _palette(index: int) -> tuple[int, int, int]:
    """Deterministic, well-separated fill colours via the golden-angle hue walk."""
    hue = int((index * 137.508) % 180)
    hsv = np.uint8([[[hue, 120, 245]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))
