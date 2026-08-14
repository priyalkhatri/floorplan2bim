"""Synthetic Indian residential plans with exact ground truth.

Why generate plans at all when the target is real brochure scans? Because the
brief asks for the evaluation harness *before* the model, and a harness needs
ground truth. Hand-annotating real plans is slow and is itself error-prone; a
generator gives a hundred scored plans on day one, with wall centrelines, room
areas and opening positions known to the millimetre.

These plans are drawn to Indian residential convention deliberately:

* 230 mm external / 115 mm internal masonry
* door swings as quarter-circle arcs with a leaf line
* windows as a pair of thin lines spanning the reveal
* room labels with dimensions in feet-inches *and* metric variants, because both
  appear on real brochures and the OCR parser must handle both
* dimension chains outside the envelope with tick marks
* furniture blocks - which are drawn thin, and which the wall detector must
  therefore reject. They are here as adversarial content, not decoration.

The generator also produces degraded variants (rotation, JPEG noise, low DPI,
blur) so the harness can measure how gracefully the pipeline falls over, which
is the "degrades gracefully" row of the brief's scorecard.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

MM_PER_FOOT = 304.8


@dataclass
class GtWall:
    x1: float
    y1: float
    x2: float
    y2: float
    thickness_mm: float


@dataclass
class GtOpening:
    wall_index: int
    kind: str
    distance_along_mm: float
    width_mm: float


@dataclass
class GtRoom:
    name: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area_m2(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0) / 1_000_000.0


@dataclass
class GtStorey:
    """One level's truth. The geometry is the plan's - every storey is the same
    plate - so what is asserted here is the *level*: its name, where its datum
    sits, and that it was drawn rather than assumed."""

    name: str
    elevation_mm: float
    source: str = "plate"


@dataclass
class GroundTruth:
    name: str
    mm_per_px: float
    image_size: tuple[int, int]
    walls: list[GtWall]
    openings: list[GtOpening]
    rooms: list[GtRoom]
    notes: list[str] = field(default_factory=list)
    storeys: list[GtStorey] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "mm_per_px": self.mm_per_px,
            "image_size": list(self.image_size),
            "walls": [asdict(w) for w in self.walls],
            "openings": [asdict(o) for o in self.openings],
            "rooms": [{**asdict(r), "area_m2": round(r.area_m2, 4)} for r in self.rooms],
            "total_area_m2": round(sum(r.area_m2 for r in self.rooms), 4),
            "storeys": [asdict(s) for s in self.storeys] or [asdict(GtStorey("Ground Floor", 0.0))],
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# Plan definitions (centreline geometry in millimetres)
# --------------------------------------------------------------------------- #
EXT = 230.0
INT = 115.0


def plan_2bhk() -> tuple[list[GtWall], list[GtOpening], list[GtRoom]]:
    """A 73 m2 2 BHK: two bedrooms, living, kitchen, toilet, passage, balcony."""
    walls = [
        GtWall(0, 0, 10000, 0, EXT),          # 0  south external
        GtWall(10000, 0, 10000, 8000, EXT),   # 1  east external
        GtWall(10000, 8000, 0, 8000, EXT),    # 2  north external
        GtWall(0, 8000, 0, 0, EXT),           # 3  west external
        GtWall(3800, 0, 3800, 8000, INT),     # 4  main spine
        GtWall(0, 3600, 3800, 3600, INT),     # 5  bedroom 1 / passage band
        GtWall(0, 5000, 3800, 5000, INT),     # 6  passage band / bedroom 2
        GtWall(1900, 3600, 1900, 5000, INT),  # 7  toilet / passage
        GtWall(3800, 5000, 10000, 5000, INT), # 8  living / kitchen band
        GtWall(6800, 5000, 6800, 8000, INT),  # 9  kitchen / balcony
    ]
    openings = [
        GtOpening(0, "door", 8000, 1050),     # main entrance
        GtOpening(5, "door", 2800, 900),      # bedroom 1
        GtOpening(6, "door", 2800, 900),      # bedroom 2
        GtOpening(7, "door", 700, 750),       # toilet
        GtOpening(4, "door", 4300, 900),      # passage -> living
        GtOpening(8, "door", 1500, 900),      # living -> kitchen
        GtOpening(8, "door", 4600, 1200),     # living -> balcony
        GtOpening(3, "window", 6200, 1500),   # bedroom 1 (wall runs 8000 -> 0)
        GtOpening(3, "window", 1500, 1500),   # bedroom 2
        GtOpening(3, "window", 3700, 600),    # toilet
        GtOpening(1, "window", 2500, 1800),   # living
        GtOpening(1, "window", 6500, 2000),   # balcony
        GtOpening(2, "window", 4700, 1200),   # kitchen
    ]
    rooms = [
        _room("MASTER BEDROOM", 0, 0, 3800, 3600, EXT, EXT, INT, INT),
        _room("TOILET", 0, 3600, 1900, 5000, EXT, INT, INT, INT),
        _room("PASSAGE", 1900, 3600, 3800, 5000, INT, INT, INT, INT),
        _room("BEDROOM 2", 0, 5000, 3800, 8000, EXT, INT, INT, EXT),
        _room("LIVING ROOM", 3800, 0, 10000, 5000, INT, EXT, EXT, INT),
        _room("KITCHEN", 3800, 5000, 6800, 8000, INT, INT, INT, EXT),
        _room("BALCONY", 6800, 5000, 10000, 8000, INT, INT, EXT, EXT),
    ]
    return walls, openings, rooms


def plan_1bhk() -> tuple[list[GtWall], list[GtOpening], list[GtRoom]]:
    """A compact 42 m2 1 BHK - the other end of the Indian market."""
    walls = [
        GtWall(0, 0, 7200, 0, EXT),
        GtWall(7200, 0, 7200, 6000, EXT),
        GtWall(7200, 6000, 0, 6000, EXT),
        GtWall(0, 6000, 0, 0, EXT),
        GtWall(3400, 0, 3400, 6000, INT),
        GtWall(0, 3400, 3400, 3400, INT),
        GtWall(3400, 3600, 7200, 3600, INT),
    ]
    openings = [
        GtOpening(0, "door", 5400, 1000),
        GtOpening(4, "door", 1700, 900),
        GtOpening(5, "door", 2400, 750),
        GtOpening(6, "door", 1200, 900),
        GtOpening(3, "window", 4400, 1500),
        GtOpening(3, "window", 1000, 600),
        GtOpening(1, "window", 1800, 1500),
        GtOpening(2, "window", 5400, 1200),
    ]
    rooms = [
        _room("BEDROOM", 0, 0, 3400, 3400, EXT, EXT, INT, INT),
        _room("TOILET", 0, 3400, 3400, 6000, EXT, INT, INT, EXT),
        _room("HALL", 3400, 0, 7200, 3600, INT, EXT, EXT, INT),
        _room("KITCHEN", 3400, 3600, 7200, 6000, INT, INT, EXT, EXT),
    ]
    return walls, openings, rooms


def _room(name, x0, y0, x1, y1, west, south, east, north) -> GtRoom:
    """Convert centreline bounds to inner-face bounds (what IfcSpace measures)."""
    return GtRoom(name, x0 + west / 2, y0 + south / 2, x1 - east / 2, y1 - north / 2)


PLANS = {"2bhk": plan_2bhk, "1bhk": plan_1bhk}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_plan(
    key: str = "2bhk",
    mm_per_px: float = 9.0,
    margin_px: int = 190,
    dimension_units: str = "ft_in",
    furniture: bool = True,
    dimension_chain: bool = True,
    seed: int = 0,
    storey_title: str = "GROUND FLOOR PLAN",
) -> tuple[np.ndarray, GroundTruth]:
    walls, openings, rooms = PLANS[key]()

    max_x = max(max(w.x1, w.x2) for w in walls)
    max_y = max(max(w.y1, w.y2) for w in walls)
    width = int(max_x / mm_per_px) + 2 * margin_px
    height = int(max_y / mm_per_px) + 2 * margin_px
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    def to_px(x: float, y: float) -> tuple[int, int]:
        # y flip so the drawing reads the usual way up
        return (int(round(x / mm_per_px)) + margin_px,
                height - margin_px - int(round(y / mm_per_px)))

    def px(v: float) -> int:
        return max(1, int(round(v / mm_per_px)))

    # -- wall poche --------------------------------------------------------- #
    for wall in walls:
        _fill_wall(canvas, wall, to_px, px)

    # -- knock the openings out of the poche -------------------------------- #
    for opening in openings:
        _erase_opening(canvas, walls[opening.wall_index], opening, to_px, px)

    # -- opening symbols ---------------------------------------------------- #
    for opening in openings:
        wall = walls[opening.wall_index]
        if opening.kind == "door":
            _draw_door(canvas, wall, opening, to_px, px)
        else:
            _draw_window(canvas, wall, opening, to_px, px)

    if furniture:
        _draw_furniture(canvas, rooms, to_px, px, seed)

    _draw_room_labels(canvas, rooms, to_px, dimension_units)

    if dimension_chain:
        _draw_dimension_chain(canvas, max_x, max_y, to_px, px, margin_px, dimension_units)

    _draw_title_block(canvas, key, margin_px, dimension_units, storey_title)

    truth = GroundTruth(
        name=key,
        mm_per_px=mm_per_px,
        image_size=(width, height),
        walls=walls,
        openings=openings,
        rooms=rooms,
        notes=[f"units={dimension_units}", f"furniture={furniture}"],
    )
    return canvas, truth


def _fill_wall(canvas, wall: GtWall, to_px, px) -> None:
    dx, dy = wall.x2 - wall.x1, wall.y2 - wall.y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    half = wall.thickness_mm / 2.0
    corners = [
        (wall.x1 + nx * half, wall.y1 + ny * half),
        (wall.x2 + nx * half, wall.y2 + ny * half),
        (wall.x2 - nx * half, wall.y2 - ny * half),
        (wall.x1 - nx * half, wall.y1 - ny * half),
    ]
    poly = np.array([to_px(x, y) for x, y in corners], dtype=np.int32)
    cv2.fillPoly(canvas, [poly], (0, 0, 0))


def _erase_opening(canvas, wall: GtWall, opening: GtOpening, to_px, px) -> None:
    dx, dy = wall.x2 - wall.x1, wall.y2 - wall.y1
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    cx = wall.x1 + ux * opening.distance_along_mm
    cy = wall.y1 + uy * opening.distance_along_mm
    half_w = opening.width_mm / 2.0
    half_t = wall.thickness_mm / 2.0 + 2.0
    corners = [
        (cx + ux * half_w + nx * half_t, cy + uy * half_w + ny * half_t),
        (cx + ux * half_w - nx * half_t, cy + uy * half_w - ny * half_t),
        (cx - ux * half_w - nx * half_t, cy - uy * half_w - ny * half_t),
        (cx - ux * half_w + nx * half_t, cy - uy * half_w + ny * half_t),
    ]
    poly = np.array([to_px(x, y) for x, y in corners], dtype=np.int32)
    cv2.fillPoly(canvas, [poly], (255, 255, 255))


def _draw_door(canvas, wall: GtWall, opening: GtOpening, to_px, px) -> None:
    """Leaf line plus a quarter-circle swing arc, drawn thin as on a real plan."""
    dx, dy = wall.x2 - wall.x1, wall.y2 - wall.y1
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    cx = wall.x1 + ux * opening.distance_along_mm
    cy = wall.y1 + uy * opening.distance_along_mm
    half = opening.width_mm / 2.0
    hinge = (cx - ux * half, cy - uy * half)
    leaf_end = (hinge[0] + nx * opening.width_mm, hinge[1] + ny * opening.width_mm)

    cv2.line(canvas, to_px(*hinge), to_px(*leaf_end), (0, 0, 0), 1, cv2.LINE_AA)
    steps = 18
    start = math.atan2(ny, nx)
    end = math.atan2(uy, ux)
    if end < start:
        end += 2 * math.pi
    if end - start > math.pi:
        end -= 2 * math.pi
    previous = None
    for i in range(steps + 1):
        angle = start + (end - start) * i / steps
        point = (hinge[0] + math.cos(angle) * opening.width_mm,
                 hinge[1] + math.sin(angle) * opening.width_mm)
        if previous is not None:
            cv2.line(canvas, to_px(*previous), to_px(*point), (0, 0, 0), 1, cv2.LINE_AA)
        previous = point


def _draw_window(canvas, wall: GtWall, opening: GtOpening, to_px, px) -> None:
    """Three thin lines spanning the reveal - the standard window symbol."""
    dx, dy = wall.x2 - wall.x1, wall.y2 - wall.y1
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    cx = wall.x1 + ux * opening.distance_along_mm
    cy = wall.y1 + uy * opening.distance_along_mm
    half_w = opening.width_mm / 2.0
    half_t = wall.thickness_mm / 2.0
    for offset in (-half_t, 0.0, half_t):
        p1 = (cx + ux * half_w + nx * offset, cy + uy * half_w + ny * offset)
        p2 = (cx - ux * half_w + nx * offset, cy - uy * half_w + ny * offset)
        cv2.line(canvas, to_px(*p1), to_px(*p2), (0, 0, 0), 1, cv2.LINE_AA)
    # jambs
    for sign in (1, -1):
        p1 = (cx + ux * half_w * sign + nx * half_t, cy + uy * half_w * sign + ny * half_t)
        p2 = (cx + ux * half_w * sign - nx * half_t, cy + uy * half_w * sign - ny * half_t)
        cv2.line(canvas, to_px(*p1), to_px(*p2), (0, 0, 0), 1, cv2.LINE_AA)


def _draw_furniture(canvas, rooms: list[GtRoom], to_px, px, seed: int) -> None:
    """Adversarial content: thin-line symbols the wall detector must reject."""
    for room in rooms:
        name = room.name.upper()
        w = room.x1 - room.x0
        h = room.y1 - room.y0
        cx = (room.x0 + room.x1) / 2

        def rect(x0, y0, x1, y1) -> None:
            cv2.rectangle(canvas, to_px(x0, y0), to_px(x1, y1), (0, 0, 0), 1, cv2.LINE_AA)

        if "BEDROOM" in name and w > 2500 and h > 2500:
            rect(room.x0 + 200, room.y1 - 2200, room.x0 + 1800, room.y1 - 200)   # bed
            rect(room.x0 + 200, room.y1 - 2200, room.x0 + 1800, room.y1 - 1900)  # pillow line
            rect(room.x1 - 800, room.y0 + 200, room.x1 - 200, room.y0 + 2000)    # wardrobe
        elif "LIVING" in name or "HALL" in name:
            rect(cx - 1100, room.y0 + 250, cx + 1100, room.y0 + 1000)            # sofa
            rect(cx - 600, room.y0 + 1400, cx + 600, room.y0 + 2000)             # table
            cv2.circle(canvas, to_px(room.x1 - 900, room.y1 - 900), px(500), (0, 0, 0), 1, cv2.LINE_AA)
        elif "KITCHEN" in name:
            rect(room.x0 + 100, room.y1 - 700, room.x1 - 100, room.y1 - 100)     # platform
            cv2.circle(canvas, to_px(room.x0 + 900, room.y1 - 400), px(220), (0, 0, 0), 1, cv2.LINE_AA)
        elif "TOILET" in name:
            cv2.ellipse(canvas, to_px(room.x0 + 500, room.y0 + 600), (px(220), px(320)),
                        0, 0, 360, (0, 0, 0), 1, cv2.LINE_AA)
            rect(room.x1 - 800, room.y1 - 500, room.x1 - 200, room.y1 - 150)     # basin
        elif "BALCONY" in name:
            for i in range(4):
                x = room.x0 + 300 + i * (w - 600) / 3
                cv2.line(canvas, to_px(x, room.y0 + 200), to_px(x, room.y1 - 200),
                         (0, 0, 0), 1, cv2.LINE_AA)


def _format_dimension(width_mm: float, height_mm: float, units: str) -> str:
    if units == "ft_in":
        def ft_in(mm: float) -> str:
            total_inches = mm / 25.4
            feet = int(total_inches // 12)
            inches = int(round(total_inches - feet * 12))
            if inches == 12:
                feet, inches = feet + 1, 0
            return f"{feet}'-{inches}\""
        return f"{ft_in(width_mm)} X {ft_in(height_mm)}"
    if units == "metric_m":
        return f"{width_mm / 1000:.2f} X {height_mm / 1000:.2f}"
    return f"{int(round(width_mm))} X {int(round(height_mm))}"


def _draw_room_labels(canvas, rooms: list[GtRoom], to_px, units: str) -> None:
    for room in rooms:
        cx = (room.x0 + room.x1) / 2
        cy = (room.y0 + room.y1) / 2
        name = room.name
        dimension = _format_dimension(room.x1 - room.x0, room.y1 - room.y0, units)
        px_centre = to_px(cx, cy)
        _centred_text(canvas, name, px_centre[0], px_centre[1] - 10, 0.52, 1)
        _centred_text(canvas, dimension, px_centre[0], px_centre[1] + 14, 0.46, 1)


def _centred_text(canvas, text: str, cx: int, cy: int, scale: float, thickness: int) -> None:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(canvas, text, (cx - w // 2, cy + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_dimension_chain(canvas, max_x, max_y, to_px, px, margin_px, units: str) -> None:
    """Overall dimension lines with tick marks, outside the envelope."""
    offset = 90 * (margin_px / 190)

    def dimension(p1, p2, text, direction):
        a, b = to_px(*p1), to_px(*p2)
        if direction == "h":
            a = (a[0], a[1] + int(offset))
            b = (b[0], b[1] + int(offset))
        else:
            a = (a[0] - int(offset), a[1])
            b = (b[0] - int(offset), b[1])
        cv2.line(canvas, a, b, (0, 0, 0), 1, cv2.LINE_AA)
        for point in (a, b):
            cv2.line(canvas, (point[0] - 5, point[1] - 5), (point[0] + 5, point[1] + 5),
                     (0, 0, 0), 1, cv2.LINE_AA)
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        if direction == "h":
            _centred_text(canvas, text, mid[0], mid[1] - 12, 0.45, 1)
        else:
            _centred_text(canvas, text, mid[0] - 30, mid[1], 0.45, 1)

    if units == "ft_in":
        h_text = _format_dimension(max_x, max_x, units).split(" X ")[0]
        v_text = _format_dimension(max_y, max_y, units).split(" X ")[0]
    else:
        h_text, v_text = f"{int(max_x)}", f"{int(max_y)}"
    dimension((0, 0), (max_x, 0), h_text, "h")
    dimension((0, 0), (0, max_y), v_text, "v")


def _draw_title_block(
    canvas, key: str, margin_px: int, units: str, storey_title: str = "GROUND FLOOR PLAN"
) -> None:
    h, w = canvas.shape[:2]
    lines = [
        f"{key.upper()} RESIDENTIAL UNIT",
        storey_title,
        "SCALE 1:100" if units != "metric_mm" else "ALL DIMENSIONS IN MM",
    ]
    y = h - 40
    for index, line in enumerate(lines):
        cv2.putText(canvas, line, (w - 330, y + index * 16 - 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 0), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Degradations
# --------------------------------------------------------------------------- #
def degrade(image: np.ndarray, mode: str, seed: int = 0) -> np.ndarray:
    """Simulate the ugly inputs the brief lists: photos, scans, low DPI."""
    rng = np.random.default_rng(seed)
    out = image.copy()

    if mode == "clean":
        return out
    if mode == "rotated":
        h, w = out.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 3.4, 1.0)
        return cv2.warpAffine(out, matrix, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    if mode == "photo":
        h, w = out.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -2.1, 1.0)
        out = cv2.warpAffine(out, matrix, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        # Uneven illumination, like a page shot under a ceiling light.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gradient = 1.0 - 0.28 * ((xx / w - 0.35) ** 2 + (yy / h - 0.4) ** 2)
        out = np.clip(out.astype(np.float32) * gradient[..., None], 0, 255).astype(np.uint8)
        noise = rng.normal(0, 7, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        ok, buffer = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 62])
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR) if ok else out
    if mode == "lowdpi":
        h, w = out.shape[:2]
        small = cv2.resize(out, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if mode == "scan":
        out = cv2.GaussianBlur(out, (3, 3), 0.8)
        speckle = rng.random(out.shape[:2]) < 0.0015
        out[speckle] = 0
        return out
    raise ValueError(f"Unknown degradation mode: {mode}")


DEGRADATIONS = ("clean", "rotated", "photo", "lowdpi", "scan")


# --------------------------------------------------------------------------- #
def dataset_seed(*parts: str) -> int:
    """Stable seed for the noise generators.

    Deliberately *not* Python's built-in ``hash()``: string hashing is salted per
    process (PEP 456), so ``hash("2bhk")`` differs between runs and every
    ``build-dataset`` produced a different speckle pattern. The eval harness then
    reported phantom regressions of up to 0.29 headline against a baseline
    recorded from a different noise draw - the benchmark moving under the
    measurement, which is the one thing a benchmark must never do.
    """
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16) % 100_000


#: Sheet margins for the plan-set case, in pixels, one per page. Deliberately
#: *different*: the whole point of the multi-plate case is that a plan set is
#: drawn on several sheets whose margins do not agree, and the first thing that
#: goes wrong is each floor being normalised against its own bounding box and
#: sliding relative to the one below. Identical margins would let a broken
#: alignment pass, which is the opposite of what a fixture is for.
PLAN_SET_MARGINS_PX = (190, 232, 158)

PLAN_SET_TITLES = ("GROUND FLOOR PLAN", "FIRST FLOOR PLAN", "SECOND FLOOR PLAN")
PLAN_SET_STOREY_NAMES = ("Ground Floor", "First Floor", "Second Floor")


def render_plan_set(
    key: str = "1bhk",
    storeys: int = 3,
    dimension_units: str = "metric_m",
    plinth_mm: float = 533.4,
    floor_to_floor_mm: float = 3048.0,
) -> tuple[list[np.ndarray], GroundTruth]:
    """The same plate as an *N*-page plan set, one page per floor.

    Every page draws the same dwelling, because a real typical-floor set does
    too - what differs between the pages is the sheet: the margin, and the title
    block naming the floor. That makes this a fixture for exactly the two things
    multi-plate has to get right and nothing else: the floors must come back
    stacked despite the margins disagreeing, and they must be named and ordered
    from the titles rather than from the page numbers.

    It is deliberately *not* a fixture for reading different floors. Plates that
    genuinely differ are a harder problem and pretending to test it with an
    identical plate would only prove that copying works.
    """
    pages: list[np.ndarray] = []
    truth: GroundTruth | None = None
    for level in range(storeys):
        image, page_truth = render_plan(
            key,
            margin_px=PLAN_SET_MARGINS_PX[level % len(PLAN_SET_MARGINS_PX)],
            dimension_units=dimension_units,
            storey_title=PLAN_SET_TITLES[level % len(PLAN_SET_TITLES)],
        )
        pages.append(image)
        if truth is None:
            truth = page_truth

    assert truth is not None
    truth.storeys = [
        GtStorey(
            name=PLAN_SET_STOREY_NAMES[level % len(PLAN_SET_STOREY_NAMES)],
            elevation_mm=round(plinth_mm + level * floor_to_floor_mm, 4),
        )
        for level in range(storeys)
    ]
    truth.notes.append(f"plan set: {storeys} pages, margins {PLAN_SET_MARGINS_PX[:storeys]} px")
    return pages, truth


def write_pdf(pages: list[np.ndarray], path: Path, dpi: int = 200) -> float:
    """Write ``pages`` as a multi-page PDF; return the px-per-source-px round trip.

    Saved at the DPI the pipeline renders at, so a page comes back out at very
    nearly the pixel size it went in at. "Very nearly" is not "exactly" - a PDF
    page is sized in points, so the width rounds - and the residual is returned
    rather than assumed away, because the truth's ``mm_per_px`` has to be
    corrected by it or the scale metric measures this rounding instead of the
    pipeline.
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - dev-only dependency
        raise RuntimeError(
            "Generating the multi-page plan-set fixture needs Pillow: "
            "pip install -e '.[dev]'"
        ) from exc

    images = [Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)) for page in pages]
    images[0].save(
        path, "PDF", save_all=True, append_images=images[1:], resolution=float(dpi)
    )

    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(path)
        rendered = doc[0].render(scale=dpi / 72.0).to_numpy()
        return rendered.shape[1] / pages[0].shape[1]
    except ImportError:  # pragma: no cover - PDF input is an optional extra
        return 1.0


def build_dataset(directory: Path, plans=("2bhk", "1bhk"), modes=DEGRADATIONS) -> list[Path]:
    """Write images plus ``<name>.truth.json`` next to each one."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    units_cycle = {"2bhk": "ft_in", "1bhk": "metric_m"}

    for plan in plans:
        image, truth = render_plan(plan, dimension_units=units_cycle.get(plan, "ft_in"))
        for mode in modes:
            degraded = degrade(image, mode, seed=dataset_seed(plan, mode))
            stem = f"{plan}_{mode}"
            image_path = directory / f"{stem}.png"
            cv2.imwrite(str(image_path), degraded)
            payload = truth.to_dict()
            payload["name"] = stem
            payload["degradation"] = mode
            (directory / f"{stem}.truth.json").write_text(json.dumps(payload, indent=2))
            written.append(image_path)

    # The plan set. One case, not five: the degradations exist to measure how
    # gracefully the vision stack falls over, which is already measured ten
    # times above and is not what this fixture is about. What it adds is the
    # only input in the dataset where the answer has more than one floor in it.
    written.append(_write_plan_set(directory))
    return written


def _write_plan_set(directory: Path, key: str = "1bhk", storeys: int = 3) -> Path:
    pages, truth = render_plan_set(key, storeys=storeys)
    stem = f"{key}_planset"
    pdf_path = directory / f"{stem}.pdf"
    round_trip = write_pdf(pages, pdf_path)

    payload = truth.to_dict()
    payload["name"] = stem
    payload["degradation"] = "clean"
    # A page rendered back out of the PDF is a hair's breadth off the pixel size
    # it went in at, and every millimetre in the model scales with it. Correcting
    # the truth here rather than widening the tolerance keeps the scale metric
    # measuring the pipeline instead of the fixture's own rounding.
    payload["mm_per_px"] = truth.mm_per_px / round_trip
    (directory / f"{stem}.truth.json").write_text(json.dumps(payload, indent=2))
    return pdf_path
