"""Stage 5b - What an opening connects, and what that makes it.

Every stage before this one decides an opening's type from what is drawn *at*
the opening: the ink inside the reveal, the swing arc beside it, the tag printed
next to it. That is a local question, and on a real sheet the local evidence is
frequently a coin flip - Liu et al. reach 92% opening recall without ever
separating doors from windows by appearance, because on a floor plan the two
symbols genuinely are the same mark.

An architect does not read a plan that way. A gap in the left elevation is a
window because *there is nothing on the other side of it* - no argument about
arcs is going to make it a door. The gap into the toilet is a door because a
toilet is a room you walk into. The gap in front of the kitchen has no leaf
drawn in it because Indian residential practice leaves that one open. None of
those readings are about the ink; they are about which two rooms the opening
joins.

So this stage asks the one question the pipeline never asked - **what is on each
side** - and applies the rules that follow from the answer. It runs after stage
6, so rooms are cut and the outside is known, and after the tags are applied and
inserted, so the drawing has already had its say.

Where the answers come from
---------------------------
Not from the extracted room polygons. On ``medium.pdf`` the flood leaks between
units and eight rooms come back for thirty-two, so a rule keyed on room polygons
would be keyed on the pipeline's worst output. It uses the drawing's **printed
room names** instead, which OCR reads perfectly there - KITCHEN x8, BEDROOM x8,
TOILET x8, HALL x8, one per unit - and which sit, by drafting convention, in the
middle of the room they name. The nearest room word to an opening is the room
the opening serves, and that is stable in a way a flood fill is not.

Tag authority is preserved throughout. A rule may not overrule a code the
draughtsman printed: where the sheet says ``MD``, there is a main door,
whatever the geometry suggests. What these rules *do* overrule is an inference -
an ink guess, or the absence of any evidence at all.
"""

from __future__ import annotations

import math  # noqa: F401
from dataclasses import dataclass, field

import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.geometry.primitives import Point, point_in_polygon
from plan2ifc.pipeline.s05_openings import (
    _probe_span,
    opening_centre,
    probe_outward,
)
from plan2ifc.semantics import lexicon
from plan2ifc.sketch import PlanSketch, SketchOpening, SketchRoom, SketchWall, TextToken

#: Room keys this stage reasons about, mapped from ``lexicon.ROOM_TYPES``.
#: ``hall`` is an alias of ``living`` in the lexicon - on these plans the word
#: printed is HALL and the room meant is the unit's living space.
_LIVING = "living"
_KITCHEN = "kitchen"
_TOILET = "toilet"
_BEDROOMS = frozenset({"bedroom", "master_bedroom"})


@dataclass
class RoomAnchor:
    """A room name the drawing prints, at the point it prints it."""

    key: str
    centre: Point
    text: str


@dataclass
class OpeningContext:
    """What is on either side of one opening."""

    outside: int = 0
    """How many sides reach outdoors: 0, 1 or 2."""

    rooms: list[tuple[str, float]] = field(default_factory=list)
    """Distinct room keys nearest the opening, closest first, with the distance
    in millimetres. Not per-side: a per-side probe needs the wall network to be
    closed, and on a real sheet it is not."""

    @property
    def serves(self) -> str | None:
        return self.rooms[0][0] if self.rooms else None

    def near(self, key: str, within_mm: float) -> bool:
        return any(k == key and d <= within_mm for k, d in self.rooms)

    def joins(self, first: str, second: str, within_mm: float) -> bool:
        """True if the two nearest rooms are this pair, both close enough."""
        pair = [(k, d) for k, d in self.rooms[:2]]
        keys = {k for k, _ in pair}
        return (
            keys == {first, second}
            and all(d <= within_mm for _, d in pair)
        )


def room_anchors(tokens: list[TextToken], cfg: PipelineSettings) -> list[RoomAnchor]:
    """Every printed room name, resolved through the lexicon.

    Deliberately the same alias table the room labeller uses, so a word that
    names a room for one stage names it for the other. A token that is not a
    room name - a dimension, a tag, a title - resolves to nothing and is
    ignored.
    """
    anchors: list[RoomAnchor] = []
    for token in tokens:
        text = token.text.strip().lower().strip(".,:;()[]")
        if not text or text in lexicon.STOPWORDS:
            continue
        room = lexicon.ALIAS_INDEX.get(text)
        if room is None:
            continue
        if token.confidence < cfg.layout_room_word_min_confidence:
            continue
        anchors.append(RoomAnchor(key=room.key, centre=token.centre, text=text))
    return anchors


def context_for(
    opening: SketchOpening,
    wall: SketchWall,
    anchors: list[RoomAnchor],
    outside_mask: np.ndarray | None,
    mm_per_px: float,
    cfg: PipelineSettings,
) -> OpeningContext:
    centre = opening_centre(opening, wall)
    context = OpeningContext()
    if outside_mask is not None:
        normal = wall.direction.perp()
        context.outside = sum(
            probe_outward(outside_mask, centre, normal, sign, _probe_span(wall))
            is not None
            for sign in (1, -1)
        )

    radius_mm = cfg.layout_room_radius_mm
    ranked = sorted(((anchor.centre - centre).norm() * mm_per_px, anchor) for anchor in anchors)
    seen: set[str] = set()
    for distance, anchor in ranked:
        if distance > radius_mm:
            break
        key = _LIVING if anchor.key == _LIVING else anchor.key
        if key in seen:
            continue
        seen.add(key)
        context.rooms.append((key, distance))
        if len(context.rooms) >= 3:
            break
    return context


def _region_finder(rooms: list[SketchRoom]):
    """Which region a point is in, bounding box first so the walk below is cheap."""
    boxes = [room.bbox() for room in rooms]

    def find(point: Point) -> int | None:
        for index, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 <= point.x <= x1 and y0 <= point.y <= y1 and point_in_polygon(
                point, rooms[index].polygon
            ):
                return index
        return None

    return find


def _rooms_either_side(
    opening: SketchOpening,
    wall: SketchWall,
    rooms: list[SketchRoom],
    free_space: np.ndarray | None,
    find_region,
) -> tuple[int | None, int | None]:
    """Indices of the two regions this opening separates, where they are known.

    ``context_for`` ranks *printed words* by distance, and says so: a per-side
    answer needs the wall network closed, and at the point that context is built
    it is not. By the time the rules run it is - stage 6 has already flood-filled
    the closed mask into regions, and those regions are the closure. Asking them
    is strictly better evidence than asking which word is nearest, and where they
    have nothing to say the caller still has the words.

    Two steps, and the second is not optional. ``probe_outward`` returns where the
    masonry *ends*, which is the right place to stop asking "am I still in the
    wall" and the wrong place to ask "which room is this": a region is cut from
    the same mask and its polygon begins a pixel or two further in, so the point
    that just cleared the face lies in no region at all. On `Hard.pdf` that gap is
    2 px at the WC partition and 4 px at the living room, and taking the first
    free pixel as the answer lost exactly the two sides this rule needed.
    """
    return _regions_beside(
        opening_centre(opening, wall), wall, rooms, free_space, find_region
    )


def _regions_beside(
    point: Point,
    wall: SketchWall,
    rooms: list[SketchRoom],
    free_space: np.ndarray | None,
    find_region,
) -> tuple[int | None, int | None]:
    """The regions on either side of one point on a wall."""
    if not rooms or free_space is None:
        return None, None
    normal = wall.direction.perp()
    span = _probe_span(wall)
    found: list[int | None] = []
    for sign in (1, -1):
        face = probe_outward(free_space, point, normal, sign, span)
        room = None
        if face is not None:
            for step in range(int(span)):
                room = find_region(face + normal * (float(step) * sign))
                if room is not None:
                    break
        found.append(room)
    return found[0], found[1]


def _regions_named(rooms: list[SketchRoom], anchors: list[RoomAnchor], key: str) -> set[int]:
    """Regions with one of these room words printed inside them.

    The same lexicon the labeller uses, resolved through the region rather than
    through a radius, so ``WC`` and ``BATH AREA`` are two toilets rather than one
    toilet word that happens to be nearest.
    """
    return {
        index
        for index, room in enumerate(rooms)
        for anchor in anchors
        if anchor.key == key and point_in_polygon(anchor.centre, room.polygon)
    }


# --------------------------------------------------------------------------- #
# Parapets: the verandah's open edge
# --------------------------------------------------------------------------- #
_BALCONIES = frozenset({"verandah", "balcony"})
_SHAFT = "shaft"
_PASSAGE = "passage"


def stated_parapet_height_mm(
    tokens: list[TextToken], cfg: PipelineSettings
) -> tuple[float, str]:
    """The height the drawing letters beside the word PARAPET, or the default.

    A storey height is never printed on a floor plan, so it has to be assumed.
    A parapet height very often is - ``Hard.pdf`` letters ``1200 MM HIGH PARAPET
    WALL`` beside every run of it - and a number the draughtsman wrote beats a
    number we chose, on the same principle that gives a printed room dimension
    authority over a measured one.

    What makes a number a height is the word **HIGH** after it, not the word
    PARAPET near it. Anchoring on PARAPET alone and taking the nearest plausible
    figure reads ``VERANDAH 1335 X 1390`` off the room the label points into and
    builds every parapet on the sheet 135 mm too tall - a number that is real,
    is in range, and is the width of the balcony.

    So the phrase is read as the draughtsman set it: ``1200 MM HIGH`` on one
    line with ``PARAPET WALL`` under it. The figure is the one on HIGH's own
    baseline, to its left; the second line is what says the height is a
    parapet's rather than a plinth's or a sill's.
    """
    lo, hi = cfg.parapet_height_range_mm
    highs = [t for t in tokens if t.text.strip().upper() == "HIGH"]
    labels = [t for t in tokens if "parapet" in t.text.strip().lower()]
    found: list[float] = []
    for high in highs:
        line = max(high.h, 1.0)
        middle = high.y + high.h / 2.0
        if not any(
            abs((label.y + label.h / 2.0) - middle) <= line * 4.0
            and abs((label.x + label.w / 2.0) - (high.x + high.w / 2.0)) <= line * 14.0
            for label in labels
        ):
            continue  # some other "N MM HIGH" note; this one is not about a parapet
        for token in tokens:
            text = token.text.strip().rstrip("mM").strip()
            if not text.isdigit():
                continue
            value = float(text)
            if not lo <= value <= hi:
                continue
            on_line = abs((token.y + token.h / 2.0) - middle) <= line
            before = 0 < high.x - token.x <= line * 14.0
            if on_line and before:
                found.append(value)
    if not found:
        return cfg.parapet_height_mm, (
            f"parapet height assumed at {cfg.parapet_height_mm:.0f} mm - the "
            "drawing letters none this stage could read"
        )
    found.sort()
    height = found[len(found) // 2]
    return height, (
        f"parapet height {height:.0f} mm, read from the drawing's own "
        f"'{height:.0f} MM HIGH PARAPET WALL' ({len(found)} reading(s))"
    )


def mark_parapets(
    sketch: PlanSketch,
    outside_mask: np.ndarray | None,
    mm_per_px: float | None,
    cfg: PipelineSettings,
) -> list[str]:
    """Where a drop is guarded rather than walled, model the guard. In place.

    A parapet stands between somewhere people are and somewhere they would fall,
    and this plate draws that in two places:

    * **a verandah's outward face** - you are on the balcony, the drop is the
      street;
    * **the wall between a shaft and the passage** - you are on the walkway, the
      drop is a 2155 x 2155 light well.

    Both are lettered `1200 MM HIGH PARAPET WALL` and both are 110 mm, against
    the 155 mm the masonry round them runs at. Neither is separable by thickness
    alone: the partition behind the verandah is 110 too, and so is the shaft's
    own back wall. What separates them is what is on the far side.

    A verandah is open to the weather: what closes its outward edge is a short
    protective wall you can see over, not masonry to the underside of the slab.
    Extruded to the storey height like everything else, every one of these plans
    comes out as a sealed box with a door into it, and the elevation the drawing
    is *about* - a recessed balcony behind a low wall - is not in the model at
    all. It is the only element on `Hard.pdf` whose height the sheet actually
    states, and it stated it twelve times.

    Which faces those are is a question about the plan, not about the wall. For
    a balcony the test is a verandah on one side and open air on the other - it
    needs both the regions and the outside mask to answer, and gets all fourteen.

    The shaft is the same question inverted, and the far side is what carries it
    there too. The activity area's own walls to that shaft are 155 mm and hold
    the four ventilators; the wall the label points at is the one with the
    *passage* behind it, because a guard goes where people walk past a drop and
    not where a room merely abuts one.

    Openings are the guard. A parapet carries nothing above it, so a window
    hosted on the run contradicts the reading, and the run is left alone and
    said so rather than lowered to a height its own glazing would stand above.

    But only an opening the drawing *drew*. An opening asserted from a tag with
    no gap to measure is the weakest evidence the pipeline produces - it is
    placed at the lettering, given a conventional width and flagged for review in
    the same breath - and it should not overrule a reading that has the plan, the
    envelope and a printed label behind it. One misread ``O`` on `Hard.pdf` puts
    a 900 mm window on the east edge of the fourth verandah, where the vector
    layers carry no glazing at all; deferring to it left that one balcony boxed
    in to the ceiling while its seven identical siblings were not.
    """
    if not sketch.walls or not sketch.rooms or outside_mask is None or not mm_per_px:
        return []

    anchors = room_anchors(sketch.tokens, cfg)
    verandahs: set[int] = set()
    for key in _BALCONIES:
        verandahs |= _regions_named(sketch.rooms, anchors, key)
    shafts = _regions_named(sketch.rooms, anchors, _SHAFT)
    walkways = _regions_named(sketch.rooms, anchors, _PASSAGE) - shafts
    if not verandahs and not (shafts and walkways):
        return []

    free_space = (
        (sketch.closed_wall_mask == 0).astype(np.uint8) * 255
        if sketch.closed_wall_mask is not None
        else None
    )
    find_region = _region_finder(sketch.rooms)
    height, height_note = stated_parapet_height_mm(sketch.tokens, cfg)

    hosts: dict[int, float] = {}
    for opening in sketch.openings:
        if opening.evidence.get("inserted_from_tag"):
            continue
        head = _opening_head_mm(opening, cfg)
        hosts[opening.wall_index] = max(hosts.get(opening.wall_index, 0.0), head)

    marked = refused = 0
    for index, wall in enumerate(sketch.walls):
        mid = (wall.a + wall.b) * 0.5
        left, right = _regions_beside(mid, wall, sketch.rooms, free_space, find_region)
        sides = {left, right}

        if sides & shafts and sides & walkways:
            reason = "parapet: the guard between the passage and the shaft it walks past"
        elif left in verandahs or right in verandahs:
            inner = left if left in verandahs else right
            normal = wall.direction.perp()
            span = _probe_span(wall)
            outward = [
                sign
                for sign in (1, -1)
                if probe_outward(outside_mask, mid, normal, sign, span) is not None
            ]
            if not outward:
                continue
            # Both sides open air is not a verandah edge, it is a free-standing run.
            if len(outward) == 2:
                continue
            facing = mid + normal * (float(outward[0]) * span * 0.5)
            if find_region(facing) == inner:
                continue  # the open side is the verandah: this is its back wall
            reason = "parapet: the open edge of a verandah, not a wall to the slab"
        else:
            continue

        if hosts.get(index, 0.0) > height:
            refused += 1
            continue
        wall.parapet_height_mm = height
        wall.notes.append(reason)
        marked += 1

    dropped = _drop_openings_a_parapet_cannot_hold(sketch, cfg)

    notes = []
    if marked:
        notes.append(
            f"{marked} edge(s) modelled as parapets rather than walls - "
            + height_note
        )
    if refused:
        notes.append(
            f"{refused} edge(s) left at full height: the run carries a "
            "measured opening that would stand above a parapet"
        )
    if dropped:
        notes.append(
            f"Dropped {dropped} opening(s) a tag had asserted into a parapet - "
            "nothing that tall fits in a wall this short, and the drawing draws "
            "no gap there"
        )
    return notes


def _drop_openings_a_parapet_cannot_hold(
    sketch: PlanSketch, cfg: PipelineSettings
) -> int:
    """Remove tag-asserted openings that stand above the parapet they sit in.

    The other half of not letting a tag decide a wall's height. Having declined
    to take an asserted opening as evidence *against* the parapet, we cannot then
    leave it standing in one: a 2133 mm door hosted in a 1200 mm wall is a slab
    floating in mid-air with nothing round it, which is what it looks like in the
    viewer and the only place it is visible at all.

    Only openings the drawing does not draw. One ``D`` read at 49% confidence off
    the lettering beside `Hard.pdf`'s activity-area verandah put a 900 mm door
    through its parapet, in a run with no gap in it and no door symbol anywhere
    near - the opening's own note says the width and position want checking. A
    measured opening is a different matter entirely: that one keeps its wall at
    full height instead, which is decided above.
    """
    keep, dropped = [], 0
    for opening in sketch.openings:
        wall = sketch.walls[opening.wall_index]
        parapet = wall.parapet_height_mm
        if (
            parapet is not None
            and opening.evidence.get("inserted_from_tag")
            and _opening_head_mm(opening, cfg) > parapet
        ):
            dropped += 1
            continue
        keep.append(opening)
    sketch.openings = keep
    return dropped


def _opening_head_mm(opening: SketchOpening, cfg: PipelineSettings) -> float:
    """Top of an opening above the floor, for deciding what a parapet can carry."""
    if opening.kind == "ventilator":
        return cfg.ventilator_sill_mm + cfg.ventilator_height_mm
    if opening.kind == "window":
        return cfg.default_window_sill_mm + cfg.default_window_height_mm
    return cfg.default_door_height_mm


# --------------------------------------------------------------------------- #
# Hygiene: things that are not openings at all
# --------------------------------------------------------------------------- #
def drop_spurious_openings(
    sketch: PlanSketch, mm_per_px: float | None, cfg: PipelineSettings
) -> list[str]:
    """Remove what was never an opening: stair treads, and the same gap twice.

    Runs **before** the drawing's unmeasured openings are inserted, because
    that step learns its conventional widths from what has been measured so
    far, and a detection failure left in that sample is a detection failure
    applied to everything after it.
    """
    if not cfg.enable_layout_rules or not sketch.openings or not mm_per_px:
        return []
    notes = _drop_stair_treads(sketch, mm_per_px, cfg)
    notes.extend(_drop_duplicate_openings(sketch, mm_per_px, cfg))
    return notes


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #
def apply_layout_rules(
    sketch: PlanSketch,
    outside_mask: np.ndarray | None,
    mm_per_px: float | None,
    cfg: PipelineSettings,
) -> list[str]:
    """Correct opening types against the layout they sit in. Mutates in place."""
    if not cfg.enable_layout_rules or not sketch.openings or not sketch.walls:
        return []
    if not mm_per_px:
        return []

    notes: list[str] = []
    anchors = room_anchors(sketch.tokens, cfg)
    contexts = [
        context_for(o, sketch.walls[o.wall_index], anchors, outside_mask, mm_per_px, cfg)
        for o in sketch.openings
    ]
    free_space = (
        (sketch.closed_wall_mask == 0).astype(np.uint8) * 255
        if sketch.closed_wall_mask is not None
        else None
    )
    find_region = _region_finder(sketch.rooms)
    sides = [
        _rooms_either_side(
            o, sketch.walls[o.wall_index], sketch.rooms, free_space, find_region
        )
        for o in sketch.openings
    ]

    notes.extend(_rule_envelope(sketch, contexts, mm_per_px, cfg))
    notes.extend(
        _rule_toilet(
            sketch, contexts, anchors, sides, _regions_named(sketch.rooms, anchors, _TOILET),
            mm_per_px, cfg,
        )
    )
    notes.extend(_rule_kitchen_passage(sketch, contexts, cfg))
    notes.extend(_rule_one_main_door(sketch, contexts, anchors, mm_per_px, cfg))
    notes.extend(_rule_one_toilet_door(sketch, contexts, anchors, mm_per_px, cfg))
    return notes


def _tagged(
    opening: SketchOpening, *families: str, min_confidence: float = 0.0
) -> bool:
    """True if the drawing printed one of these tag families beside it.

    ``min_confidence`` is what makes tag authority a claim about the *drawing*
    rather than about Tesseract. These rules defer to a printed code because the
    draughtsman knows what he drew - but that argument only carries as far as
    the code was actually read. The kitchen passages on ``medium.pdf`` are
    printed ``O`` and come back as ``D`` at confidences of 46, 56, 66 and 71,
    against 83-91 for the bedroom doors on the same wall; deferring to the first
    group vetoes the rule that reads the room names - which are read at 96 -
    on the strength of the least legible mark on the sheet.

    So a rule that has independent evidence of its own may set a floor, below
    which a tag is a hint and not an instruction. A rule with nothing else to go
    on leaves the floor at zero and takes any reading it can get.
    """
    if opening.source != "tag" or not opening.tag:
        return False
    if opening.evidence.get("tag_ocr_confidence", 100.0) < min_confidence:
        return False
    family = "MD" if opening.tag.startswith("MD") else opening.tag[:1]
    return family in families


def _retype(opening: SketchOpening, kind: str, why: str, confidence: float) -> bool:
    if opening.kind == kind:
        return False
    opening.notes.append(why)
    opening.evidence["layout_rule"] = 1.0
    opening.kind = kind
    opening.source = "outside_rule"
    opening.confidence = max(opening.confidence, confidence)
    return True


# -- 1. the envelope -------------------------------------------------------- #
def _rule_envelope(
    sketch: PlanSketch,
    contexts: list[OpeningContext],
    mm_per_px: float,
    cfg: PipelineSettings,
) -> list[str]:
    """An opening with outdoors on one side is a window. It is not a door.

    Liu et al.'s rule, with their carve-out for the entrance - but applied as a
    *constraint* rather than as a tie-break. It used to run only on openings
    already below 0.6 confidence, which sounds cautious and is the opposite:
    ink confidence is the distance from the classifier's decision boundary, not
    the probability of being right, so the 2.08 m window on ``medium.pdf``'s
    left elevation was read as a door at **0.93** and was therefore exempt from
    the one rule that would have caught it. Confidence in the wrong answer is
    not a reason to keep it.

    A door tag still wins: a door onto a balcony is real, and where the drawing
    says ``D`` or ``MD`` there is a door however exposed the wall is.
    """
    changed = 0
    exempt = _main_door_on_envelope(sketch, contexts, mm_per_px, cfg)
    for opening, context in zip(sketch.openings, contexts):
        if context.outside != 1 or opening is exempt:
            continue
        if _tagged(opening, "D", "MD"):
            continue
        # A ventilator on the envelope is settled *unless* it is too wide to be
        # one. The distinction between a window and a ventilator here is size
        # and nothing else, so a 1.0 m opening classed as a ventilator has been
        # classed against the only criterion there is. That happens when the
        # type was fixed before the width was known - which is now possible,
        # since an opening asserted from the other units arrives typed - and
        # without this test nothing revisits it: the envelope rule skips
        # ventilators, and the toilet rule only looks at openings near a toilet.
        oversized = (
            opening.kind == "ventilator"
            and not _tagged(opening, "V")
            and opening.width_px * mm_per_px > cfg.layout_ventilator_max_width_mm
        )
        if opening.kind == "window" or (opening.kind == "ventilator" and not oversized):
            continue
        # A toilet's opening to the outside is a ventilator - high, small, and
        # the reason the drawing prints V beside it. Width decides where the tag
        # did not: a 400 mm hole in a bathroom wall is not a window.
        kind = (
            "ventilator"
            if not oversized
            and (context.serves == _TOILET or _tagged(opening, "V"))
            else "window"
        )
        changed += _retype(
            opening,
            kind,
            "one side of this opening is outdoors, so it is a "
            f"{kind} rather than a {opening.kind}",
            cfg.layout_rule_confidence,
        )
    return (
        [f"{changed} openings on the external envelope corrected to windows/ventilators"]
        if changed
        else []
    )


def _main_door_on_envelope(
    sketch: PlanSketch,
    contexts: list[OpeningContext],
    mm_per_px: float,
    cfg: PipelineSettings,
) -> SketchOpening | None:
    """The one outside-facing opening allowed to stay a door.

    Every dwelling has a front door and a front door faces outside, so the rule
    above without this exemption converts it into a window every time. On a
    tagged drawing the entrance carries ``MD`` and is exempt already; this is
    for the sheets that carry no tags at all, where the strongest swing arc on
    the envelope is the best evidence available.
    """
    lo, hi = cfg.door_width_range_mm
    candidates = [
        (o, c)
        for o, c in zip(sketch.openings, contexts)
        if c.outside == 1
        and o.kind == "door"
        and not _tagged(o, "W", "V", "O")
        # A front door is a door leaf, and a door leaf is 600-1300 mm. The
        # exemption exists for the entrance, and applying it to whatever
        # outside-facing gap happens to carry the most ink hands it to a 2.08 m
        # window every time there is no arc anywhere on the envelope to compete.
        and lo <= o.width_px * mm_per_px <= hi * 1.2
    ]
    if not candidates:
        return None
    if any(_tagged(o, "MD") for o, _ in candidates):
        return None  # the drawing named its entrance; nothing to guess
    best, _ = max(candidates, key=lambda pair: pair[0].evidence.get("swing_side_ink", 0.0))
    if best.evidence.get("swing_side_ink", 0.0) < cfg.main_door_min_swing_ink:
        return None
    best.notes.append(
        "faces outside but carries the strongest door swing on the envelope, so it is "
        "taken as the main door rather than a window"
    )
    return best


# -- 2. the toilet ---------------------------------------------------------- #
def _rule_toilet(
    sketch: PlanSketch,
    contexts: list[OpeningContext],
    anchors: list[RoomAnchor],
    sides: list[tuple[int | None, int | None]],
    toilet_regions: set[int],
    mm_per_px: float,
    cfg: PipelineSettings,
) -> list[str]:
    """A toilet is entered through a door, and lit through a ventilator.

    The attached toilet in these units has exactly two openings: a door from the
    bedroom, and a ventilator high on the external wall. Which is which is
    decided by the envelope, not by the ink - and the ink is worst here, because
    a toilet door is the narrowest leaf on the sheet and its arc is drawn inside
    a 1.7 x 1.2 m room where every mark is close to every other mark.

    Which *toilet* an opening belongs to is decided by the regions it separates,
    not by the toilet word nearest to it. A radius around a word is a fair proxy
    for a cubicle 1.7 m across with one door; it is not one for a **wet core** -
    a lobby with a WC off one side, a bath area off another, and its own way out
    to the living room. `Hard.pdf` draws six of those, and all three of a core's
    openings are 750 mm, so the widest-wins contest between them was decided by
    a millimetre. The two losers were retyped as ventilators, which left the WC
    with no door and sealed the lobby off from the flat behind a vent.

    Three doorways, three walls, three different pairs of rooms - and two of
    those pairs contain no toilet at all. Asking the regions gets every one of
    them right; asking which word is nearest cannot, because the words are
    600 mm apart.
    """
    # The widest opening each toilet has, because that is its entrance.
    #
    # The rule below used to reason that an opening onto a toilet which does not
    # face outdoors must be the way in - true of a toilet with one internal
    # opening, and these have two. Half the units on `medium.pdf` back their
    # toilet onto the common corridor rather than onto the elevation, so the
    # ventilator there reads as internal, and the rule made a 680 mm slot the
    # entrance while the 990 mm doorway sat unremarked in the next wall. Both
    # are internal; only one is a door, and the difference between them is 300
    # millimetres of width, which is exactly the difference between a doorway
    # and a vent.
    def bucket(index: int) -> object | None:
        """Which toilet this opening opens into, region first, word second."""
        touching = [r for r in sides[index] if r is not None and r in toilet_regions]
        if touching:
            return ("region", min(touching))
        opening = sketch.openings[index]
        centre = opening_centre(opening, sketch.walls[opening.wall_index])
        key = _nearest_anchor(anchors, _TOILET, centre)
        return None if key is None else ("word", key)

    def between_two_other_rooms(index: int) -> bool:
        """Both sides are known regions and neither of them is a toilet.

        Only when *both* sides answered: a toilet region that failed to be cut is
        silence, not a denial, and the words are the better witness there.
        """
        left, right = sides[index]
        return (
            left is not None
            and right is not None
            and left not in toilet_regions
            and right not in toilet_regions
        )

    widest: dict[object, tuple[float, int]] = {}
    for index, (opening, context) in enumerate(zip(sketch.openings, contexts)):
        if not context.near(_TOILET, cfg.layout_toilet_radius_mm):
            continue
        if between_two_other_rooms(index):
            continue
        key = bucket(index)
        if key is None:
            continue
        if key not in widest or opening.width_px > widest[key][0]:
            widest[key] = (opening.width_px, index)
    entrances = {index for _, index in widest.values()}

    doors = ventilators = windows = 0
    untouched = 0
    for index, (opening, context) in enumerate(zip(sketch.openings, contexts)):
        if not context.near(_TOILET, cfg.layout_toilet_radius_mm):
            continue
        if between_two_other_rooms(index):
            # Near a toilet word, on neither side of a toilet. On `Hard.pdf`
            # this is the wet-core lobby's own opening into the living room,
            # which the rule had been demoting to a ventilator - a flat you
            # cannot walk into its own bathroom lobby from.
            untouched += 1
            continue
        if _tagged(opening, "W", "MD"):
            continue
        if opening.kind == "door" and _tagged(
            opening, "D", min_confidence=cfg.tag_authority_min_confidence
        ):
            # The drawing named this a door, so it is one. The rule already
            # defers to a printed W and MD and had no reason to treat D
            # differently - it is the same draughtsman writing on the same
            # sheet. What it does have is a *width* test, and on `simple.pdf`
            # the master bedroom's toilet loses that test: the D2 into it is
            # 702 mm and the V beside it measures wider, so the vent was taken
            # as the entrance and the door demoted to a second vent. The room
            # came out with no way in at all.
            continue
        if opening.width_px * mm_per_px < cfg.min_walkable_opening_mm:
            # Before anything about the envelope: an opening you cannot walk
            # through is not a way in, wherever it faces.
            ventilators += _retype(
                opening,
                "ventilator",
                "too narrow to walk through, so it lights the toilet rather "
                "than opening into it",
                cfg.layout_rule_confidence,
            )
            continue
        if context.outside >= 1:
            # Size decides. A toilet may perfectly well have a window - the
            # synthetic 1BHK has a 1.2 m one and the truth file says so - and a
            # rule that calls every opening in a bathroom wall a ventilator gets
            # that wrong with confidence. A ventilator is the small high one.
            if not _tagged(opening, "V") and (
                opening.width_px * mm_per_px > cfg.layout_ventilator_max_width_mm
            ):
                # The threshold has to cut both ways. It is the definition of a
                # ventilator on this sheet - small and high - so an opening
                # already classed as one and measured wider than it is not a
                # ventilator, and leaving it alone freezes in whatever guess was
                # made before the width was known. On these units the hall
                # window sits close enough to the toilet to be picked up here,
                # was called a ventilator off a partial 700 mm reading, and then
                # measured at 1020 mm; nothing else revisits a ventilator.
                if opening.kind == "ventilator":
                    windows += _retype(
                        opening,
                        "window",
                        "on the elevation and too wide for a ventilator, so it "
                        "is a window",
                        cfg.layout_rule_confidence,
                    )
                continue
            ventilators += _retype(
                opening,
                "ventilator",
                "a small toilet opening onto the outside is a ventilator",
                cfg.layout_rule_confidence,
            )
        elif index in entrances:
            if opening.kind in ("window", "opening") and not _tagged(opening, "V", "O"):
                # Inside the flat, the only way into a toilet is through a door.
                doors += _retype(
                    opening,
                    "door",
                    "this is the widest opening into the toilet, so it is the "
                    "way in and it is a door",
                    cfg.layout_rule_confidence,
                )
        elif opening.width_px * mm_per_px <= cfg.layout_ventilator_max_width_mm:
            # Internal, on a toilet that already has a wider way in. A second
            # opening this size lights the cubicle; it does not enter it. On
            # these plans it gives onto the common corridor, which is a
            # ventilator's normal home in an Indian walk-up.
            ventilators += _retype(
                opening,
                "ventilator",
                "the toilet is entered through a wider opening in another "
                "wall, so this smaller one lights it",
                cfg.layout_rule_confidence,
            )
    notes = []
    if doors:
        notes.append(f"{doors} toilet entrances corrected to doors")
    if ventilators:
        notes.append(f"{ventilators} toilet openings on the envelope corrected to ventilators")
    if windows:
        notes.append(f"{windows} openings too wide for a ventilator corrected to windows")
    if untouched:
        notes.append(
            f"{untouched} opening(s) near a toilet word left alone - the regions either "
            "side of them are not toilets"
        )
    return notes


# -- 3. the kitchen --------------------------------------------------------- #
def _nearest_anchor(
    anchors: list[RoomAnchor], key: str, point: Point
) -> int | None:
    """Index of the nearest printed room word of this type, if there is one."""
    candidates = [i for i, a in enumerate(anchors) if a.key == key]
    if not candidates:
        return None
    return min(candidates, key=lambda i: (anchors[i].centre - point).norm())


def _rule_kitchen_passage(
    sketch: PlanSketch, contexts: list[OpeningContext], cfg: PipelineSettings
) -> list[str]:
    """Kitchen to hall is an archway, where nothing is drawn in it.

    These plans print ``O`` there - a cased opening, no leaf - and the sheet is
    right: an Indian residential kitchen opens onto the hall through a plain
    passage. The guard is that *nothing is drawn in the gap*. Where a swing arc
    is drawn between kitchen and hall there is a door and this rule says
    nothing, which is what keeps it from stripping the doors off drawings whose
    kitchens really are closed.
    """
    # The same two-legged guard `_classify` uses for a leafless gap, and for the
    # same reason. "Nothing is drawn in it" is only evidence when the
    # draughtsman labels openings at all: on this sheet the kitchen passages
    # carry an O and the doors carry a D, so an untagged gap between kitchen and
    # hall is a statement. On a sheet with no tags anywhere it is not, and
    # applying the rule there turned the synthetic 1BHK's kitchen door - which
    # is drawn, with an arc - into an archway.
    tagged = sum(1 for o in sketch.openings if o.tag)
    if tagged < cfg.min_tags_before_absence_is_evidence:
        return []

    changed = 0
    for opening, context in zip(sketch.openings, contexts):
        # The confidence floor applies here and not in the envelope rule,
        # because this rule's own evidence is stronger. The envelope rule knows
        # only that a wall faces outdoors, which a balcony door also does; this
        # one knows which two rooms the opening joins, from words read at 96%
        # eight times over. Against that, a ``D`` scraped out of a twenty-pixel
        # glyph at 46% is the weaker reading of the same drawing.
        if opening.kind != "door" or _tagged(
            opening, "D", "MD", min_confidence=cfg.tag_authority_min_confidence
        ):
            continue
        if context.outside:
            continue
        # The kitchen must be the room this opening serves - it is the nearest
        # word to it - and the hall must be reachable from it. Requiring the
        # hall to be the *second* nearest word does not survive contact with a
        # real sheet: in these units the BEDROOM label is printed closer to the
        # kitchen archway than the HALL label is, because the hall is a long
        # room and its word sits in the middle of it.
        if context.serves != _KITCHEN:
            continue
        if not context.near(_LIVING, cfg.layout_room_radius_mm):
            continue
        if context.near(_TOILET, cfg.layout_toilet_radius_mm):
            continue
        if opening.evidence.get("swing_side_ink", 0.0) >= cfg.layout_leaf_ink_floor:
            continue  # a leaf is drawn here; the drawing means a door
        changed += _retype(
            opening,
            "opening",
            "between the kitchen and the hall with no leaf drawn in it, so it is an "
            "open passage rather than a door",
            cfg.layout_rule_confidence,
        )
    return [f"{changed} kitchen passages corrected from doors to open archways"] if changed else []


# -- 4. one main door per unit ---------------------------------------------- #
def _rule_one_main_door(
    sketch: PlanSketch,
    contexts: list[OpeningContext],
    anchors: list[RoomAnchor],
    mm_per_px: float,
    cfg: PipelineSettings,
) -> list[str]:
    """A unit has one front door. Keep the best, demote the rest.

    Duplicates arrive two ways and both are visible on ``medium.pdf``: a single
    doorway detected twice because a mullion in the middle of it split the gap,
    and a second ``MD`` tag on the far side of the corridor claiming the same
    opening. Grouping is by the hall the door serves, which is the definition of
    "a unit" this drawing supports - eight HALL words, eight front doors.
    """
    halls = [a for a in anchors if a.key == _LIVING]
    if not halls:
        return []

    groups: dict[int, list[int]] = {}
    for index, (opening, context) in enumerate(zip(sketch.openings, contexts)):
        if opening.kind != "door":
            continue
        if not (_tagged(opening, "MD") or context.serves == _LIVING):
            continue
        if not _tagged(opening, "MD"):
            continue
        centre = opening_centre(opening, sketch.walls[opening.wall_index])
        nearest = min(range(len(halls)), key=lambda h: (halls[h].centre - centre).norm())
        if (halls[nearest].centre - centre).norm() * mm_per_px > cfg.layout_room_radius_mm:
            continue
        groups.setdefault(nearest, []).append(index)

    demoted = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        keep = max(indices, key=lambda i: (sketch.openings[i].width_px, sketch.openings[i].confidence))
        for index in indices:
            if index == keep:
                continue
            opening = sketch.openings[index]
            opening.notes.append(
                "a second main door onto the same hall; this unit has one front door, "
                "so this one is dropped"
            )
            opening.kind = "__drop__"
            demoted += 1

    if demoted:
        # The mask is taken *before* the list is rewritten. Filtering
        # ``sketch.openings`` first and then zipping the shortened list against
        # the full ``contexts`` pairs every opening with the wrong context from
        # the first drop onwards, and every rule after this one then reasons
        # about the wrong neighbours.
        keep_mask = [o.kind != "__drop__" for o in sketch.openings]
        sketch.openings[:] = [o for o, k in zip(sketch.openings, keep_mask) if k]
        contexts[:] = [c for c, k in zip(contexts, keep_mask) if k]
    return [f"Dropped {demoted} duplicate main doors - a unit has one front door"] if demoted else []


# -- 5. one door per toilet -------------------------------------------------- #
def _rule_one_toilet_door(
    sketch: PlanSketch,
    contexts: list[OpeningContext],
    anchors: list[RoomAnchor],
    mm_per_px: float,
    cfg: PipelineSettings,
) -> list[str]:
    """A 1.7 x 1.2 m toilet is entered once. Keep the door that was seen.

    These sheets label the toilet's door ``D1`` and the bedroom's ``D``, and the
    table in stage 5 knows the difference - ``D1`` belongs in the wall between
    the toilet and the room it opens off, ``D`` in the wall between the hall and
    the bedroom. **OCR cannot tell them apart.** The ``1`` is a single stroke set
    against a wall line at 8 px type, and measured on this drawing it is never
    read: every one of the fourteen door tags comes back as a bare ``D``.

    So both tags ask for the same thing, and where the toilet's own door had
    already been measured in its north wall, the second tag was inserted into
    the nearest *other* wall that separates a toilet from a hall - which is the
    toilet's west wall. The result is a cubicle with two doorways, one of them
    into a room it does not adjoin.

    The count settles what the glyph cannot. Duplicates are grouped by the
    toilet they serve, and the survivor is the one the drawing was actually seen
    to contain: a measured opening beats one placed at a tag, because the first
    is evidence and the second is inference.
    """
    toilets = [a for a in anchors if a.key == _TOILET]
    if not toilets:
        return []

    groups: dict[int, list[int]] = {}
    for index, (opening, context) in enumerate(zip(sketch.openings, contexts)):
        if opening.kind != "door" or _tagged(opening, "MD"):
            continue
        # ``serves`` - the toilet is the *nearest* printed room word - not
        # ``near`` within the toilet radius. The bedroom's own door is well
        # inside that radius on this plan, so the looser test grouped it with
        # the toilet's and dropped seven doors where five were spurious. The
        # nearest word to a doorway is the room the doorway belongs to.
        if context.serves != _TOILET:
            continue
        centre = opening_centre(opening, sketch.walls[opening.wall_index])
        nearest = min(range(len(toilets)), key=lambda t: (toilets[t].centre - centre).norm())
        if (toilets[nearest].centre - centre).norm() * mm_per_px > cfg.layout_toilet_radius_mm:
            continue
        groups.setdefault(nearest, []).append(index)

    dropped = 0
    for indices in groups.values():
        measured = [
            i for i in indices
            if not sketch.openings[i].evidence.get("inserted_from_tag")
        ]
        inferred = [i for i in indices if i not in measured]
        # Only an *inferred* opening may lose, and only to an opening that was
        # actually measured. Ranking the group and keeping the best drops a real
        # doorway whenever two of them share a toilet as their nearest word,
        # which on this plan is most units - it took the door count from 28 to
        # 21 against a drawn 24. A tag says an opening exists; it is poor
        # evidence about which wall, and no evidence at all against a wall we
        # have seen a hole in.
        if not measured or not inferred:
            continue
        for index in inferred:
            sketch.openings[index].notes.append(
                "a second doorway into the same toilet; the drawing prints D1 for the "
                "toilet and D for the bedroom and OCR reads both as D, so this one is "
                "the bedroom's door placed on the wrong wall and is dropped"
            )
            sketch.openings[index].kind = "__drop__"
            dropped += 1

    if dropped:
        keep_mask = [o.kind != "__drop__" for o in sketch.openings]
        sketch.openings[:] = [o for o, k in zip(sketch.openings, keep_mask) if k]
        contexts[:] = [c for c, k in zip(contexts, keep_mask) if k]
    return (
        [f"Dropped {dropped} duplicate toilet doors - a toilet is entered once"]
        if dropped else []
    )


# -- hygiene: things that are not openings at all --------------------------- #
def _drop_stair_treads(
    sketch: PlanSketch, mm_per_px: float, cfg: PipelineSettings
) -> list[str]:
    """A run of narrow evenly-spaced gaps in one wall is a stair, not doors.

    The dog-legged stair at this building's entrance came back as **eight doors**
    of 258-272 mm, one per nosing, because a tread drawn across a wall run reads
    as a gap the same way a doorway does. They are wrong on their own account,
    and they were also poisoning the width of every door on the sheet: the
    conventional width for an opening the detector missed is taken from the
    median of the ones it found, and with eight 265 mm treads in that median
    every inserted door was placed 465 mm wide - half a door.
    """
    narrow_mm = cfg.door_width_range_mm[0] * cfg.layout_stair_tread_fraction
    candidates: list[tuple[int, Point, float]] = []
    for index, opening in enumerate(sketch.openings):
        if opening.tag or opening.width_px * mm_per_px > narrow_mm:
            continue
        wall = sketch.walls[opening.wall_index]
        candidates.append((index, opening_centre(opening, wall), opening.width_px))
    if len(candidates) < cfg.layout_stair_min_treads:
        return []

    # Clustered in the page, not grouped by wall. A flight crosses whatever wall
    # runs happen to lie under it, and on this drawing its nine treads came back
    # split across two of them - so grouping by wall found five treads in one
    # place, four in another, and had to decide twice whether either was a
    # stair. Where they *are* is the signal.
    clusters: list[list[int]] = []
    centres: list[list[Point]] = []
    for index, centre, width in candidates:
        reach = max(width * cfg.layout_stair_cluster_widths, 8.0)
        for cluster, points in zip(clusters, centres):
            if any((centre - p).norm() <= reach for p in points):
                cluster.append(index)
                points.append(centre)
                break
        else:
            clusters.append([index])
            centres.append([centre])

    dropped: set[int] = set()
    for cluster in clusters:
        if len(cluster) >= cfg.layout_stair_min_treads:
            dropped.update(cluster)

    if not dropped:
        return []
    sketch.openings[:] = [o for i, o in enumerate(sketch.openings) if i not in dropped]
    return [
        f"Dropped {len(dropped)} narrow evenly-spaced gaps read as doors - that is a "
        "stair's treads crossing a wall run, not a row of doorways"
    ]


def _drop_duplicate_openings(
    sketch: PlanSketch, mm_per_px: float, cfg: PipelineSettings
) -> list[str]:
    """Two openings overlapping in one wall are one opening found twice."""
    order = sorted(
        range(len(sketch.openings)),
        key=lambda i: (
            sketch.openings[i].source != "tag",
            -sketch.openings[i].width_px,
            -sketch.openings[i].confidence,
        ),
    )
    kept: list[int] = []
    dropped: set[int] = set()
    for index in order:
        opening = sketch.openings[index]
        clash = False
        for other_index in kept:
            other = sketch.openings[other_index]
            if other.wall_index != opening.wall_index:
                continue
            separation = abs(other.centre_along_px - opening.centre_along_px)
            if separation < (other.width_px + opening.width_px) * 0.5 * cfg.layout_overlap_fraction:
                clash = True
                break
        if clash:
            dropped.add(index)
        else:
            kept.append(index)
    if not dropped:
        return []
    sketch.openings[:] = [o for i, o in enumerate(sketch.openings) if i not in dropped]
    return [
        f"Merged {len(dropped)} openings that overlapped another in the same wall - one "
        "doorway found twice is still one doorway"
    ]
