"""The human-in-the-loop contract (stage 7 of the brief's reference pipeline).

Design rule: **the user edits a patch, never the model.**

A ``ReviewPatch`` is a small, declarative, JSON-serialisable set of corrections.
It is stored alongside the job and re-applied to the freshly computed model on
every solve. Three consequences, all of which the brief asks for:

* **Re-runnable.** Improve the detector, re-run the job, and the user's
  corrections still apply - they were never baked into geometry.
* **Deterministic.** Patch application is a pure function of (model, patch), and
  operations are applied in a fixed order, so the same pair always yields the
  same building.
* **A training signal.** Every patch is a labelled diff between what the machine
  said and what a human knows. ``plan2ifc.eval`` can replay a corpus of patches
  to measure whether a detector change reduces the corrections users had to make
  - which is the honest definition of "better" for this product.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from plan2ifc.domain import BuildingModel, LabelSource, Opening, Point, Severity, Space, Wall
from plan2ifc.semantics import lexicon


class WallEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deleted: bool = False
    start: Point | None = None
    end: Point | None = None
    thickness_mm: float | None = Field(default=None, gt=0)
    height_mm: float | None = Field(default=None, gt=0)
    is_external: bool | None = None


class NewWall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    start: Point
    end: Point
    thickness_mm: float = Field(default=115.0, gt=0)
    height_mm: float | None = Field(default=None, gt=0)


class OpeningEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deleted: bool = False
    kind: Literal["door", "window", "ventilator", "opening"] | None = None
    width_mm: float | None = Field(default=None, gt=0)
    height_mm: float | None = Field(default=None, gt=0)
    sill_mm: float | None = Field(default=None, ge=0)
    distance_along_mm: float | None = Field(default=None, ge=0)


class SpaceEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deleted: bool = False
    name: str | None = None


class ReviewPatch(BaseModel):
    """Everything a user can correct in the confirm gate."""

    model_config = ConfigDict(extra="forbid")

    scale_mm_per_px: float | None = Field(
        default=None, gt=0,
        description="Overrides calibration outright. Set either directly or by "
        "drawing a reference line of known length in the UI.",
    )
    storey_height_mm: float | None = Field(default=None, gt=0)
    default_wall_height_mm: float | None = Field(default=None, gt=0)
    storey_count: int | None = Field(
        default=None, ge=1, le=40,
        description="How many floors the building has. Defaults to 1 and is "
        "**never inferred from geometry**: a floor plan cannot tell you how many "
        "times it repeats, and a pipeline that guesses would be asserting a "
        "storey count it has no evidence for. The user is the only source. An "
        "internal staircase is evidence that there *are* more floors, which is "
        "why it raises a review note, but it says nothing about how many.",
    )
    floor_to_floor_height_mm: float | None = Field(
        default=None, gt=0,
        description="Vertical spacing between storey datums. Distinct from "
        "storey_height_mm, which is the clear height a space is extruded to: "
        "floor to floor also contains the slab. Defaults to storey_height_mm, "
        "which for these drawings' 10'-0\" is close enough to be the right "
        "default and wrong enough to be worth overriding on a real project.",
    )
    walls: dict[str, WallEdit] = Field(default_factory=dict)
    new_walls: list[NewWall] = Field(default_factory=list)
    openings: dict[str, OpeningEdit] = Field(default_factory=dict)
    spaces: dict[str, SpaceEdit] = Field(default_factory=dict)

    @property
    def storeys(self) -> int:
        """The requested storey count, resolved. Unset means a single floor."""
        return self.storey_count or 1

    def is_empty(self) -> bool:
        return not any(
            (
                self.scale_mm_per_px,
                self.storey_height_mm,
                self.default_wall_height_mm,
                # A count of 1 is the default, not an edit; only asking for more
                # than one floor is a decision the user actually made.
                self.storeys > 1,
                self.floor_to_floor_height_mm,
                self.walls,
                self.new_walls,
                self.openings,
                self.spaces,
            )
        )

    def edit_count(self) -> int:
        return (
            len(self.walls)
            + len(self.new_walls)
            + len(self.openings)
            + len(self.spaces)
            + sum(1 for v in (self.scale_mm_per_px, self.storey_height_mm) if v)
            + (1 if self.storeys > 1 else 0)
        )


def apply_patch(model: BuildingModel, patch: ReviewPatch) -> BuildingModel:
    """Apply a patch to a model. Pure - the input model is not mutated.

    Note that ``scale_mm_per_px`` is *not* handled here: changing the scale
    changes the geometry of everything, so it is fed back into stage 8 and the
    model is rebuilt. Everything else is a local edit and is applied directly.
    """
    result = model.model_copy(deep=True)

    if patch.storey_height_mm:
        # Every storey, not just the ground one. The clear height is a property
        # of the building on these drawings, and setting it on storeys[0] alone
        # left a G+3 with one corrected floor and three at the default - which
        # reads as a fixed model right up until somebody measures the second
        # floor.
        for storey in result.storeys:
            storey.height_mm = patch.storey_height_mm

    default_height = patch.default_wall_height_mm or patch.storey_height_mm

    # -- walls -------------------------------------------------------------- #
    kept_walls: list[Wall] = []
    removed_wall_ids: set[str] = set()
    for wall in result.walls:
        edit = patch.walls.get(wall.id)
        if edit is None:
            if default_height:
                wall.height_mm = default_height
            kept_walls.append(wall)
            continue
        if edit.deleted:
            removed_wall_ids.add(wall.id)
            continue
        if edit.start is not None:
            wall.start = edit.start
        if edit.end is not None:
            wall.end = edit.end
        if edit.thickness_mm is not None:
            wall.thickness_mm = edit.thickness_mm
        if edit.height_mm is not None:
            wall.height_mm = edit.height_mm
        elif default_height:
            wall.height_mm = default_height
        if edit.is_external is not None:
            wall.is_external = edit.is_external
        wall.confidence = 1.0
        wall.notes.append("corrected by user")
        kept_walls.append(wall)

    for new in patch.new_walls:
        kept_walls.append(
            Wall(
                id=new.id,
                start=new.start,
                end=new.end,
                thickness_mm=new.thickness_mm,
                height_mm=new.height_mm or default_height or result.storey.height_mm,
                confidence=1.0,
                notes=["added by user"],
            )
        )
    result.walls = kept_walls

    # -- openings ----------------------------------------------------------- #
    kept_openings: list[Opening] = []
    for opening in result.openings:
        if opening.wall_id in removed_wall_ids:
            continue  # an opening cannot outlive its host wall
        edit = patch.openings.get(opening.id)
        if edit is None:
            kept_openings.append(opening)
            continue
        if edit.deleted:
            continue
        if edit.kind is not None:
            opening.kind = edit.kind
        if edit.width_mm is not None:
            opening.width_mm = edit.width_mm
        if edit.height_mm is not None:
            opening.height_mm = edit.height_mm
        if edit.sill_mm is not None:
            opening.sill_mm = edit.sill_mm
        if edit.distance_along_mm is not None:
            opening.distance_along_mm = edit.distance_along_mm
        opening.confidence = 1.0
        opening.notes.append("corrected by user")
        kept_openings.append(opening)
    result.openings = kept_openings

    # -- spaces ------------------------------------------------------------- #
    kept_spaces = []
    for space in result.spaces:
        edit = patch.spaces.get(space.id)
        if edit is None:
            kept_spaces.append(space)
            continue
        if edit.deleted:
            continue
        if edit.name:
            space.name = edit.name
            space.label_source = LabelSource.USER
            space.confidence = 1.0
        kept_spaces.append(space)
    result.spaces = kept_spaces

    if not patch.is_empty():
        result.add_diagnostic(
            stage="review",
            code="user_corrections_applied",
            severity=Severity.INFO,
            message=f"{patch.edit_count()} user corrections applied before solving",
        )
    return result


def _is_staircase(space: Space) -> bool:
    room_type = lexicon.ALIAS_INDEX.get(space.name.lower().rstrip(" 0123456789"))
    return room_type is not None and room_type.key == "staircase"


def summarise_for_review(model: BuildingModel) -> dict:
    """What the confirm gate should draw the user's attention to, ranked.

    The UI shows this list first. It is the difference between "here is a model,
    check it" (which nobody does) and "these six things are probably wrong"
    (which people fix in ninety seconds).

    **Repeated findings are grouped.** An earlier version emitted one row per
    low-confidence wall and produced eighteen entries, twelve of which said the
    same sentence about different walls. That is not a review list, it is a wall
    of text, and a user scrolling past it is strictly worse off than a user shown
    three real problems. One row per *class* of problem, carrying every affected
    element id so the canvas can still highlight them all.

    A short list here is the goal, not a target to game: each entry should
    correspond to something a human genuinely has to decide. If this list is long
    on a clean drawing, the detector is miscalibrated - fix the detector, not the
    threshold.
    """
    items: list[dict] = []

    # An internal staircase is the drawing telling us there are floors it does
    # not show. It is evidence for "more than one" and evidence for nothing else
    # - the plan cannot say how many - so this asks rather than guesses. Keyed
    # off a room the drawing *named*, not off geometry: the same tag-authority
    # rule the opening stage runs on.
    if len(model.storeys) == 1:
        stairs = [s for s in model.spaces if _is_staircase(s)]
        # A sheet that calls itself a typical floor has said, in words, that it
        # repeats - and unlike the staircase this needs no room to have been
        # named for us to see it. Both are evidence for "more than one" and
        # neither says how many, so both ask the same question.
        typical = "typical" in model.storeys[0].name.lower()
        if stairs or typical:
            items.append(
                {
                    "kind": "storey",
                    "severity": "medium",
                    "message": (
                        (
                            "This sheet calls itself a typical floor plan, so it is one "
                            "floor of a taller building drawn once."
                            if typical
                            else "This plan has an internal staircase, so it is probably "
                            "one floor of a taller building."
                        )
                        + " The drawing cannot say how many floors there are - set the "
                        "storey count in the confirm gate."
                    ),
                    "element_ids": [s.id for s in stairs],
                }
            )

    if model.scale.confidence < 0.6:
        items.append(
            {
                "kind": "scale",
                "severity": "high" if model.scale.confidence < 0.4 else "medium",
                "message": f"Scale is {model.scale.confidence:.0%} confident "
                           f"({model.scale.method.value.replace('_', ' ')}). "
                           "Every dimension depends on this.",
                "element_ids": [],
            }
        )

    low_walls = [w for w in model.walls if w.confidence < 0.5]
    if low_walls:
        worst = min(w.confidence for w in low_walls)
        items.append(
            {
                "kind": "wall",
                "severity": "medium" if len(low_walls) < len(model.walls) * 0.25 else "high",
                "message": (
                    f"{len(low_walls)} of {len(model.walls)} walls are below 50% confidence "
                    f"(worst {worst:.0%}) - the ink under them is uneven, so they may be "
                    "dimension lines or furniture edges rather than masonry."
                ),
                "element_ids": [w.id for w in low_walls],
            }
        )

    unsure_openings = [o for o in model.openings if o.confidence < 0.55]
    if unsure_openings:
        items.append(
            {
                "kind": "opening",
                "severity": "medium",
                "message": (
                    f"{len(unsure_openings)} of {len(model.openings)} openings could be either "
                    "a door or a window; the drawing gives no clear symbol either way."
                ),
                "element_ids": [o.id for o in unsure_openings],
            }
        )

    unnamed = [s for s in model.spaces if s.confidence < 0.5]
    if unnamed:
        items.append(
            {
                "kind": "space",
                "severity": "low",
                "message": (
                    f"{len(unnamed)} of {len(model.spaces)} rooms were named from their area "
                    "rather than from a label the drawing actually prints."
                ),
                "element_ids": [s.id for s in unnamed],
            }
        )

    # Area mismatches stay itemised: each one is a specific, checkable claim
    # against a number printed on the drawing, and the room it names matters.
    for space in model.spaces:
        if space.printed_area_m2:
            error = abs(space.area_m2 - space.printed_area_m2) / space.printed_area_m2
            if error > 0.08:
                items.append(
                    {
                        "kind": "space",
                        "severity": "high",
                        "message": f'"{space.name}" measures {space.area_m2:.1f} m2 but the drawing '
                                   f"prints {space.printed_area_m2:.1f} m2 ({error:.0%} out).",
                        "element_ids": [space.id],
                    }
                )

    rank = {"high": 0, "medium": 1, "low": 2}
    items.sort(key=lambda i: rank[i["severity"]])
    return {"needs_attention": items, "count": len(items)}
