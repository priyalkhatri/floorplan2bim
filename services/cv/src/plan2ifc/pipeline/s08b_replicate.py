"""Stage 8b - One plate, N storeys.

This is the *assumption* half of multi-storey support, and it is worth being
blunt about what it is not. Given several plates - a page per floor - each floor
is evidence about itself and the pipeline reads it (that is case A in
``docs/MULTI_STOREY.md`` §2, and it does not exist yet). Given one plate and a
user who says the building is G+3, there is no evidence about the upper floors at
all. All we really know is that a staircase leaves the floor we can see.

So replication is a guess, and the design decision that follows from that is the
whole point of this module: **the guess is recorded on every element it
produces**, not summarised once in a stage note. A note on the report is read
during review and then thrown away; a note on the wall survives into the IFC and
is still there in six months when somebody opens the file and wonders why the
third floor has an entrance lobby.

What this does not solve
------------------------
An upper floor that genuinely differs - no lobby, a different unit mix, a terrace
- comes out wrong, and wrong in a way that looks right. Replication is not floor
plan reconstruction and cannot become it by being more careful. The per-element
note is the mitigation, and it is a disclosure, not a fix.

Element identity
----------------
Replicated elements get **new ids**, derived deterministically from the original
id and the level. The alternative - reusing the ground floor's ids, which is what
"deep copy" most naturally means - breaks three things quietly:

* ``BuildingModel.openings_of(wall_id)`` would return that wall's openings *on
  every floor*, so wall quantities would net off three floors of windows;
* ``BuildingModel.wall_by_id`` would return whichever storey came first;
* the writer's ``{wall.id: entity}`` map in ``add_openings`` would collapse, and
  every floor's openings would host onto the topmost floor's walls.

None of those raise. All of them produce a file that opens. Unique ids make the
whole class impossible rather than handled, which is why the storey-keyed
GlobalIds from step 2 are now belt-and-braces on this path rather than the only
defence - they still matter for any model built by hand or arriving from an older
client, which is exactly what ``tests/test_multi_storey.py`` exercises.

Ordering
--------
Runs **after** ``review.apply_patch``, never before. Corrections are made against
the ground plate the user can actually see, and the corrected plate is what gets
copied upwards. Running it first would mean a user fixing a wall on the ground
floor fixes it only there, and the same wrong wall stays on floors 1..N.
"""

from __future__ import annotations

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import (
    BuildingModel,
    Covering,
    Opening,
    Severity,
    Space,
    Storey,
    Wall,
    stable_id,
    storey_id_for,
)

REPLICA_NOTE = "replicated from the ground-floor plate; this storey was not drawn"

#: Indian and British practice, which is what these drawings use: the floor at
#: grade is the Ground Floor and the one above it is the First Floor. Getting
#: this wrong is not cosmetic - a "First Floor" that means grade level is an
#: off-by-one that propagates into every schedule downstream.
_ORDINALS = (
    "Ground", "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh",
    "Eighth", "Ninth", "Tenth", "Eleventh", "Twelfth",
)


def storey_name(level: int) -> str:
    if level < len(_ORDINALS):
        return f"{_ORDINALS[level]} Floor"
    return f"Floor {level}"


def _replica_id(original_id: str, level: int) -> str:
    """A new id for ``original_id`` on ``level``, stable across re-runs.

    Keeps the original's prefix so ``wall_``/``opn_``/``spc_``/``cov_`` still
    identify the kind at a glance in a debug dump.
    """
    prefix = original_id.split("_", 1)[0] or "el"
    return stable_id(prefix, original_id, level)


def copy_storey_elements(
    model: BuildingModel, base: Storey, storey: Storey, level: int, factor: float
) -> None:
    """Copy everything standing on ``base`` onto ``storey``, in place.

    ``level`` salts the new ids and nothing else; it only has to differ between
    copies of the same base. Appends to the model's element lists - the storey
    itself must already be in ``model.storeys``, because the writer resolves an
    element's placement through it.
    """
    wall_ids: dict[str, str] = {}
    for wall in list(model.walls):
        if wall.storey_id != base.id:
            continue
        copy = wall.model_copy(deep=True)
        copy.id = _replica_id(wall.id, level)
        copy.storey_id = storey.id
        copy.confidence = round(wall.confidence * factor, 3)
        copy.notes = [*wall.notes, REPLICA_NOTE]
        wall_ids[wall.id] = copy.id
        model.walls.append(copy)

    opening_ids: dict[str, str] = {}
    for opening in list(model.openings):
        if opening.storey_id != base.id or opening.wall_id not in wall_ids:
            continue
        copy = opening.model_copy(deep=True)
        copy.id = _replica_id(opening.id, level)
        copy.wall_id = wall_ids[opening.wall_id]
        copy.storey_id = storey.id
        copy.confidence = round(opening.confidence * factor, 3)
        copy.notes = [*opening.notes, REPLICA_NOTE]
        opening_ids[opening.id] = copy.id
        model.openings.append(copy)

    for space in list(model.spaces):
        if space.storey_id != base.id:
            continue
        copy = space.model_copy(deep=True)
        copy.id = _replica_id(space.id, level)
        copy.storey_id = storey.id
        copy.confidence = round(space.confidence * factor, 3)
        copy.notes = [*space.notes, REPLICA_NOTE]
        model.spaces.append(copy)

    for covering in list(model.coverings):
        # A chajja is derived from an opening, so it can only be copied where
        # its opening was. If the opening did not make it, neither does this.
        if covering.storey_id != base.id:
            continue
        if covering.opening_id not in opening_ids or covering.wall_id not in wall_ids:
            continue
        copy = covering.model_copy(deep=True)
        copy.id = _replica_id(covering.id, level)
        copy.opening_id = opening_ids[covering.opening_id]
        copy.wall_id = wall_ids[covering.wall_id]
        copy.storey_id = storey.id
        copy.notes = [*covering.notes, REPLICA_NOTE]
        model.coverings.append(copy)


def replicate(
    model: BuildingModel,
    *,
    storey_count: int,
    floor_to_floor_mm: float,
    cfg: PipelineSettings,
    base_level: int = 0,
) -> tuple[BuildingModel, list[str]]:
    """Copy the single drawn plate up to ``storey_count`` storeys.

    ``base_level`` is the floor number the drawn plate sits at, so that a sheet
    titled "1ST TO 4TH FLOOR PLAN" produces First, Second, Third, Fourth rather
    than four floors starting at the ground. It is 0 for every ordinary plate
    and the naming is then exactly what it always was.

    Returns the model and stage notes. At ``storey_count <= 1`` the model is
    returned **unchanged and unwrapped** - not a copy - so that the single-storey
    path is a true no-op down to the byte, which is what
    ``eval/ifc_baseline.json`` checks.
    """
    if storey_count <= 1:
        return model, []
    if len(model.storeys) > 1:
        # Several plates were read, so each floor already has its own evidence.
        # Replicating on top of that would overwrite observation with assumption.
        return model, [
            f"{len(model.storeys)} storeys came from the drawing itself; "
            "the requested storey count was ignored rather than overwriting them"
        ]

    base = model.storeys[0]
    factor = cfg.replicated_confidence_factor

    for level in range(1, storey_count):
        name = storey_name(base_level + level)
        storey = Storey(
            id=storey_id_for(base_level + level, name),
            name=name,
            elevation_mm=base.elevation_mm + level * floor_to_floor_mm,
            height_mm=base.height_mm,
            source="replicated",
            source_page=None,
            notes=[REPLICA_NOTE],
        )
        model.storeys.append(storey)
        copy_storey_elements(model, base, storey, level, factor)

    top = model.storeys[-1]
    notes = [
        f"Replicated the ground-floor plate to {storey_count} storeys at "
        f"{floor_to_floor_mm:.0f} mm floor to floor; ridge of the top storey at "
        f"{top.elevation_mm + top.height_mm:.0f} mm. "
        f"{storey_count - 1} of {storey_count} storeys were never drawn.",
    ]
    model.add_diagnostic(
        stage="replicate",
        code="storeys_replicated",
        severity=Severity.WARN,
        message=(
            f"Floors 1-{storey_count - 1} are copies of the ground-floor plate. "
            "Nothing in the drawing describes them: if any upper floor differs - a "
            "different unit mix, no entrance lobby, a terrace - this model is wrong "
            "there and will not look wrong."
        ),
        element_ids=[s.id for s in model.storeys if s.source == "replicated"],
    )
    return model, notes


def expand_typical(
    model: BuildingModel,
    spans: dict[str, tuple[int, int]],
    *,
    floor_to_floor_mm: float,
    cfg: PipelineSettings,
) -> tuple[BuildingModel, list[str]]:
    """Fill in the floors a sheet is titled for but drawn once.

    ``spans`` maps a storey id to ``(span, base_number)``: how many floors that
    one sheet stands for, and which floor number it starts at. A set of GROUND /
    "1ST TO 4TH FLOOR" / TERRACE is three drawings of a six-storey building, and
    the three floors between are neither drawn nor absent - the drawing says
    they exist and says they look like this.

    This is the same assumption :func:`replicate` makes and it is labelled the
    same way, element by element. The difference is only where the number came
    from: there, the user; here, the sheet's own title block. Neither is a guess
    from geometry, which is the line ``docs/MULTI_STOREY.md`` §3.6 draws.

    Storeys stay ordered by elevation, because the copies are spliced in behind
    the sheet they came from rather than appended.
    """
    if not any(span > 1 for span, _ in spans.values()):
        return model, []

    factor = cfg.replicated_confidence_factor
    ordered: list[Storey] = []
    added = 0
    for base in list(model.storeys):
        ordered.append(base)
        span, base_number = spans.get(base.id, (1, 0))
        for step in range(1, max(1, span)):
            name = storey_name(base_number + step)
            storey = Storey(
                id=storey_id_for(base_number + step, name),
                name=name,
                elevation_mm=base.elevation_mm + step * floor_to_floor_mm,
                height_mm=base.height_mm,
                source="replicated",
                source_page=base.source_page,
                notes=[
                    f"{base.name} is drawn once and titled for {span} floors; this is one "
                    "of the copies, and it was not drawn"
                ],
            )
            ordered.append(storey)
            # The salt has to be unique against every other copy in the model,
            # not just against this base's - two typical ranges in one set would
            # otherwise both produce a "level 1" copy of a same-id wall.
            copy_storey_elements(model, base, storey, base_number + step, factor)
            added += 1

    model.storeys = ordered
    covered = ", ".join(
        f"{storey.name} stands for {spans[storey.id][0]} floors"
        for storey in model.storeys
        if storey.id in spans and spans[storey.id][0] > 1
    )
    model.add_diagnostic(
        stage="replicate",
        code="typical_floors_expanded",
        severity=Severity.WARN,
        message=(
            f"{covered}. The floors between were copied from it because the title block "
            "says they repeat, not because they were drawn. If any of them differs, the "
            "model is wrong there and will not look wrong."
        ),
        element_ids=[s.id for s in model.storeys if s.source == "replicated"],
    )
    return model, [
        f"Expanded {covered} into {added} copied storeys, on the sheet's own authority; "
        f"the building now has {len(model.storeys)} storeys, {added} of which were "
        "never drawn."
    ]


def replicated_elements(model: BuildingModel) -> list[Wall | Opening | Space | Covering]:
    """Every element standing on a storey that was never drawn."""
    assumed = {s.id for s in model.storeys if s.source == "replicated"}
    return [
        element
        for element in (*model.walls, *model.openings, *model.spaces, *model.coverings)
        if element.storey_id in assumed
    ]
