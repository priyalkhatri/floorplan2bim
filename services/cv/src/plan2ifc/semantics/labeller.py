"""Room naming: deterministic first, LLM only as an optional last resort.

This module is where the brief's "LLMs are excellent labellers and poor rulers"
lesson is enforced *architecturally* rather than by good intentions:

* The LLM is handed **text and an area number**. It is never handed an image,
  never asked for a coordinate, and its output is constrained to a key from
  :data:`plan2ifc.semantics.lexicon.ROOM_TYPES`. If it returns anything else the
  result is discarded. It is impossible for this code path to move a wall.
* It runs **only** on rooms the deterministic path could not name, and only if
  explicitly enabled. On a clean plan the LLM is never called at all, so the
  default cost per conversion is zero and the default pipeline is deterministic.
* Results are **cached by content hash**, so a re-run of the same job is
  deterministic even with the LLM on - which is the only way to satisfy the
  brief's "randomness is acceptable only where you can bound it".

The deterministic path itself is three tiers, tried in order:

  1. exact alias match on an OCR token
  2. fuzzy match (RapidFuzz token-set ratio) to absorb OCR damage -
     ``BEDR00M`` -> ``bedroom``, ``KJTCHEN`` -> ``kitchen``
  3. area heuristic, which yields a low-confidence proposal, never a claim
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import LabelSource, polygon_centroid
from plan2ifc.semantics import lexicon
from plan2ifc.sketch import SketchRoom

_FUZZY_ACCEPT = 82  # RapidFuzz score out of 100


@dataclass
class LabelDecision:
    name: str
    source: LabelSource
    confidence: float
    detail: str = ""

    suggestion: str = ""
    """A name we can propose but cannot justify from the drawing.

    Kept apart from :attr:`name` on purpose. An area-band guess is worth
    offering as a one-click fix in the review panel; it is not worth asserting
    as the room's identity, because a fabricated name is indistinguishable from
    a read one once it is in the IFC.
    """


def label_rooms(
    rooms: list[SketchRoom], areas_m2: list[float], cfg: PipelineSettings
) -> tuple[list[LabelDecision], list[str]]:
    notes: list[str] = []
    decisions = [_deterministic_label(room, area) for room, area in zip(rooms, areas_m2)]

    unresolved = [
        i for i, d in enumerate(decisions)
        if d.source in (LabelSource.UNKNOWN, LabelSource.AREA_HEURISTIC)
    ]
    resolved_count = len(decisions) - len(unresolved)
    notes.append(f"Named {resolved_count}/{len(decisions)} rooms from OCR text")

    if unresolved and cfg.enable_llm_labeller:
        llm_notes = _apply_llm(rooms, areas_m2, decisions, unresolved, cfg)
        notes.extend(llm_notes)
    elif unresolved:
        notes.append(
            f"{len(unresolved)} rooms fell back to the area heuristic "
            "(LLM labeller disabled; enable with P2I_ENABLE_LLM_LABELLER=1)"
        )

    _deduplicate_names(decisions)
    return decisions, notes


# --------------------------------------------------------------------------- #
def _deterministic_label(room: SketchRoom, area_m2: float) -> LabelDecision:
    """Name a room from the text inside it.

    Token *order matters* and the naive order is wrong. A room routinely contains
    several words that match the lexicon - its own name, a dimension line's
    stray letters, and, when two rooms have leaked into one region, the other
    room's name too. Taking whichever matched first is arbitrary: it is what
    produced a merged hall-plus-bedroom labelled "Bedroom" while "HALL" sat
    unused a few hundred millimetres away.

    So candidates are ranked by how much they look like *this room's* title:

    * **Type size first.** A room name is set larger than the dimension string
      under it and larger than a door tag beside it. This is the strongest
      signal on any drawing and it costs nothing to read.
    * **Then proximity to the room's centre.** A drafter centres the room name;
      annotation drifts to the edges.
    * **Then OCR confidence**, as a tie-break.

    Multi-word names ("MASTER BED ROOM") are still assembled from the whole token
    set, and that assembly is tried *before* any single token, so a room is never
    called "Bedroom" when the drawing says "Master Bed Room".
    """
    usable = [t for t in room.tokens if not lexicon.is_stopword(t.text)]
    if not usable:
        return _fallback_label(area_m2)

    centre = polygon_centroid(room.polygon)
    x0, y0, x1, y1 = room.bbox()
    diagonal = max(math.hypot(x1 - x0, y1 - y0), 1.0)
    tallest = max(t.h for t in usable) or 1

    def prominence(token) -> tuple[float, float, float]:
        size = token.h / tallest
        distance = token.centre.distance_to(centre) / diagonal
        return (-round(size, 2), round(distance, 3), -token.confidence)

    ranked = sorted(usable, key=prominence)
    candidates = [t.text for t in ranked]

    # Multi-token names first: "MASTER BED ROOM" must beat the bare "BED ROOM"
    # hiding inside it. Longest run wins, so the most specific name is preferred.
    joined_variants: list[str] = []
    for span in range(min(4, len(ranked)), 1, -1):
        for start in range(len(ranked) - span + 1):
            joined_variants.append(
                lexicon.normalise(" ".join(t.text for t in ranked[start : start + span]))
            )
    for variant in joined_variants:
        hit = lexicon.ALIAS_INDEX.get(variant)
        if hit:
            return LabelDecision(
                hit.ifc_name, LabelSource.OCR_EXACT, 0.95, f'exact match on "{variant}"'
            )

    # Tier 1: exact alias on a single token, most prominent first.
    for text in candidates:
        normalised = lexicon.normalise(text)
        hit = lexicon.ALIAS_INDEX.get(normalised)
        if hit:
            return LabelDecision(hit.ifc_name, LabelSource.OCR_EXACT, 0.93, f'exact match on "{text}"')

    joined = lexicon.normalise(" ".join(candidates))

    # Tier 2: fuzzy, with the area band as a tie-break.
    best = _fuzzy_match(candidates + ([joined] if joined else []), area_m2)
    if best is not None:
        room_type, score, source_text = best
        confidence = 0.55 + 0.35 * (score - _FUZZY_ACCEPT) / (100 - _FUZZY_ACCEPT)
        return LabelDecision(
            room_type.ifc_name, LabelSource.OCR_FUZZY, round(min(confidence, 0.9), 3),
            f'fuzzy match {score}/100 on "{source_text}"',
        )

    return _fallback_label(area_m2)


def _fallback_label(area_m2: float) -> LabelDecision:
    """No legible label. Say what we do not know, in the name itself.

    This used to return the area-band guess as the room's *name* - so a 1.5 m2
    region with no text at all came out as "Pooja Room 2", sitting in the model
    beside a genuine "Pooja Room 1" read from the drawing. Two problems with
    that, and the brief names both:

    * it invents a second pooja room the building does not have, which reads as
      a confident claim rather than the 30%-confidence guess it is;
    * "a bad input should say 'I am not confident about this wall', not
      silently emit a broken building" - and a fabricated room name is exactly
      the silent version.

    So the name says "Unnamed", the *suggestion* is carried separately for the
    review panel to offer as a one-click fix, and the user decides. The area
    band is still useful; it is just not evidence of a name.
    """
    guess = lexicon.by_area(area_m2)
    if guess is not None:
        return LabelDecision(
            "Unnamed Space", LabelSource.AREA_HEURISTIC, 0.30,
            f"no legible label on this region; {area_m2:.1f} m2 is in the "
            f"{guess.ifc_name} band, but nothing on the drawing says so",
            suggestion=guess.ifc_name,
        )
    return LabelDecision(
        "Unnamed Space", LabelSource.UNKNOWN, 0.15,
        f"no legible label and {area_m2:.1f} m2 matches no room type",
    )


def _fuzzy_match(candidates: list[str], area_m2: float):
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return None

    best = None
    for text in candidates:
        normalised = lexicon.normalise(text)
        if len(normalised) < 3:
            continue
        for room_type in lexicon.ROOM_TYPES:
            for alias in (room_type.ifc_name.lower(), *room_type.aliases):
                score = max(
                    fuzz.token_set_ratio(normalised, alias),
                    fuzz.partial_ratio(normalised, alias),
                )
                if score < _FUZZY_ACCEPT:
                    continue
                lo, hi = room_type.area_range_m2
                # A name match that contradicts the measured area is suspect:
                # "TOILET" on a 22 m2 region is an OCR mis-assignment.
                if not (lo * 0.6 <= area_m2 <= hi * 1.6):
                    score -= 15
                if score >= _FUZZY_ACCEPT and (best is None or score > best[1]):
                    best = (room_type, score, text)
    return best


def _deduplicate_names(decisions: list[LabelDecision]) -> None:
    """``Bedroom``, ``Bedroom`` -> ``Bedroom 1``, ``Bedroom 2``.

    IFC does not require unique space names, but every downstream tool - and
    every quantity schedule a QS will produce from this file - is far more usable
    when they are.
    """
    counts: dict[str, int] = {}
    for decision in decisions:
        counts[decision.name] = counts.get(decision.name, 0) + 1
    running: dict[str, int] = {}
    for decision in decisions:
        if counts[decision.name] > 1:
            running[decision.name] = running.get(decision.name, 0) + 1
            decision.name = f"{decision.name} {running[decision.name]}"


# --------------------------------------------------------------------------- #
# Optional LLM tier
# --------------------------------------------------------------------------- #
_CACHE: dict[str, str] = {}


def _apply_llm(
    rooms: list[SketchRoom],
    areas_m2: list[float],
    decisions: list[LabelDecision],
    unresolved: list[int],
    cfg: PipelineSettings,
) -> list[str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("P2I_ANTHROPIC_API_KEY")
    if not api_key:
        return ["LLM labeller enabled but ANTHROPIC_API_KEY is unset; kept deterministic labels"]

    targets = unresolved[: cfg.llm_max_rooms]
    payload = [
        {
            "index": i,
            "area_m2": round(areas_m2[i], 2),
            "ocr_text": [t.text for t in rooms[i].tokens][:8],
            "neighbours": _neighbour_names(decisions, i),
        }
        for i in targets
    ]
    key = hashlib.sha256(
        json.dumps([payload, cfg.llm_model], sort_keys=True).encode()
    ).hexdigest()

    if key in _CACHE:
        raw = _CACHE[key]
    else:
        try:
            raw = _call_anthropic(payload, api_key, cfg)
        except Exception as exc:
            return [f"LLM labeller failed ({exc.__class__.__name__}); kept deterministic labels"]
        _CACHE[key] = raw

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return ["LLM returned unparseable JSON; kept deterministic labels"]

    applied = 0
    valid_keys = set(lexicon.BY_KEY)
    for item in parsed if isinstance(parsed, list) else []:
        index = item.get("index")
        room_key = item.get("room_type")
        if not isinstance(index, int) or index not in targets:
            continue
        if room_key not in valid_keys:
            continue  # constrained output: anything off-menu is dropped
        room_type = lexicon.BY_KEY[room_key]
        confidence = float(item.get("confidence", 0.5))
        decisions[index] = LabelDecision(
            room_type.ifc_name, LabelSource.LLM, round(min(max(confidence, 0.2), 0.85), 3),
            f"LLM ({cfg.llm_model}) from OCR text and area",
        )
        applied += 1
    return [f"LLM labeller named {applied}/{len(targets)} otherwise-unnamed rooms"]


def _neighbour_names(decisions: list[LabelDecision], index: int) -> list[str]:
    return [d.name for i, d in enumerate(decisions) if i != index and d.confidence > 0.6][:6]


def _call_anthropic(payload: list[dict], api_key: str, cfg: PipelineSettings) -> str:
    import httpx

    allowed = ", ".join(sorted(lexicon.BY_KEY))
    system = (
        "You label rooms in Indian residential floor plans. You are given garbled OCR text and a "
        "measured floor area for each room, plus the names already confidently assigned to other "
        "rooms in the same flat. Reply with JSON only: a list of "
        '{"index": int, "room_type": str, "confidence": float}. '
        f"room_type MUST be one of: {allowed}. "
        "Use the already-named neighbours for context (a flat labelled 2 BHK has exactly two "
        "bedrooms). If you cannot tell, omit the entry rather than guessing. "
        "You are never asked for and must never output coordinates or dimensions."
    )
    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": cfg.llm_model,
            "max_tokens": 1024,
            "temperature": 0,  # bounded randomness: none
            "system": system,
            "messages": [{"role": "user", "content": json.dumps(payload)}],
        },
        timeout=30.0,
    )
    response.raise_for_status()
    body = response.json()
    text = "".join(block.get("text", "") for block in body.get("content", []))
    start, end = text.find("["), text.rfind("]")
    return text[start : end + 1] if start >= 0 and end > start else "[]"
