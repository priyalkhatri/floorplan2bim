"""Room-name lexicon for Indian residential plans.

Covers the vocabulary that actually appears on builder brochures and CAD
drawings in India, including the abbreviations (``M. BED``, ``W.C.``, ``TOI``),
the regional-language labels that appear on municipality-submitted drawings
(Hindi/Marathi in Devanagari and in Latin transliteration), and the
India-specific room types a Western lexicon would miss entirely: ``POOJA``,
``UTILITY``, ``DRY BALCONY``, ``SERVANT``, ``OTTA``.

Each canonical entry carries:

* ``ifc_name``     - what goes in ``IfcSpace.Name``
* ``predefined``   - IFC space classification hint
* ``area_range_m2``- the plausible area band, used both to *rank* a fuzzy name
  match and to *propose* a name when there is no text at all
* ``occupancy``    - used later for quantity takeoff / BoQ, and to decide which
  spaces are habitable for area summaries
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoomType:
    key: str
    ifc_name: str
    aliases: tuple[str, ...]
    area_range_m2: tuple[float, float]
    occupancy: str = "habitable"
    priority: int = 0
    """Tie-break when two types have overlapping area ranges; higher wins."""


ROOM_TYPES: tuple[RoomType, ...] = (
    RoomType(
        key="master_bedroom",
        ifc_name="Master Bedroom",
        aliases=(
            "master bedroom", "m bedroom", "m. bed", "mbed", "master bed", "mbr",
            "master bed room", "m bed room", "master", "मास्टर बेडरूम",
        ),
        area_range_m2=(10.0, 30.0),
        priority=3,
    ),
    RoomType(
        key="bedroom",
        ifc_name="Bedroom",
        aliases=(
            "bedroom", "bed room", "bed", "br", "bed rm", "bedrm", "shayan kaksh",
            "शयनकक्ष", "बेडरूम", "बेड रूम", "guest bedroom", "child bedroom",
            "children bedroom", "kids bedroom",
        ),
        area_range_m2=(7.0, 25.0),
        priority=2,
    ),
    RoomType(
        key="living",
        ifc_name="Living Room",
        aliases=(
            "living", "living room", "living rm", "hall", "drawing", "drawing room",
            "lounge", "living hall", "living/dining", "बैठक", "हॉल", "sitting",
        ),
        area_range_m2=(9.0, 45.0),
        priority=2,
    ),
    RoomType(
        key="dining",
        ifc_name="Dining",
        aliases=("dining", "dining room", "dinning", "dining area", "भोजन कक्ष", "भोजन"),
        area_range_m2=(5.0, 25.0),
        priority=1,
    ),
    RoomType(
        key="kitchen",
        ifc_name="Kitchen",
        aliases=(
            "kitchen", "kit", "kitchan", "kitchen area", "रसोई", "स्वयंपाकघर",
            "rasoi", "swayampakghar", "modular kitchen", "open kitchen",
        ),
        area_range_m2=(3.5, 20.0),
        priority=2,
    ),
    RoomType(
        key="toilet",
        ifc_name="Toilet",
        aliases=(
            "toilet", "toi", "t", "w.c.", "wc", "water closet", "bath", "bathroom",
            "bath room", "bath area", "toilet area", "attached toilet", "att toilet",
            "common toilet", "स्नानगृह", "शौचालय", "snanghar", "sanitary",
        ),
        area_range_m2=(1.0, 8.0),
        occupancy="wet",
        priority=2,
    ),
    RoomType(
        key="balcony",
        ifc_name="Balcony",
        aliases=(
            "balcony", "bal", "balc", "terrace", "sit out", "sitout", "sit-out",
            "dry balcony", "utility balcony", "बालकनी", "गच्ची", "deck", "otta", "ओटा",
        ),
        area_range_m2=(1.2, 20.0),
        occupancy="external",
        priority=1,
    ),
    RoomType(
        key="passage",
        ifc_name="Passage",
        aliases=(
            "passage", "corridor", "lobby", "foyer", "entrance", "entry", "hallway",
            "मार्ग", "गलियारा", "circulation",
        ),
        area_range_m2=(1.0, 15.0),
        occupancy="circulation",
        priority=1,
    ),
    RoomType(
        key="verandah",
        ifc_name="Verandah",
        aliases=(
            "verandah", "veranda", "varandah", "varanda", "verandha", "vrandah",
            "व्हरांडा", "बरामदा", "baramda", "covered verandah", "front verandah",
        ),
        area_range_m2=(1.0, 25.0),
        occupancy="external",
        priority=2,
    ),
    RoomType(
        key="shaft",
        ifc_name="Shaft",
        aliases=(
            "shaft", "shafts", "duct", "ducting", "light shaft", "vent shaft",
            "ventilation shaft", "service shaft", "fire shaft", "elec shaft",
            "elec. shaft", "electrical shaft", "plumbing shaft", "chowk", "chowck",
        ),
        # An open-to-sky court on a small flat is a metre or two square; a
        # ventilation duct beside a stair core is less. The band is wide because
        # nothing else on a plan is called a shaft, so the name carries the
        # decision on its own and the area only has to not veto it.
        area_range_m2=(0.4, 15.0),
        occupancy="service",
        priority=2,
    ),
    RoomType(
        key="activity",
        ifc_name="Activity Area",
        aliases=(
            "activity area", "activity", "activity hall", "activity room",
            "community hall", "community room", "common room", "multipurpose hall",
            "multipurpose", "multi purpose hall", "recreation", "recreation room",
        ),
        area_range_m2=(15.0, 200.0),
        occupancy="habitable",
        priority=2,
    ),
    RoomType(
        key="pooja",
        ifc_name="Pooja Room",
        aliases=("pooja", "puja", "pooja room", "puja room", "mandir", "temple", "पूजा", "देवघर", "devghar"),
        area_range_m2=(0.8, 6.0),
        priority=2,
    ),
    RoomType(
        key="utility",
        ifc_name="Utility",
        aliases=("utility", "util", "wash", "wash area", "washing", "service", "laundry"),
        area_range_m2=(1.0, 10.0),
        occupancy="service",
        priority=1,
    ),
    RoomType(
        key="store",
        ifc_name="Store",
        aliases=("store", "storage", "store room", "stor", "pantry", "भंडार", "स्टोर"),
        area_range_m2=(0.8, 10.0),
        occupancy="service",
        priority=1,
    ),
    RoomType(
        key="study",
        ifc_name="Study",
        aliases=("study", "study room", "office", "home office", "work area", "अध्ययन"),
        area_range_m2=(4.0, 18.0),
        priority=1,
    ),
    RoomType(
        key="servant",
        ifc_name="Servant Room",
        aliases=("servant", "servant room", "maid", "maid room", "help room"),
        area_range_m2=(3.0, 12.0),
        priority=1,
    ),
    RoomType(
        key="wardrobe",
        ifc_name="Dress",
        aliases=("dress", "dressing", "dress area", "walk in", "walk-in", "wardrobe", "closet"),
        area_range_m2=(1.5, 10.0),
        occupancy="service",
        priority=1,
    ),
    RoomType(
        key="staircase",
        ifc_name="Staircase",
        aliases=("stair", "stairs", "staircase", "steps", "जीना", "lift", "lift lobby", "elevator"),
        area_range_m2=(1.5, 20.0),
        occupancy="circulation",
        priority=1,
    ),
    RoomType(
        key="parking",
        ifc_name="Parking",
        aliases=("parking", "car parking", "garage", "porch", "car porch"),
        area_range_m2=(8.0, 40.0),
        occupancy="external",
        priority=1,
    ),
)

BY_KEY: dict[str, RoomType] = {r.key: r for r in ROOM_TYPES}

ALIAS_INDEX: dict[str, RoomType] = {}
for _room in ROOM_TYPES:
    ALIAS_INDEX[_room.ifc_name.lower()] = _room
    for _alias in _room.aliases:
        ALIAS_INDEX.setdefault(_alias.lower(), _room)

#: Tokens that are never room names, however confidently OCR reports them.
STOPWORDS: frozenset[str] = frozenset(
    {
        "plan", "floor plan", "ground floor", "first floor", "typical floor",
        "scale", "nts", "n.t.s", "north", "area", "sq ft", "sqft", "sq.ft",
        "sq m", "carpet", "carpet area", "built up", "built-up", "builtup",
        "super built up", "rera", "approved", "drawn", "checked", "date",
        "revision", "rev", "client", "architect", "project", "sheet", "title",
        "up", "dn", "down", "typ", "all dimensions in mm", "do not scale",
        "2 bhk", "3 bhk", "1 bhk", "bhk", "flat", "unit", "tower", "wing",
    }
)


def normalise(text: str) -> str:
    """Lowercase, strip punctuation noise OCR adds, collapse whitespace."""
    lowered = text.lower().strip()
    for ch in ".,:;()[]{}#*_/\\|\"'":
        lowered = lowered.replace(ch, " ")
    lowered = lowered.replace("-", " ")
    return " ".join(lowered.split())


def is_stopword(text: str) -> bool:
    n = normalise(text)
    if not n or n.isdigit():
        return True
    if n in STOPWORDS:
        return True
    # Pure measurements are never names.
    return all(part.replace(".", "").isdigit() for part in n.split() if part)


def by_area(area_m2: float) -> RoomType | None:
    """Best guess from area alone, when there is no legible label at all.

    This is deliberately conservative: it returns the highest-priority type
    whose band contains the area, and the caller marks the result
    ``AREA_HEURISTIC`` with low confidence so the review UI asks the user.
    """
    matches = [r for r in ROOM_TYPES if r.area_range_m2[0] <= area_m2 <= r.area_range_m2[1]]
    if not matches:
        return None
    return max(matches, key=lambda r: (r.priority, -(r.area_range_m2[1] - r.area_range_m2[0])))
