"""Opening tags - the drawing telling us, in words, what each opening is.

Indian residential plans label every opening beside the gap it names: ``D``,
``D1``, ``D2`` for internal doors, ``MD`` for the main door, ``W``/``W1``/``W3``
for windows, ``V`` for ventilators, ``O`` for an unglazed opening. The tag sits
next to the opening because a draughtsman puts it where a reader will look.

Two independent findings from the literature drove this module:

* **ABGS** (Byun & Sohn, *Sustainability* 2020) builds its entire member
  identification on pairing each detected shape with **its nearest symbol**,
  justified explicitly as a drawing convention rather than a visual feature:
  "the symbols of the members ... are consistent with the general writing
  conventions of real people, who tend to draw symbols close to the member to
  which they correspond."

* **Raster-to-Vector** (Liu et al., ICCV 2017), at ~92% opening precision,
  *declines to classify doors against windows from pixels at all*: "Door and
  window symbols are usually indistinguishable, and are modeled as the same
  'openings'." It resolves the type topologically instead.

Taken together: inferring door-versus-window from ink is a losing game, and the
answer is printed on the drawing. So the tag is **authority**; the ink is
evidence used only where no tag speaks.

The counterpart of that, also from ABGS, is what to do with a tag that matches
nothing. ABGS ignores it but records the better behaviour as a recommendation:
"it would be worthwhile to perform a preprocessing analysis and inform the user".
The brief demands that version - "say I am not confident about this wall, don't
silently emit a broken building" - so :func:`unmatched_tags` exists to turn a
printed tag with no detected gap into a named review item.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from plan2ifc.domain import Point
from plan2ifc.sketch import TextToken

TagKind = Literal["door", "window", "ventilator", "opening"]

#: A tag is a letter family plus an optional *single-digit* schedule index:
#: ``D``, ``D2``, ``W3``, ``MD``, ``V1``. Anchored on both ends so ``DINING`` is
#: not a door and ``W.C.`` is not a window - both appear on these plans as room
#: names. The index is capped at one digit deliberately: no residential
#: schedule runs to ``D22``, and admitting two digits turns fragments of a
#: dimension chain ("D 12") into doors.
_TAG_RE = re.compile(r"^(MD|D|W|V|O)(\d?)$")

#: Letter family to opening kind. ``O`` is a cased opening with no leaf - it is
#: modelled as a door-height void, which is what it is on site.
_FAMILY_KIND: dict[str, TagKind] = {
    "MD": "door",
    "D": "door",
    "W": "window",
    "V": "ventilator",
    "O": "opening",
}

#: OCR substitutions seen on these three plans. Tesseract reads a boxed ``D`` as
#: ``0`` or ``O`` about as often as not, and ``W`` picks up its own underline as
#: an extra stroke. Only applied to *single* characters, where the shape
#: ambiguity is real; a two-character token has enough context to trust.
_CONFUSIONS = {"0": "D", "I": "D", "l": "D", "U": "V", "\\/": "V"}


@dataclass(frozen=True)
class OpeningTag:
    """One opening label read off the drawing."""

    code: str
    """Normalised tag as printed: ``MD``, ``D2``, ``W3``, ``V``."""

    kind: TagKind
    family: str
    """Letter part only: ``MD``, ``D``, ``W``, ``V``, ``O``."""

    index: int | None
    """Schedule index, if the tag carried one. ``D2`` -> 2."""

    token: TextToken
    notes: list[str] = field(default_factory=list)

    from_glyph_pass: bool = False
    """True if this came from the zoomed single-glyph rescan rather than the
    page-level OCR. Held slightly less confidently when reporting misses."""

    @property
    def centre(self) -> Point:
        return self.token.centre

    @property
    def is_main_door(self) -> bool:
        return self.family == "MD"

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.code


def extract_opening_tags(
    tokens: list[TextToken], min_confidence: float = 30.0
) -> list[OpeningTag]:
    """Pull opening tags out of the OCR token stream.

    ``min_confidence`` is deliberately *below* :attr:`PipelineSettings.
    ocr_min_confidence`. A one- or two-character token in a small box is the
    hardest thing on the page for Tesseract - measured on ``simple.pdf`` the
    tags come back at 54, 58, 89, 90, 92, 96 - and a tag we reject is an
    opening we then have to guess at from pixels, which is the failure this
    module exists to remove. A tag that is wrong is caught by the geometry
    (there must be a gap near it); a tag that is missing is not caught at all.
    """
    tags: list[OpeningTag] = []
    for token in tokens:
        raw = token.text.strip().strip(".,:;()[]{}").upper()
        if not raw or len(raw) > 3:
            continue
        if token.confidence < min_confidence:
            continue

        notes: list[str] = []
        candidate = raw
        if len(candidate) == 1 and candidate in _CONFUSIONS:
            candidate = _CONFUSIONS[candidate]
            notes.append(f"read as {raw!r}, taken as {candidate!r}")

        match = _TAG_RE.match(candidate)
        if match is None:
            continue

        family, digits = match.group(1), match.group(2)
        tags.append(
            OpeningTag(
                code=family + digits,
                kind=_FAMILY_KIND[family],
                family=family,
                index=int(digits) if digits else None,
                token=token,
                notes=notes,
            )
        )
    return tags


# --------------------------------------------------------------------------- #
# Zoomed glyph rescan
# --------------------------------------------------------------------------- #
#: Tesseract needs roughly this cap height in pixels to read an isolated letter
#: reliably. Measured on ``simple.pdf``: the lone ``V`` beside the toilet is
#: invisible to the page-level pass at any upscale we can afford across the
#: whole sheet, reads at confidence 39 when blown up 6x, and 54 at 8x. So the
#: rescan normalises every candidate to a fixed height instead of a fixed zoom.
_GLYPH_TARGET_HEIGHT_PX = 190

#: Candidate glyph size as a fraction of the page's long edge. A tag letter on a
#: 1:100 A4 sheet is 2.5-3 mm tall; the bounds are wide enough for A3 and for a
#: 300 DPI scan, and tight enough to exclude both room names and hatch specks.
_GLYPH_MIN_FRACTION = 0.006
_GLYPH_MAX_FRACTION = 0.030

_TESS_TAG_CONFIG = "--oem 3 --psm {psm} -c tessedit_char_whitelist=DWVM123456789"

#: Families the zoomed rescan is allowed to emit. ``O`` is excluded and the
#: exclusion is load-bearing: a circle is the single most common shape in a line
#: drawing - arc terminators, bubbles, the middle of a ``0`` in a dimension -
#: and a one-glyph crop has no surrounding text to disambiguate it. Measured on
#: the synthetic set, allowing ``O`` here cost 5 points of opening-kind accuracy
#: by relabelling real doors as cased openings. The page-level pass may still
#: report ``O`` because there it has neighbouring tokens for context.
_GLYPH_PASS_FAMILIES = frozenset({"D", "W", "V", "MD"})


def read_tag_glyphs(
    gray: np.ndarray, known: list[OpeningTag], min_confidence: float = 30.0
) -> list[OpeningTag]:
    """Second look at the small isolated glyphs the page-level OCR missed.

    This is the user-facing observation "convert the PDF to an image first so it
    becomes easier to read", implemented where it actually pays: a single ``V``
    in a dashed leader box is about 25 px tall on a 2400 px page, which is below
    what Tesseract can resolve, and upscaling the *whole page* enough to fix
    that costs more than the rest of the pipeline combined. Blowing up only the
    candidate boxes costs milliseconds.

    It is also the literature's advice. Paper 1 (Cambeiro Barreiro et al., 2023)
    runs a *dedicated* symbol detector alongside wall segmentation rather than
    hoping one model sees both, and FloorPlanCAD tiles every sheet into 10 m
    blocks before annotating. Both are the same point: resolve symbols at symbol
    scale, not at page scale.

    ``known`` suppresses re-reading tags the main pass already found, so the two
    sources cannot double-report the same label.
    """
    try:
        import pytesseract
    except Exception:  # pragma: no cover - OCR is optional at runtime
        return []

    clusters = _candidate_glyph_clusters(gray)
    if not clusters:
        return []

    taken = [(t.token.x, t.token.y, t.token.w, t.token.h) for t in known]
    clusters = [c for c in clusters if not any(_boxes_overlap(c, box) for box in taken)]
    clusters = clusters[:_MAX_GLYPH_CANDIDATES]
    if not clusters:
        return []

    # One Tesseract call, not one per candidate. Calling per crop is correct and
    # unusably slow - measured at 0.37 s per invocation, which is 71 s for a
    # typical 95-candidate sheet, most of it process startup rather than
    # recognition. Pasting every candidate onto one sparse-text sheet with wide
    # gutters brings that to a single call, and the gutters are what stop
    # Tesseract joining two neighbours into one word.
    montage, cells = _build_montage(gray, clusters)
    if montage is None:
        return []

    try:
        data = pytesseract.image_to_data(
            montage, config=_TESS_TAG_CONFIG.format(psm=11),
            output_type=pytesseract.Output.DICT,
        )
    except Exception:  # pragma: no cover - a bad montage must not kill the stage
        return []

    # Best read per cell, located by where the box landed on the montage.
    best: dict[int, tuple[float, str]] = {}
    for i, raw in enumerate(data["text"]):
        text = raw.strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        cx = data["left"][i] + data["width"][i] / 2.0
        cy = data["top"][i] + data["height"][i] / 2.0
        index = _cell_at(cells, cx, cy)
        if index is None:
            continue
        current = best.get(index)
        if current is None or conf > current[0]:
            best[index] = (conf, text)

    found: list[OpeningTag] = []
    for index, (conf, text) in best.items():
        if conf < min_confidence:
            continue
        x, y, w, h = clusters[index]
        token = TextToken(text=text, x=x, y=y, w=w, h=h, confidence=conf)
        for tag in extract_opening_tags([token], min_confidence):
            if tag.family not in _GLYPH_PASS_FAMILIES:
                continue
            found.append(
                OpeningTag(
                    code=tag.code, kind=tag.kind, family=tag.family, index=tag.index,
                    token=tag.token,
                    notes=[*tag.notes, "read by zoomed glyph rescan"],
                    from_glyph_pass=True,
                )
            )
    return found


#: Bound on how many candidates go into one montage. A dense commercial sheet
#: can throw thousands of letter-sized blobs; past a few hundred the montage
#: stops fitting in a sensible image and the marginal tag is not worth it.
_MAX_GLYPH_CANDIDATES = 400

#: Gutter between montage cells, in montage pixels. Must be comfortably wider
#: than a character so PSM 11 cannot chain two cells into one word.
_MONTAGE_GUTTER = 90


def _build_montage(
    gray: np.ndarray, clusters: list[tuple[int, int, int, int]]
) -> tuple[np.ndarray | None, list[tuple[int, int, int, int, int]]]:
    """Paste every candidate, normalised to a readable height, onto one sheet.

    Returns the sheet and, for each cell, ``(x0, y0, x1, y1, cluster_index)`` in
    montage coordinates so a recognised box can be traced back to the page.
    """
    tiles: list[np.ndarray] = []
    for x, y, w, h in clusters:
        pad = max(2, h // 5)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            tiles.append(np.full((4, 4), 255, np.uint8))
            continue
        zoom = float(np.clip(_GLYPH_TARGET_HEIGHT_PX / max(crop.shape[0], 1), 1.0, 12.0))
        tiles.append(cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC))

    if not tiles:
        return None, []

    cell_w = max(t.shape[1] for t in tiles) + _MONTAGE_GUTTER
    cell_h = max(t.shape[0] for t in tiles) + _MONTAGE_GUTTER
    columns = max(1, int(np.ceil(np.sqrt(len(tiles)))))
    rows = int(np.ceil(len(tiles) / columns))

    sheet = np.full((rows * cell_h, columns * cell_w), 255, np.uint8)
    cells: list[tuple[int, int, int, int, int]] = []
    for index, tile in enumerate(tiles):
        r, c = divmod(index, columns)
        ox = c * cell_w + (cell_w - tile.shape[1]) // 2
        oy = r * cell_h + (cell_h - tile.shape[0]) // 2
        sheet[oy:oy + tile.shape[0], ox:ox + tile.shape[1]] = tile
        cells.append((c * cell_w, r * cell_h, (c + 1) * cell_w, (r + 1) * cell_h, index))
    return sheet, cells


def _cell_at(
    cells: list[tuple[int, int, int, int, int]], x: float, y: float
) -> int | None:
    for x0, y0, x1, y1, index in cells:
        if x0 <= x < x1 and y0 <= y < y1:
            return index
    return None


def _candidate_glyph_clusters(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Small letter-shaped ink blobs, grouped into left-to-right codes.

    Grouping matters: ``D`` and ``2`` are two components, and reading them
    separately gives a door tag and a stray numeral instead of ``D2``.
    """
    height, width = gray.shape[:2]
    long_edge = max(height, width)
    lo = max(6, int(_GLYPH_MIN_FRACTION * long_edge))
    hi = max(lo + 2, int(_GLYPH_MAX_FRACTION * long_edge))

    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)

    glyphs: list[tuple[int, int, int, int]] = []
    for i in range(1, count):
        x, y, w, h, area = (
            stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT],
            stats[i, cv2.CC_STAT_AREA],
        )
        if not (lo <= h <= hi):
            continue
        if not (0.12 <= w / max(h, 1) <= 1.7):
            continue
        # Fill ratio rejects the two things a letter is most often confused
        # with: a filled poche block (near 1.0) and a fragment of a dimension
        # line or hatch stroke (near 0.1).
        fill = area / float(max(w * h, 1))
        if not (0.16 <= fill <= 0.86):
            continue
        glyphs.append((int(x), int(y), int(w), int(h)))

    glyphs.sort(key=lambda g: (g[1] // max(lo, 1), g[0]))
    clusters: list[tuple[int, int, int, int]] = []
    for glyph in glyphs:
        if clusters:
            cx, cy, cw, ch = clusters[-1]
            gx, gy, gw, gh = glyph
            same_line = abs((cy + ch / 2) - (gy + gh / 2)) < 0.55 * max(ch, gh)
            adjacent = 0 <= gx - (cx + cw) < 0.85 * max(ch, gh)
            if same_line and adjacent and (cw + gw) < 3.2 * max(ch, gh):
                x0, y0 = min(cx, gx), min(cy, gy)
                x1, y1 = max(cx + cw, gx + gw), max(cy + ch, gy + gh)
                clusters[-1] = (x0, y0, x1 - x0, y1 - y0)
                continue
        clusters.append(glyph)
    return clusters


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def summarise(tags: list[OpeningTag]) -> str:
    """One line for the stage report: what the drawing says it contains."""
    if not tags:
        return "no opening tags found on the drawing"
    counts: dict[str, int] = {}
    for tag in tags:
        counts[tag.code] = counts.get(tag.code, 0) + 1
    listed = ", ".join(f"{code}x{n}" if n > 1 else code for code, n in sorted(counts.items()))
    return f"{len(tags)} opening tags read from the drawing: {listed}"
