"""OCR and dimension-string parsing.

Two products come out of the text on a plan, and the second is worth more than
the first:

1. **Room names** - "BEDROOM", "KITCHEN", "TOILET". Used for IfcSpace naming.
2. **Dimension strings** - ``12'-0" X 10'-6"``, ``3.65 X 3.20``, ``3650 X 3200``.
   These are the single best scale reference on an Indian builder's plan,
   because they state a real-world size for a region we have already measured in
   pixels. One matched dimension string calibrates the entire drawing, and a
   second one validates the first.

Tesseract is used with PSM 11 (sparse text) because a floor plan is not a page
of prose - labels are scattered, rotated and surrounded by line work. We OCR
twice, once upright and once rotated 90 degrees, because vertical room labels are
routine in narrow rooms like a passage or a balcony.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.semantics import lexicon
from plan2ifc.sketch import DimensionString, TextToken

_MM_PER_FOOT = 304.8
_MM_PER_INCH = 25.4

#: Vulgar fractions, as unicode glyphs and as ASCII. Indian drawings dimension
#: to the half and quarter inch constantly - ``11'-4½" x 9'-10"`` is a completely
#: ordinary room label - and a parser that cannot read them falls back to the
#: door-width prior and reports 51% scale confidence on a perfectly legible plan.
#: That was the single biggest accuracy complaint on real input.
_FRACTIONS: dict[str, float] = {
    "¼": 0.25, "½": 0.5, "¾": 0.75,
    "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875,
    "⅓": 1 / 3, "⅔": 2 / 3,
}
#: OCR mangles the glyphs badly at plan type sizes; these are the readings we
#: see in practice for a half-inch mark.
_FRACTION_TEXT = [
    (r"1\s*/\s*2", 0.5), (r"1\s*/\s*4", 0.25), (r"3\s*/\s*4", 0.75),
    (r"1\s*/\s*8", 0.125), (r"3\s*/\s*8", 0.375),
    (r"5\s*/\s*8", 0.625), (r"7\s*/\s*8", 0.875),
]

_INCH_MARK = r"[\"”″'']?"
_FRACTION_GROUP = r"(?:\s*(?P<{name}>[¼½¾⅛⅜⅝⅞⅓⅔]|\d\s*/\s*\d))?"

# 12'-0" X 10'-6"  |  12'0" x 10'6"  |  12' X 10'  |  11'-4½" x 9'-10"
_FT_IN = re.compile(
    r"(?P<f1>\d{1,2})\s*['’´`]\s*[-–\s]?\s*(?P<i1>\d{1,2})?"
    + _FRACTION_GROUP.format(name="fr1")
    + _INCH_MARK
    + r"\s*[xX×*]\s*"
    + r"(?P<f2>\d{1,2})\s*['’´`]\s*[-–\s]?\s*(?P<i2>\d{1,2})?"
    + _FRACTION_GROUP.format(name="fr2")
    + _INCH_MARK
)
# Two complete feet-inch values with nothing but space between them. Tesseract
# drops the small "x" separator inside a room label surprisingly often, and
# 10'-0"  9'-10" is unambiguous: two fully-formed lengths side by side on one
# line are a room dimension and nothing else. Both sides must carry an inch mark,
# which is what stops this matching two unrelated numbers in a dimension chain.
_FT_IN_NOSEP = re.compile(
    r"(?P<f1>\d{1,2})\s*['’´`]\s*[-–\s]?\s*(?P<i1>\d{1,2})"
    + _FRACTION_GROUP.format(name="fr1")
    + r'\s*["”″]'
    + r"\s+"
    + r"(?P<f2>\d{1,2})\s*['’´`]\s*[-–\s]?\s*(?P<i2>\d{1,2})"
    + _FRACTION_GROUP.format(name="fr2")
    + r'\s*["”″]'
)
# 3.65 X 3.20 (metres)  |  3.65M X 3.20M
_METRIC_M = re.compile(
    r"(?P<a>\d{1,2}[.,]\d{1,2})\s*[mM]?\s*[xX×*]\s*(?P<b>\d{1,2}[.,]\d{1,2})\s*[mM]?"
)
# 3650 X 3200 (millimetres)
_METRIC_MM = re.compile(r"(?P<a>\d{3,5})\s*[xX×*]\s*(?P<b>\d{3,5})")
# 66"X10"  |  163"X10'  |  93 X 10  - a feet-inches pair whose foot marks Tesseract
# lost. Anchored end to end so it cannot fire on a fragment of a longer number.
# Tried last, after the metric patterns have had their say. See
# :func:`_parse_feet_inches_without_foot_marks`.
#
# It starts at the first digit with nothing allowed in front of it. The strict
# pattern can afford to skip leading junk because its quote marks tell it where
# the number really begins; this one has no such anchor, so junk in front means a
# character was lost and the digits are no longer the whole number. Measured: the
# toilet label ``5'6"X4'`` comes back from OCR as ``S'6"X4"``, the S is scrubbed,
# and allowing two characters of slack read the remainder as a clean 6' x 4' -
# a wrong-but-plausible room that then fed the scale.
_FT_IN_NO_FOOT = re.compile(
    r"^(?P<a>\d{1,4})\s*[\"']{0,2}\s*[xX×*]\s*(?P<b>\d{1,4})\s*[\"']{0,2}$"
)


@dataclass
class OcrResult:
    tokens: list[TextToken]
    dimensions: list[DimensionString]
    available: bool
    note: str


#: Said in full, every time, because the consequences do not look like an OCR
#: problem when you meet them downstream. Without text the drawing's own labels
#: are gone, and the failures that follow - the main door emitted as a window,
#: lettering surviving as phantom walls, scale falling back to a door-width
#: guess - all present as geometry bugs. Naming them here is what stops someone
#: debugging the wall detector for an afternoon.
_MISSING_OCR_NOTE = (
    "OCR unavailable ({what}). The drawing's labels cannot be read, so: opening "
    "tags (D/MD/W/V) are lost and door-vs-window is guessed from ink; lettering "
    "is not erased and survives as phantom walls; printed room dimensions are "
    "unavailable so scale falls back to a door-width prior; rooms are named by "
    "area. Install Tesseract and re-run - see docs/SETUP.md."
)


def run_ocr(gray: np.ndarray, cfg: PipelineSettings) -> OcrResult:
    try:
        import pytesseract
        from pytesseract import TesseractNotFoundError
    except ImportError:
        return OcrResult([], [], False, _MISSING_OCR_NOTE.format(what="pytesseract is not installed"))

    tokens: list[TextToken] = []
    try:
        prepared, upscale = _prepare_for_ocr(gray)
        # Three passes, because no single Tesseract mode reads a floor plan well:
        #   PSM 6  - assumes a uniform block; best at keeping a dimension string
        #            like 19'-9" X 15'-10" together on one line
        #   PSM 11 - sparse text; best at finding isolated labels in the middle
        #            of line work, which PSM 6 skips
        #   PSM 11 rotated 90 - vertical labels, routine in a narrow passage or
        #            balcony
        # Duplicates across passes are resolved by confidence in _deduplicate.
        tokens.extend(_ocr_pass(pytesseract, prepared, psm=6, rotation=0, upscale=upscale))
        tokens.extend(_ocr_pass(pytesseract, prepared, psm=11, rotation=0, upscale=upscale))
        tokens.extend(
            _ocr_pass(pytesseract, prepared, psm=11, rotation=90,
                      shape=prepared.shape, upscale=upscale)
        )
    except TesseractNotFoundError:
        return OcrResult(
            [], [], False,
            _MISSING_OCR_NOTE.format(what="the tesseract binary is not on PATH"),
        )
    except Exception as exc:
        return OcrResult([], [], False, f"OCR failed ({exc.__class__.__name__}); continuing without text")

    tokens = [t for t in tokens if t.confidence >= cfg.ocr_min_confidence and t.text.strip()]
    tokens = _deduplicate(tokens)
    dimensions = extract_dimensions(tokens)
    return OcrResult(
        tokens=tokens,
        dimensions=dimensions,
        available=True,
        note=f"OCR found {len(tokens)} tokens and {len(dimensions)} dimension strings",
    )


#: Long-edge target for OCR. Room labels on a builder's brochure are 8-12 px
#: tall at plan scale and Tesseract's accuracy falls off a cliff below ~20 px
#: cap height, so we upsample rather than hope.
_OCR_TARGET_LONG_EDGE = 2400
_OCR_MAX_UPSCALE = 3.0


def _prepare_for_ocr(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Upscale small text and normalise contrast. Returns the image and factor."""
    h, w = gray.shape[:2]
    scale = min(_OCR_MAX_UPSCALE, max(1.0, _OCR_TARGET_LONG_EDGE / max(h, w)))
    if scale > 1.01:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        scale = 1.0
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX), scale


def _ocr_pass(
    pytesseract, image: np.ndarray, psm: int, rotation: int, upscale: float, shape=None
) -> list[TextToken]:
    if rotation == 90:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

    config = f"--psm {psm} -c tessedit_char_blacklist=|~^"
    data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)

    tokens: list[TextToken] = []
    for i in range(len(data["text"])):
        text = str(data["text"][i]).strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        if rotation == 90 and shape is not None:
            # Undo the rotation so every token is in the upright frame.
            orig_h = shape[0]
            x, y, w, h = y, orig_h - x - w, h, w
        # Back into source-image pixels, so token positions can be tested
        # against room polygons without every caller knowing about upscaling.
        if upscale != 1.0:
            x, y, w, h = (int(round(v / upscale)) for v in (x, y, w, h))
        tokens.append(TextToken(text=text, x=x, y=y, w=w, h=h, confidence=conf))
    return tokens


def rescan_room_labels(
    gray: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    cfg: PipelineSettings,
) -> list[TextToken | None]:
    """Zoomed second look for the name of a room the page-level passes missed.

    The same argument as :func:`plan2ifc.vision.tags.read_tag_glyphs`, applied
    one level up. Upscaling the whole page enough to resolve small lettering
    costs more than the rest of the pipeline; upscaling one room's box costs
    microseconds, and by this point we know exactly which boxes are worth it -
    the ones that came back without a name.

    The case that motivates it is lettering set **vertically**, which is routine
    for a narrow room: the common W.C. beside the stair on ``medium.pdf`` is
    650 mm wide, so its label is turned through ninety degrees, and at page
    scale it is six pixels of stroke inside a staircase. Cropped and blown up it
    reads ``TOILET`` at 95% confidence. There is a rotated page-level pass
    already and it does not find this - a rotated pass fixes the orientation and
    not the size, and the size is what is wrong.

    Returns one token per box, positioned at the box's centre, or ``None``.
    Deliberately narrow: a reading is kept **only** if it resolves through the
    room lexicon. This step is allowed to supply a room name and nothing else,
    so the worst it can do is fail to.
    """
    try:
        import pytesseract
    except ImportError:
        return [None] * len(boxes)

    height, width = gray.shape[:2]
    out: list[TextToken | None] = []
    for x0, y0, x1, y1 in boxes:
        # A single pixel of inset, and no more. A region is already the *free
        # space* between the walls, so there is no masonry to trim - and a
        # proportional inset takes a real bite out of a narrow room: on the
        # 41 px W.C. beside the stair, 8% off each side clipped the last two
        # pixels of the lettering and the word stopped being readable.
        cx0, cy0 = int(max(0, x0 + 1)), int(max(0, y0 + 1))
        cx1, cy1 = int(min(width, x1 - 1)), int(min(height, y1 - 1))
        if cx1 - cx0 < 8 or cy1 - cy0 < 8:
            out.append(None)
            continue
        crop = gray[cy0:cy1, cx0:cx1]

        best: tuple[float, str] | None = None
        for rotation in (None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
            view = crop if rotation is None else cv2.rotate(crop, rotation)
            scale = _ROOM_RESCAN_CAP_HEIGHT / max(min(view.shape[:2]), 1)
            scale = float(np.clip(scale, 1.0, _ROOM_RESCAN_MAX_UPSCALE))
            big = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            for psm in (6, 7):
                try:
                    data = pytesseract.image_to_data(
                        big, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
                    )
                except Exception:
                    return [None] * len(boxes)
                for i in range(len(data["text"])):
                    text = str(data["text"][i]).strip()
                    if not text:
                        continue
                    try:
                        conf = float(data["conf"][i])
                    except (TypeError, ValueError):
                        continue
                    if conf < cfg.ocr_min_confidence:
                        continue
                    key = text.lower().strip(".,:;()[]")
                    if key in lexicon.STOPWORDS or key not in lexicon.ALIAS_INDEX:
                        continue
                    if best is None or conf > best[0]:
                        best = (conf, text)

        if best is None:
            out.append(None)
            continue
        centre_x, centre_y = (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0
        out.append(
            TextToken(
                text=best[1],
                x=int(centre_x) - 20,
                y=int(centre_y) - 6,
                w=40,
                h=12,
                confidence=best[0],
            )
        )
    return out


#: How tall the *short* side of a rescanned room crop is made. A room's label
#: runs along its long side, so the short side sets the cap height, and 160 px
#: puts even a six-pixel glyph well clear of what Tesseract can resolve.
_ROOM_RESCAN_CAP_HEIGHT = 160.0
_ROOM_RESCAN_MAX_UPSCALE = 12.0


def _deduplicate(tokens: list[TextToken]) -> list[TextToken]:
    """The two rotation passes both read horizontal text; keep the better copy."""
    kept: list[TextToken] = []
    for token in sorted(tokens, key=lambda t: -t.confidence):
        duplicate = False
        for other in kept:
            if (
                other.text.lower() == token.text.lower()
                and abs(other.x - token.x) < max(other.w, token.w)
                and abs(other.y - token.y) < max(other.h, token.h) * 1.5
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(token)
    return kept


# --------------------------------------------------------------------------- #
def group_into_lines(tokens: list[TextToken]) -> list[list[TextToken]]:
    """Cluster tokens into text lines by vertical overlap of their boxes.

    Bucketing by ``round(y / k)`` looks equivalent and is not: two tokens of the
    same printed line routinely differ by a pixel or two in ``y`` and land either
    side of a bucket boundary, which then interleaves them with tokens from
    elsewhere on the page. Since the merge step below relies on *adjacency*,
    that silently destroyed every multi-token dimension string.
    """
    lines: list[list[TextToken]] = []
    for token in sorted(tokens, key=lambda t: (t.y, t.x)):
        centre = token.y + token.h / 2.0
        for line in lines:
            reference = line[0]
            ref_centre = reference.y + reference.h / 2.0
            if abs(centre - ref_centre) <= 0.7 * max(token.h, reference.h, 1):
                line.append(token)
                break
        else:
            lines.append([token])
    for line in lines:
        line.sort(key=lambda t: t.x)
    return lines


def extract_dimensions(tokens: list[TextToken]) -> list[DimensionString]:
    """Parse room dimension strings, joining tokens that OCR split apart.

    Tesseract routinely breaks ``12'-0" X 10'-6"`` into three or four tokens, so
    every run of up to five horizontally adjacent tokens on the same line is
    tried as well as each token alone.
    """
    candidates: list[tuple[str, TextToken]] = [(t.text, t) for t in tokens]

    for line in group_into_lines(tokens):
        # Adjacency is measured against the *line's* type size, not the previous
        # token's height. A misread speck - Tesseract reporting a 4x10 px "="
        # where the drawing has a leader line - would otherwise set a 30 px
        # limit and break the chain, losing the dimension string that straddles
        # it. Type size is uniform along a line; token heights are not.
        heights = sorted(t.h for t in line)
        line_height = max(heights[len(heights) // 2], 6)
        for span in (2, 3, 4, 5):
            for start in range(len(line) - span + 1):
                group = line[start : start + span]
                if not all(
                    group[k + 1].x - (group[k].x + group[k].w) < 3.0 * line_height
                    for k in range(len(group) - 1)
                ):
                    continue
                merged = " ".join(t.text for t in group)
                x0 = min(t.x for t in group)
                y0 = min(t.y for t in group)
                x1 = max(t.x + t.w for t in group)
                y1 = max(t.y + t.h for t in group)
                candidates.append(
                    (
                        merged,
                        TextToken(
                            text=merged, x=x0, y=y0, w=x1 - x0, h=y1 - y0,
                            confidence=min(t.confidence for t in group),
                        ),
                    )
                )

    results: list[DimensionString] = []
    seen: set[tuple[int, int]] = set()
    # Longest merged text first, so "19'-9\" X 15'-10\"" wins over a lucky
    # sub-match inside it.
    for text, token in sorted(candidates, key=lambda pair: -len(pair[0])):
        parsed = parse_dimension(text, token)
        if parsed is None:
            continue
        key = (round(token.x / 20), round(token.y / 20))
        if key in seen:
            continue
        seen.add(key)
        results.append(parsed)
    return results


def parse_dimension(text: str, token: TextToken) -> DimensionString | None:
    """Parse one string into millimetres, or ``None``.

    Order matters: feet-inches first (its quote marks are unambiguous), then
    decimal metres, then bare millimetres. The plausibility gate at the end is
    what stops ``2019 X 2020`` in a title block being read as a room.
    """
    cleaned = _normalise_dimension_text(text)

    match = _FT_IN.search(cleaned) or _FT_IN_NOSEP.search(cleaned)
    if match:
        # Inches run 0-11. Enforcing that is not pedantry: Tesseract routinely
        # reads the vulgar fraction in 11'-4.5" as a digit, giving 11'-43", which
        # would otherwise parse cleanly as a plausible 4445 mm and poison the
        # scale. Rejecting the reading is always better than accepting a wrong
        # number that looks right.
        if not _inches_valid(match.group("i1")) or not _inches_valid(match.group("i2")):
            return None
        w = (
            int(match.group("f1")) * _MM_PER_FOOT
            + (int(match.group("i1") or 0) + _fraction_value(match.group("fr1"))) * _MM_PER_INCH
        )
        h = (
            int(match.group("f2")) * _MM_PER_FOOT
            + (int(match.group("i2") or 0) + _fraction_value(match.group("fr2"))) * _MM_PER_INCH
        )
        return _validated(cleaned, w, h, token, "ft_in")

    match = _METRIC_M.search(cleaned)
    if match:
        w = float(match.group("a").replace(",", ".")) * 1000.0
        h = float(match.group("b").replace(",", ".")) * 1000.0
        return _validated(cleaned, w, h, token, "metric_m")

    match = _METRIC_MM.search(cleaned)
    if match:
        w = float(match.group("a"))
        h = float(match.group("b"))
        return _validated(cleaned, w, h, token, "metric_mm")

    return _parse_feet_inches_without_foot_marks(cleaned, token)


#: Feet in one digit group, then inches. ``163`` is 16'3" and ``1110`` is 11'10":
#: the drafter writes feet first, so the *trailing* one or two digits are the
#: inches. Ordered most-likely-first; the caller takes the first reading that
#: describes a possible room.
def _feet_inches_readings(digits: str) -> list[float]:
    """Every length ``digits`` could mean, best guess first, in millimetres."""
    readings: list[float] = []

    def add(feet: str, inches: str) -> None:
        if not feet or not feet.isdigit():
            return
        if inches and not (inches.isdigit() and 0 <= int(inches) <= 11):
            return
        readings.append(int(feet) * _MM_PER_FOOT + int(inches or 0) * _MM_PER_INCH)

    if len(digits) <= 2:
        # "10" is far more often ten feet than one foot ten, and "66" cannot be
        # sixty-six feet in a flat. Offer both and let the plausibility gate say.
        add(digits, "")
        add(digits[0], digits[1:])
    elif len(digits) == 3:
        add(digits[:2], digits[2:])   # 163 -> 16'3"
        add(digits[:1], digits[1:])   # 110 -> 1'10", if the above failed
    else:
        add(digits[:2], digits[2:])   # 1110 -> 11'10"
    return readings


def _parse_feet_inches_without_foot_marks(
    cleaned: str, token: TextToken
) -> DimensionString | None:
    """Read ``66"X10"`` as 6'6" x 10' - the foot mark is gone, not the dimension.

    Why this is needed at all
    -------------------------
    A foot mark is a single apostrophe set beside 8-10 px type. Tesseract drops
    it far more often than it drops anything else on a plan, and when it does the
    digits it kept are still perfectly informative: ``medium.pdf`` prints
    ``6'6"X10'`` and OCR returns ``66"X10"``, ``16'3"X10'`` and it returns
    ``163"X10"``. The strict pattern requires the mark, so **all thirty-two room
    dimensions on that sheet parsed as nothing**, the scale fell through to a
    door-width guess 11% out, and the validator reported "no printed room
    dimensions were found" on a drawing that prints one in every room.

    Why guessing is safe here, when guessing is usually not
    ------------------------------------------------------
    Without the mark, ``66`` could be sixty-six feet or six foot six, and there
    is no threshold worth arguing about that separates them in general. So this
    does not pick - it enumerates both, and hands each pairing to the same
    plausibility gate every other reading passes through. **The ambiguity is
    resolved by what a room can physically be**, not by a constant:

        66 x 10  ->  66'0" x 10'0"  = 20117 x 3048 mm  - rejected, over 12 m
                     6'6"  x 10'0"  =  1981 x 3048 mm  - accepted

    and ``10`` stays ten feet in the same breath, because 1'0" is under the 900
    mm floor. Three further gates stand behind this one: the pattern is anchored
    end to end so it cannot chew a fragment out of a longer number, it runs last
    so a genuine millimetre pair like ``3000 X 3300`` is claimed by the metric
    reader first, and the scale estimator only uses a dimension whose two axes
    agree to 12% with the pixel size of the room it sits in.
    """
    match = _FT_IN_NO_FOOT.match(cleaned)
    if match is None:
        return None
    for w in _feet_inches_readings(match.group("a")):
        for h in _feet_inches_readings(match.group("b")):
            parsed = _validated(cleaned, w, h, token, "ft_in_no_foot_mark")
            if parsed is not None:
                return parsed
    return None


# A single length, not a pair: 27'-7½"  |  44'  |  28750  |  9885
_SINGLE_FT_IN = re.compile(
    r"^\D{0,2}(?P<f>\d{1,3})\s*['’´`]\s*[-–\s]?\s*(?P<i>\d{1,2})?"
    + _FRACTION_GROUP.format(name="fr")
    + r"\s*[\"”″]?\D{0,2}$"
)
_SINGLE_MM = re.compile(r"^\D{0,2}(?P<v>\d{4,6})\D{0,2}$")


def parse_single_length(text: str) -> float | None:
    """One length in millimetres, or ``None``.

    Used for the overall dimension chain that runs around the outside of nearly
    every plan - ``27'-7½"`` along the top, ``28750`` along the bottom. Those
    numbers are the best scale reference on the sheet after the room dimensions:
    they are large (so a one-pixel measurement error is negligible), they are
    printed in isolation (so OCR reads them cleanly), and they describe an extent
    we can measure directly from the wall mask.
    """
    cleaned = _normalise_dimension_text(text).strip()

    match = _SINGLE_FT_IN.match(cleaned)
    if match:
        if not _inches_valid(match.group("i")):
            return None
        value = (
            int(match.group("f")) * _MM_PER_FOOT
            + (int(match.group("i") or 0) + _fraction_value(match.group("fr"))) * _MM_PER_INCH
        )
        return value if 900.0 <= value <= 200_000.0 else None

    match = _SINGLE_MM.match(cleaned)
    if match:
        value = float(match.group("v"))
        # Four-to-six digit bare numbers are millimetres on an Indian drawing.
        # Below 900 mm nothing is an overall dimension; above 200 m it is a year,
        # a phone number or a drawing code.
        return value if 900.0 <= value <= 200_000.0 else None
    return None


def _inches_valid(raw: str | None) -> bool:
    """Inches must be 0-11; anything else is a misread fraction or a typo."""
    if raw is None or raw == "":
        return True
    try:
        return 0 <= int(raw) <= 11
    except ValueError:
        return False


def _fraction_value(raw: str | None) -> float:
    """Inches expressed as a fraction, unicode or ASCII, or zero."""
    if not raw:
        return 0.0
    stripped = raw.strip()
    if stripped in _FRACTIONS:
        return _FRACTIONS[stripped]
    for pattern, value in _FRACTION_TEXT:
        if re.fullmatch(pattern, stripped):
            return value
    return 0.0


def _normalise_dimension_text(text: str) -> str:
    """Repair the ways OCR mangles a dimension string before parsing it.

    All of these are readings we get from Tesseract on real plan type: the foot
    mark read as a backtick, the multiplication sign read as a letter, en-dashes
    for hyphens, and stray spaces inside a fraction.
    """
    cleaned = (
        text.replace("–", "-")
        .replace("—", "-")
        .replace("`", "'")
        .replace("’", "'")
        .replace("´", "'")
        .replace("″", '"')
        .replace("”", '"')
        .replace("“", '"')
    )
    # Drop anything that is never part of a dimension. Tesseract sprinkles
    # stray marks through plan labels - it read 10'-0" X 9'-10" as
    # 10'-0" = x 9'-10", picking up the leader line as an equals sign - and the
    # separator pattern then failed on the junk rather than on the numbers.
    # Restricting to the dimension alphabet is safe because every character it
    # removes is, by construction, one the parser could not have used.
    cleaned = re.sub(r"[^0-9'\"xX×*\-. ¼½¾⅛⅜⅝⅞⅓⅔/]", " ", cleaned)

    # A lone X between two numbers is the dimension separator whatever its case.
    cleaned = re.sub(r"(?<=\d)\s*[xX×*]\s*(?=\d)", " X ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _validated(raw: str, w: float, h: float, token: TextToken, unit: str) -> DimensionString | None:
    # A habitable room in an Indian flat is between 0.9 m and 12 m on a side.
    if not (900.0 <= w <= 12000.0 and 900.0 <= h <= 12000.0):
        return None
    # And is not absurdly elongated - that pattern is a dimension chain, not a room.
    if max(w, h) / min(w, h) > 6.0:
        return None
    return DimensionString(raw=raw, width_mm=w, height_mm=h, token=token, unit=unit)  # type: ignore[arg-type]
