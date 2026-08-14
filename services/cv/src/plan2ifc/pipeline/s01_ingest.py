"""Stage 1 - Ingest.

Accepts JPG / PNG / WebP / TIFF / BMP / PDF / DXF and normalises everything to a
list of **plates** - one drawable sheet each - plus, where the format tells us, a
*known* scale.

Why a list rather than an image
-------------------------------
A builder's PDF is usually one plan per page, and the pages are usually the
floors: ground, first, typical, terrace. The old behaviour picked the page with
the most ink and dropped the rest, so a plan set that genuinely described four
floors silently became its densest one. Every floor above the ground was then an
assumption by construction, no matter how much the drawing said otherwise.

So the highest-ink test is now a **filter, not a selector**: every page whose ink
clears the same floor survives, in page order, and the pipeline decides which
case it is in from what it finds (``docs/MULTI_STOREY.md`` §2). Several usable
plates is case A - each plate is evidence about its own floor. Exactly one is
case B, where the storey count comes from the user and every copied element says
so.

Single-plate input is unchanged down to the byte: a one-page PDF, an image and a
DXF all produce exactly one plate, and ``IngestResult.image_bgr`` still means
"the plate the model is built on".

The DXF branch is the interesting one: a DXF already carries real-world
coordinates, so we rasterise it at a chosen millimetres-per-pixel and hand that
number forward as a ``USER``-grade scale candidate. The rest of the pipeline is
then identical for vector and raster input - one code path, and the DXF case
gets perfect scale for free. It stays single-plate: a layer-per-level DXF is a
real shape but it is not what these files do, and guessing at layer semantics
would invent storeys the drawing never claimed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import ScaleCandidate, ScaleMethod
from plan2ifc.pipeline import s01v_vector

RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Plate:
    """One drawable sheet: a PDF page, or the single image that was uploaded.

    ``index`` is the position in the *source*, which is how a plate is named in
    every report - "page 3" has to keep meaning page 3 of the user's file even
    after the plates have been reordered by their titles.
    """

    image_bgr: np.ndarray
    gray: np.ndarray
    index: int
    ink_score: float = 0.0
    label: str | None = None
    """The storey title printed on the sheet, once OCR has read it."""

    level: int | None = None
    """Sort key from that title. ``None`` means the sheet did not say."""

    spans: int = 1
    """How many storeys this sheet stands for - 4 for "1ST TO 4TH FLOOR PLAN"."""

    vector: s01v_vector.VectorPage | None = None
    """This page's CAD paths, when it had any worth reading.

    ``None`` for every scan, every photograph and every raster export, which is
    to say for both of the other real plans in the regression set. When it is
    set, the runner reads walls and openings from it instead of detecting them,
    and the raster below is kept only for OCR and for the review overlay.
    """

    provisional: bool = False
    """Kept on suspicion: too little ink to be sure, not little enough to drop.

    A page in this band is only a floor if its own title block says so. The
    alternative - one absolute threshold - has to choose between dropping a
    sparse terrace plan (an outline, a parapet and a stair head) and keeping
    every notes page, and neither is acceptable when the cost of the first is a
    missing storey. The title breaks the tie, and it is read in stage 2 where
    the OCR already runs rather than by a second pass over the page here.
    """

    @property
    def name(self) -> str:
        """How this plate is referred to in every report.

        Always the page number, never the title. A stage report that says
        "preprocess (First Floor)" reads as though the pipeline is confident
        which floor that sheet is, and if the title was misread the report then
        agrees with itself all the way down. The page number is a fact about the
        user's file; the title is an inference, and it is shown where the
        inference is being made.
        """
        return f"page {self.index + 1}"


@dataclass
class IngestResult:
    plates: list[Plate]
    source_kind: str
    downscale_factor: float = 1.0
    scale_candidates: list[ScaleCandidate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def image_bgr(self) -> np.ndarray:
        """The first plate's colour image.

        Kept as a property rather than deleted: every single-plate call site -
        the debug renders, the review overlay, the API - means "the plate the
        model is built on", and for those inputs that is still plates[0].
        """
        return self.plates[0].image_bgr

    @property
    def gray(self) -> np.ndarray:
        return self.plates[0].gray


class IngestError(ValueError):
    """Raised for input we cannot turn into an image at all."""


def ingest(path: Path, cfg: PipelineSettings, page: int | None = None) -> IngestResult:
    """Read ``path`` into plates.

    ``page`` is 1-based and forces a single plate, which is the escape hatch for
    a plan set whose pages are not floors - a section, a schedule sheet drawn
    densely enough to survive the ink filter, or a revision of the same floor.
    """
    suffix = path.suffix.lower()
    if suffix in RASTER_SUFFIXES:
        return _ingest_raster(path, cfg)
    if suffix == ".pdf":
        return _ingest_pdf(path, cfg, page)
    if suffix == ".dxf":
        return _ingest_dxf(path, cfg)
    raise IngestError(f"Unsupported input format: {suffix or '<none>'}")


# --------------------------------------------------------------------------- #
# Storey titles
# --------------------------------------------------------------------------- #
#: Ordinals as Indian and British practice numbers them - the floor at grade is
#: the Ground Floor, the one above it is the First. Both the word and the digit
#: form appear on these sheets ("FIRST FLOOR PLAN", "1ST FLOOR PLAN").
_ORDINALS = (
    ("ground", 0), ("first", 1), ("1ST", 1), ("second", 2), ("2ND", 2),
    ("third", 3), ("3RD", 3), ("fourth", 4), ("4TH", 4), ("fifth", 5), ("5TH", 5),
    ("sixth", 6), ("6TH", 6), ("seventh", 7), ("7TH", 7), ("eighth", 8), ("8TH", 8),
    ("ninth", 9), ("9TH", 9), ("tenth", 10), ("10TH", 10),
    ("eleventh", 11), ("11TH", 11), ("twelfth", 12), ("12TH", 12),
)

#: A terrace is above every numbered floor whatever the sheet order says, and a
#: basement is below every one. Sort keys, not elevations - the runner renumbers
#: to consecutive levels once it knows how many plates there are.
TERRACE_LEVEL = 90
BASEMENT_LEVEL = -1

#: A "TYPICAL FLOOR PLAN" is not a level at all: it is the drawing saying "every
#: floor above the ground looks like this" without saying how many there are.
#: That is case B wearing case A's clothes, so it is recognised, named, and
#: deliberately given no level - the storey count still has to come from the user,
#: *unless* the same title block also prints the range it covers (see
#: :func:`read_sheet`), which is the drawing answering the question itself.
TYPICAL_LEVEL = None

#: Titles that mean "this sheet is not a floor plan". A plan set carries these
#: as often as it carries floors, and an elevation is the worst possible plate:
#: it has as much line work as a plan, so the ink filter keeps it, and its
#: geometry is a *vertical* section of the building, so it lands in the shared
#: coordinate frame as a floor whose walls are storey heights rather than room
#: widths. That drags the building's envelope - and therefore the alignment and
#: the frame every other plate is placed on - out of shape.
#:
#: "SITE PLAN" and "KEY PLAN" are in the list for a different reason: they are
#: plans, but they are not floors. Read as a storey, a site plan puts the plot
#: boundary in the building.
_NOT_PLAN_PATTERNS = (
    (re.compile(r"\bELEVATIONS?\b"), "an elevation"),
    (re.compile(r"\bSECTIONS?\s+(?:AT\s+)?[A-Z]{1,2}\s*[- ]\s*[A-Z]{1,2}\b"), "a section"),
    (re.compile(r"\b(?:CROSS|LONGITUDINAL)\s+SECTIONS?\b"), "a section"),
    (re.compile(r"\bSCHEDULE\s+OF\b|\b(?:DOOR|WINDOW|JOINERY|FINISH)\s+SCHEDULE\b"), "a schedule"),
    (re.compile(r"\bAREA\s+STATEMENT\b"), "an area statement"),
    (re.compile(r"\b(?:SITE|KEY|LOCATION|BLOCK)\s+PLAN\b"), "a site or key plan"),
    (re.compile(r"\bSPECIFICATIONS?\b"), "a specification sheet"),
)


def _ordinal_alternation() -> str:
    return "|".join(re.escape(word.upper()) for word, _ in _ORDINALS)


#: "1ST TO 4TH FLOOR PLAN". One sheet, four storeys, and the drawing saying so
#: in its own words - which is a different thing from us inferring it from an
#: internal staircase. Read as a single ordinal it is worse than useless: the
#: existing patterns match the *second* ordinal, so a plate covering floors 1-4
#: is read as the fourth floor alone, named "4TH Floor" and stood at grade.
_RANGE_PATTERNS = (
    # "1ST TO 4TH FLOOR", "1ST FLOOR TO 4TH FLOOR", "FIRST THRU FOURTH FLOOR"
    re.compile(
        rf"\b({_ordinal_alternation()})\s+(?:(?:FLOORS?|FLRS?)\s+)?"
        rf"(?:TO|THRU|THROUGH|UPTO|UP\s+TO)\s+"
        rf"({_ordinal_alternation()})\s+(?:FLOORS?|FLRS?)\b"
    ),
    # "1ST-4TH FLOOR". Punctuation is normalised to a space before matching, so
    # the dash is gone by the time we get here and the two ordinals are simply
    # adjacent. Requiring adjacency is what keeps this from reading a scrambled
    # "GROUND FLOOR ... FIRST FLOOR" as a range: there is a word between those.
    re.compile(
        rf"\b({_ordinal_alternation()})\s+({_ordinal_alternation()})\s+(?:FLOORS?|FLRS?)\b"
    ),
)

_ORDINAL_LEVELS = {word.upper(): level for word, level in _ORDINALS}


def _pretty_ordinal(word: str) -> str:
    return word.capitalize() if word.isalpha() else word.upper()


def _title_patterns() -> list[tuple[re.Pattern[str], int | None, str]]:
    patterns: list[tuple[re.Pattern[str], int | None, str]] = [
        (re.compile(r"\bTYPICAL\s+(?:FLOOR|FLR)\b"), TYPICAL_LEVEL, "Typical Floor"),
        (re.compile(r"\b(?:TERRACE|ROOF)\b"), TERRACE_LEVEL, "Terrace"),
        (re.compile(r"\bBASEMENT\b"), BASEMENT_LEVEL, "Basement"),
    ]
    for word, level in _ORDINALS:
        # The word FLOOR is required. A bare ordinal is not a storey title - it
        # is a revision number, a drawing number or a schedule row, and reading
        # one as a level would reorder a plan set on the strength of a coincidence.
        patterns.append(
            (
                re.compile(rf"\b{word.upper()}\s+(?:FLOOR|FLR)\b"),
                level,
                f"{_pretty_ordinal(word)} Floor",
            )
        )
    return patterns


_TITLE_PATTERNS = _title_patterns()


def reading_order(tokens) -> str:
    """OCR tokens as one string, in the order a person would read them.

    Tesseract does not return tokens in reading order across a page - on these
    sheets the title block comes back as "GROUND PLAN FLOOR", with the words of
    one line interleaved by block. Joining them as they arrive and then looking
    for "GROUND FLOOR" finds nothing, which is not a failure to read the title;
    it is a failure to reassemble it. Rows are recovered by banding on the median
    token height and sorting within a band by x.
    """
    if not tokens:
        return ""
    heights = sorted(token.h for token in tokens)
    band = max(heights[len(heights) // 2] * 0.6, 1.0)
    ordered = sorted(tokens, key=lambda t: (round(t.centre.y / band), t.centre.x))
    return " ".join(token.text for token in ordered)


@dataclass(frozen=True)
class SheetInfo:
    """What a sheet's own words say it is.

    ``kind`` is the part that decides whether the sheet becomes a storey at all:

    * ``"plan"`` - a floor plan, whatever the ink filter thought of it;
    * ``"not_plan"`` - an elevation, a section, a schedule, a site plan. It has
      to be dropped *before* stage 8, because a section read as a floor lands in
      the shared coordinate frame and moves the frame every other plate sits on;
    * ``"unknown"`` - the sheet did not say. Page order and the ink filter stand.

    ``spans`` is how many storeys this one sheet stands for: 1 for an ordinary
    floor plan, 4 for "1ST TO 4TH FLOOR PLAN". It is the only place a storey
    count may come from without the user, because it is not an inference - it is
    the drawing's own sentence, read under the same tag-authority rule the
    opening stage uses.
    """

    kind: str = "unknown"
    level: int | None = None
    name: str | None = None
    spans: int = 1
    matched: str | None = None

    @property
    def is_plan(self) -> bool:
        return self.kind == "plan"

    @property
    def is_not_plan(self) -> bool:
        return self.kind == "not_plan"

    @property
    def title(self) -> tuple[int | None, str] | None:
        return None if self.name is None else (self.level, self.name)


def _normalise(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", " ", text).upper()


def _range_title(blob: str) -> tuple[int, int | None, str, int] | None:
    """``(position, level, name, spans)`` for a "1ST TO 4TH FLOOR" title."""
    for pattern in _RANGE_PATTERNS:
        match = pattern.search(blob)
        if match is None:
            continue
        low = _ORDINAL_LEVELS.get(match.group(1).upper())
        high = _ORDINAL_LEVELS.get(match.group(2).upper())
        if low is None or high is None or high <= low:
            continue
        name = f"{_pretty_ordinal(match.group(1))} to {_pretty_ordinal(match.group(2))} Floor"
        return match.start(), low, name, high - low + 1
    return None


def read_sheet(text: str) -> SheetInfo:
    """Classify one sheet from its text, and read its storey title if it has one.

    Arbitration between "this is a floor plan" and "this is an elevation" is by
    **earliest match**, which is the same rule that already settles two floor
    titles on one sheet. A title block says its piece once and at one end of the
    sheet; a later mention is a cross-reference to another drawing. So a plan
    that carries a section marker stays a plan, and an elevation that annotates
    the ground floor level is still an elevation.
    """
    blob = _normalise(text)

    floor: tuple[int, int | None, str, int] | None = _range_title(blob)
    for pattern, level, name in _TITLE_PATTERNS:
        match = pattern.search(blob)
        if match is None:
            continue
        if floor is None or match.start() < floor[0]:
            floor = (match.start(), level, name, 1)

    # "TYPICAL FLOOR PLAN (1ST TO 4TH FLOOR)" - the range is the more specific
    # statement of the two and it is the one that carries a count, so it wins
    # over the TYPICAL that happens to be printed first.
    if floor is not None and floor[3] == 1:
        ranged = _range_title(blob)
        if ranged is not None and floor[1] is None:
            floor = (floor[0], ranged[1], ranged[2], ranged[3])

    not_plan: tuple[int, str] | None = None
    for pattern, description in _NOT_PLAN_PATTERNS:
        match = pattern.search(blob)
        if match is not None and (not_plan is None or match.start() < not_plan[0]):
            not_plan = (match.start(), description)

    if not_plan is not None and (floor is None or not_plan[0] < floor[0]):
        return SheetInfo(kind="not_plan", matched=not_plan[1])
    if floor is None:
        return SheetInfo(kind="unknown")
    return SheetInfo(kind="plan", level=floor[1], name=floor[2], spans=floor[3])


def storey_title(text: str) -> tuple[int | None, str] | None:
    """Read a storey title out of a sheet's text, or ``None`` if it has none.

    This is the same tag-authority principle the opening stage runs on: the
    drawing's own words beat our inference. A plan set whose pages are out of
    order, or which starts with a first floor because the ground floor is on a
    separate sheet, is described correctly by its titles and wrongly by its page
    numbers - so when a title is legible it decides the level, and when it is
    not, page order stands in.

    The match is deliberately strict - the ordinal and the word FLOOR, adjacent.
    A title that is not read falls back to page order, which is right far more
    often than not; a title that is read *wrongly* reorders a plan set, and a
    building with its floors swapped is a file nothing downstream can question.
    Missing one is cheap, inventing one is not.

    Returns ``(level, name)``. ``level`` is a sort key and may be ``None`` for a
    title like "TYPICAL FLOOR" that names no particular floor. Callers that need
    to know how many storeys the sheet stands for, or whether it is a floor plan
    at all, want :func:`read_sheet` - this is the two-value view of it that the
    ordering code and its tests have always used.

    Earliest match wins. A title block sits at one end of the sheet and says its
    piece once; a later mention is a note referring to another floor ("SLAB
    LEVEL AS FIRST FLOOR"), which is not this sheet's title.
    """
    return read_sheet(text).title


# --------------------------------------------------------------------------- #
def _ingest_raster(path: Path, cfg: PipelineSettings) -> IngestResult:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IngestError("File could not be decoded as an image")
    img, factor = _downscale(img, cfg.max_image_dim_px)
    notes = []
    if factor != 1.0:
        notes.append(f"Downscaled by {factor:.3f} to cap the long edge at {cfg.max_image_dim_px}px")
    return IngestResult(
        plates=[_plate(img, index=0)],
        source_kind="raster",
        downscale_factor=factor,
        notes=notes,
    )


def _ingest_pdf(path: Path, cfg: PipelineSettings, page: int | None = None) -> IngestResult:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise IngestError("PDF support requires pypdfium2") from exc

    doc = pdfium.PdfDocument(path)
    if len(doc) == 0:
        raise IngestError("PDF has no pages")

    if page is not None:
        if not 1 <= page <= len(doc):
            raise IngestError(f"Page {page} is outside this PDF's 1-{len(doc)}")
        indices = [page - 1]
    else:
        indices = list(range(min(len(doc), cfg.max_plates)))

    rendered: list[tuple[int, float, np.ndarray]] = []
    for index in indices:
        bitmap = doc[index].render(scale=cfg.pdf_render_dpi / 72.0)
        arr = bitmap.to_numpy()
        rgb = arr[:, :, :3] if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ink = float((gray < 200).mean())
        # A page that is 60% dark is a photo or a render, not a line drawing.
        score = ink if ink < 0.5 else 0.0
        rendered.append((index, score, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))

    if not rendered:
        raise IngestError("Could not rasterise any PDF page")

    # The ink test is a filter now, not a selector. Every page carrying a
    # comparable amount of line work is a plan sheet and is kept, in page order;
    # a cover sheet, a photograph or a mostly-blank notes page falls below the
    # floor and is dropped, which is what the old "densest page wins" rule was
    # really doing on a one-plan file. Relative to the inkiest page rather than
    # absolute, because ink density is a property of the drawing's scale and pen
    # weight, not a constant across plan sets.
    #
    # Between the two thresholds is a band where the ink alone cannot decide. A
    # sparse terrace plan and a page of notes look the same from here, and the
    # old single threshold had to pick which one to be wrong about - silently,
    # and in the direction that loses a storey. Pages in the band are carried
    # forward as *provisional* and the runner keeps them only if their title
    # block says they are floors (see :class:`Plate.provisional`).
    best_ink = max(score for _, score, _ in rendered)
    rescued: list[int] = []
    if best_ink <= 0.0:
        # Every page reads as a photograph or a render. The old code took the
        # first page anyway rather than refusing the file, and it was right to:
        # a scanned plan printed dark is still the only drawing we have.
        kept = [(index, score, img, False) for index, score, img in rendered[:1]]
    else:
        floor = best_ink * cfg.plate_ink_floor_fraction
        rescue_floor = best_ink * min(cfg.plate_ink_rescue_fraction, cfg.plate_ink_floor_fraction)
        kept = []
        for index, score, img in rendered:
            if score >= floor:
                kept.append((index, score, img, False))
            elif score >= rescue_floor:
                kept.append((index, score, img, True))
                rescued.append(index)

    # Is this a CAD plot or a picture of one? Asked before the plates are sized,
    # because the answer changes what size they should be: the 2400 px cap exists
    # to bound the cost of wall morphology, and on the vector path no morphology
    # runs. What the raster is still needed for is OCR, and at 2400 px a 28.75 m
    # plan puts its room lettering at 8 px, which Tesseract does not read.
    vector_pages = _vector_page_indices(doc, [index for index, _, _, _ in kept], cfg)
    max_dim = cfg.vector_max_image_dim_px if vector_pages else cfg.max_image_dim_px

    plates: list[Plate] = []
    factors: list[float] = []
    for index, score, img, provisional in kept:
        scaled, factor = _downscale(img, max_dim)
        factors.append(factor)
        plate = _plate(scaled, index=index, ink_score=score, provisional=provisional)
        if index in vector_pages:
            plate.vector = s01v_vector.read_vector_page(
                path, index, (cfg.pdf_render_dpi / 72.0) * factor, cfg
            )
        plates.append(plate)
    factor = factors[0]

    notes = []
    read_as_vectors = [p for p in plates if p.vector is not None]
    if read_as_vectors:
        first = read_as_vectors[0].vector
        notes.append(
            f"{len(read_as_vectors)} of {len(plates)} page(s) are CAD plots, not pictures: "
            f"{first.object_count} path objects on {len(first.layers)} colour layers, and no "
            "text layer at all. Their geometry is read from the paths, so wall positions, "
            "wall thicknesses and opening widths are the drawing's own numbers rather than "
            "measurements of a rendering of them. The raster is still made, and is still "
            "what the OCR and the review overlay use."
        )
    if page is None and len(doc) > len(indices):
        # Silently reading the first twelve pages of a twenty-page set means
        # silently discarding floors. The cap is a cost ceiling and it is
        # allowed to bite - it is not allowed to bite quietly.
        notes.append(
            f"This PDF has {len(doc)} pages and only the first {len(indices)} were read "
            f"(max_plates={cfg.max_plates}). Any floor drawn past page {len(indices)} is "
            "missing from the model; use --page, or raise max_plates, to reach it."
        )
    if page is not None:
        notes.append(
            f"Rendered PDF page {page} of {len(doc)} at {cfg.pdf_render_dpi} DPI "
            "(forced with --page; the other pages were not read)"
        )
    elif len(plates) == 1:
        notes.append(
            f"Rendered PDF page {plates[0].index + 1} of {len(doc)} "
            f"at {cfg.pdf_render_dpi} DPI"
        )
    else:
        pages = ", ".join(str(p.index + 1) for p in plates)
        dropped = len(rendered) - len(plates)
        notes.append(
            f"Rendered {len(plates)} of {len(doc)} PDF pages at {cfg.pdf_render_dpi} DPI "
            f"as plan plates: {pages}"
            + (f" ({dropped} pages carried too little line work to be a plan)" if dropped else "")
        )
    if rescued:
        notes.append(
            "Page(s) "
            + ", ".join(str(index + 1) for index in rescued)
            + " carry little line work - sparse enough to be a terrace plan and sparse "
            "enough to be a notes page. They are kept only if their title block says "
            "they are floor plans."
        )
    return IngestResult(
        plates=plates,
        source_kind="pdf",
        downscale_factor=factor,
        notes=notes,
    )


def _vector_page_indices(doc, indices: list[int], cfg: PipelineSettings) -> set[int]:
    """Which of the kept pages carry enough CAD paths to be read as geometry.

    Deliberately a cheap count and nothing more. Whether the paths are actually a
    floor plan - whether they pair into a wall schedule - is
    :func:`s01v_vector.classify_layers`'s question, and it needs the geometry
    loaded to answer it. Asking a weaker question here keeps the decision to
    *load* separate from the decision to *believe*, so a PDF whose paths turn out
    to be a company logo costs one count and falls back silently.
    """
    if not cfg.vector_ingest:
        return set()
    try:
        import pypdfium2.raw as raw
    except ImportError:  # pragma: no cover - dependency is declared for [pdf]
        return set()
    found: set[int] = set()
    for index in indices:
        try:
            if raw.FPDFPage_CountObjects(doc[index]) >= cfg.vector_min_path_objects:
                found.add(index)
        except Exception:  # pragma: no cover - a malformed page is not a crash
            continue
    return found


def _ingest_dxf(path: Path, cfg: PipelineSettings) -> IngestResult:
    """Rasterise a DXF's model space, and carry its exact scale forward."""
    try:
        import ezdxf
    except ImportError as exc:  # pragma: no cover
        raise IngestError("DXF support requires ezdxf") from exc

    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()

    segments: list[tuple[float, float, float, float]] = []
    for entity in msp:
        dxftype = entity.dxftype()
        try:
            if dxftype == "LINE":
                s, e = entity.dxf.start, entity.dxf.end
                segments.append((s.x, s.y, e.x, e.y))
            elif dxftype in ("LWPOLYLINE", "POLYLINE"):
                pts = [(p[0], p[1]) for p in entity.get_points("xy")] if dxftype == "LWPOLYLINE" \
                    else [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
                closed = bool(getattr(entity, "closed", False) or entity.dxf.get("flags", 0) & 1)
                ring = pts + [pts[0]] if closed and len(pts) > 2 else pts
                segments.extend(
                    (ring[i][0], ring[i][1], ring[i + 1][0], ring[i + 1][1])
                    for i in range(len(ring) - 1)
                )
            elif dxftype in ("ARC", "CIRCLE"):
                c = entity.dxf.center
                r = entity.dxf.radius
                start = math.radians(getattr(entity.dxf, "start_angle", 0.0))
                end = math.radians(getattr(entity.dxf, "end_angle", 360.0))
                if end <= start:
                    end += 2 * math.pi
                steps = max(8, int((end - start) / 0.15))
                prev = None
                for i in range(steps + 1):
                    ang = start + (end - start) * i / steps
                    pt = (c.x + r * math.cos(ang), c.y + r * math.sin(ang))
                    if prev is not None:
                        segments.append((prev[0], prev[1], pt[0], pt[1]))
                    prev = pt
        except Exception:
            continue

    if not segments:
        raise IngestError("DXF contained no drawable geometry")

    arr = np.asarray(segments, dtype=np.float64)
    min_x, max_x = float(arr[:, [0, 2]].min()), float(arr[:, [0, 2]].max())
    min_y, max_y = float(arr[:, [1, 3]].min()), float(arr[:, [1, 3]].max())
    span = max(max_x - min_x, max_y - min_y)
    if span <= 0:
        raise IngestError("DXF geometry is degenerate")

    # DXF units are usually millimetres in Indian practice; if the drawing spans
    # less than 500 units it is almost certainly metres.
    unit_mm = 1000.0 if span < 500 else 1.0
    margin_px = 40
    px_per_unit = (cfg.max_image_dim_px - 2 * margin_px) / span
    width = int((max_x - min_x) * px_per_unit) + 2 * margin_px
    height = int((max_y - min_y) * px_per_unit) + 2 * margin_px

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for x1, y1, x2, y2 in segments:
        p1 = (int((x1 - min_x) * px_per_unit) + margin_px, height - margin_px - int((y1 - min_y) * px_per_unit))
        p2 = (int((x2 - min_x) * px_per_unit) + margin_px, height - margin_px - int((y2 - min_y) * px_per_unit))
        cv2.line(canvas, p1, p2, (0, 0, 0), 2, cv2.LINE_8)

    mm_per_px = unit_mm / px_per_unit
    candidate = ScaleCandidate(
        method=ScaleMethod.USER,
        mm_per_px=mm_per_px,
        confidence=1.0,
        support=len(segments),
        detail=f"Exact scale from DXF model space ({'m' if unit_mm == 1000 else 'mm'} units)",
    )
    return IngestResult(
        plates=[_plate(canvas, index=0)],
        source_kind="dxf",
        scale_candidates=[candidate],
        notes=[f"Rasterised {len(segments)} DXF segments at {mm_per_px:.2f} mm/px"],
    )


def _plate(
    image_bgr: np.ndarray, index: int, ink_score: float = 0.0, provisional: bool = False
) -> Plate:
    return Plate(
        image_bgr=image_bgr,
        gray=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY),
        index=index,
        ink_score=ink_score,
        provisional=provisional,
    )


def _downscale(img: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_dim:
        return img, 1.0
    factor = max_dim / long_edge
    # INTER_AREA is the right filter for shrinking line art: it averages rather
    # than samples, so a 1 px dimension line stays visible instead of aliasing
    # in and out and creating broken phantom segments.
    resized = cv2.resize(img, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_AREA)
    return resized, factor
