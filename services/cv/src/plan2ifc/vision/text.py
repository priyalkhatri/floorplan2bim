"""Remove lettering from the drawing before any geometry is measured.

Why this is a geometry stage, not a text stage
----------------------------------------------
Every real plan carries far more text than the synthetic ones did: room names,
room dimensions, door and window tags (``D1``, ``W``, ``V``, ``MD``), level
markers, notes like ``1200 MM HIGH PARAPET WALL``, a title block, and a
dimension chain around the outside. On the first real plan we tried, **66% of
the "wall" ink after thickness filtering was lettering**.

That costs three separate things:

1. **Phantom walls.** A bold capital letter has a stroke as thick as a thin
   partition. It survives the thickness filter, becomes a tiny wall, and clutters
   the model.
2. **Room over-segmentation.** Text sitting inside a room, once it survives into
   the wall mask, cuts that room's free space into pieces. One real plan reported
   22 rooms for a 7-room flat.
3. **Time.** The topology stage is superlinear in segment count. Hundreds of
   letter fragments turned a 6-second conversion into a 40-second one.

So text removal belongs *before* wall detection, and OCR earns its keep twice:
once to name rooms, and once - more valuably - to say which ink is not geometry.

Component-level, not pixel-level
--------------------------------
Erasing the OCR bounding box outright would cut a hole in any wall the label
happens to touch, and labels touch walls constantly. Instead we erase whole
connected *components* that lie almost entirely inside a text box. A glyph is a
small blob fully inside its box and disappears; a wall passing under the same box
extends far beyond it, so the ratio test keeps it. That single rule is what makes
this safe enough to run before geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings
from plan2ifc.sketch import TextToken

#: Fraction of a component's pixels that must fall inside a text box before the
#: component is treated as lettering. High, because a false positive deletes a
#: wall and a false negative merely leaves a speck.
_INSIDE_RATIO = 0.80
#: A component larger than this fraction of the image diagonal is structural
#: whatever the OCR thinks - no glyph spans a tenth of a drawing.
_MAX_GLYPH_DIAGONAL_FRACTION = 0.06


@dataclass
class TextSuppressionResult:
    ink: np.ndarray
    """The ink mask with lettering removed."""
    text_mask: np.ndarray
    """Union of the OCR boxes, for debug rendering."""
    removed_components: int = 0
    removed_fraction: float = 0.0
    notes: list[str] = field(default_factory=list)


def build_text_mask(
    tokens: list[TextToken], shape: tuple[int, int], pad: int = 2
) -> np.ndarray:
    """Union of OCR word boxes, padded slightly to catch descenders."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    height, width = shape[:2]
    for token in tokens:
        x0 = max(0, token.x - pad)
        y0 = max(0, token.y - pad)
        x1 = min(width, token.x + token.w + pad)
        y1 = min(height, token.y + token.h + pad)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255
    return mask


def suppress_text(
    ink_mask: np.ndarray,
    tokens: list[TextToken],
    cfg: PipelineSettings,
) -> TextSuppressionResult:
    """Erase connected components that sit almost entirely inside a text box."""
    shape = ink_mask.shape[:2]
    if not tokens:
        return TextSuppressionResult(
            ink=ink_mask,
            text_mask=np.zeros(shape, dtype=np.uint8),
            notes=["No OCR tokens; text suppression skipped"],
        )

    text_mask = build_text_mask(tokens, shape)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink_mask > 0).astype(np.uint8), 8
    )
    if count <= 1:
        return TextSuppressionResult(ink=ink_mask, text_mask=text_mask)

    # How much of each component falls inside a text box, in one pass.
    inside = np.bincount(labels[text_mask > 0].ravel(), minlength=count).astype(np.float64)
    total = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    ratio = np.divide(inside, np.maximum(total, 1.0))

    diagonal = float(np.hypot(*shape))
    component_diagonal = np.hypot(
        stats[:, cv2.CC_STAT_WIDTH].astype(np.float64),
        stats[:, cv2.CC_STAT_HEIGHT].astype(np.float64),
    )

    is_text = (
        (ratio >= _INSIDE_RATIO)
        & (component_diagonal <= _MAX_GLYPH_DIAGONAL_FRACTION * diagonal)
    )
    is_text[0] = False  # background

    if not is_text.any():
        return TextSuppressionResult(
            ink=ink_mask, text_mask=text_mask,
            notes=["OCR boxes matched no removable components"],
        )

    keep = ~is_text
    keep[0] = False  # label 0 is the background; keeping it would fill the page
    cleaned = (keep[labels] * 255).astype(np.uint8)

    before = float((ink_mask > 0).sum()) or 1.0
    after = float((cleaned > 0).sum())
    removed = int(is_text.sum())
    fraction = 1.0 - after / before

    return TextSuppressionResult(
        ink=cleaned,
        text_mask=text_mask,
        removed_components=removed,
        removed_fraction=fraction,
        notes=[
            f"Removed {removed} lettering components ({fraction:.1%} of ink) "
            f"using {len(tokens)} OCR boxes"
        ],
    )


def suppress_symbol_tags(
    ink_mask: np.ndarray, tokens: list[TextToken], cfg: PipelineSettings
) -> np.ndarray:
    """Erase the small boxed tags CAD offices put beside every opening.

    Indian drawings label openings ``D``, ``D1``, ``D2``, ``W``, ``W3``, ``V``,
    ``MD``, often inside a little rectangle or with a leader line. The letter is
    handled by :func:`suppress_text`; this removes the surviving box around it,
    which would otherwise read as four tiny walls.
    """
    tags = [
        t for t in tokens
        if len(t.text.strip()) <= 3 and t.text.strip().upper().rstrip("0123456789")
        in {"D", "W", "V", "MD", "O", "CB", "M"}
    ]
    if not tags:
        return ink_mask

    cleaned = ink_mask.copy()
    height, width = ink_mask.shape[:2]
    for tag in tags:
        # A generous square around the tag: the box is drawn to fit the letter.
        pad = int(max(tag.w, tag.h) * 1.1) + 3
        x0, y0 = max(0, tag.x - pad), max(0, tag.y - pad)
        x1, y1 = min(width, tag.x + tag.w + pad), min(height, tag.y + tag.h + pad)
        window = cleaned[y0:y1, x0:x1]
        if window.size == 0:
            continue
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (window > 0).astype(np.uint8), 8
        )
        for i in range(1, count):
            # Only remove components wholly contained in the window - anything
            # touching its edge is part of the wall network passing through.
            if (
                stats[i, cv2.CC_STAT_LEFT] > 0
                and stats[i, cv2.CC_STAT_TOP] > 0
                and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < window.shape[1]
                and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < window.shape[0]
            ):
                window[labels == i] = 0
    return cleaned
