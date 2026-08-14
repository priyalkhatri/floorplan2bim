"""Stage 2 - Clean and deskew.

Three jobs, in order:

1. **Denoise** without eating thin lines. Median blur, not Gaussian: a phone
   photo's speckle is impulsive, and a Gaussian would blur a 1 px dimension line
   into the paper before it removed the speckle.
2. **Binarise** into an "ink" mask. Adaptive thresholding handles the uneven
   illumination of a photographed page; a global Otsu handles a clean scan
   better. We compute both and pick per-image using ink fraction as the referee.
3. **Deskew** so the drawing's dominant wall direction is axis-aligned. Almost
   every downstream simplification (axis snapping, coordinate clustering,
   axis-aligned room boxes) assumes orthogonality, so this stage is what makes
   those assumptions legal for a crooked phone photo.

Deskew is angle-only, never perspective. A full homography needs four
identifiable corners; a plan photographed at an angle rarely has them, and a
wrong homography destroys the geometry silently. Skew we can measure robustly
from the line-angle histogram, so we correct what we can measure and flag the
rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from plan2ifc.config import PipelineSettings


@dataclass
class PreprocessResult:
    gray: np.ndarray
    ink_mask: np.ndarray
    """uint8, 255 where ink."""
    ocr_gray: np.ndarray | None = None
    """Deskewed but *not* denoised, resampled bicubic - see :func:`preprocess`."""
    rotation_deg: float = 0.0
    orthogonality: float = 0.0
    """Fraction of line length lying on the two dominant perpendicular axes."""
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def preprocess(
    gray: np.ndarray, cfg: PipelineSettings, allow_deskew: bool = True
) -> PreprocessResult:
    """Clean, threshold and (usually) deskew one plate.

    ``allow_deskew=False`` is for a plate whose geometry is being read from CAD
    paths rather than from these pixels. Rotating the raster there would put the
    two out of register by the rotation angle, and there is nothing to gain by
    it: a CAD plot is square by construction, so any angle measured off it is
    the Hough pass finding a dimension chain, not the drawing being crooked. The
    skew is still *measured* and reported, because a non-zero reading on a file
    that cannot be crooked is worth seeing.
    """
    notes: list[str] = []
    warnings: list[str] = []

    denoised = cv2.medianBlur(gray, 3)
    ink = _binarise(denoised, cfg)

    angle, orthogonality, angle_note = _estimate_skew(ink, cfg)
    notes.append(angle_note)

    if not allow_deskew:
        if abs(angle) > 0.15:
            notes.append(
                f"Deskew skipped: this plate's geometry comes from the file's own path "
                f"coordinates, so rotating the raster by {angle:+.2f} degrees would only "
                "put the picture out of register with the geometry."
            )
        angle = 0.0

    if abs(angle) > 0.15:
        # Bilinear for the greyscale (OCR reads it, and nearest-neighbour
        # rotation shreds small type badly enough to halve token accuracy);
        # nearest for the mask, which must stay strictly binary.
        candidate_gray = _rotate(denoised, angle, border=255, interpolation=cv2.INTER_LINEAR)
        candidate_ink = _rotate(ink, angle, border=0, interpolation=cv2.INTER_NEAREST)
        candidate_ink = (candidate_ink > 127).astype(np.uint8) * 255

        # Verify rather than assume. Re-measuring the skew of the *result* costs
        # one Hough pass and catches any sign or convention error outright - a
        # deskew that makes the drawing more crooked is worse than none.
        residual, _, _ = _estimate_skew(candidate_ink, cfg)
        if abs(residual) <= abs(angle) + 0.2:
            gray_rot, ink = candidate_gray, candidate_ink
            notes.append(
                f"Deskewed by {angle:+.2f} degrees (residual {residual:+.2f})"
            )
        else:
            gray_rot = denoised
            angle = 0.0
            warnings.append(
                f"deskew_rejected: rotating by {angle:+.2f} degrees would have left a "
                f"{residual:+.2f} degree residual, so the drawing was left as-is"
            )
    else:
        gray_rot = denoised

    # A separate image for OCR, in the same frame but processed differently.
    # Measured on the benchmark plan: OCR of the denoised+nearest-neighbour image
    # recovers 1 of 7 room dimension strings; OCR of the raw image resampled
    # bicubic recovers 7 of 7. A 3x3 median is a large fraction of a 10 px glyph,
    # and the scale calibration depends entirely on those strings - so the vision
    # stages and the text stage get the image each of them needs rather than
    # sharing a compromise.
    if abs(angle) > 0.15:
        ocr_gray = _rotate(gray, angle, border=255, interpolation=cv2.INTER_CUBIC)
    else:
        ocr_gray = gray

    if orthogonality < 0.55:
        warnings.append(
            f"Only {orthogonality:.0%} of detected line length is orthogonal. The drawing may be "
            "a perspective photo or genuinely non-rectilinear; wall snapping will be conservative."
        )

    ink = _remove_speckle(ink, min_area=6)

    return PreprocessResult(
        gray=gray_rot,
        ink_mask=ink,
        ocr_gray=ocr_gray,
        rotation_deg=angle,
        orthogonality=orthogonality,
        notes=notes,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
def _binarise(gray: np.ndarray, cfg: PipelineSettings) -> np.ndarray:
    """Pick between adaptive and global thresholding using ink fraction."""
    block = cfg.adaptive_block_px | 1  # must be odd
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, cfg.adaptive_c
    )
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    frac_adaptive = float(adaptive.mean()) / 255.0
    frac_otsu = float(otsu.mean()) / 255.0

    # A line drawing is 2-25% ink. Whichever result lands in that band wins; if
    # both do, prefer adaptive (robust to phone-photo shading). If neither does,
    # take the one closer to the band - and let the caller see it in the debug
    # render rather than failing silently.
    def in_band(f: float) -> bool:
        return 0.02 <= f <= 0.25

    if in_band(frac_adaptive):
        chosen = adaptive
    elif in_band(frac_otsu):
        chosen = otsu
    else:
        chosen = adaptive if abs(frac_adaptive - 0.10) < abs(frac_otsu - 0.10) else otsu

    # Poche walls are sometimes drawn as an outline with a hatch; a 1 px close
    # bridges the anti-aliasing gaps that would otherwise split a wall in two.
    return cv2.morphologyEx(chosen, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)


def _estimate_skew(ink: np.ndarray, cfg: PipelineSettings) -> tuple[float, float, str]:
    """Length-weighted line-angle histogram, folded onto ``[0, 90)``.

    Folding is the key trick: a rectilinear plan's walls are at 0 and 90
    degrees, so modulo 90 they pile into a single peak whose offset from zero is
    exactly the skew. Weighting by length stops a hundred short hatch strokes
    from outvoting four long external walls.
    """
    h, w = ink.shape[:2]
    min_len = max(20, int(cfg.deskew_min_line_len_frac * min(h, w)))
    lines = cv2.HoughLinesP(
        ink, 1, np.pi / 720, threshold=80, minLineLength=min_len, maxLineGap=6
    )
    if lines is None or len(lines) == 0:
        return 0.0, 0.0, "No long lines found; skipped deskew"

    bins = np.zeros(900, dtype=np.float64)  # 0.1 degree resolution over [0, 90)
    total_len = 0.0
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 90.0
        bins[int(ang * 10) % 900] += length
        total_len += length

    if total_len <= 0:
        return 0.0, 0.0, "No usable line lengths; skipped deskew"

    # Circular smoothing over the folded histogram, then take the peak.
    kernel = np.ones(21) / 21.0
    smooth = np.convolve(np.concatenate([bins[-20:], bins, bins[:20]]), kernel, mode="same")[20:-20]
    peak = int(np.argmax(smooth))
    angle = peak / 10.0
    if angle > 45.0:
        angle -= 90.0

    window = 30  # +/- 3 degrees around the peak counts as "on axis"
    idx = np.arange(900)
    dist = np.minimum(np.abs(idx - peak), 900 - np.abs(idx - peak))
    orthogonality = float(bins[dist <= window].sum() / total_len)

    if abs(angle) > cfg.deskew_max_angle_deg:
        return (
            0.0,
            orthogonality,
            f"Dominant axis is {angle:+.2f} degrees, beyond the {cfg.deskew_max_angle_deg} degree "
            "deskew limit - treating the drawing as intentionally rotated and leaving it alone",
        )

    # Sign: ``atan2(dy, dx)`` in image coordinates measures angles clockwise
    # (y grows downwards), while ``cv2.getRotationMatrix2D`` takes a
    # counter-clockwise angle. The two conventions cancel, so the correction is
    # ``+angle``, not ``-angle``. Getting this backwards *doubles* the skew
    # instead of removing it, and it is close to invisible: the drawing still
    # looks like a drawing, the wall detector still finds walls, and the only
    # symptom is that everything downstream quietly degrades. It is caught now by
    # the residual check in `preprocess` and by the rotated variants in the
    # eval dataset.
    return angle, orthogonality, f"Dominant axis at {angle:+.2f} degrees ({orthogonality:.0%} orthogonal)"


def _rotate(
    img: np.ndarray, angle_deg: float, border: int, interpolation: int = cv2.INTER_NEAREST
) -> np.ndarray:
    """Rotate about the centre, expanding the canvas so nothing is clipped."""
    h, w = img.shape[:2]
    centre = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(centre, angle_deg, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2.0 - centre[0]
    matrix[1, 2] += new_h / 2.0 - centre[1]
    return cv2.warpAffine(
        img, matrix, (new_w, new_h), flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )


def _remove_speckle(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop connected components too small to be any real drawing feature."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if count <= 1:
        return mask
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[labels] * 255).astype(np.uint8)
