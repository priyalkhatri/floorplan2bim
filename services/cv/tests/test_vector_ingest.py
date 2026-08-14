"""Stage 1v - reading a CAD PDF as geometry.

The colours of ``Hard.pdf`` live here and nowhere else in the repository. That
is the point of the file: ``s01v_vector`` derives every layer role from a
measurable property - a wall layer is the one whose parallel faces pair into a
short schedule of thicknesses, glazing is drawn as parallel runs inside those
pairs' gaps, a door is an arc hinged on one - and these tests assert that the
derivation arrives at the colours a person reading the sheet would assign.

If a future change makes the derivation cleverer, these tests should still pass.
If a future change makes it hardcode ``(255, 0, 0) -> wall``, they will also
still pass, and that is the one failure mode they cannot catch - so it is called
out here instead: the test in ``test_colours_are_not_referenced_in_the_module``
is what guards it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import ScaleMethod
from plan2ifc.pipeline import s01_ingest, s01v_vector

REAL = Path(__file__).resolve().parents[1] / "datasets" / "real"
HARD = REAL / "Hard.pdf"

#: What a person reading AR-A102 would say each colour is for. The derivation
#: never sees this table; it has to arrive here on its own.
EXPECTED_ROLES = {
    (255, 0, 0): s01v_vector.ROLE_WALL,
    (0, 221, 221): s01v_vector.ROLE_GLAZING,
    (184, 138, 0): s01v_vector.ROLE_DOOR,
    (220, 220, 220): s01v_vector.ROLE_HATCH,
    (255, 0, 255): s01v_vector.ROLE_STAIR,
}

#: The sheet's stated overall dimensions, in millimetres. Two orthogonal chains,
#: which is what makes the scale self-checking.
STATED_MM = (28750.0, 14361.0)

pytestmark = pytest.mark.skipif(not HARD.exists(), reason="Hard.pdf not in datasets/real")


@pytest.fixture(scope="module")
def cfg() -> PipelineSettings:
    return PipelineSettings()


@pytest.fixture(scope="module")
def page(cfg: PipelineSettings):
    ingested = s01_ingest.ingest(HARD, cfg)
    plate = ingested.plates[0]
    assert plate.vector is not None, "Hard.pdf is a CAD plot and must be read as one"
    return plate.vector


@pytest.fixture(scope="module")
def result(page, cfg: PipelineSettings):
    built = s01v_vector.build_sketch(page, cfg)
    assert built is not None
    return built


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def test_page_reads_as_paths_not_pixels(page):
    assert page.object_count > 20_000
    assert len(page.layers) >= 5
    # No text layer at all: the lettering is drawn as filled glyph outlines, which
    # is why OCR is still needed on this file and why the tag glyphs are legible
    # only when the raster is rendered large.
    assert sum(len(layer.segments) for layer in page.layers.values()) > 200_000


def test_wall_layer_is_perfectly_orthogonal(page, result):
    wall = page.layer_with_role(s01v_vector.ROLE_WALL)
    assert wall is not None
    assert wall.axis_fraction == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# The derivation reaches the right layers
# --------------------------------------------------------------------------- #


def test_layer_roles_are_derived_correctly(page, result):
    actual = {
        colour: layer.role
        for colour, layer in page.layers.items()
        if layer.role != s01v_vector.ROLE_ANNOTATION
    }
    assert actual == EXPECTED_ROLES


def test_each_role_is_claimed_by_at_most_one_layer(page, result):
    roles = [
        layer.role
        for layer in page.layers.values()
        if layer.role != s01v_vector.ROLE_ANNOTATION
    ]
    assert len(roles) == len(set(roles))


def test_colours_are_not_referenced_in_the_module():
    """The derivation must not know this sheet's palette.

    Cheap and worth having: the whole argument for deriving roles rather than
    mapping them is that the next office's CAD standard will differ, and the
    quickest way to lose that property is to "fix" a misclassification with an
    RGB triple. Any literal colour in the module is that mistake.
    """
    source = (
        Path(s01v_vector.__file__).read_text(encoding="utf-8")
    )
    # Strip docstrings and comments before looking - the module discusses these
    # colours at length, and it should.
    code = re.sub(r'"""(?:.|\n)*?"""', "", source)
    code = re.sub(r"#.*", "", code)
    for colour in EXPECTED_ROLES:
        r, g, b = colour
        pattern = rf"\(\s*{r}\s*,\s*{g}\s*,\s*{b}\s*\)"
        assert not re.search(pattern, code), f"RGB{colour} is hardcoded in s01v_vector"


# --------------------------------------------------------------------------- #
# The wall schedule
# --------------------------------------------------------------------------- #


def test_two_wall_thickness_classes(page, result):
    """AR-A102 is built from exactly two modules and draws nothing between them."""
    assert len(result.thickness_classes_px) == 2
    thin, thick = sorted(result.thickness_classes_px)
    # Asserted as a *ratio*, because it is true before any scale is known and it
    # is the same statement the scale prior is built on.
    assert thick / thin == pytest.approx(155.0 / 110.0, rel=0.01)


def test_thickness_classes_do_not_fragment(result):
    """One class per module, not one per drafting jitter.

    A regression guard with a specific failure behind it: binning the separations
    at a fixed tolerance split the 155 mm class into 8.70, 8.75 and 8.80 pt, and a
    fragmented class breaks every wall chain keyed on it - which breaks the
    openings, which floods the rooms together.
    """
    assert all(w.thickness_px in result.thickness_classes_px for w in result.walls)


def test_scale_from_wall_module_is_offered_as_a_prior(result):
    candidates = [
        c for c in result.scale_candidates if c.method is ScaleMethod.WALL_MODULE_PRIOR
    ]
    assert len(candidates) == 1
    # A prior, and ranked as one - it must never outrank a reading of the
    # drawing's own dimensions.
    assert candidates[0].confidence < 0.85


# --------------------------------------------------------------------------- #
# The scale is self-checking
# --------------------------------------------------------------------------- #


def test_two_orthogonal_spans_agree(page, result):
    """The sheet's own cross-check, and the reason to trust the geometry at all.

    The wall layer's extent measured against each stated overall dimension gives
    two independent readings of mm-per-point. They agree to 0.01% on this file.
    A pipeline that cannot reproduce that has read the wrong layer.
    """
    span = s01v_vector.overall_span_px(page)
    assert span is not None
    across = STATED_MM[0] / (span[0] / page.px_per_pt)
    down = STATED_MM[1] / (span[1] / page.px_per_pt)
    assert across == pytest.approx(down, rel=0.005)
    assert across == pytest.approx(17.699, rel=0.001)


# --------------------------------------------------------------------------- #
# Openings
# --------------------------------------------------------------------------- #


def test_no_opening_is_a_wall_thickness_wide(result, page):
    """A junction is not a doorway.

    Where one wall crosses another, the crossed wall's face lines stop, leaving a
    break exactly one crossing-wall thick. Read naively that is a doorway, and on
    this sheet it was 29 of them - at 100 and 150 mm, which are not door sizes,
    they are the two wall modules. That coincidence is the assertion.
    """
    classes = result.thickness_classes_px
    for opening in result.openings:
        for thickness in classes:
            assert abs(opening.width_px - thickness) > 0.25 * thickness, (
                f"an opening {opening.width_px:.1f}px wide is one wall module "
                "wide - it is a junction, not a hole"
            )


def test_openings_are_typed_from_symbols(result):
    kinds = {o.kind for o in result.openings}
    assert "window" in kinds and "door" in kinds
    # Every window came from a glazing symbol rather than from a guess.
    for opening in result.openings:
        if opening.kind in ("window", "door"):
            assert opening.evidence.get("vector_symbol") == 1.0


def test_every_opening_has_a_host_wall(result):
    for opening in result.openings:
        assert 0 <= opening.wall_index < len(result.walls)


# --------------------------------------------------------------------------- #
# The raster path must not notice any of this
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["simple.pdf", "medium.pdf"])
def test_raster_pdfs_are_not_read_as_vectors(name, cfg):
    """Both other real plans are rasters inside a PDF wrapper.

    The guard that matters most in this file. A false positive here would send a
    scan down a path built for exact coordinates, and the failure would be
    silent: a page with no wall schedule declines, but a page with *a few*
    stray paths could pair two of them and assert a two-wall building.
    """
    source = REAL / name
    if not source.exists():
        pytest.skip(f"{name} not in datasets/real")
    ingested = s01_ingest.ingest(source, cfg)
    assert all(plate.vector is None for plate in ingested.plates)


def test_vector_ingest_can_be_switched_off(cfg):
    off = PipelineSettings(vector_ingest=False)
    ingested = s01_ingest.ingest(HARD, off)
    assert all(plate.vector is None for plate in ingested.plates)


def test_declining_returns_none_rather_than_raising(page, cfg):
    """A page whose paths are not a floor plan falls back, it does not fail."""
    empty = s01v_vector.VectorPage(
        layers={},
        width_px=page.width_px,
        height_px=page.height_px,
        px_per_pt=page.px_per_pt,
        page_width_pt=page.page_width_pt,
        page_height_pt=page.page_height_pt,
        object_count=0,
    )
    assert s01v_vector.build_sketch(empty, cfg) is None


# --------------------------------------------------------------------------- #
# The geometry and the rendering share one frame
# --------------------------------------------------------------------------- #


def test_paths_land_on_the_walls_in_the_rendering(page, cfg):
    """The single check that the two halves of this stage agree.

    Geometry comes from the paths and every word comes from OCR of the raster, so
    a translation between the two frames is invisible to everything that measures
    only one of them - the walls stay the right length and the right thickness -
    and fatal to everything that has to bring them together. ``Hard.pdf``'s crop
    box sits at (77.0, 89.8) of its media box, and reading the paths in media
    space put the building 159 px right and 186 px up of its own rendering: 1.4 m
    at this sheet's scale, so every room name landed in the room up and to the
    left of the one it labels.
    """
    import numpy as np

    ingested = s01_ingest.ingest(HARD, cfg)
    plate = ingested.plates[0]
    s01v_vector.classify_layers(plate.vector, cfg)

    # The rendered page carries the wall layer's own colour; find its extent
    # without naming it, by taking the colour the derivation chose for walls.
    wall = plate.vector.layer_with_role(s01v_vector.ROLE_WALL)
    pixels = plate.image_bgr.reshape(-1, 3)
    target = np.array(wall.colour, dtype=int)
    # The renderer's channel order is not asserted here - either orientation of
    # an RGB triple is accepted, because what is under test is *position*.
    hit = (np.abs(pixels.astype(int) - target).sum(axis=1) < 60) | (
        np.abs(pixels.astype(int) - target[::-1]).sum(axis=1) < 60
    )
    ys, xs = np.nonzero(hit.reshape(plate.image_bgr.shape[:2]))
    assert xs.size > 1000, "the wall layer's colour is not in the rendering"

    x0, y0, x1, y1 = wall.bbox()
    # One pixel of tolerance: the raster measures the outside of a stroked line
    # and the paths measure its centre.
    assert x0 == pytest.approx(float(xs.min()), abs=2.0)
    assert x1 == pytest.approx(float(xs.max()), abs=2.0)
    assert y0 == pytest.approx(float(ys.min()), abs=2.0)
    assert y1 == pytest.approx(float(ys.max()), abs=2.0)


# --------------------------------------------------------------------------- #
# What a break in a wall turns out to be
# --------------------------------------------------------------------------- #


def test_a_wall_stopping_at_a_corridor_is_not_a_doorway(result, page):
    """Twelve walls stop either side of the 1500 mm central passage.

    Read as openings they put a wall straight across the corridor, which cut it
    into seven "rooms". They are 11.7 times their wall's thickness and the
    sheet's widest real opening - an 1800 mm double door - is 11.6, so no width
    ratio separates them. What does is that a hole in a wall is closed across at
    its ends by a drawn reveal and an absence of wall is not.
    """
    span = s01v_vector.overall_span_px(page)
    mm_per_px = STATED_MM[0] / span[0]
    passage = [
        o
        for o in result.openings
        if 1750 <= o.width_px * mm_per_px <= 1870
    ]
    # The 1780 mm archway onto the north lobby is real and is closed across at
    # both ends; the twelve 1810 mm passage crossings are not openings at all.
    assert len(passage) <= 1


def test_opening_widths_are_the_drawing_s_own_numbers(result, page):
    """Every opening lands on the schedule AR-A102 states.

    The drawing's openings are 600 (ventilator), 750 / 900 / 1000 / 1800 (doors)
    and 900 / 1200 / 1500 (windows), and nothing else. Measured between the runs
    of masonry either side, doors came back 110 mm wide - one wall module - too
    wide wherever a junction followed the reveal; measured between the reveals
    themselves they are exact.
    """
    span = s01v_vector.overall_span_px(page)
    mm_per_px = STATED_MM[0] / span[0]
    schedule = (600, 750, 900, 1000, 1200, 1500, 1780, 1800)
    for opening in result.openings:
        width = opening.width_px * mm_per_px
        assert any(abs(width - listed) <= 30 for listed in schedule), (
            f"an opening {width:.0f} mm wide is on no line of this sheet's schedule"
        )


def test_a_pier_between_two_ventilators_survives(result, page):
    """The shafts carry two 600 mm ventilators with 220 mm of masonry between.

    That nib is shorter than the wall is thick, so the end-cap guard threw it
    away and the two ventilators merged into one 1530 mm hole - eight times on
    this sheet. Once the wall schedule is known, a separation that *is* one of
    the building's modules is what verifies a pair; length is not.
    """
    span = s01v_vector.overall_span_px(page)
    mm_per_px = STATED_MM[0] / span[0]
    ventilators = [
        o for o in result.openings if abs(o.width_px * mm_per_px - 600) <= 30
    ]
    assert len(ventilators) == 18, "AR-A102 draws eighteen 600 mm ventilators"


def test_the_staircase_is_found_from_its_treads(result, page):
    """Eleven treads at a 300 mm going, one flight solid and one dashed.

    Both flights are drawn at the same eleven positions, so each tread carries a
    dozen segments; walking them in order of position stepped sideways at a pitch
    of zero and the longest field found was two.
    """
    assert len(result.stairs) == 1
    flight = result.stairs[0]
    assert flight.tread_count == 11
    span = s01v_vector.overall_span_px(page)
    mm_per_px = STATED_MM[0] / span[0]
    assert flight.going_px * mm_per_px == pytest.approx(300.0, abs=10.0)
