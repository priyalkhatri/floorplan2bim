"""Tunable constants for the pipeline.

Every magic number in the codebase lives here with a justification. Two reasons:

1. The brief demands determinism - the same input must give the same building.
   A single frozen settings object, hashed into the job record, makes a run
   reproducible and makes "which knob changed the score?" answerable.
2. The eval harness sweeps these. If they were scattered as literals inside the
   CV code there would be nothing to sweep.

Anything read from the environment is read once, at import, into
:data:`settings`.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineSettings(BaseSettings):
    """Geometry and vision tuning. Frozen per run and hashed into the job."""

    model_config = SettingsConfigDict(env_prefix="P2I_", frozen=True, extra="ignore")

    # -- stage 1: ingest --------------------------------------------------- #
    max_image_dim_px: int = Field(
        default=2400,
        description="Long edge is downscaled to this. Above ~2400 px the wall "
        "morphology costs more than it gains; below ~1200 px thin partition "
        "walls start merging with dimension lines.",
    )
    pdf_render_dpi: int = Field(
        default=200,
        description="200 DPI keeps a 900 mm door ~7 px wide on an A3 1:100 plan, "
        "which is the smallest feature the opening detector needs.",
    )
    max_plates: int = Field(
        default=12,
        description="Most pages read from one plan set. Each is a full run of "
        "stages 1-6, so this is a cost ceiling as much as a semantic one - and a "
        "residential building taller than twelve floors is not what these plan "
        "sets describe. Pages past this are ignored and said to be ignored.",
    )
    plate_ink_floor_fraction: float = Field(
        default=0.35,
        description="A page is a plan sheet if its ink density is at least this "
        "fraction of the inkiest page's. Relative rather than absolute because "
        "ink density is a property of the drawing's scale and pen weight, not a "
        "constant across plan sets. Set low enough that a sparse terrace plan - "
        "an outline, a parapet and a stair head - is not mistaken for a cover "
        "sheet, and high enough that a page of notes or a title sheet is.",
    )
    plate_ink_rescue_fraction: float = Field(
        default=0.10,
        description="Pages between this fraction and plate_ink_floor_fraction of "
        "the inkiest page's ink are kept *provisionally*: they become storeys "
        "only if their own title block says they are floor plans. The band "
        "exists because ink density alone cannot separate a sparse terrace plan "
        "- an outline, a parapet and a stair head - from a page of notes, and "
        "one threshold has to be wrong about one of them. Being wrong about the "
        "terrace loses a storey silently, which is the more expensive error, so "
        "the drawing's own words break the tie instead.",
    )
    plate_scale_disagreement_pct: float = Field(
        default=3.0,
        description="Storeys of one building are drawn at one scale, so two "
        "plates disagreeing by more than this are not a tie to be broken - one "
        "of them has an OCR read that is wrong, and that goes in the report. "
        "3% is about the width of the dimension-string estimator's own spread "
        "on a clean sheet, so anything beyond it is a different reading rather "
        "than the same reading measured twice.",
    )
    plate_align_tolerance_mm: float = Field(
        default=120.0,
        description="How far apart two storeys' external wall lines may sit and "
        "still be called the same line during alignment. About half a brick "
        "wall's thickness plus drawing tolerance: close enough that a genuinely "
        "continuous envelope votes as one line, wide enough to absorb the "
        "deskew residual and the pen width difference between two sheets.",
    )

    # -- stage 1v: vector PDF ingestion ------------------------------------ #
    #
    # These only bite on a PDF whose pages are CAD paths rather than a scan. On
    # a raster input the whole group is unreachable, which is deliberate: the
    # vector path must not be able to change a raster result.
    vector_ingest: bool = Field(
        default=True,
        description="Read a CAD PDF's path geometry instead of rasterising it. "
        "Off is a supported answer - it makes a vector file take the raster "
        "path, which is the comparison to run when a vector result looks wrong.",
    )
    vector_min_path_objects: int = Field(
        default=200,
        description="Below this a page's paths are a logo or a scanned page's "
        "border, not a drawing. A CAD plot of one floor runs to tens of "
        "thousands - Hard.pdf is 24,542 - so the threshold has three orders of "
        "magnitude of clearance and never has to be tuned.",
    )
    vector_min_layer_segments: int = Field(
        default=24,
        description="A layer with fewer segments than this is not a discipline, "
        "it is a symbol drawn in its own colour. Too few to measure a wall "
        "schedule from and too few for a wrong answer to matter.",
    )
    vector_max_image_dim_px: int = Field(
        default=4000,
        description="Long edge for the plate raster when the geometry came from "
        "vectors. Larger than max_image_dim_px because that cap exists to bound "
        "the cost of wall morphology, and on this path no morphology runs. What "
        "the raster is still for is OCR, and a 28.75 m plan at 2400 px puts room "
        "lettering at 8 px - below what Tesseract reads. Nothing measures this "
        "raster: every dimension comes from the paths.",
    )
    vector_face_tolerance_px: float = Field(
        default=0.05,
        description="How far apart two coordinates may be and still be the same "
        "face, in PDF points. CAD output is exact - every wall face in Hard.pdf "
        "lands within 1e-4 pt of its neighbours - so this is float noise, not "
        "drawing slop, and it is 500x tighter than the 110 mm module it has to "
        "keep distinct from the 155.",
    )
    vector_face_join_px: float = Field(
        default=0.6,
        description="Collinear faces closer than this along their own axis are "
        "one face, in PDF points. A CAD writer splits a face at every junction "
        "and leaves a hairline; this closes it. It must stay far below an "
        "opening - 0.6 pt is ~10 mm at 1:50 - because a break this closes is a "
        "break the opening logic never gets to see.",
    )
    vector_min_wall_thickness_pt: float = Field(
        default=2.0,
        description="Thinnest face separation that may be a wall, in points. At "
        "1:50 that is 35 mm; at 1:100, 70 mm. Deliberately a paper dimension "
        "rather than a real one, because at this stage there is no scale yet - "
        "the real-world sanity check on thickness happens in stage 7, where it "
        "already exists.",
    )
    vector_max_wall_thickness_pt: float = Field(
        default=40.0,
        description="Widest face separation that may be a wall, in points. Wide "
        "enough for a 700 mm retaining wall at 1:50, narrow enough that the two "
        "sides of a corridor never pair with each other.",
    )
    vector_min_overlap_ratio: float = Field(
        default=1.6,
        description="Two faces are a wall only if they run alongside each other "
        "for at least this many times their separation. The guard is aimed at "
        "one thing: a wall's end cap is a segment exactly one thickness long, "
        "parallel to the faces of whatever it butts into and a plausible "
        "thickness away from them. Measured on Hard.pdf, removing this guard "
        "invents 84 walls, every one of them exactly one thickness long. A ratio "
        "rather than a length so it needs no scale to apply.",
    )
    vector_min_overlap_ratio_in_class: float = Field(
        default=0.5,
        description="The same test, applied again once the wall schedule is "
        "known, when the separation *is* one of the drawing's own modules. Much "
        "weaker on purpose: at that point the class is what verifies the pair, "
        "and length is only keeping the discovery of the classes clean. It has "
        "to be weaker, because real masonry is routinely shorter than it is "
        "thick - a pier between two ventilators, a nib beside a window. Measured "
        "on Hard.pdf, every in-class pair the strict guard rejects is real.",
    )
    vector_min_class_share: float = Field(
        default=0.02,
        description="A face separation is a wall *type* only if separations near "
        "it account for at least this share of paired wall length. A building is "
        "drawn from a schedule of two or three modules, so the real classes are "
        "enormous peaks - 61% and 38% on Hard.pdf - and everything else is under "
        "0.4%. The threshold sits in that gap with a factor of five either way.",
    )
    vector_max_schedule_ratio: float = Field(
        default=3.0,
        description="How many times its own thinnest wall a drawing's thickest "
        "may be before the thick one is not believed. A real schedule is narrow "
        "- 110/155, 115/230, 100/200 - so anything several times the module is "
        "not the building's heaviest wall, it is two faces of different walls "
        "facing each other across a small room. On Hard.pdf that is eight bodies "
        "at 5.5x the module carrying 3.6% of paired length: enough to clear any "
        "share threshold. Scale-free, which is why it can run this early.",
    )
    vector_min_door_symbols: int = Field(
        default=3,
        description="Gap-anchored arc clusters a layer needs before it is called "
        "the door layer. A door is not measured by what fraction of its ink is "
        "near a wall - a swing arc sweeps a quarter circle into the room, so most "
        "of it is deliberately far away - but by how many separate symbols hinge "
        "on an opening. Three is enough that lettering cannot reach it and low "
        "enough for a small plan.",
    )
    vector_max_opening_thickness_ratio: float = Field(
        default=14.0,
        description="A break between two collinear walls is an opening if it is "
        "at most this many times the wall's thickness, and a gap in the plan "
        "otherwise. Hard.pdf's north wall is broken by a 3200 mm recess at 20.6x "
        "its thickness, which is not a hole in a wall; its widest real opening - "
        "an 1800 mm double door - is 11.6x. The cut sits between them with a "
        "factor of nearly two in hand, and it is a ratio so it applies before "
        "the scale is known. A break with a window or door symbol drawn in it is "
        "an opening at any width, because then the drawing has said so.",
    )
    scale_corroboration_pct: float = Field(
        default=0.5,
        description="How closely two other scale estimators must agree with each "
        "other, and how far the leading one must sit from them, before the "
        "corroborated reading is taken instead. Tight, because the point is that "
        "estimators reading different things landing on the same number is not a "
        "coincidence: on Hard.pdf the overall dimension chain and the wall "
        "schedule's module agree to 0.006% while the printed room dimensions sit "
        "1.4% away, half a wall thickness on a 3 m room.",
    )
    consensus_cell_agreement: float = Field(
        default=0.5,
        description="How much of its walls a cell of the repeated lattice must "
        "share with the other cells before it is allowed to vote as a copy of "
        "the unit, as an intersection-over-union of where the walls run. A grid "
        "found from a repeated room word says where the word repeats, not that "
        "the thing under it is the same thing: Hard.pdf prints VERANDAH eight "
        "times in a clean 2x4 grid and two of those verandahs belong to an "
        "Activity Area, not to a flat. Compared after mirroring, because a "
        "handed pair is still a copy. Left at half rather than higher because a "
        "cell whose flood fill leaked is still the unit and must still vote.",
    )
    vector_min_reveals: int = Field(
        default=8,
        description="Breaks closed across by a drawn reveal before the sheet is "
        "held to draw them. Above it, a break without a reveal is an absence of "
        "wall - a passage crossing, a recess in the outline - rather than a hole "
        "in one; below it the drawing is simply not saying, and the width ratio "
        "decides as before. Hard.pdf draws 60. The floor is well clear of what a "
        "coincidence could reach, because a reveal has to match the wall's "
        "thickness *and* straddle its centreline to count at all.",
    )
    vector_symbol_span_fraction: float = Field(
        default=0.6,
        description="How much of a break a window or door symbol must cover "
        "before it is taken as saying the break is an opening. A glazing symbol "
        "is drawn across the whole reveal and a swing arc is struck at the door's "
        "own width, so a real one spans its opening; merely being *near* one does "
        "not, and on Hard.pdf the north lobby's 1500 mm window sits 110 mm from an "
        "unrelated wall line and claimed a break in it as an 11,320 mm window.",
    )
    vector_wall_axis_fraction: float = Field(
        default=0.9,
        description="A layer is a candidate wall layer only if this fraction of "
        "its drawn length is exactly on an axis. Walls in a rectilinear plan are "
        "1.00; the layer carrying dimension chains is lower because of its "
        "arrowheads, and a door layer is ~0.1.",
    )
    vector_door_axis_fraction: float = Field(
        default=0.6,
        description="A layer is a door layer only if *at most* this fraction of "
        "its length is on-axis. Inverted on purpose: the swing arc is the one "
        "piece of a floor plan that is deliberately not orthogonal, which makes "
        "off-axis length the signature of a door rather than a defect.",
    )
    vector_symbol_gap_fraction: float = Field(
        default=0.5,
        description="Fraction of a layer's segments that must sit inside a wall "
        "gap before the layer is read as an opening symbol. Glazing is drawn "
        "nowhere else; annotation is drawn everywhere.",
    )
    vector_hatch_inside_fraction: float = Field(
        default=0.6,
        description="Fraction of a layer's segments that must lie between a pair "
        "of wall faces before it is read as poche. Nothing but hatch lives "
        "there, which makes this the least ambiguous role of the set - and a "
        "useful independent confirmation that the wall layer was chosen right.",
    )
    vector_symbol_slack_pt: float = Field(
        default=3.0,
        description="How far outside a wall gap a symbol may sit and still be "
        "claimed by it, in points. A swing arc is struck from the outer wall "
        "face rather than the leaf pivot, so it overhangs the reveal by about "
        "one wall thickness by construction.",
    )
    vector_min_treads: int = Field(
        default=6,
        description="Parallel equally spaced lines needed before a layer is "
        "called a stair. Matches the raster detector's reasoning: the "
        "discriminator is the repetition, and nothing else on a residential "
        "sheet repeats six times at a constant pitch.",
    )
    vector_wall_module_tolerance: float = Field(
        default=0.04,
        description="How far the ratio of a drawing's two wall thicknesses may "
        "sit from a standard module's before no scale is claimed from it. Tight "
        "because the whole value of the test is that a *pair* of values in "
        "proportion is a much narrower coincidence than one value near a prior.",
    )
    vector_wall_module_confidence: float = Field(
        default=0.45,
        description="Confidence for a scale derived from the wall schedule. "
        "Above the door-width prior, which assumes a single number, and below "
        "any OCR'd dimension, because a matching ratio still cannot tell 110/155 "
        "from a scaled copy of it.",
    )

    # -- stage 2: preprocess / calibrate ----------------------------------- #
    deskew_max_angle_deg: float = Field(
        default=15.0,
        description="Beyond this we assume the drawing is genuinely rotated (a "
        "plan drawn at 30 degrees) rather than a crooked phone photo, and leave it alone.",
    )
    deskew_min_line_len_frac: float = 0.15
    adaptive_block_px: int = Field(
        default=51,
        description="Adaptive-threshold window. Must be odd and comfortably "
        "larger than the thickest wall so poche interiors do not invert.",
    )
    adaptive_c: int = 10

    # -- stage 3: wall detection ------------------------------------------- #
    wall_thickness_min_px: int = Field(
        default=3,
        description="Anything thinner than this is a dimension line, hatch, "
        "furniture outline or text stroke. This single threshold is what removes "
        "the phantom-wall class of error the brief warns about.",
    )
    wall_thickness_max_px: int = 60
    hatch_close_px: int = Field(
        default=2,
        description="Morphological closing radius used to solidify hatched "
        "(non-poche) walls before thickness measurement. Kept deliberately small: "
        "a window symbol is 2-3 thin lines drawn across the reveal at roughly "
        "half the wall thickness apart, and a larger closing welds them into a "
        "solid block - which fills the opening and loses the window entirely.",
    )
    wall_min_area_px: int = 120
    min_wall_component_diagonal_fraction: float = Field(
        default=0.025,
        description="A connected component whose bounding diagonal is smaller "
        "than this fraction of the page diagonal cannot be a wall run at any "
        "scale. Removes dimension arrowheads, dashed-outline dashes and boxed "
        "opening tags, which are thick enough to pass the stroke-width filter.",
    )
    poche_thick_fraction_threshold: float = Field(
        default=0.12,
        description="Fraction of stroke length that must be at least twice the "
        "pen width before the drawing counts as filled-poche. Below this it is "
        "treated as a line drawing and a different detector runs.",
    )
    line_mode_min_run_fraction: float = Field(
        default=0.035,
        description="In line mode, the shortest axis-aligned run kept as a wall, "
        "as a fraction of the page diagonal. About 1 m at typical residential "
        "scale - long enough to reject furniture and stair treads, short enough "
        "to keep a W.C. partition. Measured *after* the drawing's own doorways "
        "are bridged - see line_mode_doorway_bridge_fraction.",
    )
    line_mode_doorway_bridge_fraction: float = Field(
        default=0.028,
        description="In line mode, the widest gap along a wall's own axis that is "
        "treated as the wall's doorway rather than as the wall's end, as a "
        "fraction of the page diagonal. About 1.15 m at typical residential "
        "scale: wider than the widest single-leaf door or kitchen archway these "
        "plans carry, narrower than the corridor a wall would have to jump to "
        "join a wall it is not part of. Without it the run-length test measures "
        "the pieces a wall is cut into by its own openings, not the wall.",
    )
    assumed_external_thickness_mm: float = Field(
        default=228.6,
        description="Wall thickness assumed for external walls on line drawings, "
        "where nothing in the image measures it. One brick = 9 inches, which is "
        "what these plans are dimensioned to; 228.6 rather than a round 230 so "
        "that traced overall dimensions close against the printed feet-inches "
        "chain instead of drifting a millimetre per wall.",
    )
    assumed_internal_thickness_mm: float = Field(
        default=152.4,
        description="Internal partitions on line drawings: 6 inches. Indian "
        "residential practice is 9\" external / 6\" internal - a 4.5\" half-brick "
        "partition is a cupboard back, not a room divider - and using 115 mm "
        "here shrank every internal room by ~40 mm per shared wall.",
    )
    max_free_end_extend_fraction: float = Field(
        default=0.045,
        description="How far a dangling wall end may be extended to meet another "
        "wall, as a fraction of the page diagonal. About 1.5 m at residential "
        "scale - long enough to close a missed window, short enough that a "
        "genuinely free end (a balcony parapet) is not dragged across a room.",
    )
    wall_seed_percentile: float = Field(
        default=0.55,
        description="Fraction of the modal wall half-thickness used as the seed "
        "threshold for morphological reconstruction. Lower = more permissive.",
    )

    # -- stage 4: vectorise / topology ------------------------------------- #
    rdp_epsilon_px: float = Field(
        default=2.5,
        description="Douglas-Peucker tolerance on the skeleton polyline.",
    )
    axis_snap_tolerance_deg: float = Field(
        default=8.0,
        description="Segments within this of an axis are snapped to it. Indian "
        "residential plans are overwhelmingly orthogonal; 8 degrees absorbs "
        "skeletonisation jitter without flattening a genuine 45 degree wall.",
    )
    coord_cluster_tolerance_px: float = Field(
        default=6.0,
        description="X/Y coordinates within this distance collapse to one value. "
        "This is the step that makes collinear walls actually collinear.",
    )
    junction_weld_radius_px: float = Field(
        default=14.0,
        description="Endpoints within this radius are welded to a single node, "
        "and near-miss T-junctions are extended onto their host. Guarantees the "
        "'no 3 cm gaps' requirement by construction.",
    )
    min_wall_length_px: float = Field(
        default=12.0,
        description="Below this a segment is a skeleton spur, not a wall.",
    )
    manhattan_length_fraction: float = Field(
        default=0.75,
        description="Fraction of total wall length that must lie on the two "
        "dominant axes before the drawing is treated as orthogonal. Only then "
        "is an off-axis stub safe to reject as a symbol - on a genuinely "
        "angled plan the same stub is a real wall.",
    )
    max_off_axis_symbol_fraction: float = Field(
        default=0.030,
        description="Longest off-axis segment removed as a drawing symbol, as a "
        "fraction of the page diagonal - about 1 m at residential scale. "
        "Measured on simple.pdf, every off-axis segment was a door leaf or "
        "swing arc between 128 and 577 mm, and no real wall in a dwelling is "
        "under a metre and diagonal. Longer diagonals are kept: a splayed bay "
        "or a corner cut is real and must survive.",
    )
    junction_closure_radius_px: float = Field(
        default=28.0,
        description="Final-pass 'this was meant to touch' radius, twice the "
        "weld radius. An endpoint this close to another wall is snapped exactly "
        "onto it, which is what makes the brief's no-3-cm-gaps requirement true "
        "by construction rather than by hope. Beyond this the end is treated as "
        "a deliberate free end (a parapet, an unfinished plan edge).",
    )
    spur_prune_ratio: float = Field(
        default=0.8,
        description="A degree-1 branch shorter than ratio * its own thickness * 3 is pruned.",
    )

    # -- stage 5: openings -------------------------------------------------- #
    door_width_range_mm: tuple[float, float] = (600.0, 1300.0)
    window_width_range_mm: tuple[float, float] = (450.0, 3000.0)
    opening_min_width_mm: float = 350.0
    opening_max_width_mm: float = 3600.0
    door_arc_search_radius_mm: float = Field(
        default=1400.0,
        description="How far from a gap we look for a door swing arc.",
    )
    default_door_height_mm: float = Field(
        default=2133.6,
        description="Door head height. The plans' modelling notes put the "
        "lintel at 7'-0\", which is 2133.6 mm; this was a round 2100 before, "
        "which is a European convention rather than anything these drawings "
        "say. Doors, cased openings and the wall header above them all key off "
        "it.",
    )
    default_window_height_mm: float = 1200.0
    default_window_sill_mm: float = Field(
        default=914.4,
        description="Window sill height. The plans' own modelling notes give "
        "3'-0\", which is 914.4 mm; this was a round 900 before, which is the "
        "same number badly rounded. Taken from the drawing rather than from "
        "convention, so it is stated in the units the drawing states it in.",
    )
    narrow_door_width_mm: float = Field(
        default=762.0,
        description="Width used for an opening tagged D1 or D2. The drawings' "
        "own schedules make both a 2'-6\" leaf - the narrow toilet and store "
        "door - against the 3'-0\" D and the 3'-6\" MD. simple.pdf numbers it "
        "D2 and medium.pdf numbers it D1; they are the same door. Same "
        "treatment as MD: applied only when the measured gap is implausible, "
        "because a measurement beats a convention whenever we have one.",
    )
    main_door_width_mm: float = Field(
        default=1050.0,
        description="Width used for an opening tagged MD when the measured gap "
        "is implausible. An Indian main door is a 3'-6\" leaf, wider than the "
        "750-900 mm internal doors, which is why a width prior alone "
        "misclassifies it as a window.",
    )
    ventilator_height_mm: float = Field(
        default=450.0,
        description="A ventilator (tag V) is a fixed louvre light over a toilet "
        "or kitchen door. 1'-6\" is the standard leaf.",
    )
    ventilator_sill_mm: float = Field(
        default=1828.8,
        description="Ventilator sill. The plans' notes give 5'-0\" to 6'-0\"; "
        "this is the top of that range, 6'-0\". It was 1950 - chosen to clear a "
        "2100 mm door head rather than read off the drawing - and the drawing "
        "wins. 1828.8 + a 450 mm leaf puts the head at 2279, still clear of the "
        "door head, so the reason the old number existed is still satisfied. "
        "This is the number that makes a ventilator a ventilator rather than a "
        "small window.",
    )
    plinth_height_mm: float = Field(
        default=533.4,
        description="Height of the finished ground floor above ground level, "
        "used as the storey elevation. The plans give a 1'-6\" to 2'-0\" plinth; "
        "this is 1'-9\", the middle of that range. It changes no relative "
        "geometry - every element is placed relative to the storey - but it is "
        "the difference between a model that sits on the ground and one that "
        "sits in it, which matters the moment the file is federated with a site "
        "or a terrain mesh.",
    )
    chajja_projection_mm: float = Field(
        default=600.0,
        description="How far a chajja (sunshade) projects beyond the external "
        "wall face. 2'-0\" is the usual projection on these plans, and it is "
        "what the dashed rectangles outside the envelope measure.",
    )
    chajja_overhang_mm: float = Field(
        default=150.0,
        description="How far a chajja runs past each jamb of the opening it "
        "shades. 6\" either side - the slab is cast wider than the opening so "
        "rain does not run down the reveal.",
    )
    chajja_thickness_mm: float = Field(
        default=75.0,
        description="Slab thickness of a chajja. 3\" of RCC.",
    )
    opening_tag_search_radius_mm: float = Field(
        default=1500.0,
        description="How far from an opening centre a tag may sit and still be "
        "read as naming it. ABGS pairs each shape with its nearest symbol on "
        "the grounds that draughtsmen write the label next to the thing; 1.5 m "
        "is about one room's worth of leader line and is short enough that the "
        "next opening along claims its own tag instead.",
    )
    insert_openings_from_unmatched_tags: bool = Field(
        default=True,
        description="Place an opening where the drawing printed a tag but no "
        "gap was detected. The alternative is to report the miss and emit "
        "nothing, which loses a door the drawing plainly shows; the brief asks "
        "for a model that admits what it is unsure of, not one that omits it. "
        "Inserted openings carry a low confidence and a note saying they were "
        "not measured, so they arrive in the review list.",
    )
    inserted_opening_confidence: float = Field(
        default=0.4,
        description="Confidence for an opening placed from a tag alone. Below "
        "the 0.55 review threshold by construction: we know it is there, we do "
        "not know how wide it is or exactly where.",
    )
    inserted_opening_search_px: float = Field(
        default=200.0,
        description="How far from an unmatched tag to look for a wall to host "
        "the inserted opening. Generous because these tags are drawn in dashed "
        "leader boxes *outside* the building line - measured on simple.pdf the "
        "unmatched labels sit 17, 19, 86 and 174 px from their wall - and a "
        "90 px radius silently dropped the two furthest, which were a real "
        "window and a real cased opening.",
    )
    opening_tag_min_confidence: float = Field(
        default=30.0,
        description="OCR confidence floor for opening tags, deliberately below "
        "ocr_min_confidence. A one-character token in a small box is the "
        "hardest thing on the page - measured tags on simple.pdf come back at "
        "54 to 96 - and a rejected tag becomes an opening we must guess from "
        "pixels, which is the error this exists to remove. A wrong tag is "
        "caught by geometry (a gap must exist near it); a missing one is not.",
    )
    enable_outside_facing_window_rule: bool = Field(
        default=True,
        description="Raster-to-Vector's fallback for untagged openings: an "
        "opening with one side outside the footprint is a window, unless it is "
        "the main door. Liu et al. reach ~92% opening precision without ever "
        "classifying door against window from ink, because the symbols are "
        "genuinely indistinguishable. Applied only where no tag was matched.",
    )

    # -- stage 6: rooms ----------------------------------------------------- #
    min_room_area_m2: float = Field(
        default=1.0,
        description="Smaller closed regions are wall cavities, shafts or "
        "detection noise, not rooms. A W.C. in an Indian 2BHK is ~1.2 m2, so "
        "this is set just below that.",
    )
    max_room_area_m2: float = 120.0
    # -- stage 6b: staircases ----------------------------------------------- #
    stair_min_treads: int = Field(
        default=6,
        description="Parallel evenly-spaced lines needed before a band of them "
        "is read as a flight. A storey needs 14-18 risers, but a flight is "
        "routinely cut in half by a landing and its treads split across two "
        "wall runs, so half a flight has to be recognisable on its own.",
    )
    stair_tread_angle_deg: float = Field(
        default=12.0,
        description="How far a tread may lie off the axis of its flight.",
    )
    stair_min_going_px: float = Field(
        default=6.0,
        description="Closest two treads may be. Below this the lines are the two "
        "faces of one wall, not two treads.",
    )
    stair_max_going_px: float = Field(
        default=60.0,
        description="Furthest apart two treads may be and still be consecutive. "
        "A going is 250-300 mm, so at any working resolution this is generous; "
        "it exists to break a band at the point where the pattern stops.",
    )
    stair_going_spread: float = Field(
        default=0.22,
        description="How much the spacing between consecutive treads may vary, "
        "as a fraction of the going. **This is the test that finds a stair.** A "
        "flight's going is one number repeated a dozen times; the spacings "
        "between a building's walls vary by an order of magnitude, so nothing "
        "else on a residential sheet comes close to passing it.",
    )
    stair_min_tread_length_px: float = Field(
        default=20.0,
        description="A tread spans the flight, so it cannot be a short stub.",
    )
    stair_tread_length_tolerance: float = Field(
        default=0.45,
        description="How much a tread's length may differ from its flight's "
        "median. Loose, because the nosing at a landing is drawn short and the "
        "vectoriser clips whichever treads meet a stringer awkwardly.",
    )
    stair_room_margin_px: float = Field(
        default=8.0,
        description="How far outside a flight's outline a region's centroid may "
        "sit and still be counted as inside the stair well.",
    )
    dimension_room_rectangularity: float = Field(
        default=0.88,
        description="How square a room must be before its printed dimension is "
        "accepted against the loose axis-agreement tolerance. Below this the "
        "room is not refused - it must simply agree with itself much more "
        "tightly, because shape is no longer vouching for the match. A room with "
        "several doorway recesses scores well under this and still has an exact "
        "bounding box, which is what the estimator compares.",
    )
    min_room_boundary_thickness_ratio: float = Field(
        default=0.45,
        description="A candidate region must be bounded by ink at least this "
        "fraction of the drawing's typical wall thickness to count as a room. "
        "Rejects regions enclosed by annotation - a staircase drawn outside the "
        "plan, the box a dimension chain makes with its extension lines, a "
        "window schedule - which are genuine closed loops but not rooms.",
    )
    max_room_open_span_ratio: float = Field(
        default=0.80,
        description="A region whose widest unbroken opening exceeds this "
        "fraction of its own sqrt(area) is open passage, not a room. Area alone "
        "cannot make this call - simple.pdf's passage is 1.52 m2 and its Pooja "
        "Room is 1.26 m2 - but what a room *is* is enclosure, and a room is "
        "entered through a door while a passage is simply open along a whole "
        "side. Measured on that plan: every real room lands between 0.33 and "
        "0.64, the passage at 0.93, so 0.80 sits in an empty band with margin "
        "on both sides. Applied only to regions the drawing did not name - a "
        "printed room name is the drawing telling us it is a room, and it wins.",
    )
    min_ink_evidence_for_leaf: float = Field(
        default=0.50,
        description="Total normalised ink evidence - pane plus leaf, each "
        "saturating at 1.0 - below which an untagged gap is emitted as a cased "
        "opening rather than a door. The classifier was a forced binary choice "
        "between window and door, so a hole with nothing drawn in it came out a "
        "door; that is what put a door across the Pooja Room, which the drawing "
        "leaves open. Measured on simple.pdf: the Pooja opening scores 0.24 "
        "with no arc anywhere near it, the D doorway a metre away scores 0.67, "
        "so 0.50 sits between them. A tag always overrules this.",
    )
    min_tags_before_absence_is_evidence: int = Field(
        default=3,
        description="How many opening tags must be readable on a sheet before "
        "the *absence* of a tag beside a gap counts as evidence about it. A "
        "drawing that labels nineteen openings and not the twentieth is telling "
        "us something; a drawing with no labels at all is not. Guards the cased "
        "opening rule above.",
    )
    room_polygon_epsilon_px: float = 3.0
    ocr_min_confidence: float = 45.0
    min_overall_dimension_mm: float = Field(
        default=5000.0,
        description="Smallest printed length treated as an overall building "
        "dimension. Below 5 m it is a room, and pairing room dimensions against "
        "the whole envelope produces a wildly wrong scale.",
    )

    # -- stage 8: extrude --------------------------------------------------- #
    # 10 feet floor to floor. These plans are drawn in feet and inches and the
    # storey height is never printed on a floor plan, so it has to be assumed -
    # 3048 rather than 3000 keeps the assumption inside the drawing's own unit
    # system, so a wall height read back in the viewer is a round 10'-0".
    storey_height_mm: float = 3048.0
    wall_height_mm: float = 3048.0
    parapet_height_mm: float = Field(
        default=1200.0,
        gt=0.0,
        description="Height of a parapet - the short protective wall at a "
        "verandah's open edge - used when the drawing does not print one. "
        "Unlike a storey height this usually *is* printed: these sheets letter "
        "'1200 MM HIGH PARAPET WALL' beside every run, and the printed figure is "
        "preferred wherever it can be read. 1200 is the Indian residential "
        "convention and what this set draws.",
    )
    parapet_height_range_mm: tuple[float, float] = Field(
        default=(750.0, 1800.0),
        description="What a number printed beside the word PARAPET may plausibly "
        "be, so a dimension or a room size lettered nearby is not read as one. "
        "Below waist height it protects nobody; above shoulder height it is a wall.",
    )
    replicated_confidence_factor: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Confidence multiplier applied to elements copied onto a "
        "storey that was never drawn. A replicated wall inherits the ground "
        "plate's observation but adds an assumption on top of it - that this "
        "floor repeats - and nothing in the drawing supports that assumption. "
        "Halving is a stated guess, not a measurement, and its practical effect "
        "is that most replicated elements fall below the review thresholds and "
        "so arrive in the confirm gate rather than sitting silently in the "
        "model. Set to 1.0 to trust a replicated floor as much as a drawn one.",
    )
    # -- stage 5b: layout rules --------------------------------------------- #
    enable_layout_rules: bool = Field(
        default=True,
        description="Correct opening types against the rooms they connect. Off "
        "reverts to deciding every opening from the ink at the opening alone, "
        "which is what the pipeline did before and which cannot tell a window "
        "on the left elevation from a door.",
    )
    layout_room_radius_mm: float = Field(
        default=3200.0,
        description="How far a printed room name may be from an opening and "
        "still describe it. A room word sits in the middle of its room by "
        "drafting convention, so this is about half the longest room on these "
        "plans - far enough to reach a hall's door, near enough that the room "
        "across the corridor does not claim it.",
    )
    layout_toilet_radius_mm: float = Field(
        default=1600.0,
        description="Tighter, because a toilet is 1.7 x 1.2 m and its openings "
        "are all within a metre of the word TOILET. Being tight is the point: "
        "this is the rule that decides a door from a ventilator.",
    )
    layout_room_word_min_confidence: float = Field(
        default=40.0,
        description="OCR confidence floor for a token to be trusted as a room "
        "name. Lower than the labeller's, because a misread room word here "
        "costs one opening's type rather than a room's name.",
    )
    layout_ventilator_max_width_mm: float = Field(
        default=750.0,
        description="Widest an untagged toilet opening may be and still be read "
        "as a ventilator rather than a window. A toilet may perfectly well have "
        "a window - the synthetic 1BHK has a 1.2 m one - and a rule that calls "
        "every opening in a bathroom wall a ventilator is wrong about it "
        "confidently. A V tag overrules this in either direction.",
    )
    min_walkable_opening_mm: float = Field(
        default=600.0,
        description="Narrowest opening a person can pass through, and so the "
        "width below which an opening is not a doorway whatever else is true of "
        "it. Well under the 750 mm a builder would actually use for a toilet "
        "door, because this is a floor and not a target: anything above it is "
        "argued about on other evidence, anything below it is not a door.",
    )
    layout_rule_confidence: float = Field(
        default=0.62,
        description="Confidence given to an opening retyped by a layout rule - "
        "above the review threshold, because the rule is stronger evidence "
        "than the ink it overrules, and not so high that it stops being "
        "checkable.",
    )
    tag_authority_min_confidence: float = Field(
        default=75.0,
        description="OCR confidence below which a printed tag is a hint rather "
        "than an instruction, for the rules that have independent evidence of "
        "their own. Tag authority is a claim about the draughtsman, and it only "
        "carries as far as the glyph was actually read: on medium.pdf the "
        "kitchen archways are printed O and come back as D at 46-71, against "
        "83-91 for the real doors on the same wall. Set between the two, and "
        "well above the 30 at which tags are collected - a tag worth reading is "
        "not automatically a tag worth obeying over a room name.",
    )
    layout_leaf_ink_floor: float = Field(
        default=0.06,
        description="Swing-arc ink above which a gap has a leaf drawn in it. "
        "The guard on the kitchen-archway rule: a kitchen door that is actually "
        "drawn stays a door.",
    )
    main_door_min_swing_ink: float = Field(
        default=0.02,
        description="Minimum swing-arc ink for an outside-facing opening to be "
        "exempted from the window rule as the entrance. Below this there is no "
        "arc drawn at all and it is a window whatever else is true of it.",
    )
    layout_stair_min_treads: int = Field(
        default=3,
        description="How many narrow evenly-spaced gaps in one wall make a "
        "stair rather than a row of doorways.",
    )
    layout_stair_tread_fraction: float = Field(
        default=0.55,
        description="A gap narrower than this fraction of the narrowest real "
        "door is a candidate stair tread.",
    )
    layout_stair_cluster_widths: float = Field(
        default=4.0,
        description="How close two narrow gaps must be, in multiples of their "
        "own width, to be treads of the same flight. Treads are packed at "
        "roughly their own width apart; two unrelated narrow openings on one "
        "sheet are not.",
    )
    tag_host_room_pair_bonus: float = Field(
        default=0.5,
        description="Distance discount for a wall that has the two rooms the "
        "tag sits between on opposite sides of it. A discount rather than a "
        "filter: where the drawing prints no room names, or none near enough, "
        "nearest-wall is still the answer.",
    )
    layout_overlap_fraction: float = Field(
        default=0.6,
        description="Two openings in one wall closer than this fraction of "
        "their mean width are the same opening found twice.",
    )

    external_wall_min_thickness_mm: float = Field(
        default=200.0,
        description="Walls at least this thick, on the footprint boundary, are "
        "tagged IsExternal in Pset_WallCommon.",
    )

    # -- stage 5c: repeated-unit consensus ---------------------------------- #
    enable_unit_consensus: bool = Field(
        default=True,
        description="Read a plan of repeated dwelling units as repeated, and "
        "let the copies correct each other. Off, every unit is detected alone "
        "and each one loses a different opening.",
    )
    consensus_min_units: int = Field(
        default=4,
        description="Fewest repeats that make a lattice worth trusting. Three "
        "is a coincidence a rectangular building can produce by accident; four "
        "in a regular grid is a design.",
    )
    consensus_lattice_tolerance_px: float = Field(
        default=14.0,
        description="How far a room word may sit from its lattice position and "
        "still be that cell's. Generous, because the word is placed by hand in "
        "the middle of a room and the room is what repeats, not the lettering.",
    )
    consensus_slot_radius_mm: float = Field(
        default=700.0,
        description="How close two openings' unit-local positions must be to be "
        "the same slot in the typical unit. Set against the *pier* rather than "
        "against the opening: two real openings in one wall have masonry "
        "between them and their centres are a good 1.2 m apart, while one "
        "opening read badly in two units scatters by half its own width. So "
        "the useful threshold sits between those, not at either.",
    )
    consensus_merge_gap_fraction: float = Field(
        default=0.35,
        description="Two openings in one wall separated by less than this "
        "fraction of their own mean width are one opening found as two halves. "
        "Distinct from layout_overlap_fraction, which catches the same opening "
        "found twice *overlapping*; these do not overlap, they abut, and that "
        "is why the earlier test lets them through.",
    )
    consensus_merge_max_width_mm: float = Field(
        default=1800.0,
        description="Widest an opening may end up after two halves are rejoined. "
        "Generous - it has to clear a full-width balcony opening - and its job "
        "is only to catch the case the relative tests cannot: two real openings "
        "with a narrow pier between them, which on these plans would produce a "
        "2.3 m doorway where the drawing has a door, a pier and a second door.",
    )
    consensus_min_support: float = Field(
        default=0.5,
        description="Fraction of the *eligible* units that must show an opening "
        "before it is asserted in all of them. Eligible, not total: a window in "
        "a wall only the left-hand units have is voted on by the left-hand "
        "units alone.",
    )
    consensus_drop_singletons: bool = Field(
        default=True,
        description="Remove an untagged opening that appears in exactly one of "
        "several eligible units. A lone unmeasured gap among identical "
        "neighbours is a detection artefact. A tagged one is kept regardless - "
        "the draughtsman printed it.",
    )
    consensus_inserted_confidence: float = Field(
        default=0.58,
        description="Confidence for an opening asserted from its siblings "
        "rather than measured here. Just above the review threshold, so it "
        "lands in front of a human, and below anything actually detected.",
    )
    consensus_one_product_tolerance: float = Field(
        default=0.08,
        description="How far the agreed widths of one kind of opening may spread "
        "across the whole sheet and still be taken as one product measured "
        "several times rather than several sizes. Windows on these plans are "
        "ordered from one schedule and drawn with one symbol, so their slots "
        "agree to a pixel or two and are pooled into a single width; doors do "
        "not, because a front door really is wider than a bedroom door, and they "
        "fail this and are left alone. It may only tighten an agreement that is "
        "already there - never manufacture one.",
    )
    consensus_room_area_tolerance: float = Field(
        default=0.18,
        description="Fractional area disagreement with the sibling consensus "
        "above which a room is treated as a flood-fill leak and replaced by the "
        "consensus rectangle. A leak is usually 2-3x, never 20%.",
    )

    # -- stage 10: validation ---------------------------------------------- #
    max_junction_gap_mm: float = Field(
        default=1.0,
        description="The brief says no 3 cm gaps. We hold ourselves to 1 mm - "
        "welding is exact, so anything above this is a real bug.",
    )
    area_tolerance_pct: float = 5.0

    # -- semantics ---------------------------------------------------------- #
    enable_llm_labeller: bool = Field(
        default=False,
        description="Off by default so the repo runs with no API keys and stays "
        "deterministic. When on, the LLM only *names* rooms - it never sees or "
        "produces a coordinate. See docs/LLM_POLICY.md.",
    )
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_max_rooms: int = 16

    def fingerprint(self) -> str:
        """Stable hash of what produced a result, stored on every job.

        The settings **and the code**. Hashing the settings alone was a
        reproducibility claim the value could not support: two runs of different
        pipeline versions carry the same fingerprint, so a job answered by a
        service that has not been restarted since the last change is
        indistinguishable from a fresh one. That is not a hypothetical - it is
        the first thing to rule out whenever a result on screen disagrees with a
        result on the command line, and until now nothing on the job could rule
        it out.

        The source hash is computed once per process, so this stays cheap enough
        to call per request.
        """
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(
            f"{blob}|{_pipeline_source_hash()}".encode()
        ).hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def _pipeline_source_hash() -> str:
    """Hash of the source that turns an image into a model.

    Every ``.py`` under the package, read in sorted order. Deliberately the
    whole package rather than a hand-kept list: a list is a thing to forget to
    update, and forgetting it reinstates exactly the bug this exists to close.

    Falls back to the version string if the source cannot be read - a wheel with
    no ``.py`` files beside it, say. A weaker fingerprint is better than an
    exception raised while reporting one.
    """
    try:
        root = Path(__file__).resolve().parent
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()[:16]
    except OSError:
        from plan2ifc import __version__

        return f"v{__version__}"


class ServiceSettings(BaseSettings):
    """Process-level configuration: paths, workers, limits."""

    model_config = SettingsConfigDict(env_prefix="P2I_", extra="ignore")

    data_dir: Path = Path("./data")
    database_url: str = "sqlite:///./data/plan2ifc.db"
    max_upload_mb: int = 30
    worker_threads: int = 2
    cors_origins: str = (
        # Both hostnames, because a browser treats localhost and 127.0.0.1 as
        # different origins, and 3001 because Next.js silently moves up a port
        # when 3000 is taken. A missing origin here does not fail loudly - it
        # fails as a drawing that never loads - so the default is generous and
        # deployments narrow it via P2I_CORS_ORIGINS.
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:3001,http://127.0.0.1:3001"
    )
    anthropic_api_key: str | None = None
    tesseract_cmd: str | None = None

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.uploads_dir, self.jobs_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = PipelineSettings()
service_settings = ServiceSettings()

ALLOWED_UPLOAD_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf", ".dxf"}
