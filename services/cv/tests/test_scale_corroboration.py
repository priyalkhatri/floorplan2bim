"""Stage 7: a corroborated scale beats a more-confident lone one.

Confidence on a scale candidate is a prior on the *method*. Printed room
dimensions are normally the best evidence a plan offers and are ranked
accordingly, and that ranking is right - but it cannot see the method failing on
a particular drawing, and the room estimator has a failure it cannot detect in
itself: it compares a printed clear dimension against a measured room polygon,
so any systematic difference between the two becomes a systematic error in the
scale.

``Hard.pdf`` is that case. Its overall dimension chain reads 8.5572 mm/px and
its wall schedule's 110/155 module reads 8.5567 - two independent measurements
agreeing to six parts in a hundred thousand - while 22 printed room dimensions
say 8.6808. The rooms were 1.4% high, which is half a wall thickness on a 3 m
room, and being the most confident method they carried the whole building.
"""

from __future__ import annotations

from plan2ifc.config import PipelineSettings
from plan2ifc.domain import ScaleCandidate, ScaleMethod
from plan2ifc.pipeline.s07_calibrate import _prefer_corroborated

CFG = PipelineSettings()


def _candidate(method: ScaleMethod, mm_per_px: float, confidence: float, support: int = 2):
    return ScaleCandidate(
        method=method,
        mm_per_px=mm_per_px,
        confidence=confidence,
        support=support,
        detail=f"{method.value} test candidate",
    )


def test_two_agreeing_estimators_outrank_a_confident_outlier():
    """The numbers are Hard.pdf's own."""
    rooms = _candidate(ScaleMethod.DIMENSION_STRING, 8.6808, 0.929, support=22)
    chain = _candidate(ScaleMethod.DIMENSION_LINE, 8.5572, 0.779)
    module = _candidate(ScaleMethod.WALL_MODULE_PRIOR, 8.5567, 0.45)

    chosen, notes = _prefer_corroborated(rooms, [rooms, chain, module], CFG)

    assert chosen.mm_per_px == 8.5572 or abs(chosen.mm_per_px - 8.557) < 0.002
    assert notes and "corroborated reading was taken" in notes[0]


def test_a_leader_the_others_agree_with_is_left_alone():
    """The normal case, and it must not move."""
    rooms = _candidate(ScaleMethod.DIMENSION_STRING, 14.36, 0.93, support=22)
    chain = _candidate(ScaleMethod.DIMENSION_LINE, 14.37, 0.78)
    module = _candidate(ScaleMethod.WALL_MODULE_PRIOR, 14.35, 0.45)

    chosen, notes = _prefer_corroborated(rooms, [rooms, chain, module], CFG)

    assert chosen is rooms
    assert notes == []


def test_one_dissenting_estimator_is_not_a_corroboration():
    """It takes two others agreeing with each other, not one disagreeing."""
    rooms = _candidate(ScaleMethod.DIMENSION_STRING, 8.68, 0.93, support=22)
    chain = _candidate(ScaleMethod.DIMENSION_LINE, 8.55, 0.78)

    chosen, notes = _prefer_corroborated(rooms, [rooms, chain], CFG)

    assert chosen is rooms
    assert notes == []


def test_agreeing_assumptions_are_not_evidence():
    """Two priors landing on the same number have measured nothing.

    A door-width prior and a footprint prior are both assumptions about a
    typical building, so they agree with each other for reasons that have
    nothing to do with this drawing. Only a corroboration containing a
    measurement may overturn a measurement.
    """
    rooms = _candidate(ScaleMethod.DIMENSION_STRING, 8.68, 0.93, support=22)
    door = _candidate(ScaleMethod.DOOR_WIDTH_PRIOR, 10.27, 0.49)
    footprint = _candidate(ScaleMethod.FOOTPRINT_PRIOR, 10.28, 0.30)

    chosen, notes = _prefer_corroborated(rooms, [rooms, door, footprint], CFG)

    assert chosen is rooms
    assert notes == []


def test_estimators_that_disagree_with_each_other_corroborate_nothing():
    rooms = _candidate(ScaleMethod.DIMENSION_STRING, 8.68, 0.93, support=22)
    chain = _candidate(ScaleMethod.DIMENSION_LINE, 8.55, 0.78)
    module = _candidate(ScaleMethod.WALL_MODULE_PRIOR, 9.90, 0.45)

    chosen, notes = _prefer_corroborated(rooms, [rooms, chain, module], CFG)

    assert chosen is rooms
    assert notes == []
