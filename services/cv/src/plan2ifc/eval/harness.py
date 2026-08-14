"""The evaluation harness.

Built before the detector, as the brief asks, and it is the thing that made the
detector fixable: two of the three real bugs found during development
(Otsu deleting every partition wall, and OCR losing dimension strings to the
denoise pass) were invisible in the debug renders and obvious in these numbers.

Usage::

    python -m plan2ifc eval build-dataset datasets/synthetic
    python -m plan2ifc eval run datasets/synthetic --baseline baseline.json
    python -m plan2ifc eval run datasets/synthetic --update-baseline

A run produces a markdown scorecard, a JSON blob per plan, and a non-zero exit
code if any headline score regressed against the baseline by more than
``REGRESSION_TOLERANCE``. That is what makes "better" a number in CI rather than
an opinion in a pull request.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from plan2ifc.config import PipelineSettings
from plan2ifc.config import settings as default_settings
from plan2ifc.eval.metrics import Scorecard, score
from plan2ifc.pipeline.runner import convert

#: A headline score may fall by this much before it counts as a regression.
#: Non-zero because OCR is not perfectly deterministic across Tesseract builds.
REGRESSION_TOLERANCE = 0.02


@dataclass
class EvalRun:
    cards: list[Scorecard] = field(default_factory=list)
    settings_fingerprint: str = ""

    def aggregate(self) -> dict:
        ok = [c for c in self.cards if c.ok]
        if not ok:
            return {"plans": len(self.cards), "ok": 0}

        def mean(attr: str) -> float:
            return round(statistics.mean(getattr(c, attr) for c in ok), 4)

        return {
            "plans": len(self.cards),
            "ok": len(ok),
            "headline": round(statistics.mean(c.headline for c in ok), 4),
            "wall_recall": mean("wall_recall"),
            "wall_precision": mean("wall_precision"),
            "wall_f1": mean("wall_f1"),
            "room_area_mape": mean("room_area_mape"),
            "room_name_accuracy": mean("room_name_accuracy"),
            "opening_recall": mean("opening_recall"),
            "opening_kind_accuracy": mean("opening_kind_accuracy"),
            "abs_scale_error_pct": round(
                statistics.mean(abs(c.scale_error_pct) for c in ok), 4
            ),
            "max_junction_gap_mm": round(max(c.max_junction_gap_mm for c in ok), 3),
            # A max, like the junction gap, and for the same reason: one floor
            # in the wrong place is a broken building however many other plans
            # stacked correctly, so averaging it away would defeat the point.
            "max_storey_stacking_error_mm": round(
                max(c.storey_stacking_error_mm for c in ok), 2
            ),
            "storeys_correct": round(
                statistics.mean(
                    1.0 if c.storey_count_predicted == c.storey_count_truth else 0.0
                    for c in ok
                ),
                4,
            ),
            "validation_score": mean("validation_score"),
            "median_duration_ms": round(statistics.median(c.duration_ms for c in ok), 1),
        }

    def to_dict(self) -> dict:
        return {
            "settings_fingerprint": self.settings_fingerprint,
            "aggregate": self.aggregate(),
            "plans": {c.plan: c.to_dict() for c in self.cards},
        }


def run_dataset(
    dataset_dir: Path,
    output_dir: Path,
    cfg: PipelineSettings | None = None,
    write_debug: bool = False,
    workers: int = 1,
) -> EvalRun:
    """Score every ``*.truth.json`` in ``dataset_dir``.

    ``workers > 1`` runs conversions in a thread pool. Safe because a conversion
    touches no shared mutable state of *ours* (settings are frozen, the pipeline
    is a pure function of file plus config) and because OpenCV, NumPy and the
    Tesseract subprocess all release the GIL. Results are re-sorted into dataset
    order afterwards so the scorecard is byte-identical regardless of worker
    count - a run whose output depended on scheduling would be useless as a
    baseline.

    One dependency turned out not to hold up its end: ``ifcopenshell.validate``
    reports phantom schema errors when called concurrently, which made exactly
    the scheduling-dependent scorecard this docstring claims cannot happen. It
    is serialised at the call site rather than by dropping to one worker; see
    ``s10_validate._SCHEMA_VALIDATION_LOCK``.
    """
    cfg = cfg or default_settings
    run = EvalRun(settings_fingerprint=cfg.fingerprint())

    truths = sorted(dataset_dir.glob("*.truth.json"))
    if not truths:
        raise FileNotFoundError(
            f"No *.truth.json files in {dataset_dir}. Run `build-dataset` first."
        )

    def score_one(truth_path: Path) -> Scorecard:
        stem = truth_path.name[: -len(".truth.json")]
        image_path = next(
            (p for ext in (".png", ".jpg", ".jpeg", ".pdf")
             if (p := dataset_dir / f"{stem}{ext}").exists()),
            None,
        )
        if image_path is None:
            return Scorecard(plan=stem, ok=False, error="image not found")

        truth = json.loads(truth_path.read_text())
        result = convert(image_path, output_dir / stem, cfg=cfg, write_debug=write_debug)
        if not result.ok or result.model is None:
            return Scorecard(plan=stem, ok=False, error=result.error)

        gap_check = next(
            (c for c in (result.validation.checks if result.validation else [])
             if c.name == "junction_gaps"),
            None,
        )
        card = score(
            model=result.model,
            truth=truth,
            validation_score=result.validation.score if result.validation else 0.0,
            validation_status=result.validation.status if result.validation else "?",
            ifc_entities=sum((result.validation.entity_counts or {}).values())
            if result.validation else 0,
            duration_ms=result.total_ms,
            max_junction_gap_mm=float(gap_check.value or 0.0) if gap_check else 0.0,
        )
        card.plan = stem
        card.notes = [f"{s.name}: {w}" for s in result.stages for w in s.warnings][:6]
        return card

    if workers <= 1:
        run.cards = [score_one(path) for path in truths]
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            run.cards = list(pool.map(score_one, truths))

    return run


# --------------------------------------------------------------------------- #
def to_markdown(run: EvalRun) -> str:
    aggregate = run.aggregate()
    lines = [
        "# plan2ifc evaluation scorecard",
        "",
        f"Settings fingerprint: `{run.settings_fingerprint}`",
        "",
        "## Aggregate",
        "",
        "| metric | value | target |",
        "| --- | ---: | --- |",
    ]
    targets = {
        "headline": "-",
        "wall_recall": ">= 0.90",
        "wall_precision": ">= 0.85",
        "wall_f1": ">= 0.88",
        "room_area_mape": "<= 5.0 %",
        "room_name_accuracy": ">= 0.70",
        "opening_recall": ">= 0.70",
        "opening_kind_accuracy": ">= 0.75",
        "abs_scale_error_pct": "<= 5.0 %",
        "max_junction_gap_mm": "<= 1.0 mm",
        "max_storey_stacking_error_mm": "<= 50.0 mm",
        "storeys_correct": "== 1.00",
        "validation_score": ">= 0.90",
        "median_duration_ms": "-",
    }
    for key, value in aggregate.items():
        if key in ("plans", "ok"):
            continue
        lines.append(f"| {key} | {value} | {targets.get(key, '-')} |")
    lines.append(f"| plans scored | {aggregate.get('ok', 0)} / {aggregate.get('plans', 0)} | - |")

    lines += [
        "",
        "## Per plan",
        "",
        "| plan | headline | wall R/P | rooms | area MAPE | names | openings R | kind | scale err | storeys | stack | valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for card in run.cards:
        if not card.ok:
            lines.append(
                f"| {card.plan} | FAILED | - | - | - | - | - | - | - | - | - | {card.error} |"
            )
            continue
        lines.append(
            f"| {card.plan} | {card.headline:.3f} "
            f"| {card.wall_recall:.2f}/{card.wall_precision:.2f} "
            f"| {card.room_matched}/{card.room_count_truth} "
            f"| {card.room_area_mape:.1f}% "
            f"| {card.room_name_accuracy:.2f} "
            f"| {card.opening_recall:.2f} "
            f"| {card.opening_kind_accuracy:.2f} "
            f"| {card.scale_error_pct:+.1f}% "
            f"| {card.storey_count_predicted}/{card.storey_count_truth} "
            f"| {card.storey_stacking_error_mm:.0f}mm "
            f"| {card.validation_score:.2f} |"
        )
    return "\n".join(lines) + "\n"


def compare_to_baseline(run: EvalRun, baseline: dict) -> tuple[bool, list[str]]:
    """Returns ``(passed, messages)``. Any headline drop beyond tolerance fails."""
    messages: list[str] = []
    passed = True

    base_plans = baseline.get("plans", {})
    for card in run.cards:
        base = base_plans.get(card.plan)
        if base is None:
            messages.append(f"NEW    {card.plan}: headline {card.headline:.3f}")
            continue
        previous = Scorecard(**{k: v for k, v in base.items() if k in Scorecard.__annotations__})
        delta = card.headline - previous.headline
        if delta < -REGRESSION_TOLERANCE:
            passed = False
            messages.append(
                f"REGRESS {card.plan}: headline {previous.headline:.3f} -> "
                f"{card.headline:.3f} ({delta:+.3f})"
            )
        elif delta > REGRESSION_TOLERANCE:
            messages.append(
                f"IMPROVE {card.plan}: headline {previous.headline:.3f} -> "
                f"{card.headline:.3f} ({delta:+.3f})"
            )

    base_aggregate = baseline.get("aggregate", {})
    aggregate = run.aggregate()
    for key in ("wall_f1", "opening_recall", "validation_score"):
        if key in base_aggregate and key in aggregate:
            delta = aggregate[key] - base_aggregate[key]
            if delta < -REGRESSION_TOLERANCE:
                passed = False
                messages.append(
                    f"REGRESS aggregate.{key}: {base_aggregate[key]:.3f} -> "
                    f"{aggregate[key]:.3f} ({delta:+.3f})"
                )
    return passed, messages
