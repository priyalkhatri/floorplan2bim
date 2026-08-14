"""Command line entry point.

    python -m plan2ifc convert plan.jpg -o out/
    python -m plan2ifc eval build-dataset datasets/synthetic
    python -m plan2ifc eval run datasets/synthetic --baseline eval/baseline.json
    python -m plan2ifc serve
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plan2ifc.config import service_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("plan2ifc", description="2D floor plan to IFC4")
    sub = parser.add_subparsers(dest="command", required=True)

    convert_parser = sub.add_parser("convert", help="Convert one plan to IFC")
    convert_parser.add_argument("input", type=Path)
    convert_parser.add_argument("-o", "--output", type=Path, default=Path("out"))
    convert_parser.add_argument("--scale", type=float, default=None,
                                help="Override the scale, in mm per pixel")
    convert_parser.add_argument("--storeys", type=int, default=None,
                                help="Number of floors. The plan cannot say, so this is "
                                     "never inferred; above 1 the drawn plate is copied "
                                     "upwards and every copied element says so. Ignored "
                                     "when the file already contains a page per floor - "
                                     "observation beats assumption.")
    convert_parser.add_argument("--page", type=int, default=None,
                                help="Read only this page (1-based) of a PDF. Without it "
                                     "every page carrying line work is read as its own "
                                     "floor; use this when the pages are not floors.")
    convert_parser.add_argument("--floor-to-floor", type=float, default=None,
                                help="Vertical spacing between storeys in mm "
                                     "(default: the assumed storey height, 3048)")
    convert_parser.add_argument("--no-debug", action="store_true")
    convert_parser.add_argument("--json", action="store_true",
                                help="Print the full result as JSON")

    eval_parser = sub.add_parser("eval", help="Evaluation harness")
    eval_sub = eval_parser.add_subparsers(dest="eval_command", required=True)

    build = eval_sub.add_parser("build-dataset", help="Generate synthetic plans + truth")
    build.add_argument("directory", type=Path)

    run = eval_sub.add_parser("run", help="Score a dataset")
    run.add_argument("directory", type=Path)
    run.add_argument("-o", "--output", type=Path, default=Path("eval_out"))
    run.add_argument("--baseline", type=Path, default=None)
    run.add_argument("--update-baseline", action="store_true")
    run.add_argument("--debug-renders", action="store_true")
    run.add_argument("-j", "--jobs", type=int, default=1,
                     help="Conversions to run in parallel (output order is unaffected)")

    serve = sub.add_parser("serve", help="Run the HTTP API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "convert":
        return _convert(args)
    if args.command == "eval":
        return _build_dataset(args) if args.eval_command == "build-dataset" else _eval(args)
    if args.command == "serve":
        return _serve(args)
    return 1


def _convert(args) -> int:
    from plan2ifc.pipeline.runner import convert
    from plan2ifc.review import ReviewPatch

    patch = ReviewPatch(
        scale_mm_per_px=args.scale,
        storey_count=args.storeys,
        floor_to_floor_height_mm=args.floor_to_floor,
    )
    result = convert(
        args.input, args.output, patch=patch, write_debug=not args.no_debug, page=args.page
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.ok else 1

    if not result.ok:
        print(f"FAILED: {result.error}", file=sys.stderr)
        _print_stages(result)
        return 1

    _print_stages(result)
    model = result.model
    print()
    print(f"  scale        {model.scale.mm_per_px:.3f} mm/px via {model.scale.method.value} "
          f"({model.scale.confidence:.0%} confident)")
    print(f"  walls        {len(model.walls)}")
    print(f"  openings     {len(model.openings)} "
          f"({sum(1 for o in model.openings if o.kind == 'door')} doors)")
    print(f"  spaces       {len(model.spaces)}  total {model.total_floor_area_m2:.1f} m2")

    # Enumerate the drawn floor only. On a G+N the upper floors are copies of it,
    # so listing them again is thirty lines that say nothing new - and it would
    # bury the one line that matters, which is that they were never drawn.
    ground = model.storeys[0]
    for space in model.spaces:
        if model.storey_of(space).id != ground.id:
            continue
        flag = "" if space.confidence >= 0.6 else "  <- low confidence"
        print(f"                 {space.name:22s} {space.area_m2:6.2f} m2{flag}")

    if len(model.storeys) > 1:
        print()
        drawn_count = sum(1 for s in model.storeys if s.source == "plate")
        print(f"  storeys      {len(model.storeys)}  ({drawn_count} drawn, "
              f"{len(model.storeys) - drawn_count} copied)")
        for storey in model.storeys:
            if storey.source == "plate":
                where = (
                    f"drawn on page {storey.source_page + 1}"
                    if storey.source_page is not None else "drawn"
                )
            else:
                where = "NOT DRAWN - copied from the plate"
            walls, _, spaces, _ = model.elements_on(storey.id)
            print(f"                 {storey.name:22s} {storey.elevation_mm:8.0f} mm   "
                  f"{len(walls):4d} walls {len(spaces):3d} rooms   {where}")
    print()
    if result.validation:
        print(f"  validation   {result.validation.status.upper()} "
              f"(score {result.validation.score:.2f})")
        for check in result.validation.checks:
            if check.status != "pass":
                print(f"                 [{check.status}] {check.name}: {check.message}")
    print()
    print(f"  IFC          {result.ifc_path}")
    print(f"  debug        {args.output / 'debug'} ({len(result.debug_images)} images)")
    print(f"  took         {result.total_ms:.0f} ms")
    return 0 if result.validation and result.validation.status != "fail" else 1


def _print_stages(result) -> None:
    print()
    for stage in result.stages:
        marker = {"ok": " ", "warn": "!", "error": "X", "skipped": "-"}.get(stage.status, "?")
        print(f" {marker} {stage.name:14s} {stage.duration_ms:8.1f} ms")
        for note in stage.notes:
            print(f"      {note}")
        for warning in stage.warnings:
            print(f"      ! {warning}")


def _build_dataset(args) -> int:
    from plan2ifc.eval.synth import build_dataset

    written = build_dataset(args.directory)
    print(f"Wrote {len(written)} plans with ground truth to {args.directory}")
    for path in written:
        print(f"  {path.name}")
    return 0


def _eval(args) -> int:
    from plan2ifc.eval.harness import compare_to_baseline, run_dataset, to_markdown

    run = run_dataset(
        args.directory, args.output, write_debug=args.debug_renders, workers=args.jobs
    )
    markdown = to_markdown(run)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scorecard.md").write_text(markdown)
    (args.output / "scorecard.json").write_text(json.dumps(run.to_dict(), indent=2))
    print(markdown)

    if args.update_baseline:
        target = args.baseline or (args.output / "baseline.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(run.to_dict(), indent=2))
        print(f"Baseline written to {target}")
        return 0

    if args.baseline and args.baseline.exists():
        passed, messages = compare_to_baseline(run, json.loads(args.baseline.read_text()))
        print("\n## Baseline comparison\n")
        for message in messages or ["No significant change."]:
            print(f"  {message}")
        if not passed:
            print("\nREGRESSION DETECTED", file=sys.stderr)
            return 1
    return 0


def _serve(args) -> int:
    import uvicorn

    service_settings.ensure_dirs()
    uvicorn.run(
        "plan2ifc.api.app:app", host=args.host, port=args.port, reload=args.reload
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
