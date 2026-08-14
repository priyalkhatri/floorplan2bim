"""Byte-level fingerprints of written IFC files.

The scorecard answers "is the model good". This answers a different and much
narrower question: **did the bytes move**. They are not the same check and the
scorecard cannot do this one, because a refactor that rewrites every GlobalId or
reorders every entity leaves every metric identical - the model is the same
building, so it scores the same. The multi-storey work in ``docs/MULTI_STOREY.md``
is a sequence of such refactors, and each step claims "nothing in any output
changes". This is how that claim is checked rather than asserted.

Two things are normalised out before hashing, and only two:

* the STEP header's ``FILE_NAME`` timestamp and path, and
* ``IfcOwnerHistory.CreationDate``.

Both are wall-clock, both change on every run, and neither says anything about
the building. Everything else - entity order, GlobalIds, coordinates, property
sets - is deliberately in scope. Normalising more would make this pass when it
should fail, which is the only way a check like this can be worse than useless.

Usage::

    python -m plan2ifc.eval.ifc_fingerprint record out/**/*.ifc
    python -m plan2ifc.eval.ifc_fingerprint check  out/**/*.ifc

``record`` overwrites the committed baseline; ``check`` exits non-zero on any
drift and prints what moved. Files absent from the baseline are reported but do
not fail the check - a new plan is not a regression.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

DEFAULT_BASELINE = Path(__file__).resolve().parents[3] / "eval" / "ifc_baseline.json"

_VOLATILE = (
    # FILE_NAME('/abs/path/x.ifc','2026-08-12T09:14:22',...)  ->  path and stamp
    (re.compile(r"FILE_NAME\('[^']*',\s*'[^']*'"), "FILE_NAME('<path>','<stamp>'"),
    # IFCOWNERHISTORY(#a,#b,$,.ADDED.,$,$,$,1755000862)  ->  trailing unix time
    (re.compile(r"(IFCOWNERHISTORY\(.*?,)\s*\d+\)", re.IGNORECASE), r"\1<stamp>)"),
)


def normalise(path: Path) -> str:
    text = path.read_text(errors="replace")
    for pattern, replacement in _VOLATILE:
        text = pattern.sub(replacement, text)
    return text


def fingerprint(path: Path) -> str:
    return hashlib.sha256(normalise(path).encode()).hexdigest()[:16]


def collect(paths: list[Path]) -> dict[str, str]:
    """Fingerprint every file, keyed by name.

    Keyed by ``path.name`` rather than the full path because the eval harness and
    a manual ``convert`` write the same plan to different directories, and the
    question is about the file's contents, not where it landed.
    """
    found: dict[str, str] = {}
    for path in sorted(paths):
        if path.name in found:
            raise SystemExit(f"Two inputs are both called {path.name}; names must be unique.")
        found[path.name] = fingerprint(path)
    return found


def record(paths: list[Path], baseline: Path) -> int:
    found = collect(paths)
    baseline.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
    print(f"Recorded {len(found)} fingerprints to {baseline}")
    for name, digest in sorted(found.items()):
        print(f"  {digest}  {name}")
    return 0


def check(paths: list[Path], baseline: Path) -> int:
    if not baseline.exists():
        print(f"No baseline at {baseline}; run `record` first.", file=sys.stderr)
        return 2
    expected: dict[str, str] = json.loads(baseline.read_text())
    found = collect(paths)

    drifted = {n: (expected[n], d) for n, d in found.items() if n in expected and expected[n] != d}
    unknown = sorted(set(found) - set(expected))
    missing = sorted(set(expected) - set(found))

    for name in sorted(found):
        if name in drifted:
            was, now = drifted[name]
            print(f"  CHANGED  {name}: {was} -> {now}")
        elif name in unknown:
            print(f"  new      {name}: {found[name]} (not in baseline)")
        else:
            print(f"  ok       {name}: {found[name]}")
    for name in missing:
        print(f"  absent   {name}: in baseline but not produced")

    if drifted:
        print(
            f"\n{len(drifted)} file(s) changed. If this was intentional - a GlobalId "
            "re-keying, say - re-run with `record` and note why in the commit.",
            file=sys.stderr,
        )
        return 1
    print(f"\n{len(found)} file(s) unchanged.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=("record", "check"))
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args(argv)

    files = [p for p in args.paths if p.suffix.lower() == ".ifc" and p.is_file()]
    if not files:
        print("No .ifc files given.", file=sys.stderr)
        return 2
    return record(files, args.baseline) if args.action == "record" else check(files, args.baseline)


if __name__ == "__main__":
    raise SystemExit(main())
