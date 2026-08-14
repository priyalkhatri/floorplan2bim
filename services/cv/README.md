# plan2ifc — CV / geometry / IFC service

See the [root README](../../README.md) for the full write-up.

```bash
pip install -e ".[all]"

python -m plan2ifc convert plan.jpg -o out/      # one-shot conversion
python -m plan2ifc serve                          # HTTP API on :8000
python -m plan2ifc eval build-dataset datasets/synthetic
python -m plan2ifc eval run datasets/synthetic -o eval_out -j 4
pytest -q
```

System dependency: `tesseract-ocr` (plus `-hin` / `-mar` for Devanagari room
labels). Without it the service still runs — rooms fall back to area-based naming
and scale falls back to the door-width prior. `/api/health` reports which optional
capabilities are present.

## A note on `P2I_DATA_DIR`

The job store is SQLite. Point `P2I_DATA_DIR` at **local disk**, not a network
share, a bind-mounted Windows folder or NFS — SQLite needs POSIX file locking and
fails with `disk I/O error` without it. The Docker image uses a named volume at
`/data` for exactly this reason.
