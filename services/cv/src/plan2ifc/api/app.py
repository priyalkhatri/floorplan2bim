"""HTTP API.

Endpoint map
------------
``POST   /api/jobs``                 upload a plan, returns a job id immediately
``GET    /api/jobs``                 recent jobs
``GET    /api/jobs/{id}``            status + full result (model, validation, review list)
``GET    /api/jobs/{id}/source``     the uploaded image, for the review canvas
``GET    /api/jobs/{id}/debug/{n}``  per-stage debug render
``GET    /api/jobs/{id}/ifc``        download the .ifc
``GET    /api/jobs/{id}/model``      just the BuildingModel JSON
``POST   /api/jobs/{id}/review``     apply a ReviewPatch and re-solve
``DELETE /api/jobs/{id}``            remove a job and its artefacts
``GET    /api/health``               liveness + capability report

The review endpoint is the interesting one. It stores the patch and re-runs the
pipeline; because the patch is declarative and re-applied from scratch, a user
can correct the scale, then correct a wall, then correct the scale again, and
the result is the same as if they had made all three edits at once.
"""

from __future__ import annotations

import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from plan2ifc import __version__
from plan2ifc.api.jobs import JobRunner
from plan2ifc.api.store import JobStore
from plan2ifc.config import ALLOWED_UPLOAD_SUFFIXES, service_settings, settings
from plan2ifc.review import ReviewPatch

service_settings.ensure_dirs()
store = JobStore(service_settings.database_url, service_settings.data_dir)
runner = JobRunner(store, workers=service_settings.worker_threads, cfg=settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Anything left "queued" or "running" when the process died is re-queued.
    # A conversion is idempotent (same source + same patch = same model), so
    # replaying one that may have half-finished is always safe.
    resumed = runner.resume_pending()
    if resumed:
        logging.getLogger("plan2ifc.api").info("Resumed %d pending jobs", resumed)
    yield
    runner.shutdown()


app = FastAPI(
    title="BuildFlow plan2ifc",
    version=__version__,
    description="Turn a 2D floor plan into an editable IFC4 BIM model.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in service_settings.cors_origins.split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health() -> dict:
    """Liveness plus an honest capability report.

    The optional dependencies (Tesseract, IfcOpenShell, pypdfium2, ezdxf) each
    degrade a specific feature rather than breaking the service, so the UI needs
    to know which are present - a deployment silently missing Tesseract would
    otherwise just produce badly named rooms and nobody would know why.
    """
    return {
        "status": "ok",
        "version": __version__,
        "settings_fingerprint": settings.fingerprint(),
        "capabilities": {
            "ocr": _has("pytesseract") and shutil.which("tesseract") is not None,
            "ifc": _has("ifcopenshell"),
            "pdf": _has("pypdfium2"),
            "dxf": _has("ezdxf"),
            "llm_labeller": settings.enable_llm_labeller,
        },
        "limits": {
            "max_upload_mb": service_settings.max_upload_mb,
            "accepted": sorted(ALLOWED_UPLOAD_SUFFIXES),
        },
    }


@app.post("/api/jobs", status_code=202)
async def create_job(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(
            400,
            f"Unsupported file type '{suffix or 'unknown'}'. "
            f"Accepted: {', '.join(sorted(ALLOWED_UPLOAD_SUFFIXES))}",
        )
    payload = await file.read()
    limit = service_settings.max_upload_mb * 1024 * 1024
    if len(payload) > limit:
        raise HTTPException(413, f"File exceeds the {service_settings.max_upload_mb} MB limit")
    if not payload:
        raise HTTPException(400, "File is empty")

    job_id = store.create(file.filename or "plan", payload)
    runner.submit(job_id)
    return {"id": job_id, "status": "queued"}


@app.get("/api/jobs")
def list_jobs(limit: int = 30) -> dict:
    return {"jobs": [job.summary() for job in store.list(limit=min(limit, 100))]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _require(job_id)
    payload = job.summary()
    payload["result"] = store.result(job_id)
    payload["patch"] = store.patch(job_id)
    return payload


@app.get("/api/jobs/{job_id}/model")
def get_model(job_id: str) -> dict:
    _require(job_id)
    result = store.result(job_id)
    if not result or not result.get("model"):
        raise HTTPException(404, "No model yet - the job may still be running")
    return result["model"]


@app.get("/api/jobs/{job_id}/source")
def get_source(job_id: str):
    """The page image the model was built on - not the raw upload.

    Two reasons, and the first one is a bug this endpoint used to have:

    1. **A browser cannot draw a PDF into a canvas.** Serving the original
       upload meant that every PDF - which is most of what builders send -
       produced an `<img>` that silently failed to load, so the review canvas sat
       on "Loading drawing..." forever and never drew the walls or room labels.
    2. **Alignment.** The overlay coordinates are in the *deskewed* frame the
       pipeline works in. On a crooked scan the original upload is rotated
       relative to that, so even when it did load the geometry sat visibly askew.

    `page.png` is written by the pipeline for exactly this purpose. The raw
    upload remains the fallback for raster input on jobs converted before this
    existed.
    """
    _require(job_id)
    page = store.job_dir(job_id) / "page.png"
    if page.exists():
        return FileResponse(page, media_type="image/png")

    path = store.source_path(job_id)
    if path is None:
        raise HTTPException(404, "Source file is gone")
    if path.suffix.lower() in {".pdf", ".dxf"}:
        raise HTTPException(
            409,
            "This job predates the rasterised page image. Re-run the conversion "
            "to view the drawing.",
        )
    return FileResponse(path)


@app.get("/api/jobs/{job_id}/debug/{name}")
def get_debug(job_id: str, name: str):
    _require(job_id)
    # Explicit whitelist rather than sanitising: the set of debug images is
    # fixed and known, so there is no path to traverse.
    if not name.endswith(".png") or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "Invalid debug image name")
    path = store.job_dir(job_id) / "debug" / name
    if not path.exists():
        raise HTTPException(404, f"No debug image '{name}'")
    return FileResponse(path, media_type="image/png")


@app.get("/api/jobs/{job_id}/ifc")
def download_ifc(job_id: str):
    job = _require(job_id)
    path = store.ifc_path(job_id)
    if path is None:
        raise HTTPException(404, "No IFC produced yet")
    stem = Path(job.source_name).stem or "model"
    return FileResponse(
        path, media_type="application/x-step", filename=f"{stem}.ifc"
    )


@app.post("/api/jobs/{job_id}/review", status_code=202)
def apply_review(job_id: str, patch: ReviewPatch) -> dict:
    """Store the user's corrections and re-solve.

    The patch replaces whatever was stored before - the client always sends the
    complete correction set, so there is no merge to get wrong and no ordering
    dependency between requests.
    """
    _require(job_id)
    store.save_patch(job_id, patch.model_dump(mode="json", exclude_none=True))
    runner.submit(job_id)
    return {"id": job_id, "status": "queued", "edits": patch.edit_count()}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    if not store.delete(job_id):
        raise HTTPException(404, "No such job")
    return {"deleted": job_id}


# --------------------------------------------------------------------------- #
def _require(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    return job


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


@app.exception_handler(ValueError)
def _value_error(_, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})
