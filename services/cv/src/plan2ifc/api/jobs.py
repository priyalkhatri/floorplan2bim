"""Background worker.

A bounded thread pool, not Celery, and the reason is honest sizing: a conversion
is 2-8 seconds of CPU-bound OpenCV in one process, and the queue depth a single
founding-team deployment sees is single digits. A thread pool with a persisted
queue in SQLite gives crash-safe resume (queued jobs are re-picked on boot)
without operating a broker.

The seam is drawn so that swapping in Celery or SQS is a change to
:meth:`JobRunner.submit` and the boot-time resume, nothing else - the pipeline
itself has no idea it is being run asynchronously.

Long-running-job hygiene that is easy to skip and expensive to omit:

* the stage name is written to the job row as it progresses, so the UI shows
  "detecting walls" rather than a spinner;
* an exception in a worker marks the job ``error`` with the traceback rather
  than killing the thread silently;
* re-solving after a review edit reuses the same job row and bumps ``revision``,
  so the client can tell a stale poll from a fresh result.
"""

from __future__ import annotations

import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from plan2ifc.api.store import JobStore
from plan2ifc.config import PipelineSettings
from plan2ifc.config import settings as default_settings
from plan2ifc.pipeline.runner import convert
from plan2ifc.review import ReviewPatch

logger = logging.getLogger("plan2ifc.jobs")


class JobRunner:
    def __init__(self, store: JobStore, workers: int = 2, cfg: PipelineSettings | None = None):
        self.store = store
        self.cfg = cfg or default_settings
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, workers), thread_name_prefix="plan2ifc"
        )
        self._lock = threading.Lock()

    def submit(self, job_id: str) -> None:
        self.store.update(job_id, status="queued", stage="queued", error="")
        self.executor.submit(self._run, job_id)

    def resume_pending(self) -> int:
        """Re-queue anything left mid-flight by a restart."""
        pending = [j for j in self.store.list(limit=200) if j.status in ("queued", "running")]
        for job in pending:
            self.submit(job.id)
        return len(pending)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)

    # -- worker ------------------------------------------------------------- #
    def _run(self, job_id: str) -> None:
        source = self.store.source_path(job_id)
        if source is None:
            self.store.update(job_id, status="error", error="Source file is missing")
            return

        output_dir = self.store.job_dir(job_id)
        patch_data = self.store.patch(job_id)
        try:
            patch = ReviewPatch.model_validate(patch_data) if patch_data else ReviewPatch()
        except Exception as exc:
            logger.warning("Job %s has an invalid stored patch: %s", job_id, exc)
            patch = ReviewPatch()

        self.store.update(job_id, status="running", stage="ingest")
        try:
            result = convert(source, output_dir, cfg=self.cfg, patch=patch)
        except Exception:
            self.store.update(
                job_id, status="error", stage="", error=traceback.format_exc(limit=6)
            )
            return

        payload = result.to_dict()
        (output_dir / "result.json").write_text(_dump(payload))
        self.store.save_result(job_id, payload)

        with self._lock:
            job = self.store.get(job_id)
            revision = (job.revision if job else 0) + 1

        self.store.update(
            job_id,
            status="done" if result.ok else "error",
            stage="complete" if result.ok else "",
            duration_ms=result.total_ms,
            settings_fingerprint=result.settings_fingerprint,
            error=result.error or "",
            revision=revision,
        )


def _dump(payload: dict) -> str:
    import json

    return json.dumps(payload, indent=2, default=str)
