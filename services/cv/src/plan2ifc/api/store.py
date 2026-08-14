"""Job persistence.

SQLite via SQLAlchemy Core, with the artefacts (source image, IFC, debug PNGs,
model JSON) on the filesystem next to the row. Deliberately not Postgres +
object storage for this deliverable, but the seam is drawn where it needs to be:
``JobStore`` is the only thing that knows where bytes live, so swapping in S3 and
Postgres is one class, not a refactor.

A job row carries the settings fingerprint that produced it. That is what lets
you answer "was this model built with the detector we shipped last Tuesday?" -
which you will need the first time a customer disputes a quantity.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
)

metadata = MetaData()

jobs = Table(
    "jobs",
    metadata,
    Column("id", String, primary_key=True),
    Column("status", String, nullable=False),          # queued|running|done|error
    Column("stage", String, default=""),
    Column("source_name", String, default=""),
    Column("source_path", String, default=""),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Column("duration_ms", Float, default=0.0),
    Column("settings_fingerprint", String, default=""),
    Column("error", Text, default=""),
    Column("result_json", Text, default=""),
    Column("patch_json", Text, default=""),
    Column("revision", Integer, default=0),
)


@dataclass
class Job:
    id: str
    status: str
    stage: str
    source_name: str
    created_at: datetime
    updated_at: datetime
    duration_ms: float
    settings_fingerprint: str
    error: str
    revision: int

    def summary(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "source_name": self.source_name,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "duration_ms": self.duration_ms,
            "settings_fingerprint": self.settings_fingerprint,
            "error": self.error or None,
            "revision": self.revision,
        }


class JobStore:
    def __init__(self, database_url: str, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.jobs_dir = data_dir / "jobs"
        self.uploads_dir = data_dir / "uploads"
        for directory in (self.data_dir, self.jobs_dir, self.uploads_dir):
            directory.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the worker pool touches the same connection
        # pool as the request handlers. Writes are short and serialised by
        # SQLite's own lock, which is sufficient at this scale.
        self.engine = create_engine(
            database_url, future=True, connect_args={"check_same_thread": False}
        )
        metadata.create_all(self.engine)

    # -- lifecycle ---------------------------------------------------------- #
    def create(self, filename: str, payload: bytes) -> str:
        job_id = uuid.uuid4().hex[:16]
        suffix = Path(filename).suffix.lower()
        source_path = self.uploads_dir / f"{job_id}{suffix}"
        source_path.write_bytes(payload)
        (self.jobs_dir / job_id).mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc)
        with self.engine.begin() as connection:
            connection.execute(
                jobs.insert().values(
                    id=job_id,
                    status="queued",
                    stage="",
                    source_name=filename,
                    source_path=str(source_path),
                    created_at=now,
                    updated_at=now,
                    duration_ms=0.0,
                    settings_fingerprint="",
                    error="",
                    result_json="",
                    patch_json="",
                    revision=0,
                )
            )
        return job_id

    def update(self, job_id: str, **values: Any) -> None:
        values["updated_at"] = datetime.now(timezone.utc)
        with self.engine.begin() as connection:
            connection.execute(jobs.update().where(jobs.c.id == job_id).values(**values))

    def get(self, job_id: str) -> Job | None:
        with self.engine.connect() as connection:
            row = connection.execute(select(jobs).where(jobs.c.id == job_id)).mappings().first()
        return _to_job(row) if row else None

    def list(self, limit: int = 50) -> list[Job]:
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    select(jobs).order_by(jobs.c.created_at.desc()).limit(limit)
                )
                .mappings()
                .all()
            )
        return [_to_job(row) for row in rows]

    def delete(self, job_id: str) -> bool:
        job_dir = self.jobs_dir / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
        with self.engine.begin() as connection:
            row = connection.execute(select(jobs).where(jobs.c.id == job_id)).mappings().first()
            if row is None:
                return False
            source = Path(row["source_path"])
            if source.exists():
                source.unlink(missing_ok=True)
            connection.execute(jobs.delete().where(jobs.c.id == job_id))
        return True

    # -- payloads ----------------------------------------------------------- #
    def source_path(self, job_id: str) -> Path | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(jobs.c.source_path).where(jobs.c.id == job_id)
            ).first()
        if not row or not row[0]:
            return None
        path = Path(row[0])
        return path if path.exists() else None

    def job_dir(self, job_id: str) -> Path:
        directory = self.jobs_dir / job_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def result(self, job_id: str) -> dict | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(jobs.c.result_json).where(jobs.c.id == job_id)
            ).first()
        if not row or not row[0]:
            return None
        return json.loads(row[0])

    def save_result(self, job_id: str, result: dict) -> None:
        self.update(job_id, result_json=json.dumps(result))

    def patch(self, job_id: str) -> dict:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(jobs.c.patch_json).where(jobs.c.id == job_id)
            ).first()
        if not row or not row[0]:
            return {}
        return json.loads(row[0])

    def save_patch(self, job_id: str, patch: dict) -> None:
        self.update(job_id, patch_json=json.dumps(patch))

    def ifc_path(self, job_id: str) -> Path | None:
        return next(iter(sorted(self.job_dir(job_id).glob("*.ifc"))), None)


def _to_job(row) -> Job:
    return Job(
        id=row["id"],
        status=row["status"],
        stage=row["stage"] or "",
        source_name=row["source_name"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        duration_ms=row["duration_ms"] or 0.0,
        settings_fingerprint=row["settings_fingerprint"] or "",
        error=row["error"] or "",
        revision=row["revision"] or 0,
    )
