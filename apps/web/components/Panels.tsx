"use client";

/** Upload panel and job status pill. */

import { useCallback, useRef, useState } from "react";
import { api } from "../lib/api";
import type { Health, Job } from "../lib/types";

/* ------------------------------------------------------------------ */
export function UploadPanel({
  onUploaded,
  health,
}: {
  onUploaded: (id: string) => void;
  health: Health | null;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const send = useCallback(
    async (file: File) => {
      setError(null);
      try {
        const { id } = await api.upload(file);
        onUploaded(id);
      } catch (exc) {
        setError(exc instanceof Error ? exc.message : "Upload failed");
      }
    },
    [onUploaded],
  );

  const accepted = health?.limits.accepted.join(",") ?? ".png,.jpg,.jpeg,.pdf,.dxf";

  return (
    <div className="upload-card fade-in">
      <div
        className={`dropzone${dragging ? " dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          const file = event.dataTransfer.files[0];
          if (file) void send(file);
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") inputRef.current?.click();
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept={accepted}
          hidden
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void send(file);
          }}
        />
        <div className="drop-icon">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          </svg>
        </div>
        <p className="drop-title">Drop your floor plan here</p>
        <p className="drop-hint">or</p>
        <span className="browse">Browse files</span>
        <p className="formats">
          JPG, PNG, PDF or DXF
          {health && ` · up to ${health.limits.max_upload_mb} MB`}
        </p>
      </div>

      {error && <p className="bad small">{error}</p>}
    </div>
  );
}

/* ------------------------------------------------------------------ */
export function JobStatus({ job }: { job: Job }) {
  const running = job.status === "running" || job.status === "queued";
  const label = running
    ? job.status === "queued"
      ? "Queued"
      : "Converting"
    : job.status === "error"
      ? "Failed"
      : `Done in ${(job.duration_ms / 1000).toFixed(1)}s`;
  return (
    <span className={`jobstatus ${job.status}`}>
      {running && <span className="spinner" />}
      {label}
    </span>
  );
}
