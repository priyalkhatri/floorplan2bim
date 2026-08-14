"use client";

/** Upload, job status, and the pipeline view (stage renders + timings). */

import { useCallback, useRef, useState } from "react";
import { api } from "../lib/api";
import type { Health, Job, StageReport } from "../lib/types";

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
    <div className="hero fade-in">
      <h2>Turn a floor plan into a building</h2>
      <p className="lede">
        Drop a drawing and get back a valid, editable IFC4 model — walls,
        openings, rooms and storeys, ready for any BIM tool.
      </p>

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
        <p className="drop-title">Drop a floor plan, or click to browse</p>
        <p className="drop-hint">
          JPG · PNG · PDF · DXF
          {health && ` — up to ${health.limits.max_upload_mb} MB`}
        </p>
      </div>

      {health && (
        <div className="caps">
          {Object.entries(health.capabilities).map(([name, on]) => (
            <span key={name} className={on ? "cap on" : "cap"}>
              {name.replace(/_/g, " ")}
            </span>
          ))}
        </div>
      )}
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

/* ------------------------------------------------------------------ *
 * Pipeline: what each stage produced and how long it took. One tab,
 * answering one question — where did this model come from.
 * ------------------------------------------------------------------ */
export function PipelineView({
  jobId,
  images,
  stages,
  fingerprint,
}: {
  jobId: string;
  images: string[];
  stages: StageReport[];
  fingerprint: string;
}) {
  const [active, setActive] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const total = stages.reduce((sum, s) => sum + s.duration_ms, 0) || 1;

  return (
    <div className="wrap fade-in">
      {images.length > 0 && (
        <>
          <div className="section-head">
            <h3>Stage output</h3>
            <span className="small muted">click to enlarge</span>
          </div>
          <div className="thumbs" style={{ marginBottom: 34 }}>
            {images.map((name, i) => (
              <button key={name} type="button" onClick={() => setActive(name)}>
                <img src={api.debugUrl(jobId, name)} alt={name} loading="lazy" />
                <span className="thumb-cap">
                  <span>{name.replace(/^\d+_/, "").replace(".png", "")}</span>
                  <span>{String(i + 1).padStart(2, "0")}</span>
                </span>
              </button>
            ))}
          </div>
        </>
      )}

      {stages.length > 0 && (
        <>
          <div className="section-head">
            <h3>Timings</h3>
            <span className="small muted mono">{total.toFixed(0)} ms total</span>
          </div>
          <ol className="timeline">
            {stages.map((stage) => {
              const detail =
                stage.notes.length + stage.warnings.length + (stage.error ? 1 : 0);
              return (
                <li key={stage.name} className={stage.status}>
                  <button
                    type="button"
                    onClick={() => setOpen(open === stage.name ? null : stage.name)}
                    disabled={detail === 0}
                  >
                    <span>{stage.name.replace(/_/g, " ")}</span>
                    <span
                      className="bar"
                      style={{
                        width: `${Math.max(1.5, (stage.duration_ms / total) * 100)}%`,
                      }}
                    />
                    <span className="ms">{stage.duration_ms.toFixed(0)} ms</span>
                  </button>
                  {open === stage.name && (
                    <div className="timeline-detail">
                      {stage.notes.map((note, i) => (
                        <p key={i}>{note}</p>
                      ))}
                      {stage.warnings.map((warning, i) => (
                        <p key={`w${i}`} className="warn">
                          {warning}
                        </p>
                      ))}
                      {stage.error && <p className="bad">{stage.error}</p>}
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
        </>
      )}

      {fingerprint && (
        <p className="small mono" style={{ color: "var(--faint)", marginTop: 26 }}>
          build {fingerprint}
        </p>
      )}

      {active && (
        <div className="lightbox" onClick={() => setActive(null)} role="presentation">
          <img src={api.debugUrl(jobId, active)} alt={active} />
        </div>
      )}
    </div>
  );
}
