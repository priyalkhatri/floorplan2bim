"use client";

import { useCallback, useEffect, useState } from "react";
import { api, pollJob } from "../lib/api";
import type { Health, Job, ReviewPatch, Selection } from "../lib/types";
import { emptyPatch } from "../lib/types";
import Brand from "../components/Brand";
import Converting from "../components/Converting";
import PlanCanvas from "../components/PlanCanvas";
import ReviewPanel from "../components/ReviewPanel";
import Viewer3D from "../components/Viewer3D";
import { JobStatus, UploadPanel } from "../components/Panels";

type Tab = "plan" | "model";

const TABS: { id: Tab; label: string }[] = [
  { id: "model", label: "3D Model" },
  { id: "plan", label: "Plan & Review" },
];

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [patch, setPatch] = useState<ReviewPatch>(emptyPatch());
  const [selection, setSelection] = useState<Selection>(null);
  const [tab, setTab] = useState<Tab>("model");
  const [busy, setBusy] = useState(false);
  const [layers, setLayers] = useState({
    walls: true,
    openings: true,
    spaces: true,
  });

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  const track = useCallback(async (id: string) => {
    setBusy(true);
    try {
      await pollJob(id, setJob);
    } finally {
      setBusy(false);
    }
  }, []);

  const onUploaded = useCallback(
    (id: string) => {
      setPatch(emptyPatch());
      setSelection(null);
      setTab("model");
      void track(id);
    },
    [track],
  );

  const solve = useCallback(async () => {
    if (!job) return;
    setBusy(true);
    try {
      await api.review(job.id, patch);
      await pollJob(job.id, setJob);
    } finally {
      setBusy(false);
    }
  }, [job, patch]);

  const result = job?.result ?? null;
  const model = result?.model ?? null;
  const converting =
    !!job && (job.status === "queued" || job.status === "running");

  return (
    <div className="app">
      <header className="appbar">
        <Brand />

        {model && !converting && (
          <nav className="tabs">
            {TABS.map(({ id, label }) => (
              <button
                key={id}
                className={tab === id ? "active" : ""}
                onClick={() => setTab(id)}
              >
                {label}
              </button>
            ))}
          </nav>
        )}

        <div className="bar-right">
          {job && job.status !== "done" && <JobStatus job={job} />}
          {result?.ifc_file && !converting && (
            <a className="primary button" href={api.ifcUrl(job!.id)}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M12 4v11m0 0 4-4m-4 4-4-4"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path d="M5 19h14" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
              Download IFC
            </a>
          )}
          {job && !converting && (
            <button className="ghost" onClick={() => setJob(null)}>
              New plan
            </button>
          )}
        </div>
      </header>

      <div className="stage">
        {!job && (
          <div className="landing">
            <div className="landing-copy fade-in">
              <span className="eyebrow">Floor plan → IFC4 BIM</span>
              <h1>
                Turn any floor plan into a <em>3D building</em>
              </h1>
              <p className="lede">
                Upload a drawing and get back a valid, editable IFC4 model —
                walls, doors, windows, rooms and a roof, at real-world scale.
              </p>
              <ul className="features">
                <li>
                  <b>Walls &amp; openings</b>
                  <span>Doors and windows hosted in their walls</span>
                </li>
                <li>
                  <b>Rooms with areas</b>
                  <span>Named spaces read straight off the drawing</span>
                </li>
                <li>
                  <b>IFC4 export</b>
                  <span>Opens in Revit, ArchiCAD, BlenderBIM and more</span>
                </li>
              </ul>
            </div>
            <div className="landing-upload">
              {health?.capabilities.ocr === false && (
                <div className="notice">
                  <h3>Tesseract OCR is not installed</h3>
                  <p className="small">
                    Without it the drawing&rsquo;s own labels — room names, printed
                    dimensions, door and window tags — are unreadable, so scale,
                    room names and opening types are guessed. Install it, restart
                    the API, then upload. See <code>docs/SETUP.md</code>.
                  </p>
                </div>
              )}
              <UploadPanel onUploaded={onUploaded} health={health} />
            </div>
          </div>
        )}

        {converting && <Converting sourceName={job?.source_name} />}

        {job?.status === "error" && (
          <div className="stage-center">
            <div className="notice" style={{ width: "min(640px, 100%)" }}>
              <h3>Conversion failed</h3>
              <pre>{job.error || result?.error || "Unknown error"}</pre>
              <button onClick={() => setJob(null)} style={{ marginTop: 12 }}>
                Try another plan
              </button>
            </div>
          </div>
        )}

        {model && !converting && tab === "plan" && (
          <div className="split fade-in">
            <div className="plan-side">
              <div className="layer-toggles">
                {(["walls", "openings", "spaces"] as const).map((key) => (
                  <label key={key}>
                    <input
                      type="checkbox"
                      checked={layers[key]}
                      onChange={(event) =>
                        setLayers({ ...layers, [key]: event.target.checked })
                      }
                    />
                    {key}
                  </label>
                ))}
              </div>
              <PlanCanvas
                model={model}
                imageUrl={api.sourceUrl(job!.id)}
                patch={patch}
                selection={selection}
                onSelect={setSelection}
                onPatchChange={setPatch}
                showLayers={layers}
              />
            </div>
            <ReviewPanel
              model={model}
              patch={patch}
              selection={selection}
              onPatchChange={setPatch}
              onSolve={solve}
              onReset={() => setPatch(emptyPatch())}
              busy={busy}
            />
          </div>
        )}

        {model && !converting && tab === "model" && <Viewer3D model={model} />}

      </div>
    </div>
  );
}
