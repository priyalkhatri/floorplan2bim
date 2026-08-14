"use client";

/**
 * The screen shown while a conversion runs.
 *
 * The API reports one coarse stage ("ingest") and then "complete", so there is
 * no honest per-stage feed to render. What it *does* have is a stable ordering
 * of work and a typical duration, so this shows the real phase names on an
 * elapsed-time curve that saturates: it never claims to be finished, the last
 * phase stays in progress until the job actually lands, and the elapsed clock
 * next to it is the one number that is always true.
 */

import { useEffect, useRef, useState } from "react";

const PHASES = [
  "Reading the drawing",
  "Erasing text and noise",
  "Tracing walls",
  "Finding doors and windows",
  "Naming rooms",
  "Locking the scale",
  "Writing the IFC model",
];

/** Typical end-to-end conversion. Only used to shape the curve, never to claim
 *  completion — progress saturates below 100% until the job reports done. */
const EXPECTED_MS = 24_000;

export default function Converting({ sourceName }: { sourceName?: string }) {
  const started = useRef(Date.now());
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setElapsed(Date.now() - started.current), 100);
    return () => clearInterval(id);
  }, []);

  const progress = Math.min(0.96, 1 - Math.exp(-elapsed / (EXPECTED_MS * 0.42)));
  const current = Math.min(PHASES.length - 1, Math.floor(progress * PHASES.length));

  return (
    <div className="converting fade-in">
      <div className="converting-inner">
        <Blueprint />
        <h2>Building your model</h2>
        <p className="sub">
          {sourceName ? `${sourceName} · ` : ""}
          <span className="mono">{(elapsed / 1000).toFixed(1)}s</span>
        </p>

        <div className="progress">
          <i style={{ width: `${progress * 100}%` }} />
        </div>

        <ol className="steps">
          {PHASES.map((phase, i) => (
            <li
              key={phase}
              className={i < current ? "done" : i === current ? "active" : ""}
            >
              <span className="step-dot">{i < current ? "✓" : ""}</span>
              {phase}
              {i === current && <span className="step-time">working…</span>}
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}

/** A plan that draws itself: perimeter, partitions, a door swing. */
function Blueprint() {
  const strokes: { d: string; len: number; delay: number }[] = [
    { d: "M18 26 H172 V164 H18 Z", len: 584, delay: 0 },
    { d: "M96 26 V104", len: 78, delay: 0.5 },
    { d: "M96 104 H172", len: 76, delay: 0.8 },
    { d: "M18 118 H96", len: 78, delay: 1.05 },
    { d: "M52 164 A26 26 0 0 0 78 138", len: 41, delay: 1.35 },
    { d: "M120 26 V38 M140 26 V38", len: 24, delay: 1.55 },
  ];

  return (
    <svg className="blueprint" viewBox="0 0 190 190" aria-hidden="true">
      <rect className="bp-fill" x="18" y="26" width="154" height="138" rx="3" />
      {strokes.map((stroke, i) => (
        <path
          key={i}
          className="bp-line"
          d={stroke.d}
          style={
            {
              "--len": stroke.len,
              animationDelay: `${stroke.delay}s`,
            } as React.CSSProperties
          }
        />
      ))}
      <circle className="bp-dot" cx="18" cy="26" r="3" />
      <circle className="bp-dot" cx="172" cy="164" r="3" style={{ animationDelay: "0.4s" }} />
      <circle className="bp-dot" cx="172" cy="26" r="3" style={{ animationDelay: "0.8s" }} />
      <circle className="bp-dot" cx="18" cy="164" r="3" style={{ animationDelay: "1.2s" }} />
    </svg>
  );
}
