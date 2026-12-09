"use client";

/**
 * The screen shown while a conversion runs: the file name, an elapsed clock
 * and a progress bar that saturates below 100% until the job actually lands.
 * Deliberately still - no decorative animation.
 */

import { useEffect, useRef, useState } from "react";

/** Typical end-to-end conversion. Only shapes the curve, never claims done. */
const EXPECTED_MS = 24_000;

export default function Converting({ sourceName }: { sourceName?: string }) {
  const started = useRef(Date.now());
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setElapsed(Date.now() - started.current), 100);
    return () => clearInterval(id);
  }, []);

  const progress = Math.min(0.96, 1 - Math.exp(-elapsed / (EXPECTED_MS * 0.42)));

  return (
    <div className="converting fade-in">
      <div className="converting-card">
        <div className="converting-icon" aria-hidden="true">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
            <path
              d="M4 10.5 12 4l8 6.5V19a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1z"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinejoin="round"
            />
            <path d="M12 12v8M4 15.5h16" stroke="currentColor" strokeWidth="1.4" />
          </svg>
        </div>
        <h2>Building your 3D model</h2>
        <p className="sub">
          {sourceName && <span className="file-name">{sourceName}</span>}
          <span className="mono">{(elapsed / 1000).toFixed(1)}s</span>
        </p>
        <div className="progress" role="progressbar" aria-valuenow={Math.round(progress * 100)}>
          <i style={{ width: `${progress * 100}%` }} />
        </div>
        <p className="hint">This usually takes under half a minute.</p>
      </div>
    </div>
  );
}
