"use client";

/**
 * The inspector beside the drawing: pick something, fix it, re-solve.
 *
 * Edits build a patch and never touch the model — the model is re-derived
 * server-side from source + patch, so corrections survive a re-run with an
 * improved detector.
 *
 * Scale and storey count are real inputs to that patch but they are not what a
 * user is looking at this screen for, so they sit collapsed under "Advanced"
 * rather than occupying the top of the panel.
 */

import type {
  BuildingModel,
  ReviewPatch,
  Selection,
} from "../lib/types";
import { areaM2, wallLength } from "../lib/geometry";
import { patchEditCount } from "../lib/types";

interface Props {
  model: BuildingModel;
  patch: ReviewPatch;
  selection: Selection;
  onPatchChange: (patch: ReviewPatch) => void;
  onSolve: () => void;
  onReset: () => void;
  busy: boolean;
}

export default function ReviewPanel({
  model,
  patch,
  selection,
  onPatchChange,
  onSolve,
  onReset,
  busy,
}: Props) {
  const edits = patchEditCount(patch);

  return (
    <aside className="panel">
      <section style={{ border: "none", paddingBottom: 0, marginBottom: 0 }}>
        <h3>Selected</h3>
        {!selection && (
          <p className="empty-hint">
            Click a wall, opening or room on the drawing to edit it.
          </p>
        )}
        {selection?.kind === "wall" && (
          <WallEditor
            model={model}
            id={selection.id}
            patch={patch}
            onPatchChange={onPatchChange}
          />
        )}
        {selection?.kind === "opening" && (
          <OpeningEditor
            model={model}
            id={selection.id}
            patch={patch}
            onPatchChange={onPatchChange}
          />
        )}
        {selection?.kind === "space" && (
          <SpaceEditor
            model={model}
            id={selection.id}
            patch={patch}
            onPatchChange={onPatchChange}
          />
        )}
      </section>

      <div className="spacer" />

      <Advanced model={model} patch={patch} onPatchChange={onPatchChange} />

      <div className="actions">
        <button className="primary" onClick={onSolve} disabled={busy}>
          {busy
            ? "Solving…"
            : edits > 0
              ? `Apply ${edits} change${edits === 1 ? "" : "s"}`
              : "Re-solve"}
        </button>
        {edits > 0 && (
          <button className="ghost" onClick={onReset} disabled={busy}>
            Discard changes
          </button>
        )}
      </div>
    </aside>
  );
}

/* ------------------------------------------------------------------ *
 * Advanced: scale and storey count.
 *
 * Both are collapsed because both are usually right and neither is worth
 * screen space by default — but neither can be dropped. Every dimension in
 * the IFC is scale times pixels, and a plan cannot say how many times it
 * repeats, so a G+3 is only ever reachable by saying so here.
 * ------------------------------------------------------------------ */
function Advanced({
  model,
  patch,
  onPatchChange,
}: {
  model: BuildingModel;
  patch: ReviewPatch;
  onPatchChange: (patch: ReviewPatch) => void;
}) {
  const storeys = model.storeys ?? [model.storey];
  const multiPlate = storeys.filter((s) => s.source === "plate").length > 1;
  const count = patch.storey_count ?? storeys.length;
  const floorToFloor =
    patch.floor_to_floor_height_mm ?? Math.round(storeys[0]?.height_mm ?? 3048);

  return (
    <details className="editor" style={{ marginBottom: 16 }}>
      <summary className="small muted" style={{ cursor: "pointer" }}>
        Advanced — scale &amp; storeys
      </summary>

      <label>
        Scale (mm / px)
        <input
          type="number"
          step="0.01"
          min="0.05"
          value={patch.scale_mm_per_px ?? model.scale.mm_per_px}
          onChange={(event) => {
            const value = parseFloat(event.target.value);
            if (Number.isFinite(value) && value > 0) {
              onPatchChange({ ...patch, scale_mm_per_px: value });
            }
          }}
        />
      </label>

      {multiPlate ? (
        <p className="small muted" style={{ marginTop: 12 }}>
          {storeys.length} floors were drawn in this file, so they are read
          rather than assumed.
        </p>
      ) : (
        <>
          <label>
            Storeys
            <input
              type="number"
              step="1"
              min="1"
              max="40"
              value={count}
              onChange={(event) => {
                const value = parseInt(event.target.value, 10);
                if (!Number.isFinite(value)) return;
                const clamped = Math.max(1, Math.min(40, Math.round(value)));
                onPatchChange({
                  ...patch,
                  storey_count: clamped === 1 ? undefined : clamped,
                });
              }}
            />
          </label>
          {count > 1 && (
            <>
              <label>
                Floor to floor (mm)
                <input
                  type="number"
                  step="50"
                  min="1800"
                  value={floorToFloor}
                  onChange={(event) =>
                    onPatchChange({
                      ...patch,
                      floor_to_floor_height_mm:
                        parseFloat(event.target.value) || undefined,
                    })
                  }
                />
              </label>
              <p className="small warn" style={{ marginTop: 8 }}>
                {count - 1} of {count} floors will be copies of this one.
              </p>
            </>
          )}
        </>
      )}
    </details>
  );
}

/* ------------------------------------------------------------------ */
function WallEditor({
  model,
  id,
  patch,
  onPatchChange,
}: {
  model: BuildingModel;
  id: string;
  patch: ReviewPatch;
  onPatchChange: (patch: ReviewPatch) => void;
}) {
  const wall = model.walls.find((w) => w.id === id);
  if (!wall) return <p className="muted small">Wall no longer exists.</p>;
  const edit = patch.walls[id] ?? {};
  const update = (changes: Partial<typeof edit>) =>
    onPatchChange({
      ...patch,
      walls: { ...patch.walls, [id]: { ...edit, ...changes } },
    });

  return (
    <div className="editor">
      <div className="chip-row">
        <span className="chip">{wall.is_external ? "external" : "internal"}</span>
        <span className="chip">{(wallLength(wall) / 1000).toFixed(2)} m</span>
        <span className="chip">{(wall.confidence * 100).toFixed(0)}%</span>
      </div>
      <label>
        Thickness (mm)
        <input
          type="number"
          step="5"
          value={edit.thickness_mm ?? wall.thickness_mm}
          onChange={(event) =>
            update({ thickness_mm: parseFloat(event.target.value) })
          }
        />
      </label>
      <label>
        Height (mm)
        <input
          type="number"
          step="50"
          value={edit.height_mm ?? wall.height_mm}
          onChange={(event) => update({ height_mm: parseFloat(event.target.value) })}
        />
      </label>
      <label className="checkbox">
        <input
          type="checkbox"
          checked={edit.is_external ?? wall.is_external}
          onChange={(event) => update({ is_external: event.target.checked })}
        />
        External wall
      </label>
      <button
        className="danger"
        onClick={() => update({ deleted: !(edit.deleted ?? false) })}
      >
        {edit.deleted ? "Restore wall" : "Delete wall"}
      </button>
      <p className="small muted" style={{ marginTop: 10 }}>
        Drag either endpoint on the drawing to move it — endpoints snap to
        other walls so corners stay welded.
      </p>
    </div>
  );
}

function OpeningEditor({
  model,
  id,
  patch,
  onPatchChange,
}: {
  model: BuildingModel;
  id: string;
  patch: ReviewPatch;
  onPatchChange: (patch: ReviewPatch) => void;
}) {
  const opening = model.openings.find((o) => o.id === id);
  if (!opening) return <p className="muted small">Opening no longer exists.</p>;
  const edit = patch.openings[id] ?? {};
  const update = (changes: Partial<typeof edit>) =>
    onPatchChange({
      ...patch,
      openings: { ...patch.openings, [id]: { ...edit, ...changes } },
    });
  const kind = edit.kind ?? opening.kind;

  return (
    <div className="editor">
      <div className="chip-row">
        <span className="chip">{(opening.confidence * 100).toFixed(0)}%</span>
        {opening.notes.slice(0, 2).map((note) => (
          <span key={note} className="chip">
            {note}
          </span>
        ))}
      </div>
      <div className="segmented">
        {(
          [
            { k: "door", label: "Door", height_mm: 2100, sill_mm: 0 },
            { k: "window", label: "Window", height_mm: 1200, sill_mm: 900 },
            { k: "ventilator", label: "Vent", height_mm: 450, sill_mm: 1950 },
            { k: "opening", label: "Open", height_mm: 2100, sill_mm: 0 },
          ] as const
        ).map(({ k, label, height_mm, sill_mm }) => (
          <button
            key={k}
            className={kind === k ? "active" : ""}
            onClick={() => update({ kind: k, height_mm, sill_mm })}
          >
            {label}
          </button>
        ))}
      </div>
      <label>
        Width (mm)
        <input
          type="number"
          step="25"
          value={edit.width_mm ?? opening.width_mm}
          onChange={(event) => update({ width_mm: parseFloat(event.target.value) })}
        />
      </label>
      <label>
        Height (mm)
        <input
          type="number"
          step="25"
          value={edit.height_mm ?? opening.height_mm}
          onChange={(event) => update({ height_mm: parseFloat(event.target.value) })}
        />
      </label>
      <label>
        Sill height (mm)
        <input
          type="number"
          step="25"
          value={edit.sill_mm ?? opening.sill_mm}
          onChange={(event) => update({ sill_mm: parseFloat(event.target.value) })}
        />
      </label>
      <button
        className="danger"
        onClick={() => update({ deleted: !(edit.deleted ?? false) })}
      >
        {edit.deleted ? "Restore opening" : "Delete opening"}
      </button>
    </div>
  );
}

function SpaceEditor({
  model,
  id,
  patch,
  onPatchChange,
}: {
  model: BuildingModel;
  id: string;
  patch: ReviewPatch;
  onPatchChange: (patch: ReviewPatch) => void;
}) {
  const space = model.spaces.find((s) => s.id === id);
  if (!space) return <p className="muted small">Room no longer exists.</p>;
  const edit = patch.spaces[id] ?? {};
  const update = (changes: Partial<typeof edit>) =>
    onPatchChange({
      ...patch,
      spaces: { ...patch.spaces, [id]: { ...edit, ...changes } },
    });

  const common = [
    "Master Bedroom",
    "Bedroom",
    "Living Room",
    "Dining",
    "Kitchen",
    "Toilet",
    "Balcony",
    "Passage",
    "Pooja Room",
    "Utility",
    "Store",
    "Study",
  ];

  return (
    <div className="editor">
      <div className="chip-row">
        <span className="chip">{areaM2(space).toFixed(2)} m²</span>
        {space.printed_area_m2 && (
          <span className="chip">drawn {space.printed_area_m2.toFixed(2)} m²</span>
        )}
        <span className="chip">{space.label_source.replace(/_/g, " ")}</span>
      </div>
      <label>
        Name
        <input
          type="text"
          value={edit.name ?? space.name}
          onChange={(event) => update({ name: event.target.value })}
          list="room-names"
        />
      </label>
      <datalist id="room-names">
        {common.map((name) => (
          <option key={name} value={name} />
        ))}
      </datalist>
      {space.ocr_text.length > 0 && (
        <p className="small muted" style={{ marginTop: 10 }}>
          Read: {space.ocr_text.join(", ")}
        </p>
      )}
      <button
        className="danger"
        onClick={() => update({ deleted: !(edit.deleted ?? false) })}
      >
        {edit.deleted ? "Restore room" : "Delete room"}
      </button>
    </div>
  );
}
