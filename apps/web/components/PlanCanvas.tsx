"use client";

/**
 * The confirm gate: detected geometry drawn over the original drawing, with
 * direct manipulation.
 *
 * Interaction model, and why it is this one:
 *
 * - **The drawing is always visible underneath.** The user's job here is to
 *   compare our answer against the source, so anything that hides the source
 *   defeats the purpose. Overlays are translucent and toggleable.
 * - **Colour encodes confidence, not type.** Amber and red are the things worth
 *   looking at. A user who only fixes the coloured items has done the review.
 * - **Dragging a wall endpoint edits a patch, never the model.** The model is
 *   re-derived server-side from source + patch, so edits survive a re-run with
 *   an improved detector.
 * - **Endpoints snap to other endpoints** while dragging. A human cannot place a
 *   corner to the pixel, and an un-snapped correction would reintroduce exactly
 *   the gaps the topology stage worked to remove.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  BuildingModel,
  Point,
  ReviewPatch,
  Selection,
  Wall,
} from "../lib/types";
import { openingStyle } from "../lib/types";
import {
  add,
  applyAffine,
  confidenceColour,
  distanceToSegment,
  imageToModel,
  length,
  modelToImage,
  openingCentre,
  perp,
  pointInPolygon,
  polygonCentroid,
  scale as scaleVec,
  sub,
  wallDirection,
  wallLength,
  areaM2,
} from "../lib/geometry";

interface Props {
  model: BuildingModel;
  imageUrl: string;
  patch: ReviewPatch;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  onPatchChange: (patch: ReviewPatch) => void;
  showLayers: { walls: boolean; openings: boolean; spaces: boolean };
}

type Drag = {
  wallId: string;
  handle: "start" | "end";
} | null;

/** Snap radius for endpoint welding while dragging, in millimetres. */
const SNAP_MM = 250;

export default function PlanCanvas({
  model,
  imageUrl,
  patch,
  selection,
  onSelect,
  onPatchChange,
  showLayers,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [imageState, setImageState] = useState<"loading" | "ready" | "error">(
    "loading",
  );
  const [viewScale, setViewScale] = useState(1);
  const [drag, setDrag] = useState<Drag>(null);
  const [hover, setHover] = useState<string | null>(null);

  const toImage = useMemo(() => modelToImage(model), [model]);
  const toModel = useMemo(() => imageToModel(model), [model]);

  /** Walls with any pending edits applied, so the canvas shows the user's work. */
  const walls: Wall[] = useMemo(
    () =>
      model.walls
        .filter((w) => !patch.walls[w.id]?.deleted)
        .map((w) => {
          const edit = patch.walls[w.id];
          if (!edit) return w;
          return {
            ...w,
            start: edit.start ?? w.start,
            end: edit.end ?? w.end,
            thickness_mm: edit.thickness_mm ?? w.thickness_mm,
            confidence: 1,
          };
        }),
    [model.walls, patch.walls],
  );

  useEffect(() => {
    setImageState("loading");
    const img = new Image();
    // Deliberately NOT crossOrigin="anonymous". We only ever *draw* the image
    // to the canvas, never read pixels back, so the canvas does not need to stay
    // untainted - and requesting CORS made the load fail outright whenever the
    // API origin did not exactly match the configured allow-list. The symptom
    // was the worst kind: the canvas sat on "Loading drawing..." forever, with
    // no error, and because every overlay draw is gated on the image being
    // present, the walls, rooms and room labels never appeared either.
    img.onload = () => {
      setImage(img);
      setImageState("ready");
    };
    img.onerror = () => setImageState("error");
    img.src = imageUrl;
    return () => {
      img.onload = null;
      img.onerror = null;
    };
  }, [imageUrl]);

  useEffect(() => {
    const resize = () => {
      if (!containerRef.current) return;
      const width = containerRef.current.clientWidth;
      setViewScale(image ? width / image.width : width / (model.image_size_px[0] || width));
    };
    resize();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, [image, model.image_size_px]);

  /* ---------------------------------------------------------------- */
  /* Coordinate conversion                                             */
  /* ---------------------------------------------------------------- */
  const modelToCanvas = useCallback(
    (p: Point): Point => {
      const img = applyAffine(toImage, p);
      return { x: img.x * viewScale, y: img.y * viewScale };
    },
    [toImage, viewScale],
  );

  const canvasToModel = useCallback(
    (p: Point): Point =>
      applyAffine(toModel, { x: p.x / viewScale, y: p.y / viewScale }),
    [toModel, viewScale],
  );

  /* ---------------------------------------------------------------- */
  /* Drawing                                                           */
  /* ---------------------------------------------------------------- */
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || imageState === "loading") return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Fall back to the model's own page size when the source image could not be
    // fetched. The detected geometry is still worth showing - a review gate that
    // renders nothing because one image 404'd is useless, and the geometry is
    // the part the user is here to check.
    const sourceWidth = image ? image.width : model.image_size_px[0] || 1000;
    const sourceHeight = image ? image.height : model.image_size_px[1] || 1000;

    const dpr = window.devicePixelRatio || 1;
    const width = sourceWidth * viewScale;
    const height = sourceHeight * viewScale;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.clearRect(0, 0, width, height);
    if (image) {
      ctx.drawImage(image, 0, 0, width, height);
      // Wash the drawing back so the overlay reads clearly without hiding it.
      ctx.fillStyle = "rgba(255,255,255,0.45)";
    } else {
      ctx.fillStyle = "#ffffff";
    }
    ctx.fillRect(0, 0, width, height);

    if (showLayers.spaces) {
      model.spaces
        .filter((s) => !patch.spaces[s.id]?.deleted)
        .forEach((space, index) => {
          const pts = space.polygon.map(modelToCanvas);
          if (pts.length < 3) return;
          const selected =
            selection?.kind === "space" && selection.id === space.id;
          ctx.beginPath();
          ctx.moveTo(pts[0].x, pts[0].y);
          pts.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
          ctx.closePath();
          ctx.fillStyle = `hsla(${(index * 137.5) % 360}, 65%, 62%, ${selected ? 0.4 : 0.18})`;
          ctx.fill();
          ctx.strokeStyle = selected ? "#1d4ed8" : "rgba(120,80,180,0.75)";
          ctx.lineWidth = selected ? 2.5 : 1.2;
          ctx.stroke();

          const centre = modelToCanvas(polygonCentroid(space.polygon));
          const name = patch.spaces[space.id]?.name ?? space.name;
          label(
            ctx,
            `${name}  ${areaM2(space).toFixed(1)} m²`,
            centre.x,
            centre.y,
            space.confidence < 0.5 ? "#b45309" : "#1f2937",
          );
        });
    }

    // Staircases. Drawn under the walls, because a stair's footprint is bounded
    // by them and an overlay that covered them would hide the thing being
    // checked. Shown on the walls layer rather than a fourth toggle: a stair is
    // structure, and it is the element whose *absence* is hardest to notice.
    if (showLayers.walls) {
      (model.stairs ?? []).forEach((stair) => {
        const pts = stair.polygon.map(modelToCanvas);
        if (pts.length < 3) return;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        pts.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
        ctx.closePath();
        ctx.fillStyle = "rgba(100,116,139,0.20)";
        ctx.fill();
        ctx.strokeStyle = "#475569";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([6, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
        const centre = modelToCanvas(polygonCentroid(stair.polygon));
        label(ctx, `Stair  ${stair.tread_count}R`, centre.x, centre.y, "#334155");
      });
    }

    if (showLayers.walls) {
      walls.forEach((wall) => {
        const a = modelToCanvas(wall.start);
        const b = modelToCanvas(wall.end);
        const selected = selection?.kind === "wall" && selection.id === wall.id;
        const hovered = hover === wall.id;
        const thicknessPx =
          Math.max(2, wall.thickness_mm / model.scale.mm_per_px) * viewScale;

        ctx.strokeStyle = confidenceColour(wall.confidence);
        ctx.globalAlpha = 0.28;
        ctx.lineWidth = thicknessPx;
        ctx.lineCap = "butt";
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        ctx.globalAlpha = 1;
        ctx.lineWidth = selected ? 3.5 : hovered ? 3 : 2;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        if (selected) {
          [a, b].forEach((p) => {
            ctx.fillStyle = "#1d4ed8";
            ctx.beginPath();
            ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "#fff";
            ctx.lineWidth = 2;
            ctx.stroke();
          });
        }
      });
    }

    if (showLayers.openings) {
      model.openings
        .filter((o) => !patch.openings[o.id]?.deleted)
        .forEach((opening) => {
          const centre = openingCentre(model, opening);
          if (!centre) return;
          const wall = model.walls.find((w) => w.id === opening.wall_id);
          if (!wall) return;
          const kind = patch.openings[opening.id]?.kind ?? opening.kind;
          const width = patch.openings[opening.id]?.width_mm ?? opening.width_mm;
          const dir = wallDirection(wall);
          const n = perp(dir);
          const half = width / 2;
          const t = Math.max(wall.thickness_mm / 2, 60);
          const corners = [
            add(add(centre, scaleVec(dir, half)), scaleVec(n, t)),
            add(add(centre, scaleVec(dir, half)), scaleVec(n, -t)),
            add(add(centre, scaleVec(dir, -half)), scaleVec(n, -t)),
            add(add(centre, scaleVec(dir, -half)), scaleVec(n, t)),
          ].map(modelToCanvas);

          const selected =
            selection?.kind === "opening" && selection.id === opening.id;
          ctx.beginPath();
          ctx.moveTo(corners[0].x, corners[0].y);
          corners.slice(1).forEach((p) => ctx.lineTo(p.x, p.y));
          ctx.closePath();
          const style = openingStyle(kind);
          ctx.fillStyle = style.fill;
          ctx.fill();
          ctx.strokeStyle = style.stroke;
          ctx.lineWidth = selected ? 3 : opening.confidence < 0.55 ? 2.5 : 1.5;
          if (opening.confidence < 0.55) ctx.setLineDash([5, 3]);
          ctx.stroke();
          ctx.setLineDash([]);

          // Tag every opening with its type and width. Without it the overlay
          // shows coloured boxes and the user has to remember which colour is a
          // door - and the width is the number they are most likely to want to
          // correct.
          //
          // When the drawing printed a label for this opening we show *that*
          // rather than our own abbreviation, so the overlay can be checked
          // against the paper drawing symbol by symbol.
          const printed = opening.notes
            ?.find((n) => n.startsWith("tag="))
            ?.slice(4);
          const tag = modelToCanvas(centre);
          label(
            ctx,
            `${printed || style.short} ${Math.round(width)}`,
            tag.x,
            tag.y - 6,
            style.text,
          );
        });
    }
    ctx.globalAlpha = 1;
  }, [
    image,
    imageState,
    viewScale,
    model,
    walls,
    patch,
    selection,
    hover,
    showLayers,
    modelToCanvas,
  ]);

  /* ---------------------------------------------------------------- */
  /* Hit testing and interaction                                       */
  /* ---------------------------------------------------------------- */
  const positionOf = (event: React.MouseEvent): Point => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };

  const hitTest = (canvasPoint: Point): Selection => {
    const modelPoint = canvasToModel(canvasPoint);
    const tolerance = 12 / viewScale * model.scale.mm_per_px;

    for (const opening of model.openings) {
      const centre = openingCentre(model, opening);
      if (centre && length(sub(modelPoint, centre)) < Math.max(opening.width_mm / 2, tolerance)) {
        return { kind: "opening", id: opening.id };
      }
    }
    let best: { id: string; distance: number } | null = null;
    for (const wall of walls) {
      const distance = distanceToSegment(modelPoint, wall.start, wall.end);
      if (distance < tolerance && (!best || distance < best.distance)) {
        best = { id: wall.id, distance };
      }
    }
    if (best) return { kind: "wall", id: best.id };

    for (const space of model.spaces) {
      if (pointInPolygon(modelPoint, space.polygon)) {
        return { kind: "space", id: space.id };
      }
    }
    return null;
  };

  const handleMouseDown = (event: React.MouseEvent) => {
    const position = positionOf(event);
    if (selection?.kind === "wall") {
      const wall = walls.find((w) => w.id === selection.id);
      if (wall) {
        const a = modelToCanvas(wall.start);
        const b = modelToCanvas(wall.end);
        if (length(sub(position, a)) < 10) {
          setDrag({ wallId: wall.id, handle: "start" });
          return;
        }
        if (length(sub(position, b)) < 10) {
          setDrag({ wallId: wall.id, handle: "end" });
          return;
        }
      }
    }
    onSelect(hitTest(position));
  };

  const handleMouseMove = (event: React.MouseEvent) => {
    const position = positionOf(event);
    if (!drag) {
      const hit = hitTest(position);
      setHover(hit?.kind === "wall" ? hit.id : null);
      return;
    }

    let target = canvasToModel(position);
    // Snap to any other wall endpoint so a hand-placed corner still welds.
    let bestDistance = SNAP_MM;
    for (const other of walls) {
      if (other.id === drag.wallId) continue;
      for (const candidate of [other.start, other.end]) {
        const distance = length(sub(target, candidate));
        if (distance < bestDistance) {
          bestDistance = distance;
          target = candidate;
        }
      }
    }

    const existing = patch.walls[drag.wallId] ?? {};
    onPatchChange({
      ...patch,
      walls: {
        ...patch.walls,
        [drag.wallId]: { ...existing, [drag.handle]: target },
      },
    });
  };

  const handleMouseUp = () => setDrag(null);

  return (
    <div ref={containerRef} className="canvas-wrap">
      <canvas
        ref={canvasRef}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        style={{ cursor: drag ? "grabbing" : hover ? "pointer" : "crosshair" }}
      />
      {imageState === "loading" && <p className="muted">Loading drawing…</p>}
      {imageState === "error" && (
        <p className="warn small canvas-note">
          The source drawing could not be loaded, so the detected geometry is
          shown on a blank sheet. Check that the API is reachable at{" "}
          <code>{new URL(imageUrl).origin}</code>.
        </p>
      )}
    </div>
  );
}

function label(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  colour: string,
) {
  ctx.font = "600 12px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(255,255,255,0.9)";
  ctx.strokeText(text, x, y);
  ctx.fillStyle = colour;
  ctx.fillText(text, x, y);
  ctx.textAlign = "left";
}
