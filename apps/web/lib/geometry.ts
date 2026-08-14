import type { BuildingModel, Opening, Point, Space, Wall } from "./types";

/**
 * The model lives in millimetres with y up; the source image is in pixels with
 * y down. `image_to_model` is the forward transform the server used, so the
 * canvas needs its inverse to draw model geometry back onto the drawing.
 *
 * Doing this from the server's own matrix - rather than re-deriving it from
 * scale and bounds - means the overlay cannot drift out of agreement with the
 * IFC. If they ever disagree, the overlay is wrong in exactly the way the file
 * is, which is what you want when debugging.
 */
export interface Affine {
  a: number;
  b: number;
  c: number;
  d: number;
  tx: number;
  ty: number;
}

export function invertAffine(m: number[]): Affine {
  const [a, b, tx, c, d, ty] = m;
  const det = a * d - b * c;
  if (Math.abs(det) < 1e-12) {
    return { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0 };
  }
  const ia = d / det;
  const ib = -b / det;
  const ic = -c / det;
  const id = a / det;
  return {
    a: ia,
    b: ib,
    c: ic,
    d: id,
    tx: -(ia * tx + ib * ty),
    ty: -(ic * tx + id * ty),
  };
}

export const applyAffine = (m: Affine, p: Point): Point => ({
  x: m.a * p.x + m.b * p.y + m.tx,
  y: m.c * p.x + m.d * p.y + m.ty,
});

export function modelToImage(model: BuildingModel): Affine {
  return invertAffine(model.image_to_model);
}

export function imageToModel(model: BuildingModel): Affine {
  const [a, b, tx, c, d, ty] = model.image_to_model;
  return { a, b, c, d, tx, ty };
}

/* ------------------------------------------------------------------ */
/* Vector helpers                                                      */
/* ------------------------------------------------------------------ */
export const sub = (p: Point, q: Point): Point => ({ x: p.x - q.x, y: p.y - q.y });
export const add = (p: Point, q: Point): Point => ({ x: p.x + q.x, y: p.y + q.y });
export const scale = (p: Point, k: number): Point => ({ x: p.x * k, y: p.y * k });
export const length = (p: Point): number => Math.hypot(p.x, p.y);

export function normalise(p: Point): Point {
  const n = length(p);
  return n < 1e-9 ? { x: 0, y: 0 } : { x: p.x / n, y: p.y / n };
}

export const perp = (p: Point): Point => ({ x: -p.y, y: p.x });

export function wallDirection(wall: Wall): Point {
  return normalise(sub(wall.end, wall.start));
}

export function wallLength(wall: Wall): number {
  return length(sub(wall.end, wall.start));
}

export function openingCentre(model: BuildingModel, opening: Opening): Point | null {
  const wall = model.walls.find((w) => w.id === opening.wall_id);
  if (!wall) return null;
  return add(wall.start, scale(wallDirection(wall), opening.distance_along_mm));
}

export function distanceToSegment(p: Point, a: Point, b: Point): number {
  const ab = sub(b, a);
  const denom = ab.x * ab.x + ab.y * ab.y;
  if (denom < 1e-9) return length(sub(p, a));
  let t = ((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / denom;
  t = Math.max(0, Math.min(1, t));
  return length(sub(p, add(a, scale(ab, t))));
}

export function pointInPolygon(p: Point, poly: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if (a.y > p.y !== b.y > p.y) {
      const x = ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x;
      if (p.x < x) inside = !inside;
    }
  }
  return inside;
}

export function polygonArea(poly: Point[]): number {
  let total = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    total += a.x * b.y - b.x * a.y;
  }
  return Math.abs(total / 2);
}

export function polygonCentroid(poly: Point[]): Point {
  let area = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const cross = a.x * b.y - b.x * a.y;
    area += cross;
    cx += (a.x + b.x) * cross;
    cy += (a.y + b.y) * cross;
  }
  area /= 2;
  if (Math.abs(area) < 1e-9) {
    return {
      x: poly.reduce((s, p) => s + p.x, 0) / poly.length,
      y: poly.reduce((s, p) => s + p.y, 0) / poly.length,
    };
  }
  return { x: cx / (6 * area), y: cy / (6 * area) };
}

export const areaM2 = (space: Space): number => polygonArea(space.polygon) / 1e6;

/** Colour ramp used consistently by the canvas, the 3D view and the lists. */
export function confidenceColour(confidence: number): string {
  if (confidence >= 0.75) return "#22a06b";
  if (confidence >= 0.5) return "#d9820a";
  return "#d64545";
}

export function modelBounds(model: BuildingModel) {
  const points: Point[] = [];
  model.walls.forEach((w) => points.push(w.start, w.end));
  model.spaces.forEach((s) => points.push(...s.polygon));
  if (points.length === 0) return { minX: 0, minY: 0, maxX: 1, maxY: 1 };
  return {
    minX: Math.min(...points.map((p) => p.x)),
    minY: Math.min(...points.map((p) => p.y)),
    maxX: Math.max(...points.map((p) => p.x)),
    maxY: Math.max(...points.map((p) => p.y)),
  };
}
