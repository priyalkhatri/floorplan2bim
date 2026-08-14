/**
 * Mirrors of the Python domain model in `services/cv/src/plan2ifc/domain.py`.
 *
 * These are hand-written rather than generated because the API surface is small
 * and stable, and because a generator would obscure the one thing worth being
 * explicit about: the review patch is the *only* mutable object. Everything else
 * that arrives from the server is read-only, and the editor works by building a
 * patch, never by mutating the model it was handed.
 */

export interface Point {
  x: number;
  y: number;
}

export type ScaleMethod =
  | "user"
  | "dimension_string"
  | "dimension_line"
  | "door_width_prior"
  | "footprint_prior";

export interface ScaleCandidate {
  method: ScaleMethod;
  mm_per_px: number;
  confidence: number;
  support: number;
  detail: string;
}

export interface ScaleEstimate {
  mm_per_px: number;
  method: ScaleMethod;
  confidence: number;
  candidates: ScaleCandidate[];
}

export interface Wall {
  id: string;
  start: Point;
  end: Point;
  thickness_mm: number;
  height_mm: number;
  is_external: boolean;
  confidence: number;
  notes: string[];
  storey_id: string;
}

export type OpeningKind = "door" | "window" | "ventilator" | "opening";

/** Short label and colour for each opening kind, shared by the 2D and 3D views
 *  so a ventilator is the same colour in both. */
export const OPENING_STYLE: Record<
  OpeningKind,
  { short: string; long: string; stroke: string; fill: string; text: string }
> = {
  door: {
    short: "D", long: "Door",
    stroke: "#dc2626", fill: "rgba(220,38,38,0.35)", text: "#b91c1c",
  },
  window: {
    short: "W", long: "Window",
    stroke: "#0284c7", fill: "rgba(2,132,199,0.35)", text: "#0369a1",
  },
  ventilator: {
    short: "V", long: "Ventilator",
    stroke: "#7c3aed", fill: "rgba(124,58,237,0.35)", text: "#6d28d9",
  },
  opening: {
    short: "O", long: "Opening",
    stroke: "#059669", fill: "rgba(5,150,105,0.30)", text: "#047857",
  },
};

export function openingStyle(kind: string) {
  return OPENING_STYLE[(kind as OpeningKind)] ?? OPENING_STYLE.window;
}

export interface Opening {
  id: string;
  wall_id: string;
  kind: OpeningKind;
  distance_along_mm: number;
  width_mm: number;
  height_mm: number;
  sill_mm: number;
  confidence: number;
  notes: string[];
  storey_id: string;
}

export interface Space {
  id: string;
  name: string;
  long_name: string;
  polygon: Point[];
  label_source: string;
  confidence: number;
  ocr_text: string[];
  printed_area_m2: number | null;
  notes: string[];
  storey_id: string;
}

/** A chajja: the projecting sunshade slab over an external opening. Derived from
 *  the opening it shades, never detected independently. */
export interface Covering {
  id: string;
  opening_id: string;
  wall_id: string;
  polygon: Point[];
  /** Underside, above the storey datum - the opening's head height. */
  elevation_mm: number;
  thickness_mm: number;
  notes: string[];
  storey_id: string;
}

/** A flight of stairs, found from the treads the drawing rules across it. */
export interface Stair {
  id: string;
  polygon: Point[];
  tread_count: number;
  /** Tread-to-tread spacing along the direction of travel. */
  going_mm: number;
  /** Storey height divided between the risers. */
  rise_mm: number;
  width_mm: number;
  confidence: number;
  notes: string[];
  storey_id: string;
}

export interface Storey {
  id: string;
  name: string;
  elevation_mm: number;
  height_mm: number;
  /** `"replicated"` means this floor was never drawn: it is a copy of another
   *  plate, and every element on it is an assumption rather than evidence. */
  source: "plate" | "replicated";
  source_page: number | null;
  notes: string[];
}

export interface Diagnostic {
  stage: string;
  code: string;
  severity: "info" | "warn" | "error";
  message: string;
  element_ids: string[];
}

export interface BuildingModel {
  schema_version: 1;
  source_name: string;
  storeys: Storey[];
  /** Always `storeys[0]`, serialised by the API so single-storey callers keep
   *  working. Read `storeys` for anything that has to handle a G+N. */
  storey: Storey;
  scale: ScaleEstimate;
  walls: Wall[];
  openings: Opening[];
  spaces: Space[];
  /** Chajjas. Optional on the wire so an older result still parses. */
  coverings?: Covering[];
  /** Staircases. Optional on the wire so an older result still parses. */
  stairs?: Stair[];
  diagnostics: Diagnostic[];
  image_size_px: [number, number];
  /** Row-major 2x3 affine mapping image px -> model mm. */
  image_to_model: number[];
}

export interface StageReport {
  name: string;
  status: "ok" | "warn" | "error" | "skipped";
  duration_ms: number;
  notes: string[];
  warnings: string[];
  error: string | null;
}

export interface ValidationCheck {
  name: string;
  status: "pass" | "warn" | "fail";
  value: number | null;
  target: string;
  message: string;
  element_ids: string[];
}

export interface ValidationReport {
  status: "pass" | "warn" | "fail";
  score: number;
  checks: ValidationCheck[];
  entity_counts: Record<string, number>;
  summary: { passed: number; warnings: number; failures: number };
}

export interface ReviewItem {
  kind: "scale" | "wall" | "opening" | "space" | "storey";
  severity: "high" | "medium" | "low";
  message: string;
  element_ids: string[];
}

export interface ConversionResult {
  ok: boolean;
  error: string | null;
  total_ms: number;
  settings_fingerprint: string;
  stages: StageReport[];
  validation: ValidationReport | null;
  ifc_file: string | null;
  debug_images: string[];
  model: BuildingModel | null;
  review: { needs_attention: ReviewItem[]; count: number } | null;
}

export interface Job {
  id: string;
  status: "queued" | "running" | "done" | "error";
  stage: string;
  source_name: string;
  created_at: string;
  updated_at: string;
  duration_ms: number;
  settings_fingerprint: string;
  error: string | null;
  revision: number;
  result?: ConversionResult | null;
  patch?: ReviewPatch;
}

/* ------------------------------------------------------------------ */
/* The review patch - the only thing the client mutates.               */
/* ------------------------------------------------------------------ */
export interface WallEdit {
  deleted?: boolean;
  start?: Point;
  end?: Point;
  thickness_mm?: number;
  height_mm?: number;
  is_external?: boolean;
}

export interface NewWall {
  id: string;
  start: Point;
  end: Point;
  thickness_mm: number;
  height_mm?: number;
}

export interface OpeningEdit {
  deleted?: boolean;
  kind?: OpeningKind;
  width_mm?: number;
  height_mm?: number;
  sill_mm?: number;
  distance_along_mm?: number;
}

export interface SpaceEdit {
  deleted?: boolean;
  name?: string;
}

export interface ReviewPatch {
  scale_mm_per_px?: number;
  storey_height_mm?: number;
  default_wall_height_mm?: number;
  /** How many floors. Never inferred from the drawing - a plan cannot say how
   *  many times it repeats. Above 1, the drawn plate is copied upwards and
   *  every copied element is marked as an assumption. */
  storey_count?: number;
  /** Storey datum spacing. Defaults to `storey_height_mm`; differs from it by
   *  the slab thickness on a real project. */
  floor_to_floor_height_mm?: number;
  walls: Record<string, WallEdit>;
  new_walls: NewWall[];
  openings: Record<string, OpeningEdit>;
  spaces: Record<string, SpaceEdit>;
}

export const emptyPatch = (): ReviewPatch => ({
  walls: {},
  new_walls: [],
  openings: {},
  spaces: {},
});

export const patchIsEmpty = (patch: ReviewPatch): boolean =>
  !patch.scale_mm_per_px &&
  !patch.storey_height_mm &&
  !patch.default_wall_height_mm &&
  // A count of 1 is the default, not an edit.
  !((patch.storey_count ?? 1) > 1) &&
  !patch.floor_to_floor_height_mm &&
  Object.keys(patch.walls).length === 0 &&
  patch.new_walls.length === 0 &&
  Object.keys(patch.openings).length === 0 &&
  Object.keys(patch.spaces).length === 0;

export const patchEditCount = (patch: ReviewPatch): number =>
  Object.keys(patch.walls).length +
  patch.new_walls.length +
  Object.keys(patch.openings).length +
  Object.keys(patch.spaces).length +
  (patch.scale_mm_per_px ? 1 : 0) +
  (patch.storey_height_mm ? 1 : 0) +
  ((patch.storey_count ?? 1) > 1 ? 1 : 0);

export interface Health {
  status: string;
  version: string;
  settings_fingerprint: string;
  capabilities: Record<string, boolean>;
  limits: { max_upload_mb: number; accepted: string[] };
}

/** Selection in the review canvas. */
export type Selection =
  | { kind: "wall"; id: string }
  | { kind: "opening"; id: string }
  | { kind: "space"; id: string }
  | null;
