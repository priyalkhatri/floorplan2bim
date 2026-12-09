"use client";

/**
 * Three.js preview of the extruded model.
 *
 * This is a *preview*, not the deliverable - the deliverable is the IFC. Its job
 * is to answer "does this look like a building?" in one glance, which catches a
 * class of error no 2D overlay shows: a wall with the wrong height, an opening
 * that punched through the wrong face, a room whose polygon is inside-out.
 *
 * Geometry is built with the same semantics as the IFC writer (walls extruded
 * from a centreline with thickness; openings subtracted as voids by splitting
 * the wall into segments rather than doing CSG, which is far cheaper and visually
 * identical for rectangular openings).
 */

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { BuildingModel, Opening, Point, Wall } from "../lib/types";
import {
  distanceToSegment,
  modelBounds,
  pointInPolygon,
  polygonArea,
  polygonCentroid,
  wallDirection,
  wallLength,
} from "../lib/geometry";

interface Props {
  model: BuildingModel;
}

type ViewPreset = "iso" | "top" | "front";

/** Studio backdrop: a neutral warm-grey gradient. Its bottom colour is also
 *  the fog colour, so the ground fades into it without a visible edge. */
const HORIZON = 0xd8d4cd;

function makeBackdrop(): THREE.Texture {
  const canvas = document.createElement("canvas");
  canvas.width = 2;
  canvas.height = 256;
  const c = canvas.getContext("2d")!;
  const gradient = c.createLinearGradient(0, 0, 0, 256);
  gradient.addColorStop(0, "#f4f2ee");
  gradient.addColorStop(0.6, "#e3e0da");
  gradient.addColorStop(1, "#d8d4cd");
  c.fillStyle = gradient;
  c.fillRect(0, 0, 2, 256);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/** Small deterministic PRNG so textures look the same on every load. */
function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function finishTexture(canvas: HTMLCanvasElement): THREE.CanvasTexture {
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

/**
 * A seamless plaster / concrete surface: a base colour, soft tonal blotches
 * and fine grain. Flat colour reads as plastic; this reads as a material.
 */
function makeSurfaceTexture(
  base: string,
  { grain, blotch, seed }: { grain: number; blotch: number; seed: number },
): THREE.CanvasTexture {
  const size = 256;
  const random = rng(seed);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const c = canvas.getContext("2d")!;
  c.fillStyle = base;
  c.fillRect(0, 0, size, size);

  // Blotches, drawn at every wrap offset so the tile repeats seamlessly.
  for (let n = 0; n < 34; n++) {
    const x = random() * size;
    const y = random() * size;
    const r = 18 + random() * 60;
    const dark = random() < 0.55;
    const alpha = blotch * (0.4 + random() * 0.6);
    for (const dx of [-size, 0, size])
      for (const dy of [-size, 0, size]) {
        const g = c.createRadialGradient(x + dx, y + dy, 0, x + dx, y + dy, r);
        const tone = dark ? "0,0,0" : "255,255,255";
        g.addColorStop(0, `rgba(${tone},${alpha})`);
        g.addColorStop(1, `rgba(${tone},0)`);
        c.fillStyle = g;
        c.fillRect(x + dx - r, y + dy - r, r * 2, r * 2);
      }
  }

  const image = c.getImageData(0, 0, size, size);
  for (let i = 0; i < image.data.length; i += 4) {
    const d = (random() - 0.5) * grain;
    image.data[i] += d;
    image.data[i + 1] += d;
    image.data[i + 2] += d;
  }
  c.putImageData(image, 0, 0);
  return finishTexture(canvas);
}

/** Seamless wood planks: staggered boards, varied tone, fine grain lines. */
function makeWoodTexture(seed: number): THREE.CanvasTexture {
  const size = 512;
  const random = rng(seed);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const c = canvas.getContext("2d")!;
  const rows = 8;
  const rowH = size / rows;
  const tones = ["#c49a6c", "#b98c5d", "#caa477", "#b0835a", "#c09468", "#a97c51"];

  for (let row = 0; row < rows; row++) {
    let x = -random() * 200;
    while (x < size) {
      const length = 170 + random() * 220;
      const tone = tones[Math.floor(random() * tones.length)];
      // Draw the board, wrapping past the right edge to keep the tile seamless.
      for (const dx of [0, -size]) {
        c.fillStyle = tone;
        c.fillRect(x + dx, row * rowH, length, rowH);
        for (let g = 0; g < 7; g++) {
          const gy = row * rowH + 4 + random() * (rowH - 8);
          c.strokeStyle = `rgba(60,35,15,${0.05 + random() * 0.08})`;
          c.lineWidth = 0.6 + random();
          c.beginPath();
          c.moveTo(x + dx, gy);
          c.bezierCurveTo(
            x + dx + length * 0.3, gy + (random() - 0.5) * 6,
            x + dx + length * 0.7, gy + (random() - 0.5) * 6,
            x + dx + length, gy,
          );
          c.stroke();
        }
        c.fillStyle = "rgba(50,30,15,0.35)";
        c.fillRect(x + dx + length - 1, row * rowH, 1.5, rowH);
      }
      x += length;
    }
    c.fillStyle = "rgba(50,30,15,0.4)";
    c.fillRect(0, row * rowH, size, 1.5);
  }
  return finishTexture(canvas);
}

/**
 * Give a box world-scaled UVs, projected per face, so one texture has the same
 * grain size on a 1 m pier and a 9 m wall instead of being stretched to fit.
 */
function boxUV<T extends THREE.BufferGeometry>(geometry: T, tileMm: number): T {
  const pos = geometry.attributes.position;
  const normal = geometry.attributes.normal;
  const uv = geometry.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const ax = Math.abs(normal.getX(i));
    const ay = Math.abs(normal.getY(i));
    const az = Math.abs(normal.getZ(i));
    const [u, v] =
      ax >= ay && ax >= az
        ? [pos.getZ(i), pos.getY(i)]
        : ay >= az
          ? [pos.getX(i), pos.getZ(i)]
          : [pos.getX(i), pos.getY(i)];
    uv.setXY(i, u / tileMm, v / tileMm);
  }
  uv.needsUpdate = true;
  return geometry;
}

/** Same for a flat XY geometry (slabs, the ground): UV = position / tile. */
function planarUV<T extends THREE.BufferGeometry>(geometry: T, tileMm: number): T {
  const pos = geometry.attributes.position;
  const uv = geometry.attributes.uv;
  for (let i = 0; i < pos.count; i++) uv.setXY(i, pos.getX(i) / tileMm, pos.getY(i) / tileMm);
  uv.needsUpdate = true;
  return geometry;
}

/** "10.5" -> "10:30 AM". */
function formatHour(hour: number): string {
  const minutes = Math.round(hour * 60);
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  const h12 = ((h + 11) % 12) + 1;
  return `${h12}:${String(m).padStart(2, "0")} ${h < 12 ? "AM" : "PM"}`;
}

/**
 * The roof: a flat slab over the building's footprint with a small overhang
 * and a low parapet - the RCC roof these plans are drawn for.
 *
 * The footprint is not in the model, so it is recovered by rasterising: walls
 * and rooms are painted onto a coarse grid, the outside is flood-filled in from
 * the border, and whatever the flood never reached is the building. That copes
 * with L- and U-shaped plans (a convex hull would roof over the courtyard) and
 * with small junction gaps in the walls, because the rooms fill the interior
 * even where the perimeter leaks. Filled cells are merged into rectangles so a
 * large plan is a few dozen boxes, not thousands.
 */
function buildRoof(
  walls: Wall[],
  polygons: Point[][],
  baseMm: number,
  span: number,
  materials: { slabTop: THREE.Material; wall: THREE.Material },
  /** Builds a parapet by carrying one perimeter wall up past the slab. When
   *  given, the perimeter walls are found from the footprint and extended, the
   *  slab is drawn just inside them, and no separate parapet ring is needed. */
  makeParapet?: (wall: Wall) => THREE.Object3D | null,
): THREE.Group | null {
  if (walls.length === 0 && polygons.length === 0) return null;
  const cell = Math.min(150, Math.max(40, span / 220));
  // No overhang: the slab edge and parapet sit flush with the outer wall face,
  // so walls, slab edge and parapet read as one continuous surface.
  const overhangCells = 0;
  const parapetCells = Math.max(1, Math.round(150 / cell));
  // Recesses open on one side (porches, entrance bays, notches) up to about
  // 4 m across are roofed over: the footprint is morphologically closed with
  // this radius before the outside is flooded in.
  const closeCells = Math.max(1, Math.round(2000 / cell));
  const pad = Math.max(overhangCells, closeCells) + 3;

  const pts: Point[] = [];
  walls.forEach((w) => pts.push(w.start, w.end));
  polygons.forEach((poly) => pts.push(...poly));
  const minX = Math.min(...pts.map((p) => p.x));
  const minY = Math.min(...pts.map((p) => p.y));
  const maxX = Math.max(...pts.map((p) => p.x));
  const maxY = Math.max(...pts.map((p) => p.y));
  const ox = minX - pad * cell;
  const oy = minY - pad * cell;
  const nx = Math.ceil((maxX - minX) / cell) + pad * 2 + 1;
  const ny = Math.ceil((maxY - minY) / cell) + pad * 2 + 1;
  if (nx * ny > 4_000_000) return null;

  const solid = new Uint8Array(nx * ny);
  const at = (i: number, j: number) => j * nx + i;
  const cellCentre = (i: number, j: number): Point => ({
    x: ox + (i + 0.5) * cell,
    y: oy + (j + 0.5) * cell,
  });
  const range = (lo: number, hi: number, origin: number, n: number) => [
    Math.max(0, Math.floor((lo - origin) / cell)),
    Math.min(n - 1, Math.ceil((hi - origin) / cell)),
  ];

  walls.forEach((wall) => {
    const reach = wall.thickness_mm / 2 + cell * 0.5;
    const [i0, i1] = range(Math.min(wall.start.x, wall.end.x) - reach, Math.max(wall.start.x, wall.end.x) + reach, ox, nx);
    const [j0, j1] = range(Math.min(wall.start.y, wall.end.y) - reach, Math.max(wall.start.y, wall.end.y) + reach, oy, ny);
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++)
        if (distanceToSegment(cellCentre(i, j), wall.start, wall.end) <= reach) solid[at(i, j)] = 1;
  });
  polygons.forEach((poly) => {
    if (poly.length < 3) return;
    const [i0, i1] = range(Math.min(...poly.map((p) => p.x)), Math.max(...poly.map((p) => p.x)), ox, nx);
    const [j0, j1] = range(Math.min(...poly.map((p) => p.y)), Math.max(...poly.map((p) => p.y)), oy, ny);
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++)
        if (pointInPolygon(cellCentre(i, j), poly)) solid[at(i, j)] = 1;
  });

  /** Flood the outside in from the border, stopped by `blocker` cells. */
  const flood = (blocker: Uint8Array) => {
    const out = new Uint8Array(nx * ny);
    const stack: number[] = [0];
    out[0] = 1;
    while (stack.length) {
      const k = stack.pop()!;
      const i = k % nx;
      const j = (k - i) / nx;
      const visit = (a: number, b: number) => {
        if (a < 0 || b < 0 || a >= nx || b >= ny) return;
        const n = at(a, b);
        if (out[n] || blocker[n]) return;
        out[n] = 1;
        stack.push(n);
      };
      visit(i + 1, j);
      visit(i - 1, j);
      visit(i, j + 1);
      visit(i, j - 1);
    }
    return out;
  };

  /** Square-window dilation (r > 0) or erosion (r < 0) of a mask. Separable,
   *  with a running window count, so a 2 m radius costs the same as 1 cell. */
  const morph = (mask: Uint8Array, r: number) => {
    if (r === 0) return mask.slice();
    const grow = r > 0;
    const radius = Math.abs(r);
    const window = radius * 2 + 1;
    const pass = (src: Uint8Array, horizontal: boolean) => {
      const dst = new Uint8Array(nx * ny);
      const lines = horizontal ? ny : nx;
      const len = horizontal ? nx : ny;
      const idx = (line: number, t: number) => (horizontal ? at(t, line) : at(line, t));
      for (let line = 0; line < lines; line++) {
        let count = 0;
        // Window [t - radius, t + radius]; cells past the edge count as empty.
        for (let t = 0; t < Math.min(radius, len); t++) count += src[idx(line, t)];
        for (let t = 0; t < len; t++) {
          const enter = t + radius;
          const leave = t - radius - 1;
          if (enter < len) count += src[idx(line, enter)];
          if (leave >= 0) count -= src[idx(line, leave)];
          dst[idx(line, t)] = grow ? (count > 0 ? 1 : 0) : count === window ? 1 : 0;
        }
      }
      return dst;
    };
    return pass(pass(mask, true), false);
  };

  // Footprint = what the outside cannot reach, either as drawn or after
  // bridging gaps narrower than the closing radius (then shrunk back).
  const plain = flood(solid);
  const closed = flood(morph(solid, closeCells));
  const bridged = new Uint8Array(nx * ny);
  for (let k = 0; k < bridged.length; k++) bridged[k] = closed[k] ? 0 : 1;
  const bridgedBack = morph(bridged, -closeCells);
  const footprint = new Uint8Array(nx * ny);
  const outside = new Uint8Array(nx * ny);
  for (let k = 0; k < footprint.length; k++) {
    footprint[k] = !plain[k] || bridgedBack[k] ? 1 : 0;
    outside[k] = footprint[k] ? 0 : 1;
  }

  // Perimeter walls: one face of the wall looks onto the flooded outside.
  const isOutside = (p: Point) => {
    const i = Math.floor((p.x - ox) / cell);
    const j = Math.floor((p.y - oy) / cell);
    return i < 0 || j < 0 || i >= nx || j >= ny || outside[at(i, j)] === 1;
  };
  const perimeter = makeParapet
    ? walls.filter((wall) => {
        const dx = wall.end.x - wall.start.x;
        const dy = wall.end.y - wall.start.y;
        const length = Math.hypot(dx, dy);
        if (length < cell * 2) return false;
        const nxv = -dy / length;
        const nyv = dx / length;
        const off = wall.thickness_mm / 2 + cell * 1.5;
        let left = 0;
        let right = 0;
        const samples = 9;
        for (let k = 1; k <= samples; k++) {
          const t = k / (samples + 1);
          const px = wall.start.x + dx * t;
          const py = wall.start.y + dy * t;
          if (isOutside({ x: px + nxv * off, y: py + nyv * off })) left++;
          if (isOutside({ x: px - nxv * off, y: py - nyv * off })) right++;
        }
        return Math.max(left, right) >= samples * 0.5;
      })
    : [];
  const wallsFormParapet = perimeter.length > 0;

  const slab = wallsFormParapet
    ? morph(footprint, -1)
    : overhangCells > 0
      ? morph(footprint, overhangCells)
      : footprint;
  const inner = morph(slab, -parapetCells);
  const ring = new Uint8Array(nx * ny);
  for (let k = 0; k < ring.length; k++) ring[k] = slab[k] && !inner[k] ? 1 : 0;

  // Where the roof edge has no perimeter wall under it (the open mouth of a
  // porch), the parapet is built from the ring instead, so it runs unbroken.
  if (wallsFormParapet) {
    perimeter.forEach((wall) => {
      const reach = wall.thickness_mm / 2 + cell * 2;
      const [i0, i1] = range(Math.min(wall.start.x, wall.end.x) - reach, Math.max(wall.start.x, wall.end.x) + reach, ox, nx);
      const [j0, j1] = range(Math.min(wall.start.y, wall.end.y) - reach, Math.max(wall.start.y, wall.end.y) + reach, oy, ny);
      for (let j = j0; j <= j1; j++)
        for (let i = i0; i <= i1; i++)
          if (distanceToSegment(cellCentre(i, j), wall.start, wall.end) <= reach) ring[at(i, j)] = 0;
    });
  }

  /** Merge filled cells into rectangles: runs per row, extended down while the
   *  next row has the identical run. */
  const rectangles = (mask: Uint8Array) => {
    const done: { i0: number; i1: number; j0: number; j1: number }[] = [];
    let open = new Map<string, { i0: number; i1: number; j0: number; j1: number }>();
    for (let j = 0; j <= ny; j++) {
      const next = new Map<string, { i0: number; i1: number; j0: number; j1: number }>();
      if (j < ny) {
        let i = 0;
        while (i < nx) {
          if (!mask[at(i, j)]) {
            i++;
            continue;
          }
          const start = i;
          while (i < nx && mask[at(i, j)]) i++;
          const key = `${start},${i}`;
          const prev = open.get(key);
          if (prev) {
            prev.j1 = j + 1;
            next.set(key, prev);
            open.delete(key);
          } else next.set(key, { i0: start, i1: i, j0: j, j1: j + 1 });
        }
      }
      open.forEach((r) => done.push(r));
      open = next;
    }
    return done;
  };

  const group = new THREE.Group();
  const addSlab = (
    mask: Uint8Array,
    bottom: number,
    height: number,
    material: THREE.Material | THREE.Material[],
  ) => {
    rectangles(mask).forEach((r) => {
      const w = (r.i1 - r.i0) * cell;
      const d = (r.j1 - r.j0) * cell;
      const mesh = new THREE.Mesh(boxUV(new THREE.BoxGeometry(w, height, d), 2400), material);
      mesh.position.set(
        ox + ((r.i0 + r.i1) / 2) * cell,
        bottom + height / 2,
        -(oy + ((r.j0 + r.j1) / 2) * cell),
      );
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
    });
  };

  const slabThickness = 180;
  // Box faces are +x, -x, +y, -y, +z, -z: concrete on top, wall finish on the
  // edges so the slab does not show as a band between wall and parapet.
  const w = materials.wall;
  addSlab(slab, baseMm, slabThickness, [w, w, materials.slabTop, w, w, w]);
  perimeter.forEach((wall) => {
    const parapet = makeParapet!(wall);
    if (parapet) group.add(parapet);
  });
  addSlab(ring, baseMm + slabThickness, 600, w);
  return group;
}

/**
 * A text label painted onto a surface, not floating in front of it.
 *
 * Billboarded sprites were tried first and read badly: a dozen name plates all
 * turning to face the camera pile up in the middle of the view, overlap each
 * other, and hide the geometry they are describing. Architects read labels lying
 * on the floor plate, the way they are printed on the drawing.
 *
 * So room names are drawn flat on the slab and opening tags flat on the wall
 * face, each offset by a millimetre or two to avoid z-fighting with the surface
 * they sit on. The plate is light, with dark text, to sit in a daylit scene.
 */
function makeSurfaceLabel(
  lines: string[],
  colour: string,
  widthMm: number,
): THREE.Mesh {
  const dpr = 2;
  const fontSize = 48;
  const padding = 20;
  const measure = document.createElement("canvas").getContext("2d")!;
  measure.font = `600 ${fontSize}px "Inter", ui-sans-serif, system-ui, sans-serif`;
  const textWidth = Math.max(...lines.map((l) => measure.measureText(l).width));

  const canvas = document.createElement("canvas");
  const w = textWidth + padding * 2;
  const h = lines.length * fontSize * 1.22 + padding * 2;
  canvas.width = w * dpr;
  canvas.height = h * dpr;

  const c = canvas.getContext("2d")!;
  c.scale(dpr, dpr);
  c.font = `600 ${fontSize}px "Inter", ui-sans-serif, system-ui, sans-serif`;
  c.textBaseline = "top";
  c.textAlign = "center";

  c.fillStyle = "rgba(255,255,255,0.92)";
  c.strokeStyle = "rgba(15,23,42,0.14)";
  c.lineWidth = 2;
  c.beginPath();
  c.roundRect(1, 1, w - 2, h - 2, 14);
  c.fill();
  c.stroke();

  c.fillStyle = colour;
  lines.forEach((line, i) => {
    c.fillText(line, w / 2, padding + i * fontSize * 1.22);
  });

  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.anisotropy = 4;

  const heightMm = (widthMm * h) / w;
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(widthMm, heightMm),
    new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
      side: THREE.FrontSide,
      fog: false,
      // Pull labels towards the camera in depth so they never flicker
      // against the wall or floor they lie on, even from far away.
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -4,
    }),
  );
  return mesh;
}

/** A soft ellipse of darkness under the footprint. Cheap, and it is the thing
 *  that makes the building read as standing on the floor rather than hovering
 *  in front of it. */
function makeContactShadow(width: number, depth: number): THREE.Mesh {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const c = canvas.getContext("2d")!;
  const gradient = c.createRadialGradient(
    size / 2,
    size / 2,
    0,
    size / 2,
    size / 2,
    size / 2,
  );
  gradient.addColorStop(0, "rgba(40,50,30,0.28)");
  gradient.addColorStop(0.55, "rgba(40,50,30,0.12)");
  gradient.addColorStop(1, "rgba(0,0,0,0)");
  c.fillStyle = gradient;
  c.fillRect(0, 0, size, size);

  const texture = new THREE.CanvasTexture(canvas);
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(width * 1.5, depth * 1.5),
    new THREE.MeshBasicMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
      opacity: 0.9,
    }),
  );
  mesh.rotation.x = -Math.PI / 2;
  return mesh;
}

export default function Viewer3D({ model }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<((preset: ViewPreset) => void) | null>(null);
  const roofRef = useRef<THREE.Object3D | null>(null);
  const [showRoof, setShowRoof] = useState(true);
  const showRoofRef = useRef(showRoof);
  showRoofRef.current = showRoof;

  useEffect(() => {
    if (roofRef.current) roofRef.current.visible = showRoof;
  }, [showRoof]);

  // Time of day, 6:00 (sunrise) to 18:00 (sunset).
  const sunRef = useRef<((hour: number) => void) | null>(null);
  const [hour, setHour] = useState(10);
  const hourRef = useRef(hour);
  hourRef.current = hour;
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    sunRef.current?.(hour);
  }, [hour]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setHour((h) => {
        const next = h + 0.05;
        if (next >= 18) {
          setPlaying(false);
          return 18;
        }
        return next;
      });
    }, 40);
    return () => clearInterval(id);
  }, [playing]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    let width = mount.clientWidth || 800;
    let height = mount.clientHeight || 600;

    const scene = new THREE.Scene();
    const backdrop = makeBackdrop();
    scene.background = backdrop;
    const disposables: { dispose(): void }[] = [backdrop];

    const bounds = modelBounds(model);
    const spanX = Math.max(bounds.maxX - bounds.minX, 1);
    const spanY = Math.max(bounds.maxY - bounds.minY, 1);
    // Height counts towards the framing on a G+N. A four-storey building is
    // 12 m tall and 10 m wide, so a radius derived from the plan alone puts the
    // camera inside the top two floors.
    const topStorey = model.storeys?.[model.storeys.length - 1];
    const buildingHeight = topStorey
      ? topStorey.elevation_mm + topStorey.height_mm
      : model.storey.height_mm;
    const span = Math.max(spanX, spanY, buildingHeight);
    const centre = new THREE.Vector3(
      (bounds.minX + bounds.maxX) / 2,
      0,
      -(bounds.minY + bounds.maxY) / 2,
    );

    scene.fog = new THREE.Fog(HORIZON, span * 2.2, span * 6);

    const camera = new THREE.PerspectiveCamera(
      42,
      width / height,
      span / 200,
      span * 20,
    );

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    mount.appendChild(renderer.domElement);

    // Soft image-based light: what gives materials believable shading and
    // the glass its reflections.
    const pmrem = new THREE.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const environment = pmrem.fromScene(room, 0.04).texture;
    scene.environment = environment;
    disposables.push(environment, pmrem, room);

    const hemi = new THREE.HemisphereLight(0xf2f3f5, 0xb5aa98, 1);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xfff5e6, 3);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const reach = span * 1.6;
    Object.assign(sun.shadow.camera, {
      left: -reach,
      right: reach,
      top: reach,
      bottom: -reach,
      near: span * 0.1,
      far: span * 6,
    });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = span / 1500;
    scene.add(sun, sun.target);
    const fill = new THREE.DirectionalLight(0xdfe8f5, 0.35);
    fill.position.set(centre.x - span, span * 0.8, centre.z - span);
    scene.add(fill);

    /**
     * Put the sun where it is at a given hour. North is up the drawing, so the
     * sun rises in the east (+x), crosses the south (+z, the bottom of the
     * plan) at noon and sets in the west. Low sun is warm and weak; high sun
     * is white and strong, and the sky light follows it.
     */
    const warmSun = new THREE.Color(0xff9d5c);
    const noonSun = new THREE.Color(0xfff6ea);
    const warmSky = new THREE.Color(0xffd6b3);
    const noonSky = new THREE.Color(0xf2f3f5);
    const maxElevation = THREE.MathUtils.degToRad(68);
    const setSunHour = (h: number) => {
      const t = THREE.MathUtils.clamp((h - 6) / 12, 0, 1);
      const arc = t * Math.PI;
      const elevation = Math.max(THREE.MathUtils.degToRad(4), maxElevation * Math.sin(arc));
      const hx = Math.cos(arc);
      const hz = Math.sin(arc) * 0.55;
      const hl = Math.hypot(hx, hz) || 1;
      const dir = new THREE.Vector3(
        (hx / hl) * Math.cos(elevation),
        Math.sin(elevation),
        (hz / hl) * Math.cos(elevation),
      );
      sun.position.copy(centre).addScaledVector(dir, span * 2.5);
      sun.target.position.copy(centre);
      sun.target.updateMatrixWorld();
      const k = Math.sin(elevation) / Math.sin(maxElevation);
      sun.color.copy(warmSun).lerp(noonSun, Math.pow(k, 0.6));
      sun.intensity = 1.2 + 2.3 * k;
      hemi.color.copy(warmSky).lerp(noonSky, k);
      hemi.intensity = 0.4 + 0.35 * k;
      scene.environmentIntensity = 0.1 + 0.18 * k;
    };
    setSunHour(hourRef.current);
    sunRef.current = setSunHour;

    const group = new THREE.Group();

    // Where each storey's datum sits, keyed by id.
    //
    // Element coordinates are *relative to their own storey* - that is how the
    // IFC places them, and it is why the model carries no z on a wall. Ignoring
    // that draws every floor of a G+3 at ground level, four copies of the same
    // building inside each other. The result looks like a single storey and is
    // the one thing this view exists to catch: a stacking error is obvious in 3D
    // and invisible in every number the report computes (docs/MULTI_STOREY.md
    // §6). A viewer that flattens the storeys cannot show it.
    const storeyBase = new Map<string, number>();
    model.storeys?.forEach((storey) => storeyBase.set(storey.id, storey.elevation_mm));
    const groundLevel = model.storeys?.[0]?.elevation_mm ?? 0;
    /** The datum an element stands on. Unknown or unset ids fall to the ground
     *  floor, matching `BuildingModel.storey_of` on the Python side. */
    const baseOf = (element: { storey_id?: string }) =>
      (element.storey_id ? storeyBase.get(element.storey_id) : undefined) ?? groundLevel;

    /* ---------------------------------------------------------------- *
     * The floor.
     *
     * The grid sits at the ground storey's own datum, not at world zero. A
     * building on a 450 mm plinth has `storeys[0].elevation_mm = 450`, and a
     * grid at zero leaves it visibly hovering - which reads as a bug in the
     * model when it is only a bug in the backdrop.
     * ---------------------------------------------------------------- */
    const floorY = groundLevel;

    const groundTexture = makeSurfaceTexture("#bcb6ab", { grain: 14, blotch: 0.025, seed: 7 });
    disposables.push(groundTexture);
    const ground = new THREE.Mesh(
      planarUV(new THREE.PlaneGeometry(span * 12, span * 12), 9000),
      new THREE.MeshStandardMaterial({ map: groundTexture, roughness: 1 }),
    );
    ground.receiveShadow = true;
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(centre.x, floorY - 3, centre.z);
    scene.add(ground);


    const shadow = makeContactShadow(spanX, spanY);
    shadow.position.set(centre.x, floorY + 1, centre.z);
    scene.add(shadow);

    // Real-world finishes: painted plaster outside, white plaster inside, grey
    // cast concrete on the roof, timber floors and doors.
    const plaster = makeSurfaceTexture("#efebe4", { grain: 8, blotch: 0.018, seed: 1 });
    const innerPlaster = makeSurfaceTexture("#ece6dc", { grain: 8, blotch: 0.03, seed: 2 });
    const concrete = makeSurfaceTexture("#8e8b86", { grain: 18, blotch: 0.035, seed: 3 });
    const lightConcrete = makeSurfaceTexture("#bdb8b0", { grain: 14, blotch: 0.03, seed: 4 });
    const wood = makeWoodTexture(5);
    const doorWood = makeWoodTexture(6);
    disposables.push(plaster, innerPlaster, concrete, lightConcrete, wood, doorWood);

    const externalMaterial = new THREE.MeshStandardMaterial({
      map: plaster,
      roughness: 0.95,
    });
    const internalMaterial = new THREE.MeshStandardMaterial({
      map: innerPlaster,
      roughness: 0.95,
    });
    const roofMaterials = {
      slabTop: new THREE.MeshStandardMaterial({ map: concrete, roughness: 0.92 }),
      wall: externalMaterial,
    };
    const doorMaterial = new THREE.MeshStandardMaterial({
      map: doorWood,
      color: 0x8a6448,
      roughness: 0.55,
      transparent: true,
      opacity: 0.95,
    });
    const windowMaterial = new THREE.MeshStandardMaterial({
      color: 0x8fb1c2,
      roughness: 0.04,
      metalness: 0.3,
      transparent: true,
      opacity: 0.5,
      envMapIntensity: 2,
    });
    // A ventilator is a louvre light, not glass - opaque enough to read as a
    // separate thing from the window below it, and tinted so the high sill is
    // obvious at a glance in the toilets and kitchen.
    const ventilatorMaterial = new THREE.MeshStandardMaterial({
      color: 0xb8c3c9,
      transparent: true,
      opacity: 0.75,
    });
    // A cased opening has no leaf at all. Rendering it nearly invisible is the
    // honest depiction: there is a hole in the wall and nothing in it.
    const casedOpeningMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.22,
    });
    const openingMaterialFor = (kind: string) =>
      kind === "door"
        ? doorMaterial
        : kind === "ventilator"
          ? ventilatorMaterial
          : kind === "opening"
            ? casedOpeningMaterial
            : windowMaterial;
    // Label colours match the 2D palette, dark enough to read on a light plate.
    const openingLabelFor = (kind: string) =>
      kind === "door"
        ? { name: "Door", colour: "#b91c1c" }
        : kind === "ventilator"
          ? { name: "Ventilator", colour: "#6d28d9" }
          : kind === "opening"
            ? { name: "Opening", colour: "#047857" }
            : { name: "Window", colour: "#0369a1" };
    const floorMaterial = new THREE.MeshStandardMaterial({
      map: wood,
      roughness: 0.6,
      side: THREE.DoubleSide,
    });

    /** Add one box in the wall's local frame: +X along the wall, +Y up. */
    const addBox = (
      wall: Wall,
      fromMm: number,
      toMm: number,
      bottomMm: number,
      topMm: number,
      material: THREE.Material,
    ) => {
      const runLength = toMm - fromMm;
      const boxHeight = topMm - bottomMm;
      if (runLength <= 1 || boxHeight <= 1) return;
      const geometry = boxUV(
        new THREE.BoxGeometry(runLength, boxHeight, wall.thickness_mm),
        1600,
      );
      const mesh = new THREE.Mesh(geometry, material);
      const dir = wallDirection(wall);
      const midAlong = (fromMm + toMm) / 2;
      const x = wall.start.x + dir.x * midAlong;
      const y = wall.start.y + dir.y * midAlong;
      mesh.position.set(x, baseOf(wall) + bottomMm + boxHeight / 2, -y);
      mesh.rotation.y = -Math.atan2(dir.y, dir.x);
      group.add(mesh);
    };

    /** Openings drawn whole, i.e. not overlapping an earlier one. Only these
     *  get a tag, so two tags never sit in the same spot. */
    const labelled = new Set<string>();

    model.walls.forEach((wall) => {
      const material = wall.is_external ? externalMaterial : internalMaterial;
      const total = wallLength(wall);
      const openings = model.openings
        .filter((o) => o.wall_id === wall.id)
        .sort((a, b) => a.distance_along_mm - b.distance_along_mm);

      // Pier between openings, then lintel above and sill below each opening.
      // Detection sometimes reports two openings that overlap on one wall.
      // Drawing both puts two panels and two lintels in the same space, and
      // their coplanar faces flicker (z-fighting). So each opening is clipped
      // to the stretch not already used by the one before it, and an opening
      // that is entirely swallowed is not drawn or labelled at all.
      let cursor = 0;
      openings.forEach((opening) => {
        const from = Math.max(0, opening.distance_along_mm - opening.width_mm / 2);
        const to = Math.min(total, opening.distance_along_mm + opening.width_mm / 2);
        const start = Math.max(from, cursor);
        if (to - start <= 1) return;
        if (start === from) labelled.add(opening.id);
        addBox(wall, cursor, start, 0, wall.height_mm, material);
        if (opening.sill_mm > 0) {
          addBox(wall, start, to, 0, opening.sill_mm, material);
        }
        const head = opening.sill_mm + opening.height_mm;
        if (head < wall.height_mm) {
          addBox(wall, start, to, head, wall.height_mm, material);
        }
        addOpeningPanel(wall, opening, start, to);
        cursor = to;
      });
      addBox(wall, cursor, total, 0, wall.height_mm, material);
    });

    function addOpeningPanel(wall: Wall, opening: Opening, from: number, to: number) {
      const material = openingMaterialFor(opening.kind);
      const geometry = boxUV(
        new THREE.BoxGeometry(to - from, opening.height_mm, Math.min(60, wall.thickness_mm * 0.5)),
        4000,
      );
      const mesh = new THREE.Mesh(geometry, material);
      const dir = wallDirection(wall);
      const along = (from + to) / 2;
      mesh.position.set(
        wall.start.x + dir.x * along,
        baseOf(wall) + opening.sill_mm + opening.height_mm / 2,
        -(wall.start.y + dir.y * along),
      );
      mesh.rotation.y = -Math.atan2(dir.y, dir.x);
      group.add(mesh);
    }

    /**
     * Lay a model-space polygon flat on a storey datum.
     *
     * The sign convention here is the one thing in this file that is easy to get
     * wrong and hard to see: everything else in the scene is placed at world
     * `z = -y`, because the model is y-up-the-page and three.js is y-up-in-space.
     * A `ShapeGeometry` is built in the XY plane, and rotating it by `-PI/2`
     * about X sends shape-y to world `-z`. So the shape must be built with the
     * model's **own** y - `shape.lineTo(p.x, p.y)` - and the rotation does the
     * negation.
     *
     * Building it pre-negated, as this did, negates twice: the slabs land at
     * `z = +y` while every wall stands at `z = -y`, so the whole floor plate
     * appears alongside the building instead of underneath it. It reads as a
     * second, flat copy of the plan laid out in front of the model, which is
     * exactly what it is.
     */
    const layFlat = (
      polygon: { x: number; y: number }[],
      material: THREE.Material,
      elevationMm: number,
    ) => {
      const shape = new THREE.Shape();
      shape.moveTo(polygon[0].x, polygon[0].y);
      polygon.slice(1).forEach((p) => shape.lineTo(p.x, p.y));
      shape.closePath();
      const mesh = new THREE.Mesh(planarUV(new THREE.ShapeGeometry(shape), 2400), material);
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.y = elevationMm;
      return mesh;
    };

    model.spaces.forEach((space) => {
      if (space.polygon.length < 3) return;
      group.add(layFlat(space.polygon, floorMaterial, baseOf(space) + 6));

      // Room name and area, lying on the slab. Without this the 3D view is a
      // grey maze - you can see that the geometry is a building but not which
      // room is which, which is exactly what you need to know when checking
      // whether the model is right.
      const centreOfSpace = polygonCentroid(space.polygon);
      const bboxWidth =
        Math.max(...space.polygon.map((p) => p.x)) -
        Math.min(...space.polygon.map((p) => p.x));
      const bboxDepth =
        Math.max(...space.polygon.map((p) => p.y)) -
        Math.min(...space.polygon.map((p) => p.y));

      // Size the plate to the room so a 2 m2 toilet does not get a label wider
      // than the toilet, and cap it so a big hall does not get a billboard.
      const labelWidth = Math.min(
        Math.max(Math.min(bboxWidth, bboxDepth) * 0.85, 700),
        3200,
      );
      const label = makeSurfaceLabel(
        [space.name, `${(polygonArea(space.polygon) / 1e6).toFixed(1)} m²`],
        space.confidence < 0.5 ? "#b45309" : "#1f2937",
        labelWidth,
      );
      label.rotation.x = -Math.PI / 2;
      (label.material as THREE.MeshBasicMaterial).side = THREE.DoubleSide;
      label.position.set(centreOfSpace.x, baseOf(space) + 12, -centreOfSpace.y);
      group.add(label);
    });

    // Door and window tags, so openings are identifiable without counting panes.
    model.openings.forEach((opening) => {
      if (!labelled.has(opening.id)) return;
      const wall = model.walls.find((w) => w.id === opening.wall_id);
      if (!wall) return;
      const dir = wallDirection(wall);
      const centreOfOpening = {
        x: wall.start.x + dir.x * opening.distance_along_mm,
        y: wall.start.y + dir.y * opening.distance_along_mm,
      };
      // Lie flat ON the wall face, one plate per side.
      //
      // Orientation is fiddly and was wrong twice. The wall mesh is rotated by
      // `-atan2(dir.y, dir.x)`, so a plane sharing that rotation has its +Z -
      // a PlaneGeometry's normal - pointing along the wall's own face normal,
      // which in world XZ is (-dir.y, dir.x). Adding a further 90 degrees, as an
      // earlier version did, stood every label perpendicular to its wall, which
      // is what made them look like signs floating in mid-air.
      //
      // Two plates, one per face, each rotated to face outwards and rendered
      // front-side only. A single double-sided plate shows the text mirrored
      // from behind - "wobniW".
      const theta = -Math.atan2(dir.y, dir.x);
      const faceNormal = { x: -dir.y, z: dir.x };
      const offset = wall.thickness_mm / 2 + 6;
      const headY = Math.min(
        opening.sill_mm + opening.height_mm + 240,
        wall.height_mm - 200,
      );

      const { name, colour } = openingLabelFor(opening.kind);
      // If the drawing printed a tag for this opening, lead with it. "MD 1050"
      // can be checked against the paper drawing; "Door 1050" cannot.
      const printed = opening.notes
        ?.find((n) => n.startsWith("tag="))
        ?.slice(4);

      for (const sign of [1, -1] as const) {
        const label = makeSurfaceLabel(
          [`${printed ? `${printed} ` : ""}${name} ${opening.width_mm.toFixed(0)}`],
          colour,
          Math.min(Math.max(opening.width_mm * 0.85, 600), 1400),
        );
        label.position.set(
          centreOfOpening.x + faceNormal.x * offset * sign,
          baseOf(wall) + headY,
          -centreOfOpening.y + faceNormal.z * offset * sign,
        );
        label.rotation.y = sign > 0 ? theta : theta + Math.PI;
        group.add(label);
      }
    });

    /**
     * Staircases.
     *
     * These were detected, written into the IFC as `IfcStair` with a populated
     * `Pset_StairCommon`, and then not drawn here - so the one element on the
     * sheet that is unmistakable to a human was the one element missing from the
     * picture meant to prove the model is right. A preview that silently omits a
     * class of element is worse than no preview: it teaches you to trust an
     * absence.
     *
     * The detector gives a footprint, a tread count and a going; it does not
     * give the flights, because the treads of a dog-leg read as one pattern in
     * one pocket. So the flights are recovered here arithmetically: the total
     * travel is `tread_count x going`, and if that does not fit in the longer
     * side of the footprint it is because the flight turns back on itself. The
     * number of times it does is the ratio, rounded - two for a dog-leg, one for
     * a straight flight - and consecutive flights run in opposite directions
     * with the footprint's short axis shared between them.
     */
    const stairMaterial = new THREE.MeshStandardMaterial({
      map: lightConcrete,
      roughness: 0.85,
    });
    (model.stairs ?? []).forEach((stair) => {
      if (stair.polygon.length < 3 || stair.tread_count < 1) return;
      const xs = stair.polygon.map((p) => p.x);
      const ys = stair.polygon.map((p) => p.y);
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const stairWidth = maxX - minX;
      const stairDepth = maxY - minY;
      if (stairWidth < 1 || stairDepth < 1) return;

      // Travel runs along the longer side; the flights stack across the shorter.
      const alongX = stairWidth >= stairDepth;
      const runLength = alongX ? stairWidth : stairDepth;
      const across = alongX ? stairDepth : stairWidth;
      const flights = Math.max(
        1,
        Math.min(4, Math.round((stair.tread_count * stair.going_mm) / runLength)),
      );
      const perFlight = Math.ceil(stair.tread_count / flights);
      const flightWidth = across / flights;
      const going = runLength / perFlight;
      const base = baseOf(stair);

      for (let n = 0; n < stair.tread_count; n++) {
        const flight = Math.floor(n / perFlight);
        const step = n % perFlight;
        // Alternate direction so a dog-leg turns rather than restarting.
        const forward = flight % 2 === 0;
        const alongStart = forward ? step * going : runLength - (step + 1) * going;
        // Each tread is the solid mass below it, so the flight reads as a stair
        // and not as a row of floating slabs.
        const top = (n + 1) * stair.rise_mm;
        const geometry = boxUV(
          new THREE.BoxGeometry(alongX ? going : flightWidth, top, alongX ? flightWidth : going),
          1200,
        );
        const mesh = new THREE.Mesh(geometry, stairMaterial);
        const acrossCentre = (flight + 0.5) * flightWidth;
        const x = alongX ? minX + alongStart + going / 2 : minX + acrossCentre;
        const y = alongX ? minY + acrossCentre : minY + alongStart + going / 2;
        mesh.position.set(x, base + top / 2, -y);
        group.add(mesh);
      }

      const label = makeSurfaceLabel(
        ["Stair", `${stair.tread_count} risers`],
        "#334155",
        Math.min(Math.max(across * 0.6, 900), 2600),
      );
      label.rotation.x = -Math.PI / 2;
      (label.material as THREE.MeshBasicMaterial).side = THREE.DoubleSide;
      label.position.set(
        (minX + maxX) / 2,
        base + stair.tread_count * stair.rise_mm + 40,
        -(minY + maxY) / 2,
      );
      group.add(label);
    });

    // Chajjas. Flat plates at the opening head, on the outward face - the same
    // slabs the writer emits as IfcCovering. Drawn last and thin so they read as
    // shading over the openings rather than as another storey.
    const chajjaMaterial = new THREE.MeshStandardMaterial({
      map: lightConcrete,
      roughness: 0.9,
      side: THREE.DoubleSide,
    });
    (model.coverings ?? []).forEach((covering) => {
      if (covering.polygon.length < 3) return;
      const storeyBaseMm = baseOf(covering);
      group.add(
        layFlat(
          covering.polygon,
          chajjaMaterial,
          storeyBaseMm + covering.elevation_mm + covering.thickness_mm,
        ),
      );
    });

    // Real shadows for solid geometry; labels and glass neither cast nor block.
    group.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      if (child.material instanceof THREE.MeshBasicMaterial) return;
      const glass = (child.material as THREE.Material).transparent;
      child.castShadow = !glass;
      child.receiveShadow = true;
    });
    scene.add(group);

    // The roof sits on the top storey, at the height of its tallest wall.
    const top = model.storeys?.[model.storeys.length - 1];
    const onTop = <T extends { storey_id?: string }>(items: T[]) => {
      if (!top || (model.storeys?.length ?? 0) < 2) return items;
      const mine = items.filter((item) => item.storey_id === top.id);
      return mine.length ? mine : items;
    };
    const roofWalls = onTop(model.walls);
    const roofSpaces = onTop(model.spaces);
    const roofBase =
      (roofWalls[0] ? baseOf(roofWalls[0]) : groundLevel) +
      (roofWalls.length
        ? Math.max(...roofWalls.map((w) => w.height_mm))
        : model.storey.height_mm);
    const roof = buildRoof(
      roofWalls,
      roofSpaces.map((s) => s.polygon),
      roofBase,
      span,
      roofMaterials,
      // The parapet is each perimeter wall carried up past the slab: same
      // centreline, thickness and finish, so wall and parapet are one surface.
      (wall) => {
        const length = wallLength(wall);
        if (length < 1) return null;
        const rise = 180 + 600;
        // Run half a thickness past each end so corners close without a notch.
        const mesh = new THREE.Mesh(
          boxUV(new THREE.BoxGeometry(length + wall.thickness_mm, rise, wall.thickness_mm), 1600),
          externalMaterial,
        );
        const dir = wallDirection(wall);
        mesh.position.set(
          wall.start.x + (dir.x * length) / 2,
          roofBase + rise / 2,
          -(wall.start.y + (dir.y * length) / 2),
        );
        mesh.rotation.y = -Math.atan2(dir.y, dir.x);
        mesh.castShadow = mesh.receiveShadow = true;
        return mesh;
      },
    );
    if (roof) {
      roof.visible = showRoofRef.current;
      scene.add(roof);
      roofRef.current = roof;
    }

    /* ---------------------------------------------------------------- *
     * Orbit.
     *
     * A dependency-free turntable: ~40 lines, and it avoids pulling in
     * OrbitControls, which is not on the CDN build we target.
     *
     * Two things it has to get right and did not:
     *
     * 1. **Direction.** Dragging right must turn the model to the right, which
     *    means the *camera* travels left around it. Here x = cos(azimuth) and
     *    z = sin(azimuth), so leftward travel is an increasing azimuth - the
     *    drag adds, it does not subtract.
     *
     * 2. **The pivot.** The camera used to be placed at an absolute height of
     *    `radius * sin(elevation)` while aiming at mid-building. That is only
     *    the requested elevation when the target is at y = 0; for anything else
     *    the real angle drifts with radius, and zooming in on a tall building
     *    sank the camera under the floor and looked up through the slab. The
     *    orbit is now a proper offset from the pivot, and the eye is clamped
     *    above the ground plane, so the building stays planted on the grid at
     *    every zoom.
     * ---------------------------------------------------------------- */
    // Aim at the middle of the whole building, roof included, so it sits in the
    // centre of the frame.
    const roofTop = roof ? roofBase + 780 : floorY + buildingHeight;
    const pivot = new THREE.Vector3(centre.x, (floorY + roofTop) / 2, centre.z);

    // Default view: from the front (bottom of the drawing), turned slightly to
    // show a second face, at a low, eye-level-ish angle.
    // The distance is the one that fits the building's bounding sphere in the
    // narrower of the two fields of view, so a long thin plan is framed as
    // tightly as a square one.
    const sphere = 0.5 * Math.hypot(spanX, spanY, roofTop - floorY);
    const halfV = THREE.MathUtils.degToRad(camera.fov / 2);
    const halfH = Math.atan(Math.tan(halfV) * camera.aspect);
    const fit = (sphere / Math.sin(Math.min(halfV, halfH))) * 0.98;
    const HOME = { azimuth: Math.PI / 2 + 0.42, elevation: 0.3, radius: fit };
    const state = { ...HOME };
    const target = { ...state };
    let dragging = false;
    let last = { x: 0, y: 0 };

    const applyCamera = () => {
      const horizontal = state.radius * Math.cos(state.elevation);
      camera.position.set(
        pivot.x + horizontal * Math.cos(state.azimuth),
        Math.max(
          pivot.y + state.radius * Math.sin(state.elevation),
          floorY + span * 0.04,
        ),
        pivot.z + horizontal * Math.sin(state.azimuth),
      );
      camera.lookAt(pivot);
    };
    applyCamera();

    const setView = (preset: ViewPreset) => {
      if (preset === "iso") {
        Object.assign(target, HOME);
      } else if (preset === "top") {
        target.azimuth = Math.PI * 1.5;
        target.elevation = 1.45;
        target.radius = span * 1.5;
      } else {
        target.azimuth = Math.PI / 2;
        target.elevation = 0.12;
        target.radius = span * 1.8;
      }
    };
    viewRef.current = setView;

    const onDown = (event: PointerEvent) => {
      dragging = true;
      last = { x: event.clientX, y: event.clientY };
      renderer.domElement.setPointerCapture?.(event.pointerId);
    };
    const onUp = () => {
      dragging = false;
    };
    const onMove = (event: PointerEvent) => {
      if (!dragging) return;
      target.azimuth += (event.clientX - last.x) * 0.008;
      target.elevation = Math.max(
        0.06,
        Math.min(1.5, target.elevation + (event.clientY - last.y) * 0.006),
      );
      last = { x: event.clientX, y: event.clientY };
    };
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      target.radius = Math.max(
        span * 0.35,
        Math.min(span * 5, target.radius * (1 + event.deltaY * 0.0012)),
      );
    };

    const element = renderer.domElement;
    element.addEventListener("pointerdown", onDown);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointermove", onMove);
    element.addEventListener("wheel", onWheel, { passive: false });

    let frame = 0;
    const animate = () => {
      frame = requestAnimationFrame(animate);
      // Critically damped enough to feel weighty without lagging the pointer.
      const k = 0.18;
      state.azimuth += (target.azimuth - state.azimuth) * k;
      state.elevation += (target.elevation - state.elevation) * k;
      state.radius += (target.radius - state.radius) * k;
      applyCamera();
      renderer.render(scene, camera);
    };
    animate();

    // The viewport owns the whole stage, so it resizes with the window, with
    // the panel, and with the tab bar appearing. ResizeObserver sees all three;
    // a window resize listener sees only one of them.
    const observer = new ResizeObserver(() => {
      width = mount.clientWidth || width;
      height = mount.clientHeight || height;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
    });
    observer.observe(mount);

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      viewRef.current = null;
      roofRef.current = null;
      sunRef.current = null;
      disposables.forEach((d) => d.dispose());
      element.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointermove", onMove);
      element.removeEventListener("wheel", onWheel);
      renderer.dispose();
      scene.traverse((child) => {
        if (child instanceof THREE.Mesh) child.geometry.dispose();
      });
      if (element.parentNode === mount) mount.removeChild(element);
    };
  }, [model]);

  return (
    <div className="viewer3d">
      <div ref={mountRef} className="viewer3d-canvas" />
      <div className="hud hud-views">
        <button type="button" onClick={() => viewRef.current?.("iso")}>
          Iso
        </button>
        <button type="button" onClick={() => viewRef.current?.("top")}>
          Top
        </button>
        <button type="button" onClick={() => viewRef.current?.("front")}>
          Front
        </button>
        <span className="hud-sep" aria-hidden="true" />
        <button
          type="button"
          className={showRoof ? "on" : ""}
          aria-pressed={showRoof}
          onClick={() => setShowRoof((v) => !v)}
        >
          {showRoof ? "Hide roof" : "Show roof"}
        </button>
      </div>
      <div className="hud sun-panel">
        <div className="sun-head">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="12" cy="12" r="4" stroke="currentColor" strokeWidth="2" />
            <path
              d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
            />
          </svg>
          <span>Sunlight</span>
          <span className="sun-time mono">{formatHour(hour)}</span>
        </div>
        <input
          type="range"
          className="sun-slider"
          min={6}
          max={18}
          step={0.25}
          value={hour}
          aria-label="Time of day"
          onChange={(event) => {
            setPlaying(false);
            setHour(Number(event.target.value));
          }}
        />
        <div className="sun-scale">
          <span>Sunrise</span>
          <span>Noon</span>
          <span>Sunset</span>
        </div>
        <button
          type="button"
          className="sun-play"
          onClick={() => {
            if (!playing && hour >= 18) setHour(6);
            setPlaying((p) => !p);
          }}
        >
          {playing ? "Pause" : "Play morning → evening"}
        </button>
      </div>
      <p className="hud-hint">drag to orbit · scroll to zoom</p>
    </div>
  );
}
