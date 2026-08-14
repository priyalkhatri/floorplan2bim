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

import { useEffect, useRef } from "react";
import * as THREE from "three";
import type { BuildingModel, Opening, Wall } from "../lib/types";
import {
  modelBounds,
  polygonArea,
  polygonCentroid,
  wallDirection,
  wallLength,
} from "../lib/geometry";

interface Props {
  model: BuildingModel;
}

type ViewPreset = "iso" | "top" | "front";

/** Scene background. Kept in sync with --bg so the canvas and the app chrome
 *  are the same black and the viewport reads as a hole in the page. */
const BG = 0x0a0c10;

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
 * they sit on. The plate is dark because the scene is: a white chip on a black
 * stage is a row of headlights.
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

  c.fillStyle = "rgba(10,13,18,0.80)";
  c.strokeStyle = "rgba(255,255,255,0.16)";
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
  gradient.addColorStop(0, "rgba(0,0,0,0.55)");
  gradient.addColorStop(0.55, "rgba(0,0,0,0.28)");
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

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    let width = mount.clientWidth || 800;
    let height = mount.clientHeight || 600;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BG);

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

    scene.fog = new THREE.Fog(BG, span * 1.9, span * 6);

    const camera = new THREE.PerspectiveCamera(
      42,
      width / height,
      span / 200,
      span * 20,
    );

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    mount.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 0.5));
    scene.add(new THREE.HemisphereLight(0xa8c0ff, 0x141820, 0.55));
    const key = new THREE.DirectionalLight(0xfff6e8, 1.0);
    key.position.set(1, 2, 1.4).multiplyScalar(span);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x8fb0ff, 0.32);
    fill.position.set(-1, 0.6, -1).multiplyScalar(span);
    scene.add(fill);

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

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(span * 12, span * 12),
      new THREE.MeshBasicMaterial({ color: 0x0c0f14 }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(centre.x, floorY - 3, centre.z);
    scene.add(ground);

    const grid = new THREE.GridHelper(span * 4, 40, 0x2f3a4a, 0x1b2029);
    grid.position.set(centre.x, floorY - 1, centre.z);
    scene.add(grid);

    const shadow = makeContactShadow(spanX, spanY);
    shadow.position.set(centre.x, floorY + 1, centre.z);
    scene.add(shadow);

    const externalMaterial = new THREE.MeshLambertMaterial({ color: 0xd9d4c8 });
    const internalMaterial = new THREE.MeshLambertMaterial({ color: 0xa9a79f });
    const doorMaterial = new THREE.MeshLambertMaterial({
      color: 0x9c6134,
      transparent: true,
      opacity: 0.95,
    });
    const windowMaterial = new THREE.MeshLambertMaterial({
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.5,
    });
    // A ventilator is a louvre light, not glass - opaque enough to read as a
    // separate thing from the window below it, and tinted so the high sill is
    // obvious at a glance in the toilets and kitchen.
    const ventilatorMaterial = new THREE.MeshLambertMaterial({
      color: 0xc4b5fd,
      transparent: true,
      opacity: 0.75,
    });
    // A cased opening has no leaf at all. Rendering it nearly invisible is the
    // honest depiction: there is a hole in the wall and nothing in it.
    const casedOpeningMaterial = new THREE.MeshLambertMaterial({
      color: 0x86efac,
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
    // Label colours are the dark-theme variants of the 2D palette: same hues,
    // lifted until they carry on a near-black plate.
    const openingLabelFor = (kind: string) =>
      kind === "door"
        ? { name: "Door", colour: "#fca5a5" }
        : kind === "ventilator"
          ? { name: "Ventilator", colour: "#c4b5fd" }
          : kind === "opening"
            ? { name: "Opening", colour: "#6ee7b7" }
            : { name: "Window", colour: "#7dd3fc" };
    const floorMaterial = new THREE.MeshLambertMaterial({
      color: 0x3a465c,
      transparent: true,
      opacity: 0.85,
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
      const geometry = new THREE.BoxGeometry(runLength, boxHeight, wall.thickness_mm);
      const mesh = new THREE.Mesh(geometry, material);
      const dir = wallDirection(wall);
      const midAlong = (fromMm + toMm) / 2;
      const x = wall.start.x + dir.x * midAlong;
      const y = wall.start.y + dir.y * midAlong;
      mesh.position.set(x, baseOf(wall) + bottomMm + boxHeight / 2, -y);
      mesh.rotation.y = -Math.atan2(dir.y, dir.x);
      group.add(mesh);
    };

    model.walls.forEach((wall) => {
      const material = wall.is_external ? externalMaterial : internalMaterial;
      const total = wallLength(wall);
      const openings = model.openings
        .filter((o) => o.wall_id === wall.id)
        .sort((a, b) => a.distance_along_mm - b.distance_along_mm);

      // Pier between openings, then lintel above and sill below each opening.
      let cursor = 0;
      openings.forEach((opening) => {
        const from = opening.distance_along_mm - opening.width_mm / 2;
        const to = opening.distance_along_mm + opening.width_mm / 2;
        addBox(wall, cursor, Math.max(cursor, from), 0, wall.height_mm, material);
        if (opening.sill_mm > 0) {
          addBox(wall, from, to, 0, opening.sill_mm, material);
        }
        const head = opening.sill_mm + opening.height_mm;
        if (head < wall.height_mm) {
          addBox(wall, from, to, head, wall.height_mm, material);
        }
        addOpeningPanel(wall, opening, from, to);
        cursor = Math.max(cursor, to);
      });
      addBox(wall, cursor, total, 0, wall.height_mm, material);
    });

    function addOpeningPanel(wall: Wall, opening: Opening, from: number, to: number) {
      const material = openingMaterialFor(opening.kind);
      const geometry = new THREE.BoxGeometry(
        to - from,
        opening.height_mm,
        Math.min(60, wall.thickness_mm * 0.5),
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
      const mesh = new THREE.Mesh(new THREE.ShapeGeometry(shape), material);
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
        space.confidence < 0.5 ? "#fbbf24" : "#e9edf3",
        labelWidth,
      );
      label.rotation.x = -Math.PI / 2;
      (label.material as THREE.MeshBasicMaterial).side = THREE.DoubleSide;
      label.position.set(centreOfSpace.x, baseOf(space) + 12, -centreOfSpace.y);
      group.add(label);
    });

    // Door and window tags, so openings are identifiable without counting panes.
    model.openings.forEach((opening) => {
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
    const stairMaterial = new THREE.MeshLambertMaterial({ color: 0x8e97a6 });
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
        const geometry = new THREE.BoxGeometry(
          alongX ? going : flightWidth,
          top,
          alongX ? flightWidth : going,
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
        "#cbd5e1",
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
    const chajjaMaterial = new THREE.MeshLambertMaterial({
      color: 0xbdb8ab,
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

    scene.add(group);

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
    const pivot = new THREE.Vector3(
      centre.x,
      floorY + buildingHeight * 0.38,
      centre.z,
    );

    const state = { azimuth: Math.PI * 0.75, elevation: 0.6, radius: span * 1.7 };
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
        target.azimuth = Math.PI * 0.75;
        target.elevation = 0.6;
        target.radius = span * 1.7;
      } else if (preset === "top") {
        target.azimuth = Math.PI * 1.5;
        target.elevation = 1.45;
        target.radius = span * 1.5;
      } else {
        target.azimuth = Math.PI * 1.5;
        target.elevation = 0.14;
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
      </div>
      <p className="hud-hint">drag to orbit · scroll to zoom</p>
    </div>
  );
}
