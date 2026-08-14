"""Stage 9 - Write IFC4.

What "a real BIM file, not a mesh" means concretely, and what this writer does
about each part:

* **Walls are objects with an axis.** Every ``IfcWallStandardCase`` gets *two*
  shape representations: an ``Axis`` (the centreline, as an ``IfcPolyline``) and
  a ``Body`` (an ``IfcExtrudedAreaSolid`` swept from a rectangle profile). Revit
  and ArchiCAD read the Axis to know where the wall's locating line is, which is
  what makes the wall *editable* on import instead of a dumb solid. Emitting
  only a Body is the single most common way a "valid" IFC turns out to be
  useless to an architect.
* **Openings genuinely void their host.** ``IfcOpeningElement`` +
  ``IfcRelVoidsElement``, with the door or window then attached by
  ``IfcRelFillsElement``. The hole is a real boolean in the wall, so quantity
  takeoff nets it off automatically.
* **Spaces know their area.** ``IfcSpace`` with an ``IfcElementQuantity``
  carrying ``NetFloorArea`` and ``GrossFloorArea``, plus ``Pset_SpaceCommon``.
  That is what a quantity surveyor actually queries.
* **The spatial tree is complete.** Project -> Site -> Building -> Storey, with
  ``IfcRelAggregates`` down the tree and ``IfcRelContainedInSpatialStructure``
  for the physical elements. Viewers that show an empty model are almost always
  looking at a file with a broken spatial tree.

Units are millimetres throughout, declared in ``IfcUnitAssignment`` via a
``MILLI`` prefix on ``METRE``, matching Indian CAD practice.

Determinism
-----------
GlobalIds are derived from a SHA-256 of the element's stable identity rather than
``uuid4``, so converting the same plan twice byte-compares equal apart from the
timestamp. That is the brief's "same input gives the same building", enforced at
the file level.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import ifcopenshell
import ifcopenshell.guid

from plan2ifc.domain import BuildingModel, Opening, Space, Wall, ensure_ccw
from plan2ifc.semantics import lexicon

SCHEMA = "IFC4"
_ORIGIN = (0.0, 0.0, 0.0)


@dataclass
class IfcWriteResult:
    path: Path
    entity_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def deterministic_guid(*parts: str) -> str:
    """A stable IfcGloballyUniqueId from the element's identity.

    IFC GUIDs are 22-character base64 of 128 bits. We hash the identity and feed
    the first 16 bytes through IfcOpenShell's compressor, which gives a valid,
    collision-resistant and *reproducible* id.
    """
    digest = hashlib.sha256("|".join(parts).encode()).digest()[:16]
    return ifcopenshell.guid.compress(digest.hex())


class IfcBuilder:
    """Thin, explicit wrapper over ifcopenshell's low-level entity creation.

    Deliberately not using the high-level ``ifcopenshell.api`` for the geometry:
    the api layer is convenient but hides exactly the representation details
    (Axis vs Body, profile placement, void booleans) that decide whether the file
    is editable downstream. Writing them out is the point.
    """

    def __init__(self, model: BuildingModel) -> None:
        self.model = model
        self.file = ifcopenshell.file(schema=SCHEMA)
        self._project_key = f"{model.source_name}:{model.scale.mm_per_px:.6f}"
        self._setup_header()

    # -- header, units, contexts ------------------------------------------- #
    def _setup_header(self) -> None:
        f = self.file

        self.person = f.create_entity("IfcPerson", FamilyName="BuildFlow", GivenName="Pipeline")
        self.organisation = f.create_entity("IfcOrganization", Name="BuildFlow")
        person_and_org = f.create_entity(
            "IfcPersonAndOrganization", ThePerson=self.person, TheOrganization=self.organisation
        )
        application = f.create_entity(
            "IfcApplication",
            ApplicationDeveloper=self.organisation,
            Version="0.1.0",
            ApplicationFullName="BuildFlow plan2ifc",
            ApplicationIdentifier="plan2ifc",
        )
        self.owner_history = f.create_entity(
            "IfcOwnerHistory",
            OwningUser=person_and_org,
            OwningApplication=application,
            ChangeAction="ADDED",
            CreationDate=int(time.time()),
        )

        # Millimetres, square millimetres, cubic millimetres, radians.
        length = f.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Prefix="MILLI", Name="METRE")
        area = f.create_entity("IfcSIUnit", UnitType="AREAUNIT", Prefix="MILLI", Name="SQUARE_METRE")
        volume = f.create_entity("IfcSIUnit", UnitType="VOLUMEUNIT", Prefix="MILLI", Name="CUBIC_METRE")
        angle = f.create_entity("IfcSIUnit", UnitType="PLANEANGLEUNIT", Name="RADIAN")
        units = f.create_entity("IfcUnitAssignment", Units=[length, area, volume, angle])

        self.origin_placement = self._axis_placement_3d(_ORIGIN)

        self.model_context = f.create_entity(
            "IfcGeometricRepresentationContext",
            ContextType="Model",
            CoordinateSpaceDimension=3,
            Precision=1e-5,
            WorldCoordinateSystem=self.origin_placement,
            TrueNorth=f.create_entity("IfcDirection", DirectionRatios=[0.0, 1.0]),
        )
        self.body_context = f.create_entity(
            "IfcGeometricRepresentationSubContext",
            ContextIdentifier="Body",
            ContextType="Model",
            ParentContext=self.model_context,
            TargetView="MODEL_VIEW",
        )
        self.axis_context = f.create_entity(
            "IfcGeometricRepresentationSubContext",
            ContextIdentifier="Axis",
            ContextType="Model",
            ParentContext=self.model_context,
            TargetView="GRAPH_VIEW",
        )

        self.project = f.create_entity(
            "IfcProject",
            GlobalId=self._guid("project"),
            OwnerHistory=self.owner_history,
            Name=f"{self.model.source_name} - converted from 2D plan",
            Description=(
                f"Generated by BuildFlow plan2ifc. Scale {self.model.scale.mm_per_px:.4f} mm/px "
                f"via {self.model.scale.method.value} "
                f"(confidence {self.model.scale.confidence:.0%})."
            ),
            RepresentationContexts=[self.model_context],
            UnitsInContext=units,
        )

    # -- spatial tree ------------------------------------------------------- #
    def build_spatial_structure(self) -> None:
        f = self.file
        self.site = f.create_entity(
            "IfcSite",
            GlobalId=self._guid("site"),
            OwnerHistory=self.owner_history,
            Name="Site",
            ObjectPlacement=f.create_entity("IfcLocalPlacement", RelativePlacement=self.origin_placement),
            CompositionType="ELEMENT",
        )
        self.building = f.create_entity(
            "IfcBuilding",
            GlobalId=self._guid("building"),
            OwnerHistory=self.owner_history,
            Name="Building",
            ObjectPlacement=f.create_entity(
                "IfcLocalPlacement",
                PlacementRelTo=self.site.ObjectPlacement,
                RelativePlacement=self.origin_placement,
            ),
            CompositionType="ELEMENT",
        )
        # One IfcBuildingStorey per level, every one of them aggregated to the
        # building by a *single* IfcRelAggregates. Emitting one relationship per
        # storey is the same schema mistake as one IfcRelDefinesByType per wall:
        # the file opens, and the storeys arrive as siblings of the building
        # rather than children of it.
        self._storey_entities: dict[str, object] = {}
        for storey in self.model.storeys:
            self._storey_entities[storey.id] = f.create_entity(
                "IfcBuildingStorey",
                GlobalId=self._guid("storey", storey.id),
                OwnerHistory=self.owner_history,
                Name=storey.name,
                Description="; ".join(storey.notes) or None,
                ObjectPlacement=f.create_entity(
                    "IfcLocalPlacement",
                    PlacementRelTo=self.building.ObjectPlacement,
                    RelativePlacement=self._axis_placement_3d((0.0, 0.0, storey.elevation_mm)),
                ),
                CompositionType="ELEMENT",
                Elevation=storey.elevation_mm,
            )
        self._aggregate("proj-site", self.project, [self.site])
        self._aggregate("site-bldg", self.site, [self.building])
        self._aggregate("bldg-storey", self.building, list(self._storey_entities.values()))

    # -- walls -------------------------------------------------------------- #
    def add_walls(self) -> list:
        f = self.file
        entities = []
        wall_types: dict[float, object] = {}
        instances_by_type: dict[float, list] = {}

        for wall in self.model.walls:
            thickness_key = round(wall.thickness_mm, 1)
            if thickness_key not in wall_types:
                wall_types[thickness_key] = self._wall_type(thickness_key)
                instances_by_type[thickness_key] = []

            placement = f.create_entity(
                "IfcLocalPlacement",
                PlacementRelTo=self._storey_entity(wall).ObjectPlacement,
                # The wall's own frame: origin at wall.start, +X along the wall.
                # Everything else about the wall is then expressed in local
                # coordinates, which is what lets a viewer edit its length.
                RelativePlacement=self._axis_placement_3d(
                    (wall.start.x, wall.start.y, 0.0),
                    ref_direction=(wall.direction.x, wall.direction.y, 0.0),
                ),
            )

            axis_rep = f.create_entity(
                "IfcShapeRepresentation",
                ContextOfItems=self.axis_context,
                RepresentationIdentifier="Axis",
                RepresentationType="Curve2D",
                Items=[
                    f.create_entity(
                        "IfcPolyline",
                        Points=[
                            f.create_entity("IfcCartesianPoint", Coordinates=[0.0, 0.0]),
                            f.create_entity("IfcCartesianPoint", Coordinates=[wall.length_mm, 0.0]),
                        ],
                    )
                ],
            )

            profile = f.create_entity(
                "IfcRectangleProfileDef",
                ProfileType="AREA",
                ProfileName=f"Wall {thickness_key:.0f}mm",
                Position=f.create_entity(
                    "IfcAxis2Placement2D",
                    Location=f.create_entity(
                        "IfcCartesianPoint", Coordinates=[wall.length_mm / 2.0, 0.0]
                    ),
                ),
                XDim=wall.length_mm,
                YDim=wall.thickness_mm,
            )
            solid = f.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=profile,
                Position=self._axis_placement_3d(_ORIGIN),
                ExtrudedDirection=f.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
                Depth=wall.height_mm,
            )
            body_rep = f.create_entity(
                "IfcShapeRepresentation",
                ContextOfItems=self.body_context,
                RepresentationIdentifier="Body",
                RepresentationType="SweptSolid",
                Items=[solid],
            )

            entity = f.create_entity(
                "IfcWallStandardCase",
                GlobalId=self._guid("wall", self._key(wall)),
                OwnerHistory=self.owner_history,
                Name=(
                    f"Parapet {thickness_key:.0f}mm"
                    if wall.is_parapet
                    else f"{'External' if wall.is_external else 'Internal'} "
                    f"Wall {thickness_key:.0f}mm"
                ),
                ObjectPlacement=placement,
                Representation=f.create_entity(
                    "IfcProductDefinitionShape", Representations=[axis_rep, body_rep]
                ),
                # IFC4 has the classification, so a 1200 mm run says what it is
                # rather than leaving a reader to infer it from the height.
                PredefinedType="PARAPET" if wall.is_parapet else "STANDARD",
            )
            instances_by_type[thickness_key].append(entity)
            self._add_pset(
                f"wall-pset-{self._key(wall)}",
                entity,
                "Pset_WallCommon",
                {
                    "IsExternal": ("IfcBoolean", wall.is_external),
                    # A parapet holds nothing up, whichever side of the envelope
                    # it is on.
                    "LoadBearing": (
                        "IfcBoolean", wall.is_external and not wall.is_parapet
                    ),
                    "ThermalTransmittance": None,
                    "Reference": ("IfcLabel", f"{thickness_key:.0f}mm"),
                },
            )
            self._add_pset(
                f"wall-prov-{self._key(wall)}",
                entity,
                "Pset_BuildFlowProvenance",
                {
                    "DetectionConfidence": ("IfcReal", round(wall.confidence, 3)),
                    "SourceStage": ("IfcLabel", "vectorise"),
                    "Notes": ("IfcText", "; ".join(wall.notes) or "none"),
                },
            )
            self._add_wall_quantities(wall, entity)
            entities.append(entity)

        # IFC4 declares IfcTypeObject.Types as SET [0:1] OF IfcRelDefinesByType:
        # a type may be referenced by *at most one* relationship, which then
        # lists every instance in RelatedObjects. Emitting one relationship per
        # wall is a schema violation - it validates as an error in IfcOpenShell
        # and is the kind of thing that makes a file open with warnings in Revit.
        for thickness_key, instances in instances_by_type.items():
            if instances:
                self._relate_type(f"wall-type-{thickness_key}", wall_types[thickness_key], instances)

        # ``entities`` stays positionally aligned with ``model.walls`` because
        # add_openings zips the two together to find each opening's host.
        self._contain("walls", list(zip(self.model.walls, entities)))
        return entities

    def _wall_type(self, thickness_mm: float):
        f = self.file
        wall_type = f.create_entity(
            "IfcWallType",
            GlobalId=self._guid("walltype", f"{thickness_mm}"),
            OwnerHistory=self.owner_history,
            Name=f"WAL-{thickness_mm:.0f}",
            Description=f"{thickness_mm:.0f} mm masonry wall",
            PredefinedType="STANDARD",
        )
        material = f.create_entity(
            "IfcMaterial",
            Name="Brick Masonry" if thickness_mm >= 200 else "Block Masonry",
            Category="masonry",
        )
        layer = f.create_entity(
            "IfcMaterialLayer", Material=material, LayerThickness=thickness_mm, IsVentilated=False
        )
        layer_set = f.create_entity(
            "IfcMaterialLayerSet", MaterialLayers=[layer], LayerSetName=f"WAL-{thickness_mm:.0f}"
        )
        f.create_entity(
            "IfcRelAssociatesMaterial",
            GlobalId=self._guid("mat", f"{thickness_mm}"),
            OwnerHistory=self.owner_history,
            RelatedObjects=[wall_type],
            RelatingMaterial=layer_set,
        )
        return wall_type

    def _add_wall_quantities(self, wall: Wall, entity) -> None:
        f = self.file
        net_area = wall.length_mm * wall.height_mm
        for opening in self.model.openings_of(wall.id):
            net_area -= opening.width_mm * opening.height_mm
        quantities = [
            f.create_entity("IfcQuantityLength", Name="Length", LengthValue=round(wall.length_mm, 2)),
            f.create_entity("IfcQuantityLength", Name="Width", LengthValue=round(wall.thickness_mm, 2)),
            f.create_entity("IfcQuantityLength", Name="Height", LengthValue=round(wall.height_mm, 2)),
            f.create_entity("IfcQuantityArea", Name="NetSideArea", AreaValue=round(max(net_area, 0.0), 2)),
            f.create_entity(
                "IfcQuantityVolume", Name="NetVolume",
                VolumeValue=round(max(net_area, 0.0) * wall.thickness_mm, 2),
            ),
        ]
        element_quantity = f.create_entity(
            "IfcElementQuantity",
            GlobalId=self._guid("wallqto", self._key(wall)),
            OwnerHistory=self.owner_history,
            Name="Qto_WallBaseQuantities",
            Quantities=quantities,
        )
        f.create_entity(
            "IfcRelDefinesByProperties",
            GlobalId=self._guid("wallqtorel", self._key(wall)),
            OwnerHistory=self.owner_history,
            RelatedObjects=[entity],
            RelatingPropertyDefinition=element_quantity,
        )

    # -- openings ----------------------------------------------------------- #
    def add_openings(self, wall_entities: list) -> None:
        f = self.file
        by_id = {wall.id: entity for wall, entity in zip(self.model.walls, wall_entities)}
        fillings = []

        for opening in self.model.openings:
            wall = self.model.wall_by_id(opening.wall_id)
            wall_entity = by_id.get(opening.wall_id)
            if wall is None or wall_entity is None:
                continue

            # The void is expressed in the *wall's* local frame: +X along the
            # wall, so the opening's position is simply its distance along.
            void_placement = f.create_entity(
                "IfcLocalPlacement",
                PlacementRelTo=wall_entity.ObjectPlacement,
                RelativePlacement=self._axis_placement_3d(
                    (opening.distance_along_mm, 0.0, opening.sill_mm)
                ),
            )
            profile = f.create_entity(
                "IfcRectangleProfileDef",
                ProfileType="AREA",
                XDim=opening.width_mm,
                # Overshoot the wall thickness so the boolean cuts cleanly through
                # both faces instead of leaving a co-planar sliver, which is what
                # makes some viewers render a "ghost" pane in the doorway.
                YDim=wall.thickness_mm + 20.0,
            )
            solid = f.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=profile,
                Position=self._axis_placement_3d(_ORIGIN),
                ExtrudedDirection=f.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
                Depth=opening.height_mm,
            )
            void = f.create_entity(
                "IfcOpeningElement",
                GlobalId=self._guid("void", self._key(opening)),
                OwnerHistory=self.owner_history,
                Name=f"{opening.kind.title()} opening",
                ObjectPlacement=void_placement,
                Representation=f.create_entity(
                    "IfcProductDefinitionShape",
                    Representations=[
                        f.create_entity(
                            "IfcShapeRepresentation",
                            ContextOfItems=self.body_context,
                            RepresentationIdentifier="Body",
                            RepresentationType="SweptSolid",
                            Items=[solid],
                        )
                    ],
                ),
                PredefinedType="OPENING",
            )
            f.create_entity(
                "IfcRelVoidsElement",
                GlobalId=self._guid("voidrel", self._key(opening)),
                OwnerHistory=self.owner_history,
                RelatingBuildingElement=wall_entity,
                RelatedOpeningElement=void,
            )

            # A cased opening gets **no filling at all**. An IfcOpeningElement
            # with no IfcRelFillsElement is precisely what a cased opening is in
            # IFC: a void in the wall with nothing in it. It used to be written
            # as an IfcDoor carrying OperationType=NOTDEFINED, which says the
            # right thing semantically and then contradicts itself
            # geometrically, because the filling still had a 50 mm panel swept
            # across the whole void - and a panel across the void is a door leaf
            # to every viewer that renders the file. That is what put a door
            # across simple.pdf's Pooja Room, which the drawing leaves open.
            if opening.kind == "opening":
                continue

            filler = self._filling_element(opening, wall, void_placement)
            f.create_entity(
                "IfcRelFillsElement",
                GlobalId=self._guid("fillrel", self._key(opening)),
                OwnerHistory=self.owner_history,
                RelatingOpeningElement=void,
                RelatedBuildingElement=filler,
            )
            fillings.append((opening, filler))

        if fillings:
            self._contain("openings", fillings)

    def _filling_element(self, opening: Opening, wall: Wall, void_placement):
        f = self.file
        is_door = opening.kind == "door"
        panel_thickness = 50.0
        profile = f.create_entity(
            "IfcRectangleProfileDef",
            ProfileType="AREA",
            XDim=opening.width_mm,
            YDim=panel_thickness,
        )
        solid = f.create_entity(
            "IfcExtrudedAreaSolid",
            SweptArea=profile,
            Position=self._axis_placement_3d(_ORIGIN),
            ExtrudedDirection=f.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
            Depth=opening.height_mm,
        )
        representation = f.create_entity(
            "IfcProductDefinitionShape",
            Representations=[
                f.create_entity(
                    "IfcShapeRepresentation",
                    ContextOfItems=self.body_context,
                    RepresentationIdentifier="Body",
                    RepresentationType="SweptSolid",
                    Items=[solid],
                )
            ],
        )
        placement = f.create_entity(
            "IfcLocalPlacement",
            PlacementRelTo=void_placement.PlacementRelTo,
            RelativePlacement=void_placement.RelativePlacement,
        )
        # The tag the drawing printed, if we read one. Carrying it into
        # Reference is the difference between a reviewer seeing "1050x2100" and
        # seeing "MD" - the latter is checkable against the paper drawing.
        tag = next(
            (n.split("=", 1)[1] for n in opening.notes if n.startswith("tag=")), ""
        )
        label = f"{opening.width_mm:.0f}x{opening.height_mm:.0f}"
        common = {
            "IsExternal": ("IfcBoolean", wall.is_external),
            "Reference": ("IfcLabel", f"{tag} {label}".strip()),
        }
        if is_door or opening.kind == "opening":
            # A cased opening is still an IfcDoor in IFC4 - there is no separate
            # class for a leafless void - but PredefinedType and OperationType
            # record that it has no leaf, so a viewer does not draw a swing.
            cased = opening.kind == "opening"
            entity = f.create_entity(
                "IfcDoor",
                GlobalId=self._guid("door", self._key(opening)),
                OwnerHistory=self.owner_history,
                Name=f"{tag or ('Opening' if cased else 'Door')} {label}".strip(),
                ObjectPlacement=placement,
                Representation=representation,
                OverallHeight=opening.height_mm,
                OverallWidth=opening.width_mm,
                PredefinedType="DOOR",
                OperationType="NOTDEFINED" if cased else "SINGLE_SWING_LEFT",
            )
            self._add_pset(f"door-pset-{self._key(opening)}", entity, "Pset_DoorCommon", common)
        else:
            # A ventilator is wall-mounted, so PredefinedType stays WINDOW.
            # What distinguishes it in the model is the high sill applied in
            # stage 8 and the name, not a different IFC class.
            ventilator = opening.kind == "ventilator"
            entity = f.create_entity(
                "IfcWindow",
                GlobalId=self._guid("window", self._key(opening)),
                OwnerHistory=self.owner_history,
                Name=f"{tag or ('Ventilator' if ventilator else 'Window')} {label}".strip(),
                ObjectPlacement=placement,
                Representation=representation,
                OverallHeight=opening.height_mm,
                OverallWidth=opening.width_mm,
                PredefinedType="WINDOW",
                PartitioningType="SINGLE_PANEL",
            )
            self._add_pset(f"win-pset-{self._key(opening)}", entity, "Pset_WindowCommon", common)

        self._add_pset(
            f"opn-prov-{self._key(opening)}",
            entity,
            "Pset_BuildFlowProvenance",
            {
                "DetectionConfidence": ("IfcReal", round(opening.confidence, 3)),
                "SourceStage": ("IfcLabel", "openings"),
                "Notes": ("IfcText", "; ".join(opening.notes) or "none"),
            },
        )
        return entity

    # -- spaces ------------------------------------------------------------- #
    def add_coverings(self) -> None:
        """Write the chajjas as ``IfcCovering``.

        A sunshade is not a wall, not a slab and not a roof, and modelling it as
        any of those corrupts the quantity takeoff for that type. ``IfcCovering``
        with ``PredefinedType=CLADDING`` is the honest classification: an
        applied, non-structural finish element attached to the building fabric.
        ``ObjectType`` carries the local word, because "chajja" is what the
        drawing and the contractor both call it.

        Each one references its opening in ``Description``, so a reviewer who
        thinks a shade is in the wrong place can find the opening that put it
        there rather than hunting for it in the geometry.
        """
        f = self.file
        entities = []
        for covering in self.model.coverings:
            points = [
                f.create_entity("IfcCartesianPoint", Coordinates=[p.x, p.y])
                for p in covering.polygon
            ]
            points.append(points[0])
            solid = f.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=f.create_entity(
                    "IfcArbitraryClosedProfileDef",
                    ProfileType="AREA",
                    OuterCurve=f.create_entity("IfcPolyline", Points=points),
                ),
                Position=self._axis_placement_3d(_ORIGIN),
                ExtrudedDirection=f.create_entity(
                    "IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]
                ),
                Depth=covering.thickness_mm,
            )
            entity = f.create_entity(
                "IfcCovering",
                GlobalId=self._guid("covering", self._key(covering)),
                OwnerHistory=self.owner_history,
                Name="Chajja",
                ObjectType="Chajja (sunshade)",
                Description=f"Sunshade over {covering.opening_id}",
                ObjectPlacement=f.create_entity(
                    "IfcLocalPlacement",
                    PlacementRelTo=self._storey_entity(covering).ObjectPlacement,
                    RelativePlacement=self._axis_placement_3d(
                        (0.0, 0.0, covering.elevation_mm)
                    ),
                ),
                Representation=f.create_entity(
                    "IfcProductDefinitionShape",
                    Representations=[
                        f.create_entity(
                            "IfcShapeRepresentation",
                            ContextOfItems=self.body_context,
                            RepresentationIdentifier="Body",
                            RepresentationType="SweptSolid",
                            Items=[solid],
                        )
                    ],
                ),
                PredefinedType="CLADDING",
            )
            entities.append((covering, entity))
        self._contain("coverings", entities)

    def add_stairs(self) -> None:
        """Write each flight as an ``IfcStair`` with ``PredefinedType=STRAIGHT_RUN_STAIR``.

        The geometry is honest about what was measured. A plan view gives the
        flight's **footprint** and its **tread count** exactly, and gives its
        climb not at all - that is in the section, which we do not have. So the
        body is the footprint swept the storey height: the volume the stair
        occupies, which is the thing a coordination model needs it for and the
        thing a clash check will ask about. It is deliberately not a modelled
        set of treads, because inventing riser geometry from a floor-to-floor we
        assumed would put numbers in the file that nothing on the drawing
        supports.

        The numbers that *are* the drawing's - tread count, going, width - go on
        a property set where a quantity takeoff can find them.
        """
        f = self.file
        entities = []
        for stair in self.model.stairs:
            points = [
                f.create_entity("IfcCartesianPoint", Coordinates=[p.x, p.y])
                for p in stair.polygon
            ]
            points.append(points[0])
            solid = f.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=f.create_entity(
                    "IfcArbitraryClosedProfileDef",
                    ProfileType="AREA",
                    OuterCurve=f.create_entity("IfcPolyline", Points=points),
                ),
                Position=self._axis_placement_3d(_ORIGIN),
                ExtrudedDirection=f.create_entity(
                    "IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]
                ),
                Depth=self.model.storey_of(stair).height_mm,
            )
            entity = f.create_entity(
                "IfcStair",
                GlobalId=self._guid("stair", self._key(stair)),
                OwnerHistory=self.owner_history,
                Name="Stair",
                ObjectType="Staircase",
                Description=(
                    f"{stair.tread_count} treads at {stair.going_mm:.0f} mm going"
                ),
                ObjectPlacement=f.create_entity(
                    "IfcLocalPlacement",
                    PlacementRelTo=self._storey_entity(stair).ObjectPlacement,
                    RelativePlacement=self._axis_placement_3d(_ORIGIN),
                ),
                Representation=f.create_entity(
                    "IfcProductDefinitionShape",
                    Representations=[
                        f.create_entity(
                            "IfcShapeRepresentation",
                            ContextOfItems=self.body_context,
                            RepresentationIdentifier="Body",
                            RepresentationType="SweptSolid",
                            Items=[solid],
                        )
                    ],
                ),
                PredefinedType="STRAIGHT_RUN_STAIR",
            )
            self._add_pset(
                f"stair-pset-{self._key(stair)}",
                entity,
                "Pset_StairCommon",
                {
                    "NumberOfRiser": ("IfcInteger", stair.tread_count),
                    "NumberOfTreads": ("IfcInteger", stair.tread_count),
                    "RiserHeight": ("IfcReal", stair.rise_mm),
                    "TreadLength": ("IfcReal", stair.going_mm),
                    "NominalWidth": ("IfcReal", stair.width_mm),
                },
            )
            self._add_pset(
                f"stair-prov-{self._key(stair)}",
                entity,
                "Pset_BuildFlowProvenance",
                {
                    "DetectionConfidence": ("IfcReal", round(stair.confidence, 3)),
                    "RiseIsAssumed": ("IfcBoolean", True),
                },
            )
            entities.append((stair, entity))
        self._contain("stairs", entities)

    def add_spaces(self) -> None:
        f = self.file
        entities = []
        for space in self.model.spaces:
            polygon = ensure_ccw(list(space.polygon))
            points = [
                f.create_entity("IfcCartesianPoint", Coordinates=[round(p.x, 3), round(p.y, 3)])
                for p in polygon
            ]
            points.append(points[0])  # IfcArbitraryClosedProfileDef wants a closed polyline
            profile = f.create_entity(
                "IfcArbitraryClosedProfileDef",
                ProfileType="AREA",
                OuterCurve=f.create_entity("IfcPolyline", Points=points),
            )
            solid = f.create_entity(
                "IfcExtrudedAreaSolid",
                SweptArea=profile,
                Position=self._axis_placement_3d(_ORIGIN),
                ExtrudedDirection=f.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
                Depth=self.model.storey_of(space).height_mm,
            )
            entity = f.create_entity(
                "IfcSpace",
                GlobalId=self._guid("space", self._key(space)),
                OwnerHistory=self.owner_history,
                Name=space.name,
                LongName=space.name,
                ObjectPlacement=f.create_entity(
                    "IfcLocalPlacement",
                    PlacementRelTo=self._storey_entity(space).ObjectPlacement,
                    RelativePlacement=self._axis_placement_3d(_ORIGIN),
                ),
                Representation=f.create_entity(
                    "IfcProductDefinitionShape",
                    Representations=[
                        f.create_entity(
                            "IfcShapeRepresentation",
                            ContextOfItems=self.body_context,
                            RepresentationIdentifier="Body",
                            RepresentationType="SweptSolid",
                            Items=[solid],
                        )
                    ],
                ),
                CompositionType="ELEMENT",
                PredefinedType="SPACE",
            )
            self._add_space_quantities(space, entity)
            room_type = lexicon.ALIAS_INDEX.get(space.name.lower().rstrip(" 0123456789"))
            self._add_pset(
                f"space-pset-{self._key(space)}",
                entity,
                "Pset_SpaceCommon",
                {
                    "Reference": ("IfcLabel", space.name),
                    "IsExternal": ("IfcBoolean", bool(room_type and room_type.occupancy == "external")),
                    "PubliclyAccessible": ("IfcBoolean", False),
                    "HandicapAccessible": ("IfcBoolean", False),
                },
            )
            self._add_pset(
                f"space-prov-{self._key(space)}",
                entity,
                "Pset_BuildFlowProvenance",
                {
                    "DetectionConfidence": ("IfcReal", round(space.confidence, 3)),
                    "LabelSource": ("IfcLabel", space.label_source.value),
                    "OcrText": ("IfcText", ", ".join(space.ocr_text) or "none"),
                    "PrintedAreaM2": (
                        ("IfcReal", round(space.printed_area_m2, 3))
                        if space.printed_area_m2 else None
                    ),
                },
            )
            entities.append((space, entity))

        # Spaces aggregate into the storey (they are spatial), they are not
        # "contained in" it the way a wall is. Getting this backwards is why
        # some exports show rooms as loose geometry with no room schedule.
        by_storey: dict[str, list] = {}
        for space, entity in entities:
            by_storey.setdefault(self.model.storey_of(space).id, []).append(entity)
        for storey in self.model.storeys:
            on_storey = by_storey.get(storey.id)
            if on_storey:
                self._aggregate(
                    self._storey_spaces_key(storey),
                    self._storey_entities[storey.id],
                    on_storey,
                )

    def _storey_spaces_key(self, storey) -> str:
        return f"storey-spaces-{storey.id}"

    def _add_space_quantities(self, space: Space, entity) -> None:
        f = self.file
        storey_height_mm = self.model.storey_of(space).height_mm
        area_mm2 = space.area_mm2
        perimeter = sum(
            space.polygon[i].distance_to(space.polygon[(i + 1) % len(space.polygon)])
            for i in range(len(space.polygon))
        )
        quantities = [
            f.create_entity("IfcQuantityArea", Name="NetFloorArea", AreaValue=round(area_mm2, 2)),
            f.create_entity("IfcQuantityArea", Name="GrossFloorArea", AreaValue=round(area_mm2, 2)),
            f.create_entity("IfcQuantityLength", Name="Perimeter", LengthValue=round(perimeter, 2)),
            f.create_entity(
                "IfcQuantityLength", Name="FinishCeilingHeight",
                LengthValue=round(storey_height_mm, 2),
            ),
            f.create_entity(
                "IfcQuantityVolume", Name="GrossVolume",
                VolumeValue=round(area_mm2 * storey_height_mm, 2),
            ),
        ]
        element_quantity = f.create_entity(
            "IfcElementQuantity",
            GlobalId=self._guid("spaceqto", self._key(space)),
            OwnerHistory=self.owner_history,
            Name="Qto_SpaceBaseQuantities",
            Quantities=quantities,
        )
        f.create_entity(
            "IfcRelDefinesByProperties",
            GlobalId=self._guid("spaceqtorel", self._key(space)),
            OwnerHistory=self.owner_history,
            RelatedObjects=[entity],
            RelatingPropertyDefinition=element_quantity,
        )

    # -- helpers ------------------------------------------------------------ #
    @property
    def storey(self):
        """The lowest storey's entity. Kept for callers that predate plurality."""
        return next(iter(self._storey_entities.values()))

    def _storey_entity(self, element):
        """The IfcBuildingStorey an element hangs off.

        Every element placement is *relative to its own storey*, which is what
        makes the level height a property of the storey rather than something
        baked into each element's z. Move a storey and its contents move with it.
        """
        return self._storey_entities[self.model.storey_of(element).id]

    def _guid(self, *parts: str) -> str:
        return deterministic_guid(self._project_key, *parts)

    def _key(self, element) -> str:
        """The file-unique identity of an element: its storey plus its own id.

        Element ids are unique **within a storey**, not within the building. A
        replicated upper floor is a deep copy, so its walls carry the ground
        floor's ids by construction - hash those alone and eight storeys of a
        G+7 collapse onto one set of GlobalIds. IFC requires GlobalId to be
        unique across the file, and the reason this is worth a helper rather
        than a comment is that a file with duplicate GlobalIds still opens: the
        viewer shows one wall where there should be eight, and nothing anywhere
        reports an error. There is no failure mode here that looks like a
        failure, so the fix has to be structural.
        """
        return f"{self.model.storey_of(element).id}:{element.id}"

    def _axis_placement_3d(self, location, ref_direction=None):
        f = self.file
        kwargs = {
            "Location": f.create_entity("IfcCartesianPoint", Coordinates=list(location)),
            "Axis": f.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
        }
        if ref_direction is not None:
            kwargs["RefDirection"] = f.create_entity(
                "IfcDirection", DirectionRatios=list(ref_direction)
            )
        return f.create_entity("IfcAxis2Placement3D", **kwargs)

    def _aggregate(self, key: str, parent, children: list) -> None:
        self.file.create_entity(
            "IfcRelAggregates",
            GlobalId=self._guid("agg", key),
            OwnerHistory=self.owner_history,
            RelatingObject=parent,
            RelatedObjects=children,
        )

    def _contain(self, key: str, pairs: list) -> None:
        """Contain entities in their storeys: one relationship per storey per key.

        Takes ``(domain_element, ifc_entity)`` pairs rather than bare entities
        because containment is the one place the writer has to know which floor
        each element came from and the entity itself does not carry that.
        """
        by_storey: dict[str, list] = {}
        for element, entity in pairs:
            by_storey.setdefault(self.model.storey_of(element).id, []).append(entity)

        for storey in self.model.storeys:
            entities = by_storey.get(storey.id)
            if not entities:
                continue
            self.file.create_entity(
                "IfcRelContainedInSpatialStructure",
                GlobalId=self._contain_guid(key, storey),
                OwnerHistory=self.owner_history,
                RelatingStructure=self._storey_entities[storey.id],
                RelatedElements=entities,
            )

    def _contain_guid(self, key: str, storey) -> str:
        return self._guid("contain", key, storey.id)

    def _relate_type(self, key: str, type_entity, instances: list) -> None:
        self.file.create_entity(
            "IfcRelDefinesByType",
            GlobalId=self._guid("bytype", key),
            OwnerHistory=self.owner_history,
            RelatedObjects=list(instances),
            RelatingType=type_entity,
        )

    def _add_pset(self, key: str, entity, pset_name: str, properties: dict) -> None:
        f = self.file
        single_values = []
        for name, spec in properties.items():
            if spec is None:
                continue
            ifc_type, value = spec
            single_values.append(
                f.create_entity(
                    "IfcPropertySingleValue",
                    Name=name,
                    NominalValue=f.create_entity(ifc_type, value),
                )
            )
        if not single_values:
            return
        pset = f.create_entity(
            "IfcPropertySet",
            GlobalId=self._guid("pset", key),
            OwnerHistory=self.owner_history,
            Name=pset_name,
            HasProperties=single_values,
        )
        f.create_entity(
            "IfcRelDefinesByProperties",
            GlobalId=self._guid("psetrel", key),
            OwnerHistory=self.owner_history,
            RelatedObjects=[entity],
            RelatingPropertyDefinition=pset,
        )


def write_ifc(model: BuildingModel, path: Path) -> IfcWriteResult:
    """Build and write the IFC file. Returns entity counts for the report."""
    builder = IfcBuilder(model)
    builder.build_spatial_structure()
    wall_entities = builder.add_walls()
    builder.add_openings(wall_entities)
    builder.add_coverings()
    builder.add_stairs()
    builder.add_spaces()

    path.parent.mkdir(parents=True, exist_ok=True)
    builder.file.write(str(path))

    counts = {
        entity_type: len(builder.file.by_type(entity_type))
        for entity_type in (
            "IfcWallStandardCase", "IfcDoor", "IfcWindow", "IfcSpace",
            "IfcOpeningElement", "IfcRelVoidsElement", "IfcRelFillsElement",
            "IfcBuildingStorey", "IfcElementQuantity", "IfcPropertySet",
            "IfcCovering", "IfcStair",
        )
    }
    return IfcWriteResult(
        path=path,
        entity_counts=counts,
        notes=[
            f"Wrote {SCHEMA} with {counts['IfcWallStandardCase']} walls, "
            f"{counts['IfcDoor']} doors, {counts['IfcWindow']} windows, "
            f"{counts['IfcSpace']} spaces, {counts['IfcCovering']} chajjas, "
            f"{counts['IfcStair']} stairs"
        ],
    )
