# read_ifc

`read_ifc` (`src/bimpolars/ifc.py`) reads an IFC with ifcopenshell, the `[ifc]` extra:
`bimpolars.__getattr__` imports the module when `read_ifc` is first looked up. Its rows are
every `IfcProduct`, openings included ([frame.md](frame.md)).

## Attributes

`read_ifc` adds the set `properties.ATTRIBUTES_PSET` (`attributes`) with the `PredefinedType`
of `ifcopenshell.util.element.get_predefined_type` (the type's, `ObjectType` for USERDEFINED),
because the LightBIM class table keys `IfcSlab.BASESLAB` (a raft) on it.

## parent_id

`parent_id` is `ifcopenshell.util.element.get_parent`: the aggregate, the nest, the voided
element, the host of a filling, else the spatial container. A window that fills an opening
points to the wall, not to the opening, so that a frame without openings still has every
parent. The row under `IfcProject` has none, because the project is no product.

## native_geom

`native_geom` stores the geometry of an element in the format it was delivered in (joost, #82): for
`read_ifc` that's IFC. It's a List of `frame.NATIVE_SHAPE_DTYPE`, one per shape representation, whatever
its RepresentationIdentifier (`role` is that name in lower case).

- `data` is a small IFC file that `ifc._ShapeFile` writes from the model's own lines: `#1` is the
  IfcShapeRepresentation, `#2` the project with its units and contexts, and then what the
  representation refers to. The lines are numbered anew, so shapes that the model repeats are equal
  byte for byte and Parquet compresses them away.
- The OwnerHistory of the project is left out: it names people. IFC2X3 requires one, so a strict
  validator complains about these files. ifcopenshell reads them.
- An entity doesn't keep its `ifcopenshell.file` alive: give the file of `from_string` a name as long
  as you use its entities.
- `matrix` is the placement of the product, column-major.
- Styles aren't in it: an IfcStyledItem refers to the solid, and not the other way around.

`ifc.extrusions(data)` reads the extruded solids of a body for LightBIM ([lightbim.md](lightbim.md)):

- Mapped items resolved recursively; a DIFFERENCE or INTERSECTION `IfcBooleanResult` reduced
  to its first operand (`clipped`), a UNION to both operands.
- The profile as a shapely Polygon: rectangle and hollow, circle and hollow,
  I-shape and asymmetric I-shape in IFC2X3's and IFC4's attribute names, arbitrary closed with
  voids; polylines, composite curves, trimmed circles and lines, indexed poly curves; arcs at
  11.25 degrees. That's only for the axis: the exact curve stays in `data`.
- Other items (breps, revolved and tapered solids) and profiles it cannot outline are skipped.

What `read_speckle` stores in `native_geom`: [speckle.md](speckle.md).
