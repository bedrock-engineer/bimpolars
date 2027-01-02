---
title: LightBIM
description: Building elements as lines and planes, for structural analysis.
---

`with_lightbim` reduces every [element](../reference/glossary.md#element) the way a structural analysis model does:

```python
bimdf = bim.with_lightbim(bim.read_ifc("sixty5.ifc"))
bimdf.select(
    bim.prop("name", "text"),
    pl.col("lightbim_kind").struct.unnest(),  # member, role, load_bearing
    pl.col("lightbim_qa").struct.unnest(),  # rule, source, deviation
)
```

- `lightbim`: a `geopolars.Wkb` column (ISO WKB with Z) in the BIM CRS, since it holds lines
  and polygons, which no one native geopolars type does. The [`member`](../reference/glossary.md#member) of `lightbim_kind` sets it: a
  `curve` (beam, column, brace, pile) is a `LINESTRING Z` along its axis, a `surface` (slab,
  wall, plate, roof) a `POLYGON Z` on its midplane with the holes and parts of its mesh (a wall
  with windows), a `support` (footing, raft) the footprint at its bearing level (the bottom of
  the mesh), a `mass` the footprint at the height of its center of gravity.
- `lightbim_kind`: `{member, role, load_bearing}` with `member` and `role` Enums. The member
  comes from, in order: the `kind` expression the caller passes (a Struct of any of the three
  fields, or a String member, null where it has no say); the class table
  `bimpolars.lightbim.CLASSES` (IFC classes, with the predefined type where it matters:
  `IfcSlab.BASESLAB` is a raft, and Revit categories); the shape of the mesh (the tightest of
  an upright box and a box along its principal axes, snapped to the model axes within 5
  degrees: a surface when the smallest extent is 4 times smaller than the middle one, else a
  curve when the middle is 4 times smaller than the largest, else a mass). A role the table
  leaves open (`IfcMember`, Revit `Structural Framing`), or that a `kind` member other than
  the table's drops, follows the angle of the axis; `load_bearing` comes from the
  `LoadBearing` of a `Pset_` set (`Pset_WallCommon`), else of any other set, else the Revit
  `Structural` parameter, else the table. Openings, spaces and reinforcement are no members:
  their columns are null, as they are for rows without a mesh. The class table and
  `load_bearing` read `properties`: without that column a base slab is a floor.
- `lightbim_qa`: `{rule, source, deviation}`. `rule` says what decided the member (`kind`,
  `class` or `shape`), `source` what placed the axis or plane (`extrusion` from `native_geom`,
  `extrusion, cuts ignored` when the IFC clipped the extrusion, or `mesh` from the box around it),
  and `deviation` how far, in CRS units, the farthest vertex of the mesh lies from the axis
  (half the section's diagonal) or the plane (half the thickness), or above the bearing level
  (the height of a footing), or from the center of gravity's height (a mass; the center of
  the box around the mesh when the mesh is not closed).

The axis or the plane comes from the element's largest extrusion where the IFC in `native_geom` has one,
else from the box. Reading it takes ifcopenshell (`bimpolars[ifc]`), also for a DataFrame from a
Parquet file; the extent always comes from the mesh, so a clipped beam ends where its
mesh ends. On the Sixty5 structural model every beam, column and pile is a curve on its axis,
every floor and wall a surface on its midplane, and every footing and base slab a support at
its bottom; the reduction takes 2 s on top of the 4 s of the footprints.

**Known limitations.** One straight axis or one flat plane per element: walls with a bent
midline (L, T, curved) and folded slabs or curved beams are reduced wrongly
([bimpolars#3](https://github.com/bedrock-engineer/bimpolars/issues/3)). Only extrusions
are read from the IFC; other bodies place their axis from the box around the mesh.
