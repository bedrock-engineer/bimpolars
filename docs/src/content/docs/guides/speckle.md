---
title: Speckle
description: Read a Speckle version into a DataFrame.
---

`read_speckle` reads a [Speckle](https://speckle.systems) version without specklepy, from the
version's [v3 objects](../reference/glossary.md#speckle-v3-objects): the JSON graph of a root collection, `DataObject`s with their
`displayValue` meshes, and [instances](../reference/glossary.md#speckle-instance) (`InstanceProxy`, `InstanceDefinitionProxy`). The objects
come from a local copy of a Speckle download (`version_objects`), or from the version's
[bundle](../reference/glossary.md#speckle-bundle), the Parquet tables Speckle 4 publishes instead, built into objects with specklepy by
`bimpolars.speckle.bundle_objects` (the `[speckle]` extra).

```python
import polars as pl
import bimpolars as bim
from bimpolars import data

arch = data.RVT_SPECKLE_ARCH  # the Revit Advanced Sample, architecture
objects = bim.version_objects(data.fetch(data.RVT_SPECKLE_V3_OBJECTS), arch.version_id)
bimdf = bim.read_speckle(objects, data.fetch_bundle(arch.bundle))
bimdf.filter(pl.col("class") == "Walls").select(
    "id",
    "parent_id",  # the level: a row with class "Levels"
    bim.prop("name", "text"),
    family=bim.prop("object.family", "text"),
    volume=bim.prop("properties.Parameters.Instance Parameters.Dimensions.Volume", "number"),
)

from bimpolars.speckle import bundle_objects  # the [speckle] extra

bundle = f"{data.DATA_URL}{arch.bundle}"  # the bundle's folder, or its URL in the bucket
same = bim.read_speckle(bundle_objects(bundle), bundle)
same.equals(bimdf)  # True: the bucket's objects were built the same way
```

- One row per element: the objects under the root's `elements`, collections traversed, the
  objects that belong to an instance definition left out. An `InstanceProxy` is expanded in
  place: its definition's meshes (nested instances included), moved by its transform and
  scaled from their `units` to the model's. A placement named `<applicationId>-instance-N`
  folds into the row of `<applicationId>`, so an element placed several times is one row with
  one merged mesh. `id` is the `applicationId` (the Revit UniqueId).
- With a bundle, the elements the bundle knows but the version has no object for (Revit
  elements specklepy builds no object for: curtain walls, room separations, MEP systems, wires and
  circuits) get rows too, with the bundle's category, name, properties and level and a null
  `mesh`, so that `read_speckle` and `read_ifc` both give one row per element of the model.
- `class`: the object's `category`, else the Revit category the bundle has for it, else the
  `speckle_type`. The bundle is where the instances get theirs: specklepy's `Model.to_base()` gives
  an `InstanceProxy` nothing but its transform.
- `properties`: the object's `name`, and every other value under its dotted path in the property
  tree: `properties.elementId` is directly in the object's property bag,
  `properties.Parameters.Instance Parameters.Dimensions.Volume` in a group of it, and
  `object.family` is one of the object's own fields. The path is the one in the bundle's eav `path`
  column. The bundle's values (type parameters
  included, instance values winning) fill the rows the objects leave bare. A property is a
  number only when the bundle has a number for every value of it (`elementId`); otherwise it is
  text, also where the object carries a number, so a Mark `"129"` stays text next to `"104A"`
  and `name` never becomes a number. A value keeps the unit Revit states for its parameter
  (the eav `unit` column: lengths in millimeters, areas in square meters, volumes in cubic
  meters, the `Volume` above included); it is not scaled to the model unit.
- With a bundle, the levels (the envelope's level nodes) become rows of class `Levels` with
  their name and `elevation` as properties and the id `level-<node id>`, and `parent_id` points at
  what an element is part of (the curtain wall of a mullion, the railing of a handrail), else at its
  level. Without a bundle `parent_id` is null and there are no
  levels.
- `mesh` and `bbox` in the model's CRS; quads and n-gons are fan-triangulated. A material is the
  `RenderMaterial` the root's `renderMaterialProxies` give the mesh, its element or its
  instance; a definition's mesh without one gets, with a bundle, the material the envelope
  attaches to the bundle geometry it came from (`def-geo-<geometry index>`). The first proxy
  that targets an element wins when several do, and specklepy gives every mesh of an element
  the element's applicationId, so a layered wall, floor or ceiling (one proxy per layer) is
  painted in its first layer's material; a material per layer needs the bundle's `DISPLAY`
  order (bimpolars#20).
- The CRS is a plain engineering CRS in the root's `units` (else the bundle's, else the unit
  most meshes name, else meters), anchored at Revit's project base point: the model's own
  coordinates. The geolocation
  of a Revit model is never used (the MEP sample sits at Revit's Munich default). Revit exports
  IFC in shared coordinates, so to compare with `read_ifc`, move the Speckle model by the
  bundle's `modelPlacement.options.sharedCoordinates.transform`; on the RVT Advanced Sample
  the plan extents then agree to the micrometer and 85 % of the elements matched by IfcGUID
  within 1 mm.
- `bundle_objects` builds the objects from a bundle on disk with specklepy's `Model.to_base()`
  (specklepy calls it a projection), serialized as a Speckle send would, and restores two
  things `to_base` loses. An element placed as
  an instance keeps the geometry it carries itself: Revit puts structural framing, columns and
  foundations on the element with an empty definition (841 of the 935 elements of the
  structural sample), which `to_base` leaves without geometry; it becomes a DataObject under
  the element's id, the first placement is renamed `<id>-instance-0`, and the two fold into
  one row. And the geometry of an instance definition gets the material the envelope attaches
  to it, so family instances are colored without the bundle at hand. The bucket's
  `speckle-v3-objects.parquet` was built this way, so both routes give equal frames.

## Get the original geometry back

`mesh` is the shape as triangles, for drawing. `native_geom` keeps the geometry that the bundle has for an
element: the SGEO, Speckle's binary geometry format, without any change. It's a list, because one element
can have several geometries. It needs the bundle, because the v3 objects don't contain SGEO.

specklepy can read SGEO:

```python
from specklepy.bundle import sgeo

wall = bimdf.filter(pl.col("class") == "Walls").row(0, named=True)
shape = wall["native_geom"][0]
mesh = sgeo.decode(shape["data"])
shape["role"], shape["format"], type(mesh).__name__, mesh.units, len(mesh.vertices) // 3
```

```text
('body', 'speckle/sgeo', 'Mesh', 'mm', 34)
```

So this wall was delivered as a mesh, as is everything in this model. The coordinates in `data` are those of the bundle, in the unit that the SGEO names. `matrix` puts the shape
in its place in the BIM CRS, and is stored column by column, like the `matrix` of a [mesh](../meshes.md).
