---
title: Speckle
description: Read a Speckle version into a BimDataFrame.
---

`read_speckle` reads a [Speckle](https://speckle.systems) version without specklepy, from the
version's v3 objects: the JSON graph of a root collection, `DataObject`s with their
`displayValue` meshes, and instances (`InstanceProxy`, `InstanceDefinitionProxy`). The objects
come from a local copy of a Speckle download (`version_objects`), or from the version's
*bundle*, the Parquet tables Speckle 4 publishes instead, built into objects with specklepy by
`bimpolars.bundle.bundle_objects` (the `[speckle]` extra).

```python
import polars as pl
import bimpolars
from bimpolars import data

arch = data.RVT_SPECKLE_ARCH  # the Revit Advanced Sample, architecture
objects = bimpolars.version_objects(data.fetch(data.RVT_SPECKLE_V3_OBJECTS), arch.version_id)
bdf = bimpolars.read_speckle(objects, data.fetch_bundle(arch.bundle))
bdf.filter(pl.col("class") == "Walls").select(
    "id",
    "name",
    "container",  # the level: a row with class "Levels" and the elevation
    family=pl.col("properties").struct.field("object").struct.field("family"),
    volume=pl.col("properties")
    .struct.field("properties.Parameters.Instance Parameters.Dimensions")
    .struct.field("Volume"),
)

from bimpolars.bundle import bundle_objects  # the [speckle] extra

bundle = f"{data.DATA_URL}{arch.bundle}"  # the bundle's folder, or its URL in the bucket
same = bimpolars.read_speckle(bundle_objects(bundle), bundle)
same.equals(bdf)  # True: the bucket's objects were built the same way
```

- One row per element: the objects under the root's `elements`, collections traversed, the
  objects that belong to an instance definition left out. An `InstanceProxy` is expanded in
  place: its definition's meshes (nested instances included), moved by its transform and
  scaled from their `units` to the model's. A placement named `<applicationId>-instance-N`
  folds into the row of `<applicationId>`, so an element placed several times is one row with
  one merged mesh. `id` is the `applicationId` (the Revit UniqueId), `name` the object's name.
- With a bundle, the elements the bundle knows but the version has no object for (Revit
  elements specklepy builds no object for: curtain walls, room separations, MEP systems, wires and
  circuits) get rows too, with the bundle's category, name, properties and level and a null
  `mesh`, so that `read_speckle` and `read_ifc` both give one row per element of the model.
- `class`: the object's `category`, else the Revit category the bundle has for it, else the
  `speckle_type`. The bundle is where the instances get theirs: specklepy's `Model.to_base()` gives
  an `InstanceProxy` nothing but its transform.
- `properties`: a Struct of sets, each a group of the property tree named by its dotted path:
  `properties` holds the values directly in the object's property bag (`elementId`, `typeId`),
  `properties.Parameters.Instance Parameters.Dimensions` a group's values (`Volume`), and
  `object` the object's own fields (`family`, `type`). The path is the bundle's eav `path`
  column, so a value is found at `f"{set}.{name}"`. The bundle's values (type parameters
  included, instance values winning) fill the rows the objects leave bare. A property is a
  number only when the bundle has a number for every value of it (`elementId`); otherwise it is
  text, also where the object carries a number, so a Mark `"129"` stays text next to `"104A"`
  and `name` never becomes a number. A value keeps the unit Revit states for its parameter
  (the eav `unit` column: lengths in millimeters, areas in square meters, volumes in cubic
  meters, the `Volume` above included); it is not scaled to the model unit.
- With a bundle, the levels (the envelope's level nodes) become rows of class `Levels` with
  their `elevation` and the id `level-<node id>`, and every element's `container` points at
  its level, so `simple_features` places the footprints at the level. Without one, `container`
  and `elevation` are null.
- `mesh` and `bbox` in the model's units; quads and n-gons are fan-triangulated. A style is the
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
