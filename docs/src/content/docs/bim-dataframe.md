---
title: The BIM DataFrame
description: Building elements, one per row, with an id and geometry in one BIM CRS.
---

A BIM DataFrame holds building [elements](reference/glossary.md#element), one per row, with an id and geometry in one known
[coordinate reference system](reference/glossary.md#coordinate-reference-system-crs): the BIM CRS. It's a plain Polars DataFrame, so Polars works on it
directly, and GeoPolars on its geometry columns.

<div class="frame-diagram dark:sl-hidden">

![A BIM DataFrame is a table with one row per building element: an id, a parent_id, a class and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. The storey has no geometry, and the last row, a solid from CAD software, has no class or parent.](../../../assets/bim-dataframe-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![A BIM DataFrame is a table with one row per building element: an id, a parent_id, a class and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. The storey has no geometry, and the last row, a solid from CAD software, has no class or parent.](../../../assets/bim-dataframe-dark.svg)

</div>

## Columns

Two things are obligatory: an `id`, and at least one geometry column in the
[BIM CRS](reference/glossary.md#bim-crs). That CRS
decides what belongs together, not the model, so the buildings of a whole site fit in one
DataFrame when they share a BIM CRS. All other columns are optional:

| Column | What it holds |
|---|---|
| `class` | What the element is, such as `IfcBeam` or the Revit category `Walls` |
| `parent_id` | The `id` of the element it's part of: a window's wall, a wall's storey, a storey's building |
| `properties` | Everything else that is known about the element, its name included |
| `native_geom` | The geometry of the element in the format it was delivered in. For an element from an IFC file that's IFC, and for one from a Speckle bundle it's SGEO, Speckle's binary geometry format |
| `mesh` | The shape as triangles, with a matrix that [puts it in its place](meshes.md) |
| `footprint`, `geog` | The outline in plan, in the BIM CRS and in longitude and latitude |
| `lightbim` | The element as a line or a plane, for structural analysis |
| `bbox` | The box around the element, along the axes of the BIM CRS, to search quickly |

[Columns](reference/columns.md) has the type and the fields of each column, and says which function fills it.

## Properties

Objects in one [model](reference/glossary.md#model) have very different properties, so `properties` is one column that holds for each
row only the properties it has: a Polars `Map` from the property's name to its value. The name starts with
that of its set, as in `Pset_WallCommon.LoadBearing`. `prop` reads one property of every row, as a
`"number"`, a `"boolean"` or `"text"`:

```python
walls = bimdf.filter(pl.col("class") == "IfcWallStandardCase")
walls.select(bim.prop("name", "text"), bim.prop("Pset_WallCommon.LoadBearing", "boolean"))
```

The same kind of object mostly has the same properties. So filter one kind, and `unnest_properties`
gives every property a column of its own, as in a layer of a GIS:

```python
bim.unnest_properties(walls)
```

`properties_series` makes the column from a list of dictionaries, when you build a BIM DataFrame yourself.

## Parents

`parent_id` says what a row is directly part of: a window points to its wall, the wall to its storey, the
storey to its building. The parents are rows of the same DataFrame, so a join on `parent_id` finds them. The
[IFC guide](guides/ifc.md#count-the-columns-per-storey) counts the columns per storey that way.

## The BIM CRS

The BIM CRS of a model that isn't placed on earth yet is a plain [engineering CRS](reference/glossary.md#engineering-crs), in the model's own
length unit. Once the model is placed, it's a [georeferenced BIM CRS](reference/glossary.md#georeferenced-bim-crs). An element without geometry, such as a storey, is a row with empty geometry columns.

## What isn't in the code yet

The bimpolars functions check that the geometry has one BIM CRS, but not that there's an `id`. `native_geom` doesn't store the delivered format yet: `read_ifc` converts
each extrusion in the IFC file to a profile, as a polygon in which arcs are short straight segments, and the
direction and length it's extruded in. Other solids are only in `mesh`, and `read_speckle` leaves `native_geom` empty.
The matrix to earth-centered
coordinates (ECEF) can be calculated with `linearized_site_to_ecef`, but isn't stored with the BIM CRS
([issue 56](https://github.com/bedrock-engineer/bimpolars/issues/56)).

## How the BIM CRS travels with the columns

Each geometry column in the BIM CRS (`mesh`, `bbox`, `footprint`, `lightbim`) has that CRS in its
[dtype](reference/glossary.md#dtype). So it stays with them through filters, joins and
other Polars operations, and a frame without rows still has it:

```python
beams = bimdf.filter(pl.col("class") == "IfcBeam")
bim.bim_crs(beams).name
```

```text
'MM16169 model coordinates'
```

`bim_crs` gives a `pyproj.CRS`. Every bimpolars function makes the same check on the frame you give
it, and stops when the geometry columns name no CRS, or different ones. `bim.set_crs` labels them:

```python
bim.bim_crs(pl.DataFrame({"id": ["wall"], "bbox": [None]}))
```

```text
ValueError: the frame's bbox column names no CRS: label the frame with
bimpolars.set_crs(frame, crs)
```

A CRS goes in in any form pyproj reads: [PROJJSON](reference/glossary.md#projjson), a `pyproj.CRS`, `"EPSG:7415"`, an EPSG code
or WKT (`bimpolars.CRSLike`). `native_geom` doesn't name a CRS itself, and is in
the BIM CRS too. The numbers in `properties` stay as the source gave them, in its units, also after
`to_crs`. `geog` is always [OGC:CRS84h](reference/glossary.md#ogccrs84h).

`bim.concat` stacks models in one BIM CRS, and refuses models in different ones: move them into one
with `bim.to_crs`, or stack only their `geog`.

:::caution[Write with `bim.write_parquet`]
Polars' own `bimdf.write_parquet` keeps the CRS too, and `bim.read_parquet` reads that file. But it
writes no GeoParquet metadata, so QGIS and DuckDB don't find the geometry.
`bim.write_parquet(bimdf, path)` does write it, see [GeoParquet](guides/geoparquet.md).
:::

## GeoPolars on the columns

The GeoPolars functions work on the columns (`geopolars.to_wkt("footprint")`,
`geopolars.is_valid_ogc(...)`). Two caveats for a model: measure with
`distance_method="planar"` (the default measures on the ellipsoid, and refuses an engineering
CRS), and move a model with `bim.to_crs`, not `geopolars.to_crs`, whose bundled PROJ
cannot read the grid files of transformations such as RDNAPTRANS2018
(see [Georeferencing](guides/georeferencing.md)). Polars' `struct` methods refuse a `BoxXYZ`: read
`bbox` through `pl.col("bbox").ext.storage().struct.field("xmin")`, and `mesh` in the same way.
