---
title: The BimDataFrame
description: Building elements, one per row, with an id and geometry in one BIM CRS.
---

A `BimDataFrame` holds building elements, one per row, with an id and geometry in one known
coordinate reference system: the BIM CRS.

<div class="frame-diagram dark:sl-hidden">

![A BimDataFrame is a table with one row per building element: an id, data columns such as class, name and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. A storey is a row without geometry.](../../../assets/bim-dataframe-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![A BimDataFrame is a table with one row per building element: an id, data columns such as class, name and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. A storey is a row without geometry.](../../../assets/bim-dataframe-dark.svg)

</div>

## Columns

Two things are obligatory: an `id`, and at least one geometry column in the BIM CRS. That CRS
decides what belongs together, not the model, so the buildings of a whole site fit in one
`BimDataFrame` when they share a BIM CRS. All other columns are optional:

| Column | What it holds |
|---|---|
| `class` | What the element is, such as `IfcBeam` or the Revit category `Walls` |
| `name`, `properties` | The element's name, and its property and quantity sets |
| `container`, `elevation` | The `id` of the storey the element is in, and the level of a storey |
| `native_geom` | The exact shape, as the source describes it: a profile and the direction it's extruded in |
| `mesh` | The shape as triangles, with a matrix that [puts it in its place](meshes.md) |
| `footprint`, `geog` | The outline in plan, in the BIM CRS and in longitude and latitude |
| `lightbim` | The element as a line or a plane, for structural analysis |
| `bbox` | The box around the element, along the axes of the BIM CRS, to search quickly |

## The BIM CRS

The BIM CRS of a model that isn't placed on earth yet is a plain engineering CRS, in the model's own
length unit. Once the model is placed, it's a georeferenced BIM CRS. An element without geometry, such as a storey, is a row with empty geometry columns.

:::note[Coming from GeoPandas]
A GeoDataFrame has one active geometry column. A BimDataFrame has several at once, all of the same
element. It isn't a subclass of a Polars DataFrame either: it wraps one, and `bimdf.frame` is the
DataFrame itself.
:::

## What isn't in the code yet

The `BimDataFrame` constructor checks the geometry and its CRS,
but not `id`. `native_geom` only holds extrusions, and only from IFC. The matrix to earth-centered
coordinates (ECEF) can be calculated with `linearized_site_to_ecef`, but isn't stored with the BIM CRS
([issue 56](https://github.com/bedrock-engineer/bimpolars/issues/56)).

## How the BIM CRS travels with the columns

A CRS goes in in any form pyproj reads: PROJJSON, a `pyproj.CRS`, `"EPSG:7415"`, an EPSG code
or WKT (`bimpolars.CRSLike`). A `BimDataFrame` stores it as PROJJSON text in the dtypes of its
geometry columns in the BIM CRS (`mesh`, `bbox`, `footprint`, `lightbim`), which is what its GeoParquet
and glTF metadata carry, and hands it out as a `pyproj.CRS` (`bimdf.crs`), like
`GeoDataFrame.crs`, and as a PROJJSON dict (`bimdf.projjson`). `native_geom` and
`elevation` don't name a CRS themselves, and are in the BIM CRS too; `geog` is always OGC:CRS84h. One model has one BIM
CRS, as one GeoPolars column has one CRS.

Since the CRS travels with the columns, Polars works on the BimDataFrame itself:
`bimdf.filter(...)`, `bimdf.join(...)` and `bimdf.with_columns(...)` give a BimDataFrame, `bimdf["id"]`
is the Series, `"id" in bimdf` and `for column in bimdf` go over the columns, and
`pl.DataFrame(bimdf)`, pyarrow and DuckDB read it through the Arrow stream, CRS included. A frame
without rows keeps its CRS. The bimpolars functions also take the plain Polars frames that
`bimdf.pipe(...)` and a `group_by` loop hand out. `bim.concat(bimdfs)` stacks models in one
BIM CRS and refuses models in different ones: move them into one with `to_crs`, or stack only
their `geog`. A notebook shows the CRS by its name and the geometry columns as WKT, display
only; `mo.ui.table(bimdf)` works too.

The GeoPolars functions work on the columns (`geopolars.to_wkt("footprint")`,
`geopolars.is_valid_ogc(...)`). Two caveats for a model: measure with
`distance_method="planar"` (the default measures on the ellipsoid, and refuses an engineering
CRS), and move a model with `bim.to_crs`, not `geopolars.to_crs`, whose bundled PROJ
cannot read the grid files of transformations such as RDNAPTRANS2018
(see [Georeferencing](guides/georeferencing.md)). Polars' `struct` methods refuse a `BoxXYZ`: read
`bbox` through `pl.col("bbox").ext.storage().struct.field("xmin")`, and `mesh` in the same way.
