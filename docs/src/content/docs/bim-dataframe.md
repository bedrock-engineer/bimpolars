---
title: The BimDataFrame
description: Building elements, one per row, with an id and geometry in one BIM CRS.
---

A `BimDataFrame` holds building elements, one per row, with an id and geometry in one known
coordinate reference system: the BIM CRS. It isn't a class, but a plain Polars DataFrame, so
Polars works on it directly, and GeoPolars on its geometry columns.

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
element. There's also no class to construct: `bim.bim_crs(bimdf)` takes the place of `gdf.crs`, and
`bim.to_crs(bimdf, crs)` that of `gdf.to_crs(crs)`.
:::

## What isn't in the code yet

The bimpolars functions check that the geometry has one BIM CRS, but not that there's an `id`. `native_geom` only holds extrusions, and only from IFC. The matrix to earth-centered
coordinates (ECEF) can be calculated with `linearized_site_to_ecef`, but isn't stored with the BIM CRS
([issue 56](https://github.com/bedrock-engineer/bimpolars/issues/56)).

## How the BIM CRS travels with the columns

Each geometry column in the BIM CRS (`mesh`, `bbox`, `footprint`, `lightbim`) has that CRS in its
dtype. So it stays with them through filters, joins and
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

A CRS goes in in any form pyproj reads: PROJJSON, a `pyproj.CRS`, `"EPSG:7415"`, an EPSG code
or WKT (`bimpolars.CRSLike`). `native_geom` and `elevation` don't name a CRS themselves, and are in
the BIM CRS too. `geog` is always OGC:CRS84h.

`bim.concat` stacks models in one BIM CRS, and refuses models in different ones: move them into one
with `bim.to_crs`, or stack only their `geog`.

:::caution[Write with `bim.write_parquet`]
Polars' own `bimdf.write_parquet` keeps the CRS too, and `bim.read_parquet` reads that file. But it
writes no GeoParquet metadata, so QGIS, GeoPandas and DuckDB don't find the geometry.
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
