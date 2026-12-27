---
title: Read an IFC file
description: Read a real building into a DataFrame, count its columns per storey, and place it on earth.
---

In this guide you read the structural model of Sixty5, a residential tower in Eindhoven, into a
BimDataFrame. It's the building on the [home page](../index.md). You count its columns per storey
and place it on earth.

Reading IFC takes ifcopenshell, which comes with the extra `[ifc]`:

```sh
uv add "bimpolars[ifc] @ git+https://github.com/bedrock-engineer/bimpolars"
```

## Read the file

```python
import bimpolars as bpl
import polars as pl

# The structural model of Sixty5 as IFC (7 MB), downloaded on first use
bimdf = bpl.read_ifc(bpl.data.fetch(bpl.data.SIXTY5_STRUCTURAL))
bimdf["class"].value_counts(sort=True)
```

```text
shape: (13, 2)
┌─────────────────────────┬───────┐
│ class                   ┆ count │
│ ---                     ┆ ---   │
│ cat                     ┆ u32   │
╞═════════════════════════╪═══════╡
│ IfcOpeningElement       ┆ 1284  │
│ IfcColumn               ┆ 387   │
│ IfcBeam                 ┆ 354   │
│ IfcWallStandardCase     ┆ 296   │
│ IfcPile                 ┆ 146   │
│ …                       ┆ …     │
│ IfcBuildingStorey       ┆ 19    │
│ IfcWall                 ┆ 3     │
│ IfcBuildingElementProxy ┆ 1     │
│ IfcBuilding             ┆ 1     │
│ IfcSite                 ┆ 1     │
└─────────────────────────┴───────┘
```

`bimdf` is a [BimDataFrame](../bim-dataframe.md) with 2687 rows. Not every row is something you can
touch: the 1284 openings are the holes in walls and slabs, and the 19 storeys have no shape at all.

## Count the columns per storey

Polars methods work on a BimDataFrame. The storeys are rows too, and the `container` of an element
is the `id` of its storey, so a join gives every column its storey. (`container` is due to become
`parent_id`, see [issue 57](https://github.com/bedrock-engineer/bimpolars/issues/57).)

```python
storeys = bimdf.filter(pl.col("class") == "IfcBuildingStorey").select(
    container="id", storey="name", level="elevation"
)
(
    bimdf.filter(pl.col("class") == "IfcColumn")
    .join(storeys, on="container")
    .group_by("storey", "level")
    .len("columns")
    .sort("level")
    .head(6)
)
```

```text
shape: (6, 3)
┌──────────────────────┬─────────┬─────────┐
│ storey               ┆ level   ┆ columns │
│ ---                  ┆ ---     ┆ ---     │
│ str                  ┆ f64     ┆ u32     │
╞══════════════════════╪═════════╪═════════╡
│ 00 begane grond      ┆ 0.0     ┆ 24      │
│ 01 eerste verdieping ┆ 4500.0  ┆ 17      │
│ 02 tweede verdieping ┆ 7700.0  ┆ 16      │
│ 03 derde verdieping  ┆ 10900.0 ┆ 16      │
│ 04 vierde verdieping ┆ 14100.0 ┆ 16      │
│ 05 vijfde verdieping ┆ 17300.0 ┆ 16      │
└──────────────────────┴─────────┴─────────┘
```

The levels are in millimeters, because this model is. bimpolars keeps the length unit of the source.

## Place it on earth

The model has its own origin, so bimpolars doesn't know where it is yet. Moving it to the Dutch map
grid fails:

```python
bpl.to_crs(bimdf, "EPSG:7415")
```

```text
ValueError: pyproj knows no transformation from the BIM CRS 'MM16169 model coordinates' to
'Amersfoort / RD New + NAP height'; a plain engineering CRS is not georeferenced: declare the
model's CRS with set_crs and georeferenced_bim_crs first
```

The *BIM CRS* is the coordinate reference system the model is drawn in. Say where its origin is in
the Dutch grid, how high it is above NAP in meters, and how it's rotated in degrees:

```python
crs = bpl.georeferenced_bim_crs(
    "EPSG:7415", 160071.5, 384156.5, 18.625, -50.36, unit=bimdf, name="Sixty5"
)
bimdf = bpl.set_crs(bimdf, crs)
```

`set_crs` doesn't move anything. It only declares where the model already is.
[Georeferencing](georeferencing.md) explains the numbers.

## Write it to GeoParquet

`simple_features` outlines every element in plan, and `with_geog` adds those outlines in longitude
and latitude. Leave the openings out first, because they are holes and not elements:

```python
elements = bimdf.filter(pl.col("class") != "IfcOpeningElement")
bpl.with_geog(bpl.simple_features(elements)).write_parquet("sixty5.parquet")
```

The file is [GeoParquet](geoparquet.md), so the outlines go straight onto a map in any tool that
reads it.
