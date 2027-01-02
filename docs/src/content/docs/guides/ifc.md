---
title: Read an IFC file
description: Read a real building into a DataFrame, count its columns per storey, and place it on earth.
---

`read_ifc` reads an IFC file into a [BIM DataFrame](../bim-dataframe.md), with a row for every
element. It needs ifcopenshell, which comes with the extra `[ifc]`:

```sh
uv add "bimpolars[ifc]"
```

## Load your own file

Pass the path of the file:

```py
import bimpolars as bim

bimdf = bim.read_ifc("your-model.ifc")
```

You get the columns `id`, `parent_id`, `class`, `properties`, `native_geom`, `mesh` and `bbox`. The geometry stays in the coordinates and the length unit of the file.

:::caution[It doesn't read where the model is]
IFC can say where a model is on earth, in an `IfcMapConversion`. `read_ifc` ignores that for now, so
you [place the model yourself](#place-it-on-earth).
:::

## Load the example file

The rest of this guide uses the structural model of Sixty5, a residential tower in Eindhoven. It's
the building on the [home page](../index.md).

```python
import bimpolars as bim
import polars as pl

# The structural model of Sixty5 as IFC (7 MB), downloaded on first use
bimdf = bim.read_ifc(bim.data.fetch(bim.data.SIXTY5_STRUCTURAL))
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

`bimdf` has 2687 rows. Not every row is something you can
touch: the 1284 [openings](../reference/glossary.md#opening) are the holes in walls and slabs, and the 19 storeys have no shape at all.

## Count the columns per storey

`bimdf` is a Polars DataFrame, so you can query it like any other. The storeys are rows too, and the
`parent_id` of a column is the `id` of its storey, so a join gives every column its storey:

```python
storeys = bimdf.filter(pl.col("class") == "IfcBuildingStorey").select(
    parent_id="id", storey=bim.prop("name", "text"), level=bim.prop("elevation", "number")
)
(
    bimdf.filter(pl.col("class") == "IfcColumn")
    .join(storeys, on="parent_id")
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

## Read the properties

`properties` holds the name of an element and its [property and quantity sets](../reference/glossary.md#property-set). `prop` reads one property,
by the name of its set and its own name. Which sets there are depends on the software that wrote the file.
This one has the type of a beam in `Reference`, and its volume in cubic meters in `NetVolume`:

```python
(
    bimdf.filter(pl.col("class") == "IfcBeam")
    .select(
        reference=bim.prop("Pset_BeamCommon.Reference", "text"),
        volume=bim.prop("BaseQuantities.NetVolume", "number"),
    )
    .group_by("reference")
    .agg(beams=pl.len(), volume=pl.col("volume").sum().round(1))
    .sort("volume", descending=True)
    .head(5)
)
```

```text
shape: (5, 3)
┌─────────────────────────────────┬───────┬────────┐
│ reference                       ┆ beams ┆ volume │
│ ---                             ┆ ---   ┆ ---    │
│ str                             ┆ u32   ┆ f64    │
╞═════════════════════════════════╪═══════╪════════╡
│ balk vierkant_gen_250x710 (C25… ┆ 8     ┆ 7.6    │
│ balk vierkant_gen_500x1200 (C3… ┆ 2     ┆ 6.3    │
│ balk vierkant_gen_500x800 (C35… ┆ 1     ┆ 5.9    │
│ balk HE_gen_HEA400              ┆ 6     ┆ 2.1    │
│ balk eenzijdige sponning_gen_5… ┆ 1     ┆ 1.0    │
└─────────────────────────────────┴───────┴────────┘
```

To see everything the beams have, give each property a column of its own:

```python
bim.unnest_properties(bimdf.filter(pl.col("class") == "IfcBeam"))
```

## Get the original geometry back

`mesh` is the shape as triangles, for drawing. `native_geom` keeps the geometry that the IFC file
describes. It's a list, because an element can have more than one shape. A beam in this file has two:
the solid, and the line along its length.

```python
beam = bimdf.filter(pl.col("class") == "IfcBeam").head(1)
beam.select(pl.col("native_geom").explode()).unnest("native_geom").drop("data", "matrix")
```

```text
shape: (2, 3)
┌──────┬─────────────────┬──────────────────────┐
│ role ┆ media_type      ┆ format               │
│ ---  ┆ ---             ┆ ---                  │
│ str  ┆ str             ┆ str                  │
╞══════╪═════════════════╪══════════════════════╡
│ axis ┆ application/p21 ┆ buildingsmart/ifc2x3 │
│ body ┆ application/p21 ┆ buildingsmart/ifc2x3 │
└──────┴─────────────────┴──────────────────────┘
```

`data` holds each shape as a small IFC file, in which `#1` is the shape. So ifcopenshell can open it.
A round pile is a circle that is extruded, and the triangles of its `mesh` only approximate it:

```python
import ifcopenshell

pile = bimdf.filter(pl.col("class") == "IfcPile").row(0, named=True)
ifc = ifcopenshell.file.from_string(pile["native_geom"][0]["data"].decode())
solid = ifc.by_id(1).Items[0]
solid.SweptArea.is_a(), solid.SweptArea.Radius, solid.Depth
```

```text
('IfcCircleProfileDef', 300.0, 27480.0)
```

The coordinates in `data` are those of the element itself. `matrix` puts the shape in its place in the
BIM CRS, and is stored column by column, like the `matrix` of a [mesh](../meshes.md).

## Place it on earth

The model has its own origin, so bimpolars doesn't know where it is yet. Moving it to the Dutch map
grid fails:

```python
bim.to_crs(bimdf, "EPSG:7415")
```

```text
ValueError: pyproj knows no transformation from the BIM CRS 'MM16169 model coordinates' to
'Amersfoort / RD New + NAP height'; a plain engineering CRS is not georeferenced: declare the
model's CRS with set_crs and georeferenced_bim_crs first
```

The [BIM CRS](../reference/glossary.md#bim-crs) is the coordinate reference system the model is drawn in. Say where its origin is in
the Dutch grid, how high it is above NAP in meters, and how it's rotated in degrees:

```python
crs = bim.georeferenced_bim_crs(
    "EPSG:7415", 160071.5, 384156.5, 18.625, -50.36, unit=bimdf, name="Sixty5"
)
bimdf = bim.set_crs(bimdf, crs)
```

`set_crs` doesn't move anything. It only declares where the model already is.
[Georeferencing](georeferencing.md) explains the numbers.

## Write it to GeoParquet

`with_footprint` outlines every element in plan, and `with_geog` adds those outlines in longitude
and latitude. Leave the openings out first, because they are holes and not elements:

```python
elements = bimdf.filter(pl.col("class") != "IfcOpeningElement")
bim.write_parquet(bim.with_geog(bim.with_footprint(elements)), "sixty5.parquet")
```

The file is [GeoParquet](geoparquet.md), so the outlines go straight onto a map in any tool that
reads it.
