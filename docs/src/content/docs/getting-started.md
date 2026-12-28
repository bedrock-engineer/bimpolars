---
title: Getting started
description: Rebuild buildingSMART's Hello Wall as a BimDataFrame, query it, and place it on earth.
---

*Hello Wall* is buildingSMART's small example of IFC5, the next version of IFC: a wall with two
windows, in front of a room. In this tutorial you rebuild it as a
BimDataFrame. You don't need an IFC file, or a program that reads one.

<div class="dark:sl-hidden">

![Hello Wall: a wall with two windows in front of a room](../../../assets/hello-wall-light.svg)

</div>
<div class="light:sl-hidden">

![Hello Wall: a wall with two windows in front of a room](../../../assets/hello-wall-dark.svg)

</div>

The original is
[hello-wall.ifcx](https://github.com/buildingSMART/IFC5-development/blob/main/examples/Hello%20Wall/hello-wall.ifcx),
in IFCX, the JSON format of IFC5. It's still in alpha, so the file can change.

## Install

bimpolars isn't on PyPI yet. Install it from GitHub, for Python 3.12 or newer:

```sh
uv add "bimpolars @ git+https://github.com/bedrock-engineer/bimpolars"
```

## Describe the elements

A BimDataFrame starts as a Polars DataFrame with one row per element. The ids are those of the
original. The wall, the windows and the room are all boxes, so a `bbox` column is enough geometry:

```python
import bimpolars as bim
import polars as pl


def box(x, y, z, length, width, height):
    return {
        "xmin": x,
        "ymin": y,
        "zmin": z,
        "xmax": x + length,
        "ymax": y + width,
        "zmax": z + height,
    }


STOREY = "44af358b-3160-4063-8a89-a868335ff3b5"
SPACE = "e3035b71-bd9f-4cdc-86fd-b56e2f4605b6"
WALL = "93791d5d-5beb-437b-b8ec-2f1f0ba4bf3b"
WINDOW = "2c2d549f-f9fe-4e22-8590-562fda81a690"
WINDOW_001 = "592504dc-469a-44d6-9ae8-c801b591679b"

elements = pl.DataFrame(
    {
        "id": [STOREY, SPACE, WALL, WINDOW, WINDOW_001],
        "class": [
            "IfcBuildingStorey",
            "IfcSpace",
            "IfcWall",
            "IfcWindow",
            "IfcWindow",
        ],
        "name": ["My Storey", "My Space", "Wall", "Window", "Window_001"],
        "parent_id": [None, STOREY, STOREY, WALL, WALL],
        "bbox": [
            None,
            box(0, 0.1, 0, 10, 4, 3),
            box(0, 0, 0, 10, 0.1, 3),
            box(1.768, 0, 1, 0.9, 0.05, 1.2),
            box(4.947, 0, 1, 0.9, 0.05, 1.2),
        ],
    },
    schema_overrides={"bbox": bim.BBOX_DTYPE},
)
```

The storey has no geometry. It's still a row, because the wall and the room are in it.

## Give them a BIM CRS

Numbers aren't geometry until you know what they're measured in and from where:

```python
bim.BimDataFrame(elements)
```

```text
ValueError: no geometry column of the frame names a CRS: pass the BIM CRS,
BimDataFrame(frame, crs)
```

This model has its own origin and is in meters. That's an *engineering CRS*:

```python
crs = bim.engineering_crs("Hello Wall", unit="metre")
bimdf = bim.BimDataFrame(elements, crs)
bimdf.select("name", "class", "bbox")
```

```text
BimDataFrame(5 rows, crs='Hello Wall')
shape: (5, 3)
┌────────────┬───────────────────┬────────────────────────────────┐
│ name       ┆ class             ┆ bbox                           │
│ ---        ┆ ---               ┆ ---                            │
│ str        ┆ str               ┆ ext[box[xyz]]                  │
╞════════════╪═══════════════════╪════════════════════════════════╡
│ My Storey  ┆ IfcBuildingStorey ┆ null                           │
│ My Space   ┆ IfcSpace          ┆ {0.0,0.1,0.0,10.0,4.1,3.0}     │
│ Wall       ┆ IfcWall           ┆ {0.0,0.0,0.0,10.0,0.1,3.0}     │
│ Window     ┆ IfcWindow         ┆ {1.768,0.0,1.0,2.668,0.05,2.2} │
│ Window_001 ┆ IfcWindow         ┆ {4.947,0.0,1.0,5.847,0.05,2.2} │
└────────────┴───────────────────┴────────────────────────────────┘
```

:::note[Coming from IFC]
| In hello-wall.ifcx | In the BimDataFrame |
| --- | --- |
| a node's `path` | `id` |
| the `children` of a node | `parent_id`, on the child |
| the attribute `bsi::ifc::class` | `class` |
| a mesh on a child node called `Body` | a geometry column, on the element itself |
| a layer: a second file with more attributes | a join on `id` |
:::

## Query it

How much concrete is in the wall? Take the windows out of it. Polars can't read inside a GeoPolars
box yet, so `ext.storage()` turns the boxes into plain numbers first:

```python
sizes = (
    bimdf.with_columns(pl.col("bbox").ext.storage())
    .unnest("bbox")
    .select(
        "id",
        "class",
        "parent_id",
        length=pl.col("xmax") - pl.col("xmin"),
        width=pl.col("ymax") - pl.col("ymin"),
        height=pl.col("zmax") - pl.col("zmin"),
    )
)
windows = (
    sizes.filter(pl.col("class") == "IfcWindow")
    .group_by("parent_id")
    .agg(
        windows=pl.len(),
        window_area=(pl.col("length") * pl.col("height")).sum(),
    )
)
wall_area = pl.col("length") * pl.col("height") - pl.col("window_area")
sizes.join(windows, left_on="id", right_on="parent_id").select(
    "class", "windows", volume=wall_area * pl.col("width")
)
```

```text
shape: (1, 3)
┌─────────┬─────────┬────────┐
│ class   ┆ windows ┆ volume │
│ ---     ┆ ---     ┆ ---    │
│ str     ┆ u32     ┆ f64    │
╞═════════╪═════════╪════════╡
│ IfcWall ┆ 2       ┆ 2.784  │
└─────────┴─────────┴────────┘
```

That's 2.784 m³, the same as the `Volume` in buildingSMART's file.

## Add a layer

IFC5 adds data to a model in layers. The example comes with
[a second file](https://github.com/buildingSMART/IFC5-development/blob/main/examples/Hello%20Wall/hello-wall-add-fire-rating-60.ifcx)
that holds only the id of the wall and its fire rating. In a BimDataFrame, a layer is a join:

```python
fire_ratings = pl.DataFrame({"id": [WALL], "fire_rating": ["R60"]})
bimdf = bimdf.join(fire_ratings, on="id", how="left", maintain_order="left")
bimdf.select("name", "class", "fire_rating")
```

```text
shape: (5, 3)
┌────────────┬───────────────────┬─────────────┐
│ name       ┆ class             ┆ fire_rating │
│ ---        ┆ ---               ┆ ---         │
│ str        ┆ str               ┆ str         │
╞════════════╪═══════════════════╪═════════════╡
│ My Storey  ┆ IfcBuildingStorey ┆ null        │
│ My Space   ┆ IfcSpace          ┆ null        │
│ Wall       ┆ IfcWall           ┆ R60         │
│ Window     ┆ IfcWindow         ┆ null        │
│ Window_001 ┆ IfcWindow         ┆ null        │
└────────────┴───────────────────┴─────────────┘
```

## Place it on earth

Say the wall stands on Dam Square in Amsterdam. Give the position of its origin in the Dutch map
grid, its height above NAP in meters, and its rotation in degrees:

```python
crs = bim.georeferenced_bim_crs(
    "EPSG:7415",
    121400,  # easting
    487370,  # northing
    2.0,  # height above NAP
    0,  # rotation
    unit=bimdf,
    name="Hello Wall",
)
bimdf = bim.set_crs(bimdf, crs)
bim.to_crs(bimdf, "EPSG:7415").select("name", "bbox")
```

```text
BimDataFrame(5 rows, crs='Amersfoort / RD New + NAP height')
shape: (5, 2)
┌────────────┬─────────────────────────────────┐
│ name       ┆ bbox                            │
│ ---        ┆ ---                             │
│ str        ┆ ext[box[xyz]]                   │
╞════════════╪═════════════════════════════════╡
│ My Storey  ┆ null                            │
│ My Space   ┆ {121400.0,487370.1,2.0,121410.… │
│ Wall       ┆ {121400.0,487370.0,2.0,121410.… │
│ Window     ┆ {121401.768,487370.0,3.0,12140… │
│ Window_001 ┆ {121404.947,487370.0,3.0,12140… │
└────────────┴─────────────────────────────────┘
```

`set_crs` only declares where the model is, and leaves its coordinates alone. `to_crs` moves it, here
to the map grid. [Georeferencing](guides/georeferencing.md) explains both.

## Save it

```python
bimdf.write_parquet("hello-wall.parquet")
bim.read_parquet("hello-wall.parquet").crs.name
```

```text
'Hello Wall georeferenced BIM CRS'
```

The BIM CRS is in the file, so whoever reads it knows where the wall is.

## Next

- [The BimDataFrame](bim-dataframe.md): its columns and its CRS
- [Read an IFC file](guides/ifc.md): the same steps with a real building
- [Functions](reference/functions.md): everything bimpolars can do
