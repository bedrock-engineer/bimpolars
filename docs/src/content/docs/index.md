---
title: BIM data in geospatial DataFrames
description: bimpolars turns a Building Information Model into a DataFrame, on Polars and GeoPolars.
template: splash
hero:
  tagline: bimpolars reads BIM data from IFC or Speckle, so from practically any BIM software, into Polars and GeoPolars DataFrames.
  actions:
    - text: Getting started
      link: /bimpolars/getting-started/
      icon: right-arrow
    - text: The BIM DataFrame
      link: /bimpolars/bim-dataframe/
      variant: minimal
---

<iframe class="demo" src="https://bedrock-engineer.github.io/kijkdoos/" title="Demo: click an element of Sixty5 to see its footprint on the map"></iframe>
<p class="credits">The structural model of <a href="https://github.com/buildingsmart-community/Community-Sample-Test-Files/blob/main/IFC%202.3.0.1%20(IFC%202x3)/SDK%20-%20S1/README.md">Sixty5</a>, a residential tower at Strijp-S in Eindhoven, read and placed with bimpolars and shown in <a href="https://github.com/bedrock-engineer/kijkdoos">kijkdoos</a>. <a href="https://bedrock-engineer.github.io/kijkdoos/">Open the demo full screen</a>.</p>

## The BIM DataFrame

A [BIM DataFrame](bim-dataframe.md) holds building elements, one per row, with an id and geometry in
one known coordinate reference system: the BIM CRS.

<div class="frame-diagram dark:sl-hidden">

![A BIM DataFrame is a table with one row per building element: an id, a parent_id, a class and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. The storey has no geometry, and the last row, a solid from CAD software, has no class or parent.](../../../assets/bim-dataframe-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![A BIM DataFrame is a table with one row per building element: an id, a parent_id, a class and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. The storey has no geometry, and the last row, a solid from CAD software, has no class or parent.](../../../assets/bim-dataframe-dark.svg)

</div>
<p class="caption">The four elements above the storey are part of it: their <code>parent_id</code> is the <code>id</code> of the storey, <code>0kD1…</code>. The storey itself has no geometry. The last row is a solid from CAD software, without a class or a parent.</p>

## BIM data in a DataFrame

A model in a DataFrame is open to data engineering and data science. Filter, join and aggregate it
with Polars, store it as Parquet, and query it with DuckDB.

```python
bimdf.group_by("class").len().sort("len", descending=True)
```

## BIM data as geodata

BIM data as geodata bridges the gap between the BIM and geospatial worlds. Place a model on earth,
and its elements line up with maps, terrain and soil data, in QGIS, DuckDB and any other tool that
reads GeoParquet.

```python
rd = bim.to_crs(bimdf, "EPSG:7415")  # the Dutch map grid, with heights in NAP
```

:::caution[bimpolars is a prototype]
It's a concept we're trying out in the open. Columns and functions still change without notice.
:::

## Why isn't it in Rust?

Polars and GeoPolars are Rust at their core. bimpolars is Python on top of them, because we're still
finding out which columns and functions a BIM DataFrame needs, and that goes faster in Python. A Rust
core makes no sense yet.

<p class="credits">bimpolars is made by <a href="https://bedrock.engineer">Bedrock.engineer</a>. It’s an independent project and is not affiliated with Polars. The bear in the logo is based on the bear in the <a href="https://github.com/pola-rs/polars-static">Polars logo</a>.</p>
