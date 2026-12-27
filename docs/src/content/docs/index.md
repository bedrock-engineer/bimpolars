---
title: BIM data in geospatial DataFrames
description: bimpolars turns a Building Information Model into a DataFrame, on Polars and GeoPolars.
template: splash
hero:
  tagline: bimpolars reads a Building Information Model into a DataFrame with one row per building element, on Polars and GeoPolars.
  image:
    alt: The bimpolars logo, a polar bear on the roof of a house, drawn in columns
    light: ../../../assets/bimpolars-columns-mark-light.svg
    dark: ../../../assets/bimpolars-columns-mark-dark.svg
  actions:
    - text: Getting started
      link: /bimpolars/getting-started/
      icon: right-arrow
    - text: See the demo
      link: /bimpolars/demo/
      variant: minimal
---

<div class="frame-diagram dark:sl-hidden">

![A BimDataFrame is a table with one row per building element: an id, data columns such as class, name and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. A storey is a row without geometry.](../../../assets/bim-dataframe-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![A BimDataFrame is a table with one row per building element: an id, data columns such as class, name and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. A storey is a row without geometry.](../../../assets/bim-dataframe-dark.svg)

</div>

## BIM data in a DataFrame

A model in a DataFrame is open to data engineering and data science. Filter, join and aggregate it
with Polars, store it as Parquet, and query it with DuckDB.

```python
bimdf.group_by("class").len().sort("len", descending=True)
```

## BIM data as geodata

BIM data as geodata bridges the gap between the BIM and geospatial worlds. Place a model on earth,
and its elements line up with maps, terrain and soil data, in GeoPandas and any other tool that
reads GeoParquet.

```python
rd = bpl.to_crs(bimdf, "EPSG:7415")  # the Dutch map grid, with heights in NAP
```

:::caution[bimpolars is a prototype]
It's a concept we're trying out in the open. Columns and functions still change without notice, and
it isn't on PyPI yet.
:::

## Why isn't it in Rust?

Polars and GeoPolars are Rust at their core. bimpolars is Python on top of them, because we're still
finding out which columns and functions a BimDataFrame needs, and that goes faster in Python. A Rust
core makes no sense yet.

<p class="credits">bimpolars is made by <a href="https://bedrock.engineer">Bedrock.engineer</a>. It’s an independent project and is not affiliated with Polars. The bear in the logo is based on the bear in the <a href="https://github.com/pola-rs/polars-static">Polars logo</a>.</p>
