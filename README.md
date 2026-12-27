<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bimpolars-columns-logo-dark.svg">
    <img src="docs/assets/bimpolars-columns-logo-light.svg" alt="bimpolars" width="480">
  </picture>
</p>

bimpolars puts BIM data in geospatial DataFrames. A Building Information Model becomes a
[GeoPolars](https://github.com/pola-rs/geopolars) DataFrame with one row per element, and its
geometry columns carry their coordinate reference system (CRS).

That has two advantages:

1. **BIM data in DataFrames opens it up to data engineering and data science.** Filter, join and
   aggregate a model with [Polars](https://github.com/pola-rs/polars), store it as Parquet, and
   query it with DuckDB.
2. **BIM data as geodata bridges the gap between the BIM and geospatial worlds.** Place a model on
   earth, and its elements line up with maps, terrain and soil data, in GeoPandas and any other
   tool that reads GeoParquet.

> [!NOTE]
> bimpolars is a concept in the prototype stage. Columns and functions still change without
> notice.

The [demo](https://bedrock-engineer.github.io/bimpolars/) shows the structural model of Sixty5, a
building in Eindhoven, in 3D among its neighbors. Click an element to see its footprint on the map.
The viewer comes from [specklewidgets](https://github.com/bedrock-engineer/specklestuff), and the
neighbors from PDOK's 3D BAG.

## The BimDataFrame

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bim-dataframe-dark.svg">
  <img src="docs/assets/bim-dataframe-light.svg" alt="A BimDataFrame is a table with one row per building element. The columns id, class and bbox are obligatory. Others, such as name, properties, footprint and mesh, are optional. bbox, footprint and mesh are geometry columns, which are empty for a row without geometry.">
</picture>

A `BimDataFrame` has a few obligatory columns and any number of optional ones. A row without
geometry, such as a storey, has a null `bbox`.

| Column | | What it holds |
|---|---|---|
| `id` | obligatory | The element's id in the source, such as the IFC GlobalId |
| `class` | obligatory | What the element is, such as `IfcBeam` or the Revit category `Walls` |
| `bbox` | obligatory, geometry | The 3D bounding box |
| `name`, `properties` | optional | The element's name, and its property and quantity sets |
| `container`, `elevation` | optional | The storey the element belongs to, and the level of a storey |
| `mesh`, `native_geom` | optional, geometry | The triangles, and the extrusions they came from |
| `footprint`, `geog` | optional, geometry | The outline in plan, in the model's CRS and in longitude and latitude |
| `lightbim` | optional, geometry | The element as an axis or a plane, as in a structural analysis model |

`read_ifc` and `read_speckle` fill the columns from `id` to `native_geom`, and other functions add
the rest. A model that isn't placed on earth yet has a CRS too: a plain engineering CRS, in the
model's own length unit. The `BimDataFrame` constructor only checks the geometry columns and their
CRS so far, not `id` and `class`.

## BIM data in a DataFrame

What is the net volume of the slabs, walls and beams in the structure of Sixty5?

```python
import bimpolars as bpl
import polars as pl

# The structural model of Sixty5 as IFC (7 MB), downloaded on first use
bimdf = bpl.read_ifc(bpl.data.fetch(bpl.data.SIXTY5_STRUCTURAL))

volume = pl.col("properties").struct.field("BaseQuantities").struct.field("NetVolume")
print(
    bimdf.filter(volume.is_not_null())
    .group_by("class")
    .agg(pl.len().alias("elements"), volume.sum().round(1).alias("m3"))
    .sort("m3", descending=True)
)
```

```text
shape: (3, 3)
┌─────────────────────┬──────────┬────────┐
│ class               ┆ elements ┆ m3     │
│ ---                 ┆ ---      ┆ ---    │
│ cat                 ┆ u32      ┆ f64    │
╞═════════════════════╪══════════╪════════╡
│ IfcSlab             ┆ 70       ┆ 4613.3 │
│ IfcWallStandardCase ┆ 296      ┆ 1367.6 │
│ IfcBeam             ┆ 354      ┆ 24.8   │
└─────────────────────┴──────────┴────────┘
```

These are the quantities the IFC file holds. It has no net volume for the columns, piles and
footings, so they're missing here.

## BIM data as geodata

How deep do the piles reach, in meters relative to NAP, the Dutch height datum? The model has its
own origin and is drawn in millimeters. `georeferenced_bim_crs` says where that origin is on earth,
and `to_crs` moves the model to EPSG:7415, the Dutch map grid with NAP heights.

```python
crs = bpl.georeferenced_bim_crs(
    "EPSG:7415", 160071.5, 384156.5, 18.625, -50.36, unit=bimdf, name="Sixty5"
)
rd = bpl.to_crs(bpl.set_crs(bimdf, crs), "EPSG:7415")

piles = rd.filter(pl.col("class") == "IfcPile")
tip = pl.col("bbox").ext.storage().struct.field("zmin").round(2)
print(piles.group_by(tip.alias("tip in m NAP")).len("piles").sort("piles", descending=True))
```

```text
shape: (2, 2)
┌──────────────┬───────┐
│ tip in m NAP ┆ piles │
│ ---          ┆ ---   │
│ f64          ┆ u32   │
╞══════════════╪═══════╡
│ -10.78       ┆ 145   │
│ -11.78       ┆ 1     │
└──────────────┴───────┘
```

Those numbers can go next to a cone penetration test. The footprints can go on a map:

```python
elements = rd.filter(pl.col("class") != "IfcOpeningElement")  # leave out the voids in walls
bpl.simple_features(elements).write_parquet("sixty5.parquet")

import geopandas

geodf = geopandas.read_parquet("sixty5.parquet", columns=["id", "class", "footprint"])
geodf.crs.name  # 'Amersfoort / RD New + NAP height'
```

## Install

bimpolars isn't on PyPI yet. Install it from GitHub, for Python 3.12 or newer:

```sh
uv add "bimpolars[ifc] @ git+https://github.com/bedrock-engineer/bimpolars"
```

The extra `[ifc]` adds ifcopenshell, which `read_ifc` needs. The extra `[speckle]` adds specklepy,
which is only needed to build objects from a Speckle bundle.

## Guide

- [The BimDataFrame](docs/guide/bim-dataframe.md): the CRS, polars methods and Parquet
- [Functions](docs/guide/functions.md): every public function
- [Georeferencing](docs/guide/georeferencing.md): placing a model on earth
- [GeoParquet](docs/guide/geoparquet.md): what is in the file, and how other tools read it
- [LightBIM](docs/guide/lightbim.md): elements as axes and planes
- [glTF](docs/guide/gltf.md): meshes for CesiumJS, three.js and Blender
- [Speckle](docs/guide/speckle.md): reading Speckle versions and bundles

## Why isn't it in Rust?

Polars and GeoPolars are Rust at their core. bimpolars is Python on top of them, because we're still
finding out which columns and functions a BimDataFrame needs, and that goes faster in Python. The
heavy work on columns already runs in their Rust. A Rust core for bimpolars makes no sense yet.

## Develop

```sh
uv sync
uv run pytest            # BIMPOLARS_DATA_DIR=/path/to/mirror to use local test data
uv run pytest -m slow    # only the slow tests, such as the 343 MB architectural model
uv run mypy src
uv run ruff check && uv run ruff format --check
```

## Credits

bimpolars is made by [Bedrock.engineer](https://bedrock.engineer) and builds on Polars, GeoPolars,
ifcopenshell, Shapely and PROJ. The license is [Apache 2.0](LICENSE).

bimpolars is an independent project and is not affiliated with Polars. The bear in the logo is based
on the bear in the [Polars logo](https://github.com/pola-rs/polars-static).
