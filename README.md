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
   earth, and its elements line up with maps, terrain and soil data, in QGIS, DuckDB and any other
   tool that reads GeoParquet.

> [!NOTE]
> bimpolars is a concept in the prototype stage. Columns and functions still change without
> notice.

## The BIM DataFrame

A BIM DataFrame holds building elements, one per row, with an id and geometry in one known
coordinate reference system: the BIM CRS. It's a plain Polars DataFrame, so Polars works on it
directly, and GeoPolars on its geometry columns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bim-dataframe-dark.svg">
  <img src="docs/assets/bim-dataframe-light.svg" alt="A BIM DataFrame is a table with one row per building element: an id, a parent_id, a class and properties, and geometry columns that show the same element as an extrusion, a mesh, a footprint and a line or plane. The storey has no geometry, and the last row, a solid from CAD software, has no class or parent.">
</picture>

Two things are obligatory: an `id`, and at least one geometry column in the
[BIM CRS](docs/src/content/docs/reference/glossary.md#bim-crs). That CRS
decides what belongs together, not the model, so the buildings of a whole site fit in one
DataFrame when they share a BIM CRS. All other columns are optional:

| Column | What it holds |
|---|---|
| `class` | What the element is, such as `IfcBeam` or the Revit category `Walls` |
| `parent_id` | The `id` of the element it's part of: a window's wall, a wall's storey, a storey's building |
| `properties` | Everything else that is known about the element, its name included |
| `native_geom` | The geometry of the element in the format it was delivered in. For an element from an IFC file that's IFC, and for one from a Speckle bundle it's SGEO, Speckle's binary geometry format |
| `mesh` | The shape as triangles, with a matrix that [puts it in its place](docs/src/content/docs/meshes.md) |
| `footprint`, `geog` | The outline in plan, in the BIM CRS and in longitude and latitude |
| `lightbim` | The element as a line or a plane, for structural analysis |
| `bbox` | The box around the element, along the axes of the BIM CRS, to search quickly |

The BIM CRS of a model that isn't placed on earth yet is a plain engineering CRS, in the model's own
length unit. Once the model is placed, it's a georeferenced BIM CRS. An element without geometry, such as a storey, is a row with empty geometry columns.

Some of this isn't in the code yet. The bimpolars functions check that the geometry has one BIM CRS,
but not that there's an `id`. `native_geom` doesn't store the delivered format yet: `read_ifc` converts
each extrusion in the IFC file to a profile, as a polygon in which arcs are short straight segments, and the
direction and length it's extruded in. Other solids are only in `mesh`, and `read_speckle` leaves `native_geom` empty.
The matrix to earth-centered
coordinates (ECEF) can be calculated with `linearized_site_to_ecef`, but isn't stored with the BIM CRS.

## BIM data in a DataFrame

What is the net volume of the slabs, walls and beams in the structure of Sixty5?

```python
import bimpolars as bim
import polars as pl

# The structural model of Sixty5 as IFC (7 MB), downloaded on first use
bimdf = bim.read_ifc(bim.data.fetch(bim.data.SIXTY5_STRUCTURAL))

volume = bim.prop("BaseQuantities.NetVolume", "number")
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
crs = bim.georeferenced_bim_crs(
    "EPSG:7415", 160071.5, 384156.5, 18.625, -50.36, unit=bimdf, name="Sixty5"
)
rd = bim.to_crs(bim.set_crs(bimdf, crs), "EPSG:7415")

piles = rd.filter(pl.col("class") == "IfcPile")
tip = pl.col("bbox").ext.storage().struct.field("zmin").round(1)
print(piles.group_by(tip.alias("tip in m NAP")).len("piles").sort("piles", descending=True))
```

```text
shape: (2, 2)
┌──────────────┬───────┐
│ tip in m NAP ┆ piles │
│ ---          ┆ ---   │
│ f64          ┆ u32   │
╞══════════════╪═══════╡
│ -10.8        ┆ 145   │
│ -11.8        ┆ 1     │
└──────────────┴───────┘
```

Those numbers can go next to a cone penetration test. The footprints go to any tool that reads
GeoParquet, such as DuckDB:

```python
elements = rd.filter(pl.col("class") != "IfcOpeningElement")  # leave out the voids in walls
bim.write_parquet(bim.with_footprint(elements), "sixty5.parquet")

import duckdb  # uv add duckdb

duckdb.sql("INSTALL spatial; LOAD spatial")
print(
    duckdb.sql("""
        SELECT class, count(*) AS elements, round(sum(ST_Area(footprint)), 1) AS m2
        FROM 'sixty5.parquet'
        WHERE footprint IS NOT NULL
        GROUP BY class ORDER BY m2 DESC LIMIT 3
    """)
)
```

```text
┌─────────────────────┬──────────┬─────────┐
│        class        │ elements │   m2    │
│       varchar       │  int64   │ double  │
├─────────────────────┼──────────┼─────────┤
│ IfcSlab             │       70 │ 12509.5 │
│ IfcWallStandardCase │      296 │   508.4 │
│ IfcFooting          │      106 │   366.9 │
└─────────────────────┴──────────┴─────────┘
```

## BIM data in geospatial context

[![The structure of Sixty5 in Eindhoven in 3D among its neighbors, beside a map with the footprint of the selected floor](https://raw.githubusercontent.com/bedrock-engineer/kijkdoos/main/docs/images/sixty5.webp)](https://bedrock-engineer.github.io/kijkdoos/)

[Try this demo in your browser](https://bedrock-engineer.github.io/kijkdoos/): click an element to see its
footprint on the map.

In a notebook, [kijkdoos](https://github.com/bedrock-engineer/kijkdoos) shows a model in 3D on a map with
terrain. The CRS in the `mesh` column tells it where the model stands. In the Netherlands, you also get
the buildings around it, from PDOK's 3D BAG:

```python
import kijkdoos  # uv add kijkdoos

kijkdoos.Viewer(elements, color_by="class")
```

In the [Sixty5 notebook](examples/sixty5_geobim.py), a map with the footprints follows what you click in 3D.

## Install

Install it from PyPI, for Python 3.12 or newer:

```sh
uv add "bimpolars[ifc]"  # or: pip install "bimpolars[ifc]"
```

The extra `[ifc]` adds ifcopenshell, which `read_ifc` needs. The extra `[speckle]` adds specklepy,
which is only needed to build objects from a Speckle bundle. For the latest `main`, install from
GitHub: `uv add "bimpolars[ifc] @ git+https://github.com/bedrock-engineer/bimpolars"`.

## Examples

Two [marimo](https://marimo.io) notebooks in `examples/` take real models through bimpolars,
from the test data (`bimpolars.data`):

- [`sixty5_geobim.py`](examples/sixty5_geobim.py): the Sixty5 structural IFC (Strijp-S,
  Eindhoven). It reads the IFC, defines a georeferenced BIM CRS on RD New + NAP, adds
  footprints, LightBIM features and `geog`, and shows the model on a map, in
  [kijkdoos](https://github.com/bedrock-engineer/kijkdoos) among the 3D BAG, and on the globe in
  CesiumJS.
- [`rvt_advanced_sample_geobim.py`](examples/rvt_advanced_sample_geobim.py): Autodesk's Revit
  Advanced Sample Project (architecture, structure, MEP and the IFC export), as Speckle
  published it. It reads each version with `read_speckle`, lines the models up on their survey
  points, places them in Amsterdam Noord in one georeferenced BIM CRS, combines architecture
  and structure into one model, and writes GeoParquet.

Run one from a checkout, in a sandbox that its header sets up:

```sh
uvx marimo edit --sandbox examples/sixty5_geobim.py
```

## Guide

Read it on the [docs site](https://bedrock-engineer.github.io/bimpolars/), or here:

- [Getting started](docs/src/content/docs/getting-started.md): build a BIM DataFrame by hand, from
  buildingSMART's Hello Wall
- [The BIM DataFrame](docs/src/content/docs/bim-dataframe.md): its columns and its CRS
- [Meshes and CRSs](docs/src/content/docs/meshes.md): how a mesh is stored, and which CRSs it can go to
- [Read an IFC file](docs/src/content/docs/guides/ifc.md): a real building, from file to map
- [Georeferencing](docs/src/content/docs/guides/georeferencing.md): placing a model on earth
- [GeoParquet](docs/src/content/docs/guides/geoparquet.md): what is in the file, and how other tools read it
- [LightBIM](docs/src/content/docs/guides/lightbim.md): elements as axes and planes
- [glTF](docs/src/content/docs/guides/gltf.md): meshes for CesiumJS, three.js and Blender
- [Speckle](docs/src/content/docs/guides/speckle.md): reading Speckle versions and bundles
- [API reference](https://bedrock-engineer.github.io/bimpolars/reference/api/): every public function,
  type and constant, only on the docs site
- [Columns](docs/src/content/docs/reference/columns.md): the type and the fields of every column
- [Glossary](docs/src/content/docs/reference/glossary.md): the terms, with one meaning each

## Why isn't it in Rust?

Polars and GeoPolars are Rust at their core. bimpolars is Python on top of them, because we're still
finding out which columns and functions a BIM DataFrame needs, and that goes faster in Python. The
heavy work on columns already runs in their Rust. A Rust core for bimpolars makes no sense yet.

## Develop

```sh
uv sync
uv run task -l              # the tasks
uv run task test            # BIMPOLARS_DATA_DIR=/path/to/mirror to use local test data
uv run task test -m slow    # only the slow tests, such as the 343 MB architectural model
uv run task typecheck
uv run task lint
uv run task format
uv run task build           # type-checks, then builds the wheel and sdist into dist/
```

### Release

From an up-to-date `main`, run the slow tests, then:

```sh
uv run task release 0.2.0   # or patch, minor, major
```

The task runs the lint, type and test checks, sets the version in `pyproject.toml` and
`uv.lock`, commits `Release py-0.2.0`, tags `py-0.2.0` and pushes both. The tag starts
`.github/workflows/release-python.yml`, which checks the tag against the version, builds the
wheel and sdist, publishes them to PyPI through trusted publishing (no token) and makes the
GitHub release. The names follow polars, whose `py-` tags leave `rs-` to a Rust crate. Run the
workflow by hand on a branch (Actions, Release Python, Run workflow) for a dry run that builds
and checks the package without publishing. PyPI never takes a version twice: when a publish
fails halfway, release the next patch.

## Credits

bimpolars is made by [Bedrock.engineer](https://bedrock.engineer) and builds on Polars, GeoPolars,
ifcopenshell, Shapely and PROJ. The license is [Apache 2.0](LICENSE).

bimpolars is an independent project and is not affiliated with Polars. The bear in the logo is based
on the bear in the [Polars logo](https://github.com/pola-rs/polars-static).
