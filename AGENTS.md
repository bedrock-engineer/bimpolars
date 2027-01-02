# bimpolars

Building Information Models in geopolars DataFrames: a BIM DataFrame is a plain `pl.DataFrame`
with one row per element, whose geometry columns are geopolars (GeoArrow) dtypes whose metadata
names the BIM CRS as PROJJSON text, also when that is a plain engineering CRS. It is handed out
as a `pyproj.CRS` (`bim.bim_crs(bimdf)`) and as PROJJSON (`bimpolars.frame.bim_projjson`).
Readers (`read_ifc`, `read_speckle`) build it; `with_footprint`, `with_lightbim`, `bimpolars.geobim`,
`bimpolars.gltf` and GeoParquet take it further, and every function takes and returns the plain
frame. The README explains the concept; `docs/` is the docs site. Its API page is made from the
docstrings: put a new public name in `GROUPS` in `scripts/api_page.py`, or the site doesn't build.
[columns.md](docs/src/content/docs/reference/columns.md) lists every column and its fields: change
it together with a dtype.

## Checks

A `uv` project (hatchling, `src/bimpolars/` layout, `py.typed`, Python >= 3.12). These pass on
every commit:

```sh
uv run task test
uv run task typecheck
uv run task lint
uv run task format --check
```

Tasks are taskipy's (`uv run task -l`), one command each, since they run in cmd.exe on
Windows. Tests that read a model of hundreds of MB are marked `slow` and run only with
`uv run task test -m slow`. `uv run task release` publishes to PyPI: see the README's
Release section.

## Rules

- Typed code with Google-style docstrings in the shape marimo's documentation panel renders:
  read [docstrings.md](docs/agents/docstrings.md) before writing one. ruff enforces `D` with
  the google convention, `tests/test_docstrings.py` the rest.
- Geometry stays in the model's own coordinates and length unit (millimetres for most IFCs);
  the CRS carries the unit. Never convert to metres silently.
- The core imports neither ifcopenshell nor specklepy. Each lives in one module behind an
  extra: ifcopenshell in `bimpolars.ifc` (`[ifc]`), which `bimpolars.__getattr__` imports when
  `read_ifc` is first looked up, so the other modules leave it out of their imports; specklepy
  in `bimpolars._bundle` (`[speckle]`), which `bimpolars.speckle.__getattr__` imports when
  `bundle_objects` or `bundle_model` is first looked up; the rest of `bimpolars.speckle` reads
  v3 objects as plain JSON. Two tests import the core in a subprocess with `sys.modules[...] = None` to keep it
  that way: `tests/test_ifc_synthetic.py::test_the_core_imports_without_ifcopenshell` and
  `tests/test_speckle.py::test_the_core_imports_without_specklepy`.
- `polars[geo]`, pyproj and shapely are core dependencies (#31, #51). The `geo` extra installs
  geopolars, which polars re-exports as `polars.geo`: import it as `import polars.geo as geo`,
  never `import geopolars`. A CRS goes in in any form
  pyproj reads (`crs.CRSLike`, read with `crs.resolve_crs`; a `unit=` also takes a
  DataFrame, through `crs.as_linear_unit`) and is stored as compact PROJJSON text
  (`crs.crs_text`) in the dtypes of the geometry columns, one CRS per frame
  ([frame.md](docs/agents/frame.md)), which the GeoParquet and glTF metadata carry: code that
  writes or compares the stored CRS uses `frame.bim_projjson`, code that asks PROJ uses
  `bim_crs`.
  Coordinates move with pyproj, not with `polars.geo.to_crs`, whose bundled PROJ reads no
  grids ([geobim.md](docs/agents/geobim.md)). CRSs handed back to the user
  (`bim_crs`, `georeferenced_bim_crs`) are `pyproj.CRS`; the PROJJSON builders
  `engineering_crs` and `CRS84H` stay PROJJSON. The geobim functions and `bimpolars.data` are
  on the package itself, so `import bimpolars as bim` is all a notebook needs.
- The Pages site (`.github/workflows/pages.yml`) is the docs site (`docs/`): read
  [docs-site.md](docs/agents/docs-site.md) before you change it.

## Docs

Read the doc of an area before you change its code or write its tests:

- [The frame](docs/agents/frame.md): rows and columns, the geopolars geometry columns and
  their CRS, openings and `parent_id`, `properties`, the `mesh` column.
- [read_ifc](docs/agents/ifc.md): the `attributes` set and the `native_geom` sweeps.
- [Speckle](docs/agents/speckle.md): `read_speckle`, bundles and `bundle_objects`.
- [Footprints and GeoParquet](docs/agents/features.md): `with_footprint`, `plan_outline`, the
  geometry columns on disk and the `geo` metadata.
- [Georeferencing](docs/agents/geobim.md): CRSs, PROJ transformations and the NSGI grids,
  `to_crs`, `geog`.
- [LightBIM](docs/agents/lightbim.md): the structural-analysis members.
- [glTF](docs/agents/gltf.md): the binary glTF writers.
- [Test data](docs/agents/test-data.md): the bucket, a local mirror when it is unreachable,
  and the known numbers of each model for assertions.
- [The docs site](docs/agents/docs-site.md): writing a page, building the site, and the demo on the
  home page.
- [Examples](docs/agents/examples.md): the marimo notebooks in `examples/`, their PEP 723
  headers and how to run them.
