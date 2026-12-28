# Examples

`examples/` holds marimo notebooks that take the test data ([test-data.md](test-data.md))
through bimpolars, linked from the README:

- `sixty5_geobim.py`: the Sixty5 structural IFC, georeferenced on RD New + NAP, with
  footprints, LightBIM and `geog`, in kijkdoos among the 3D BAG and in CesiumJS.
- `rvt_advanced_sample_geobim.py`: the four Speckle versions of the Revit Advanced Sample
  (`data.RVT_SPECKLE_*`) read with `read_speckle`, aligned on their survey points, placed in
  Amsterdam Noord in one georeferenced BIM CRS, arch + str combined, written as GeoParquet.

They came from bedrock-experiments (`nl_eindhoven_sixty5/sixty5_geobim.py`,
`speckle/rvt_advanced_sample_project_to_r2.py`), whose RVT notebook still receives the
versions from Speckle and pushes them to the bucket; the copy here reads the bucket.

## Headers

Each notebook has a PEP 723 header that `marimo edit --sandbox` and `uv run --script` honour:
bimpolars from this checkout (`{ path = "..", editable = true }`, relative to the notebook) and
kijkdoos from PyPI. So the examples follow this checkout: a change to an API they use needs the
examples changed in the same PR. kijkdoos reads the `mesh` column, so a change to its layout
(`MESH_DTYPE`) needs a kijkdoos release first. List every package a notebook
imports in its header: the sandbox adds a missing one to the file.

## Checks

ruff lints and formats them (`examples/*` ignores the docstring, line-length and upper-case
rules a notebook breaks). Nothing runs them in CI. Run one after changing what it uses:

```sh
BIMPOLARS_DATA_DIR=/path/to/mirror uv run --script examples/sixty5_geobim.py
```

runs every cell and stops with the traceback of the first that raises. Both take one to two
minutes. `marimo export html --sandbox` runs them in a kernel, displays included.

## Looking at the viewers

```sh
uvx marimo run --sandbox --headless --no-token examples/sixty5_geobim.py
```

and open it in a browser. Without a graphics card, such as in a cloud container, a viewer takes
one to two minutes to draw. When cdn.proj.org is unreachable, put the NSGI grids in
`~/.local/share/proj` from
`https://raw.githubusercontent.com/OSGeo/PROJ-data/master/nl_nsgi/` (see
[geobim.md](geobim.md)). To try a kijkdoos branch, build its wheel and name that file in the header
of a scratch copy: `"kijkdoos @ file:///path/to/kijkdoos.whl"`.
