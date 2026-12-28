# The frame: rows and columns

A `BimDataFrame` (`src/bimpolars/frame.py`) wraps a geopolars DataFrame with one row per
element. Its geometry columns are geopolars dtypes that name the BIM CRS, parsed as PROJJSON
(`bdf.projjson`) and as a `pyproj.CRS` (`bdf.crs`). The readers fill the columns in
`MODEL_COLUMNS`; `simple_features` adds the `FEATURE_COLUMNS` ([features.md](features.md)),
`lightbim=True` the `LIGHTBIM_COLUMNS` ([lightbim.md](lightbim.md)) and `geobim.with_geog`
the `geog` column ([geobim.md](geobim.md)).

## Geometry columns and the CRS

- geopolars keeps the CRS in a column's dtype (the GeoArrow extension metadata,
  `{"crs": ...}`), one CRS per column, compared as text (#51). bimpolars writes it as compact
  PROJJSON (`crs.crs_text`), so one CRS always gets one text and models in it stack.
  `src/bimpolars/geometry.py` holds the columns and their types (`GEOMETRY_TYPES`):
  `bbox` is a `geopolars.BoxXYZ`, `footprint` a `MultiPolygonXYZ`, `lightbim` a `Wkb` (lines
  and polygons in one column, which no native type holds) and `geog` a `MultiPolygonXYZ`.
- `bbox`, `footprint` and `lightbim` (`BIM_CRS_COLUMNS`) carry the BIM CRS, an engineering
  CRS fresh from a reader, and so does `mesh`, a `geometry.Mesh`: bimpolars' own Arrow
  extension type `bimpolars.mesh` with the same `{"crs": ...}` metadata (#62). `geog` always
  carries OGC:CRS84h (`geometry.GEOG_CRS`). `native_geom` and `elevation` have no CRS of their
  own and are in the BIM CRS. A frame needs one of the four for its CRS: the constructor
  refuses a frame without.
- One frame, one BIM CRS. The constructor refuses columns that name different CRSs; `concat`
  refuses models in different CRSs, after relabelling those that pyproj reads as exactly the
  same (`is_exact_same`, not `==`, which calls two engineering CRSs that differ only by name
  equal). Models in several CRSs are several frames; `geog` of all of them stacks with
  `pl.concat` and writes with `geoparquet.write_geoparquet` (a web map).
- The constructor takes the geometry columns as geopolars columns, or as bimpolars kept them
  before #51 (`geometry.labelled`): ISO WKB in `Binary`, `bbox` as a plain `BBOX_DTYPE`
  Struct, the CRS in a `bim_crs` column (`frame.CRS_COLUMN`, layout 2: read, dropped, never
  written) or given. The frame's own label wins over the same CRS given in another form, so
  nothing relabels. It checks that pyproj reads the label (`frame._crs_of`, once per text).
- `bdf.projjson` and `bdf.crs` read the dtypes on every call (`frame.bim_crs_text`), with no
  cache on the wrapper: an in-place polars method (`drop_in_place`) changes the frame under
  it. An empty frame keeps its CRS, so it goes through `to_crs`, `with_geog` and
  `write_parquet` like any other.
- polars refuses `.struct` on a `BoxXYZ`: read the bounds with
  `pl.col("bbox").ext.storage().struct.field("xmin")`. Code that works on coordinates with
  shapely and numpy takes `geometry.as_wkb(frame)` (WKB and the plain Struct), and
  `geometry.labelled` / `frame.with_bim_crs` put the types and the CRS back.
- `__getattr__` and `__getitem__` hand polars through and wrap a DataFrame result that still
  has `bbox`, `footprint` or `lightbim` as its geopolars type with a CRS (`null_count`,
  `describe`, `implode` and `geopolars.to_wkt` turn it into something else and come back as
  polars); `__contains__` and `__iter__` go over the columns, like polars;
  `__arrow_c_stream__` serves `pl.DataFrame(bdf)`, pyarrow and DuckDB, the GeoArrow
  extension metadata included. The public functions take a polars DataFrame with labelled
  geometry too (`frame.as_bim_dataframe`), because `pipe` and a `group_by` loop hand out
  plain frames.
  marimo picks a table by `isinstance` or narwhals and ignores the Arrow stream, so
  `__narwhals_dataframe__` hands narwhals the compliant frame of `nw.from_native(frame)`.
  narwhals has no public way for a wrapper to do that, so it reads the private
  `_compliant_frame`; `test_narwhals_and_marimo_tables_read_the_frame` pins it. A cell whose
  output is `bdf` shows `_display_`: the CRS name above a table whose `format_mapping` shows
  the geometry columns as WKT (`geometry.wkt_of`: marimo hands it WKB bytes for `Wkb` and
  nested `{x, y, z}` dicts for a native type); `repr` and `_repr_html_` name the CRS too.
- Parquet layout 4: the CRS is in the dtypes, and the `bimpolars` metadata entry
  `{"version": 4, "columns": {"mesh": {"crs": ...}}}` repeats the mesh's, as GeoParquet 1.1
  does for its columns, for readers that drop Arrow extension types. `footprint`, `lightbim`
  and `geog` go to disk as `Wkb` and come back as their types. Files of layout 3 (the mesh as
  `{vertices, faces, styles}`, converted on read by `mesh.layout_3_meshes`, `bbox` with it),
  2 (`bim_crs` column) and 1 (`{"version": 1, "crs": ...}`) still read.

## Rows

Both readers give one row per element: `read_ifc` a row per `IfcProduct`, `read_speckle` a row
per element of the version and of its bundle ([speckle.md](speckle.md)).

On the structural model 1,284 of the 2,647 element rows are `IfcOpeningElement` with the solid
mesh of the void, so glTF and LightBIM filter `class != "IfcOpeningElement"`, and a caller
filters them out before `simple_features` for a plan of the elements (`simple_features`
outlines every mesh, openings included, because GeoParquet needs `footprint` null exactly when
`bbox` is). Such a filter keeps the spatial rows: `simple_features` raises when a row's
`container` has no row in the frame, rather than silently placing the footprint at the
element's own level. `container` is null for `IfcDistributionPort` rows (ports hang off their
element, not a spatial element).

## Properties

The inference of property dtypes across rows lives in `src/bimpolars/properties.py`
(`properties_series`); `read_ifc` and `read_speckle` both use it. The dense `properties` Struct
of a model with many property sets costs gigabytes (the architectural model in
[test-data.md](test-data.md)): see #15 before changing its layout.

## Meshes

A `mesh` row mirrors a glTF mesh under one flat node (#62): `matrix`, 16 float64 numbers
column-major like glTF's `node.matrix`, takes the row's own coordinates into the column's CRS
(z up, CRS unit), and `primitives` holds one glTF primitive per style: float32 `positions` in
metres and y up, `indices` (triangles), `normals` (null so far) and a `material`
(`MATERIAL_DTYPE`, glTF's metallic-roughness names; `base_color` linear, as glTF defines
it: `mesh_frame` converts the sRGB colour a reader's `Style` holds). Readers keep the source's own origin (an
IFC product's placement via `ifcopenshell.util.shape.get_shape_matrix`, a Speckle instance's
transform) and use the centre of the row's box instead when there is none or the local
coordinates pass `mesh.LOCAL_LIMIT` (128 m). Positions are rounded to `mesh.POSITION_STEP`
(0.01 mm) before the float32 cast, so a shape the model repeats is byte-equal on every row and
a `group_by` on `primitives` finds it (Sixty5 structural: 2647 meshes, 1211 distinct). `bbox`
is the bounds of the stored mesh, up to ~5 µm off the source's, so footprints stay inside it.

`src/bimpolars/mesh.py` holds the `SourceMesh` the readers end with (world or local vertices,
faces, styles and an optional matrix), `Style`, `styled_mesh` (faces sorted by style),
`mesh_frame`, which builds the `mesh` and `bbox` columns from them, and `mesh_arrays`, which
reads a `mesh` column back into world float64 vertices, faces and materials with per-row
offsets. Code that reads a `mesh` column uses `mesh_arrays`; `placed_meshes` swaps the
matrices and keeps the primitives (`to_crs`).
