# The frame: rows and columns

A BIM DataFrame is a plain polars DataFrame with one row per element, an `id` and one BIM CRS
(#66; bimpolars has no class for it). Write "BIM DataFrame" in words where a text relies on those
rules and plain "DataFrame" elsewhere (joost). Its geometry columns are geopolars dtypes, and
`bimpolars.Mesh`, that name the BIM CRS. `src/bimpolars/frame.py` reads it as a `pyproj.CRS` (`bim_crs`, public), as text
(`bim_crs_text`) and as PROJJSON (`bim_projjson`). The readers fill the columns in
`MODEL_COLUMNS`; `with_footprint` adds `footprint` ([features.md](features.md)),
`with_lightbim` the `LIGHTBIM_COLUMNS` ([lightbim.md](lightbim.md)) and `geobim.with_geog`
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
  extension type `geomesh.mesh` with the same `{"crs": ...}` metadata (#62). `geog` always
  carries OGC:CRS84h (`geometry.GEOG_CRS`). `native_geom` has no CRS of its
  own and is in the BIM CRS. A frame needs one of the four for its CRS.
- One frame, one BIM CRS. `frame.bim_crs_text` is the check every public function runs on
  its frame first (through `bim_crs`, `bim_projjson` or directly): a TypeError for anything
  but a polars DataFrame, and a ValueError for a frame without one of the four columns, with
  one that names no CRS (it points to `set_crs`), or with two CRSs (it points to `to_crs`).
  The texts are in issue #66 and the docs quote them: change both together. `concat`
  refuses models in different CRSs, after relabelling those that pyproj reads as exactly the
  same (`is_exact_same`, not `==`, which calls two engineering CRSs that differ only by name
  equal). Models in several CRSs are several frames; `geog` of all of them stacks with
  `pl.concat` and writes with `geoparquet.write_geoparquet` (a web map).
- `set_crs` labels a frame in any form: geopolars columns, or ISO WKB in `Binary` and `bbox`
  as a plain `BBOX_DTYPE` Struct (`geometry.labelled`). The readers and `read_parquet` go
  through `frame.model_frame`. The
  frame's own label wins over the same CRS given in another form, so nothing relabels.
  pyproj reads a label once per text (`frame._crs_of`).
- The CRS is read from the dtypes on every call, so it follows the frame through every polars
  method, and an empty frame keeps it: it goes through `to_crs`, `with_geog` and
  `write_parquet` like any other.
- polars refuses `.struct` on a `BoxXYZ`: read the bounds with
  `pl.col("bbox").ext.storage().struct.field("xmin")`. Code that works on coordinates with
  shapely and numpy takes `geometry.as_wkb(frame)` (WKB and the plain Struct), and
  `geometry.labelled` / `frame.with_bim_crs` put the types and the CRS back.
- polars' own `write_parquet` keeps every dtype with its CRS, so `read_parquet` reads such a
  file; `frame.write_parquet` adds the GeoParquet `geo` entry (GDAL, QGIS, DuckDB) and the
  `bimpolars` entry. marimo shows a BIM DataFrame as any polars frame; `geometry.wkt_of`
  still turns a geometry value into WKT for a `format_mapping`.
- Parquet layout 5: the CRS is in the dtypes, and the `bimpolars` metadata entry
  `{"version": 5, "columns": {"mesh": {"crs": ...}}}` repeats the mesh's, as GeoParquet 1.1
  does for its columns, for readers that drop Arrow extension types. `footprint`, `lightbim`
  and `geog` go to disk as `Wkb` and come back as their types. `read_parquet` refuses other
  layouts: files of older bimpolars versions don't have to stay readable (joost, 2026-12-30), so a
  change of the layout raises `METADATA_VERSION` and needs no conversion.

## Rows

Both readers give one row per element: `read_ifc` a row per `IfcProduct`, `read_speckle` a row
per element of the version and of its bundle ([speckle.md](speckle.md)).

On the structural model 1,284 of the 2,647 element rows are `IfcOpeningElement` with the solid
mesh of the void, so glTF and LightBIM filter `class != "IfcOpeningElement"`, and a caller
filters them out before `with_footprint` for a plan of the elements (`with_footprint`
outlines every mesh, openings included, because GeoParquet needs `footprint` null exactly when
`bbox` is).

Only `id` and one geometry column are obligatory. `parent_id` is the one row a row is directly
part of; a link an element can have several of doesn't go in a column.

## Properties

`properties` is `PROPERTIES_DTYPE` (`src/bimpolars/properties.py`): a polars Map from the key
(`name`, `Pset_WallCommon.LoadBearing`) to `{number, boolean, text}`, of which one is filled.
A row stores only the properties it has. Both readers build it with `properties_series`, or
from long tables with `_maps`. Read it with `prop` and `unnest_properties`, inside the package
with `property_rows` (one row per value).

- The keys are Categorical and the texts String on purpose (#15). On the architectural model of
  [test-data.md](test-data.md) that costs 0.24 GB in memory and reads a property in 1 ms; with
  String keys 0.5 GB and 9 ms. The Struct per property set it replaced took 5.7 GB.
- A Map makes no difference between a property that a row lacks and one that is null:
  `properties_series` leaves nulls out.
- The level of a storey is the property `elevation` (`ELEVATION_KEY`), in the source's
  coordinates and unit. `to_crs` leaves all properties as they
  are. A height that has to move with the CRS belongs in a geometry column.
- GDAL 3.13 skips a Map with the `large_string` or dictionary keys polars writes ("unhandled
  type") and reads the rest of the file, so QGIS shows no properties: call `unnest_properties`
  before writing a layer. DuckDB reads the Map as a `MAP`.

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

A `mesh` from another tool can have more fields than `MESH_DTYPE` (#77): the optional ones of the
geomesh spec (https://bedrock-engineer.github.io/geomesh/), for textures and colours, or those of a
later version. The spec asks readers to find fields by name, skip unknown ones and take any list
type. So:

- `geometry.labelled` (`set_crs`, `read_parquet`, `to_crs`, `mesh_storage`) checks that the fields of
  `MESH_DTYPE` are there, puts them first and in its list types (DuckDB writes every Array as a List),
  and keeps the others behind them. Compare a mesh dtype with `labelled_dtype`, not with
  `geometry_dtype`.
- The metadata can have more keys than `crs`: `images` says where the table with the images is.
  `labelled` keeps them, `as_wkb` drops them with the CRS.
- `concat` gives every model the fields of all of them (`shared_mesh_dtype`), null where a model lacks
  one, and refuses two different values of `images`.
- A material, a `base_color` and `normals` can be null, and a mesh can have no vertices: such a row has
  no `bbox`, `footprint` or `lightbim`. `tests/test_geomesh.py` has a column with every field.
