# Georeferencing: CRSs, PROJ, to_crs and geog

`src/bimpolars/geobim.py` georeferences a model: `georeferenced_bim_crs`, `set_crs`, `to_crs`,
`with_geog`, `affine_transformation` and `linearized_site_to_ecef`, all exported at the top
level too. pyproj is a core dependency: every CRS argument goes through `crs.resolve_crs`, and
a model stores its CRS as PROJJSON text in its geometry dtypes ([frame.md](frame.md)).

## CRSs

- A model's BIM CRS is a plain engineering CRS fresh from a reader (`engineering_crs`), or a
  georeferenced BIM CRS from `georeferenced_bim_crs` (named `f"{name} georeferenced BIM
  CRS"`; files written before #42 say `"{name} site CRS"`, which is only a label). The
  compound CRS (EPSG:7415) is a parameter of it, not a column. "Site" is left for the site
  origin.
- `set_crs` relabels the geometry columns in the BIM CRS (`frame.with_bim_crs`) and moves no
  coordinate. A frame has one BIM CRS, so one transformer moves all of it.

## pyproj, not geopolars, for the coordinates

geopolars 0.1 has `to_crs`, but bimpolars keeps pyproj for the coordinate math (#51):

- geopolars bundles its own PROJ, built without TIFF: it finds the NSGI grids and then says
  `TIFF grid, but TIFF support disabled in this build`, and falls back without a warning
  (NAP 0 at Strijp-S comes out as 0.0 m ellipsoidal height, 43.92 m with the grids).
- A direct `polars.geo.to_crs` of a georeferenced BIM CRS meets the DerivedVerticalCRS ordering
  below (0.69 m at 50 m height); going through the base CRS is exact.
- `polars.geo.area` and `length` default to `distance_method="auto"`, which refuses an
  engineering CRS and measures a georeferenced BIM CRS on the ellipsoid (50,005,371 mm² for a
  50 m² plan): model quantities need `distance_method="planar"`.

So `to_crs` and `with_geog` work on `geometry.as_wkb(frame)` (WKB and the plain `bbox`
Struct) with shapely and pyproj, and label the result with the target CRS.

## to_crs

- `to_crs` moves `mesh`, the columns of `geobim.WKB_COLUMNS` (`footprint`, `lightbim`;
  never `geog`, which is always OGC:CRS84h) and `elevation` (as a point at the plan centre of
  the model).
- A mesh keeps its positions; only its `matrix` changes (#62). `_affine_matrix` fits one
  matrix to the move at 9 points of a cube of at least 500 m around the model and accepts it
  within 1 µm (`AFFINE_TOLERANCE`): then every row gets that matrix times its own. Otherwise
  each row gets a matrix fitted at the centre and corners of its own box (at least 1 m each
  way, `_fitted_meshes`), and `to_crs` warns when a row's fit is more than 1 mm off
  (`ELEMENT_TOLERANCE`: elements of a few hundred metres on a curved move such as RD New to
  ECEF). joost chose a warning over rewriting such a mesh's positions (2026-12-28), to learn
  whether the case occurs before building for it.
- A mesh never goes to a geographic CRS (OGC:CRS84h, EPSG:4979): no viewer draws a mesh in
  degrees, and degrees and metres in one matrix mean nothing. `to_crs` refuses and points to
  `with_geog` (footprints) and EPSG:4978 (geocentric); `set_crs` refuses one when the mesh has
  rows.
- It recomputes `bbox` from the moved meshes (from the eight moved corners of the old `bbox`
  when the frame has no `mesh` column), and keeps the WKB columns inside their `bbox` with
  `features._clamp_xy`, which clips x and y and keeps z (`shapely.transform` drops z unless
  `include_z=True`).
- It nulls `native_geom` when the transformation is not affine over the model, and otherwise
  composes the 4x4 matrix of `affine_transformation` onto each sweep's `placement`
  (`geobim._place_sweeps`): the matrix carries the unit scale, so the profile and the depth
  stay in the sweep's own unit.
- `lightbim_qa.deviation` is a length: `geobim._scale_deviations` scales it by the matrix's
  cube-root determinant, or nulls it when there is no matrix.
- Targets have three axes (`EPSG:7415`, never `EPSG:28992`): the model's unit becomes the
  target's, and a model stays in one unit per axis.

## PROJ transformations

- Every transformation goes through `geobim._transformer`, which goes through the base CRS of a
  derived compound CRS. PROJ applies the deriving conversion of a DerivedVerticalCRS after the
  geodetic step of the horizontal part, so a 3D Helmert transformation (the fallback without
  grids) reads a millimetre site's heights as metres: 0.7 m of horizontal error at 50 m height,
  and an ECEF linearization tilted by 0.8 degrees.
- Without the NSGI grids (`nl_nsgi_rdtrans2018.tif`, `nl_nsgi_nlgeo2018.tif`; cdn.proj.org is
  blocked from the cloud containers, and the PROJ network is off) PROJ falls back to a Helmert
  transformation that is good to about a metre and a ballpark vertical step that passes NAP
  heights off as ellipsoidal heights. `geobim._transformer` warns (a `UserWarning` pointing at
  the caller) when `TransformerGroup(...).best_available` is False; the `description` of a lazy
  `Transformer` does not say which operation runs. A test of a transformation to ETRS89 states
  that tolerance or checks the group.

## geog

- `geog` (`geobim.with_geog`) is `footprint` through `geobim._transformer` to OGC:CRS84h
  (`crs.CRS84H`, the PROJJSON written out so that the metadata does not change with PROJ), null
  exactly when `footprint` is, `MULTIPOLYGON Z EMPTY` where the footprint is. Its dtype names
  `geometry.GEOG_CRS`.
- `to_crs` never moves it: `geobim.WKB_COLUMNS` leaves it out.
- Models in different BIM CRSs do not stack, their `geog` does: `pl.concat` of their
  `select("id", ..., "geog")`, written with `geoparquet.write_geoparquet`, is a web map.
- Its `geo` entry has `CRS84H` as the CRS, the bounds of its own coordinates as the file `bbox`
  (decoded with shapely on write) and no covering, since `bbox` is in the BIM CRS; geopandas's
  `bbox=` filter then refuses the file (it needs a covering on the primary column).
- pyogrio writes a CRS as WKT1, which cannot say a 3D geographic CRS, so
  `GeoDataFrame.to_file` on a `geog` frame needs `set_crs("OGC:CRS84", allow_override=True)`
  first; `to_json()` works as it is.
- The Sixty5 site origin is at 5.46015 E, 51.44648 N (Strijp-S); the model lies within 0.002
  degrees.
