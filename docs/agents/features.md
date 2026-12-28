# Footprints and GeoParquet

`simple_features` (`src/bimpolars/features.py`) adds the `FEATURE_COLUMNS` `footprint_ref` and
`footprint`, and with `lightbim=True` the LightBIM columns ([lightbim.md](lightbim.md)).
`src/bimpolars/geoparquet.py` builds the `geo` metadata that makes the written Parquet
GeoParquet, and writes it (`write_geoparquet`).

## Footprints

- `footprint` is a `polars.geo.MultiPolygonXYZ` in the BIM CRS: one type per column, so a
  single outline is a multipolygon of one part (`lightbim` unwraps it again for a support or
  a mass). A row's `footprint` is null exactly when its `mesh` is null; a mesh without plan
  area gets `MULTIPOLYGON Z EMPTY`. The footprint's bounds stay inside the row's `bbox`.
- GEOS writes an empty geometry without z, which a `MultiPolygonXYZ` refuses, and reads an
  empty polygon into a multipolygon as one empty part; `geometry.labelled` swaps every empty
  polygon or multipolygon WKB for `MULTIPOLYGON Z EMPTY` before `polars.geo.from_wkb`.
  shapely reads that back as `MULTIPOLYGON EMPTY` without z: check the WKT of geopolars.
- `simple_features` outlines every mesh, openings included, and raises when a row's `container`
  has no row in the frame ([frame.md](frame.md)).
- `plan_outline` leaves out sliver triangles (under 1e-9 of the extent squared): without that
  rule GEOS's robustness fallback leaves hairline gaps in outlines ([test-data.md](test-data.md),
  the architectural model). It retries a union that GEOS's floating-point overlay fails on
  with `grid_size` = the sliver fraction times the extent, which is the fixed-precision
  overlay that cannot fail. One MEP stair mesh of 720 faces
  (`e1d4bdfb-2688-47c1-a386-3b48116e5fd2-0008cb48`) failed until the readers rounded positions
  to 0.01 mm (#62); `test_mep` pins that it no longer does, and a synthetic test keeps the
  retry covered.

## Geometry columns

Simple-feature columns are geopolars columns with the CRS in their dtype
([frame.md](frame.md)): `footprint` and `geog` `MultiPolygonXYZ`, `lightbim` a `Wkb`.
Code that works with shapely reads them through `geometry.wkb_values` / `geometry.geometries`
and builds them with `geometry.from_geometries`. On disk all three are ISO WKB with Z, so that
GeoParquet readers (DuckDB spatial, geopandas, GDAL) take them as they are: DuckDB 2.0 reads a
native GeoArrow encoding as a plain struct. bimpolars writes the `geo` entry itself; polars'
own GeoParquet writer is experimental (`POLARS_GEOPARQUET_WRITE`) and only takes a covering
named `<geometry>_bbox`. Meshes stay nested columns.

A geometry column that is listed in `geoparquet.GEOMETRY_COLUMNS` (`geog`, `footprint`,
`lightbim`) gets `geo` metadata on write, the first present one as the primary. `bbox` is the
covering of the columns in the BIM CRS: the `geo` entry points readers at the column's x and
y fields, which every footprint lies within, so that a spatial filter can skip row groups. A
GeoParquet covering has no z slot, and the column's `zmin..zmax` is the mesh's, which a
footprint flat at its storey's elevation often lies outside of; the column keeps all six. A
column `bbox` does not cover gets the x and y bounds of its own coordinates.

`geog` has a CRS of its own and no covering ([geobim.md](geobim.md)).
