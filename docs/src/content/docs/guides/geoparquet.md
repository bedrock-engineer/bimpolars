---
title: GeoParquet
description: What bimpolars writes to GeoParquet, and how GeoPandas and DuckDB read it.
---

`bim.write_parquet` on a frame with a `geog`, `footprint` or `lightbim` column writes
[GeoParquet 1.1](https://geoparquet.org): those columns go to disk as ISO WKB, which every
GeoParquet reader takes, and the file metadata gets a `geo` entry
(`bimpolars.geoparquet.geo_metadata`) that lists each of them WKB encoded with its geometry
types and the CRS its dtype names, as PROJJSON: `footprint` in the BIM CRS, `geog` in OGC:CRS84h. The first
one present is the primary geometry column (`bimpolars.geoparquet.GEOMETRY_COLUMNS`): `geog`
when `with_geog` added it, so that a reader that takes the primary column has longitude and
latitude, else `footprint`. When the frame has its `bbox` column, the entry also names that
column as the *covering* of the footprints: a pointer that tells a reader that each row's
footprint lies within `bbox.xmin..xmax` and `bbox.ymin..ymax`, so that a spatial filter can
skip row groups. A GeoParquet covering has those four slots and no z; the `bbox` column itself
keeps all six fields. The entry's own bounding box, one for the whole file, is x and y only
for another reason: the footprints lie flat at their storey's elevation, which is often
outside the mesh's `zmin..zmax`, so the mesh's z range would not contain them. `geog` is in
degrees, which `bbox` does not cover, so its entry gets the bounds of its own coordinates and
no covering (`geopandas.read_parquet(..., bbox=...)` filters on the primary column's covering
and refuses a file whose primary column has none). Readers that understand GeoParquet then
find the footprints with their CRS, and can skip row groups with the bbox:

```python
geopandas.read_parquet("sixty5.parquet", columns=["id", "footprint"], bbox=(0, 0, 10_000, 10_000))

# The geog of models in different BIM CRSs, which do not stack as models, for one web map
web = pl.concat([bimdf.select("id", "class", "geog") for bimdf in placed_models])
bim.geoparquet.write_geoparquet("web.parquet", web)
```

```sql
LOAD spatial;  -- DuckDB
SELECT id, ST_Area(footprint) FROM read_parquet('sixty5.parquet') WHERE bbox.xmax < 10000;
```

Polars' own `bimdf.write_parquet` writes none of this metadata, so these tools don't find the
footprints in its files.

`lightbim` is a GeoParquet geometry column too, listed after `footprint` with the same CRS and
covering: every reduction lies within its row's `bbox`. `mesh` and `native_geom` are not GeoParquet
geometries. `mesh` carries its CRS in its own dtype, `native_geom` is in the same BIM CRS.

## Properties in QGIS

QGIS leaves the `properties` column out, because its reader, GDAL, doesn't read a Map as Polars writes it. DuckDB
does. For QGIS, write one kind of object with a column per property:

```python
walls = bimdf.filter(pl.col("class") == "IfcWallStandardCase")
bim.write_parquet(bim.unnest_properties(walls), "walls.parquet")
```
