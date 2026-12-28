---
title: Georeferencing
description: Place a model on earth, and move it to a map CRS or to longitude and latitude.
---

The georeferencing functions live in `bimpolars.geobim` and on the package itself. A model from
a reader sits in its own coordinates; georeferencing says where that is on earth:

```python
import bimpolars as bim

bimdf = bim.simple_features(bim.read_ifc("sixty5.ifc"))
# Sixty5: the site origin at RD New (160071.5, 384156.5), NAP +18.625 m, the site's y-axis
# 50.36 degrees clockwise from grid north, in the model's own unit (millimetres)
crs = bim.georeferenced_bim_crs(
    "EPSG:7415", 160071.5, 384156.5, 18.625, -50.36, unit=bimdf, name="Sixty5"
)
site = bim.set_crs(bimdf, crs)  # the same geometry, now in a georeferenced BIM CRS
rd = bim.to_crs(site, "EPSG:7415")  # meshes, footprints, bbox and levels in RD New + NAP metres
bim.write_parquet(rd, "sixty5_rd.parquet")  # GeoParquet with EPSG:7415
ecef = bim.to_crs(site, "EPSG:4978")  # the whole model in earth-centered coordinates, for a globe

site = bim.with_geog(site)  # + geog: the footprints in OGC:CRS84h, next to the site's own
bim.write_parquet(site, "sixty5_geog.parquet")  # GeoParquet with geog as the primary geometry
geopandas.read_parquet("sixty5_geog.parquet", columns=["id", "class", "geog"]).to_json()  # GeoJSON
```

- `georeferenced_bim_crs(compound_crs, easting, northing, orthometric_height, rotation, *,
  unit, name)`: a BIM CRS placed on a compound CRS of a projected and a vertical CRS such as
  EPSG:7415 (RD New + NAP height), as a `pyproj.CRS` named `f"{name} georeferenced BIM CRS"`;
  any other CRS raises a `ValueError` that names what it got. It is a compound of a
  DerivedProjectedCRS with an Affine parametric transformation (EPSG:9624) and a
  DerivedVerticalCRS with a Vertical Offset (EPSG:9616), with the axes in the model's `unit`
  (`unit=bimdf` copies it); it keeps the datums of `compound_crs`, so in ISO 19111 terms it is
  not an EngineeringCRS. The site origin lands on `(easting, northing, orthometric_height)`
  and the model's y-axis points `rotation` degrees counterclockwise from grid north (for an
  IfcMapConversion: `degrees(atan2(XAxisOrdinate, XAxisAbscissa))`). PROJ then chains BIM CRS
  → compound CRS → anything.
- `set_crs(bimdf, crs)`: declares the CRS the coordinates are in (PROJJSON, a `pyproj.CRS` or
  user input such as `"EPSG:7415"`): it relabels the geometry columns and leaves the
  coordinates alone, like `GeoDataFrame.set_crs`. The CRS must have three axes.
- `to_crs(bimdf, crs)`: moves the model to another CRS with one pyproj transformation, like
  `GeoDataFrame.to_crs`: the `mesh` matrices (see [Meshes and CRSs](../meshes.md)), the geometry columns in the BIM CRS
  (`footprint` and `lightbim`; never `geog`) and the storey `elevation`s (at the plan center of the
  model) move together, `bbox` is recomputed from the moved meshes (from the moved corners of
  the old `bbox` when the frame has no `mesh` column) and the footprints are kept inside it.
  The target must have three axes, `"EPSG:7415"` and not `"EPSG:28992"`, and a mesh can't go to
  longitude and latitude: use `with_geog` for the footprints.
  `native_geom` keeps its sweeps only under an affine transformation (to the `compound_crs`
  of a georeferenced BIM CRS, for instance): the matrix is composed onto each sweep's
  `placement`, scale included, and the profile and depth stay in the sweep's own unit. A geocentric or
  differently projected target nulls it. `lightbim_qa.deviation`, a length, is scaled by the
  same matrix into the target's unit (1500 mm becomes 1.5 m in EPSG:7415), and nulled when the
  transformation is not affine. A derived CRS is passed through its base CRS, because PROJ
  otherwise applies a 3D Helmert transformation to heights still in the model's unit. It works
  with pyproj and labels the moved columns with the target CRS; `geopolars.to_crs` would run
  its own PROJ, which reads no grid files and does not go through the base CRS.
- `with_geog(bimdf)`: adds `geog`, the `footprint` of every row in OGC:CRS84h (longitude and
  latitude in degrees, ellipsoidal height in meters on WGS 84: `bimpolars.crs.CRS84H`), as a
  `geopolars.MultiPolygonXYZ`, null exactly when `footprint` is. That is the CRS GeoJSON means by its coordinates,
  so the column exports to GeoJSON as it is (`GeoDataFrame.to_json()`, `shapely.to_geojson`,
  DuckDB's `ST_AsGeoJSON`), and the written GeoParquet takes it as the primary geometry (see
  [GeoParquet](geoparquet.md)). The model keeps its own CRS and `footprint`, and `to_crs` never
  moves `geog`. A model in a plain EngineeringCRS raises: `set_crs` it first. GDAL's WKT1
  cannot say a 3D geographic CRS, so `GeoDataFrame.to_file` (pyogrio) refuses the column's
  CRS; label the frame `OGC:CRS84` first (`gdf.set_crs("OGC:CRS84", allow_override=True)`),
  which keeps the heights.
- `affine_transformation(bimdf, crs)`: the 4x4 matrix `to_crs` would apply to a placement, or
  None when the transformation is not affine over the model (within `AFFINE_TOLERANCE`, 1 µm).
- `linearized_site_to_ecef(crs)`: the 4x4 matrix from site meters to ECEF meters (EPSG:4978),
  linearized at the site origin, for CesiumJS and 3D Tiles.

Transformations to ETRS89 (`EPSG:4937`, `OGC:CRS84h`, ECEF) should follow RDNAPTRANS™2018,
which PROJ does only with the NSGI grids `nl_nsgi_rdtrans2018.tif` and `nl_nsgi_nlgeo2018.tif`
(install them, or enable the PROJ network). Without them PROJ falls back to a Helmert
transformation that is good to about a meter, and passes NAP heights off as ellipsoidal heights;
`to_crs` warns when that happens.
