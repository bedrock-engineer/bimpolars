# The BimDataFrame

A `BimDataFrame` is one BIM model: a [polars](https://pola.rs) DataFrame with one row per
element, with or without geometry, whose geometry columns are geopolars (GeoArrow) columns.
Their dtypes carry the coordinate reference system of the model, the BIM CRS, as
[PROJJSON](https://proj.org/en/stable/specifications/projjson.html), also when it is a plain
engineering CRS of a model that is not placed on earth yet. Bounding boxes are
`geopolars.BoxXYZ`, footprints `geopolars.MultiPolygonXYZ` and meshes plain nested columns, so
the whole model filters, joins and aggregates like any other DataFrame, keeps its CRS while it
does, and round-trips through Parquet, as GeoParquet once it has footprints.

```python
import polars as pl
import bimpolars

bdf = bimpolars.read_ifc("sixty5_O-S1-CON-structural-engineering.ifc")
bdf.schema
# id: String, name: String, class: Categorical, properties: Struct, container: String,
# elevation: Float64, native_geom: List(Struct), mesh: Struct, bbox: BoxXYZ(crs=<the BIM CRS>)

columns = bdf.filter(pl.col("class") == "IfcColumn")  # a BimDataFrame, CRS and all
columns.select(
    "id",
    "name",
    load_bearing=pl.col("properties").struct.field("Pset_ColumnCommon").struct.field("LoadBearing"),
    triangles=pl.col("mesh").struct.field("faces").list.len() // 3,
)

# Outline the elements, not the voids of the openings; the storeys stay to place the footprints
elements = bdf.filter(pl.col("class") != "IfcOpeningElement")
bdf = bimpolars.simple_features(elements)
bdf.schema  # + footprint_ref: String, footprint: MultiPolygonXYZ(crs=<the BIM CRS>)
bdf.write_parquet("sixty5.parquet")  # GeoParquet: footprint is the primary geometry
bimpolars.read_parquet("sixty5.parquet").equals(bdf)  # True, CRS included

# The structural-analysis model: beams and columns as lines, slabs and walls as midplanes
analysis = bimpolars.simple_features(bdf, lightbim=True)
analysis.select("id", "lightbim", "lightbim_kind", "lightbim_qa")

from pathlib import Path

Path("sixty5.glb").write_bytes(bimpolars.element_meshes_glb(bdf))  # glTF, one material per style

import geopandas

geopandas.read_parquet("sixty5.parquet", columns=["id", "class", "footprint"]).crs
# <Engineering CRS: {"$schema": ...}>  Name: MM16169 model coordinates, millimetre axes
```

## CRS and polars methods

A CRS goes in in any form pyproj reads: PROJJSON, a `pyproj.CRS`, `"EPSG:7415"`, an EPSG code
or WKT (`bimpolars.CRSLike`). A `BimDataFrame` stores it as PROJJSON text in the dtypes of its
geometry columns in the BIM CRS (`bbox`, `footprint`, `lightbim`), which is what its GeoParquet
and glTF metadata carry, and hands it out as a `pyproj.CRS` (`bdf.crs`), like
`GeoDataFrame.crs`, and as a PROJJSON dict (`bdf.projjson`). `mesh`, `native_geom` and
`elevation` are in the BIM CRS of `bbox`; `geog` is always OGC:CRS84h. One model has one BIM
CRS, as one geopolars column has one CRS.

Since the CRS travels with the columns, polars works on the BimDataFrame itself:
`bdf.filter(...)`, `bdf.join(...)` and `bdf.with_columns(...)` give a BimDataFrame, `bdf["id"]`
is the Series, `"id" in bdf` and `for column in bdf` go over the columns, and
`pl.DataFrame(bdf)`, pyarrow and DuckDB read it through the Arrow stream, CRS included. A frame
without rows keeps its CRS. The bimpolars functions also take the plain polars frames that
`bdf.pipe(...)` and a `group_by` loop hand out. `bimpolars.concat(bdfs)` stacks models in one
BIM CRS and refuses models in different ones: move them into one with `to_crs`, or stack only
their `geog`. A notebook shows the CRS by its name and the geometry columns as WKT, display
only; `mo.ui.table(bdf)` works too.

The geopolars functions work on the columns (`geopolars.to_wkt("footprint")`,
`geopolars.is_valid_ogc(...)`). Two caveats for a model: measure with
`distance_method="planar"` (the default measures on the ellipsoid, and refuses an engineering
CRS), and move a model with `bimpolars.to_crs`, not `geopolars.to_crs`, whose bundled PROJ
cannot read the grid files of transformations such as RDNAPTRANS2018
(see [Georeferencing](georeferencing.md)). polars' `struct` methods refuse a `BoxXYZ`: read
`bbox` through `pl.col("bbox").ext.storage().struct.field("xmin")`.
