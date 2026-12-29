---
title: Functions
description: Every public function of bimpolars.
---

Functions without a module in front are on the package itself: `import bimpolars as bim`, then
`bim.read_ifc(...)`.

## Reading

### read_ifc

```python
read_ifc(source, *, threads=None)
```

Reads every product of an IFC into a DataFrame,
tessellated by ifcopenshell in the model's own coordinates and length unit. The columns:

- `id`, `class` (Categorical IFC class). Every `IfcProduct` is a row, openings
  included: an `IfcOpeningElement` row carries the solid mesh of the void it cuts, so filter
  `class != "IfcOpeningElement"` before outlining or rendering elements.
- `properties` (`PROPERTIES_DTYPE`): the element's `name`, and its property and quantity sets
  (the type's included), as a Map with keys such as `Pset_WallCommon.LoadBearing`. Read it with
  [`prop`](#prop) and [`unnest_properties`](#unnest_properties). The set `attributes` holds the entity's `PredefinedType` (its type's, or `ObjectType` when it is
  USERDEFINED), which tells a base slab from a floor.
- `parent_id`: the `id` of the row this one is directly part of: the storey for most elements,
  the stair for a flight, the wall for an opening and the window in it, the building for a storey,
  the element for its ports. Null for the site and for elements that are in nothing; `elevation`: the storey's level in model coordinates.
- `native_geom` (`NATIVE_GEOM_DTYPE`): the extruded solids (`IfcExtrudedAreaSolid`) of the
  body, mapped items resolved and both operands of a union kept, as a list of sweeps:
  `placement` (a row-major 4x4 matrix from the sweep's coordinates to the BIM CRS),
  `profile` (a 2D WKB polygon with its voids), `profile_type`, `profile_name`, `depth`,
  `direction` and `clipped` (the IFC cut the solid afterwards, by a difference or an
  intersection). Breps and other solids are left out, so a list can describe part of a body;
  null when there is no sweep. LightBIM takes a member's axis or midplane from it.
- `mesh`: a `bimpolars.Mesh`, which is a glTF mesh with a CRS: `matrix` puts the element in its
  place, and `primitives` holds, for every material, the `positions` in the element's own
  coordinates, `normals` (null for now), the `indices` of the triangles and the `material`. See
  [Meshes and CRSs](../meshes.md); `bbox`: a `geopolars.BoxXYZ` over
  `{xmin, ymin, zmin, xmax, ymax, zmax}` (`BBOX_DTYPE`), in the model's engineering CRS.
  Rows without geometry have a null `mesh` and `bbox`.

### read_speckle

```python
read_speckle(objects, bundle=None, *, name=None)
```

Reads the v3 objects of a Speckle version
into a DataFrame, instances expanded, with the Revit categories, parameters and levels
of the version's bundle when one is given. See [Speckle](../guides/speckle.md).

### version_objects

```python
version_objects(source, version)
```

The v3 objects of one version, root first, from a local
copy: a Parquet file with `version_id`, `object_id`, `is_root` and `content` columns, or a
SQLite database with `versions(version_id, v3_root_id)` and `objects(hash, content)`.

### bundle_objects

```python
bimpolars.speckle.bundle_objects(bundle)
```

The v3 objects of a bundle-only version, built
from its bundle (a folder of `<name>.<table>.parquet` files, or the bundle's URL in the
bimpolars bucket) with specklepy, the `[speckle]` extra; the placed elements keep the
geometry they carry themselves and definition geometry keeps its materials.
`bimpolars.speckle.bundle_model(bundle)` opens such a bundle as a specklepy `Model`. See
[Speckle](../guides/speckle.md).

### bundle_folder

```python
bimpolars.speckle.bundle_folder(bundle)
```

The local folder of a bundle given as a folder or
as its URL in the bucket (fetched with `fetch_bundle`), as `read_speckle` and
`bundle_objects` take it.

## The BIM DataFrame

### bim_crs

```python
bim_crs(bimdf)
```

The BIM CRS of a model as a `pyproj.CRS`, like `GeoDataFrame.crs`. Raises when the frame has no
geometry column in the BIM CRS, or when those columns name no CRS or different ones. Every function
that takes a model does the same check.

### concat

```python
concat(bimdfs, *, how="vertical")
```

Stacks models in one BIM CRS like `pl.concat` (`how` is `"vertical"`, `"diagonal"` or their
`_relaxed` variants). Models in different CRSs are refused.

### write_parquet

```python
write_parquet(bimdf, file, **kwargs)
```

Writes a model to Parquet, as GeoParquet when it has a `geog`, `footprint` or `lightbim` column. The
keyword arguments go to Polars' `write_parquet`. See [GeoParquet](../guides/geoparquet.md).

### read_parquet

```python
read_parquet(source)
```

Reads a file that `write_parquet` or Polars wrote, CRS included. The
`bimpolars` key of the Parquet file metadata holds the layout version, 5, and repeats the CRS of the
`mesh` column for readers that skip Arrow extension types. Files of version 4 (`name` and `container` columns, `properties` as a
Struct), 3 (the mesh as vertices,
faces and styles), 2 (a `bim_crs` column) and 1 (the CRS in that key) still read.

### properties_series

```python
properties_series(rows)
```

The `properties` column (`PROPERTIES_DTYPE`) from one dictionary per row, for a BIM DataFrame you build
yourself or for a reader of your own. Nested dictionaries become dotted keys: `{"Pset_WallCommon": {"LoadBearing":
True}}` gives `Pset_WallCommon.LoadBearing`. Every value is stored as a number, a boolean or text, a list as
JSON text.

### prop

```python
prop(name, kind)
```

An expression for one property of every row, named after the property: `bim.prop("BaseQuantities.NetVolume",
"number")`. The `kind` is `"number"`, `"boolean"` or `"text"`. A row without the property, or with a value of
another kind, gives null.

### unnest_properties

```python
unnest_properties(bimdf, names=None)
```

Replaces the `properties` column by one typed column per property: all properties the rows have, or only
`names`. A property that has values of different kinds becomes text. Filter first: a whole model can have tens
of thousands of different properties.

### level_ids

```python
level_ids(bimdf)
```

The `id` of the level each row is on, as a Series `level_id`: the nearest row with an `elevation`, looking from
the row itself up through `parent_id`. Null for a row that is on no level. Raises when a `parent_id` isn't in the
frame.

## Footprints and LightBIM

### simple_features

```python
simple_features(bimdf, *, lightbim=False, kind=None)
```

Adds the plan footprint of every row
with a mesh, in two columns, and with `lightbim=True` the three columns of
[LightBIM](../guides/lightbim.md):

- `footprint`: the outline of the mesh in plan, the union of its triangles projected to the
  XY plane, as a `geopolars.MultiPolygonXYZ` in the BIM CRS (one part for most elements),
  lying flat at the level of the `footprint_ref` row. Holes and separate parts survive. A
  mesh with no plan area (all triangles vertical) gets `MULTIPOLYGON Z EMPTY`; a row
  without a mesh gets null.
  Every mesh is outlined, an `IfcOpeningElement`'s void included: filter openings out first
  for a plan of the elements.
- `footprint_ref`: the `id` of the row whose level the footprint lies at: the row's
  level ([`level_ids`](#level_ids)) when it has one, else the row itself at the lowest z of its mesh.

Every row's `parent_id` must be in the frame: filter the elements, but keep the rows that
others are part of, or `simple_features` raises. For shapely, decode the column with
`bimpolars.geometry.geometries(bimdf["footprint"])`.

### lightbim_features

```python
bimpolars.lightbim.lightbim_features(bimdf, *, kind=None)
```

The LightBIM columns on their own,
for a frame that has its footprints. The class table is `bimpolars.lightbim.CLASSES`.

### plan_outline

```python
plan_outline(vertices, faces)
```

The plan outline of one triangle mesh as a 2D shapely
Polygon or MultiPolygon, the union of its triangles projected to XY, for a mesh outside a
frame. Slivers (triangles with less plan area than 1e-9 of the extent squared) are left
out.

## CRSs and georeferencing

The functions that place and move a model are in [Georeferencing](../guides/georeferencing.md):
`georeferenced_bim_crs`, `set_crs`, `to_crs`, `with_geog`, `affine_transformation` and
`linearized_site_to_ecef`.

### engineering_crs

```python
engineering_crs(name, *, unit, datum)
```

A plain EngineeringCRS as PROJJSON in a given
length unit (a known name, a `LinearUnit(name, conversion_factor)`, or a CRS or a model whose
unit it copies), which a model without georeferencing gets. `bim.bim_crs(bimdf).axis_info[0].unit_name`
reads the unit back.

## glTF

### element_meshes_glb

```python
element_meshes_glb(bimdf, *, normals=True)
```

The meshes as binary glTF (`bytes`), in meters,
one primitive per material (its `name` and `base_color`), without
the `IfcOpeningElement` rows. See [glTF](../guides/gltf.md).

### triangles_glb

```python
triangles_glb(groups)
```

Any triangles in meters, z up, as flat-shaded binary glTF: per
material name an `(n, 3, 3)` array of corners and an RGB or RGBA color in 0..1.

## Test data

### fetch

```python
bimpolars.data.fetch(key, *, download=True)
```

The path of a test or example model, downloaded
from `http://r2.eu.bedrock.engineer/bimpolars/` on first use into `bimpolars.data.data_dir()`:
`BIMPOLARS_DATA_DIR`, else `$XDG_CACHE_HOME/bimpolars`, else `~/.cache/bimpolars`. The key
may be given as its URL in the bucket. `bimpolars.data.fetch_bundle(prefix)` fetches the
tables of a Speckle bundle (`bimpolars.data.BUNDLE_TABLES`) the same way and gives their
folder; a bundle's overflow geometry shards (`<name>.geometries.<N>.parquet`, past 1.5 GiB
of geometry) are not among them, so read such a bundle from a complete folder.

### bucket_key

```python
bimpolars.data.bucket_key(key_or_url)
```

The key of a URL in the bucket (`http` or `https`,
percent-encoded or not), which `fetch` and `fetch_bundle` use; a URL outside the bucket, or
a key that would leave the data folder (absolute, a drive or `..`), raises `ValueError`.
