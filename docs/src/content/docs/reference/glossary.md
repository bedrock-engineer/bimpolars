---
title: Glossary
description: The terms that these docs use, with one meaning each.
---

bimpolars brings three fields together: BIM, DataFrames and coordinate systems. You probably know one of
them better than the others. Each term here has one meaning on all pages. Where another page links a
term, hover over the link to read the first paragraph of its definition. On a phone, tap it.

## BIM DataFrames

### BIM DataFrame

A Polars DataFrame with one row per building element, in which every row has an `id` and all geometry is
in one known coordinate reference system, the BIM CRS.

[The BIM DataFrame](../bim-dataframe.md) explains the rules, and [Columns](columns.md) lists the
columns.

### Dtype

The data type of a column in a DataFrame, such as text or a 64-bit number. A geometry column has a dtype
that also names the coordinate reference system of its coordinates.

That's why the BIM CRS stays with a column when you filter or join. Technically such a dtype is an Arrow
extension type: an ordinary type with a name and metadata added to it.

### Element

One thing in a building model that has its own id, such as a wall, a beam, a window or a storey. In a BIM
DataFrame each element is a row.

Not every element is something you can touch. A storey has no shape, and an [opening](#opening) is a hole.

### Geometry column

A column that holds a shape or a place for each element, in a known coordinate reference system. In a BIM
DataFrame these are `mesh`, `bbox`, `footprint`, `lightbim`, `geog` and `native_geom`.

### Model

The building data that comes from one IFC file or one Speckle version.

One BIM DataFrame can hold several models, as long as they're in the same BIM CRS.

### Parent

The element that another element is directly part of. The parent of a window is its wall, the parent of the
wall is its storey, and the parent of the storey is its building.

The column `parent_id` holds the `id` of the parent.

### Property

A named value that says something about an element, such as its fire rating or its volume.

The column `properties` holds all properties of an element, its name included.

### Property set

A named group of properties in IFC, such as `Pset_WallCommon` for what most walls have in common. A
quantity set is the same for measured values, such as `BaseQuantities`.

In the column `properties` the name of the set comes first: `Pset_WallCommon.LoadBearing`.

## Geometry

### Bounding box

The smallest box around a shape whose sides follow the axes of the coordinate reference system. It takes
six numbers, so a computer can search through many boxes quickly.

### Extrusion

A solid that you get by pushing a flat profile along a straight line, such as the I-shape of a steel beam
over the length of that beam.

In the code it's called a sweep, as in `SWEEP_DTYPE`.

### Footprint

The outline of an element seen from above, as a flat polygon that can have holes and separate parts.

### LightBIM

A simplified version of a building model for structural analysis. A beam becomes the line along its axis,
and a wall or a floor becomes the plane in the middle of its thickness.

See [LightBIM](../guides/lightbim.md).

### Matrix

A table of 4 by 4 numbers that moves, turns and scales a shape in one calculation. The matrix of a mesh
takes the shape from the element's own coordinates to its place in the BIM CRS.

### Member

An element as LightBIM sees it: a curve, a surface, a support or a mass. A beam is a curve, a wall is a
surface, and a footing is a support.

### Mesh

A shape made of triangles, as graphics cards draw it. In a BIM DataFrame it's a glTF mesh: the triangles
in the element's own coordinates, with a matrix that puts them in their place.

See [Meshes and CRSs](../meshes.md).

### Primitive

The part of a mesh that has one material: a list of points, and the triangles between them. A window with
a wooden frame and a glass pane has two primitives.

## Coordinate reference systems

### Affine transformation

A change of coordinates that only moves, turns, stretches or skews, so that straight lines stay straight
and parallel lines stay parallel. One matrix can do it for a whole model.

From a georeferenced BIM CRS to the map grid that it's placed on is affine. From there to longitude and
latitude is not, because the earth is curved.

### BIM CRS

The coordinate reference system in which the geometry of a BIM DataFrame is drawn. There's one for the
whole DataFrame.

It starts as an [engineering CRS](#engineering-crs). Once you say where the model is on earth, it's a
[georeferenced BIM CRS](#georeferenced-bim-crs).

### Compound CRS

A coordinate reference system made of two others: one for the position on the map and one for the height.
EPSG:7415 combines RD New, the Dutch map grid, with heights in NAP.

### Coordinate reference system (CRS)

The definition of what coordinates mean: where the origin is, which way the axes point, and in which unit
they are. Without it, coordinates are only numbers.

### Earth-centered coordinates (ECEF)

Coordinates in meters with the origin at the center of the earth and axes that turn with it, EPSG:4978.
Globes such as CesiumJS use them. ECEF stands for earth-centered, earth-fixed.

### Ellipsoidal height

The height above the ellipsoid, a smooth mathematical shape that approximates the earth. GPS measures this
height. It isn't the height above sea level: in the Netherlands it's more than 40 meters higher than the
height in NAP.

### Engineering CRS

A coordinate reference system for one project or one building, with its own origin and axes. It doesn't say
where that origin is on earth.

A model straight from a reader is in an engineering CRS. The term comes from ISO 19111, the standard for
coordinate reference systems.

### EPSG code

A number for a coordinate reference system in the public EPSG register, such as EPSG:7415 for the Dutch
map grid with heights in NAP.

### Georeferenced BIM CRS

A BIM CRS that also says where the model is on earth: at which point of a map grid its origin lies, at what
height, and how far it's turned.

[`georeferenced_bim_crs`](api.md#georeferenced_bim_crs) makes one. The coordinates of the model stay as
they are.

### Grid north

The direction in which the northing of a map grid increases. It differs a little from true north, the
direction to the North Pole, because a flat map can't follow the curve of the earth.

The rotation of a model is measured from grid north.

### Helmert transformation

A calculation that moves coordinates from one national or global reference system to another with seven
numbers: three shifts, three rotations and a scale. For the Netherlands it's good to about a meter.

More accurate transformations, such as [RDNAPTRANS](#rdnaptrans), also use grid files with corrections.

### Map grid

A coordinate reference system for a flat map, with an easting and a northing, mostly in meters. RD New is
the map grid of the Netherlands. ISO 19111 calls it a projected CRS.

### OGC:CRS84h

Longitude and latitude in degrees, in that order, with the ellipsoidal height in meters, on WGS 84. It's
what GeoJSON means by coordinates.

The `geog` column is always in this coordinate reference system.

### PROJ

The open source library that most GIS software uses to convert coordinates. bimpolars uses it through the
Python package pyproj.

### PROJJSON

A way to write down a coordinate reference system in full as JSON text, from the PROJ library. bimpolars
stores the BIM CRS in this form.

### RD New and NAP

The Dutch national coordinates. RD New is the map grid, with an easting and a northing in meters. NAP is the
height, with zero at about sea level. Together they are EPSG:7415.

### RDNAPTRANS

The official calculation between the Dutch national coordinates and ETRS89, the European reference system.
It needs two grid files with corrections, which PROJ doesn't install by itself.

See [Georeferencing](../guides/georeferencing.md).

### Site origin

The point (0, 0, 0) of a model. To georeference the model, you say where on earth this point is.

## IFC and Speckle

### IFC

The open standard for exchanging building models between programs, Industry Foundation Classes, managed by
buildingSMART.

See [Read an IFC file](../guides/ifc.md).

### IFC class

What kind of thing an element is according to IFC, such as `IfcBeam`, `IfcWall` or `IfcBuildingStorey`.

### Opening

A hole that is cut out of another element, such as a wall. IFC stores it as an element of its own,
`IfcOpeningElement`, whose shape is the material that is taken away.

Leave openings out when you count elements or draw them.

### Speckle

A platform to exchange building models between programs, over the internet. It keeps every version of a
model.

See [Speckle](../guides/speckle.md).

### Speckle bundle

A set of Parquet files that holds one version of a model on Speckle: the elements, their properties and
their geometry.

### Speckle instance

One use of a shape that Speckle stores once and places several times, such as one of twenty identical
chairs. The instance says only where that shape goes.

Speckle calls the stored shape a definition. `read_speckle` gives every element its own mesh.

### Speckle v3 objects

The older form of a model on Speckle: a set of JSON texts that refer to each other, with one text per object.
`read_speckle` reads this form.

### Storey

A floor level of a building, such as the ground floor. It's a row without a shape, and other elements point
to it as their parent.

Its height is the property `elevation`. Revit calls it a level, so the storeys from a Speckle bundle have
the class `Levels`.

## Files and viewers

### geomesh

A specification for a column with triangle meshes in a coordinate reference system, for Arrow and Parquet.
The `mesh` column of bimpolars follows it.

See [the geomesh spec](https://bedrock-engineer.github.io/geomesh/).

### GeoParquet

A Parquet file with metadata that says which columns hold geometry and in which coordinate reference
system. QGIS and DuckDB, among others, read it.

See [GeoParquet](../guides/geoparquet.md).

### glTF

The standard file format for 3D models on the web, which CesiumJS, three.js and Blender read. A `.glb` file
is glTF in one binary file.

See [glTF](../guides/gltf.md).

### Primary geometry column

The column that software shows on the map when a GeoParquet file has several geometry columns. In a file from
bimpolars it's `geog`, else `footprint`, else `lightbim`.
