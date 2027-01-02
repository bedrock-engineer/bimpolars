---
title: Columns
description: Every column of a BIM DataFrame, with its type, what it holds and which function fills it.
---

A [BIM DataFrame](glossary.md#bim-dataframe) needs an `id` and at least one geometry column in the
[BIM CRS](glossary.md#bim-crs): `mesh`, `bbox`, `footprint` or `lightbim`. All other columns are
optional, and you can add your own.

| Column | What it holds | Type | Filled by |
|---|---|---|---|
| [`id`](#id) | The element's own id | `String` | the readers |
| [`parent_id`](#parent_id) | The `id` of the element that it's part of | `String` | the readers |
| [`class`](#class) | What the element is | `Categorical` | the readers |
| [`properties`](#properties) | Everything else that is known about it | `Map` | the readers |
| [`native_geom`](#native_geom) | The geometry in the format it was delivered in | `List` | [`read_ifc`](api.md#read_ifc), [`read_speckle`](api.md#read_speckle) with a bundle |
| [`mesh`](#mesh) | The shape as triangles | `bimpolars.Mesh` | the readers |
| [`bbox`](#bbox) | The box around the mesh | `geopolars.BoxXYZ` | the readers |
| [`footprint`](#footprint) | The outline in plan | `geopolars.MultiPolygonXYZ` | [`with_footprint`](api.md#with_footprint) |
| [`geog`](#geog) | The footprint in longitude and latitude | `geopolars.MultiPolygonXYZ` | [`with_geog`](api.md#with_geog) |
| [`lightbim`](#lightbim) | The element as a line or a plane | `geopolars.Wkb` | [`with_lightbim`](api.md#with_lightbim) |
| [`lightbim_kind`](#lightbim_kind) | What the element is in a structural analysis | `Struct` | [`with_lightbim`](api.md#with_lightbim) |
| [`lightbim_qa`](#lightbim_qa) | How `with_lightbim` got to that line or plane | `Struct` | [`with_lightbim`](api.md#with_lightbim) |

The readers are [`read_ifc`](api.md#read_ifc) and [`read_speckle`](api.md#read_speckle). Both always
give the first seven columns, in this order. A row without geometry, such as a storey, has null in
every geometry column.

## id

- **From IFC:** the `GlobalId` of the element.
- **From Speckle:** the `applicationId` of the object, which is the UniqueId for a Revit model. An
  object without one gets its Speckle `id`, and a level gets `level-<node id>`.

## parent_id

The `id` of the one row that this row is directly part of, or null when there is none.

- **From IFC:** the wall for an opening and for the window in it, the stair for a stair flight, the
  storey for most other elements, and the building for a storey.
- **From Speckle:** the element that the [bundle](glossary.md#speckle-bundle) names as the parent,
  such as the curtain wall of a mullion, and otherwise the level. Without a bundle it's null.

## class

- **From IFC:** the [IFC class](glossary.md#ifc-class), such as `IfcBeam`.
- **From Speckle:** the category of the object, such as the Revit category `Walls`. An object without a
  category gets its `speckle_type`. The levels from a bundle have the class `Levels`.

## properties

A Polars `Map` from the name of a [property](glossary.md#property) to its value. A row holds only the
properties that it has. Read them with [`prop`](api.md#prop) or
[`unnest_properties`](api.md#unnest_properties).

A property in a set has the name of the set in front, with a dot: `Pset_WallCommon.LoadBearing`. These
names are the same for both readers:

- `name` is the name of the element.
- `elevation` is the height of a storey, in the coordinates and the length unit of the source.
  [`to_crs`](api.md#to_crs) doesn't change it.

`read_ifc` also gives `attributes.PredefinedType`, which tells a base slab from a floor.

Every value has three fields, and one of them is filled:

| Field | Type | What it holds |
|---|---|---|
| `number` | `Float64` | An integer or a decimal number |
| `boolean` | `Boolean` | True or false |
| `text` | `String` | A text, or a list as the text of its JSON |

## native_geom

The geometry of the element in the format it was delivered in. For an element from an IFC file, that's IFC.
For an element from a [Speckle bundle](glossary.md#speckle-bundle), it's SGEO, Speckle's binary geometry
format. Without a bundle, `read_speckle` leaves the column empty.

It's a list, because a source can describe one element with more than one shape: a beam in an IFC file
can have a solid and the line along its length, and a Speckle bundle can build one element from several
meshes. Each shape has these fields:

| Field | Type | What it holds |
|---|---|---|
| `role` | `String` | What the shape is for in the source, such as `body` for the solid or `axis` for the line along a beam |
| `media_type` | `String` | How to read `data`, as an [IANA media type](https://www.iana.org/assignments/media-types/media-types.xhtml). For IFC it's `application/p21`, and for SGEO, which has no media type of its own, `application/octet-stream` |
| `format` | `String` | What `data` is, as who defines the format and its name, such as `buildingsmart/ifc4` or `speckle/sgeo` |
| `data` | `Binary` | The shape itself. For IFC it's a small IFC file in which `#1` is the shape, and for a Speckle bundle the unchanged SGEO |
| `matrix` | `Array(Float64, 16)` | The 4x4 matrix from the coordinates and the length unit of `data` to the BIM CRS, column by column |

[Get the original geometry back](../guides/ifc.md#get-the-original-geometry-back) shows how to open `data`
from an IFC file, and [the Speckle guide](../guides/speckle.md#get-the-original-geometry-back) from a bundle.

## mesh

The [mesh](glossary.md#mesh), in the layout of glTF: a shape in the element's own coordinates, and a
matrix that puts it in its place. [Meshes and CRSs](../meshes.md) explains why.

| Field | Type | What it holds |
|---|---|---|
| `matrix` | `Array(Float64, 16)` | The 4x4 matrix from the element's own coordinates to the BIM CRS, column by column |
| `primitives` | `List(Struct)` | The triangles, in one primitive per material |

Each [primitive](glossary.md#primitive) has these fields:

| Field | Type | What it holds |
|---|---|---|
| `positions` | `List(Array(Float32, 3))` | The vertices in the element's own coordinates, in meters with y up |
| `normals` | `List(Array(Float32, 3))` | The direction that the surface faces at each vertex. The readers leave it null |
| `indices` | `List(UInt32)` | The triangles, as three positions in the list of vertices per triangle |
| `material` | `Struct` | The material |

And each material has these. Only `name` and `base_color` are filled by the readers:

| Field | Type | What it holds |
|---|---|---|
| `name` | `String` | The name of the material in the source |
| `base_color` | `Array(Float32, 4)` | Red, green, blue and opacity, from 0 to 1. The colors are linear, as in glTF, and not sRGB |
| `metallic` | `Float32` | How metallic it looks, from 0 to 1 |
| `roughness` | `Float32` | How rough it looks, from 0 to 1 |
| `double_sided` | `Boolean` | Whether the back of a triangle is visible too |

A mesh from [another tool](../meshes.md#meshes-from-other-tools) can have more fields, such as those for
textures.

## bbox

The [bounding box](glossary.md#bounding-box) of the mesh, along the axes of the BIM CRS. The fields are
`xmin`, `ymin`, `zmin`, `xmax`, `ymax` and `zmax`, all `Float64`. Polars can't read inside a GeoPolars
box yet, so take the plain numbers out first:

```python
pl.col("bbox").ext.storage().struct.field("zmax")
```

## footprint

The [footprint](glossary.md#footprint) of the mesh in the BIM CRS, flat at the lowest z of the mesh.
Holes and separate parts are kept. A mesh with only vertical triangles gets an empty footprint.

## geog

The footprint in [OGC:CRS84h](glossary.md#ogccrs84h), for web maps and GeoJSON. It's the only geometry
column that isn't in the BIM CRS. `to_crs` leaves it alone, and `with_footprint` drops it, because it was
made from the previous footprints.

## lightbim

The [LightBIM](glossary.md#lightbim) line or plane of the element, in the BIM CRS. It's null for a row
without a mesh, and for classes that a structural analysis leaves out, such as spaces, openings and
reinforcement. The `member` in `lightbim_kind` decides the shape:

| `member` | Elements | Shape |
|---|---|---|
| `curve` | Beams, columns, braces, piles | A line along the axis |
| `surface` | Slabs, walls, plates, roofs | A polygon in the middle of the thickness, with the holes |
| `support` | Footings, rafts | The footprint, at the bottom of the mesh |
| `mass` | Everything else | The footprint, at the height of the center of gravity |

## lightbim_kind

| Field | Type | What it holds |
|---|---|---|
| `member` | `Enum` | `curve`, `surface`, `support` or `mass` |
| `role` | `Enum` | `beam`, `column`, `brace`, `pile`, `slab`, `wall`, `plate`, `roof`, `footing`, `raft`, `stair` or `ramp` |
| `load_bearing` | `Boolean` | Whether the element carries load, or null when the source doesn't say |

## lightbim_qa

| Field | Type | What it holds |
|---|---|---|
| `rule` | `String` | What decided the `member`: your own `kind` expression (`kind`), the class (`class`) or the shape of the mesh (`shape`) |
| `source` | `String` | What the line or plane was made from: `extrusion`, `extrusion, cuts ignored` or `mesh` |
| `deviation` | `Float64` | The largest distance between the mesh and the line or plane, in the unit of the BIM CRS |
