---
title: Meshes and CRSs
description: How a mesh is stored, what to_crs does to it, and which CRSs it can go to.
---

A [mesh](reference/glossary.md#mesh) is a shape and a place, kept apart. That's why `bim.to_crs` can move a whole model without
touching a single vertex.

## A shape and a matrix

<div class="frame-diagram dark:sl-hidden">

![Three rows of the mesh column. Two columns have the same positions and a different matrix, and a beam has its own positions. The matrices put all three in their place in the BIM CRS.](../../../assets/mesh-matrix-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![Three rows of the mesh column. Two columns have the same positions and a different matrix, and a beam has its own positions. The matrices put all three in their place in the BIM CRS.](../../../assets/mesh-matrix-dark.svg)

</div>

- **`positions`** are the vertices in the element's own coordinates, close to its own origin.
- **`matrix`** puts that shape in its place in the [BIM CRS](reference/glossary.md#bim-crs).

Two equal columns have the same positions and a different matrix, so repeated shapes are easy to
find. The structural model of [Sixty5](guides/ifc.md) has 2,647 meshes, but only 1,211 different
shapes:

```python
mesh = pl.col("mesh").ext.storage().struct  # the fields of the mesh column
bimdf.select(shapes=mesh.field("primitives").drop_nulls().n_unique())
```

```text
shape: (1, 1)
┌────────┐
│ shapes │
│ ---    │
│ u32    │
╞════════╡
│ 1211   │
└────────┘
```

A primitive holds the positions, the triangles and the material. A mesh has one for every material.

The layout is [glTF](reference/glossary.md#gltf)'s, so positions are in meters with y up, and the matrix also turns them to z up
and to the unit of the CRS. Positions are 32-bit numbers, as graphics cards want them. That's
precise enough because they stay small. The large numbers, such as RD coordinates, are in the 64-bit
matrix.

## Rounding to 0.01 mm

Two copies of the same door often differ by a tiny calculation error in the source file: 0.9150000001
in one and 0.9149999998 in the other. That's why `read_ifc` and `read_speckle` round every position
to 0.01 mm. The copies become exactly equal, so `n_unique` and `group_by` find them.

A vertex moves by at most 0.005 mm along each axis. That's nothing for a building, but it can matter
for a small, precise part. Only positions are rounded, never the matrix.

The mesh type itself doesn't round: a mesh that you put in the column yourself keeps its positions.

## Meshes from other tools

In Parquet and Arrow the type of the `mesh` column is called `geomesh.mesh`, after the
[geomesh spec](https://bedrock-engineer.github.io/geomesh/). Any tool can write such a column, and
`bim.read_parquet` reads it. The telescope dish of that site was made without bimpolars and has
textures:

```python
dish = bim.read_parquet("dish.parquet")
primitives = dish.select(mesh.field("primitives").list.first()).to_series()
primitives.struct.fields
```

```text
['positions', 'normals', 'indices', 'material', 'texcoord_0']
```

`read_ifc` and `read_speckle` never fill `texcoord_0`, the place of every vertex on the image of a
texture. bimpolars doesn't use such extra fields, but it keeps them: they are still there after
`filter`, `to_crs`, `bim.concat` and `write_parquet`.

- **Images in a separate table** aren't copied. The `mesh` column only stores where that table is,
  often as a path relative to the Parquet file. If you write the `mesh` column to another folder, copy
  the table with the images too.
- **`bim.concat`** can't stack two models that each have their own table with images, because a column
  can point to only one. You get an error.
- **`bim.element_meshes_glb`** doesn't write textures yet, only the color of each material.

## What `to_crs` does

`bim.to_crs` replaces the matrices and leaves the positions alone. How many different matrices it
needs depends on the move.

<div class="frame-diagram dark:sl-hidden">

![Five elements in the BIM CRS. After an affine move all five got the same matrix A. After a non-affine move each got its own matrix, F1 to F5.](../../../assets/mesh-moves-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![Five elements in the BIM CRS. After an affine move all five got the same matrix A. After a non-affine move each got its own matrix, F1 to F5.](../../../assets/mesh-moves-dark.svg)

</div>

- **An [affine](reference/glossary.md#affine-transformation) move** only shifts, turns and scales. One matrix does that exactly, and every row gets
  the same one. From a georeferenced BIM CRS to the map grid it's placed on is such a move.
- **A non-affine move** also bends, because the earth is curved. One matrix for the whole model would
  be 5 mm off at 250 m and 78 mm at 1 km. So every element gets its own, fitted to where PROJ puts
  the corners of its box. Over a floor of 37 m that's 0.02 mm off.

You don't choose between the two: `to_crs` tests the move with PROJ first.

:::note[Very long elements]
A matrix can't bend an element. On a non-affine move, a single element of about 300 m, such as a
sheet pile wall, ends up more than 1 mm off. `to_crs` warns you when that happens.
:::

## Where a mesh can go

A mesh can go to any CRS with three axes that are all lengths.

<div class="frame-diagram dark:sl-hidden">

![From the BIM CRS, to_crs takes a mesh to RD New and NAP height, EPSG:7415, or to ECEF, EPSG:4978. with_geog takes only the footprints to longitude and latitude, OGC:CRS84h.](../../../assets/mesh-crs-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![From the BIM CRS, to_crs takes a mesh to RD New and NAP height, EPSG:7415, or to ECEF, EPSG:4978. with_geog takes only the footprints to longitude and latitude, OGC:CRS84h.](../../../assets/mesh-crs-dark.svg)

</div>

- **A [map grid](reference/glossary.md#map-grid) with heights**, such as [RD New + NAP](reference/glossary.md#rd-new-and-nap), to combine a model with maps, terrain and
  boreholes.
- **[ECEF](reference/glossary.md#earth-centered-coordinates-ecef)**, with its origin at the center of the earth, for a globe such as CesiumJS.
- **Not longitude and latitude.** Their axes are in degrees, which makes no sense for a shape in 3D:

```python
bim.to_crs(bimdf, "OGC:CRS84h")
```

```text
ValueError: to_crs cannot move a mesh to 'WGS 84
longitude-latitude-height': no viewer draws a mesh in degrees. Use
bimpolars.with_geog for maps, or a geocentric CRS such as EPSG:4978 for a 3D
globe
```

For a web map, `bim.with_geog` puts the footprints there instead.

[Georeferencing](guides/georeferencing.md) shows how to place a model on earth first.
