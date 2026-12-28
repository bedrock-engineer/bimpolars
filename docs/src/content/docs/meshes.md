---
title: Meshes and CRSs
description: How a mesh is stored, what to_crs does to it, and which CRSs it can go to.
---

A mesh is a shape and a place, kept apart. That's why `bim.to_crs` can move a whole model without
touching a single vertex.

## A shape and a matrix

<div class="frame-diagram dark:sl-hidden">

![Three rows of the mesh column. Two columns have the same positions and a different matrix, and a beam has its own positions. The matrices put all three in their place in the BIM CRS.](../../../assets/mesh-matrix-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![Three rows of the mesh column. Two columns have the same positions and a different matrix, and a beam has its own positions. The matrices put all three in their place in the BIM CRS.](../../../assets/mesh-matrix-dark.svg)

</div>

- **`positions`** are the vertices in the element's own coordinates, close to its own origin.
- **`matrix`** puts that shape in its place in the BIM CRS.

Two equal columns have the same positions and a different matrix. So you can find repeated shapes
with a `group_by`: the structural model of Sixty5 has 2,647 meshes, but only 1,211 different shapes.

The layout is glTF's, so positions are in meters with y up, and the matrix also turns them to z up
and to the unit of the CRS. Positions are 32-bit numbers, as graphics cards want them. That's
precise enough because they stay small. The large numbers, such as RD coordinates, are in the 64-bit
matrix.

## What `to_crs` does

`bim.to_crs` replaces the matrices and leaves the positions alone. How many different matrices it
needs depends on the move.

<div class="frame-diagram dark:sl-hidden">

![Five elements in the BIM CRS. After an affine move all five got the same matrix A. After a non-affine move each got its own matrix, F1 to F5.](../../../assets/mesh-moves-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![Five elements in the BIM CRS. After an affine move all five got the same matrix A. After a non-affine move each got its own matrix, F1 to F5.](../../../assets/mesh-moves-dark.svg)

</div>

- **An affine move** only shifts, turns and scales. One matrix does that exactly, and every row gets
  the same one. From a georeferenced BIM CRS to the map grid it's placed on is such a move.
- **A non-affine move** also bends, because the earth is curved. One matrix for the whole model would
  be 5 mm off at 250 m and 78 mm at 1 km. So every element gets its own, fitted to where PROJ puts
  the corners of its box. Over a floor of 37 m that's 0.02 mm off.

You don't choose between the two: `to_crs` tests the move with PROJ first.

:::note[Very long elements]
A matrix can't bend an element. Over a single element of about 250 m, such as a tunnel segment, the
error passes 1 mm, and `to_crs` warns you.
:::

## Where a mesh can go

A mesh can go to any CRS with three axes that are all lengths.

<div class="frame-diagram dark:sl-hidden">

![From the BIM CRS, to_crs takes a mesh to RD New and NAP height, EPSG:7415, or to ECEF, EPSG:4978. with_geog takes only the footprints to longitude and latitude, OGC:CRS84h.](../../../assets/mesh-crs-light.svg)

</div>
<div class="frame-diagram light:sl-hidden">

![From the BIM CRS, to_crs takes a mesh to RD New and NAP height, EPSG:7415, or to ECEF, EPSG:4978. with_geog takes only the footprints to longitude and latitude, OGC:CRS84h.](../../../assets/mesh-crs-dark.svg)

</div>

- **A map grid with heights**, such as RD New + NAP, to combine a model with maps, terrain and
  boreholes.
- **ECEF**, with its origin at the center of the earth, for a globe such as CesiumJS.
- **Not longitude and latitude.** Their axes are in degrees, which makes no sense for a shape in 3D.
  For a web map, `bim.with_geog` puts the footprints there:

```python
rd = bim.to_crs(bimdf, "EPSG:7415")
ecef = bim.to_crs(bimdf, "EPSG:4978")
# adds the column geog: each footprint in OGC:CRS84h
bimdf = bim.with_geog(bim.simple_features(bimdf))
```

[Georeferencing](guides/georeferencing.md) shows how to place a model on earth first.
