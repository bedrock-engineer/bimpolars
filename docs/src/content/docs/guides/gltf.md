---
title: glTF
description: Write the meshes as glTF for CesiumJS, three.js and Blender.
---

`element_meshes_glb` writes the meshes as [binary glTF 2.0](https://registry.khronos.org/glTF/)
(`.glb`), the format CesiumJS, three.js, Blender and most 3D viewers load:

```python
from pathlib import Path

structure = bdf.filter(pl.col("class").is_in(["IfcColumn", "IfcBeam"]))
Path("structure.glb").write_bytes(bimpolars.element_meshes_glb(structure))
```

- One primitive and one material per style: the faces of every mesh are grouped by the
  `(name, rgba)` of their style, so a viewer colors the model as its authoring tool did
  (translucent styles get `alphaMode` BLEND). `IfcOpeningElement` rows are left out: their
  mesh is the void they cut.
- Meters, from the model's unit (`bdf.crs.axis_info[0]`), as glTF requires. The root node
  carries the BIM CRS as `extras.crs` and, next to it, `extras.unit` (`"metre"`): the CRS
  keeps its own unit, the vertex data under the node does not.
- The vertex data keeps the model's z-up coordinates; the root node, named after the CRS,
  rotates the scene to glTF's y-up (`bimpolars.gltf.Y_UP_ROTATION`, the 3D Tiles convention:
  model `(x, y, z)` is scene `(x, z, -y)`). A child node at the center of the written
  vertices' bounding box holds the mesh, so that the float32 vertices stay precise for a model
  far from the origin. In CesiumJS, place the model with
  `Model.fromGltfAsync({url, modelMatrix, forwardAxis: Cesium.Axis.X})` (the default up axis)
  and the matrix of `linearized_site_to_ecef`.
- `normals=True` (the default) writes flat-shaded triangles: every triangle gets its own
  three vertices with the face normal, because the meshes share vertices between faces of
  different orientation. `normals=False` writes the vertices and faces as the `mesh` column
  holds them, indexed and about a quarter of the size, without normals: a glTF reader then
  computes flat normals (the specification requires it), though CesiumJS renders such a model
  unlit and three.js smooths it.
