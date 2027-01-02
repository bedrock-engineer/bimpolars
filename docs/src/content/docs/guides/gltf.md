---
title: glTF
description: Write the meshes as glTF for CesiumJS, three.js and Blender.
---

`element_meshes_glb` writes the meshes as [binary glTF 2.0](https://registry.khronos.org/glTF/)
(`.glb`), the format CesiumJS, three.js, Blender and most 3D viewers load:

```python
from pathlib import Path

structure = bimdf.filter(pl.col("class").is_in(["IfcColumn", "IfcBeam"]))
Path("structure.glb").write_bytes(bim.element_meshes_glb(structure))
```

- One [primitive](../reference/glossary.md#primitive) per material: the triangles of all elements are grouped by the name and
  `base_color` of their material, so a viewer colors the model as its authoring tool did
  (translucent materials get `alphaMode` BLEND). The file is one merged mesh, not a node per
  element. `IfcOpeningElement` rows are left out: their
  mesh is the void they cut. A material without a `base_color` becomes white, and textures aren't
  written.
- Meters, from the model's unit (`bim.bim_crs(bimdf).axis_info[0]`), as glTF requires. The root node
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
  different orientation. `normals=False` writes the vertices once, indexed and about a quarter of the size, without normals: a glTF reader then
  computes flat normals (the specification requires it), though CesiumJS renders such a model
  unlit and three.js smooths it.
