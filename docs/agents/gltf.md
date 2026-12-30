# glTF

`src/bimpolars/gltf.py` writes the meshes as binary glTF: `element_meshes_glb` (one primitive
per material) and `triangles_glb` (any triangles). It is hand-written glb 2.0, with no glTF library
in the core.

- Vertices in metres (scaled by the CRS unit) and z up in the accessors, from `mesh_arrays`
  (every row's positions through its matrix, so the file is one merged mesh, not the
  column's nodes).
- A root node with `Y_UP_ROTATION` (named after the CRS; `extras.crs` is the BIM CRS in its
  own unit and `extras.unit` says the data is in metres) makes the scene y-up as the spec
  wants.
- A child node translated to the centre of the written vertices' bounding box (not the `bbox`
  column: openings and meshless rows are left out) holds the mesh, so that float32 stays
  precise far from the origin.
- One primitive and material per `(name, base_color)`, sorted by name with the unstyled last;
  `IfcOpeningElement` rows left out. `base_color` is linear (the readers convert the sources'
  sRGB) and float32 in the column, so it is written as the shortest decimal that gives the same
  float32 (0.2, not 0.200000003). A null `base_color` is white, glTF's default. Textures and the
  other optional fields of a geomesh are not written.
- `normals=True` (default) writes non-indexed triangles with flat normals (3 vertices per face:
  ifcopenshell welds vertices by position, so averaged vertex normals would shade a box
  smooth); `normals=False` writes the vertices and faces of `mesh_arrays`, indexed, without
  normals.
- The tests read the glb back with trimesh (dev dependency) and with a small reader of the
  chunks and accessors.
