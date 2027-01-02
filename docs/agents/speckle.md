# Speckle: read_speckle and bundles

`src/bimpolars/speckle.py` reads a Speckle version from its v3 objects as plain JSON, without
specklepy: `version_objects` (Parquet or SQLite copy) and `read_speckle` (instances expanded,
the bundle's categories, parameters and levels joined by applicationId).
`src/bimpolars/_bundle.py` (the `[speckle]` extra, specklepy) builds those objects from a bundle
on disk, or in the bucket: `bundle_model` and `bundle_objects`, which users import from
`bimpolars.speckle`. Say "built from the bundle",
not "projected" (specklepy's word for `Model.to_base()`, which in bimpolars clashes with
projected CRSs and footprints projected to XY).

## read_speckle rows

- Rows are the objects under the root's `elements` (collections traversed; definition content,
  which specklepy names `def-geo-<geometry index>` and `nested-inst-<n>`, left out), keyed by
  `applicationId` with `-instance-N` stripped, so a placement folds into its element's row and
  the same mesh (listed as a Mesh and as the DataObject that displays it) counts once.
- With a bundle, its `eav.objects` that the version has no object for (curtain walls, room
  separations, MEP systems, wires, circuits) get rows with a null `mesh`, so both readers give
  one row per element.
- `class` = the object's `category`, else the bundle's category, else `speckle_type` (null when
  the object has none).
- Levels become rows (`level-<node id>`, class `Levels`, the property `elevation` in model units).
  `parent_id` is the object the envelope's `SUBELEMENT` relation names, else the level. An
  element whose chain of parents reaches no level keeps its own level as its parent
  (`_parents`): 23 elements of the arch sample and 69 of the str sample would lose their
  level otherwise.

## read_speckle values

- The key of a value in `properties` is its dotted path (`properties.elementId`,
  `properties.Parameters.Instance Parameters.Dimensions.Volume`, and `object.family` for the object's own
  fields), the same for the object's bag and the bundle's eav `path`.
- An eav row has its value as text and, when the text reads as one, as a number (or boolean)
  too. The type is decided per path over `eav.eav` and `eav.type_eav` together: a number only
  when every value of the path has one (`elementId`), else all text (`Mark`: `"129"` next to
  `"104A"`, #35); `name` and `category` are always text. On a text path the bundle's value
  replaces the object's, because specklepy builds the objects with a number wherever the text
  reads as one. Values keep the unit the eav `unit` column states (lengths mm, areas m²,
  volumes m³), never scaled.
- Styles: the root's `renderMaterialProxies` (first proxy that targets the mesh, the element or
  the instance wins), then the envelope's `HAS_MATERIAL` for definition geometry, then the
  nearest collection above the element that a proxy targets (Rhino lists a layer's material
  under its Collection's applicationId and the objects by layer under none). Every mesh of
  an element carries the element's applicationId, so a layered wall or ceiling gets its first
  layer's material on all faces (#20 is the per-layer follow-up through the envelope's
  `DISPLAY` order).
- The envelope's kinds and relations are looked up by name in `envelope.node_kinds` and
  `envelope.rel_types`, with schema 1.5's numbers as the fallback.
- The CRS is the root's `units`, else the bundle's, else the meshes' most common, else metres;
  never the Revit geolocation.
- `native_geom` holds the bundle's SGEO, byte for byte (joost, #82): `role` `body`, `media_type`
  `application/octet-stream` (IANA has no type for SGEO), `format` `speckle/sgeo`. One shape per
  geometry an object displays (`DISPLAY`) and per geometry of the definitions its instances place
  (`DISPLAY_INSTANCE`, `DEFINES`, nested `DEFINES_INSTANCE`). `matrix` is the transform of the
  instance, with the change from the unit in the SGEO header to the model unit. It is read from
  the tables, not from the v3 objects, so it is null without a bundle.
- Not in `native_geom` yet, because no sample bundle has them: the relations `SOLID` and
  `CENTERLINE`, and geometries that are not SGEO (Rhino's 3dm, for example). All 8,534
  geometries of the four samples are SGEO meshes.

## Bundles

- A bundle's SGEO geometry is decoded by `bundle_objects`; `read_speckle` reads JSON only.
- A bundle is a folder, a mapping of tables, or its URL in the bucket (`data.bucket_key` strips
  `DATA_URL`, http or https, and refuses keys that leave the data folder; `bundle_folder`
  fetches the tables into the data folder; any other URL raises).
- `fetch_bundle` skips the `REVIT_TABLES` the bucket answers 404 for (an IFC file's bundle,
  schema 1.2, has none) or, with `download=False`, the folder lacks.
- `fetch_bundle` knows the 18 `BUNDLE_TABLES`, not the overflow geometry shards
  `<name>.geometries.<N>.parquet` specklepy writes past 1.5 GiB, so a bundle that large must
  come from a complete folder (a listing comes with the generic-bucket decision on #21).

## bundle_objects

`bundle_objects` is specklepy's `Model.to_base()` on the `Model` that `bundle_model` builds from
the folder (`_FolderModel`, whose `close()`, and so `with`, keeps the folder; specklepy's own
deletes it), with two fixes on the Base tree before serialization:

- The own geometry of an element that has placements (`base_projection._geometry_object`,
  private like `_materials`, hence `specklepy[bundle]>=2026.9.1,<2026.10`: check a new
  specklepy minor against `tests/test_bundle.py` before widening it) is inserted
  before its first placement, which is renamed `<applicationId>-instance-0` (before the first
  `-instance-N` if there is no plain one, at the root if there is none; never dropped).
- The material proxies get `def-geo-<k>` targets for the definition geometry the envelope's
  `HAS_MATERIAL` styles (a geometry in a `DEFINES` relation without a `DISPLAY` owner), the
  proxies as `_materials` builds them, in the envelope's node order.

The serialization is specklepy's deprecated JSON pipeline (`BaseObjectSerializer` into a
`MemoryTransport`; only its own DeprecationWarning is silenced, by message), root first. On the
three RVT bundles every non-root object has the bucket's id (content hash) and the
`read_speckle` frames are equal (`tests/test_bundle.py`); the root differs in the proxies' ids
only, because the notebook wrote them as its own JSON.
