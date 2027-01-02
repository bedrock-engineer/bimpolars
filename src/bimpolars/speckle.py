"""Reads a Speckle version into a DataFrame, from its v3 objects or its bundle.

A Speckle version is a graph of JSON objects: a root ``Collection`` whose ``__closure`` lists
every object underneath it, DataObjects with a ``displayValue`` of Meshes, long
arrays detached into DataChunks, and instances: an ``InstanceProxy`` places the geometry
of an ``InstanceDefinitionProxy`` (listed on the root) with a 4x4 transform. Those objects
come from a Speckle server, or from a bundle (the Parquet tables a Revit or IFC file is
converted to) built into v3 objects with specklepy. ``version_objects`` reads one
version's objects from a local copy; ``read_speckle`` turns them into a
DataFrame, expanding the instances, and reads the Revit categories,
parameters and levels from the version's bundle when one is given.

``bundle_objects`` builds a version's objects from its bundle, and ``bundle_model`` opens the
bundle as a specklepy ``Model``. Only these two need specklepy, the extra
``bimpolars[speckle]``: ``bimpolars._bundle`` is imported when one of them is first looked up,
so the rest of the module works without it.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from bimpolars.crs import LinearUnit, engineering_crs
from bimpolars.data import fetch_bundle
from bimpolars.frame import NATIVE_GEOM_DTYPE, model_frame
from bimpolars.mesh import UNSTYLED, SourceMesh, Style, mesh_frame, styled_mesh
from bimpolars.properties import ELEVATION_KEY, NAME_KEY, properties_series

if TYPE_CHECKING:
    from bimpolars._bundle import bundle_model, bundle_objects

type SpeckleObject = dict[str, Any]
"""One v3 object as parsed JSON."""

type Bundle = str | os.PathLike[str] | Mapping[str, pl.DataFrame]
"""A Speckle bundle: the folder holding its ``<name>.<table>.parquet`` files, the URL of its
key prefix in the bimpolars bucket (``bundle_folder``), or the tables themselves by name
(``"eav.eav"``, ``"envelope.nodes"``, ...)."""

SPECKLE_UNITS: dict[str, LinearUnit] = {
    "mm": LinearUnit("millimetre", 0.001),
    "cm": LinearUnit("centimetre", 0.01),
    "m": LinearUnit("metre", 1.0),
    "km": LinearUnit("kilometre", 1000.0),
    "in": LinearUnit("inch", 0.0254),
    "ft": LinearUnit("foot", 0.3048),
    "yd": LinearUnit("yard", 0.9144),
    "mi": LinearUnit("mile", 1609.344),
}
"""The length units Speckle objects name in their ``units`` field."""

LEVEL_CLASS = "Levels"
"""The ``class`` of the rows ``read_speckle`` adds for a bundle's levels."""

LEVEL_ID_PREFIX = "level-"
"""Level rows have the ``id`` ``level-<node id>``, the node id from the bundle's envelope."""

OBJECT_SET = "object"
"""The property set that holds an object's own fields, such as a Revit object's ``family``
and ``type``: the fields that sit next to ``properties`` rather than inside it."""

_INSTANCE_SUFFIX = re.compile(r"^(?P<base>.+)-instance-\d+$")
"""A placement of an element with several: the element's applicationId plus ``-instance-N``."""

_DEFINITION_GEOMETRY = re.compile(r"^def-geo-(?P<index>\d+)$")
"""The applicationId specklepy gives a definition's mesh: the bundle's geometry index."""

_INSTANCE_TYPE = "InstanceProxy"
_COLLECTION_TYPE = "Collection"
_CHUNK_TYPE = "DataChunk"

_SKIP_EVERYWHERE = frozenset({"id", "speckle_type", "applicationId", "totalChildrenCount"})
_SKIP_ON_OBJECT = frozenset({"__closure", "displayValue", "elements", "units", "name", "category"})
_GEOMETRY_DATA = frozenset({"vertices", "faces", "colors", "textureCoordinates", "vertexNormals"})
_CONSUMED_PATHS = frozenset({"name", "category", "units", "speckle_type"})
_TEXT_PATHS = frozenset({"name", "category"})
"""Eav paths read as text whatever their values look like: the name is
a text and the category fills the ``class`` column."""
_VALUE_COLUMNS = ("value_string", "value_double", "value_boolean")

_LEVEL_KIND = 5
"""The envelope's node kind of a level, when ``envelope.node_kinds`` is not there to say (LEVEL)."""
_MATERIAL_KIND = 3
"""The envelope's node kind of a material (MATERIAL)."""
_ON_LEVEL = 7
"""The envelope's relation from an object to its level, when ``envelope.rel_types`` is not there
to say (ON_LEVEL)."""
_SUBELEMENT = 3
"""The envelope's relation from an object to an object that is part of it (SUBELEMENT)."""
_HAS_MATERIAL = 5
"""The envelope's relation from a geometry to its material (HAS_MATERIAL)."""
_INSTANCE_KIND = 2
"""The envelope's node kind of a placement of a definition (INSTANCE)."""
_DISPLAY = 1
"""The envelope's relation from an object to a geometry of its own (DISPLAY)."""
_DEFINES = 4
"""The envelope's relation from a definition to a geometry in it (DEFINES)."""
_DISPLAY_INSTANCE = 8
"""The envelope's relation from an object to an instance that places it (DISPLAY_INSTANCE)."""
_DEFINES_INSTANCE = 9
"""The envelope's relation from a definition to an instance nested in it (DEFINES_INSTANCE)."""

SGEO_MEDIA_TYPE = "application/octet-stream"
"""The ``media_type`` of the SGEO in ``native_geom``, for which IANA has no type of its own."""
SGEO_FORMAT = "speckle/sgeo"
"""The ``format`` of the SGEO in ``native_geom``."""
_SGEO_MAGIC = b"SGEO"
_SGEO_UNITS = (None, "mm", "cm", "m", "km", "in", "ft", "yd", "mi")
"""The unit that an SGEO blob names with the 16-bit number at byte 8 of its header."""
_SQLITE_CHUNK = 500
"""Objects fetched per SQLite query, under the 999 variables an older SQLite allows."""

_PLACEMENT_SOURCES = {
    "projectBasePoint": "Revit project base point",
    "surveyPoint": "Revit survey point",
    "internalOrigin": "Revit internal origin",
}


def version_objects(
    source: str | os.PathLike[str] | pl.DataFrame | sqlite3.Connection, version: str
) -> list[SpeckleObject]:
    """Reads the v3 objects of one Speckle version from a local copy, root first.

    Two local layouts are read:

    - A Parquet file (or a DataFrame) with one row per object and the columns
      ``version_id``, ``object_id``, ``is_root`` and ``content`` (the object's JSON text), as
      ``rvt-advanced-sample/speckle-v3-objects.parquet`` has them. Other columns, such as
      ``model_id`` and ``model_name``, are ignored; a file is scanned, so only the row groups
      that hold the version are read.
    - A SQLite database (``.db``, ``.sqlite`` or ``.sqlite3``, or an open connection) with the
      tables ``versions(version_id, v3_root_id, ...)`` and ``objects(hash, content)``: the
      ``v3_objects.db`` a Speckle download writes. The root's ``__closure`` names the
      version's other objects.

    Args:
        source (str | os.PathLike[str] | pl.DataFrame | sqlite3.Connection): The Parquet or SQLite
            file, the DataFrame, or the SQLite connection.
        version (str): The Speckle version id.

    Returns:
        list[SpeckleObject]: The parsed objects, the root first and its closure after it.

    Raises:
        ValueError: If the version is not in the source, or has no root.
        ValueError: If the version lacks objects of its closure.
    """
    if isinstance(source, pl.DataFrame):
        return _objects_from_frame(source, version)
    if isinstance(source, sqlite3.Connection):
        return _objects_from_sqlite(source, version)
    path = Path(source)
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            return _objects_from_sqlite(connection, version)
        finally:
            connection.close()
    return _objects_from_frame(pl.scan_parquet(path), version)


def _objects_from_frame(frame: pl.DataFrame | pl.LazyFrame, version: str) -> list[SpeckleObject]:
    rows = (
        frame.lazy()
        .filter(pl.col("version_id") == version)
        .sort("is_root", descending=True, maintain_order=True)
        .collect()
    )
    if rows.is_empty():
        raise ValueError(f"version {version!r} is not in the objects table")
    if not rows["is_root"][0] or rows["is_root"].sum() != 1:
        raise ValueError(f"version {version!r} must have exactly one root object")
    return [json.loads(content) for content in rows["content"]]


def _objects_from_sqlite(connection: sqlite3.Connection, version: str) -> list[SpeckleObject]:
    found = connection.execute(
        "SELECT v3_root_id FROM versions WHERE version_id = ?", (version,)
    ).fetchone()
    if found is None:
        raise ValueError(f"version {version!r} is not in the versions table")
    (root_id,) = found
    root_row = connection.execute(
        "SELECT content FROM objects WHERE hash = ?", (root_id,)
    ).fetchone()
    if root_row is None:
        raise ValueError(f"the root object {root_id!r} of version {version!r} is missing")
    root: SpeckleObject = json.loads(root_row[0])
    closure = list(root.get("__closure", {}))
    contents: dict[str, str] = {}
    for start in range(0, len(closure), _SQLITE_CHUNK):
        ids = closure[start : start + _SQLITE_CHUNK]
        marks = ",".join("?" * len(ids))
        contents.update(
            connection.execute(
                f"SELECT hash, content FROM objects WHERE hash IN ({marks})", ids
            ).fetchall()
        )
    missing = [object_id for object_id in closure if object_id not in contents]
    if missing:
        raise ValueError(
            f"{len(missing)} objects of version {version!r} are missing, such as {missing[0]!r}"
        )
    return [root, *(json.loads(contents[object_id]) for object_id in closure)]


def read_speckle(
    objects: Sequence[Mapping[str, Any]],
    bundle: Bundle | None = None,
    *,
    name: str | None = None,
) -> pl.DataFrame:
    """Reads the v3 objects of a Speckle version into a DataFrame, one row per element.

    The elements are the objects under the root's ``elements`` (through nested collections),
    except the collections themselves and the objects that belong to an instance definition:
    an ``InstanceProxy`` is expanded in place, its definition's meshes (nested instances
    included) transformed by its 4x4 ``transform`` and scaled from their own ``units`` to the
    model's. A placement named ``<applicationId>-instance-N`` folds into the row of the
    element ``<applicationId>``, as does any other object with that applicationId, so an
    element placed several times, or placed and carrying geometry of its own, is one row with
    one merged mesh. With a bundle, the elements the bundle knows but the version has no
    object for (Revit elements specklepy builds no object for: curtain walls, room separations, MEP
    systems, wires and circuits) get rows too, with the bundle's category, name, properties
    and level and a null ``mesh``, so that the frame has one row per element of the model, as
    ``bimpolars.read_ifc`` has.

    The columns:

    - ``id``: the object's ``applicationId`` (the Revit UniqueId, for a Revit model), or its
      Speckle ``id`` when it has none.
    - ``parent_id``: with a bundle, the ``id`` of the row the element is directly part of: the
      element that the bundle names as its parent (the curtain wall of a mullion), else its level
      (``level-<node id>``). An element whose parent is on no level while it is on one itself
      points to that level. The levels get rows of their own (class ``Levels``) with their
      ``elevation`` among the properties.
    - ``class``: the object's ``category``, else the Revit category the bundle has for the
      applicationId, else the object's ``speckle_type``. Categorical.
    - ``properties``: a ``polars.Map`` of the values by their dotted path in the property tree
      (``bimpolars.properties.properties_series``), the bundle's eav ``path`` column:
      ``properties.elementId`` is directly in the object's property bag,
      ``properties.Parameters.Instance Parameters.Dimensions.Volume`` in a group of it, and
      ``object.family`` is one of the object's own fields. ``name`` is the
      object's ``name``, else the bundle's. With a
      bundle, the eav values (type parameters included, instance values winning) fill the
      rows the objects leave bare, such as the instances. The bundle types a value per path:
      a number (or a boolean) when every value of the path has one, as ``elementId`` does,
      else text, which also replaces an object's number (specklepy's ``Model.to_base()``
      builds the objects with a number for every value that reads as one), so that a Mark
      ``"129"`` stays text next to ``"104A"``. ``name`` and ``category`` are text in any
      case. A value keeps the unit Revit states for its parameter (the eav ``unit`` column:
      lengths in millimeters, areas in square meters, volumes in cubic meters); it is not
      scaled to the model unit.
    - ``native_geom``: ``bimpolars.NATIVE_GEOM_DTYPE``, the geometry of the element as the bundle
      has it: one shape per SGEO geometry, those of its instances included. ``role`` is
      ``body``, ``data`` the SGEO, byte for byte, and ``matrix`` the transform of the instance
      with the change from the unit of the SGEO to the model unit. Null without a bundle, and
      for an element that the bundle has no SGEO for.
    - ``mesh``: ``bimpolars.MESH_DTYPE`` in model units, faces sorted by style; ``bbox``
      its bounds. Quads and n-gons are fan-triangulated. Positions are rounded to 0.01 mm, so
      that shapes the model repeats are exactly equal. A style is the ``RenderMaterial`` of
      the root's ``renderMaterialProxies`` that targets the mesh's applicationId, the
      element's, or the instance's, with its ``diffuse`` ARGB and ``opacity``. The first proxy
      that does wins when several do, which paints a layered wall, floor or ceiling (one proxy
      per layer, all targeting the element) in its first layer's material. A definition's mesh
      without one (specklepy's plain ``Model.to_base()`` gives none, unlike
      ``bundle_objects``) gets, with a bundle, the material the envelope
      attaches to the bundle geometry it came from (``def-geo-<geometry index>``). A mesh
      without either takes the material of the nearest collection above its element that a
      proxy targets: Rhino lists a layer's material under the layer's applicationId and
      leaves out the objects whose material is by layer. A mesh without any is unstyled.
      A ``displayValue`` reference to an object the version does not include is skipped, so
      a row whose geometry is only such references, or only an instance of an empty
      definition, has no mesh.

    The CRS is a plain engineering CRS in the root's ``units``, else the bundle's, else the
    unit most of the meshes name, else meters: the model's own coordinates. A Revit model's
    geolocation is never used.

    Args:
        objects (Sequence[Mapping[str, Any]]): The version's objects, root first, as
            ``version_objects`` or ``bundle_objects`` gives them.
        bundle (Bundle | None): The version's Speckle bundle: a folder of ``<name>.<table>.parquet``
            files, the URL of its key prefix in the bimpolars bucket (``bundle_folder``), or the
            tables by name. Optional; without it the rows get what the objects carry.
        name (str | None): The model's name, for the CRS; the bundle's file name or the root's by
            default.

    Returns:
        pl.DataFrame: The model, a BIM DataFrame.

    Raises:
        ValueError: If the objects have no root, or name a unit this module does not know.
        ValueError: If the objects nest instance definitions in a cycle.
        ValueError: If the objects lack a DataChunk an object refers to.
        ValueError: If a face list or an instance transform has the wrong length.
        ValueError: If the bundle folder is missing, or its URL is outside the bucket.
        ValueError: If the bundle lacks ``eav.objects``, ``eav.paths`` or ``eav.eav``.
        ValueError: If the bundle holds two tables of one name.
        ValueError: If the bundle nests an instance definition in itself.
        ValueError: If an SGEO geometry of the bundle names a unit this module does not know.
        urllib.error.URLError: If downloading a table of a bundle named by its URL fails.
    """
    if not objects:
        raise ValueError("no objects: the root object must come first")
    root = objects[0]
    if "elements" not in root and "__closure" not in root:
        raise ValueError("the first object is not a root: it has no elements and no __closure")
    tables = _BundleTables(bundle) if bundle is not None else None
    info = _BundleInfo(tables) if tables is not None else None
    unit = _model_unit(root, objects, info)
    reader = _Reader(objects, unit, info)

    rows: dict[str, _Row] = {}
    for obj, layer_style in reader.elements(root):
        key = _row_key(obj)
        row = rows.setdefault(key, _Row(key))
        reader.add(row, obj, layer_style)
    model_name = name or _model_name(root, info)
    datum = "Speckle model origin"
    if info is not None and info.placement_source:
        datum = _PLACEMENT_SOURCES.get(info.placement_source, info.placement_source)
    crs = engineering_crs(f"{model_name} model coordinates", unit=unit, datum=datum)
    return model_frame(_frame(list(rows.values()), info, unit), crs)


class _Row:
    """One element as it is gathered from its objects: fields and mesh parts."""

    __slots__ = ("fields", "key", "klass", "mesh_ids", "name", "parts", "speckle_type")

    def __init__(self, key: str) -> None:
        self.key = key
        self.name: str | None = None
        self.klass: str | None = None
        self.speckle_type: str | None = None
        self.fields: dict[str, dict[str, Any]] = {}
        self.parts: list[_Part] = []
        self.mesh_ids: set[str] = set()


type _Part = tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
    Style | None,
    np.ndarray[Any, np.dtype[np.float64]] | None,
]
"""A piece of a row's mesh: ``(n, 3)`` vertices in model units, ``(m, 3)`` faces, its style
(None when the mesh has none of its own) and the 4x4 matrix that places the vertices in the
model, None when they are in model coordinates already. An instance's parts keep their
definition's coordinates and get the instance's transform as their matrix, so that every
instance of one definition has the same vertices."""


class _Reader:
    """Resolves the object graph: references, chunks, meshes, definitions and materials."""

    def __init__(
        self, objects: Sequence[Mapping[str, Any]], unit: LinearUnit, info: _BundleInfo | None
    ) -> None:
        root = objects[0]
        self.unit = unit
        self.geometry_styles = info.geometry_styles if info is not None else {}
        self.by_id: dict[str, Mapping[str, Any]] = {}
        self.by_app: dict[str, list[Mapping[str, Any]]] = {}
        for obj in objects:
            object_id = obj.get("id")
            if isinstance(object_id, str):
                self.by_id.setdefault(object_id, obj)
            app_id = obj.get("applicationId")
            if isinstance(app_id, str):
                self.by_app.setdefault(app_id, []).append(obj)
        self.definitions: dict[str, Mapping[str, Any]] = {
            str(definition["applicationId"]): definition
            for definition in root.get("instanceDefinitionProxies") or []
            if definition.get("applicationId")
        }
        self.definition_content: set[str] = {
            str(member)
            for definition in self.definitions.values()
            for member in definition.get("objects") or []
        }
        self.materials: dict[str, Style] = {}
        for proxy in root.get("renderMaterialProxies") or []:
            style = _material_style(proxy.get("value") or {})
            for target in proxy.get("objects") or []:
                self.materials.setdefault(str(target), style)
        self._definition_parts: dict[str, list[_Part]] = {}
        self._mesh_parts: dict[str, _Part | None] = {}

    def elements(self, root: Mapping[str, Any]) -> Iterator[tuple[Mapping[str, Any], Style | None]]:
        """The element objects under the root, depth first through the collections.

        Each comes with the material of the nearest collection above it that has one: Rhino
        lists a layer's material under the layer's applicationId, which its Collection
        carries, and an object whose material is by layer under no id at all.
        """
        seen: set[int] = set()

        def walk(
            obj: Mapping[str, Any], layer_style: Style | None
        ) -> Iterator[tuple[Mapping[str, Any], Style | None]]:
            if id(obj) in seen:
                return
            seen.add(id(obj))
            app_id = obj.get("applicationId")
            if _is_type(obj, _COLLECTION_TYPE):
                own = self.materials.get(app_id) if isinstance(app_id, str) else None
                layer_style = own if own is not None else layer_style
            elif not (isinstance(app_id, str) and app_id in self.definition_content):
                yield obj, layer_style
            for child in self.referenced(obj.get("elements")):
                if not _is_type(child, _CHUNK_TYPE):
                    yield from walk(child, layer_style)

        root_id = root.get("applicationId")
        root_style = self.materials.get(root_id) if isinstance(root_id, str) else None
        for child in self.referenced(root.get("elements")):
            yield from walk(child, root_style)

    def referenced(self, items: Any) -> Iterator[Mapping[str, Any]]:
        """The objects behind a list of references (or inline objects)."""
        for item in items or []:
            if not isinstance(item, Mapping):
                continue
            if item.get("speckle_type") == "reference":
                target = self.by_id.get(str(item.get("referencedId")))
                if target is not None:
                    yield target
            else:
                yield item

    def values(self, items: Any) -> list[Any]:
        """A flat list, with the detached DataChunks inlined."""
        if not isinstance(items, list):
            return []
        if not any(isinstance(item, Mapping) for item in items):
            return items
        out: list[Any] = []
        for item in items:
            if isinstance(item, Mapping):
                chunk = next(self.referenced([item]), None)
                if chunk is None:
                    raise ValueError(
                        f"object {item.get('referencedId')!r} is missing: a DataChunk the "
                        "version's objects do not include"
                    )
                out.extend(chunk.get("data") or [])
            else:
                out.append(item)
        return out

    def add(self, row: _Row, obj: Mapping[str, Any], layer_style: Style | None = None) -> None:
        """Adds an element object's fields and geometry to its row.

        ``layer_style`` styles the meshes that neither they nor the object have a material for.
        """
        app_id = obj.get("applicationId")
        speckle_type = obj.get("speckle_type")
        if not isinstance(speckle_type, str):
            speckle_type = None  # a missing type stays missing, so that the class can be null
        if _is_type(obj, _INSTANCE_TYPE):
            row.speckle_type = row.speckle_type or speckle_type
            row.parts.extend(self.instance_parts(obj, set(), layer_style))
            return
        if row.name is None and isinstance(obj.get("name"), str):
            row.name = obj["name"]
        if row.klass is None and isinstance(obj.get("category"), str):
            row.klass = obj["category"]
        if speckle_type is not None and (row.speckle_type is None or _is_type(row, _INSTANCE_TYPE)):
            row.speckle_type = speckle_type  # an element's own type over its placements'
        for pset, values in _flatten(obj).items():
            target = row.fields.setdefault(pset, {})
            for key, value in values.items():
                target.setdefault(key, value)
        fallback = self.materials.get(str(app_id)) if app_id else None
        if fallback is None:
            fallback = layer_style
        for mesh_id, part in self.object_parts(obj):
            # A mesh and the DataObject that displays it can share an applicationId and both
            # be listed: the mesh counts once
            if mesh_id not in row.mesh_ids:
                row.mesh_ids.add(mesh_id)
                row.parts.append(
                    part if part[2] is not None else (part[0], part[1], fallback, part[3])
                )

    def object_parts(self, obj: Mapping[str, Any]) -> list[tuple[str, _Part]]:
        """The meshes of an object, by id: itself when it is a mesh, else its displayValue."""
        meshes = [obj] if "vertices" in obj and "faces" in obj else []
        meshes += [
            shown
            for shown in self.referenced(obj.get("displayValue"))
            if "vertices" in shown and "faces" in shown
        ]
        parts = []
        for mesh in meshes:
            part = self.mesh_part(mesh)
            if part is not None:
                parts.append((str(mesh.get("id")), part))
        return parts

    def mesh_part(self, mesh: Mapping[str, Any]) -> _Part | None:
        """One mesh as vertices in model units, triangles and its own style, memoised."""
        key = str(mesh.get("id"))
        if key not in self._mesh_parts:
            self._mesh_parts[key] = self._decode(mesh)
        return self._mesh_parts[key]

    def _decode(self, mesh: Mapping[str, Any]) -> _Part | None:
        vertices = np.asarray(self.values(mesh.get("vertices")), dtype=np.float64).reshape(-1, 3)
        faces = _triangles(self.values(mesh.get("faces")))
        if len(vertices) == 0 or len(faces) == 0:
            return None
        scale = self.scale(mesh.get("units"))
        if scale != 1.0:
            vertices = vertices * scale
        app_id = mesh.get("applicationId")
        style = self.materials.get(str(app_id)) if app_id else None
        if style is None and isinstance(app_id, str):
            # A definition's mesh is named after the bundle geometry it was built from
            match = _DEFINITION_GEOMETRY.match(app_id)
            if match:
                style = self.geometry_styles.get(int(match.group("index")))
        return (vertices, faces, style, None)

    def scale(self, units: Any) -> float:
        """The factor from an object's ``units`` to the model unit."""
        if not units or units == "none":
            return 1.0
        return _unit(str(units)).conversion_factor / self.unit.conversion_factor

    def definition_parts(self, definition_id: str, active: set[str]) -> list[_Part]:
        """A definition's parts in its own coordinates, nested instances expanded."""
        if definition_id in self._definition_parts:
            return self._definition_parts[definition_id]
        if definition_id in active:
            raise ValueError(f"instance definition {definition_id!r} contains itself")
        definition = self.definitions.get(definition_id)
        parts: list[_Part] = []
        seen: set[str] = set()
        if definition is not None:
            active.add(definition_id)
            for member in definition.get("objects") or []:
                for obj in self.by_app.get(str(member), []):
                    if _is_type(obj, _INSTANCE_TYPE):
                        parts.extend(self.instance_parts(obj, active))
                        continue
                    for mesh_id, part in self.object_parts(obj):
                        # specklepy lists a definition's mesh both as the mesh and as the
                        # DataObject that displays it, under one applicationId
                        if mesh_id not in seen:
                            seen.add(mesh_id)
                            parts.append(part)
            active.discard(definition_id)
        self._definition_parts[definition_id] = parts
        return parts

    def instance_parts(
        self, instance: Mapping[str, Any], active: set[str], layer_style: Style | None = None
    ) -> list[_Part]:
        """An instance's parts: its definition's, moved, its or its layer's material filling in."""
        definition_id = instance.get("definitionId")
        if not isinstance(definition_id, str):
            return []
        matrix = _transform(instance.get("transform"), self.scale(instance.get("units")))
        app_id = instance.get("applicationId")
        fallback = None
        if isinstance(app_id, str):
            fallback = self.materials.get(app_id) or self.materials.get(_row_key(instance))
        if fallback is None:
            fallback = layer_style
        parts: list[_Part] = []
        for vertices, faces, style, placement in self.definition_parts(definition_id, active):
            placed = matrix if placement is None else matrix @ placement
            parts.append((vertices, faces, style if style is not None else fallback, placed))
        return parts


def bundle_folder(bundle: str | os.PathLike[str]) -> Path:
    """Gives the local folder of a Speckle bundle named by its folder or by its bucket URL.

    Args:
        bundle (str | os.PathLike[str]): The folder holding the bundle's ``<name>.<table>.parquet``
            files, or the URL of the bundle's key prefix in the bimpolars bucket,
            ``<DATA_URL><prefix>`` (the prefix as ``bimpolars.data.fetch_bundle`` takes it): the
            tables are then fetched into the data folder, downloaded if they are not there yet.

    Returns:
        Path: The folder.

    Raises:
        ValueError: If the folder does not exist, or the URL is not in the bucket.
        urllib.error.URLError: If downloading a table of a bundle named by its URL fails.
    """
    if isinstance(bundle, str) and "://" in bundle:
        return fetch_bundle(bundle)
    folder = Path(bundle)
    if not folder.is_dir():
        raise ValueError(f"the bundle folder {folder} does not exist")
    return folder


class _BundleTables:
    """Reads the tables of a bundle from its folder or from a mapping, by table name."""

    def __init__(self, bundle: Bundle) -> None:
        self._tables: Mapping[str, pl.DataFrame] | None = None
        self._folder: Path | None = None
        if isinstance(bundle, Mapping):
            self._tables = bundle
        else:
            self._folder = bundle_folder(bundle)

    def get(self, table: str) -> pl.DataFrame | None:
        """One table, or None when the bundle does not have it."""
        if self._tables is not None:
            return self._tables.get(table)
        assert self._folder is not None
        paths = sorted(self._folder.glob(f"*.{table}.parquet"))
        if not paths:
            return None
        if len(paths) > 1:
            raise ValueError(f"{self._folder} holds more than one {table} table: {paths}")
        return pl.read_parquet(paths[0])

    def geometries(self) -> dict[int, bytes]:
        """The SGEO of the bundle by geometry index, from every shard of the table."""
        if self._folder is None:
            table = self.get("geometries")
            shards = [] if table is None else [table]
        else:
            paths = sorted(self._folder.glob("*.geometries.parquet"))
            paths += sorted(self._folder.glob("*.geometries.[0-9]*.parquet"))
            shards = [pl.read_parquet(path, columns=["geometryIndex", "content"]) for path in paths]
        return {
            index: content
            for shard in shards
            for index, content in shard.select("geometryIndex", "content").iter_rows()
            if content is not None and content[:4] == _SGEO_MAGIC
        }

    def require(self, table: str) -> pl.DataFrame:
        """One table that the bundle must have."""
        frame = self.get(table)
        if frame is None:
            raise ValueError(f"the bundle has no {table} table")
        return frame


class _BundleInfo:
    """What ``read_speckle`` takes from a bundle, keyed by applicationId."""

    def __init__(self, tables: _BundleTables) -> None:
        self._tables = tables
        objects = tables.require("eav.objects")
        app_ids: dict[int, str] = dict(objects.select("object_index", "application_id").iter_rows())
        self._index_to_app_id = app_ids
        self.app_ids: list[str] = list(dict.fromkeys(app_ids.values()))
        paths: dict[int, str] = dict(
            tables.require("eav.paths").select("path_index", "path").iter_rows()
        )
        self.names: dict[str, str] = {}
        self.categories: dict[str, str] = {}
        self.fields: dict[str, dict[str, dict[str, Any]]] = {}
        eav = tables.require("eav.eav")
        type_eav = tables.get("eav.type_eav")
        columns = _value_columns([eav, *([type_eav] if type_eav is not None else [])], paths)
        self.text_fields: set[tuple[str, str]] = {
            _field(paths[path_index])
            for path_index, column in columns.items()
            if column == "value_string"
        }
        by_type: dict[int, list[tuple[str, Any]]] = {}
        if type_eav is not None:
            for type_index, path_index, value in _eav_values(type_eav, "type_index", columns):
                by_type.setdefault(type_index, []).append((paths[path_index], value))
        type_of: dict[int, int] = {}
        object_type = tables.get("eav.object_type")
        if object_type is not None:
            type_of = dict(object_type.select("object_index", "type_index").iter_rows())
        values_of: dict[int, list[tuple[str, Any]]] = {}
        for object_index, path_index, value in _eav_values(eav, "object_index", columns):
            values_of.setdefault(object_index, []).append((paths[path_index], value))
        for object_index, app_id in app_ids.items():
            own = values_of.get(object_index, [])
            typed = by_type.get(type_of.get(object_index, -1), [])
            self._take(app_id, own, typed)
        self.levels: list[tuple[str, str | None, float | None]] = []
        self.parent_of: dict[str, str] = {}
        self.geometry_styles: dict[int, Style] = {}
        nodes = tables.get("envelope.nodes")
        relations = tables.get("envelope.relations")
        if nodes is not None and relations is not None:
            # the envelope's lookup tables name its kinds and relations; the numbers of schema
            # 1.5 are the fallback for a bundle without them
            kinds = tables.get("envelope.node_kinds")
            rel_types = tables.get("envelope.rel_types")
            material_kind = _code(kinds, "kind", "MATERIAL", _MATERIAL_KIND)
            level_kind = _code(kinds, "kind", "LEVEL", _LEVEL_KIND)
            has_material = _code(rel_types, "rel", "HAS_MATERIAL", _HAS_MATERIAL)
            on_level = _code(rel_types, "rel", "ON_LEVEL", _ON_LEVEL)
            subelement = _code(rel_types, "rel", "SUBELEMENT", _SUBELEMENT)
            materials = {
                node_id: _material_style({"name": material, "diffuse": argb, "opacity": opacity})
                for node_id, material, argb, opacity in nodes.filter(
                    pl.col("kind") == material_kind
                )
                .select("id", "name", "argb", "opacity")
                .iter_rows()
            }
            for geometry, node_id in (
                relations.filter(pl.col("rel") == has_material).select("src", "dst").iter_rows()
            ):
                if node_id in materials:
                    self.geometry_styles.setdefault(geometry, materials[node_id])
            for node_id, level_name, elevation in (
                nodes.filter(pl.col("kind") == level_kind)
                .select("id", "name", "elevation")
                .iter_rows()
            ):
                self.levels.append((f"{LEVEL_ID_PREFIX}{node_id}", level_name, elevation))
            level_of = {
                app_ids[object_index]: f"{LEVEL_ID_PREFIX}{node_id}"
                for object_index, node_id in (
                    relations.filter(pl.col("rel") == on_level).select("src", "dst").iter_rows()
                )
                if object_index in app_ids
            }
            part_of = {
                app_ids[part]: app_ids[whole]
                for whole, part in (
                    relations.filter(pl.col("rel") == subelement).select("src", "dst").iter_rows()
                )
                if whole in app_ids and part in app_ids and app_ids[whole] != app_ids[part]
            }
            self.parent_of = _parents(part_of, level_of)
        # the model's text by path: the units, the placement and the file name it is read for
        # are text, which a file name such as "2024" would not stay as a number
        self.model: dict[str, str] = {}
        model = tables.get("eav.model")
        if model is not None:
            for path, text in model.select("path", "value_string").iter_rows():
                if text is not None:
                    self.model[path] = text
        self.units: str | None = self.model.get("modelPlacement.units") or self.model.get(
            "document.lengthUnit"
        )
        self.placement_source: str | None = self.model.get("modelPlacement.source")
        file_name = self.model.get("document.fileName")
        self.name: str | None = Path(file_name).stem if file_name else None

    def native_geoms(self, unit: LinearUnit) -> dict[str, list[dict[str, Any]]]:
        """The shapes of ``native_geom`` by applicationId, placed in a model in ``unit``.

        An object displays geometries of its own, and instances: each places a definition,
        which has geometries and may have instances in turn.
        """
        nodes = self._tables.get("envelope.nodes")
        relations = self._tables.get("envelope.relations")
        geometries = self._tables.geometries()
        if nodes is None or relations is None or not geometries:
            return {}
        rel_types = self._tables.get("envelope.rel_types")
        kinds = self._tables.get("envelope.node_kinds")
        targets: dict[int, dict[int, list[int]]] = {}
        codes = [
            _code(rel_types, "rel", name, default)
            for name, default in (
                ("DISPLAY", _DISPLAY),
                ("DEFINES", _DEFINES),
                ("DISPLAY_INSTANCE", _DISPLAY_INSTANCE),
                ("DEFINES_INSTANCE", _DEFINES_INSTANCE),
            )
        ]
        for rel, source, target in (
            relations.filter(pl.col("rel").is_in(codes))
            .sort("ord", maintain_order=True)
            .select("rel", "src", "dst")
            .iter_rows()
        ):
            targets.setdefault(rel, {}).setdefault(source, []).append(target)
        display, defines, places, nests = (targets.get(code, {}) for code in codes)
        instances = {
            node_id: (definition, transform, units)
            for node_id, definition, transform, units in nodes.filter(
                pl.col("kind") == _code(kinds, "kind", "INSTANCE", _INSTANCE_KIND)
            )
            .select("id", "def_ref", "transform", "units")
            .iter_rows()
        }

        def scale(units: str | None) -> float:
            if not units or units == "none":
                return 1.0
            return _unit(units).conversion_factor / unit.conversion_factor

        def shapes(
            own: list[int],
            placed: list[int],
            outer: np.ndarray[Any, np.dtype[np.float64]],
            inside: frozenset[int] = frozenset(),
        ) -> Iterator[dict[str, Any]]:
            for index in own:
                content = geometries.get(index)
                if content is None:
                    continue
                matrix = outer.copy()
                matrix[:3, :3] *= scale(_sgeo_units(content))
                yield {
                    "role": "body",
                    "media_type": SGEO_MEDIA_TYPE,
                    "format": SGEO_FORMAT,
                    "data": content,
                    "matrix": matrix.ravel(order="F").tolist(),
                }
            for node_id in placed:
                if node_id not in instances:
                    continue
                definition, transform, units = instances[node_id]
                if definition in inside:
                    raise ValueError(f"instance definition {definition!r} contains itself")
                inner = None if transform is None else [float(v) for v in transform.split(",")]
                yield from shapes(
                    defines.get(definition, []),
                    nests.get(definition, []),
                    outer @ _transform(inner, scale(units)),
                    inside | {definition},
                )

        found: dict[str, list[dict[str, Any]]] = {}
        for object_index, app_id in self._index_to_app_id.items():
            own = display.get(object_index, [])
            placed = places.get(object_index, [])
            if own or placed:
                found.setdefault(app_id, []).extend(shapes(own, placed, np.eye(4)))
        return {app_id: listed for app_id, listed in found.items() if listed}

    def _take(self, app_id: str, own: list[tuple[str, Any]], typed: list[tuple[str, Any]]) -> None:
        """Files an object's eav values, its own winning over its type's, into sets.

        The set is the eav path up to its last dot, the key what follows it, so a group or
        parameter named with a dot (``Nr. of risers``) splits there, where the object's own
        bag, whose keys are whole, would not; the RVT samples have no such name.
        """
        fields: dict[str, dict[str, Any]] = {}
        for path, value in [*own, *typed]:
            if path == "name":
                self.names.setdefault(app_id, value)
            elif path == "category":
                self.categories.setdefault(app_id, value)
            if path in _CONSUMED_PATHS:
                continue
            pset, key = _field(path)
            fields.setdefault(pset, {}).setdefault(key, value)
        if fields:
            self.fields[app_id] = fields


def _sgeo_units(content: bytes) -> str | None:
    """The unit that the header of an SGEO blob names, None when it names none."""
    code = int.from_bytes(content[8:10], "little")
    if code >= len(_SGEO_UNITS):
        raise ValueError(f"unknown unit {code} in the header of an SGEO geometry")
    return _SGEO_UNITS[code]


def _parents(part_of: Mapping[str, str], level_of: Mapping[str, str]) -> dict[str, str]:
    """The parent of every element: the element it is part of, else its level.

    An element keeps its own level as its parent when the elements it is part of lead to none
    (or round in a circle), so that going up the parents reaches the level of every element
    that has one.
    """
    parents = dict(level_of)
    for part, whole in part_of.items():
        seen = {part}
        above: str | None = whole
        while above is not None and above not in level_of and above not in seen:
            seen.add(above)
            above = part_of.get(above)
        if above in level_of or (above is None and part not in level_of):
            parents[part] = whole
    return parents


def _code(table: pl.DataFrame | None, column: str, name: str, default: int) -> int:
    """The number an envelope lookup table gives a kind or relation name, else the default."""
    if table is not None and "name" in table.columns and column in table.columns:
        found = table.filter(pl.col("name") == name)[column]
        if len(found) == 1 and found[0] is not None:
            return int(found[0])
    return default


def _value_columns(eavs: Sequence[pl.DataFrame], paths: Mapping[int, str]) -> dict[int, str]:
    """The column each eav path's values are read from, decided per path, not per value.

    An eav row has its value as text (``value_string``) and, when the text reads as one, as a
    number or a boolean too. A path is a number only when every value of it has one
    (``elementId``: ``130846.0`` and ``"130846"``, the number the objects specklepy builds
    from the bundle carry), a boolean likewise; otherwise all its values are text, so that a
    Mark ``"129"`` stays text next to ``"104A"`` and a Mark ``"007"`` keeps its zeros. The
    objects and their types (``eav.eav`` and ``eav.type_eav``) decide together, since their
    values meet in one property. ``_TEXT_PATHS`` are text whatever their values.
    """
    present = pl.any_horizontal(pl.col(column).is_not_null() for column in _VALUE_COLUMNS)
    stats = (
        pl.concat(
            [eav.select("path_index", *_VALUE_COLUMNS) for eav in eavs], how="vertical_relaxed"
        )
        .filter(present)
        .group_by("path_index")
        .agg(
            number=pl.col("value_double").is_not_null().all(),
            flag=pl.col("value_boolean").is_not_null().all(),
        )
    )
    columns: dict[int, str] = {}
    for path_index, number, flag in stats.iter_rows():
        if paths.get(path_index) in _TEXT_PATHS:
            columns[path_index] = "value_string"
        elif number:
            columns[path_index] = "value_double"
        elif flag:
            columns[path_index] = "value_boolean"
        else:
            columns[path_index] = "value_string"
    return columns


def _eav_values(
    eav: pl.DataFrame, index: str, columns: Mapping[int, str]
) -> Iterator[tuple[int, int, Any]]:
    """Yields ``(index, path_index, value)``, the value from its path's column."""
    position = {column: offset for offset, column in enumerate(_VALUE_COLUMNS)}
    for index_value, path_index, *values in eav.select(
        index, "path_index", *_VALUE_COLUMNS
    ).iter_rows():
        value = values[position[columns.get(path_index, "value_string")]]
        if value is not None:
            yield index_value, path_index, value


def _field(path: str) -> tuple[str, str]:
    """The property set and key of an eav path: up to its last dot, and what follows it.

    A path without a dot is a field of the object itself, in ``OBJECT_SET``.
    """
    pset, _, key = path.rpartition(".")
    return pset or OBJECT_SET, key


def _frame(rows: list[_Row], info: _BundleInfo | None, unit: LinearUnit) -> pl.DataFrame:
    """Builds the model columns: the levels, the gathered rows, the bundle's other elements."""
    ids: list[str] = []
    classes: list[str | None] = []
    parents: list[str | None] = []
    properties: list[dict[str, Any]] = []
    meshes: list[SourceMesh] = []
    positions: list[int | None] = []
    if info is not None:
        level_scale = 1.0
        if info.units:
            level_scale = _unit(info.units).conversion_factor / unit.conversion_factor
        for level_id, level_name, elevation in info.levels:
            ids.append(level_id)
            classes.append(LEVEL_CLASS)
            parents.append(None)
            level = None if elevation is None else float(elevation) * level_scale
            properties.append({NAME_KEY: level_name, ELEVATION_KEY: level})
            positions.append(None)
    for row in rows:
        ids.append(row.key)
        klass = row.klass
        row_name = row.name
        row_fields = row.fields
        parent = None
        if info is not None:
            klass = klass or info.categories.get(row.key)
            row_name = row_name if row_name is not None else info.names.get(row.key)
            parent = info.parent_of.get(row.key)
            for pset, values in info.fields.get(row.key, {}).items():
                target = row_fields.setdefault(pset, {})
                for key, value in values.items():
                    if (pset, key) in info.text_fields:
                        # the bundle's text over the object's value: specklepy builds the
                        # objects with a number where the text reads as one
                        target[key] = value
                    else:
                        target.setdefault(key, value)
        classes.append(klass or row.speckle_type)
        parents.append(parent)
        properties.append({NAME_KEY: row_name, **row_fields})
        mesh = _row_mesh(row.parts)
        if mesh is None:
            positions.append(None)
        else:
            positions.append(len(meshes))
            meshes.append(mesh)
    if info is not None:
        # the bundle's elements that the version has no object for: a row without a mesh
        present = set(ids)
        for app_id in info.app_ids:
            if app_id in present:
                continue
            ids.append(app_id)
            classes.append(info.categories.get(app_id))
            parents.append(info.parent_of.get(app_id))
            properties.append({NAME_KEY: info.names.get(app_id), **info.fields.get(app_id, {})})
            positions.append(None)
    shapes = info.native_geoms(unit) if info is not None else {}
    native_geom = pl.Series(
        "native_geom", [shapes.get(row_id) for row_id in ids], dtype=NATIVE_GEOM_DTYPE
    )
    geometry = mesh_frame(meshes, unit=unit.conversion_factor)
    gather = pl.Series(positions, dtype=pl.UInt32)
    return pl.DataFrame(
        [
            pl.Series("id", ids, dtype=pl.String),
            pl.Series("parent_id", parents, dtype=pl.String),
            pl.Series("class", classes, dtype=pl.Categorical),
            properties_series(properties),
            native_geom,
            geometry["mesh"].gather(gather),
            geometry["bbox"].gather(gather),
        ]
    )


def _row_mesh(parts: list[_Part]) -> SourceMesh | None:
    """Merges a row's parts into one mesh with its faces sorted by style.

    When every part has the same matrix (the parts of one instance), the mesh keeps the
    definition's coordinates with that matrix as its placement; otherwise every part is
    placed in model coordinates first.
    """
    if not parts:
        return None
    matrices = [part[3] for part in parts]
    first = matrices[0]
    shared = first is not None and all(
        matrix is not None and np.array_equal(matrix, first) for matrix in matrices
    )
    styles: list[Style] = []
    style_index: dict[Style, int] = {}
    vertex_blocks = []
    face_blocks = []
    id_blocks = []
    offset = 0
    for vertices, faces, style, matrix in parts:
        if matrix is not None and not shared:
            vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        key = style if style is not None else UNSTYLED
        if key not in style_index:
            style_index[key] = len(styles)
            styles.append(key)
        vertex_blocks.append(vertices)
        face_blocks.append(faces + offset)
        id_blocks.append(np.full(len(faces), style_index[key], dtype=np.int64))
        offset += len(vertices)
    return styled_mesh(
        np.vstack(vertex_blocks),
        np.vstack(face_blocks),
        np.concatenate(id_blocks),
        styles,
        matrix=first if shared else None,
    )


def _row_key(obj: Mapping[str, Any]) -> str:
    """The row an object belongs to: its applicationId without ``-instance-N``, else its id."""
    app_id = obj.get("applicationId")
    if isinstance(app_id, str) and app_id:
        match = _INSTANCE_SUFFIX.match(app_id)
        return match.group("base") if match else app_id
    return str(obj.get("id"))


def _is_type(obj: Any, suffix: str) -> bool:
    """Whether an object's ``speckle_type`` names the class ``suffix``.

    A type is a dotted name, or several chained with ``:`` from the base class down
    (``Speckle.Core.Models.Collections.Collection:Objects.Other.Layer``); the last segment of
    any of them counts.
    """
    speckle_type = obj.speckle_type if isinstance(obj, _Row) else obj.get("speckle_type")
    if not isinstance(speckle_type, str):
        return False
    return any(name.rsplit(".", 1)[-1] == suffix for name in speckle_type.split(":"))


def _flatten(obj: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Files an object's fields and property bag into sets named by dotted path.

    A value's set is the dotted path of the group it sits in; the object's own fields form
    ``OBJECT_SET``. References, the structural fields and, on a mesh that is an element
    itself, the geometry arrays are left out.
    """
    sets: dict[str, dict[str, Any]] = {}
    skip_on_object = _SKIP_ON_OBJECT
    if "vertices" in obj and "faces" in obj:
        skip_on_object = skip_on_object | _GEOMETRY_DATA  # a mesh that is an element itself

    def walk(node: Mapping[str, Any], path: str) -> None:
        for key, value in node.items():
            if key in _SKIP_EVERYWHERE or (not path and key in skip_on_object):
                continue
            if _is_reference(value) or (
                isinstance(value, list) and value and all(_is_reference(item) for item in value)
            ):
                continue
            if isinstance(value, Mapping):
                walk(value, f"{path}.{key}" if path else key)
            else:
                sets.setdefault(path or OBJECT_SET, {})[key] = value

    walk(obj, "")
    return sets


def _is_reference(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("speckle_type") == "reference"


def _triangles(faces: list[Any]) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Speckle's face list (``n, i1..in`` per face; 0 and 1 mean 3 and 4) as triangles."""
    if not faces:
        return np.zeros((0, 3), dtype=np.int64)
    flat = np.asarray(faces, dtype=np.int64)
    if len(flat) % 4 == 0:
        heads = flat[0::4]
        if np.all((heads == 3) | (heads == 0)):
            return flat.reshape(-1, 4)[:, 1:].copy()
    out: list[tuple[int, int, int]] = []
    position = 0
    while position < len(flat):
        count = int(flat[position])
        if count < 3:
            count += 3
        corners = flat[position + 1 : position + 1 + count].tolist()
        if len(corners) != count:
            raise ValueError("a face of the mesh runs past the end of its face list")
        out.extend((corners[0], corners[i], corners[i + 1]) for i in range(1, count - 1))
        position += count + 1
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def _transform(transform: Any, translation_scale: float) -> np.ndarray[Any, np.dtype[np.float64]]:
    """An instance's row-major 4x4, its translation scaled into model units."""
    if transform is None:
        return np.eye(4)
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.size != 16:
        raise ValueError(f"an instance transform must have 16 values, not {matrix.size}")
    matrix = matrix.reshape(4, 4).copy()
    matrix[:3, 3] *= translation_scale
    return matrix


def _material_style(material: Mapping[str, Any]) -> Style:
    """A RenderMaterial as a style: its name and its diffuse colour with its opacity."""
    argb = material.get("diffuse")
    if isinstance(argb, int | float):
        value = int(argb) & 0xFFFFFFFF
        rgb = ((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF)
    else:
        rgb = (255, 255, 255)
    opacity = material.get("opacity")
    alpha = float(opacity) if isinstance(opacity, int | float) else 1.0
    name = material.get("name")
    return Style(str(name) if name else None, (rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, alpha))


def _unit(units: str) -> LinearUnit:
    """The linear unit a Speckle ``units`` string names."""
    try:
        return SPECKLE_UNITS[units]
    except KeyError:
        known = ", ".join(SPECKLE_UNITS)
        raise ValueError(f"unknown Speckle unit {units!r}; expected one of {known}") from None


def _model_unit(
    root: Mapping[str, Any], objects: Sequence[Mapping[str, Any]], info: _BundleInfo | None
) -> LinearUnit:
    """The model unit: the root's ``units``, else the bundle's, else the meshes' most common.

    Without any of those the model is taken to be in metres, as ``bimpolars.read_ifc``
    assumes for an IFC without a length unit.
    """
    units = root.get("units")
    if isinstance(units, str) and units and units != "none":
        return _unit(units)
    if info is not None and info.units:
        return _unit(info.units)
    counts: dict[str, int] = {}
    for obj in objects:
        mesh_units = obj.get("units")
        if "vertices" in obj and isinstance(mesh_units, str) and mesh_units != "none":
            counts[mesh_units] = counts.get(mesh_units, 0) + 1
    if counts:
        return _unit(max(counts, key=lambda key: counts[key]))
    return SPECKLE_UNITS["m"]


def _model_name(root: Mapping[str, Any], info: _BundleInfo | None) -> str:
    """The model's name: the bundle's file name, else the root's name, else Speckle."""
    if info is not None and info.name:
        return info.name
    root_name = root.get("name")
    if isinstance(root_name, str) and root_name and root_name != "Received model":
        return root_name
    return "Speckle"


__all__ = [
    "LEVEL_CLASS",
    "LEVEL_ID_PREFIX",
    "OBJECT_SET",
    "SGEO_FORMAT",
    "SGEO_MEDIA_TYPE",
    "SPECKLE_UNITS",
    "Bundle",
    "SpeckleObject",
    "bundle_folder",
    "bundle_model",
    "bundle_objects",
    "read_speckle",
    "version_objects",
]


def __getattr__(name: str) -> Any:
    """Imports ``bimpolars._bundle``, and so specklepy, when a bundle function is first used."""
    if name in ("bundle_model", "bundle_objects"):
        from bimpolars import _bundle

        return getattr(_bundle, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
