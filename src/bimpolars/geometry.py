"""The geometry columns of a BIM DataFrame: geopolars columns with the CRS in their dtype.

geopolars (https://github.com/pola-rs/geopolars) keeps a geometry column in a GeoArrow
extension dtype whose metadata names the column's CRS, one CRS for every row. bimpolars puts
the BIM CRS there, also when it is a plain engineering CRS, as compact PROJJSON text
(``bimpolars.crs.crs_text``): geopolars compares CRSs by their text, so one CRS always gets
one text. ``bbox``, ``footprint``, ``lightbim`` and ``mesh`` are in the BIM CRS
(``BIM_CRS_COLUMNS``); ``geog`` is in OGC:CRS84h. ``native_geom`` has no
type of its own and is in the BIM CRS of the others.

``mesh`` is no geopolars type: geopolars has no mesh. It is ``Mesh``, an Arrow extension type
that bimpolars registers with polars the way geopolars registers its own, named
``geomesh.mesh``, with the CRS in the same GeoArrow-style metadata (``{"crs": ...}``). Its
storage, ``MESH_DTYPE``, mirrors a glTF mesh placed by one node: a ``matrix`` from the mesh's
own coordinates into the CRS, and glTF primitives with float32 positions. A ``mesh`` column
that follows the geomesh spec can also have fields for textures and colours, which bimpolars
keeps.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
import polars.geo as geo
import shapely

from bimpolars.crs import CRS84H, crs_text

BBOX_COLUMN = "bbox"
"""The bounding box of each element's mesh, a ``polars.geo.BoxXYZ``."""

FOOTPRINT_COLUMN = "footprint"
"""The plan outline of each element, a ``polars.geo.MultiPolygonXYZ``, from
``bimpolars.with_footprint``."""

LIGHTBIM_COLUMN = "lightbim"
"""The structural-analysis reduction of each element, a ``polars.geo.Wkb``: lines and polygons in
one column, which no native geopolars type holds."""

GEOG_COLUMN = "geog"
"""The footprints in OGC:CRS84h, a ``polars.geo.MultiPolygonXYZ`` (``bimpolars.with_geog``)."""

MESH_COLUMN = "mesh"
"""The triangle mesh of each element, a ``Mesh``."""

MATERIAL_DTYPE = pl.Struct(
    {
        "name": pl.String,
        "base_color": pl.Array(pl.Float32, 4),
        "metallic": pl.Float32,
        "roughness": pl.Float32,
        "double_sided": pl.Boolean,
    }
)
"""The material of a mesh primitive: a subset of a glTF ``material``.

``name`` is the source's name for the style (null for faces without one) and ``base_color``
the glTF ``pbrMetallicRoughness.baseColorFactor``: linear RGBA, each 0..1. Sources give
colors in sRGB (an IFC surface style, a Speckle ``RenderMaterial``); the readers convert
them, so a viewer that follows glTF draws the color the authoring tool showed. ``metallic``,
``roughness`` and ``double_sided`` are glTF's ``metallicFactor``, ``roughnessFactor`` and
``doubleSided``; null where the source does not say, which a glb export fills with its own
defaults.
"""

PRIMITIVE_DTYPE = pl.Struct(
    {
        "positions": pl.List(pl.Array(pl.Float32, 3)),
        "normals": pl.List(pl.Array(pl.Float32, 3)),
        "indices": pl.List(pl.UInt32),
        "material": MATERIAL_DTYPE,
    }
)
"""One glTF primitive of a mesh: triangles of one material.

``positions`` is glTF's ``POSITION``: float32 x, y, z in the mesh's own coordinates, meters
with y up, as glTF has them. ``normals`` is ``NORMAL``, one per position, null when the source
gives none. ``indices`` holds three indices into ``positions`` per triangle (glTF mode
triangles).
"""

MESH_DTYPE = pl.Struct({"matrix": pl.Array(pl.Float64, 16), "primitives": pl.List(PRIMITIVE_DTYPE)})
"""The storage of the ``mesh`` column: a glTF mesh and the node that places it.

``matrix`` is a glTF ``node.matrix``: 16 numbers, column-major, from the mesh's own
coordinates (meters, y up) into the column's CRS, in its unit and with z up. It is Float64, so
the large translation of a georeferenced model stays exact while the positions stay small and
float32: the relative-to-center step of glTF and 3D Tiles. Apply it as ``M @ (x, y, z, 1)``
with ``M = np.asarray(matrix).reshape(4, 4).T``, or use ``bimpolars.mesh.mesh_arrays``, which
gives every vertex in the CRS. A row is one flat node: its matrix goes straight into the CRS,
so a filtered or joined frame keeps every element in place.

These are the fields that every geomesh has. A ``mesh`` column can have more of them, for the look
of a mesh: normals, texture coordinates and textures, vertex colors (the optional fields of the
geomesh spec, or fields of a later version). bimpolars finds the fields by name and keeps the
others as they are.
"""

MESH_EXTENSION = "geomesh.mesh"
"""The Arrow extension name of ``Mesh``, as Parquet and Arrow store it.

Named after its spec, https://bedrock-engineer.github.io/geomesh/, because the type fits any mesh
with a CRS, not only a building's."""


class Mesh(pl.datatypes.BaseExtension):
    """The dtype of a ``mesh`` column: ``MESH_DTYPE`` with the CRS its matrices map into.

    An Arrow extension type, registered with polars as ``MESH_EXTENSION`` when bimpolars is
    imported, with GeoArrow-style metadata ``{"crs": <PROJJSON>}`` like a geopolars column. The
    CRS survives every polars operation and a Parquet round trip, and ``polars.concat`` refuses
    meshes in different CRSs, as it does geopolars columns. Read the fields through the storage:
    ``pl.col("mesh").ext.storage().struct.field("matrix")``. The storage of a column from another
    source can have more fields than ``MESH_DTYPE``, such as those for textures. The type stores
    positions as they are given; it is ``read_ifc`` and ``read_speckle`` that round them to 0.01 mm.

    Args:
        crs (str | None): The CRS text (``bimpolars.crs.crs_text``), or None for no CRS.
    """

    def __init__(self, *, crs: str | None = None) -> None:
        super().__init__(name=MESH_EXTENSION, storage=MESH_DTYPE, metadata=_crs_metadata(crs))


def _crs_metadata(crs: str | None, others: Mapping[str, Any] | None = None) -> str | None:
    """The extension metadata that names a CRS, as one text per CRS, next to any other keys."""
    metadata: dict[str, Any] = {}
    if crs is not None:
        # PROJJSON goes in as the object it is, as geopolars writes it; the text of crs_text is
        # compact and ordered, so one CRS always gives one metadata text
        metadata["crs"] = json.loads(crs) if crs.startswith("{") else crs
    metadata |= {key: value for key, value in sorted((others or {}).items()) if key != "crs"}
    return json.dumps(metadata, separators=(",", ":")) if metadata else None


pl.register_extension_type(MESH_EXTENSION, Mesh)

BIM_CRS_COLUMNS: tuple[str, ...] = (BBOX_COLUMN, FOOTPRINT_COLUMN, LIGHTBIM_COLUMN, MESH_COLUMN)
"""The geometry columns in the BIM CRS; their dtypes carry it."""

GEOMETRY_TYPES: dict[str, Any] = {
    BBOX_COLUMN: geo.BoxXYZ,
    FOOTPRINT_COLUMN: geo.MultiPolygonXYZ,
    LIGHTBIM_COLUMN: geo.Wkb,
    GEOG_COLUMN: geo.MultiPolygonXYZ,
    MESH_COLUMN: Mesh,
}
"""The type of each geometry column: a geopolars type, or ``Mesh``."""

GEOG_CRS = crs_text(CRS84H)
"""The CRS text of ``geog``: OGC:CRS84h as ``bimpolars.crs.CRS84H`` writes it out."""

_EMPTY_MULTIPOLYGON_Z = b"\x01" + (1006).to_bytes(4, "little") + bytes(4)
"""ISO WKB of ``MULTIPOLYGON Z EMPTY``."""

_EMPTY_POLYGONS = [
    *(b"\x01" + code.to_bytes(4, "little") + bytes(4) for code in (3, 6, 1003, 1006)),
    *(b"\x00" + code.to_bytes(4, "big") + bytes(4) for code in (3, 6, 1003, 1006)),
]
"""ISO WKB of an empty polygon or multipolygon, with or without z, in either byte order.

GEOS writes an empty geometry without z, which a geopolars ``MultiPolygonXYZ`` refuses, and
reads an empty polygon into a multipolygon of one empty part."""


def geometry_dtype(column: str, crs: str | None) -> pl.DataType:
    """The geopolars dtype of a geometry column in a CRS.

    Args:
        column (str): A column of ``GEOMETRY_TYPES``.
        crs (str | None): The CRS text (``bimpolars.crs.crs_text``), or None for no CRS.

    Returns:
        pl.DataType: The dtype, such as ``polars.geo.MultiPolygonXYZ(crs=crs)``.
    """
    dtype: pl.DataType = GEOMETRY_TYPES[column](crs=crs)
    return dtype


def labelled_dtype(column: str, dtype: pl.DataType, crs: str | None) -> pl.DataType:
    """The dtype a geometry column gets when ``labelled`` puts a CRS on it.

    That of ``geometry_dtype``, except that a ``mesh`` keeps what its own dtype has besides the
    fields of ``MESH_DTYPE`` and the CRS: the fields of textures and colours, and the other keys
    of its metadata, such as ``images``, the location of the table with the textures' images.

    Args:
        column (str): A column of ``GEOMETRY_TYPES``.
        dtype (pl.DataType): The dtype the column has.
        crs (str | None): The CRS text, or None for no CRS.

    Returns:
        pl.DataType: The dtype, its ``mesh`` fields in the order and the list types of
        ``MESH_DTYPE``, with the others after them.

    Raises:
        TypeError: If a ``mesh`` lacks a field of ``MESH_DTYPE`` or has one of another type.
    """
    if column != MESH_COLUMN:
        return geometry_dtype(column, crs)
    storage: Any = dtype
    others: Mapping[str, Any] = {}
    if isinstance(dtype, pl.datatypes.BaseExtension):
        storage, others = dtype.ext_storage(), extension_metadata(dtype)
    result: pl.DataType = Mesh.ext_from_params(
        MESH_EXTENSION,
        _merged(MESH_DTYPE, storage, MESH_COLUMN, complete=True),
        _crs_metadata(crs, others),
    )
    return result


def shared_mesh_dtype(dtypes: Sequence[pl.DataType]) -> pl.DataType:
    """The dtype that holds the meshes of several ``mesh`` columns in one CRS.

    Args:
        dtypes (Sequence[pl.DataType]): The dtypes, each from ``labelled_dtype`` with the same CRS.

    Returns:
        pl.DataType: A ``Mesh`` with every field and every metadata key that one of them has.

    Raises:
        TypeError: If a field has different types.
        ValueError: If a metadata key has different values, such as two locations of ``images``.
    """
    first: Any
    first, *rest = dtypes
    storage, metadata = first.ext_storage(), extension_metadata(first)
    for dtype in rest:
        storage = _merged(storage, dtype.ext_storage(), MESH_COLUMN)  # type: ignore[attr-defined]
        for key, value in extension_metadata(dtype).items():
            if metadata.setdefault(key, value) != value:
                raise ValueError(
                    f"the {MESH_COLUMN} columns name different {key}, {metadata[key]!r} and "
                    f"{value!r}, and one column has one"
                )
    result: pl.DataType = Mesh.ext_from_params(
        MESH_EXTENSION, storage, _crs_metadata(crs_label(first), metadata)
    )
    return result


def _merged(first: Any, second: Any, path: str, *, complete: bool = False) -> Any:
    """The dtype with the fields of both: those of ``first``, then what only ``second`` has.

    Fields are matched by name, and a list may be of any kind (DuckDB writes an Array as a List);
    ``first`` decides the order and the kind. ``complete`` refuses a ``second`` without all fields
    of ``first``.
    """
    if first == second or second == pl.Null:
        return first
    if first == pl.Null:
        return second
    if isinstance(first, pl.Struct) and isinstance(second, pl.Struct):
        fields = {field.name: field.dtype for field in first.fields}
        others = {field.name: field.dtype for field in second.fields}
        missing = [name for name in fields if name not in others]
        if complete and missing:
            raise TypeError(f"the {path} column has no {', '.join(missing)}: it is no geomesh")
        for name, dtype in others.items():
            fields[name] = (
                _merged(fields[name], dtype, f"{path}.{name}", complete=complete)
                if name in fields
                else dtype
            )
        return pl.Struct(fields)
    lists = (pl.List, pl.Array)
    if isinstance(first, lists) and isinstance(second, lists):
        sizes = {dtype.size for dtype in (first, second) if isinstance(dtype, pl.Array)}
        if len(sizes) < 2:
            inner = _merged(first.inner, second.inner, path, complete=complete)
            return pl.Array(inner, first.size) if isinstance(first, pl.Array) else pl.List(inner)
    raise TypeError(f"{path} must be {first}, not {second}")


def extension_metadata(dtype: pl.DataType | None) -> dict[str, Any]:
    """The metadata of an extension dtype, parsed; empty for a dtype without any."""
    text = dtype.ext_metadata() if isinstance(dtype, pl.datatypes.BaseExtension) else None
    metadata: dict[str, Any] = json.loads(text) if text else {}
    return metadata


def crs_label(dtype: pl.DataType | None) -> str | None:
    """The CRS a geopolars dtype names, as text.

    Args:
        dtype (pl.DataType | None): Any dtype.

    Returns:
        str | None: The CRS as compact JSON text when it is PROJJSON and as written otherwise,
        or None for a dtype that is no geopolars type or names no CRS.
    """
    crs = extension_metadata(dtype).get("crs")
    if crs is None:
        return None
    return crs if isinstance(crs, str) else crs_text(crs)


def is_geometry(dtype: pl.DataType | None) -> bool:
    """Whether a dtype is a geopolars geometry, box or encoded geometry, or a ``Mesh``."""
    return isinstance(dtype, (geo.datatypes.GeoArrowType, geo.BoxType, geo.Wkb, Mesh))


def labelled(frame: pl.DataFrame, column: str, crs: str | None) -> pl.Expr:
    """The expression that makes a geometry column the geopolars type of its name, in a CRS.

    Takes the column as it is, or as bimpolars kept it before geopolars: ISO WKB in a
    ``Binary`` column (``footprint``, ``lightbim``, ``geog``) or a plain six-field Struct
    (``bbox``). A geopolars column gets ``crs`` as its label in place of its own: nothing
    moves, as with ``bimpolars.set_crs``. A ``mesh`` keeps the fields that ``MESH_DTYPE`` does not
    have (``labelled_dtype``).

    Args:
        frame (pl.DataFrame): The frame that has the column.
        column (str): A column of ``GEOMETRY_TYPES``.
        crs (str | None): The CRS text, or None for no CRS.

    Returns:
        pl.Expr: The column, aliased to its own name.

    Raises:
        TypeError: If the column holds something else.
    """
    target: Any = labelled_dtype(column, frame.schema[column], crs)
    name = GEOMETRY_TYPES[column].__name__
    dtype: Any = frame.schema[column]
    expression = pl.col(column)
    if isinstance(dtype, pl.datatypes.BaseExtension):
        expression = expression.ext.storage()
        dtype = dtype.ext_storage()
    if column == MESH_COLUMN:
        if dtype != target.ext_storage():
            # strict=False matches the fields of a Struct by name
            expression = expression.cast(target.ext_storage(), strict=False)
        return expression.ext.to(target).alias(column)
    if column == BBOX_COLUMN:
        if dtype != target.ext_storage():
            raise TypeError(f"the {column} column must be a geopolars {name}, not {dtype}")
        return expression.ext.to(target).alias(column)
    if dtype == pl.Binary:
        if column == LIGHTBIM_COLUMN:
            return expression.ext.to(target).alias(column)
        # An empty polygon is no part of a multipolygon: it becomes one without parts
        expression = expression.replace(
            pl.Series(_EMPTY_POLYGONS, dtype=pl.Binary),
            pl.Series([_EMPTY_MULTIPOLYGON_Z] * len(_EMPTY_POLYGONS), dtype=pl.Binary),
        )
        return geo.from_wkb(expression, GEOMETRY_TYPES[column], crs=crs).alias(column)
    if dtype == target.ext_storage():
        return expression.ext.to(target).alias(column)
    raise TypeError(
        f"the {column} column must be a geopolars {name} or ISO WKB in a Binary column, not {dtype}"
    )


def wkb_series(series: pl.Series) -> pl.Series:
    """The ISO WKB of a geometry column in a plain ``Binary`` column, without its CRS.

    Args:
        series (pl.Series): A geopolars geometry or ``Wkb`` column, or ``Binary`` WKB.

    Returns:
        pl.Series: The WKB, null where the row is null.
    """
    if isinstance(series.dtype, geo.Wkb):
        return series.ext.storage()
    if isinstance(series.dtype, geo.datatypes.GeoArrowType):
        return series.to_frame().select(geo.to_wkb(series.name).ext.storage()).to_series()
    return series


def wkb_values(series: pl.Series) -> np.ndarray[Any, np.dtype[np.object_]]:
    """The ISO WKB of a geometry column, one ``bytes`` or None per row, for shapely.

    Args:
        series (pl.Series): A geopolars geometry or ``Wkb`` column, or ``Binary`` WKB.

    Returns:
        np.ndarray: An object array of WKB values, None where the row is null.
    """
    series = wkb_series(series)
    values = np.empty(len(series), dtype=object)
    values[:] = series.to_list()
    return values


def geometries(series: pl.Series) -> np.ndarray[Any, np.dtype[np.object_]]:
    """The shapely geometries of a geometry column, None where the row is null.

    Args:
        series (pl.Series): A geopolars geometry or ``Wkb`` column, or ``Binary`` WKB.

    Returns:
        np.ndarray: An object array of shapely geometries.
    """
    shapes: np.ndarray[Any, np.dtype[np.object_]] = shapely.from_wkb(wkb_values(series))
    return shapes


def from_geometries(
    name: str, shapes: Sequence[shapely.Geometry | None] | np.ndarray[Any, Any], crs: str | None
) -> pl.Series:
    """A geometry column of shapely geometries, as the geopolars type of its name.

    A ``footprint`` or ``geog`` takes polygons and multipolygons, with z: a polygon becomes a
    multipolygon of one part, and an empty one ``MULTIPOLYGON Z EMPTY``.

    Args:
        name (str): A column of ``GEOMETRY_TYPES`` other than ``bbox``.
        shapes (Sequence[shapely.Geometry | None]): One geometry or None per row.
        crs (str | None): The CRS text of the column.

    Returns:
        pl.Series: The column.
    """
    values = np.empty(len(shapes), dtype=object)
    values[:] = list(shapes)
    wkb = shapely.to_wkb(values, flavor="iso")
    raw = pl.Series(name, list(wkb), dtype=pl.Binary)
    return raw.to_frame().select(labelled(raw.to_frame(), name, crs)).to_series()


def wkt_of(value: Any, *, precision: int, length: int) -> str | None:
    """The start of a geometry's WKT, for a display, from what polars hands out for a row.

    Args:
        value (Any): A row of a geopolars column as polars gives it in Python: WKB ``bytes``
            for ``Wkb``, nested lists of ``{"x", "y", "z"}`` dicts for a native type.
        precision (int): Decimals to show.
        length (int): The most characters to show.

    Returns:
        str | None: The WKT, cut at ``length`` with an ellipsis; None for a null row.
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        geometry = shapely.from_wkb(value, on_invalid="ignore")
        if geometry is None:
            return "(not WKB)"
    else:
        geometry = shapely.MultiPolygon(
            [
                shapely.Polygon(_ring(polygon[0]), [_ring(ring) for ring in polygon[1:]])
                for polygon in value
                if polygon
            ]
        )
    text = shapely.to_wkt(geometry, rounding_precision=precision)
    return text if len(text) <= length else f"{text[:length]}…"


def _ring(ring: Sequence[dict[str, float]]) -> list[tuple[float, float, float]]:
    """The coordinates of a ring as polars hands out a native geopolars row."""
    return [(point["x"], point["y"], point["z"]) for point in ring]


def as_wkb(frame: pl.DataFrame) -> pl.DataFrame:
    """The frame with its geometry columns as plain polars columns: WKB and the ``bbox`` Struct.

    For the code that works on coordinates with shapely and numpy: ``footprint``, ``lightbim``
    and ``geog`` become ISO WKB in ``Binary`` columns, ``bbox`` its six-field Struct and
    ``mesh`` its Struct, all without their CRS. ``labelled`` turns them back.

    Args:
        frame (pl.DataFrame): A frame with geopolars geometry columns.

    Returns:
        pl.DataFrame: The frame, its geometry columns plain.
    """
    columns: list[pl.Expr] = []
    for column, dtype in frame.schema.items():
        if column not in GEOMETRY_TYPES or not is_geometry(dtype):
            continue
        if isinstance(dtype, geo.datatypes.GeoArrowType):
            columns.append(geo.to_wkb(column).ext.storage().alias(column))
        else:
            columns.append(pl.col(column).ext.storage().alias(column))
    return frame.with_columns(columns)
