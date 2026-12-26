"""The geometry columns of a BimDataFrame: geopolars columns with the CRS in their dtype.

geopolars (https://github.com/pola-rs/geopolars) keeps a geometry column in a GeoArrow
extension dtype whose metadata names the column's CRS, one CRS for every row. bimpolars puts
the BIM CRS there, also when it is a plain engineering CRS, as compact PROJJSON text
(``bimpolars.crs.crs_text``): geopolars compares CRSs by their text, so one CRS always gets
one text. ``bbox``, ``footprint`` and ``lightbim`` are in the BIM CRS
(``BIM_CRS_COLUMNS``); ``geog`` is in OGC:CRS84h. ``mesh``, ``native_geom`` and ``elevation``
have no geopolars type and are in the BIM CRS of the others.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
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
``bimpolars.simple_features``."""

LIGHTBIM_COLUMN = "lightbim"
"""The structural-analysis reduction of each element, a ``polars.geo.Wkb``: lines and polygons in
one column, which no native geopolars type holds."""

GEOG_COLUMN = "geog"
"""The footprints in OGC:CRS84h, a ``polars.geo.MultiPolygonXYZ`` (``bimpolars.with_geog``)."""

BIM_CRS_COLUMNS: tuple[str, ...] = (BBOX_COLUMN, FOOTPRINT_COLUMN, LIGHTBIM_COLUMN)
"""The geometry columns in the BIM CRS; their dtypes carry it."""

GEOMETRY_TYPES: dict[str, Any] = {
    BBOX_COLUMN: geo.BoxXYZ,
    FOOTPRINT_COLUMN: geo.MultiPolygonXYZ,
    LIGHTBIM_COLUMN: geo.Wkb,
    GEOG_COLUMN: geo.MultiPolygonXYZ,
}
"""The geopolars type of each geometry column."""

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


def crs_label(dtype: pl.DataType | None) -> str | None:
    """The CRS a geopolars dtype names, as text.

    Args:
        dtype (pl.DataType | None): Any dtype.

    Returns:
        str | None: The CRS as compact JSON text when it is PROJJSON and as written otherwise,
        or None for a dtype that is no geopolars type or names no CRS.
    """
    if not isinstance(dtype, pl.datatypes.BaseExtension):
        return None
    metadata = dtype.ext_metadata()
    if metadata is None:
        return None
    crs = json.loads(metadata).get("crs")
    if crs is None:
        return None
    return crs if isinstance(crs, str) else crs_text(crs)


def is_geometry(dtype: pl.DataType | None) -> bool:
    """Whether a dtype is a geopolars geometry, box or encoded geometry."""
    return isinstance(dtype, (geo.datatypes.GeoArrowType, geo.BoxType, geo.Wkb))


def labelled(frame: pl.DataFrame, column: str, crs: str | None) -> pl.Expr:
    """The expression that makes a geometry column the geopolars type of its name, in a CRS.

    Takes the column as it is, or as bimpolars kept it before geopolars: ISO WKB in a
    ``Binary`` column (``footprint``, ``lightbim``, ``geog``) or a plain six-field Struct
    (``bbox``). A geopolars column gets ``crs`` as its label in place of its own: nothing
    moves, as with ``bimpolars.set_crs``.

    Args:
        frame (pl.DataFrame): The frame that has the column.
        column (str): A column of ``GEOMETRY_TYPES``.
        crs (str | None): The CRS text, or None for no CRS.

    Returns:
        pl.Expr: The column, aliased to its own name.

    Raises:
        TypeError: If the column holds something else.
    """
    target = geometry_dtype(column, crs)
    name = GEOMETRY_TYPES[column].__name__
    dtype: Any = frame.schema[column]
    expression = pl.col(column)
    if isinstance(dtype, pl.datatypes.BaseExtension):
        expression = expression.ext.storage()
        dtype = dtype.ext_storage()
    if column == BBOX_COLUMN:
        if dtype != target.ext_storage():  # type: ignore[attr-defined]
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
    if dtype == target.ext_storage():  # type: ignore[attr-defined]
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
    and ``geog`` become ISO WKB in ``Binary`` columns and ``bbox`` its six-field Struct, all
    without their CRS. ``labelled`` turns them back.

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
