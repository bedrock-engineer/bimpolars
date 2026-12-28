"""GeoParquet for the geometry columns of a DataFrame, a BIM DataFrame or any frame cut from one.

A Parquet file is GeoParquet (https://geoparquet.org) when its file metadata has a ``geo``
key that names the geometry columns, their encoding and their CRS. ``geo_metadata`` builds
that entry for a frame with a geometry column from ``GEOMETRY_COLUMNS``, each with the CRS
its geopolars dtype names, as PROJJSON (the BIM CRS; ``geog`` is always OGC:CRS84h), so that
DuckDB, geopandas and GDAL read the frame with its CRS. ``write_geoparquet`` writes the
geometry columns as ISO WKB with that entry: ``bimpolars.write_parquet`` for a
model, and directly for a frame that is no model, such as the ``geog`` of models in
different BIM CRSs stacked for a web map. When the frame has its ``bbox`` column, the
entry also names it as the *covering* of each column in the BIM CRS: a pointer that tells a
reader that each row's geometry lies within ``bbox.xmin..xmax`` and ``bbox.ymin..ymax``, so
that a spatial filter can skip row groups. A GeoParquet covering has those four slots and no
z; the column itself keeps all six fields. ``geog`` is in longitude and latitude, which
``bbox`` does not cover, so its entry gets the bounds of its own coordinates and no
covering. The ``mesh`` and ``native_geom`` columns share the BIM CRS of ``bbox``: they are
not GeoParquet geometries.

bimpolars writes this entry itself rather than through polars' GeoParquet writer
(``POLARS_GEOPARQUET_WRITE``), which is experimental, switched by an environment variable,
and only takes a covering named ``<geometry>_bbox``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import IO, Any

import numpy as np
import polars as pl
import polars.geo as geo
import shapely

from bimpolars.crs import resolve_crs
from bimpolars.geometry import BBOX_COLUMN, GEOG_COLUMN, crs_label, wkb_series

GEO_METADATA_KEY = "geo"
"""The Parquet file metadata key of the GeoParquet metadata."""

GEOPARQUET_VERSION = "1.1.0"
"""The GeoParquet specification version the metadata follows."""

GEOMETRY_COLUMNS: tuple[str, ...] = (GEOG_COLUMN, "footprint", "lightbim")
"""The geometry columns a BIM DataFrame can hold; the first one present is the primary.

``geog`` (the footprints in OGC:CRS84h, from ``bimpolars.geobim.with_geog``) comes before
``footprint`` (in the BIM CRS, from ``bimpolars.simple_features``): a reader that takes
the primary column then has longitude and latitude, which export to GeoJSON as they are.
``lightbim`` (in the BIM CRS, the structural-analysis reduction of
``bimpolars.simple_features`` with ``lightbim=True``) comes last.
"""

_BBOX_FIELDS = ("xmin", "ymin", "xmax", "ymax")

_WKB_TYPES = {
    1: "Point",
    2: "LineString",
    3: "Polygon",
    4: "MultiPoint",
    5: "MultiLineString",
    6: "MultiPolygon",
    7: "GeometryCollection",
}

_EWKB_FLAGS = 0xE0000000
"""The Z, M and SRID bits of extended WKB, which GeoParquet does not allow."""


def geo_metadata(frame: pl.DataFrame) -> dict[str, Any] | None:
    """Builds the GeoParquet ``geo`` metadata of a frame.

    Every column of ``GEOMETRY_COLUMNS`` the frame has is listed with ``encoding`` WKB (the
    encoding ``write_geoparquet`` writes), the geometry types found in its values and the CRS
    its dtype names, as PROJJSON. When the frame has a ``BBOX_COLUMN`` (a
    ``polars.geo.BoxXYZ``), each column in that column's CRS also gets it as its ``covering``
    (the x and y fields: a GeoParquet covering has no z slot) and a ``bbox`` of the whole
    file. That file ``bbox`` is x and y only as well, on purpose: a footprint lies flat at its
    storey's elevation, which is often outside the mesh's ``zmin..zmax`` that the column
    holds, so the mesh's z range would not contain it. A column that ``bbox`` does not cover
    (in another CRS, or in a frame without ``bbox``) gets the x and y bounds of its own
    coordinates as the file ``bbox`` and no covering.

    Args:
        frame (pl.DataFrame): The frame about to be written, its geometry columns geopolars
            columns (``polars.geo.Wkb`` or a native type).

    Returns:
        dict[str, Any] | None: The metadata as a JSON-ready dict, or None when the frame has no
        geometry column.

    Raises:
        TypeError: If a geometry column is no geopolars geometry.
        ValueError: If a geometry column holds values that are not ISO WKB.
        ValueError: If a geometry column holds WKB that GeoParquet does not allow.
    """
    present = [name for name in GEOMETRY_COLUMNS if name in frame.columns]
    if not present:
        return None
    bbox = frame.schema.get(BBOX_COLUMN)
    covering = BBOX_COLUMN if isinstance(bbox, geo.BoxXYZ) else None
    columns: dict[str, Any] = {}
    for name in present:
        dtype = frame.schema[name]
        if not isinstance(dtype, (geo.Wkb, geo.datatypes.GeoArrowType)):
            raise TypeError(f"the geometry column {name!r} must be a geopolars geometry")
        label = crs_label(dtype)
        wkb = wkb_series(frame[name])
        column: dict[str, Any] = {
            "encoding": "WKB",
            "geometry_types": _wkb_geometry_types(wkb),
            "crs": None if label is None else _projjson(label),
        }
        if covering is not None and label == crs_label(bbox):
            fields = pl.col(covering).ext.storage().struct
            extent = frame.select(
                fields.field("xmin").min(),
                fields.field("ymin").min(),
                fields.field("xmax").max(),
                fields.field("ymax").max(),
            ).row(0)
            if None not in extent:
                column["bbox"] = [float(value) for value in extent]
            column["covering"] = {"bbox": {field: [covering, field] for field in _BBOX_FIELDS}}
        else:
            bounds = _wkb_bounds(wkb)
            if bounds is not None:
                column["bbox"] = bounds
        columns[name] = column
    return {"version": GEOPARQUET_VERSION, "primary_column": present[0], "columns": columns}


def write_geoparquet(file: str | Path | IO[bytes], frame: pl.DataFrame, **kwargs: Any) -> None:
    """Writes a frame with geopolars geometry columns as GeoParquet.

    The columns of ``GEOMETRY_COLUMNS`` are written as ISO WKB, which every GeoParquet reader
    takes, and the file metadata gets the ``geo`` entry of ``geo_metadata``. Use it for a frame
    that is no BIM DataFrame, such as the ``geog`` of models in different BIM CRSs stacked with
    ``polars.concat`` for a web map; a BIM DataFrame goes through ``bimpolars.write_parquet``,
    which marks the file as a model too.

    Args:
        file (str | Path | IO[bytes]): Where to write: a path or a binary file object.
        frame (pl.DataFrame): The frame.
        **kwargs (Any): Passed on to ``polars.DataFrame.write_parquet``. A ``metadata`` dict is
            written too, its ``geo`` entry replaced when the frame has a geometry column.
    """
    metadata = dict(kwargs.pop("metadata", None) or {})
    frame = frame.with_columns(
        geo.to_wkb(column).alias(column)
        for column in GEOMETRY_COLUMNS
        if isinstance(frame.schema.get(column), geo.datatypes.GeoArrowType)
    )
    entry = geo_metadata(frame)
    if entry is not None:
        metadata[GEO_METADATA_KEY] = json.dumps(entry)
    frame.write_parquet(file, metadata=metadata, **kwargs)


def _projjson(label: str) -> dict[str, Any]:
    """The PROJJSON of a dtype's CRS label, as GeoParquet takes it."""
    if label.startswith("{"):
        projjson: dict[str, Any] = json.loads(label)
        return copy.deepcopy(projjson)
    return resolve_crs(label)[1]


def _wkb_bounds(wkb: pl.Series) -> list[float] | None:
    """The x and y bounds ``[xmin, ymin, xmax, ymax]`` of a column of WKB geometries.

    None for a column without a non-empty geometry.
    """
    bounds = shapely.bounds(shapely.from_wkb(wkb.drop_nulls().to_numpy()))
    if len(bounds) == 0 or not np.isfinite(bounds[:, 0]).any():
        return None
    low = np.nanmin(bounds[:, :2], axis=0)
    high = np.nanmax(bounds[:, 2:], axis=0)
    return [float(value) for value in (*low, *high)]


def _wkb_geometry_types(wkb: pl.Series) -> list[str]:
    """The GeoParquet ``geometry_types`` of a column of ISO WKB values.

    Only the type codes are read, not the coordinates. GeoParquet's ``WKB`` encoding is ISO
    WKB (``1003`` for a Polygon Z), so extended WKB, with the Z, M or SRID flag of PostGIS in
    the type code, is refused rather than described as ISO.

    Args:
        wkb (pl.Series): A Binary Series of WKB geometries; nulls are skipped.

    Returns:
        list[str]: The names of the geometry types present, such as ``["Polygon Z", "MultiPolygon
        Z"]``, in the order of their type codes; empty for a column without values.

    Raises:
        ValueError: If a value is not WKB, or is extended WKB.
        ValueError: If a value has M coordinates, which GeoParquet does not allow.
    """
    values = wkb.drop_nulls()
    if values.is_empty():
        return []
    header = pl.DataFrame({"wkb": values}).select(
        order=pl.col("wkb").bin.slice(0, 1),
        little=pl.col("wkb").bin.slice(1, 4).bin.reinterpret(dtype=pl.UInt32, endianness="little"),
        big=pl.col("wkb").bin.slice(1, 4).bin.reinterpret(dtype=pl.UInt32, endianness="big"),
    )
    if header["order"].null_count() or not header["order"].is_in([b"\x00", b"\x01"]).all():
        raise ValueError("the geometry column holds values that are not WKB")
    codes = header.select(
        code=pl.when(pl.col("order") == b"\x01").then(pl.col("little")).otherwise(pl.col("big"))
    )["code"]
    names: dict[int, str] = {}
    for code in sorted(int(code) for code in codes.unique()):
        names[code] = _type_name(code)
    return list(dict.fromkeys(names.values()))


def _type_name(code: int) -> str:
    """The GeoParquet name of an ISO WKB geometry type code."""
    if code & _EWKB_FLAGS:
        raise ValueError(
            f"geometry type code {code:#x} is extended WKB; GeoParquet takes ISO WKB only"
        )
    dimension, base = divmod(code, 1000)
    if base not in _WKB_TYPES or dimension > 3:
        raise ValueError(f"unknown WKB geometry type code {code}")
    if dimension >= 2:
        raise ValueError("GeoParquet does not allow geometries with M coordinates")
    return _WKB_TYPES[base] + (" Z" if dimension == 1 else "")
