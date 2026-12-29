"""BIM DataFrames: polars DataFrames of building elements, one BIM CRS in their geometry dtypes."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO, Any, Literal

import geopolars as geo
import polars as pl
import pyproj

from bimpolars.crs import CRSLike, _linear_unit, crs_text, resolve_crs
from bimpolars.geometry import (
    BBOX_COLUMN,
    BIM_CRS_COLUMNS,
    GEOG_COLUMN,
    GEOG_CRS,
    GEOMETRY_TYPES,
    MATERIAL_DTYPE,
    MESH_COLUMN,
    MESH_DTYPE,
    PRIMITIVE_DTYPE,
    Mesh,
    crs_label,
    geometry_dtype,
    is_geometry,
    labelled,
)
from bimpolars.geoparquet import GEOMETRY_COLUMNS, write_geoparquet
from bimpolars.mesh import LAYOUT_3_MESH_DTYPE, layout_3_meshes
from bimpolars.properties import ELEVATION_KEY, NAME_KEY, layout_4_properties
from bimpolars.tree import PARENT_COLUMN

# re-exported: the text the geometry dtypes hold, and the mesh dtype with its storage
__all__ = ["MATERIAL_DTYPE", "MESH_DTYPE", "PRIMITIVE_DTYPE", "Mesh", "crs_text"]

CRS_COLUMN = "bim_crs"
"""The column in which bimpolars kept the BIM CRS of every row before geopolars (#51).

A frame or a Parquet file of layout 2 that has it gets its CRS from it, as the label of its
geometry columns, and loses the column: bimpolars reads it and never writes it.
"""

METADATA_KEY = "bimpolars"
"""The Parquet file metadata key under which ``write_parquet`` stores its layout version."""

METADATA_VERSION = 5
"""The layout version of the JSON under ``METADATA_KEY``.

Version 5 stores ``properties`` as a Map (``bimpolars.properties.PROPERTIES_DTYPE``) with the
element's name and a storey's elevation in it, and what an element is part of in ``parent_id``.
Up to version 4 ``properties`` was a Struct per property set, ``name`` and ``elevation`` were
columns, ``container`` held the storey, and ``footprint_ref`` the row a footprint lay at.
Version 4 stores ``mesh`` as a ``bimpolars.Mesh``, glTF-shaped, and repeats the CRS of every
``Mesh`` column under ``columns``, the way GeoParquet 1.1 does for its geometry columns:
``{"version": 5, "columns": {"mesh": {"crs": <PROJJSON>}}}``, for readers that do not know the
extension type. Version 3 kept the CRS in the dtypes of the geopolars columns only, and its
``mesh`` as flat vertices, faces and styles. Version 2 kept the CRS in the ``CRS_COLUMN``
column, and version 1 in the metadata, as ``{"version": 1, "crs": <PROJJSON>}``.
``read_parquet`` reads all five, and turns the columns of the older ones into those of version 5.
"""

BBOX_DTYPE = pl.Struct(
    {name: pl.Float64 for name in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")}
)
"""The storage of the ``bbox`` column: the axis-aligned bounds of a mesh, in model coordinates.

The column is a ``geopolars.BoxXYZ`` over this Struct, labelled with the BIM CRS. polars'
``struct`` methods refuse the extension type, so read the bounds through its storage:
``pl.col("bbox").ext.storage().struct.field("xmin")``.
"""

SWEEP_DTYPE = pl.Struct(
    {
        "type": pl.String,
        "placement": pl.Array(pl.Float64, 16),
        "profile": pl.Binary,
        "profile_type": pl.String,
        "profile_name": pl.String,
        "depth": pl.Float64,
        "direction": pl.Array(pl.Float64, 3),
        "clipped": pl.Boolean,
    }
)
"""One swept solid of an element's native geometry, as a reader found it in the source.

``type`` names the solid (``IfcExtrudedAreaSolid``). ``placement`` is the row-major 4x4 matrix
from the sweep's own coordinates to the BIM CRS: the element's placement, the mapped item's
transformation and the solid's position composed. ``profile`` is the swept area in the sweep's
XY plane as a 2D ISO WKB Polygon (the profile's own position applied, voids as holes),
``profile_type`` and ``profile_name`` are the source's names for it, and ``depth`` and
``direction`` (a unit vector in the sweep's coordinates) are the extrusion. ``clipped`` is
True when the source cut the solid afterwards (a difference or intersection reduced to its
first operand), so that the sweep is bigger than the element; a union lists both operands.
The profile and the depth are in the sweep's own coordinates: ``bimpolars.geobim.to_crs``
moves a sweep by composing its affine matrix onto ``placement``, scale included.
"""

NATIVE_GEOM_DTYPE = pl.List(SWEEP_DTYPE)
"""The ``native_geom`` column once a reader fills it: the sweeps of an element's body that
it could read, in the source's order; null for a row whose body has none."""

MODEL_COLUMNS: tuple[str, ...] = (
    "id",
    "parent_id",
    "class",
    "properties",
    "native_geom",
    "mesh",
    "bbox",
)
"""The columns every reader fills, in order."""

ConcatMethod = Literal["vertical", "vertical_relaxed", "diagonal", "diagonal_relaxed"]
"""The ``how`` of ``concat``: the polars concat strategies that stack rows."""


def bim_crs(bimdf: pl.DataFrame) -> pyproj.CRS:
    """The BIM CRS of a DataFrame, like ``GeoDataFrame.crs``.

    A BIM DataFrame is a polars DataFrame of building elements, one per row, whose geometry
    columns carry one CRS, the BIM CRS, in their dtypes: ``bbox`` (a ``geopolars.BoxXYZ``),
    ``mesh`` (a ``bimpolars.Mesh``), and ``footprint`` and ``lightbim`` once
    ``bimpolars.simple_features`` added them. The columns the readers fill are listed in
    ``MODEL_COLUMNS``. ``geog`` is always OGC:CRS84h, and ``native_geom`` is in the
    BIM CRS of the others. The CRS is PROJJSON text in the dtypes
    (``bimpolars.crs.crs_text``), so it travels with the rows through every polars operation,
    an empty frame included. Every bimpolars function checks its frame the way this one does.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame.

    Returns:
        pyproj.CRS: The CRS its geometry dtypes name.

    Raises:
        TypeError: If ``bimdf`` is not a polars DataFrame.
        ValueError: If it has no ``bbox``, ``footprint``, ``lightbim`` or ``mesh`` column.
        ValueError: If those columns name no CRS (``bimpolars.set_crs`` labels them).
        ValueError: If those columns name different CRSs.
    """
    return _crs_of(bim_crs_text(bimdf))


def write_parquet(bimdf: pl.DataFrame, file: str | Path | IO[bytes], **kwargs: Any) -> None:
    """Writes a DataFrame to (Geo)Parquet, the CRS of every geometry column included.

    polars' own ``write_parquet`` keeps every dtype and its CRS too, so ``read_parquet`` and
    polars read either file back; this one also writes the metadata that other readers need.
    The file metadata gets a ``METADATA_KEY`` entry with the layout version and the CRS of
    the ``mesh`` column, ``{"version": 5, "columns": {"mesh": {"crs": <PROJJSON>}}}``
    (``METADATA_VERSION``). ``mesh`` keeps its ``bimpolars.Mesh`` type in the file, as an
    Arrow extension type. The geometry columns are written by
    ``bimpolars.geoparquet.write_geoparquet``: ``footprint``, ``lightbim`` and ``geog`` as ISO
    WKB (``geopolars.Wkb`` with their CRS), which every GeoParquet reader takes, ``bbox`` as
    its ``geopolars.BoxXYZ``. ``read_parquet`` reads them back as the geopolars types they
    had, and every other column with its dtype.

    A frame with a geometry column of ``bimpolars.geoparquet.GEOMETRY_COLUMNS`` is written as
    GeoParquet: the file metadata also gets the ``geo`` entry of
    ``bimpolars.geoparquet.geo_metadata``, with the first such column as the primary geometry
    (``geog`` in OGC:CRS84h, from ``bimpolars.with_geog``, before ``footprint`` in the BIM
    CRS, from ``bimpolars.simple_features``), each with its CRS as PROJJSON, and ``bbox`` named
    as the covering of the columns in the BIM CRS (the x and y fields each footprint lies
    within), so that GeoParquet readers (GDAL, QGIS, DuckDB) find the footprints with their CRS
    and skip row groups for a spatial filter. bimpolars writes that entry itself, so leave
    polars' own GeoParquet writer (``POLARS_GEOPARQUET_WRITE``) off.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame.
        file (str | Path | IO[bytes]): Where to write: a path or a binary file object.
        **kwargs (Any): Passed on to ``polars.DataFrame.write_parquet``. A ``metadata`` dict is
            written too, except that its ``METADATA_KEY`` entry is replaced by the one
            described above, and its ``geo`` entry too when the frame has a geometry column.

    Raises:
        TypeError: As ``bim_crs`` raises it.
        ValueError: As ``bim_crs`` raises it.
    """
    bim_crs_text(bimdf)
    metadata = dict(kwargs.pop("metadata", None) or {})
    columns = {
        name: {"crs": json.loads(label)}
        for name, dtype in bimdf.schema.items()
        if isinstance(dtype, Mesh) and (label := crs_label(dtype)) is not None
    }
    entry: dict[str, Any] = {"version": METADATA_VERSION}
    if columns:
        entry["columns"] = columns
    metadata[METADATA_KEY] = json.dumps(entry)
    write_geoparquet(file, bimdf, metadata=metadata, **kwargs)


def read_parquet(source: str | Path | IO[bytes]) -> pl.DataFrame:
    """Reads a DataFrame from a Parquet file that ``write_parquet`` or polars wrote.

    A file of layout 3 to 5 has the CRS in the dtypes of its geometry columns, which also
    holds for one that polars wrote. A file of layout 2 has a ``bim_crs`` column, and one of
    layout 1 the CRS in its ``METADATA_KEY`` entry; both get the CRS on their geometry
    columns. The ``mesh`` of a file of layout 1 to 3 (flat vertices, faces and styles) becomes
    a ``bimpolars.Mesh``, with a ``bbox`` that covers it. Of a file of layout 1 to 4, the
    ``properties`` Struct becomes a Map with the ``name`` and ``elevation`` in it, ``container``
    becomes ``parent_id``, and ``footprint_ref`` is left out.

    Args:
        source (str | Path | IO[bytes]): The path or binary file object to read.

    Returns:
        pl.DataFrame: The DataFrame, its geometry columns as geopolars columns.

    Raises:
        ValueError: If its metadata has a layout this version does not read.
        ValueError: As ``bim_crs`` raises it, for a file whose geometry names no CRS.
    """
    raw = pl.read_parquet_metadata(source).get(METADATA_KEY)
    metadata = json.loads(raw) if raw is not None else {}
    version = metadata.get("version")
    if raw is not None and version not in range(1, METADATA_VERSION + 1):
        raise ValueError(
            f"the {METADATA_KEY!r} metadata has layout version {version!r}; this version "
            f"of bimpolars reads 1 to {METADATA_VERSION}"
        )
    if hasattr(source, "seek"):
        source.seek(0)
    frame = pl.read_parquet(source)
    if (version or METADATA_VERSION) < 5 or isinstance(frame.schema.get("properties"), pl.Struct):
        frame = _layout_5_columns(frame)
    frame = frame.with_columns(
        geo.from_wkb(column, GEOMETRY_TYPES[column]).alias(column)
        for column in GEOMETRY_COLUMNS
        if isinstance(frame.schema.get(column), geo.Wkb) and GEOMETRY_TYPES[column] is not geo.Wkb
    )
    legacy = None
    if MESH_COLUMN in frame.columns and frame.schema[MESH_COLUMN] == LAYOUT_3_MESH_DTYPE:
        legacy = frame.get_column_index(MESH_COLUMN), frame[MESH_COLUMN]
        frame = frame.drop(MESH_COLUMN)
    bimdf = model_frame(frame, metadata["crs"] if version == 1 else None)
    if legacy is None:
        return bimdf
    # the bbox of the converted meshes replaces the file's, so that it still covers them
    index, meshes = legacy
    text = bim_crs_text(bimdf)
    unit = _linear_unit(_projjson_of(text)).conversion_factor
    converted = layout_3_meshes(meshes, unit=unit)
    replaced = bimdf.clone().insert_column(index, converted[MESH_COLUMN])  # in place
    if BBOX_COLUMN in replaced.columns:
        replaced = replaced.with_columns(converted[BBOX_COLUMN])
    return with_bim_crs(replaced, text)


def concat(bimdfs: Iterable[pl.DataFrame], *, how: ConcatMethod = "vertical") -> pl.DataFrame:
    """Stacks DataFrames in one BIM CRS into one, like ``pl.concat``.

    A geopolars column has one CRS, so the models must share theirs. ``pl.concat`` stacks
    models whose dtypes hold the same CRS text; this one also stacks models whose CRSs pyproj
    reads as exactly the same, written differently, in the CRS of the first. Move models in
    different CRSs into one first, with ``bimpolars.to_crs``, or declare the one they share
    with ``bimpolars.set_crs``.

    Args:
        bimdfs (Iterable[pl.DataFrame]): The models, each a BIM DataFrame.
        how (ConcatMethod): How the columns line up, as for ``pl.concat``: ``"vertical"`` needs the
            same columns, ``"diagonal"`` fills the missing ones with nulls, and the ``_relaxed``
            variants cast to a common dtype.

    Returns:
        pl.DataFrame: The rows of every model, in order, in the CRS of the first.

    Raises:
        TypeError: If an item is not a polars DataFrame.
        ValueError: If there are no models.
        ValueError: If the models are in different CRSs.
        ValueError: As ``bim_crs`` raises it, for a model whose geometry names no CRS.
    """
    models = list(bimdfs)
    if not models:
        raise ValueError("concat needs at least one DataFrame")
    texts = [bim_crs_text(model) for model in models]
    text = texts[0]
    for other in texts[1:]:
        if other != text and not _crs_of(other).is_exact_same(_crs_of(text)):
            names = ", ".join(repr(_name(t)) for t in dict.fromkeys(texts))
            raise ValueError(
                f"concat stacks models in one BIM CRS, and these are in {names}: move them into "
                "one with bimpolars.to_crs, or declare the one they share with bimpolars.set_crs"
            )
    return pl.concat([with_bim_crs(model, text) for model in models], how=how)


def with_bim_crs(frame: pl.DataFrame, crs: str) -> pl.DataFrame:
    """The frame with ``crs`` as the label of every geometry column in the BIM CRS.

    Only the label changes, as with ``bimpolars.set_crs``: no coordinate moves. ``geog`` keeps
    OGC:CRS84h.

    Args:
        frame (pl.DataFrame): The elements.
        crs (str): The CRS text (``bimpolars.crs.crs_text``).

    Returns:
        pl.DataFrame: The frame, its ``bbox``, ``footprint``, ``lightbim`` and ``mesh`` labelled
        ``crs``.
    """
    return frame.with_columns(
        labelled(frame, column, crs)
        for column in BIM_CRS_COLUMNS
        if column in frame.columns and frame.schema[column] != geometry_dtype(column, crs)
    )


def model_frame(frame: pl.DataFrame, crs: CRSLike | None = None) -> pl.DataFrame:
    """A frame as a BIM DataFrame, its geometry columns labelled with one BIM CRS.

    For the readers, which build ``mesh`` and ``bbox`` as plain Structs and give the CRS, and
    for Parquet files of every layout: layout 2 has the CRS in a ``bim_crs`` column, layout 1
    gives it, and an older file may have its geometry as WKB, which becomes its type. A column
    that names a CRS keeps it, and ``crs`` must agree with it.

    Args:
        frame (pl.DataFrame): The elements.
        crs (CRSLike | None): The BIM CRS for the geometry columns that name none.

    Returns:
        pl.DataFrame: The BIM DataFrame.

    Raises:
        ValueError: If no geometry column names a CRS and ``crs`` is not given.
        ValueError: If the geometry columns name different CRSs, or ``crs`` differs from theirs.
        ValueError: If a ``bim_crs`` column holds several CRSs, or nulls.
    """
    given = None if crs is None else crs_text(_as_projjson(crs))
    legacy = None
    if CRS_COLUMN in frame.columns:
        legacy = _legacy_crs(frame[CRS_COLUMN])
        frame = frame.drop(CRS_COLUMN)
    present = [column for column in BIM_CRS_COLUMNS if column in frame.columns]
    if not present:
        raise ValueError(
            "a BIM DataFrame keeps its BIM CRS in the dtype of its bbox, footprint, lightbim or "
            "mesh column, and the frame has none of them"
        )
    labels = {column: crs_label(frame.schema[column]) for column in present}
    named = list(dict.fromkeys(text for text in labels.values() if text is not None))
    if legacy is not None:
        named.append(legacy)
    # The frame's own label wins over the same CRS written another way, so nothing relabels
    target = named[0] if named else given
    if target is None:
        raise ValueError(
            "no geometry column of the frame names a CRS: label the frame with "
            "bimpolars.set_crs(frame, crs)"
        )
    target_crs = _crs_of(target)
    for text in named[1:]:
        if text != target and not _crs_of(text).is_exact_same(target_crs):
            raise ValueError(
                "the geometry columns of the frame name different CRSs: "
                + ", ".join(repr(_name(text)) for text in named)
                + "; a BIM DataFrame has one BIM CRS"
            )
    if given is not None and given != target and not _crs_of(given).is_exact_same(target_crs):
        raise ValueError(
            f"the frame's geometry is in the CRS {target_crs.name!r}, not {_name(given)!r}: "
            "use bimpolars.set_crs to replace it"
        )
    if not target.startswith("{"):
        target = crs_text(target_crs.to_json_dict())  # PROJJSON for GeoParquet
    frame = with_bim_crs(frame, target)
    if GEOG_COLUMN in frame.columns and not is_geometry(frame.schema[GEOG_COLUMN]):
        frame = frame.with_columns(labelled(frame, GEOG_COLUMN, GEOG_CRS))
    return frame


def bim_crs_text(bimdf: pl.DataFrame) -> str:
    """The BIM CRS of a DataFrame as the text its geometry dtypes hold; the check of ``bim_crs``.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame.

    Returns:
        str: The CRS text (``bimpolars.crs.crs_text``) of ``bbox``, ``footprint``, ``lightbim``
        and ``mesh``.

    Raises:
        TypeError: If ``bimdf`` is not a polars DataFrame.
        ValueError: If those columns are missing, name no CRS or name different ones.
    """
    if not isinstance(bimdf, pl.DataFrame):
        raise TypeError(f"a BIM DataFrame is a polars DataFrame, not {type(bimdf).__name__}")
    labels = {
        column: crs_label(bimdf.schema[column])
        for column in BIM_CRS_COLUMNS
        if column in bimdf.columns
    }
    if not labels:
        raise ValueError(
            "a BIM DataFrame keeps its BIM CRS in the dtype of its bbox, footprint, lightbim or "
            "mesh column, and the frame has none of them"
        )
    unlabelled = [column for column, text in labels.items() if text is None]
    if unlabelled:
        raise ValueError(
            f"the frame's {', '.join(unlabelled)} column names no CRS: label the frame with "
            "bimpolars.set_crs(frame, crs)"
        )
    texts = list(dict.fromkeys(labels.values()))
    if len(texts) > 1:
        raise ValueError(
            "the geometry columns of the frame name different CRSs: "
            + ", ".join(f"{column} {_name(text)!r}" for column, text in labels.items() if text)
            + "; a BIM DataFrame has one BIM CRS: move them into one with bimpolars.to_crs"
        )
    text: str = texts[0]  # type: ignore[assignment]
    return text


def bim_projjson(bimdf: pl.DataFrame) -> dict[str, Any]:
    """The BIM CRS of a DataFrame as PROJJSON, as its geometry dtypes hold it.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame.

    Returns:
        dict[str, Any]: The PROJJSON, parsed from the dtype without a round trip through pyproj.

    Raises:
        TypeError: As ``bim_crs_text`` raises it.
        ValueError: As ``bim_crs_text`` raises it.
    """
    return _projjson_of(bim_crs_text(bimdf))


def _layout_5_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """The frame of layout 1 to 4 with ``parent_id`` and ``properties`` as they are now."""
    if "properties" in frame.columns:
        own = [column for column in (NAME_KEY, ELEVATION_KEY) if column in frame.columns]
        properties = layout_4_properties(frame["properties"], frame.select(own))
        frame = frame.with_columns(properties).drop(own)
    frame = frame.drop("footprint_ref", strict=False)
    if "container" in frame.columns and PARENT_COLUMN not in frame.columns:
        frame = frame.rename({"container": PARENT_COLUMN})
    order = [column for column in MODEL_COLUMNS if column in frame.columns]
    return frame.select(*order, *(column for column in frame.columns if column not in order))


def _legacy_crs(column: pl.Series) -> str | None:
    """The one CRS of a ``bim_crs`` column of layout 2, None when it has no rows."""
    texts: list[str] = column.drop_nulls().unique(maintain_order=True).cast(pl.String).to_list()
    if not texts and not column.null_count():
        return None
    first = _crs_of(texts[0]) if texts else None
    if (
        first is None
        or column.null_count()
        or not all(_crs_of(text).is_exact_same(first) for text in texts[1:])
    ):
        names = ", ".join(repr(_name(text)) for text in texts)
        nulls = f" and {column.null_count()} nulls" if column.null_count() else ""
        raise ValueError(
            f"the frame's {CRS_COLUMN} column holds {names or 'no CRS'}{nulls}; a BIM DataFrame "
            f"has one BIM CRS: take the rows of one CRS first, for example with "
            f"group_by({CRS_COLUMN!r})"
        )
    return texts[0]


def _as_projjson(crs: CRSLike) -> dict[str, Any]:
    """The PROJJSON of a CRS in any form, the caller's own kept as written."""
    if isinstance(crs, Mapping):
        if "type" not in crs:
            raise ValueError("crs is not PROJJSON: it has no 'type'")
        # PROJJSON is kept as the caller wrote it, without a round trip through pyproj
        projjson: dict[str, Any] = json.loads(json.dumps(crs))
        return projjson
    return resolve_crs(crs)[1]


@functools.lru_cache(maxsize=64)
def _crs_of(text: str) -> pyproj.CRS:
    """The CRS of a geometry dtype's label, parsed once for every frame that holds it."""
    try:
        if text.startswith("{"):
            projjson = json.loads(text)
            if not isinstance(projjson, dict) or "type" not in projjson:
                raise ValueError("it is not a JSON object with a 'type'")
            return pyproj.CRS.from_json_dict(projjson)
        return pyproj.CRS.from_user_input(text)
    except (ValueError, pyproj.exceptions.CRSError) as error:
        start = text if len(text) <= 60 else f"{text[:60]}..."
        raise ValueError(f"pyproj cannot read the CRS {start!r}: {error}") from None


def _projjson_of(text: str) -> dict[str, Any]:
    """The PROJJSON of a geometry dtype's label."""
    if text.startswith("{"):
        projjson: dict[str, Any] = json.loads(text)
        return projjson
    return _crs_of(text).to_json_dict()


def _name(text: str) -> str:
    """The name of the CRS of a label, for a message."""
    return str(_crs_of(text).name)
