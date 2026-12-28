"""The BimDataFrame: a geopolars DataFrame of BIM elements, the BIM CRS in its geometry dtypes."""

from __future__ import annotations

import functools
import importlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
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
    wkt_of,
)
from bimpolars.geoparquet import GEOMETRY_COLUMNS, write_geoparquet
from bimpolars.mesh import LAYOUT_3_MESH_DTYPE, layout_3_meshes

# re-exported: the text the geometry dtypes hold, and the mesh dtype with its storage
__all__ = ["MATERIAL_DTYPE", "MESH_DTYPE", "PRIMITIVE_DTYPE", "Mesh", "crs_text"]

CRS_COLUMN = "bim_crs"
"""The column in which bimpolars kept the BIM CRS of every row before geopolars (#51).

A frame or a Parquet file of layout 2 that has it gets its CRS from it, as the label of its
geometry columns, and loses the column: bimpolars reads it and never writes it.
"""

METADATA_KEY = "bimpolars"
"""The Parquet file metadata key under which a BimDataFrame stores its layout version."""

METADATA_VERSION = 4
"""The layout version of the JSON under ``METADATA_KEY``.

Version 4 stores ``mesh`` as a ``bimpolars.Mesh``, glTF-shaped, and repeats the CRS of every
``Mesh`` column under ``columns``, the way GeoParquet 1.1 does for its geometry columns:
``{"version": 4, "columns": {"mesh": {"crs": <PROJJSON>}}}``, for readers that do not know the
extension type. Version 3 kept the CRS in the dtypes of the geopolars columns only, and its
``mesh`` as flat vertices, faces and styles. Version 2 kept the CRS in the ``CRS_COLUMN``
column, and version 1 in the metadata, as ``{"version": 1, "crs": <PROJJSON>}``.
``read_parquet`` reads all four, and turns the ``mesh`` of the older ones into a ``Mesh``.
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
    "name",
    "class",
    "properties",
    "container",
    "elevation",
    "native_geom",
    "mesh",
    "bbox",
)
"""The columns every reader fills, in order."""

_WKT_LENGTH = 60
"""How many characters of a geometry's WKT a display shows."""

ConcatMethod = Literal["vertical", "vertical_relaxed", "diagonal", "diagonal_relaxed"]
"""The ``how`` of ``concat``: the polars concat strategies that stack rows."""


class BimDataFrame:
    """BIM elements: a geopolars DataFrame whose geometry columns carry the BIM CRS.

    The frame has one row per element, with or without geometry. The columns the readers fill
    are listed in ``MODEL_COLUMNS``. ``bbox`` is a ``geopolars.BoxXYZ`` whose dtype names the
    BIM CRS, and so are the dtypes of the simple-feature columns of ``bimpolars.simple_features``
    (``footprint``, a ``geopolars.MultiPolygonXYZ``, and ``lightbim``, a ``geopolars.Wkb``).
    ``mesh`` is a ``bimpolars.Mesh``, an extension type of bimpolars' own whose dtype names the
    BIM CRS the same way. ``geog`` is always OGC:CRS84h. ``native_geom`` and ``elevation`` have
    no type of their own and are in the BIM CRS of the others. Fresh from a reader the BIM CRS
    is a plain engineering CRS (``bimpolars.engineering_crs``), and after ``bimpolars.set_crs``
    a georeferenced one; either way it is PROJJSON text in the dtype
    (``bimpolars.crs.crs_text``), so it travels with the rows through every polars operation,
    an empty frame included. One frame has one BIM CRS: ``concat`` refuses models in different
    CRSs.

    Polars methods work on the BimDataFrame itself: ``bdf.filter(...)``, ``bdf["id"]``,
    ``"id" in bdf`` and ``pl.DataFrame(bdf)`` go to ``frame``, and a result that is a
    DataFrame with a geometry column in a BIM CRS comes back as a BimDataFrame. A polars method
    that takes a function (``pipe``, a ``group_by`` loop) hands it the plain frame, which the
    bimpolars functions take as well.

    Args:
        frame (pl.DataFrame): The elements, one row each. Its geometry columns are geopolars
            columns, or what bimpolars kept before geopolars: ISO WKB in ``Binary`` columns,
            ``bbox`` as a plain ``BBOX_DTYPE`` Struct and the CRS in a ``bim_crs`` column.
        crs (CRSLike | None): The BIM CRS, in any form: PROJJSON (see
            ``bimpolars.engineering_crs``), a ``pyproj.CRS``, or user input such as
            ``"EPSG:7415"``. It labels the geometry columns that name no CRS; a column that
            names one must be in it already (``bimpolars.set_crs`` replaces a CRS). Needed when
            no geometry column names a CRS.

    Attributes:
        frame (pl.DataFrame): The elements, one row each.
        crs (pyproj.CRS): The BIM CRS as a ``pyproj.CRS``, like ``GeoDataFrame.crs``.
        projjson (dict[str, Any]): The BIM CRS as a PROJJSON dict.

    Raises:
        TypeError: If ``frame`` is not a polars DataFrame.
        TypeError: If a geometry column is neither its geopolars type nor WKB or a Struct.
        ValueError: If the frame has no ``bbox``, ``footprint`` or ``lightbim`` column for the CRS.
        ValueError: If no geometry column names a CRS and ``crs`` is not given.
        ValueError: If the geometry columns name different CRSs, or ``crs`` differs from theirs.
        ValueError: If a ``bim_crs`` column holds several CRSs, or nulls.
        ValueError: If the CRS is not one pyproj can read, or PROJJSON without a ``type``.
    """

    __slots__ = ("_frame",)

    def __init__(self, frame: pl.DataFrame, crs: CRSLike | None = None) -> None:
        if not isinstance(frame, pl.DataFrame):
            raise TypeError(f"frame must be a polars DataFrame, not {type(frame).__name__}")
        given = None if crs is None else crs_text(_as_projjson(crs))
        self._frame = _model_frame(frame, given)

    @property
    def frame(self) -> pl.DataFrame:
        """The elements, one row each: a polars DataFrame with geopolars geometry columns."""
        return self._frame

    @property
    def crs(self) -> pyproj.CRS:
        """The BIM CRS as a ``pyproj.CRS``: the CRS the geometry dtypes name, read on every call.

        An in-place polars method (``bdf.extend(...)``) changes the CRS with the columns.

        Raises:
            ValueError: If the geometry columns lost their CRS or name different ones.
        """
        return _crs_of(self._crs_text())

    @property
    def projjson(self) -> dict[str, Any]:
        """The BIM CRS as PROJJSON, parsed from the geometry dtypes.

        Raises:
            ValueError: As ``crs`` raises it.
        """
        return _projjson_of(self._crs_text())

    def _crs_text(self) -> str:
        """The CRS text the geometry columns in the BIM CRS name."""
        return bim_crs_text(self._frame)

    def __len__(self) -> int:
        return len(self._frame)

    def __contains__(self, key: object) -> bool:
        """Whether ``frame`` has a column of that name, as ``key in frame`` says."""
        return key in self._frame.columns

    def __iter__(self) -> Iterator[pl.Series]:
        """The columns of ``frame`` as Series, as a polars DataFrame iterates."""
        return iter(self._frame)

    def __getattr__(self, name: str) -> Any:
        """Hands polars attributes and methods through to ``frame``.

        A result that is a DataFrame with a geometry column in a BIM CRS (``bbox``,
        ``footprint`` or ``lightbim`` as a geopolars column) comes back as a BimDataFrame;
        anything else as it is: a Series, a scalar, a frame without those columns or one in
        which they became something else (counts from ``null_count``, text from
        ``describe``). BimDataFrame arguments go in as their frames, so
        ``bdf.join(other, on="id")`` works. A method that changes the frame in place changes
        this BimDataFrame's frame.
        """
        if name.startswith("_"):  # copy and pickle look these up before _frame is set
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        attribute = getattr(self._frame, name)
        if not callable(attribute):
            return _wrap(attribute)

        @functools.wraps(attribute)
        def method(*args: Any, **kwargs: Any) -> Any:
            args = tuple(_unwrap(arg) for arg in args)
            kwargs = {key: _unwrap(value) for key, value in kwargs.items()}
            return _wrap(attribute(*args, **kwargs))

        return method

    def __getitem__(self, key: Any) -> Any:
        """Indexes ``frame``: ``bdf["id"]`` is the Series, ``bdf[:10]`` a BimDataFrame."""
        return _wrap(self._frame[key])

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *dir(self._frame)})

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        """The Arrow PyCapsule stream of ``frame``, for ``pl.DataFrame(bdf)`` and DuckDB."""
        return self._frame.__arrow_c_stream__(requested_schema)

    def __narwhals_dataframe__(self) -> object:
        """The narwhals frame of ``frame``, so that ``mo.ui.table(bdf)`` takes the model.

        marimo makes a table of anything narwhals reads, as altair and plotly chart it. A
        wrapper has no public way to hand narwhals its native frame, so this returns the
        compliant frame of ``narwhals.from_native(frame)``, a private attribute that
        ``test_narwhals_and_marimo_tables_read_the_frame`` pins.
        """
        nw = importlib.import_module("narwhals")  # only narwhals calls this, so it is there
        return nw.from_native(self._frame)._compliant_frame

    def __repr__(self) -> str:
        return f"BimDataFrame({len(self)} rows, crs={_label(self._frame)})\n{self._frame!r}"

    def _repr_html_(self) -> str:
        return f"<p><b>BimDataFrame</b>: crs {_label(self._frame)}</p>{self._frame._repr_html_()}"

    def _display_(self) -> object:
        """What marimo shows: the CRS name above an interactive table of the frame.

        The table shows the geometry columns as the start of their WKT. Only the display
        changes: the values stay geopolars geometries, so a selection wraps again.
        """
        mo = importlib.import_module("marimo")  # only marimo calls this, so it is there
        header = mo.md(f"**BimDataFrame**: crs {_label(self._frame)}")
        table = mo.ui.table(self._frame, format_mapping=_display_formats(self._frame))
        return mo.vstack([header, table])

    def with_frame(self, frame: pl.DataFrame) -> BimDataFrame:
        """Wraps another frame, in this model's CRS when its geometry names none.

        A frame whose geometry columns kept their CRS (a filtered or joined one) is in that
        CRS; geometry columns without one (built from scratch, or WKB) get this model's.

        Args:
            frame (pl.DataFrame): The new elements, with a ``bbox``, ``footprint`` or
                ``lightbim`` column.

        Returns:
            BimDataFrame: A BimDataFrame of ``frame``.

        Raises:
            ValueError: As ``BimDataFrame`` raises it, for a frame without those columns.
        """
        if _wrap(frame) is not frame:
            return BimDataFrame(frame)
        return BimDataFrame(frame, self.projjson)

    def equals(self, other: object) -> bool:
        """Whether another BimDataFrame has the same frame, the CRS of its columns included.

        Args:
            other (object): Anything; only a BimDataFrame can be equal.

        Returns:
            bool: True if the frames are equal, nulls included.
        """
        if not isinstance(other, BimDataFrame):
            return False
        return self._frame.equals(other._frame)

    def write_parquet(self, file: str | Path | IO[bytes], **kwargs: Any) -> None:
        """Writes the frame to (Geo)Parquet, the CRS of every geometry column included.

        The file metadata gets a ``METADATA_KEY`` entry with the layout version and the CRS of
        the ``mesh`` column, ``{"version": 4, "columns": {"mesh": {"crs": <PROJJSON>}}}``
        (``METADATA_VERSION``). ``mesh`` keeps its ``bimpolars.Mesh`` type in the file, as an
        Arrow extension type. The geometry columns are written by
        ``bimpolars.geoparquet.write_geoparquet``: ``footprint``, ``lightbim`` and ``geog``
        as ISO WKB (``geopolars.Wkb`` with their CRS), which every GeoParquet reader takes,
        ``bbox`` as its ``geopolars.BoxXYZ``. ``read_parquet`` reads them back as the
        geopolars types they had, and every other column with its dtype.

        A frame with a geometry column of ``bimpolars.geoparquet.GEOMETRY_COLUMNS`` is
        written as GeoParquet: the file metadata also gets the ``geo`` entry of
        ``bimpolars.geoparquet.geo_metadata``, with the first such column as the primary
        geometry (``geog`` in OGC:CRS84h, from ``bimpolars.geobim.with_geog``, before
        ``footprint`` in the BIM CRS, from ``bimpolars.simple_features``), each with its CRS
        as PROJJSON, and ``bbox`` named as the covering of the columns in the BIM CRS (the x
        and y fields each footprint lies within), so that GeoParquet readers find the
        footprints with their CRS and skip row groups for a spatial filter. bimpolars writes
        that entry itself, so leave polars' own GeoParquet writer
        (``POLARS_GEOPARQUET_WRITE``) off.

        Args:
            file (str | Path | IO[bytes]): Where to write: a path or a binary file object.
            **kwargs (Any): Passed on to ``polars.DataFrame.write_parquet``. A ``metadata`` dict
                is written too, except that its ``METADATA_KEY`` entry is replaced by the
                one described above, and its ``geo`` entry too when the frame has a geometry
                column.
        """
        metadata = dict(kwargs.pop("metadata", None) or {})
        columns = {
            name: {"crs": json.loads(label)}
            for name, dtype in self._frame.schema.items()
            if isinstance(dtype, Mesh) and (label := crs_label(dtype)) is not None
        }
        entry: dict[str, Any] = {"version": METADATA_VERSION}
        if columns:
            entry["columns"] = columns
        metadata[METADATA_KEY] = json.dumps(entry)
        write_geoparquet(file, self._frame, metadata=metadata, **kwargs)

    @classmethod
    def read_parquet(cls, source: str | Path | IO[bytes]) -> BimDataFrame:
        """Reads a Parquet file that ``write_parquet`` wrote.

        A file of layout 3 or 4 has the CRS in the dtypes of its geometry columns, which also
        holds for one that polars wrote from ``frame``. A file of layout 2 has a ``bim_crs``
        column, and one of layout 1 the CRS in its ``METADATA_KEY`` entry; both get the CRS
        on their geometry columns. The ``mesh`` of a file of layout 1 to 3 (flat vertices,
        faces and styles) becomes a ``bimpolars.Mesh``.

        Args:
            source (str | Path | IO[bytes]): The path or binary file object to read.

        Returns:
            BimDataFrame: The BimDataFrame, its geometry columns as geopolars columns.

        Raises:
            ValueError: If its metadata has a layout this version does not read.
            ValueError: As ``BimDataFrame`` raises it, for a file whose geometry names no CRS.
        """
        raw = pl.read_parquet_metadata(source).get(METADATA_KEY)
        metadata = json.loads(raw) if raw is not None else {}
        version = metadata.get("version")
        if raw is not None and version not in (1, 2, 3, METADATA_VERSION):
            raise ValueError(
                f"the {METADATA_KEY!r} metadata has layout version {version!r}; this version "
                f"of bimpolars reads 1 to {METADATA_VERSION}"
            )
        if hasattr(source, "seek"):
            source.seek(0)
        frame = pl.read_parquet(source)
        frame = frame.with_columns(
            geo.from_wkb(column, GEOMETRY_TYPES[column]).alias(column)
            for column in GEOMETRY_COLUMNS
            if isinstance(frame.schema.get(column), geo.Wkb)
            and GEOMETRY_TYPES[column] is not geo.Wkb
        )
        legacy = None
        if MESH_COLUMN in frame.columns and frame.schema[MESH_COLUMN] == LAYOUT_3_MESH_DTYPE:
            legacy = frame.get_column_index(MESH_COLUMN), frame[MESH_COLUMN]
            frame = frame.drop(MESH_COLUMN)
        bdf = cls(frame, metadata["crs"]) if version == 1 else cls(frame)
        if legacy is None:
            return bdf
        # the bbox of the converted meshes replaces the file's, so that it still covers them
        index, meshes = legacy
        text = bdf._crs_text()
        converted = layout_3_meshes(meshes, unit=_linear_unit(bdf.projjson).conversion_factor)
        replaced = bdf._frame.clone().insert_column(index, converted[MESH_COLUMN])  # in place
        if BBOX_COLUMN in replaced.columns:
            replaced = replaced.with_columns(converted[BBOX_COLUMN])
        return cls(with_bim_crs(replaced, text))


def read_parquet(source: str | Path | IO[bytes]) -> BimDataFrame:
    """Reads a BimDataFrame from Parquet; see ``BimDataFrame.read_parquet``.

    Args:
        source (str | Path | IO[bytes]): The path or binary file object to read.

    Returns:
        BimDataFrame: The BimDataFrame, its geometry columns as geopolars columns.
    """
    return BimDataFrame.read_parquet(source)


def concat(
    bdfs: Iterable[BimDataFrame | pl.DataFrame], *, how: ConcatMethod = "vertical"
) -> BimDataFrame:
    """Stacks models in one BIM CRS into one BimDataFrame, like ``pl.concat``.

    A geopolars column has one CRS, so the models must share theirs. Models whose CRSs pyproj
    reads as exactly the same, written differently, stack in the CRS of the first. Move models
    in different CRSs into one first, with ``bimpolars.to_crs``, or declare the one they
    share with ``bimpolars.set_crs``.

    Args:
        bdfs (Iterable[BimDataFrame | pl.DataFrame]): The models: BimDataFrames, or polars
            DataFrames that ``BimDataFrame`` takes.
        how (ConcatMethod): How the columns line up, as for ``pl.concat``: ``"vertical"`` needs the
            same columns, ``"diagonal"`` fills the missing ones with nulls, and the ``_relaxed``
            variants cast to a common dtype.

    Returns:
        BimDataFrame: The rows of every model, in order, in the CRS of the first.

    Raises:
        TypeError: If an item is neither a BimDataFrame nor a polars DataFrame.
        ValueError: If there are no models.
        ValueError: If the models are in different CRSs.
    """
    models: list[BimDataFrame] = []
    for bdf in bdfs:
        if isinstance(bdf, BimDataFrame):
            models.append(bdf)
        elif isinstance(bdf, pl.DataFrame):
            models.append(BimDataFrame(bdf))
        else:
            raise TypeError(f"concat stacks BimDataFrames, not {type(bdf).__name__}")
    if not models:
        raise ValueError("concat needs at least one BimDataFrame")
    text = models[0]._crs_text()
    frames = [models[0].frame]
    for model in models[1:]:
        other = model._crs_text()
        if other != text and not _crs_of(other).is_exact_same(_crs_of(text)):
            names = ", ".join(repr(_name(t)) for t in dict.fromkeys(m._crs_text() for m in models))
            raise ValueError(
                f"concat stacks models in one BIM CRS, and these are in {names}: move them into "
                "one with bimpolars.to_crs, or declare the one they share with bimpolars.set_crs"
            )
        frames.append(with_bim_crs(model.frame, text))
    return BimDataFrame(pl.concat(frames, how=how))


def as_bim_dataframe(bdf: BimDataFrame | pl.DataFrame) -> BimDataFrame:
    """A model as a BimDataFrame, for the functions that take either.

    Args:
        bdf (BimDataFrame | pl.DataFrame): A BimDataFrame, or a polars DataFrame that
            ``BimDataFrame`` takes (one that a polars method such as ``pipe`` or a ``group_by``
            loop handed out).

    Returns:
        BimDataFrame: ``bdf`` itself, or the frame as a BimDataFrame.

    Raises:
        TypeError: As ``BimDataFrame`` raises it, for anything else.
        ValueError: As ``BimDataFrame`` raises it, for a frame whose geometry names no CRS.
    """
    return bdf if isinstance(bdf, BimDataFrame) else BimDataFrame(bdf)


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


def _model_frame(frame: pl.DataFrame, given: str | None) -> pl.DataFrame:
    """The frame of a BimDataFrame: geopolars geometry columns, all labelled with one BIM CRS."""
    legacy = None
    if CRS_COLUMN in frame.columns:
        legacy = _legacy_crs(frame[CRS_COLUMN])
        frame = frame.drop(CRS_COLUMN)
    present = [column for column in BIM_CRS_COLUMNS if column in frame.columns]
    if not present:
        raise ValueError(
            "a BimDataFrame keeps its BIM CRS in the dtype of its bbox, footprint, lightbim or "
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
            "no geometry column of the frame names a CRS: pass the BIM CRS, "
            "BimDataFrame(frame, crs)"
        )
    target_crs = _crs_of(target)
    for text in named[1:]:
        if text != target and not _crs_of(text).is_exact_same(target_crs):
            raise ValueError(
                "the geometry columns of the frame name different CRSs: "
                + ", ".join(repr(_name(text)) for text in named)
                + "; a BimDataFrame has one BIM CRS"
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


def bim_crs_text(frame: pl.DataFrame) -> str:
    """The BIM CRS of a frame as the text its geometry dtypes hold.

    Args:
        frame (pl.DataFrame): The frame of a BimDataFrame.

    Returns:
        str: The CRS text (``bimpolars.crs.crs_text``) of ``bbox``, ``footprint``, ``lightbim``
        and ``mesh``.

    Raises:
        ValueError: If those columns are missing, name no CRS or name different ones.
    """
    labels = {
        column: crs_label(frame.schema[column])
        for column in BIM_CRS_COLUMNS
        if column in frame.columns
    }
    texts = set(labels.values())
    if not labels or None in texts:
        raise ValueError(
            "the BimDataFrame lost the CRS of its geometry columns to an in-place polars "
            "method, such as drop_in_place"
        )
    if len(texts) > 1:
        raise ValueError(
            "the geometry columns of the BimDataFrame name different CRSs: "
            + ", ".join(f"{column} {_name(text)!r}" for column, text in labels.items() if text)
        )
    text: str = texts.pop()  # type: ignore[assignment]
    return text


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
            f"the frame's {CRS_COLUMN} column holds {names or 'no CRS'}{nulls}; a BimDataFrame "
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


def _wrap(value: Any) -> Any:
    """A DataFrame with a geometry column in a BIM CRS as a BimDataFrame; anything else as it is.

    Only a column of its own geopolars type with a CRS counts: polars keeps the dtype through
    the methods that keep the column a geometry (``filter``, ``join``, ``with_columns``), and
    gives another to the ones that turn it into something else (``null_count``, ``describe``,
    ``geopolars.to_wkt``).
    """
    if isinstance(value, pl.DataFrame) and any(
        isinstance(value.schema.get(column), GEOMETRY_TYPES[column])
        and crs_label(value.schema[column])
        for column in BIM_CRS_COLUMNS
    ):
        return BimDataFrame(value)
    return value


def _unwrap(value: Any) -> Any:
    """The frame of a BimDataFrame, for a polars method that takes a DataFrame."""
    return value.frame if isinstance(value, BimDataFrame) else value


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


def _display_formats(frame: pl.DataFrame) -> dict[str, Callable[[Any], str | None]]:
    """The ``format_mapping`` of marimo's table: the geometry columns as WKT."""
    formats: dict[str, Callable[[Any], str | None]] = {}
    for name in GEOMETRY_COLUMNS:
        if is_geometry(frame.schema.get(name)):
            # geog is in degrees, where the seventh decimal is about a centimetre
            precision = 7 if name == GEOG_COLUMN else 3
            formats[name] = functools.partial(wkt_of, precision=precision, length=_WKT_LENGTH)
    return formats


def _label(frame: pl.DataFrame) -> str:
    """The BIM CRS of a frame as a display shows it: its name, or what went wrong."""
    try:
        return repr(_name(bim_crs_text(frame)))
    except ValueError as error:
        return f"({error})"
