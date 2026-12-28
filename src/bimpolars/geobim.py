"""Georeferencing: the BIM CRS of a model, and moving a model to another CRS.

The BIM CRS is the CRS of a model's BIM geometry columns, named in the dtypes of its geopolars
columns (``bbox``, ``footprint``, ``lightbim``). Fresh from
a reader it is a plain engineering CRS: the model's own Cartesian coordinates. Georeferencing
says where that is on earth: ``georeferenced_bim_crs`` turns a site origin and a rotation
in a compound CRS of a projected and a vertical CRS, such as EPSG:7415 (RD New + NAP), into a
georeferenced BIM CRS that PROJ can transform, ``set_crs`` declares it as a model's CRS,
``to_crs`` moves the geometry columns to any CRS pyproj knows, and ``with_geog`` adds
the footprints in OGC:CRS84h next to the model's own, for GeoJSON and GeoParquet readers on
the web.
"""

from __future__ import annotations

import functools
import math
import os
import warnings
from typing import Any, Protocol

import numpy as np
import polars as pl
import pyproj
import pyproj.exceptions
import shapely
from pyproj.crs import CompoundCRS
from pyproj.transformer import TransformerGroup

from bimpolars.crs import (
    CRS84H,
    PROJJSON_SCHEMA,
    CRSLike,
    LinearUnit,
    _linear_unit,
    as_linear_unit,
    crs_text,
    resolve_crs,
    unit_projjson,
)
from bimpolars.features import _clamp_xy
from bimpolars.frame import (
    BBOX_DTYPE,
    CRS_COLUMN,
    NATIVE_GEOM_DTYPE,
    SWEEP_DTYPE,
    BimDataFrame,
    as_bim_dataframe,
    with_bim_crs,
)
from bimpolars.geometry import (
    BBOX_COLUMN,
    BIM_CRS_COLUMNS,
    FOOTPRINT_COLUMN,
    GEOG_COLUMN,
    GEOG_CRS,
    MESH_COLUMN,
    as_wkb,
    geometry_dtype,
    labelled,
)
from bimpolars.lightbim import QA_DTYPE
from bimpolars.mesh import mesh_arrays, placed_meshes

WKB_COLUMNS: tuple[str, ...] = tuple(
    column for column in BIM_CRS_COLUMNS if column not in (BBOX_COLUMN, MESH_COLUMN)
)
"""The simple-feature columns in the BIM CRS that ``to_crs`` moves, when present.

``footprint`` and ``lightbim``: ``geog``, the footprints in OGC:CRS84h of ``with_geog``,
never changes CRS, ``mesh`` moves through its matrices and ``bbox`` is recomputed.
"""

AFFINE_TOLERANCE = 1e-6
"""How far, in metres, a transformation may stray from an affine fit and still be affine."""

ELEMENT_TOLERANCE = 1e-3
"""How far, in metres, the matrix fitted for one element may stray before ``to_crs`` warns.

``to_crs`` fits one matrix per element when the transformation is not affine over the model
(a change of map projection, or to a geocentric CRS). A matrix moves, turns and scales but
cannot bend, and the bend of such a transformation grows with the square of the element's size:
fitted at its centre, the matrix of a 37 m slab moved to ECEF strays about 0.02 mm. Only an
element of a couple of hundred metres (a tunnel, a pipeline, a terrain as one row) strays
farther than this millimetre; ``to_crs`` keeps its matrix and warns.
"""

_PROBE_HALF_SIZE = 500.0
"""The least half size, in metres, of the cube the affine fit of ``to_crs`` probes."""

_PROBE_HALF_SIZE_DEGREES = 0.01
"""The same, in degrees, for a model stored in a geographic CRS: about a kilometre."""

_BBOX_FIELDS = ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
"""Warnings of this module point at the caller outside bimpolars."""


def georeferenced_bim_crs(
    compound_crs: CRSLike,
    easting: float,
    northing: float,
    orthometric_height: float,
    rotation: float,
    *,
    unit: LinearUnit | CRSLike | BimDataFrame,
    name: str = "Site",
) -> pyproj.CRS:
    """Places a BIM CRS on a compound CRS of a projected and a vertical CRS by a site origin.

    The site origin (0, 0, 0) lands on ``(easting, northing)`` in the projected CRS of
    ``compound_crs`` and on ``orthometric_height`` in its vertical CRS, and the model's y-axis
    points ``rotation`` degrees counterclockwise from grid north. The scale between model and
    map is not a parameter: it follows from ``unit`` and the units of ``compound_crs``.

    The result is a CompoundCRS of a DerivedProjectedCRS with an Affine parametric
    transformation (EPSG:9624) on the projected CRS and a DerivedVerticalCRS with a Vertical
    Offset (EPSG:9616) on the vertical CRS, with all three axes in ``unit``. In ISO 19111 terms
    it is not an EngineeringCRS: the two components of ``compound_crs`` are the base CRSs of
    its parts, which inherit their geodetic and vertical reference frames. PROJ applies a deriving
    conversion from the base to the derived CRS, so the affine parameters hold the inverse of
    the georeferencing (map to site), and the factor between the map unit and the site unit
    sits in the coefficients.

    Args:
        compound_crs (CRSLike): A compound CRS of a projected and a vertical CRS, such as
            ``"EPSG:7415"`` (RD New + NAP height).
        easting (float): Easting of the site origin, in the projected CRS's unit.
        northing (float): Northing of the site origin, in the projected CRS's unit.
        orthometric_height (float): Height of the site origin, in the vertical CRS's unit.
        rotation (float): The angle in degrees from grid north to the model's y-axis,
            counterclockwise positive; equally, from grid east to the model's x-axis. Grid north,
            not true north. For an IfcMapConversion it is ``degrees(atan2(XAxisOrdinate,
            XAxisAbscissa))``.
        unit (LinearUnit | CRSLike | BimDataFrame): The model's length unit: the model itself
            (``unit=bdf``), whose unit it copies, or any other unit ``bimpolars.crs.as_linear_unit``
            takes: a name from ``bimpolars.crs.LINEAR_UNITS``, a ``bimpolars.LinearUnit``, or a CRS.
        name (str): The site's name, used in the names of the CRS and its parts: the CRS is
            ``f"{name} georeferenced BIM CRS"``.

    Returns:
        pyproj.CRS: The georeferenced BIM CRS, for ``set_crs``.

    Raises:
        ValueError: If ``compound_crs`` is not a compound CRS of a projected and a vertical CRS.
        ValueError: If PROJ cannot derive a CRS from ``compound_crs``.
        ValueError: If ``unit`` is neither a unit nor a CRS with a linear unit.
    """
    parsed, _ = resolve_crs(compound_crs)
    components = parsed.sub_crs_list
    if len(components) != 2 or not components[0].is_projected or not components[1].is_vertical:
        kind = parsed.type_name
        if components:
            kind += " of a " + " and a ".join(part.type_name for part in components)
        raise ValueError(
            f"compound_crs must be a compound CRS of a projected and a vertical CRS, such as "
            f"EPSG:7415; {parsed.name!r} is a {kind}"
        )
    projected, vertical = components
    site_unit = unit_projjson(as_linear_unit(unit))
    map_unit = projected.axis_info[0].unit_conversion_factor  # metres per map unit
    height_axis = vertical.axis_info[0]
    theta = math.radians(rotation)
    k = map_unit / site_unit["conversion_factor"]  # map units to site units
    a1, a2 = k * math.cos(theta), k * math.sin(theta)
    b1, b2 = -k * math.sin(theta), k * math.cos(theta)
    a0 = -(a1 * easting + a2 * northing)
    b0 = -(b1 * easting + b2 * northing)

    def parameter(key: str, value: float, unit_json: dict[str, Any] | str) -> dict[str, Any]:
        return {"name": key, "value": float(value), "unit": unit_json}

    site_grid = {
        "type": "DerivedProjectedCRS",
        "name": f"{name} site grid",
        "base_crs": projected.to_json_dict(),
        "conversion": {
            "name": f"{name} georeferencing",
            "method": {
                "name": "Affine parametric transformation",
                "id": {"authority": "EPSG", "code": 9624},
            },
            "parameters": [
                parameter("A0", a0, site_unit),
                parameter("A1", a1, "unity"),
                parameter("A2", a2, "unity"),
                parameter("B0", b0, site_unit),
                parameter("B1", b1, "unity"),
                parameter("B2", b2, "unity"),
            ],
        },
        "coordinate_system": {
            "subtype": "Cartesian",
            "axis": [
                {
                    "name": "Site x",
                    "abbreviation": "x",
                    "direction": "unspecified",
                    "unit": site_unit,
                },
                {
                    "name": "Site y",
                    "abbreviation": "y",
                    "direction": "unspecified",
                    "unit": site_unit,
                },
            ],
        },
    }
    site_z = {
        "type": "DerivedVerticalCRS",
        "name": f"{name} site z",
        "base_crs": vertical.to_json_dict(),
        "conversion": {
            "name": f"{name} orthometric height",
            "method": {"name": "Vertical Offset", "id": {"authority": "EPSG", "code": 9616}},
            "parameters": [
                {
                    "name": "Vertical Offset",
                    "value": -float(orthometric_height),
                    "unit": unit_projjson(
                        LinearUnit(height_axis.unit_name, height_axis.unit_conversion_factor)
                    ),
                    "id": {"authority": "EPSG", "code": 8603},
                }
            ],
        },
        "coordinate_system": {
            "subtype": "vertical",
            "axis": [{"name": "Site z", "abbreviation": "z", "direction": "up", "unit": site_unit}],
        },
    }
    crs = {
        "$schema": PROJJSON_SCHEMA,
        "type": "CompoundCRS",
        "name": f"{name} georeferenced BIM CRS",
        "components": [site_grid, site_z],
    }
    try:
        return pyproj.CRS.from_json_dict(crs)
    except pyproj.exceptions.CRSError as error:
        raise ValueError(f"PROJ cannot build the georeferenced BIM CRS: {error}") from error


def set_crs(bdf: BimDataFrame | pl.DataFrame, crs: CRSLike) -> BimDataFrame:
    """Declares the CRS a model's coordinates are in, like ``GeoDataFrame.set_crs``.

    The geometry columns in the BIM CRS (``bbox``, ``footprint``, ``lightbim`` and ``mesh``)
    get ``crs`` as the label of their dtype, in place of the one they had, and keep their
    values: ``crs`` states what they are in. Use it with the CRS of ``georeferenced_bim_crs`` to
    georeference a model whose reader gave it a plain engineering CRS, with the same length
    unit.

    Args:
        bdf (BimDataFrame | pl.DataFrame): The model: a BimDataFrame, or a polars DataFrame that
            ``bimpolars.BimDataFrame`` takes, with or without a CRS.
        crs (CRSLike): The CRS: PROJJSON, a ``pyproj.CRS``, or user input such as ``"EPSG:7415"``.

    Returns:
        BimDataFrame: The same frame with ``crs`` as the CRS of its geometry columns, as
        PROJJSON text (see ``bimpolars.crs.crs_text``).

    Raises:
        ValueError: If pyproj cannot read ``crs``, or it does not have three axes.
        ValueError: If ``crs`` is geographic and the frame has a mesh.
        ValueError: As ``bimpolars.BimDataFrame`` raises it, for a frame without geometry columns.
    """
    parsed, projjson = resolve_crs(crs)
    _check_3d(parsed)
    frame = bdf.frame if isinstance(bdf, BimDataFrame) else bdf
    if parsed.is_geographic and MESH_COLUMN in frame.columns and frame[MESH_COLUMN].count():
        raise ValueError(
            f"a mesh cannot be in {parsed.name!r}: its matrices place metres, and no viewer "
            "draws a mesh in degrees"
        )
    if CRS_COLUMN in frame.columns:
        frame = frame.drop(CRS_COLUMN)
    return BimDataFrame(with_bim_crs(frame, crs_text(projjson)))


def to_crs(bdf: BimDataFrame | pl.DataFrame, crs: CRSLike) -> BimDataFrame:
    """Moves a model to another CRS, like ``GeoDataFrame.to_crs``.

    One pyproj transformation from the BIM CRS to ``crs`` moves every coordinate of the
    geometry columns together, and ``crs`` becomes the CRS of their dtypes: the ``mesh``, the
    columns of ``WKB_COLUMNS`` (``footprint`` and ``lightbim``), and ``elevation``, the level of
    each storey, taken at the plan centre of the model. ``bbox`` is recomputed from the moved
    meshes; a frame without a ``mesh`` column gets the axis-aligned bounds of the moved corners
    of each box instead, which still covers the moved geometry (loosely, under a rotation). The
    model's length unit becomes the target's: a model in millimetres moved to EPSG:7415 is in
    metres.

    A ``mesh`` moves through the matrix of each row, and keeps its positions, so that the
    shapes a model repeats stay equal. When the transformation is affine over the model (see
    ``affine_transformation``), its matrix is composed onto every row's. When it is not (a
    change of map projection, or to a geocentric CRS such as EPSG:4978), every element gets a
    matrix of its own, fitted to the transformation around it, and a warning counts the elements
    too large for that (``ELEMENT_TOLERANCE``). A mesh never goes to a geographic CRS: no
    viewer draws a mesh in degrees.

    ``native_geom``, the sweeps a reader placed in the BIM CRS
    (``bimpolars.NATIVE_GEOM_DTYPE``), survives only an affine transformation (to the
    ``compound_crs`` of a ``georeferenced_bim_crs``, for example): the matrix of
    ``affine_transformation`` is composed onto every sweep's ``placement``, scale
    included, so that the profile and the depth stay in the sweep's own coordinates. The
    column is nulled when the transformation is not affine within ``AFFINE_TOLERANCE``
    over the model's extent (and at least a kilometre), as it is to a geographic, geocentric
    or differently projected CRS. ``lightbim_qa.deviation``, a length, follows the change of
    unit the same way: it is scaled by the matrix's linear scale (the cube root of the
    determinant of its 3x3 part, exact for the similarity of a georeferenced BIM CRS), and
    nulled when the transformation is not affine.

    A model without rows comes back in ``crs``: it has no coordinates to move. A plain
    engineering CRS is not georeferenced, so pyproj knows no transformation from it:
    ``set_crs`` a georeferenced BIM CRS first.

    pyproj does the coordinate maths rather than ``geopolars.to_crs``: the PROJ that geopolars
    bundles reads no GeoTIFF grids (the NSGI grids of RDNAPTRANS2018 among them), and a direct
    transformation of a georeferenced BIM CRS meets the ordering issue of the next paragraph.

    The transformation from or to a derived CRS, such as the compound of
    ``georeferenced_bim_crs``, goes through its base CRS, so that PROJ's geodetic steps
    see heights in the base CRS's unit (see ``_transformer``). When the best
    transformation PROJ knows needs grids that are not installed (RDNAPTRANS2018 needs the
    NSGI grids), a ``UserWarning`` names them and PROJ falls back to a less accurate
    operation.

    Args:
        bdf (BimDataFrame | pl.DataFrame): The model, in a CRS pyproj can transform from: a
            georeferenced BIM CRS of ``georeferenced_bim_crs``, or any other georeferenced CRS. A
            polars DataFrame that ``bimpolars.BimDataFrame`` takes works too.
        crs (CRSLike): The target CRS: PROJJSON, a ``pyproj.CRS``, or user input such as
            ``"EPSG:7415"`` or ``"OGC:CRS84h"``. It must have three axes, so that the meshes
            keep one unit per axis: ``"EPSG:28992"`` is refused, ``"EPSG:7415"`` works.

    Returns:
        BimDataFrame: The model in ``crs``, with the geometry columns moved and labelled ``crs``.

    Raises:
        ValueError: If pyproj knows no transformation from the BIM CRS to ``crs``.
        ValueError: If ``crs`` does not have three axes, or a coordinate does not transform.
        ValueError: If ``crs`` is geographic and the frame has a mesh.
        TypeError: If ``native_geom`` is not ``NATIVE_GEOM_DTYPE`` and the transformation is affine.
        TypeError: If ``lightbim_qa`` is not ``bimpolars.lightbim.QA_DTYPE``.
    """
    bdf = as_bim_dataframe(bdf)
    if not len(bdf):
        parsed, projjson = resolve_crs(crs)
        _check_3d(parsed)
        return BimDataFrame(with_bim_crs(bdf.frame, crs_text(projjson)))
    transformer, source, target, projjson = _prepare(bdf, crs)
    frame = as_wkb(bdf.frame)
    columns: list[pl.Series] = []
    bbox: pl.Series | None = None
    matrix: np.ndarray[Any, np.dtype[np.float64]] | None = None
    if {"mesh", "native_geom", "lightbim_qa"} & set(frame.columns):
        matrix = _affine_matrix(transformer, source, target, frame)
    if "mesh" in frame.columns:
        mesh, bbox = _transform_meshes(frame["mesh"], transformer, source, target, matrix)
        columns.append(mesh)
        if "bbox" in frame.columns:
            columns.append(bbox)
    elif "bbox" in frame.columns:
        bbox = _transform_bboxes(frame["bbox"], transformer)
        columns.append(bbox)
    if "elevation" in frame.columns:
        columns.append(_transform_elevations(frame, transformer))
    for name in WKB_COLUMNS:
        if name in frame.columns:
            moved = _transform_wkb(frame[name], transformer)
            if bbox is not None and "bbox" in frame.columns:
                moved = _clamp_to_bbox(moved, bbox)
            columns.append(moved)
    if "native_geom" in frame.columns:
        if matrix is None:
            columns.append(pl.Series("native_geom", [None] * len(frame), dtype=pl.Null))
        elif frame.schema["native_geom"] == NATIVE_GEOM_DTYPE:
            columns.append(_place_sweeps(frame["native_geom"], matrix))
        elif frame.schema["native_geom"] != pl.Null:
            raise TypeError(
                f"native_geom has the dtype {frame.schema['native_geom']}, not "
                "bimpolars.NATIVE_GEOM_DTYPE, so to_crs cannot place it"
            )
    if "lightbim_qa" in frame.columns:
        columns.append(_scale_deviations(frame["lightbim_qa"], matrix))
    result = frame.with_columns(columns)
    if GEOG_COLUMN in result.columns:
        result = result.with_columns(labelled(result, GEOG_COLUMN, GEOG_CRS))
    return BimDataFrame(with_bim_crs(result, crs_text(projjson)))


def _scale_deviations(
    qa: pl.Series, matrix: np.ndarray[Any, np.dtype[np.float64]] | None
) -> pl.Series:
    """Moves the ``deviation`` of ``lightbim_qa``, a length, into the target CRS's unit.

    An affine matrix scales a length by the cube root of the determinant of its 3x3 part,
    exactly for a similarity; without one the deviation is nulled, since a length in degrees
    means nothing.
    """
    if qa.dtype != QA_DTYPE:
        raise TypeError(
            f"lightbim_qa has the dtype {qa.dtype}, not bimpolars.lightbim.QA_DTYPE, so to_crs "
            "cannot scale its deviation"
        )
    scale = None if matrix is None else abs(float(np.linalg.det(matrix[:3, :3]))) ** (1 / 3)
    deviation = pl.col("lightbim_qa").struct.field("deviation")
    scaled = pl.lit(None, dtype=pl.Float64) if scale is None else deviation * scale
    return qa.to_frame().select(
        pl.when(pl.col("lightbim_qa").is_null())
        .then(None)
        .otherwise(pl.col("lightbim_qa").struct.with_fields(scaled.alias("deviation")))
        .cast(QA_DTYPE)
        .alias("lightbim_qa")
    )["lightbim_qa"]


def _place_sweeps(
    native_geom: pl.Series, matrix: np.ndarray[Any, np.dtype[np.float64]]
) -> pl.Series:
    """Composes an affine matrix onto the ``placement`` of every sweep of a ``native_geom``.

    The other fields stay: the profile and the depth are in the sweep's own coordinates, and
    the composed placement, scale and all, takes them to the target CRS.
    """
    exploded = pl.DataFrame(
        {"row": np.arange(len(native_geom)), "sweep": native_geom.alias("sweep")}
    ).explode("sweep")
    placements = exploded["sweep"].struct.field("placement")
    present = placements.is_not_null().to_numpy()
    values = np.full((len(exploded), 16), np.nan)
    if present.any():
        old = placements.drop_nulls().to_numpy().reshape(-1, 4, 4)
        values[present] = (matrix[None, :, :] @ old).reshape(-1, 16)
    placed = pl.Series("placement", values, dtype=pl.Array(pl.Float64, 16))
    sweep = pl.col("sweep")
    rebuilt = exploded.with_columns(
        pl.when(sweep.is_null())
        .then(None)
        .otherwise(
            pl.struct(
                [
                    placed if field.name == "placement" else sweep.struct.field(field.name)
                    for field in SWEEP_DTYPE.fields
                ]
            )
        )
        .cast(SWEEP_DTYPE)
        .alias("sweep")
    )
    # Exploding a null or empty list gives one null row, so every row has a group; the rows
    # that were null stay null, instead of becoming empty lists
    grouped = rebuilt.group_by("row", maintain_order=True).agg(pl.col("sweep").drop_nulls())
    return pl.DataFrame(
        {"was": native_geom.alias("was"), "now": grouped["sweep"].alias("now")}
    ).select(
        pl.when(pl.col("was").is_null())
        .then(None)
        .otherwise(pl.col("now"))
        .cast(NATIVE_GEOM_DTYPE)
        .alias("native_geom")
    )["native_geom"]


def with_geog(bdf: BimDataFrame | pl.DataFrame) -> BimDataFrame:
    """Adds ``geog``: the ``footprint`` of every row in OGC:CRS84h, for GeoJSON and the web.

    ``geog`` is the footprint moved to longitude and latitude in degrees and ellipsoidal height
    in metres on WGS 84, a ``geopolars.MultiPolygonXYZ`` labelled with ``bimpolars.crs.CRS84H``:
    null exactly when ``footprint`` is, and ``MULTIPOLYGON Z EMPTY`` where the footprint is.
    That is the CRS GeoJSON (RFC 7946) means by its coordinates, so the column exports to
    GeoJSON as it is, and
    ``bimpolars.geoparquet.geo_metadata`` makes it the primary geometry column of the
    written GeoParquet, with ``bimpolars.crs.CRS84H`` as its CRS. The model keeps its own
    CRS and its ``footprint`` next to it, and ``to_crs`` leaves ``geog`` as it is;
    ``bimpolars.simple_features`` drops it when it computes the footprints again, so run
    ``with_geog`` after it.

    The transformation is the one ``to_crs`` applies for ``"OGC:CRS84h"``, through the base
    CRS of a georeferenced BIM CRS (see ``_transformer``), and it warns in the same way
    when PROJ's best transformation needs grids that are not installed: without the NSGI grids
    a Dutch site moves by a Helmert transformation that is good to about a metre, and its NAP
    heights pass off as ellipsoidal ones.

    Args:
        bdf (BimDataFrame | pl.DataFrame): The model with its ``footprint`` column (see
            ``bimpolars.simple_features``), in one georeferenced CRS: the georeferenced BIM CRS of
            ``georeferenced_bim_crs``, set with ``set_crs``, or any CRS pyproj can transform to WGS
            84. A polars DataFrame that ``bimpolars.BimDataFrame`` takes works too.

    Returns:
        BimDataFrame: The model with ``geog`` added (or replaced), in the same CRS.

    Raises:
        ValueError: If the frame has no ``footprint`` column.
        ValueError: If pyproj knows no transformation from the BIM CRS to WGS 84.
        ValueError: If a coordinate does not transform.
    """
    bdf = as_bim_dataframe(bdf)
    frame = bdf.frame
    if "footprint" not in frame.columns:
        raise ValueError(
            "with_geog needs the footprint column: add it with bimpolars.simple_features first"
        )
    if not len(frame):
        empty = pl.Series(GEOG_COLUMN, [], dtype=geometry_dtype(GEOG_COLUMN, GEOG_CRS))
        return BimDataFrame(frame.with_columns(empty))
    transformer, _, _, _ = _prepare(bdf, CRS84H)
    footprint = as_wkb(frame.select(FOOTPRINT_COLUMN))[FOOTPRINT_COLUMN]
    geog = _transform_wkb(footprint, transformer).alias(GEOG_COLUMN).to_frame()
    return BimDataFrame(frame.with_columns(geog.select(labelled(geog, GEOG_COLUMN, GEOG_CRS))))


def affine_transformation(
    bdf: BimDataFrame, crs: CRSLike
) -> np.ndarray[Any, np.dtype[np.float64]] | None:
    """The 4x4 matrix that ``to_crs`` applies to a placement, when there is one.

    The transformation from the BIM CRS to ``crs`` is probed on the corners of a cube around
    the model (its extent, at least a kilometre across) and fitted by least squares. It is
    affine when no corner strays more than ``AFFINE_TOLERANCE`` metres from the fit; a
    geographic or geocentric target never is. The matrix carries the change of unit: from a
    model in millimetres to EPSG:7415 its linear part has a scale of 0.001, which is why
    ``to_crs`` composes it onto a sweep's ``placement`` rather than onto its profile.

    Args:
        bdf (BimDataFrame): The model.
        crs (CRSLike): The target CRS, as for ``to_crs``.

    Returns:
        np.ndarray | None: The matrix from model coordinates to ``crs`` coordinates
        (homogeneous, row-major), or None when the transformation is not affine over the model.

    Raises:
        ValueError: As ``to_crs`` raises it.
    """
    transformer, source, target, _ = _prepare(bdf, crs)
    return _affine_matrix(transformer, source, target, as_wkb(bdf.frame))


def linearized_site_to_ecef(crs: CRSLike) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Linearizes the transformation from a georeferenced BIM CRS to ECEF at the site origin.

    Viewers of the earth (CesiumJS, 3D Tiles) place a model with one 4x4 matrix into the
    geocentric frame EPSG:4978. This is that matrix for a model in metres: the origin is where
    the site origin lands, and each column is where one metre along a site axis points.

    Args:
        crs (CRSLike): The georeferenced BIM CRS, as ``georeferenced_bim_crs`` gives it (or
            ``bdf.crs``): PROJJSON, a ``pyproj.CRS``, or user input. Its axes must be in a
            linear unit.

    Returns:
        np.ndarray: A 4x4 matrix from site metres to ECEF metres.

    Raises:
        ValueError: If the CRS's axes are not in a linear unit.
        ValueError: If pyproj knows no transformation from the CRS to ECEF.
    """
    source, projjson = resolve_crs(crs)
    unit = _linear_unit(projjson)
    to_ecef = _transformer(source, pyproj.CRS("EPSG:4978"))
    # One metre along each site axis, in site units
    origin_and_axes = (
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) / unit.conversion_factor
    )
    origin, x, y, z = _transform_points(to_ecef, origin_and_axes)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([x - origin, y - origin, z - origin])
    matrix[:3, 3] = origin
    return matrix


def _prepare(
    bdf: BimDataFrame, crs: CRSLike
) -> tuple[_Transformation, pyproj.CRS, pyproj.CRS, dict[str, Any]]:
    """Reads the target CRS and builds the transformation from the BIM CRS to it.

    Returns:
        tuple: The transformation, the BIM CRS, the target CRS and the target's PROJJSON.
    """
    target, projjson = resolve_crs(crs)
    _check_3d(target)
    source = bdf.crs
    return _transformer(source, target), source, target, projjson


class _Transformation(Protocol):
    """What ``_transform_points`` needs: a ``pyproj.Transformer`` or a chain of them."""

    @property
    def description(self) -> str: ...

    def transform(self, xx: Any, yy: Any, zz: Any) -> Any: ...


class _Chain:
    """Transformers applied one after the other."""

    def __init__(self, steps: list[pyproj.Transformer]) -> None:
        self.steps = steps

    @property
    def description(self) -> str:
        return " | ".join(step.description for step in self.steps)

    def transform(self, xx: Any, yy: Any, zz: Any) -> Any:
        for step in self.steps:
            xx, yy, zz = step.transform(xx, yy, zz)
        return xx, yy, zz


def _transformer(source: pyproj.CRS, target: pyproj.CRS) -> _Transformation:
    """The transformation from the BIM CRS to a target, with x, y, z in that order.

    A derived CRS (the compound of ``georeferenced_bim_crs``) is passed through its base
    CRS: PROJ otherwise orders the deriving conversion of the vertical CRS after a geodetic
    step, so that a 3D Helmert transformation reads a site's millimetres as metres. The
    conversion to the base CRS is exact, so the chain costs nothing.

    Warns:
        UserWarning: When the best transformation of a step needs grids that are not
            installed, so that PROJ falls back to a less accurate operation.
    """
    steps: list[tuple[pyproj.CRS, pyproj.CRS]] = []
    source_base, target_base = _base_crs(source), _base_crs(target)
    if source_base is not None:
        steps.append((source, source_base))
    steps.append((source_base or source, target_base or target))
    if target_base is not None:
        steps.append((target_base, target))
    try:
        transformers = [
            pyproj.Transformer.from_crs(start, end, always_xy=True) for start, end in steps
        ]
    except pyproj.exceptions.ProjError as error:
        raise ValueError(
            f"pyproj knows no transformation from the BIM CRS {source.name!r} to "
            f"{target.name!r}; a plain engineering CRS is not georeferenced: declare the "
            f"model's CRS with set_crs and georeferenced_bim_crs first"
        ) from error
    for start, end in steps:
        _warn_about_missing_grids(start, end)
    if len(transformers) == 1:
        return transformers[0]
    return _Chain(transformers)


def _warn_about_missing_grids(start: pyproj.CRS, end: pyproj.CRS) -> None:
    """Warns when PROJ's best transformation between two CRSs needs grids it does not have.

    The warning is attributed to the caller outside bimpolars, so that Python's default filter
    shows it once per call site.
    """
    message = _missing_grids_message(start, end)
    if message is not None:
        warnings.warn(message, UserWarning, skip_file_prefixes=(_PACKAGE_DIR,))


@functools.cache
def _missing_grids_message(start: pyproj.CRS, end: pyproj.CRS) -> str | None:
    """The text of the grid warning for a pair of CRSs, or None when the best operation runs.

    Memoised per pair: enumerating the candidate operations costs about 0.2 s, and only the
    first check should disturb the warning registry (leaving ``catch_warnings`` invalidates
    it, so that a once-per-call-site filter would show the warning on every call).
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(  # pyproj warns too, with less to go on
            "ignore", message="Best transformation is not available", module="pyproj.transformer"
        )
        group = TransformerGroup(start, end, always_xy=True)
    if group.best_available:
        return None
    grids = sorted(
        {
            grid.short_name
            for operation in group.unavailable_operations
            for grid in operation.grids
            if not grid.available
        }
    )
    # The lazy transformer runs the first available operation that is not a ballpark one
    fallback = next(
        (t.description for t in group.transformers if "Ballpark" not in t.description),
        "a ballpark operation",
    )
    return (
        f"the best transformation from {start.name!r} to {end.name!r} needs the grids "
        f"{', '.join(grids)}, which PROJ cannot find; it runs {fallback!r} instead, which is "
        f"less accurate (a Helmert transformation is good to about a metre, and a ballpark "
        f"vertical step passes orthometric heights off as ellipsoidal ones). Install the "
        f"grids or enable the PROJ network (pyproj.network.set_network_enabled(True))"
    )


def _base_crs(crs: pyproj.CRS) -> pyproj.CRS | None:
    """The CRS a derived CRS, or a compound with a derived component, derives from."""
    components = crs.sub_crs_list
    if components:
        if not any(component.is_derived for component in components):
            return None
        return CompoundCRS(
            name=f"base of {crs.name}",
            components=[
                component.source_crs if component.is_derived and component.source_crs else component
                for component in components
            ],
        )
    if crs.is_derived and crs.source_crs is not None:
        return crs.source_crs
    return None


def _check_3d(crs: pyproj.CRS) -> None:
    """Refuses a CRS without three axes: a model's geometry is 3D."""
    if len(crs.axis_info) != 3:
        raise ValueError(
            f"the CRS {crs.name!r} has {len(crs.axis_info)} axes; a model's geometry is 3D, so "
            f"pass a CRS with three, such as a compound of a projected and a vertical CRS "
            f"(EPSG:7415 instead of EPSG:28992)"
        )


def _transform_points(
    transformer: _Transformation, points: np.ndarray[Any, Any]
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Transforms an ``(n, 3)`` array of points, refusing non-finite results."""
    x, y, z = transformer.transform(points[:, 0], points[:, 1], points[:, 2])
    moved = np.column_stack([x, y, z]).astype(np.float64)
    if not np.isfinite(moved).all():
        failed = int((~np.isfinite(moved).all(axis=1)).sum())
        raise ValueError(
            f"{failed} of {len(moved)} coordinates did not transform ({transformer.description})"
        )
    return moved


def _transform_meshes(
    mesh: pl.Series,
    transformer: _Transformation,
    source: pyproj.CRS,
    target: pyproj.CRS,
    matrix: np.ndarray[Any, np.dtype[np.float64]] | None,
) -> tuple[pl.Series, pl.Series]:
    """Moves a ``mesh`` column through its matrices; gives the new column and its ``bbox``.

    The positions stay as they are, so the shapes a model repeats stay equal. An affine
    transformation (``matrix``) is composed onto every row's matrix. Otherwise every element
    gets a matrix of its own, fitted to the transformation at the corners of a box around it
    (its bounds, at least a metre each way); a warning counts the elements where that fit strays
    more than ``ELEMENT_TOLERANCE`` from PROJ.
    """
    has_mesh = mesh.is_not_null().to_numpy()
    if not has_mesh.any():
        empty = pl.DataFrame({field: [None] * len(mesh) for field in _BBOX_FIELDS})
        return mesh, _bbox_series(empty.cast(pl.Float64))
    if target.is_geographic:
        raise ValueError(
            f"to_crs cannot move a mesh to {target.name!r}: no viewer draws a mesh in degrees. "
            "Use bimpolars.with_geog for maps, or a geocentric CRS such as EPSG:4978 for a "
            "3D globe"
        )
    meshes = mesh.filter(pl.Series(has_mesh))
    old = _row_matrices(meshes)
    if matrix is not None:
        moved = placed_meshes(meshes, matrix[None, :, :] @ old)
    else:
        moved = _fitted_meshes(meshes, old, transformer, source, target)
    positions = np.full(len(mesh), None, dtype=object)
    positions[has_mesh] = np.arange(int(has_mesh.sum()))
    gather = pl.Series(positions.tolist(), dtype=pl.UInt32)
    bounds = moved["bbox"].gather(gather).struct.unnest()
    return moved["mesh"].gather(gather).alias("mesh"), _bbox_series(bounds)


def _fitted_meshes(
    meshes: pl.Series,
    old: np.ndarray[Any, np.dtype[np.float64]],
    transformer: _Transformation,
    source: pyproj.CRS,
    target: pyproj.CRS,
) -> pl.DataFrame:
    """Moves meshes by one matrix per element, fitted where the element is; see the caller."""
    arrays = mesh_arrays(meshes)
    starts = arrays.vertex_offsets[:-1]
    low = np.minimum.reduceat(arrays.vertices, starts)
    high = np.maximum.reduceat(arrays.vertices, starts)
    centre = (low + high) / 2
    least = 1.0 / source.axis_info[0].unit_conversion_factor  # a metre, in the source unit
    half = np.maximum((high - low) / 2, least)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    offsets = np.concatenate([np.zeros((len(meshes), 1, 3)), half[:, None, :] * signs], axis=1)
    moved = _transform_points(transformer, (centre[:, None, :] + offsets).reshape(-1, 3))
    moved = moved.reshape(len(meshes), 9, 3)
    design = np.concatenate([offsets, np.ones((len(meshes), 9, 1))], axis=2)
    fit = np.linalg.pinv(design) @ moved  # (rows, 4, 3): least squares, every row at once
    factors = np.array([axis.unit_conversion_factor for axis in target.axis_info])
    residual = (np.abs(design @ fit - moved) * factors).max(axis=(1, 2))
    fitted = np.tile(np.eye(4), (len(meshes), 1, 1))
    fitted[:, :3, :3] = fit[:, :3].transpose(0, 2, 1)
    fitted[:, :3, 3] = fit[:, 3] - np.einsum("rij,rj->ri", fitted[:, :3, :3], centre)
    strays = residual > ELEMENT_TOLERANCE
    if strays.any():
        warnings.warn(
            f"{int(strays.sum())} of {len(meshes)} meshes are too large for one matrix to "
            f"follow the transformation to {target.name!r}: their vertices are up to "
            f"about {residual.max() * 1000:.1f} mm off",
            UserWarning,
            stacklevel=4,
        )
    return placed_meshes(meshes, fitted @ old)


def _row_matrices(meshes: pl.Series) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The 4x4 matrix of every row of a ``mesh`` column without nulls."""
    columns = meshes.struct.field("matrix").to_numpy().reshape(-1, 4, 4)
    return np.ascontiguousarray(columns.transpose(0, 2, 1))  # glTF's column-major order


def _transform_bboxes(bbox: pl.Series, transformer: _Transformation) -> pl.Series:
    """Moves a ``bbox`` column on its own: the bounds of the eight moved corners of each box.

    Under a rotation the result is looser than the box of the moved geometry, but it still
    covers it, which is what the GeoParquet covering needs.
    """
    boxes = np.column_stack([bbox.struct.field(field).to_numpy() for field in _BBOX_FIELDS])
    present = np.flatnonzero(bbox.is_not_null().to_numpy())
    low, high = boxes[present, :3], boxes[present, 3:]
    signs = np.array([[sx, sy, sz] for sx in (0, 1) for sy in (0, 1) for sz in (0, 1)])
    corners = low[:, None, :] + signs[None, :, :] * (high - low)[:, None, :]
    moved = _transform_points(transformer, corners.reshape(-1, 3)).reshape(-1, 8, 3)
    values = np.full((len(bbox), 6), np.nan)
    values[present, :3] = moved.min(axis=1)
    values[present, 3:] = moved.max(axis=1)
    bounds = pl.DataFrame(
        {field: values[:, column] for column, field in enumerate(_BBOX_FIELDS)}
    ).fill_nan(None)
    return _bbox_series(bounds)


def _bbox_series(bounds: pl.DataFrame) -> pl.Series:
    """A ``bbox`` column from a frame of bounds, null where ``xmin`` is null."""
    return bounds.select(
        pl.when(pl.col("xmin").is_null())
        .then(None)
        .otherwise(pl.struct(*_BBOX_FIELDS))
        .alias("bbox")
    )["bbox"].cast(BBOX_DTYPE)


def _transform_elevations(frame: pl.DataFrame, transformer: _Transformation) -> pl.Series:
    """Moves the ``elevation`` levels as points at the plan centre of the model."""
    elevation = frame["elevation"].cast(pl.Float64)
    values = elevation.to_numpy()
    present = np.flatnonzero(elevation.is_not_null().to_numpy())
    if len(present) == 0:
        return elevation
    centre = _extent(frame, 0.0)[0]
    points = np.column_stack(
        [np.full(len(present), centre[0]), np.full(len(present), centre[1]), values[present]]
    )
    moved = np.full(len(elevation), np.nan)
    moved[present] = _transform_points(transformer, points)[:, 2]
    return pl.Series("elevation", moved, dtype=pl.Float64).fill_nan(None)


def _transform_wkb(wkb: pl.Series, transformer: _Transformation) -> pl.Series:
    """Moves every coordinate of a column of 3D WKB geometries."""
    if wkb.dtype != pl.Binary:
        raise TypeError(f"the geometry column {wkb.name!r} must be Binary WKB, not {wkb.dtype}")
    geometries = shapely.from_wkb(wkb.to_numpy())

    def move(coordinates: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return _transform_points(transformer, coordinates)

    moved = shapely.transform(geometries, move, include_z=True)
    return pl.Series(wkb.name, shapely.to_wkb(moved, flavor="iso").tolist(), dtype=pl.Binary)


def _clamp_to_bbox(wkb: pl.Series, bbox: pl.Series) -> pl.Series:
    """Keeps every moved footprint inside its row's moved ``bbox`` (its GeoParquet covering).

    A footprint vertex can land a rounding step outside the box of the mesh vertices, and
    farther when the transformation lets x and y depend on z (a 3D Helmert does, by less than
    a tenth of a millimetre). Only x and y are clipped; z stays.
    """
    geometries = shapely.from_wkb(wkb.to_numpy())
    bounds = shapely.bounds(geometries)
    low = np.column_stack(
        [bbox.struct.field("xmin").to_numpy(), bbox.struct.field("ymin").to_numpy()]
    )
    high = np.column_stack(
        [bbox.struct.field("xmax").to_numpy(), bbox.struct.field("ymax").to_numpy()]
    )
    with np.errstate(invalid="ignore"):
        outside = (bounds[:, :2] < low).any(axis=1) | (bounds[:, 2:] > high).any(axis=1)
    if not outside.any():
        return wkb
    values = wkb.to_list()
    for row in np.flatnonzero(outside):
        clamped = _clamp_xy(geometries[row], low[row], high[row])
        values[row] = shapely.to_wkb(clamped, flavor="iso")
    return pl.Series(wkb.name, values, dtype=pl.Binary)


def _affine_matrix(
    transformer: _Transformation,
    source: pyproj.CRS,
    target: pyproj.CRS,
    frame: pl.DataFrame,
) -> np.ndarray[Any, np.dtype[np.float64]] | None:
    """The 4x4 matrix of the transformation when it is affine over the model, else None.

    A geographic or geocentric target is never affine. Otherwise the transformation is probed
    on the corners of a cube around the model (its extent, at least ``_PROBE_HALF_SIZE``
    metres each way) and fitted by least squares; it is affine when no corner strays more
    than ``AFFINE_TOLERANCE`` metres from the fit.
    """
    if target.is_geographic or target.is_geocentric:
        return None
    target_factors = np.array([axis.unit_conversion_factor for axis in target.axis_info])
    if source.is_geographic:
        centre, half = _extent(frame, _PROBE_HALF_SIZE_DEGREES)
    else:
        factor = source.axis_info[0].unit_conversion_factor
        centre, half = _extent(frame, _PROBE_HALF_SIZE / factor)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    probes = np.vstack([centre, centre + half * signs])
    moved = _transform_points(transformer, probes)
    design = np.column_stack([probes - centre, np.ones(len(probes))])
    fit, *_ = np.linalg.lstsq(design, moved, rcond=None)
    residual = np.abs(design @ fit - moved).max(axis=0) * target_factors
    if (residual > AFFINE_TOLERANCE).any():
        return None
    linear = fit[:3].T
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = fit[3] - linear @ centre
    return matrix


def _extent(
    frame: pl.DataFrame, least_half: float
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], float]:
    """The centre of the model's ``bbox`` column and the half size of the cube around it.

    The origin and ``least_half`` without a usable ``bbox`` column.
    """
    if "bbox" not in frame.columns or frame.schema["bbox"] != BBOX_DTYPE:
        return np.zeros(3), least_half
    bbox = pl.col("bbox").struct
    extent = frame.select(
        bbox.field("xmin").min(),
        bbox.field("ymin").min(),
        bbox.field("zmin").min(),
        bbox.field("xmax").max(),
        bbox.field("ymax").max(),
        bbox.field("zmax").max(),
    ).row(0)
    if None in extent:
        return np.zeros(3), least_half
    low, high = np.array(extent[:3], dtype=float), np.array(extent[3:], dtype=float)
    return (low + high) / 2, max(float((high - low).max()) / 2, least_half)
