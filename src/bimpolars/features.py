"""The plan footprint of every mesh, as a geopolars column.

A DataFrame fresh from a reader has its geometry as meshes, which GIS software doesn't read. It
reads points, lines and polygons (the OGC simple features), such as the footprint: the outline of
the mesh in plan. The footprint is a ``polars.geo.MultiPolygonXYZ`` labelled with the BIM CRS,
which geopolars works on directly and the frame writes as GeoParquet (see
``bimpolars.geoparquet``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import polars.geo as geo
import shapely
import shapely.errors

from bimpolars.frame import bim_crs_text
from bimpolars.geometry import FOOTPRINT_COLUMN, GEOG_COLUMN, from_geometries
from bimpolars.mesh import mesh_arrays

FOOTPRINT_DTYPE = geo.MultiPolygonXYZ
"""The geopolars type of the ``footprint`` column, labeled with the BIM CRS:
``FOOTPRINT_DTYPE(crs=bimpolars.frame.bim_crs_text(bimdf))`` is its dtype."""

_SLIVER = 1e-9
"""A triangle with less plan area than this fraction of the mesh's plan extent squared is
a sliver (a face that is vertical up to rounding) and is left out of the outline."""


def with_footprint(bimdf: pl.DataFrame) -> pl.DataFrame:
    """Adds ``footprint``: the outline of every mesh in plan.

    The ``footprint`` column is a ``polars.geo.MultiPolygonXYZ`` (``FOOTPRINT_DTYPE``) labeled
    with the BIM CRS. It is the union of the mesh's triangles projected to the XY plane, so holes
    and separate parts survive, lying flat at the lowest z of the mesh. A mesh whose triangles are
    all vertical has no plan area and gets ``MULTIPOLYGON Z EMPTY``; a row without a mesh gets
    null. Every mesh is outlined, an ``IfcOpeningElement``'s void included: filter openings out
    first for a plan of the elements. ``bimpolars.geometry.geometries(bimdf["footprint"])`` gives
    the footprints as shapely geometries.

    A ``geog`` column (the footprints in OGC:CRS84h of ``bimpolars.with_geog``) is dropped, since
    it was the previous footprint's: run ``with_geog`` again on the result.

    Args:
        bimdf (pl.DataFrame): A BIM DataFrame with a ``mesh`` column.

    Returns:
        pl.DataFrame: The DataFrame with ``footprint`` added (or replaced), in the same CRS.

    Raises:
        ValueError: If the frame has no ``mesh`` column.
    """
    crs = bim_crs_text(bimdf)
    if "mesh" not in bimdf.columns:
        raise ValueError("with_footprint needs the mesh column")
    arrays = mesh_arrays(bimdf["mesh"])
    outlines = np.full(len(bimdf), None, dtype=object)
    lowest = np.zeros(len(bimdf))
    for row in arrays.present:
        vertices, faces = arrays.row(row)
        outlines[row] = plan_outline(vertices, faces)
        lowest[row] = vertices[:, 2].min()
    footprint = from_geometries(FOOTPRINT_COLUMN, shapely.force_3d(outlines, z=lowest), crs)
    return bimdf.drop(GEOG_COLUMN, strict=False).with_columns(footprint)


def plan_outline(vertices: np.ndarray, faces: np.ndarray) -> shapely.Geometry:
    """The outline of a triangle mesh in plan: the union of its triangles projected to XY.

    A triangle whose plan area is below 1e-9 times the square of the mesh's plan
    extent is a sliver, a face that is vertical up to rounding, and is left out. The outline
    never leaves the mesh's bounding box in plan, so the ``bbox`` column covers it: when
    GEOS's robustness fallback rounds a vertex of the union a step outwards, the outline is
    clamped back to the box. When GEOS's floating-point overlay fails altogether on a mesh
    (it can, on many nearly coincident triangles), the union is redone on a grid of
    1e-9 times the extent, which is the fixed-precision overlay that cannot fail.

    Args:
        vertices (np.ndarray): The mesh's vertices, shape ``(n, 3)``.
        faces (np.ndarray): The triangles as vertex indices, shape ``(m, 3)``.

    Returns:
        shapely.Geometry: A 2D Polygon or MultiPolygon, empty when every triangle is vertical or a
        sliver.
    """
    if len(faces) == 0:
        return shapely.Polygon()
    low = vertices[:, :2].min(axis=0)
    high = vertices[:, :2].max(axis=0)
    triangles = vertices[faces, :2]
    edge_1 = triangles[:, 1] - triangles[:, 0]
    edge_2 = triangles[:, 2] - triangles[:, 0]
    doubled_area = np.abs(edge_1[:, 0] * edge_2[:, 1] - edge_1[:, 1] * edge_2[:, 0])
    extent = float((high - low).max())
    flat = triangles[doubled_area > _SLIVER * extent**2]
    if len(flat) == 0:
        return shapely.Polygon()
    polygons = shapely.polygons(flat)
    try:
        outline = shapely.union_all(polygons)
    except shapely.errors.GEOSException:
        # GEOS's floating-point overlay can fail on a mesh of many nearly coincident
        # triangles (a Speckle stair with 720 faces does it); its fixed-precision overlay
        # does not, so the union is retried on a grid as fine as the sliver rule
        outline = shapely.union_all(polygons, grid_size=_SLIVER * extent)
    if outline.geom_type == "GeometryCollection":
        # A union of areas gives areas; drop anything else GEOS might leave in a collection
        parts = shapely.get_parts(outline)
        outline = shapely.union_all(parts[shapely.get_dimensions(parts) == 2])
    return _clamp(outline, low, high)


def _clamp(geometry: shapely.Geometry, low: np.ndarray, high: np.ndarray) -> shapely.Geometry:
    """Moves the coordinates of a 2D geometry that lie outside a box onto its edge.

    Args:
        geometry (shapely.Geometry): A 2D geometry.
        low (np.ndarray): The box's minimum x and y.
        high (np.ndarray): The box's maximum x and y.

    Returns:
        shapely.Geometry: The geometry itself when its bounds are inside the box, else a clamped
        copy.
    """
    if shapely.is_empty(geometry):
        return geometry
    bounds = shapely.bounds(geometry)
    if (bounds[:2] >= low).all() and (bounds[2:] <= high).all():
        return geometry
    return shapely.transform(geometry, lambda xy: np.clip(xy, low, high))


def _clamp_xy(
    geometry: shapely.Geometry, low: np.ndarray[Any, Any], high: np.ndarray[Any, Any]
) -> shapely.Geometry:
    """Moves the x and y of a 3D geometry's coordinates outside a box onto its edge; z stays.

    ``shapely.transform`` drops z unless ``include_z=True``, which is why this is not
    ``_clamp``.

    Args:
        geometry (shapely.Geometry): A geometry with z coordinates.
        low (np.ndarray[Any, Any]): The box's minimum x and y.
        high (np.ndarray[Any, Any]): The box's maximum x and y.

    Returns:
        shapely.Geometry: The geometry itself when its bounds are inside the box, else a clamped
        copy.
    """
    if shapely.is_empty(geometry):
        return geometry
    bounds = shapely.bounds(geometry)
    if (bounds[:2] >= low).all() and (bounds[2:] <= high).all():
        return geometry

    def clip(coordinates: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.column_stack([np.clip(coordinates[:, :2], low, high), coordinates[:, 2:]])

    return shapely.transform(geometry, clip, include_z=True)
