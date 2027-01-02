"""Synthetic BIM DataFrames for the tests: boxes as meshes in a three-level spatial structure,
and the helpers the test modules share."""

from __future__ import annotations

import math
import subprocess
import sys
from typing import Any

import ifcopenshell
import ifcopenshell.guid
import numpy as np
import polars as pl
import shapely

from bimpolars import (
    NATIVE_GEOM_DTYPE,
    engineering_crs,
    properties_series,
    set_crs,
)
from bimpolars.ifc import _ShapeFile
from bimpolars.mesh import SourceMesh, Style, mesh_arrays, mesh_frame

BOX_FACES = [
    [0, 1, 2],
    [0, 2, 3],
    [4, 6, 5],
    [4, 7, 6],
    [0, 4, 5],
    [0, 5, 1],
    [1, 5, 6],
    [1, 6, 2],
    [2, 6, 7],
    [2, 7, 3],
    [3, 7, 4],
    [3, 4, 0],
]


def box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> dict[str, Any]:
    """A closed box as a mesh row: 8 vertices and 12 triangles in one style."""
    return mesh(box_vertices(x0, y0, z0, x1, y1, z1), BOX_FACES)


def box_vertices(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
) -> list[list[float]]:
    return [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]


def rotated_box(
    length: float,
    width: float,
    height: float,
    *,
    centre: tuple[float, float, float],
    about_y: float = 0.0,
    about_z: float = 0.0,
) -> dict[str, Any]:
    """A box of ``length`` along x, turned ``about_y`` then ``about_z`` degrees, at ``centre``."""
    vertices = np.array(
        box_vertices(-length / 2, -width / 2, -height / 2, length / 2, width / 2, height / 2)
    )
    b, c = math.radians(about_y), math.radians(about_z)
    turn_y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    turn_z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    placed = vertices @ turn_y.T @ turn_z.T + np.asarray(centre)
    return mesh(placed.tolist(), BOX_FACES)


def mesh(vertices: list[list[float]], faces: list[list[int]]) -> dict[str, Any]:
    return {
        "vertices": [float(value) for vertex in vertices for value in vertex],
        "faces": [index for face in faces for index in face],
        "styles": [{"name": None, "rgba": [0.7, 0.7, 0.7, 1.0], "face_count": len(faces)}],
    }


def merged(*meshes: dict[str, Any]) -> dict[str, Any]:
    """Several meshes as one mesh row."""
    out: dict[str, Any] = {"vertices": [], "faces": [], "styles": []}
    for part in meshes:
        offset = len(out["vertices"]) // 3
        out["vertices"] += part["vertices"]
        out["faces"] += [index + offset for index in part["faces"]]
        out["styles"] += part["styles"]
    return out


def translation(x: float, y: float, z: float) -> np.ndarray:
    """A 4x4 placement that moves the origin to ``(x, y, z)``."""
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix


def extruded(
    placement: np.ndarray, profile: shapely.Polygon, depth: float, *, clipped: bool = False
) -> dict[str, Any]:
    """A body of ``native_geom`` as read_ifc stores it: a 2D profile extruded ``depth`` along z,
    placed by the 4x4 ``placement``, and cut by a plane far above it when ``clipped``."""
    f = ifcopenshell.file(schema="IFC4")
    origin = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 0.0)))
    context = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1e-5, origin)
    f.createIfcProject(ifcopenshell.guid.new(), RepresentationContexts=[context])
    curve = f.createIfcPolyline([f.createIfcCartesianPoint(p) for p in profile.exterior.coords])
    area = f.createIfcArbitraryClosedProfileDef("AREA", None, curve)
    up = f.createIfcDirection((0.0, 0.0, 1.0))
    solid = f.createIfcExtrudedAreaSolid(area, None, up, float(depth))
    if clipped:
        top = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 3000.0)))
        above = f.createIfcHalfSpaceSolid(f.createIfcPlane(top), False)
        solid = f.createIfcBooleanClippingResult("DIFFERENCE", solid, above)
    kind = "Clipping" if clipped else "SweptSolid"
    representation = f.createIfcShapeRepresentation(context, "Body", kind, [solid])
    return {
        "role": "body",
        "media_type": "application/p21",
        "format": "buildingsmart/ifc4",
        "data": _ShapeFile(f).write(representation),
        "matrix": np.asarray(placement, dtype=float).ravel(order="F").tolist(),
    }


def model(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """A BIM DataFrame from rows with id, class, parent_id, elevation and mesh.

    A row may also carry ``name``, ``properties`` (a dict of property sets) and ``native_geom``
    (a list of :func:`extruded`, the column is Null when no row does).
    """
    native_geom = [row.get("native_geom") for row in rows]
    frame = pl.DataFrame(
        [
            pl.Series("id", [row["id"] for row in rows], dtype=pl.String),
            pl.Series("parent_id", [row.get("parent_id") for row in rows], dtype=pl.String),
            pl.Series("class", [row["class"] for row in rows], dtype=pl.Categorical),
            properties_series(
                [
                    {"name": row.get("name"), "elevation": row.get("elevation")}
                    | (row.get("properties") or {})
                    for row in rows
                ]
            ),
            pl.Series(
                "native_geom",
                native_geom,
                dtype=NATIVE_GEOM_DTYPE
                if any(value is not None for value in native_geom)
                else pl.Null,
            ),
            *stored([row.get("mesh") for row in rows]),
        ]
    )
    return set_crs(frame, engineering_crs("Synthetic", unit="millimetre"))


SPATIAL = [
    {"id": "site", "class": "IfcSite"},
    {"id": "building", "class": "IfcBuilding", "parent_id": "site"},
    {"id": "storey", "class": "IfcBuildingStorey", "parent_id": "building", "elevation": 3000.0},
]


def stored(meshes: list[dict[str, Any] | None], *, unit: float = 0.001) -> pl.DataFrame:
    """Meshes written as :func:`mesh` writes them, as the ``mesh`` and ``bbox`` columns.

    The ``mesh`` is ``MESH_DTYPE`` (float32 positions, so a vertex can be a few nanometres off
    the authored one) and the ``bbox`` that of the stored mesh, as a reader gives them. ``unit``
    is the metres per unit of the CRS the vertices are in: millimetres, as in :func:`model`, by
    default.
    """
    present = [
        SourceMesh(
            np.array(mesh["vertices"], dtype=np.float64).reshape(-1, 3),
            np.array(mesh["faces"], dtype=np.uint32).reshape(-1, 3),
            [(Style(s["name"], tuple(s["rgba"])), s["face_count"]) for s in mesh["styles"]],
        )
        for mesh in meshes
        if mesh is not None
    ]
    order = iter(range(len(present)))
    rows = [None if mesh is None else next(order) for mesh in meshes]
    return mesh_frame(present, unit=unit)[pl.Series(rows, dtype=pl.UInt32)]


def linear(rgba: list[float]) -> list[float]:
    """An sRGB colour with opacity as glTF's linear ``base_color`` (IEC 61966-2-1)."""
    rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return [*rgb, rgba[3]]


def srgb(base_color: Any) -> list[float]:
    """A linear ``base_color`` back in sRGB, as the source gave it, to six decimals."""
    values = [float(c) for c in base_color]
    rgb = [c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in values[:3]]
    return [round(c, 6) for c in [*rgb, values[3]]]


def mesh_rows(mesh: pl.Series) -> list[dict[str, Any] | None]:
    """Every row's mesh as the tests read it, None without one.

    ``vertices`` is ``(n, 3)`` in the column's CRS (the primitives' positions placed by the
    row's matrix), ``faces`` ``(m, 3)`` indices into them, and ``styles`` per primitive its
    material's ``name``, ``rgba`` (the ``base_color`` back in sRGB) and its ``face_count``.
    """
    arrays = mesh_arrays(mesh)
    names = arrays.materials.struct.field("name").to_list()
    colours = arrays.materials.struct.field("base_color").to_numpy().reshape(-1, 4)
    face_counts = np.diff(arrays.primitive_face_offsets)
    rows: list[dict[str, Any] | None] = [None] * len(mesh)
    for row in arrays.present:
        vertices, faces = arrays.row(row)
        primitives = range(arrays.primitive_offsets[row], arrays.primitive_offsets[row + 1])
        rows[row] = {
            "vertices": vertices,
            "faces": faces,
            "styles": [
                {
                    "name": names[p],
                    "rgba": srgb(colours[p]),
                    "face_count": int(face_counts[p]),
                }
                for p in primitives
            ],
        }
    return rows


def materials(mesh: pl.Series) -> pl.DataFrame:
    """Every primitive of a mesh column: its material's ``name``, ``rgba`` (the
    ``base_color`` back in sRGB) and its ``face_count``."""
    arrays = mesh_arrays(mesh)
    colours = arrays.materials.struct.field("base_color").to_numpy().reshape(-1, 4)
    return pl.DataFrame(
        {
            "name": arrays.materials.struct.field("name"),
            "rgba": [srgb(colour) for colour in colours],
            "face_count": np.diff(arrays.primitive_face_offsets),
        },
        schema_overrides={"rgba": pl.Array(pl.Float64, 4)},
    )


def style_faces(frame: pl.DataFrame) -> pl.DataFrame:
    """Per row with a mesh: the face count, the sum of the styles' face counts, the styles."""
    rows = mesh_rows(frame["mesh"])
    ids = frame["id"].to_list()
    present = [(ids[i], row) for i, row in enumerate(rows) if row is not None]
    return pl.DataFrame(
        {
            "id": [key for key, _ in present],
            "n_faces": [len(row["faces"]) for _, row in present],
            "n_faces_styled": [sum(s["face_count"] for s in row["styles"]) for _, row in present],
            "n_styles": [len(row["styles"]) for _, row in present],
        },
        schema={
            "id": pl.String,
            "n_faces": pl.Int64,
            "n_faces_styled": pl.Int64,
            "n_styles": pl.Int64,
        },
    )


def run_without(module: str, code: str) -> list[str]:
    """Runs Python code in a subprocess that cannot import ``module``; the lines it prints.

    ``sys.modules[module] = None`` makes every import of the module raise ImportError, which is
    how the tests check that the core does without an optional dependency.
    """
    script = f"import sys; sys.modules[{module!r}] = None\n{code}"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    return result.stdout.strip().splitlines()
