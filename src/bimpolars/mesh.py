"""Triangle meshes as the readers build them, and the ``mesh`` and ``bbox`` columns they fill.

Every reader ends with one ``SourceMesh`` per row that has geometry: vertices in the source's
own coordinates, faces sorted by style, the styles, and the matrix that places the vertices in
the BIM CRS. ``mesh_frame`` turns those into the ``mesh`` column, glTF-shaped
(``bimpolars.MESH_DTYPE``), and the ``bbox`` column (``bimpolars.BBOX_DTYPE``) without boxing
every coordinate into a Python object. ``mesh_arrays`` reads a ``mesh`` column back into flat
float64 arrays in the CRS the same way, for the functions that walk the meshes row by row.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from bimpolars.geometry import BBOX_COLUMN, MESH_COLUMN, MESH_DTYPE, Mesh

type Rgba = tuple[float, float, float, float]
"""A colour in sRGB, as sources and colour pickers give it, and an opacity, each 0..1."""

UNSTYLED_RGBA: Rgba = (0.7, 0.7, 0.7, 1.0)
"""The colour of faces without a style, in every reader: the grey ifcopenshell gives them."""

POSITION_STEP = 1e-5
"""The step, in metres, that local positions are rounded to before they become float32.

0.01 mm: far below what a BIM model measures, and coarse enough that the shapes a source
repeats store the same positions, so that ``group_by`` on ``primitives`` finds them.
"""

LOCAL_LIMIT = 128.0
"""The largest local coordinate, in metres, at which a mesh keeps the source's own origin.

Up to 128 m float32 still holds ``POSITION_STEP``. A source that puts an element's vertices
farther from its origin (an IFC with the site's coordinates in the geometry) gets the centre of
the element's bounding box as the origin instead, which depends on the shape alone, so the
shapes the source repeats still store the same positions.
"""

_Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
"""(x, y, z) z up to glTF's (x, z, -y) y up."""

_Y_UP_TO_Z_UP = np.eye(4)
_Y_UP_TO_Z_UP[:3, :3] = _Z_UP_TO_Y_UP.T
"""glTF's (x, y, z) y up back to (x, -z, y) z up, as a 4x4 matrix."""

_NO_NORMALS = pl.lit(None, dtype=pl.List(pl.Array(pl.Float32, 3)))
_NO_FLOAT = pl.lit(None, dtype=pl.Float32)


class Style(NamedTuple):
    """A style of faces: what becomes the ``material`` of a primitive.

    Attributes:
        name (str | None): The style's name; None for faces without a style.
        rgba (Rgba): The style's colour in sRGB and its opacity, each 0..1, as the source
            gives them; ``mesh_frame`` stores the colour linear, as glTF's ``base_color``.
    """

    name: str | None
    rgba: Rgba


UNSTYLED = Style(None, UNSTYLED_RGBA)
"""The style of faces without one."""


class SourceMesh(NamedTuple):
    """One row's triangle mesh as a reader has it, before ``mesh_frame`` stores it.

    Attributes:
        vertices (np.ndarray[Any, np.dtype[np.float64]]): ``(n, 3)`` float64, z up, in the unit of
            the BIM CRS, in the coordinates of ``matrix``.
        faces (np.ndarray[Any, np.dtype[np.uint32]]): ``(m, 3)`` vertex indices, in style order:
            the faces of ``styles[0]`` first, and so on.
        styles (list[tuple[Style, int]]): Each style that has faces, with its face count.
        matrix (np.ndarray[Any, np.dtype[np.float64]] | None): The 4x4 matrix that places the
            vertices in the BIM CRS, both z up and in its unit: the source's own placement of
            the element. None when the vertices are in the BIM CRS already.
    """

    vertices: np.ndarray[Any, np.dtype[np.float64]]
    faces: np.ndarray[Any, np.dtype[np.uint32]]
    styles: list[tuple[Style, int]]
    matrix: np.ndarray[Any, np.dtype[np.float64]] | None = None


def styled_mesh(
    vertices: np.ndarray[Any, np.dtype[np.float64]],
    faces: np.ndarray[Any, np.dtype[np.integer[Any]]],
    style_ids: np.ndarray[Any, np.dtype[np.integer[Any]]],
    styles: Sequence[Style],
    *,
    matrix: np.ndarray[Any, np.dtype[np.float64]] | None = None,
) -> SourceMesh:
    """Builds a ``SourceMesh`` from faces that each carry a style.

    The faces are sorted by style id (a stable sort, so the faces of one style keep their
    order) and only the styles that have faces are listed, in id order.

    Args:
        vertices (np.ndarray[Any, np.dtype[np.float64]]): ``(n, 3)`` or flat vertex coordinates.
        faces (np.ndarray[Any, np.dtype[np.integer[Any]]]): ``(m, 3)`` vertex indices.
        style_ids (np.ndarray[Any, np.dtype[np.integer[Any]]]): Per face, the index of its style in
            ``styles``; ``m`` entries.
        styles (Sequence[Style]): The styles the ids index.
        matrix (np.ndarray[Any, np.dtype[np.float64]] | None): The 4x4 matrix that places the
            vertices in the BIM CRS; None when they are in it already.

    Returns:
        SourceMesh: The mesh with its faces grouped by style.

    Raises:
        ValueError: If ``style_ids`` has not one entry per face.
    """
    faces = np.asarray(faces).reshape(-1, 3)
    style_ids = np.asarray(style_ids, dtype=np.int64)
    if len(style_ids) != len(faces):
        raise ValueError(f"{len(faces)} faces but {len(style_ids)} style ids")
    order = np.argsort(style_ids, kind="stable")
    unique_ids, counts = np.unique(style_ids, return_counts=True)
    return SourceMesh(
        np.ascontiguousarray(vertices, dtype=np.float64).reshape(-1, 3),
        faces[order].astype(np.uint32),
        [
            (styles[style_id], int(count))
            for style_id, count in zip(unique_ids.tolist(), counts.tolist(), strict=True)
        ],
        None if matrix is None else np.asarray(matrix, dtype=np.float64).reshape(4, 4),
    )


class MeshArrays(NamedTuple):
    """The vertices and faces of a ``mesh`` column as flat arrays, with per-row offsets.

    A row's vertices are its primitives' positions one primitive after the other, placed in the
    column's CRS by the row's matrix; its faces are its primitives' indices, shifted to point
    into the row's vertices.

    Attributes:
        vertices (np.ndarray[Any, np.dtype[np.float64]]): All vertices, ``(n, 3)`` float64 in the
            column's CRS and its unit, row after row.
        faces (np.ndarray[Any, np.dtype[np.int64]]): All faces, ``(m, 3)`` int64, row after row,
            with indices local to their row.
        vertex_offsets (np.ndarray[Any, np.dtype[np.int64]]): ``len(column) + 1`` offsets into
            ``vertices``: row ``i`` owns ``vertices[vertex_offsets[i]:vertex_offsets[i + 1]]``.
        face_offsets (np.ndarray[Any, np.dtype[np.int64]]): The same for ``faces``.
        present (np.ndarray[Any, np.dtype[np.int64]]): The indices of the rows that have a mesh.
        primitive_offsets (np.ndarray[Any, np.dtype[np.int64]]): ``len(column) + 1`` offsets into
            the primitives: row ``i`` has primitives ``primitive_offsets[i]`` up to
            ``primitive_offsets[i + 1]``.
        primitive_face_offsets (np.ndarray[Any, np.dtype[np.int64]]): One more offset than there
            are primitives, into ``faces``: primitive ``p`` owns the faces
            ``faces[primitive_face_offsets[p]:primitive_face_offsets[p + 1]]``.
        materials (pl.Series): The ``material`` of every primitive, in order
            (``bimpolars.MATERIAL_DTYPE``).
    """

    vertices: np.ndarray[Any, np.dtype[np.float64]]
    faces: np.ndarray[Any, np.dtype[np.int64]]
    vertex_offsets: np.ndarray[Any, np.dtype[np.int64]]
    face_offsets: np.ndarray[Any, np.dtype[np.int64]]
    present: np.ndarray[Any, np.dtype[np.int64]]
    primitive_offsets: np.ndarray[Any, np.dtype[np.int64]]
    primitive_face_offsets: np.ndarray[Any, np.dtype[np.int64]]
    materials: pl.Series

    def row(self, index: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The ``(vertices, faces)`` of one row, as views into the flat arrays."""
        return (
            self.vertices[self.vertex_offsets[index] : self.vertex_offsets[index + 1]],
            self.faces[self.face_offsets[index] : self.face_offsets[index + 1]],
        )


def mesh_storage(mesh: pl.Series) -> pl.Series:
    """The ``MESH_DTYPE`` Struct of a ``mesh`` column, without its CRS.

    Args:
        mesh (pl.Series): A ``bimpolars.Mesh`` column, or its ``MESH_DTYPE`` storage.

    Returns:
        pl.Series: The storage.

    Raises:
        TypeError: If the column is neither.
    """
    if isinstance(mesh.dtype, Mesh):
        return mesh.ext.storage()
    if mesh.dtype != MESH_DTYPE:
        raise TypeError(
            f"a mesh column must be a bimpolars.Mesh or bimpolars.MESH_DTYPE, not {mesh.dtype}"
        )
    return mesh


def mesh_arrays(mesh: pl.Series) -> MeshArrays:
    """Reads a ``mesh`` column into flat numpy arrays in its CRS, without boxing a coordinate.

    Args:
        mesh (pl.Series): A ``bimpolars.Mesh`` column, or its ``MESH_DTYPE`` storage; nulls
            allowed.

    Returns:
        MeshArrays: The arrays and the offsets that slice them per row; see ``MeshArrays``.

    Raises:
        TypeError: If the column is no mesh column.
        ValueError: If a mesh has no matrix, or a null primitive, positions or indices.
        ValueError: If a primitive's indices are not three per triangle or point past its positions.
    """
    storage = mesh_storage(mesh)
    rows = len(storage)
    has_mesh = storage.is_not_null().to_numpy()
    primitives = storage.struct.field("primitives")
    primitive_counts = _counts(primitives) * has_mesh
    flat = primitives.filter(pl.Series(primitive_counts > 0)).explode()
    if flat.null_count():
        raise ValueError("a mesh has a null primitive")
    positions = flat.struct.field("positions")
    indices = flat.struct.field("indices")
    position_counts = _counts(positions)
    index_counts = _counts(indices)
    if (index_counts % 3).any():
        raise ValueError("a primitive's indices must be three per triangle")
    local = _values(positions, position_counts.sum(), "positions").reshape(-1, 3)
    flat_indices = _values(indices, index_counts.sum(), "indices").astype(np.int64)
    if len(flat_indices) and (
        (flat_indices < 0).any() or (flat_indices >= np.repeat(position_counts, index_counts)).any()
    ):
        raise ValueError("an index of a primitive points past its positions")

    matrices = _matrices(storage, has_mesh)
    primitive_rows = np.repeat(np.arange(rows), primitive_counts)
    vertex_rows = np.repeat(primitive_rows, position_counts)
    vertices = _apply(matrices, vertex_rows, local)

    face_counts = index_counts // 3
    vertex_offsets = _offsets(np.bincount(primitive_rows, position_counts, minlength=rows))
    face_offsets = _offsets(np.bincount(primitive_rows, face_counts, minlength=rows))
    primitive_starts = _offsets(position_counts)[:-1] - vertex_offsets[primitive_rows]
    faces = flat_indices.reshape(-1, 3) + np.repeat(primitive_starts, face_counts)[:, None]
    return MeshArrays(
        vertices,
        faces,
        vertex_offsets,
        face_offsets,
        np.flatnonzero(has_mesh),
        _offsets(primitive_counts),
        _offsets(face_counts),
        flat.struct.field("material"),
    )


def mesh_frame(meshes: Sequence[SourceMesh], *, unit: float) -> pl.DataFrame:
    """Builds the ``mesh`` and ``bbox`` columns of rows that have geometry.

    Each mesh becomes one glTF mesh with one primitive per style and the matrix that places it.
    A style's sRGB colour becomes the material's ``base_color`` in linear RGB, as glTF defines
    it, with the opacity unchanged. The positions are the source's own coordinates in metres,
    y up, rounded to ``POSITION_STEP``, as float32; the matrix takes them into the BIM CRS, z up
    and in its unit.
    A mesh without a matrix of its own (vertices in the BIM CRS already), or whose vertices lie
    past ``LOCAL_LIMIT``, is placed at the centre of its bounding box. The ``bbox`` is that of
    the stored mesh, as ``mesh_arrays`` reads it back, so that it covers everything derived from
    the mesh; it lies within about ten micrometres of the source's own bounds.

    Args:
        meshes (Sequence[SourceMesh]): One mesh per row with geometry, each with at least one
            vertex and one face.
        unit (float): How many metres one unit of the BIM CRS is.

    Returns:
        pl.DataFrame: A frame with the columns ``mesh`` (``bimpolars.MESH_DTYPE``, without a CRS)
        and ``bbox`` (``bimpolars.BBOX_DTYPE``), one row per mesh, in order. Gather it into
        place for the rows without geometry.

    Raises:
        ValueError: If a mesh has no faces, or a face points past its vertices.
        ValueError: If a vertex is not finite, or the styles do not cover the faces exactly.
    """
    matrices = np.empty((len(meshes), 4, 4))
    positions: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    position_counts: list[int] = []
    indices: list[np.ndarray[Any, np.dtype[np.uint32]]] = []
    index_counts: list[int] = []
    primitive_counts = np.zeros(len(meshes), dtype=np.int64)
    names: list[str | None] = []
    colours: list[Rgba] = []
    for row, mesh in enumerate(meshes):
        vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
        if len(faces) == 0 or len(vertices) == 0:
            raise ValueError("a mesh needs at least one vertex and one face")
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("a face of a mesh points past its vertices")
        if not np.isfinite(vertices).all():
            raise ValueError("a mesh has a vertex that is not finite")
        placement = np.eye(4) if mesh.matrix is None else mesh.matrix
        used = vertices[np.unique(faces)]
        low, high = used.min(axis=0), used.max(axis=0)
        if mesh.matrix is None or max(np.abs(low).max(), np.abs(high).max()) * unit > LOCAL_LIMIT:
            centre = (low + high) / 2
            vertices = vertices - centre
            placement = placement @ _translation(centre)
        local = _rounded(vertices * unit @ _Z_UP_TO_Y_UP.T)
        matrices[row] = placement @ _scaling(1 / unit) @ _Y_UP_TO_Z_UP
        start = 0
        for style, count in mesh.styles:
            block = faces[start : start + count]
            start += count
            if count == 0:
                continue
            kept, inverse = np.unique(block, return_inverse=True)
            positions.append(local[kept])
            position_counts.append(len(kept))
            indices.append(inverse.astype(np.uint32).ravel())
            index_counts.append(3 * count)
            names.append(style.name)
            colours.append(style.rgba)
            primitive_counts[row] += 1
        if start != len(faces):
            raise ValueError(f"the styles of a mesh cover {start} of its {len(faces)} faces")
    return _columns(
        matrices,
        primitive_counts,
        np.concatenate(positions) if positions else np.empty((0, 3), dtype=np.float32),
        np.array(position_counts, dtype=np.int64),
        np.concatenate(indices) if indices else np.empty(0, dtype=np.uint32),
        np.array(index_counts, dtype=np.int64),
        pl.DataFrame(
            [
                pl.Series("name", names, dtype=pl.String),
                pl.Series("base_color", _linear(np.array(colours).reshape(-1, 4))),
            ]
        ).select(
            pl.struct(
                pl.col("name"),
                pl.col("base_color").cast(pl.Array(pl.Float32, 4)),
                _NO_FLOAT.alias("metallic"),
                _NO_FLOAT.alias("roughness"),
                pl.lit(None, dtype=pl.Boolean).alias("double_sided"),
            ).alias("material")
        )["material"],
    )


def placed_meshes(mesh: pl.Series, matrices: np.ndarray[Any, np.dtype[np.float64]]) -> pl.DataFrame:
    """Gives a ``mesh`` column new matrices, keeping its primitives as they are.

    Args:
        mesh (pl.Series): A ``bimpolars.Mesh`` column or its storage, without nulls.
        matrices (np.ndarray[Any, np.dtype[np.float64]]): ``(len(mesh), 4, 4)``: the new matrix of
            every row, from its positions into the target.

    Returns:
        pl.DataFrame: The ``mesh`` (``MESH_DTYPE``) and ``bbox`` columns of the moved meshes.
    """
    storage = mesh_storage(mesh)
    primitives = storage.struct.field("primitives")
    flat = primitives.explode()
    positions = flat.struct.field("positions")
    indices = flat.struct.field("indices")
    return _columns(
        np.asarray(matrices, dtype=np.float64),
        _counts(primitives),
        positions.explode().to_numpy().reshape(-1, 3),
        _counts(positions),
        indices.explode().to_numpy(),
        _counts(indices),
        flat.struct.field("material"),
    )


LAYOUT_3_MESH_DTYPE = pl.Struct(
    {
        "vertices": pl.List(pl.Float64),
        "faces": pl.List(pl.UInt32),
        "styles": pl.List(
            pl.Struct({"name": pl.String, "rgba": pl.Array(pl.Float64, 4), "face_count": pl.UInt32})
        ),
    }
)
"""The ``mesh`` of Parquet layouts 1 to 3: flat vertices in the BIM CRS, faces sorted by style,
and per style its name, colour and face count."""


def layout_3_meshes(mesh: pl.Series, *, unit: float) -> pl.DataFrame:
    """Turns a ``mesh`` column of Parquet layouts 1 to 3 into ``MESH_DTYPE``, with its bbox.

    Args:
        mesh (pl.Series): A ``LAYOUT_3_MESH_DTYPE`` column, nulls allowed.
        unit (float): How many metres one unit of the BIM CRS is.

    Returns:
        pl.DataFrame: The ``mesh`` (``MESH_DTYPE``, each placed at the centre of its bounding
        box) and ``bbox`` columns as ``mesh_frame`` builds them, one row per row of ``mesh``,
        null where it had no mesh or one without faces.

    Raises:
        ValueError: If a mesh has null coordinates or its styles do not cover its faces.
        ValueError: If a face points past its vertices.
    """
    vertices = mesh.struct.field("vertices")
    faces = mesh.struct.field("faces")
    vertex_counts = _counts(vertices) // 3
    face_counts = _counts(faces) // 3
    flat_vertices = _values(vertices, 3 * vertex_counts.sum(), "vertices").reshape(-1, 3)
    flat_faces = _values(faces, 3 * face_counts.sum(), "faces").reshape(-1, 3)
    vertex_offsets, face_offsets = _offsets(vertex_counts), _offsets(face_counts)
    styles = mesh.struct.field("styles").to_list()
    meshes = []
    rows = []
    for row in np.flatnonzero((vertex_counts > 0) & (face_counts > 0)):
        meshes.append(
            SourceMesh(
                flat_vertices[vertex_offsets[row] : vertex_offsets[row + 1]],
                flat_faces[face_offsets[row] : face_offsets[row + 1]].astype(np.uint32),
                [
                    (Style(style["name"], _rgba(style["rgba"])), style["face_count"])
                    for style in styles[row] or []
                ],
            )
        )
        rows.append(row)
    stored = mesh_frame(meshes, unit=unit)
    positions = np.full(len(mesh), None, dtype=object)
    positions[rows] = np.arange(len(rows))
    return stored[pl.Series(positions.tolist(), dtype=pl.UInt32)]


def _columns(
    matrices: np.ndarray[Any, np.dtype[np.float64]],
    primitive_counts: np.ndarray[Any, np.dtype[np.int64]],
    positions: np.ndarray[Any, np.dtype[np.float32]],
    position_counts: np.ndarray[Any, np.dtype[np.int64]],
    indices: np.ndarray[Any, np.dtype[np.uint32]],
    index_counts: np.ndarray[Any, np.dtype[np.int64]],
    materials: pl.Series,
) -> pl.DataFrame:
    """Assembles the ``mesh`` and ``bbox`` columns from flat arrays and their counts.

    The bbox is that of the stored meshes, so that it covers what ``mesh_arrays`` gives back.
    """
    rows = len(matrices)
    if rows == 0:
        return pl.DataFrame(
            [
                pl.Series(MESH_COLUMN, [], dtype=MESH_DTYPE),
                pl.Series(BBOX_COLUMN, [], dtype=_BBOX_STORAGE),
            ]
        )
    primitives = pl.DataFrame(
        [
            _lists(pl.Series(positions.astype(np.float32)), position_counts).alias("positions"),
            _lists(pl.Series(indices.astype(np.uint32)), index_counts).alias("indices"),
            materials.alias("material"),
        ]
    ).select(
        pl.struct(
            pl.col("positions"), _NO_NORMALS.alias("normals"), pl.col("indices"), pl.col("material")
        ).alias("primitive")
    )["primitive"]
    primitive_rows = np.repeat(np.arange(rows), primitive_counts)
    vertices = _apply(
        matrices, np.repeat(primitive_rows, position_counts), positions.astype(np.float64)
    )
    starts = _offsets(np.bincount(primitive_rows, position_counts, minlength=rows))[:-1]
    low = np.minimum.reduceat(vertices, starts)
    high = np.maximum.reduceat(vertices, starts)
    columns = matrices.transpose(0, 2, 1).reshape(rows, 16)  # glTF's column-major order
    return pl.DataFrame(
        [
            pl.Series("matrix", columns, dtype=pl.Array(pl.Float64, 16)),
            _lists(primitives, primitive_counts).alias("primitives"),
            *(pl.Series(name, low[:, axis]) for axis, name in enumerate(("xmin", "ymin", "zmin"))),
            *(pl.Series(name, high[:, axis]) for axis, name in enumerate(("xmax", "ymax", "zmax"))),
        ]
    ).select(
        pl.struct("matrix", "primitives").cast(MESH_DTYPE).alias(MESH_COLUMN),
        pl.struct("xmin", "ymin", "zmin", "xmax", "ymax", "zmax").alias(BBOX_COLUMN),
    )


_BBOX_STORAGE = pl.Struct(
    {name: pl.Float64 for name in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")}
)


def _lists(values: pl.Series, counts: np.ndarray[Any, np.dtype[np.int64]]) -> pl.Series:
    """Splits flat values into one list per count; every count must be at least one."""
    groups = np.repeat(np.arange(len(counts)), counts)
    frame = pl.DataFrame([pl.Series("group", groups), values.alias("value")])
    return frame.group_by("group", maintain_order=True).agg(pl.col("value"))["value"]


def _rgba(values: Sequence[float]) -> Rgba:
    return (values[0], values[1], values[2], values[3])


def _linear(rgba: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float32]]:
    """SRGB colours with opacity as linear ones, the opacity unchanged (IEC 61966-2-1)."""
    rgb = rgba[:, :3]
    curve = ((np.maximum(rgb, 0.04045) + 0.055) / 1.055) ** 2.4
    linear = rgba.copy()
    linear[:, :3] = np.where(rgb <= 0.04045, rgb / 12.92, curve)
    return linear.astype(np.float32)


def _counts(lists: pl.Series) -> np.ndarray[Any, np.dtype[np.int64]]:
    """The length of every list, zero for a null."""
    return lists.list.len().fill_null(0).cast(pl.Int64).to_numpy()


def _values(lists: pl.Series, expected: Any, name: str) -> np.ndarray[Any, Any]:
    """The values of the non-empty lists, one after the other, checked against their count."""
    values = lists.filter(lists.list.len() > 0).explode()
    if values.null_count() or len(values) != expected:
        raise ValueError(f"a primitive has null {name}")
    return values.to_numpy()


def _matrices(
    storage: pl.Series, has_mesh: np.ndarray[Any, np.dtype[np.bool_]]
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Every row's matrix as a 4x4 array, NaN for the rows without a mesh."""
    field = storage.struct.field("matrix")
    if (field.is_null().to_numpy() & has_mesh).any():
        raise ValueError("a mesh has no matrix")
    matrices = np.full((len(storage), 4, 4), np.nan)
    present = field.filter(pl.Series(has_mesh)).to_numpy().reshape(-1, 4, 4)
    matrices[has_mesh] = present.transpose(0, 2, 1)  # glTF's column-major order
    return matrices


def _apply(
    matrices: np.ndarray[Any, np.dtype[np.float64]],
    rows: np.ndarray[Any, np.dtype[np.int64]],
    local: np.ndarray[Any, Any],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Places every local point with the matrix of its row, one axis at a time."""
    local = np.asarray(local, dtype=np.float64)
    placed = np.empty((len(local), 3))
    for axis in range(3):
        row = matrices[:, axis]
        placed[:, axis] = (
            row[rows, 0] * local[:, 0]
            + row[rows, 1] * local[:, 1]
            + row[rows, 2] * local[:, 2]
            + row[rows, 3]
        )
    return placed


def _rounded(local: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Local positions in metres, rounded to ``POSITION_STEP``, as float32."""
    return (np.round(local / POSITION_STEP) * POSITION_STEP).astype(np.float32)


def _offsets(counts: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.int64]]:
    """The offsets of consecutive blocks of these sizes, one more than there are blocks."""
    return np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])


def _translation(offset: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, Any]:
    matrix = np.eye(4)
    matrix[:3, 3] = offset
    return matrix


def _scaling(factor: float) -> np.ndarray[Any, Any]:
    return np.diag([factor, factor, factor, 1.0])
