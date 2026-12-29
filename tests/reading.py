"""Reads a written GeoParquet file with DuckDB, independently of bimpolars."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pyproj
import shapely


def read_geometry(
    path: Path, column: str, where: str = "true"
) -> tuple[pyproj.CRS, dict[str, shapely.Geometry | None]]:
    """The CRS of a geometry column, and its geometry per ``id``.

    DuckDB's core reads the ``geo`` metadata, so this needs no spatial extension.
    """
    with duckdb.connect() as connection:
        rows = connection.execute(
            f"SELECT id, ST_AsWKB({column})::BLOB, ST_CRS({column}) "
            f"FROM read_parquet('{path.as_posix()}') WHERE {where}"
        ).fetchall()
    (crs,) = {crs for _, _, crs in rows if crs is not None}
    shapes = {id_: None if wkb is None else shapely.from_wkb(wkb) for id_, wkb, _ in rows}
    return pyproj.CRS.from_user_input(crs), shapes
