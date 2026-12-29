"""GeoParquet: the geo metadata and what DuckDB makes of the written file."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pyproj
import pytest
import shapely

from bimpolars import bim_crs, read_parquet, simple_features, write_parquet
from bimpolars.crs import CRS84H
from bimpolars.frame import METADATA_KEY, bim_projjson
from bimpolars.geometry import GEOG_CRS, crs_label, from_geometries
from bimpolars.geoparquet import (
    GEO_METADATA_KEY,
    GEOMETRY_COLUMNS,
    GEOPARQUET_VERSION,
    _wkb_geometry_types,
    geo_metadata,
)
from tests.reading import read_geometry
from tests.synthetic import SPATIAL, box, model


@pytest.fixture
def small() -> pl.DataFrame:
    column = {"id": "column", "class": "IfcColumn", "container": "storey"}
    column["mesh"] = box(10, 20, 3200, 510, 820, 6000)
    slab = {"id": "slab", "class": "IfcSlab", "container": "storey"}
    slab["mesh"] = box(-1000, -1000, 2800, 1000, 1000, 3200)
    return simple_features(model([*SPATIAL, column, slab]))


def test_a_frame_without_geometry_has_no_geo_metadata(small: pl.DataFrame) -> None:
    assert geo_metadata(small.drop("footprint")) is None


def test_geo_metadata(small: pl.DataFrame) -> None:
    geo = geo_metadata(small)
    assert geo is not None
    assert geo["version"] == GEOPARQUET_VERSION
    assert geo["primary_column"] == "footprint"
    assert list(geo["columns"]) == ["footprint"]
    column = geo["columns"]["footprint"]
    assert column["encoding"] == "WKB"
    assert column["geometry_types"] == ["MultiPolygon Z"]
    assert column["crs"] == bim_projjson(small)
    assert column["bbox"] == [-1000.0, -1000.0, 1000.0, 1000.0]
    assert column["covering"] == {
        "bbox": {
            "xmin": ["bbox", "xmin"],
            "ymin": ["bbox", "ymin"],
            "xmax": ["bbox", "xmax"],
            "ymax": ["bbox", "ymax"],
        }
    }
    json.dumps(geo)


def lon_lat_square(lon: float, lat: float, z: float, size: float = 1e-5) -> shapely.Polygon:
    return shapely.Polygon(
        [(lon, lat, z), (lon + size, lat, z), (lon + size, lat + size, z), (lon, lat + size, z)]
    )


def with_geog_column(
    small: pl.DataFrame, geometries: list[shapely.Geometry | None]
) -> pl.DataFrame:
    return small.with_columns(from_geometries("geog", geometries, GEOG_CRS))


def test_geog_is_the_primary_column_in_its_own_crs(small: pl.DataFrame, tmp_path: Path) -> None:
    """A geog column (bimpolars.geobim.with_geog) comes first, in OGC:CRS84h, with the bounds
    of its own coordinates and without the model-CRS bbox as its covering."""
    assert GEOMETRY_COLUMNS == ("geog", "footprint", "lightbim")
    squares = [
        None,
        None,
        None,
        lon_lat_square(5.46, 51.44, 60.0),
        lon_lat_square(5.47, 51.45, 61.0),
    ]
    frame = with_geog_column(small, squares)
    assert crs_label(frame.schema["geog"]) == GEOG_CRS
    geo = geo_metadata(frame)
    assert geo is not None
    assert geo["primary_column"] == "geog"
    assert list(geo["columns"]) == ["geog", "footprint"]
    geog = geo["columns"]["geog"]
    assert geog["encoding"] == "WKB"
    assert geog["geometry_types"] == ["MultiPolygon Z"]
    assert geog["crs"] == CRS84H
    assert geog["bbox"] == pytest.approx([5.46, 51.44, 5.47001, 51.45001])
    assert "covering" not in geog
    footprint = geo["columns"]["footprint"]
    assert footprint["crs"] == bim_projjson(small)
    assert footprint["bbox"] == [-1000.0, -1000.0, 1000.0, 1000.0]
    assert footprint["covering"]["bbox"]["xmin"] == ["bbox", "xmin"]
    json.dumps(geo)

    # Without a geometry, or with empty ones only, geog has no bounds
    nothing = geo_metadata(with_geog_column(small, [None] * 5))
    assert nothing is not None and "bbox" not in nothing["columns"]["geog"]
    assert nothing["columns"]["geog"]["geometry_types"] == []
    empty = shapely.from_wkt("POLYGON Z EMPTY")
    empties = geo_metadata(with_geog_column(small, [None, None, None, empty, empty]))
    assert empties is not None and "bbox" not in empties["columns"]["geog"]
    assert empties["columns"]["geog"]["geometry_types"] == ["MultiPolygon Z"]
    # An empty geometry next to a real one does not widen the bounds
    mixed = geo_metadata(with_geog_column(small, [None, None, None, squares[3], empty]))
    assert mixed is not None
    assert mixed["columns"]["geog"]["bbox"] == pytest.approx([5.46, 51.44, 5.46001, 51.44001])
    # geog alone is a GeoParquet geometry too
    alone = geo_metadata(frame.drop("footprint"))
    assert alone is not None and list(alone["columns"]) == ["geog"]

    # Written, read back, and read by DuckDB with a CRS per column
    bimdf = frame
    path = tmp_path / "geog.parquet"
    write_parquet(bimdf, path)
    assert json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY]) == geo
    assert read_parquet(path).equals(bimdf)
    geog_crs, geogs = read_geometry(path, "geog")
    assert geog_crs == pyproj.CRS("OGC:CRS84h")
    assert read_geometry(path, "footprint")[0] == bim_crs(small)
    shapes = [shape for shape in geogs.values() if shape is not None]
    assert shapely.has_z(shapes).all()
    assert shapes[0].bounds == pytest.approx((5.46, 51.44, 5.46001, 51.44001))


def test_geo_metadata_without_a_bbox_column(small: pl.DataFrame) -> None:
    geo = geo_metadata(small.drop("bbox"))
    assert geo is not None
    column = geo["columns"]["footprint"]
    assert "covering" not in column
    assert column["bbox"] == [-1000.0, -1000.0, 1000.0, 1000.0]  # of its own coordinates
    renamed = small.with_columns(
        pl.col("bbox").ext.storage().struct.rename_fields(["a", "b", "c", "d", "e", "f"])
    )
    geo = geo_metadata(renamed)
    assert geo is not None
    assert "covering" not in geo["columns"]["footprint"]
    with pytest.raises(TypeError, match="geopolars geometry"):
        geo_metadata(small.with_columns(footprint=pl.lit("POLYGON EMPTY")))


def test_wkb_geometry_types() -> None:
    multipolygon = shapely.MultiPolygon([shapely.box(0, 0, 1, 1)])
    polygon_z = shapely.to_wkb(shapely.force_3d(shapely.box(0, 0, 1, 1), z=2), flavor="iso")
    multi_z = shapely.to_wkb(shapely.force_3d(multipolygon, z=2), flavor="iso")
    point_big_endian = shapely.to_wkb(shapely.Point(1, 2), byte_order=0)
    series = pl.Series([polygon_z, None, multi_z, polygon_z, point_big_endian], dtype=pl.Binary)
    assert _wkb_geometry_types(series) == ["Point", "Polygon Z", "MultiPolygon Z"]
    assert _wkb_geometry_types(pl.Series([None], dtype=pl.Binary)) == []
    assert _wkb_geometry_types(pl.Series([], dtype=pl.Binary)) == []
    with_m = shapely.to_wkb(shapely.from_wkt("POINT M (1 2 3)"), flavor="iso")
    with pytest.raises(ValueError, match="M coordinates"):
        _wkb_geometry_types(pl.Series([with_m], dtype=pl.Binary))
    with pytest.raises(ValueError, match="not WKB"):
        _wkb_geometry_types(pl.Series([b"PAR1"], dtype=pl.Binary))
    with pytest.raises(ValueError, match="unknown"):
        _wkb_geometry_types(pl.Series([b"\x01\x63\x00\x00\x00"], dtype=pl.Binary))


def test_extended_wkb_is_refused() -> None:
    # GeoParquet's WKB is ISO WKB: the PostGIS flavour with the Z, M or SRID flag is refused
    with_z = shapely.to_wkb(shapely.force_3d(shapely.box(0, 0, 1, 1), z=2), flavor="extended")
    with_srid = shapely.to_wkb(shapely.set_srid(shapely.Point(1, 2), 28992), include_srid=True)
    for extended in (with_z, with_srid):
        with pytest.raises(ValueError, match="extended WKB"):
            _wkb_geometry_types(pl.Series([extended], dtype=pl.Binary))
    plain = shapely.to_wkb(shapely.box(0, 0, 1, 1), flavor="extended")  # 2D: no flag set
    assert _wkb_geometry_types(pl.Series([plain], dtype=pl.Binary)) == ["Polygon"]


def test_write_parquet_writes_geoparquet(small: pl.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "small.parquet"
    write_parquet(small, path)
    metadata = pl.read_parquet_metadata(path)
    assert json.loads(metadata[GEO_METADATA_KEY]) == geo_metadata(small)
    assert json.loads(metadata[METADATA_KEY]) == {
        "version": 4,
        "columns": {"mesh": {"crs": bim_projjson(small)}},
    }
    back = read_parquet(path)
    assert back.equals(small)
    assert back.schema == small.schema
    plain = tmp_path / "plain.parquet"
    write_parquet(small.drop("footprint", "footprint_ref"), plain)
    assert GEO_METADATA_KEY not in pl.read_parquet_metadata(plain)


def test_wkb_is_a_byte_array_column(small: pl.DataFrame, tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "small.parquet"
    write_parquet(small, path)
    schema = pq.read_schema(path)
    assert str(schema.field("footprint").type) in ("binary", "large_binary")
    assert GEO_METADATA_KEY.encode() in pq.read_metadata(path).metadata


def test_duckdb_reads_the_crs_and_the_bbox_covering(
    sixty5_structural_features: pl.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "sixty5.parquet"
    write_parquet(sixty5_structural_features, path)
    crs, footprints = read_geometry(path, "footprint")
    assert len(footprints) == 2687
    assert crs == bim_crs(sixty5_structural_features)
    assert crs.axis_info[0].unit_name == "millimetre"
    shapes = [shape for shape in footprints.values() if shape is not None]
    assert len(shapes) == 2687 - 40
    assert shapely.has_z(shapes).all()
    assert {shape.geom_type for shape in shapes} == {"MultiPolygon"}
    # The bbox covering: a window of 5 m around a column of the first storey
    frame = sixty5_structural_features
    column = frame.filter(pl.col("class") == "IfcColumn").row(0, named=True)["bbox"]
    window = (
        column["xmin"] - 5000,
        column["ymin"] - 5000,
        column["xmax"] + 5000,
        column["ymax"] + 5000,
    )
    geo = json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY])
    # The fields the metadata names, as a GeoParquet reader finds them
    xmin, ymin, xmax, ymax = (
        ".".join(geo["columns"]["footprint"]["covering"]["bbox"][field])
        for field in ("xmin", "ymin", "xmax", "ymax")
    )
    _, in_window = read_geometry(
        path,
        "footprint",
        where=f"{xmin} <= {window[2]} AND {ymin} <= {window[3]} "
        f"AND {xmax} >= {window[0]} AND {ymax} >= {window[1]}",
    )
    bbox = pl.col("bbox").ext.storage().struct
    expected = frame.filter(
        (bbox.field("xmin") <= window[2])
        & (bbox.field("ymin") <= window[3])
        & (bbox.field("xmax") >= window[0])
        & (bbox.field("ymax") >= window[1])
    )
    assert 0 < len(in_window) < len(footprints)
    assert set(in_window) == set(expected["id"])
    assert shapely.intersects(list(in_window.values()), shapely.box(*window)).all()


def test_duckdb_spatial_reads_the_footprints(
    sixty5_structural_features: pl.DataFrame, tmp_path: Path
) -> None:
    duckdb = pytest.importorskip("duckdb")
    connection = duckdb.connect()
    try:
        connection.install_extension("spatial")
        connection.load_extension("spatial")
    except duckdb.Error as error:  # the extension repository is not reachable everywhere
        pytest.skip(f"DuckDB spatial extension unavailable: {error}")
    path = tmp_path / "sixty5.parquet"
    write_parquet(sixty5_structural_features, path)
    source = f"read_parquet('{path.as_posix()}')"
    types = connection.execute(
        f"SELECT ST_GeometryType(footprint) AS type, count(*) AS n FROM {source} "
        "WHERE footprint IS NOT NULL GROUP BY 1"
    ).fetchall()
    assert {str(kind): n for kind, n in types} == {"MULTIPOLYGON": 2647}
    nulls = connection.execute(f"SELECT count(*) FROM {source} WHERE footprint IS NULL")
    assert nulls.fetchone() == (40,)
    covered = connection.execute(
        f"SELECT count(*) FROM {source} WHERE footprint IS NOT NULL AND NOT "
        "ST_Within(footprint, ST_MakeEnvelope(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax))"
    )
    assert covered.fetchone() == (0,)
    geo = connection.execute(
        f"SELECT decode(value) FROM parquet_kv_metadata('{path.as_posix()}') "
        "WHERE decode(key) = 'geo'"
    ).fetchone()
    assert geo is not None
    assert json.loads(geo[0])["primary_column"] == "footprint"
