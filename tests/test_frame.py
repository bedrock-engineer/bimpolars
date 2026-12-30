import io
import json

import geopolars as geo
import polars as pl
import pyproj
import pytest
import shapely

import bimpolars as bim
from bimpolars import (
    BBOX_DTYPE,
    MESH_DTYPE,
    Mesh,
    bim_crs,
    engineering_crs,
    properties_series,
    read_parquet,
    set_crs,
    write_parquet,
)
from bimpolars.frame import CRS_COLUMN, METADATA_KEY, MODEL_COLUMNS, bim_projjson, crs_text
from bimpolars.geometry import OLD_MESH_EXTENSION, as_wkb, crs_label, from_geometries
from bimpolars.geoparquet import GEO_METADATA_KEY
from bimpolars.mesh import LAYOUT_3_MESH_DTYPE
from tests.synthetic import mesh_rows, stored

SLAB = {
    "vertices": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    "faces": [0, 1, 2, 1, 3, 2],
    "styles": [
        {"name": "Concrete", "rgba": [0.5, 0.5, 0.5, 1.0], "face_count": 1},
        {"name": None, "rgba": [0.7, 0.7, 0.7, 1.0], "face_count": 1},
    ],
}
"""A slab of two triangles in two styles, as bimpolars stored a mesh up to layout 3."""


@pytest.fixture
def small() -> pl.DataFrame:
    geometry = stored([None, SLAB])
    frame = pl.DataFrame(
        [
            pl.Series("id", ["storey", "slab"]),
            pl.Series("parent_id", [None, "storey"]),
            pl.Series("class", ["IfcBuildingStorey", "IfcSlab"], dtype=pl.Categorical),
            properties_series(
                [
                    {"name": "Level 0", "elevation": 0.0},
                    {"Pset_SlabCommon": {"LoadBearing": True}},
                ]
            ),
            pl.Series("native_geom", [None, None], dtype=pl.Null),
            geometry["mesh"],
            geometry["bbox"],
        ]
    )
    return set_crs(frame, engineering_crs("Small model", unit="millimetre"))


def test_the_crs_is_in_the_geometry_dtypes(small: pl.DataFrame) -> None:
    assert type(small) is pl.DataFrame
    assert small.columns == list(MODEL_COLUMNS)
    text = crs_text(bim_projjson(small))
    assert isinstance(small.schema["bbox"], geo.BoxXYZ)
    assert crs_label(small.schema["bbox"]) == text
    assert small.schema["bbox"].ext_storage() == BBOX_DTYPE
    assert small.schema["mesh"] == Mesh(crs=text)
    assert small.schema["mesh"].ext_storage() == MESH_DTYPE
    assert "ext[bedrock.geomesh]" in str(small.select("mesh"))
    assert bim_projjson(small)["type"] == "EngineeringCRS"
    assert bim_crs(small) == pyproj.CRS.from_json_dict(bim_projjson(small))
    # the mesh alone carries the CRS too
    assert bim_crs(small.drop("bbox")) == bim_crs(small)


def test_polars_methods_keep_the_crs(small: pl.DataFrame) -> None:
    slabs = small.filter(pl.col("class") == "IfcSlab")
    assert bim_crs(slabs) == bim_crs(small)
    assert bim_crs(small.with_columns(one=pl.lit(1))) == bim_crs(small)
    assert bim_crs(small.join(slabs.select("id", slab=pl.lit(True)), on="id")) == bim_crs(small)
    assert bim_crs(small.head(0)) == bim_crs(small)  # an empty frame keeps it in its dtypes
    declared = small.pipe(set_crs, "EPSG:7415")
    assert bim_crs(declared) == pyproj.CRS("EPSG:7415")


def test_a_frame_without_one_bim_crs_is_refused(small: pl.DataFrame) -> None:
    with pytest.raises(TypeError, match="polars DataFrame, not list"):
        bim_crs([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="none of them"):
        bim_crs(small.drop("bbox", "mesh"))
    with pytest.raises(ValueError, match=r"bbox, mesh column names no CRS.*set_crs"):
        bim_crs(as_wkb(small))  # a plain Struct bbox names no CRS
    rd = set_crs(small, "EPSG:7415")
    square = shapely.force_3d(shapely.box(0, 0, 1, 1), 0)
    footprint = from_geometries("footprint", [None, square], crs_text(bim_projjson(rd)))
    with pytest.raises(ValueError, match=r"different CRSs: bbox 'Small model'.*to_crs"):
        bim_crs(small.with_columns(footprint))
    # every bimpolars function checks its frame the same way
    with pytest.raises(ValueError, match="none of them"):
        bim.to_crs(small.drop("bbox", "mesh"), "EPSG:7415")
    with pytest.raises(ValueError, match="different CRSs"):
        bim.with_footprint(small.with_columns(footprint))
    with pytest.raises(ValueError, match="names no CRS"):
        bim.element_meshes_glb(as_wkb(small))


def test_set_crs_labels_a_frame_in_any_form(small: pl.DataFrame) -> None:
    bare = as_wkb(small)
    rd_nap = pyproj.CRS("EPSG:7415")
    for crs in ("EPSG:7415", 7415, rd_nap, rd_nap.to_wkt()):
        assert bim_crs(set_crs(bare, crs)) == rd_nap
    assert set_crs(bare, bim_projjson(small)).equals(small)
    crs = engineering_crs("Original")
    labelled = set_crs(bare, crs)
    crs["name"] = "Changed"
    assert bim_projjson(labelled)["name"] == "Original"  # the PROJJSON is copied
    with pytest.raises(ValueError, match="pyproj cannot read"):
        set_crs(bare, "not a CRS")
    with pytest.raises(TypeError, match="polars DataFrame"):
        set_crs([], "EPSG:7415")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BoxXYZ"):
        set_crs(small.with_columns(bbox=pl.lit(1)), "EPSG:7415")


def test_text_that_is_no_crs_is_refused(small: pl.DataFrame) -> None:
    storage = small["bbox"].ext.storage()
    for text in ("not a crs", '{"name": "no type"}', '{"type": "Nonsense"}'):
        bbox = storage.ext.to(geo.BoxXYZ(crs=text))
        with pytest.raises(ValueError, match="pyproj cannot read"):
            bim_crs(small.drop("mesh").with_columns(bbox))


def test_concat_stacks_models_in_one_crs(small: pl.DataFrame) -> None:
    both = bim.concat([small, small])
    assert bim_crs(both) == bim_crs(small)
    assert len(both) == 4
    assert both.equals(pl.concat([small, small]))  # polars stacks the same CRS text too
    with_extra = small.with_columns(extra=pl.lit(1))
    assert bim.concat([small, with_extra], how="diagonal")["extra"].to_list() == [
        None,
        None,
        1,
        1,
    ]
    with pytest.raises(ValueError, match=r"one BIM CRS.*'Small model', 'Amersfoort"):
        bim.concat([small, set_crs(small, "EPSG:7415")])
    with pytest.raises(TypeError, match="polars DataFrame"):
        bim.concat([small, "small"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="at least one"):
        bim.concat([])


def test_the_same_crs_written_two_ways_is_one_crs(small: pl.DataFrame) -> None:
    rd = set_crs(small, "EPSG:7415")
    sorted_keys = json.loads(json.dumps(bim_projjson(rd), sort_keys=True))
    other_text = set_crs(small, sorted_keys)
    assert crs_label(other_text.schema["bbox"]) != crs_label(rd.schema["bbox"])
    both = bim.concat([rd, other_text])
    assert both.schema == rd.schema  # relabelled with the first model's text
    # Engineering CRSs that differ only by name are two CRSs, which pyproj's == does not tell
    other = set_crs(small, engineering_crs("Other model", unit="millimetre"))
    with pytest.raises(ValueError, match="'Small model', 'Other model'"):
        bim.concat([small, other])


def test_arrow_readers_see_the_crs(small: pl.DataFrame) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    table = pyarrow.table(small)
    assert table.num_rows == 2
    assert table.schema.field("bbox").metadata[b"ARROW:extension:name"] == b"geoarrow.box"
    assert table.schema.field("mesh").metadata[b"ARROW:extension:name"] == b"bedrock.geomesh"


def layout_4_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """The small frame with the columns bimpolars wrote up to layout 4: ``name`` and ``elevation``
    columns, ``properties`` a Struct per property set and ``container`` for the storey."""
    pset = pl.Struct({"Pset_SlabCommon": pl.Struct({"LoadBearing": pl.Boolean})})
    return frame.with_columns(
        pl.Series("name", ["Level 0", None]),
        pl.Series("elevation", [0.0, None]),
        pl.Series("footprint_ref", [None, "storey"]),
        pl.Series("properties", [None, {"Pset_SlabCommon": {"LoadBearing": True}}], dtype=pset),
    ).rename({"parent_id": "container"})


@pytest.mark.parametrize("metadata", [{METADATA_KEY: json.dumps({"version": 4})}, None])
def test_the_columns_of_layout_4_become_those_of_5(
    small: pl.DataFrame, tmp_path, metadata: dict[str, str] | None
) -> None:
    path = tmp_path / "version4.parquet"
    layout_4_columns(small).write_parquet(path, metadata=metadata)
    back = read_parquet(path)
    assert back.schema == small.schema
    assert back.equals(small)


def test_a_bim_crs_column_of_layout_2_becomes_the_label(small: pl.DataFrame, tmp_path) -> None:
    """Before geopolars the CRS was a Categorical bim_crs column after bbox (#42)."""
    text = pl.lit(crs_text(bim_projjson(small))).cast(pl.Categorical)
    layout2 = as_wkb(layout_4_columns(small)).with_columns(text.alias(CRS_COLUMN))
    path = tmp_path / "version2.parquet"
    layout2.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 2})})
    assert read_parquet(path).equals(small)
    rd = crs_text(pyproj.CRS("EPSG:7415").to_json_dict())
    mixed = layout2.with_columns(pl.Series(CRS_COLUMN, [crs_text(bim_projjson(small)), rd]))
    mixed.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 2})})
    with pytest.raises(ValueError, match=r"'Small model', 'Amersfoort.*group_by"):
        read_parquet(path)


def test_parquet_round_trip_through_a_path(small: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "small.parquet"
    write_parquet(small, path)
    back = read_parquet(path)
    assert back.equals(small)
    assert back.schema == small.schema
    metadata = json.loads(pl.read_parquet_metadata(path)[METADATA_KEY])
    # the mesh's CRS is repeated the way GeoParquet 1.1 writes a column's
    assert metadata == {"version": 5, "columns": {"mesh": {"crs": bim_projjson(small)}}}


def test_parquet_round_trip_through_a_buffer(small: pl.DataFrame) -> None:
    buffer = io.BytesIO()
    write_parquet(small, buffer)
    buffer.seek(0)
    assert read_parquet(buffer).equals(small)


def test_parquet_of_layout_version_1_gets_the_label(small: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "version1.parquet"
    metadata = {METADATA_KEY: json.dumps({"version": 1, "crs": bim_projjson(small)})}
    as_wkb(layout_4_columns(small)).write_parquet(path, metadata=metadata)
    assert read_parquet(path).equals(small)


def test_parquet_that_polars_wrote_needs_no_metadata(small: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "plain.parquet"
    small.write_parquet(path)
    assert read_parquet(path).equals(small)


def test_parquet_without_a_crs_is_refused(small: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "plain.parquet"
    as_wkb(small).write_parquet(path)
    with pytest.raises(ValueError, match=r"names a CRS.*set_crs"):
        read_parquet(path)


def test_parquet_of_another_layout_version_is_refused(small: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "future.parquet"
    small.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 6})})
    with pytest.raises(ValueError, match="layout version 6"):
        read_parquet(path)


def test_a_mesh_under_its_old_name_still_reads(small: pl.DataFrame, tmp_path) -> None:
    """Up to bimpolars 0.2 the extension type was named after bimpolars, not Bedrock."""
    metadata = small.schema["mesh"].ext_metadata()
    old_dtype = pl.Extension(OLD_MESH_EXTENSION, MESH_DTYPE, metadata)
    old = small.with_columns(pl.col("mesh").ext.storage().ext.to(old_dtype))
    path = tmp_path / "old_name.parquet"
    write_parquet(old, path)
    back = read_parquet(path)
    assert back.schema["mesh"].ext_name() == "bedrock.geomesh"
    assert back.equals(small)
    assert back.schema == small.schema
    # polars leaves the old name on, which bimpolars still takes for a mesh and can stack
    plain = pl.read_parquet(path)
    assert plain.schema["mesh"].ext_name() == OLD_MESH_EXTENSION
    assert bim_crs(plain) == bim_crs(small)
    assert mesh_rows(plain["mesh"])[1] is not None
    assert bim.concat([plain, small]).schema == small.schema


def test_the_mesh_type_rounds_no_positions(small: pl.DataFrame, tmp_path) -> None:
    """Rounding to 0.01 mm is the readers' choice (``mesh_frame``), not part of ``Mesh``."""
    exact = [[0.1234567, 0.0, 0.0], [1.0000012, 0.0, 0.0], [0.0, 1.0000034, 0.0]]
    material = {"name": None, "base_color": [0.5, 0.5, 0.5, 1.0]}
    slab = {
        "matrix": [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0],
        "primitives": [{"positions": exact, "indices": [0, 1, 2], "material": material}],
    }
    mesh = pl.Series("mesh", [None, slab], dtype=MESH_DTYPE)
    path = tmp_path / "exact.parquet"
    write_parquet(set_crs(small.with_columns(mesh), "EPSG:4978"), path)
    moved = bim.to_crs(read_parquet(path), "EPSG:4936")
    primitives = moved["mesh"].ext.storage().struct.field("primitives")
    assert primitives[1].struct.field("positions").to_list() == [
        pl.Series([exact], dtype=pl.List(pl.Array(pl.Float32, 3))).to_list()[0]
    ]


def test_write_parquet_keeps_the_callers_metadata(small: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "tagged.parquet"
    write_parquet(small, path, metadata={"source": "test"})
    metadata = pl.read_parquet_metadata(path)
    assert metadata["source"] == "test"
    assert json.loads(metadata[METADATA_KEY])["version"] == 5
    assert read_parquet(path).equals(small)


def test_parquet_of_layout_3_gets_a_mesh(small: pl.DataFrame, tmp_path) -> None:
    """Up to layout 3 the mesh was flat vertices, faces and styles in the BIM CRS (#62)."""
    path = tmp_path / "version3.parquet"
    layout3 = layout_4_columns(small).with_columns(
        pl.Series("mesh", [None, SLAB], dtype=LAYOUT_3_MESH_DTYPE)
    )
    layout3.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 3})})
    back = read_parquet(path)
    assert back.schema == small.schema
    assert back["bbox"].equals(small["bbox"])
    slab = mesh_rows(back["mesh"])[1]
    assert slab is not None
    corners = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    assert slab["vertices"][slab["faces"]].reshape(-1).tolist() == pytest.approx(
        [value for corner in corners for value in corner], abs=1e-6
    )
    assert [(s["name"], s["rgba"], s["face_count"]) for s in slab["styles"]] == [
        ("Concrete", [0.5, 0.5, 0.5, 1.0], 1),
        (None, [0.7, 0.7, 0.7, 1.0], 1),
    ]


def test_write_parquet_keeps_the_callers_geo_without_a_geometry_column(
    small: pl.DataFrame, tmp_path
) -> None:
    path = tmp_path / "own.parquet"
    own = json.dumps({"version": "1.1.0", "primary_column": "geom", "columns": {}})
    write_parquet(small, path, metadata={GEO_METADATA_KEY: own})
    assert pl.read_parquet_metadata(path)[GEO_METADATA_KEY] == own


def test_a_model_without_rows_keeps_its_crs(small: pl.DataFrame, tmp_path) -> None:
    footprint = from_geometries("footprint", [None, None], crs_text(bim_projjson(small)))
    none = small.with_columns(footprint).filter(pl.col("class") == "IfcPile")
    assert len(none) == 0
    assert bim_crs(none) == bim_crs(small)
    path = tmp_path / "none.parquet"
    write_parquet(none, path)
    geo_entry = json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY])
    assert geo_entry["columns"]["footprint"]["crs"] == bim_projjson(small)
    assert read_parquet(path).equals(none)
