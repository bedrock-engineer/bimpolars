import html
import io
import json
import re

import geopolars as geo
import polars as pl
import pyproj
import pytest
import shapely

import bimpolars as bim
from bimpolars import BBOX_DTYPE, MESH_DTYPE, BimDataFrame, Mesh, engineering_crs, read_parquet
from bimpolars.frame import CRS_COLUMN, METADATA_KEY, MODEL_COLUMNS, crs_text
from bimpolars.geometry import as_wkb, crs_label, from_geometries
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
def small() -> BimDataFrame:
    geometry = stored([None, SLAB])
    frame = pl.DataFrame(
        [
            pl.Series("id", ["storey", "slab"]),
            pl.Series("name", ["Level 0", None]),
            pl.Series("class", ["IfcBuildingStorey", "IfcSlab"], dtype=pl.Categorical),
            pl.Series(
                "properties",
                [None, {"Pset_SlabCommon": {"LoadBearing": True}}],
                dtype=pl.Struct({"Pset_SlabCommon": pl.Struct({"LoadBearing": pl.Boolean})}),
            ),
            pl.Series("container", [None, "storey"]),
            pl.Series("elevation", [0.0, None]),
            pl.Series("native_geom", [None, None], dtype=pl.Null),
            geometry["mesh"],
            geometry["bbox"],
        ]
    )
    return BimDataFrame(frame, engineering_crs("Small model", unit="millimetre"))


def test_the_crs_is_in_the_geometry_dtypes(small: BimDataFrame) -> None:
    assert len(small) == 2
    assert small.frame.columns == list(MODEL_COLUMNS)
    assert isinstance(small.frame.schema["bbox"], geo.BoxXYZ)
    assert crs_label(small.frame.schema["bbox"]) == crs_text(small.projjson)
    assert small.frame.schema["bbox"].ext_storage() == BBOX_DTYPE
    assert small.frame.schema["mesh"] == Mesh(crs=crs_text(small.projjson))
    assert small.frame.schema["mesh"].ext_storage() == MESH_DTYPE
    assert crs_label(small.frame.schema["mesh"]) == crs_text(small.projjson)
    assert small.projjson["type"] == "EngineeringCRS"
    assert small.crs == pyproj.CRS.from_json_dict(small.projjson)


def test_a_frame_with_labelled_geometry_needs_no_crs(small: BimDataFrame) -> None:
    again = BimDataFrame(small.frame)
    assert again.equals(small)
    assert again.projjson == small.projjson
    with pytest.raises(ValueError, match="pass the BIM CRS"):
        BimDataFrame(as_wkb(small.frame))  # a plain Struct bbox names no CRS
    with pytest.raises(ValueError, match="none of them"):
        BimDataFrame(small.frame.drop("bbox", "mesh"))
    # the mesh alone carries the CRS too
    assert BimDataFrame(small.frame.drop("bbox")).projjson == small.projjson
    with pytest.raises(TypeError, match="BoxXYZ"):
        BimDataFrame(small.frame.with_columns(bbox=pl.lit(1)), small.projjson)


def test_a_crs_must_agree_with_the_labels(small: BimDataFrame) -> None:
    assert BimDataFrame(small.frame, small.projjson).equals(small)
    with pytest.raises(ValueError, match=r"'Small model', not 'Other'.*set_crs"):
        BimDataFrame(small.frame, engineering_crs("Other"))


def test_crs_is_copied(small: BimDataFrame) -> None:
    crs = engineering_crs("Original")
    bdf = BimDataFrame(as_wkb(small.frame), crs)
    crs["name"] = "Changed"
    assert bdf.projjson["name"] == "Original"


def test_geometry_in_two_crss_is_refused(small: BimDataFrame) -> None:
    rd = bim.set_crs(small, "EPSG:7415")
    square = shapely.force_3d(shapely.box(0, 0, 1, 1), 0)
    footprint = from_geometries("footprint", [None, square], crs_text(rd.projjson))
    with pytest.raises(ValueError, match="different CRSs: 'Small model', 'Amersfoort"):
        BimDataFrame(small.frame.with_columns(footprint))
    # A geometry column dropped in place takes the CRS along
    bdf = BimDataFrame(small.frame.clone())
    bdf.drop_in_place("bbox")
    bdf.drop_in_place("mesh")
    with pytest.raises(ValueError, match="lost the CRS"):
        _ = bdf.crs
    assert "lost the CRS" in repr(bdf)


def test_polars_methods_work_on_the_model(small: BimDataFrame) -> None:
    slabs = small.filter(pl.col("class") == "IfcSlab")
    assert isinstance(slabs, BimDataFrame)
    assert slabs.crs == small.crs
    assert len(slabs) == 1
    assert isinstance(small.with_columns(pl.lit(1).alias("one")), BimDataFrame)
    assert small["id"].to_list() == ["storey", "slab"]
    assert isinstance(small[:1], BimDataFrame)
    assert small.columns == small.frame.columns
    assert small.height == 2
    # A result without a geometry column in the BIM CRS, a Series or a scalar comes back as is
    assert type(small.select("id", "name")) is pl.DataFrame
    assert type(small.get_column("id")) is pl.Series
    assert small.select(pl.len()).item() == 2
    # A BimDataFrame argument goes in as its frame
    joined = small.join(slabs.select("id", slab=pl.lit(True)), on="id")
    assert isinstance(joined, BimDataFrame)
    assert joined["slab"].to_list() == [True]
    assert small.join(slabs, on="id").columns[-1] == "bbox_right"
    assert "filter" in dir(small)


def test_in_and_iteration_go_over_the_columns(small: BimDataFrame) -> None:
    assert "id" in small
    assert "nothing" not in small
    assert [column.name for column in small] == small.columns


def test_results_whose_geometry_is_no_geometry_come_back_as_polars(small: BimDataFrame) -> None:
    assert type(small.null_count()) is pl.DataFrame
    assert type(small.select("id", "bbox").describe()) is pl.DataFrame
    assert type(small.select(pl.col("bbox").implode())) is pl.DataFrame
    stripped = small.with_columns(
        bbox=pl.col("bbox").ext.storage(), mesh=pl.col("mesh").ext.storage()
    )
    assert type(stripped) is pl.DataFrame


def test_the_same_crs_written_two_ways_is_one_crs(small: BimDataFrame) -> None:
    assert BimDataFrame(small.frame, small.crs).equals(small)  # PROJJSON through pyproj
    rd = bim.set_crs(small, "EPSG:7415")
    sorted_keys = json.loads(json.dumps(rd.projjson, sort_keys=True))
    other_text = bim.set_crs(small, sorted_keys)
    assert crs_label(other_text.frame.schema["bbox"]) != crs_label(rd.frame.schema["bbox"])
    both = bim.concat([rd, other_text])
    assert both.frame.schema == rd.frame.schema  # relabelled with the first model's text
    assert both.crs == rd.crs
    # Engineering CRSs that differ only by name are two CRSs, which pyproj's == does not tell
    other = bim.set_crs(small, engineering_crs("Other model", unit="millimetre"))
    with pytest.raises(ValueError, match="'Small model', 'Other model'"):
        bim.concat([small, other])


def test_text_that_is_no_crs_is_refused(small: BimDataFrame) -> None:
    storage = small.frame["bbox"].ext.storage()
    for text in ("not a crs", '{"name": "no type"}', '{"type": "Nonsense"}'):
        bbox = storage.ext.to(geo.BoxXYZ(crs=text))
        with pytest.raises(ValueError, match="pyproj cannot read"):
            BimDataFrame(small.frame.with_columns(bbox))


def test_bimpolars_functions_take_the_frames_polars_hands_out(small: BimDataFrame) -> None:
    declared = small.pipe(bim.set_crs, "EPSG:7415")
    assert isinstance(declared, BimDataFrame)
    assert declared.crs == pyproj.CRS("EPSG:7415")
    assert bim.concat([declared.frame, declared.frame]).crs == declared.crs
    with pytest.raises(ValueError, match="none of them"):
        bim.to_crs(small.frame.drop("bbox", "mesh"), "EPSG:7415")


def test_a_bim_crs_column_of_layout_2_becomes_the_label(small: BimDataFrame, tmp_path) -> None:
    """Before geopolars the CRS was a Categorical bim_crs column after bbox (#42)."""
    text = pl.lit(crs_text(small.projjson)).cast(pl.Categorical)
    layout2 = as_wkb(small.frame).with_columns(text.alias(CRS_COLUMN))
    assert BimDataFrame(layout2).equals(small)
    path = tmp_path / "version2.parquet"
    layout2.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 2})})
    assert read_parquet(path).equals(small)
    rd = crs_text(pyproj.CRS("EPSG:7415").to_json_dict())
    mixed = layout2.with_columns(pl.Series(CRS_COLUMN, [crs_text(small.projjson), rd]))
    with pytest.raises(ValueError, match=r"'Small model', 'Amersfoort.*group_by"):
        BimDataFrame(mixed)


def test_arrow_readers_see_the_frame(small: BimDataFrame) -> None:
    assert pl.DataFrame(small).equals(small.frame)
    assert BimDataFrame(pl.DataFrame(small)).equals(small)
    pyarrow = pytest.importorskip("pyarrow")
    table = pyarrow.table(small)
    assert table.num_rows == 2
    assert table.schema.field("bbox").metadata[b"ARROW:extension:name"] == b"geoarrow.box"


def test_the_display_names_the_crs(small: BimDataFrame) -> None:
    projjson = crs_text(small.projjson)
    for text in (repr(small), small._repr_html_()):
        assert "Small model" in text
        assert projjson[:30] not in text
    assert repr(small).startswith("BimDataFrame(2 rows, crs='Small model')")


def test_marimo_shows_the_crs_name_and_wkt(small: BimDataFrame) -> None:
    pytest.importorskip("marimo")
    corner = shapely.box(0, 0, 1000.123456, 2000)
    footprint = from_geometries("footprint", [None, shapely.force_3d(corner, 0)], None)
    bdf = small.with_columns(footprint)
    # The cells marimo shows; it sends the raw values too, for copying
    display = html.unescape(bdf._display_().text)
    assert "Small model" in display
    shown = re.search(r"data-data='([^']*)'", display)
    assert shown is not None
    assert "EngineeringCRS" not in shown[1]  # no PROJJSON
    assert "MULTIPOLYGON Z (((1000.123 0 0, 1000.123 2000 0" in shown[1]
    assert isinstance(bdf.frame.schema["footprint"], geo.MultiPolygonXYZ)  # only the display


def test_narwhals_and_marimo_tables_read_the_frame(small: BimDataFrame) -> None:
    nw = pytest.importorskip("narwhals")
    assert nw.from_native(small).to_native() is small.frame
    mo = pytest.importorskip("marimo")
    table = mo.ui.table(small)
    assert "marimo-table" in table.text
    assert table.value.columns == small.columns  # a selection is the polars frame


def test_concat_stacks_models_in_one_crs(small: BimDataFrame) -> None:
    both = bim.concat([small, small])
    assert both.crs == small.crs
    assert len(both) == 4
    with_extra = small.with_columns(extra=pl.lit(1))
    assert bim.concat([small, with_extra], how="diagonal")["extra"].to_list() == [
        None,
        None,
        1,
        1,
    ]
    assert bim.concat([small, small.frame]).equals(both)  # a polars frame with its labels too
    with pytest.raises(ValueError, match=r"one BIM CRS.*'Small model', 'Amersfoort"):
        bim.concat([small, bim.set_crs(small, "EPSG:7415")])
    with pytest.raises(TypeError, match="BimDataFrame"):
        bim.concat([small, "small"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="at least one"):
        bim.concat([])


def test_equals(small: BimDataFrame) -> None:
    assert small.equals(BimDataFrame(small.frame))
    assert not small.equals(small.head(1))
    assert not small.equals(bim.set_crs(small, engineering_crs("Other")))
    assert not small.equals(small.frame)


def test_with_frame_labels_a_frame_without_a_crs_with_this_one(small: BimDataFrame) -> None:
    slabs = small.with_frame(small.frame.filter(pl.col("class") == "IfcSlab"))
    assert len(slabs) == 1
    assert slabs.projjson == small.projjson
    assert small.with_frame(as_wkb(small.frame)).equals(small)
    other = bim.set_crs(small, "EPSG:7415")
    assert small.with_frame(other.frame).crs == other.crs  # the frame's own label wins


def test_parquet_round_trip_through_a_path(small: BimDataFrame, tmp_path) -> None:
    path = tmp_path / "small.parquet"
    small.write_parquet(path)
    back = read_parquet(path)
    assert back.equals(small)
    assert back.frame.schema == small.frame.schema
    metadata = json.loads(pl.read_parquet_metadata(path)[METADATA_KEY])
    # the mesh's CRS is repeated the way GeoParquet 1.1 writes a column's
    assert metadata == {"version": 4, "columns": {"mesh": {"crs": small.projjson}}}


def test_parquet_round_trip_through_a_buffer(small: BimDataFrame) -> None:
    buffer = io.BytesIO()
    small.write_parquet(buffer)
    buffer.seek(0)
    assert BimDataFrame.read_parquet(buffer).equals(small)


def test_parquet_of_layout_version_1_gets_the_label(small: BimDataFrame, tmp_path) -> None:
    path = tmp_path / "version1.parquet"
    metadata = {METADATA_KEY: json.dumps({"version": 1, "crs": small.projjson})}
    as_wkb(small.frame).write_parquet(path, metadata=metadata)
    assert read_parquet(path).equals(small)


def test_parquet_that_polars_wrote_needs_no_metadata(small: BimDataFrame, tmp_path) -> None:
    path = tmp_path / "plain.parquet"
    small.frame.write_parquet(path)
    assert read_parquet(path).equals(small)


def test_parquet_without_a_crs_is_refused(small: BimDataFrame, tmp_path) -> None:
    path = tmp_path / "plain.parquet"
    as_wkb(small.frame).write_parquet(path)
    with pytest.raises(ValueError, match="pass the BIM CRS"):
        read_parquet(path)


def test_parquet_of_another_layout_version_is_refused(small: BimDataFrame, tmp_path) -> None:
    path = tmp_path / "future.parquet"
    small.frame.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 5})})
    with pytest.raises(ValueError, match="layout version 5"):
        read_parquet(path)


def test_write_parquet_keeps_the_callers_metadata(small: BimDataFrame, tmp_path) -> None:
    path = tmp_path / "tagged.parquet"
    small.write_parquet(path, metadata={"source": "test"})
    metadata = pl.read_parquet_metadata(path)
    assert metadata["source"] == "test"
    assert json.loads(metadata[METADATA_KEY])["version"] == 4
    assert read_parquet(path).equals(small)


def test_parquet_of_layout_3_gets_a_mesh(small: BimDataFrame, tmp_path) -> None:
    """Up to layout 3 the mesh was flat vertices, faces and styles in the BIM CRS (#62)."""
    path = tmp_path / "version3.parquet"
    layout3 = small.frame.with_columns(pl.Series("mesh", [None, SLAB], dtype=LAYOUT_3_MESH_DTYPE))
    layout3.write_parquet(path, metadata={METADATA_KEY: json.dumps({"version": 3})})
    back = read_parquet(path)
    assert back.frame.schema == small.frame.schema
    assert back.frame["bbox"].equals(small.frame["bbox"])
    slab = mesh_rows(back.frame["mesh"])[1]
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
    small: BimDataFrame, tmp_path
) -> None:
    path = tmp_path / "own.parquet"
    own = json.dumps({"version": "1.1.0", "primary_column": "geom", "columns": {}})
    small.write_parquet(path, metadata={GEO_METADATA_KEY: own})
    assert pl.read_parquet_metadata(path)[GEO_METADATA_KEY] == own


def test_a_model_without_rows_keeps_its_crs(small: BimDataFrame, tmp_path) -> None:
    footprint = from_geometries("footprint", [None, None], None)
    none = small.with_columns(footprint).filter(pl.col("class") == "IfcPile")
    assert len(none) == 0
    assert none.crs == small.crs
    path = tmp_path / "none.parquet"
    none.write_parquet(path)
    geo_entry = json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY])
    assert geo_entry["columns"]["footprint"]["crs"] == small.projjson
    assert read_parquet(path).equals(none)


def test_constructor_checks_its_arguments(small: BimDataFrame) -> None:
    bare = as_wkb(small.frame)
    with pytest.raises(TypeError):
        BimDataFrame([], small.projjson)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pyproj cannot read"):
        BimDataFrame(bare, "not a CRS")
    with pytest.raises(ValueError):
        BimDataFrame(bare, {"name": "no type"})


def test_constructor_takes_a_crs_in_any_form(small: BimDataFrame) -> None:
    rd_nap = pyproj.CRS("EPSG:7415")
    for crs in ("EPSG:7415", 7415, rd_nap, rd_nap.to_wkt()):
        assert BimDataFrame(as_wkb(small.frame), crs).crs == rd_nap
