"""read_ifc on the Sixty5 models; the numbers come from ifcopenshell 0.9.0.post1."""

import geopolars as geo
import ifcopenshell
import ifcopenshell.geom
import numpy as np
import polars as pl
import pytest
from ifcopenshell.util.unit import calculate_unit_scale as unit_scale

from bimpolars import (
    MESH_DTYPE,
    NATIVE_GEOM_DTYPE,
    Mesh,
    data,
    prop,
    read_ifc,
    read_parquet,
    unnest_properties,
    write_parquet,
)
from bimpolars.frame import MODEL_COLUMNS, bim_projjson
from bimpolars.ifc import extrusions
from bimpolars.mesh import UNSTYLED_RGBA, mesh_arrays
from bimpolars.properties import ATTRIBUTES_PSET, PROPERTIES_DTYPE, property_rows
from tests.synthetic import materials, mesh_rows, style_faces

SPATIAL = ["IfcSite", "IfcBuilding", "IfcBuildingStorey"]


def test_columns(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    assert frame.columns == list(MODEL_COLUMNS)
    assert frame.schema["class"] == pl.Categorical
    assert isinstance(frame.schema["mesh"], Mesh)
    assert frame.schema["mesh"].ext_storage() == MESH_DTYPE
    assert isinstance(frame.schema["bbox"], geo.BoxXYZ)
    assert frame.schema["native_geom"] == NATIVE_GEOM_DTYPE


def test_one_row_per_product(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    assert len(frame) == 2687
    assert frame["id"].n_unique() == 2687
    counts = dict(frame["class"].value_counts().iter_rows())
    assert sum(counts[c] for c in SPATIAL) == 21
    assert counts["IfcBuildingStorey"] == 19
    assert counts["IfcGrid"] == 19
    assert sum(n for c, n in counts.items() if c not in SPATIAL and c != "IfcGrid") == 2647
    assert counts["IfcOpeningElement"] == 1284
    assert counts["IfcColumn"] == 387
    assert counts["IfcBeam"] == 354
    assert counts["IfcPile"] == 146


def test_rows_without_geometry_have_null_mesh_and_bbox(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    without = frame.filter(pl.col("mesh").is_null())
    assert set(without["class"].unique()) == {*SPATIAL, "IfcGrid"}
    assert len(without) == 40
    assert without["bbox"].null_count() == 40
    with_mesh = frame.filter(pl.col("mesh").is_not_null())
    assert len(with_mesh) == 2647
    assert with_mesh["bbox"].null_count() == 0


def test_styles_match_the_surface_styles(
    sixty5_structural: pl.DataFrame, sixty5_structural_model: ifcopenshell.file
) -> None:
    styles = materials(sixty5_structural["mesh"])
    distinct = styles.group_by("name").agg(pl.col("rgba").n_unique().alias("colours"))
    assert len(distinct) == 15
    assert distinct["colours"].max() == 1
    in_file = {style.Name for style in sixty5_structural_model.by_type("IfcSurfaceStyle")}
    assert len(in_file) == 16
    named = set(distinct["name"].drop_nulls())
    assert len(named) == 14
    assert named <= in_file
    unstyled = styles.filter(pl.col("name").is_null())
    assert unstyled["rgba"].unique().to_list() == [pytest.approx(UNSTYLED_RGBA)]
    rgba = styles["rgba"].to_numpy()
    assert rgba.min() >= 0 and rgba.max() <= 1
    assert styles["face_count"].min() > 0
    # IFC colours are sRGB; the column holds them linear, as glTF's baseColorFactor
    concrete = "AT_Concrete - Cast-in-Place Concrete"
    rows = styles.filter(pl.col("name") == concrete)
    assert rows["rgba"][0].to_list() == pytest.approx([168 / 255, 183 / 255, 219 / 255, 1.0])
    stored = mesh_arrays(sixty5_structural["mesh"]).materials.struct.unnest()
    base_color = stored.filter(pl.col("name") == concrete)["base_color"][0].to_list()
    assert base_color == pytest.approx([0.3916, 0.4735, 0.7084, 1.0], abs=1e-4)


def test_every_face_has_exactly_one_style(sixty5_structural: pl.DataFrame) -> None:
    faces = style_faces(sixty5_structural)
    assert faces["n_faces"].sum() == 199_578
    assert faces.filter(pl.col("n_faces") != pl.col("n_faces_styled")).is_empty()
    assert faces["n_styles"].min() >= 1


def test_every_primitive_holds_the_vertices_of_its_own_faces(
    sixty5_structural: pl.DataFrame,
) -> None:
    primitives = sixty5_structural["mesh"].ext.storage().struct.field("primitives").drop_nulls()
    assert (primitives.list.len() > 1).sum() > 0  # elements of several styles
    for primitive in primitives.explode().head(500):
        indices = np.asarray(primitive["indices"])
        assert len(indices) % 3 == 0
        assert set(indices.tolist()) == set(range(len(primitive["positions"])))
        assert primitive["normals"] is None


def test_the_shapes_a_model_repeats_are_stored_once_over(sixty5_structural: pl.DataFrame) -> None:
    """ifcopenshell gives a shape in its product's own coordinates, so products of one type
    store the same primitives, which group_by finds; the matrix places each."""
    meshes = sixty5_structural["mesh"].ext.storage().drop_nulls()
    assert len(meshes) == 2647
    assert meshes.struct.field("primitives").n_unique() == 1211


def test_bbox_matches_the_mesh(sixty5_structural: pl.DataFrame) -> None:
    rows = sixty5_structural.filter(pl.col("mesh").is_not_null()).head(20)
    for mesh, bbox in zip(mesh_rows(rows["mesh"]), rows["bbox"], strict=True):
        assert mesh is not None
        assert [bbox["xmin"], bbox["ymin"], bbox["zmin"]] == mesh["vertices"].min(axis=0).tolist()
        assert [bbox["xmax"], bbox["ymax"], bbox["zmax"]] == mesh["vertices"].max(axis=0).tolist()


def test_model_extent_is_in_millimetres(sixty5_structural: pl.DataFrame) -> None:
    bbox = sixty5_structural.select(
        pl.col("bbox").ext.storage().struct.field("xmin").min(),
        pl.col("bbox").ext.storage().struct.field("xmax").max(),
        pl.col("bbox").ext.storage().struct.field("zmin").min(),
        pl.col("bbox").ext.storage().struct.field("zmax").max(),
    ).row(0)
    assert bbox[0] == pytest.approx(-2240.04, abs=0.01)
    assert bbox[1] == pytest.approx(33585.0)
    assert bbox[2] == pytest.approx(-30400.0)
    assert bbox[3] == pytest.approx(56640.0)


def test_parent_id_follows_the_spatial_structure(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    by_class = {c: frame.filter(pl.col("class") == c) for c in SPATIAL}
    site, building = by_class["IfcSite"], by_class["IfcBuilding"]
    storeys = by_class["IfcBuildingStorey"]
    assert site["parent_id"].to_list() == [None]
    assert building["parent_id"].to_list() == [site["id"][0]]
    assert storeys["parent_id"].unique().to_list() == [building["id"][0]]
    others = frame.filter(~pl.col("class").is_in(SPATIAL))
    assert others["parent_id"].null_count() == 0
    openings = pl.col("class") == "IfcOpeningElement"
    assert set(others.filter(~openings)["parent_id"]) <= set(storeys["id"])
    # an opening is part of the element it is cut from
    assert set(others.filter(openings)["parent_id"]).isdisjoint(storeys["id"])
    # and every parent is a row
    assert set(others["parent_id"]) <= set(frame["id"])


def test_elevation_on_storeys(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    levels = frame.select("class", prop("elevation", "number")).drop_nulls("elevation")
    assert len(levels) == 19
    assert set(levels["class"]) == {"IfcBuildingStorey"}
    assert levels["elevation"].sort().head(4).to_list() == [0.0, 4500.0, 7700.0, 10900.0]


def test_properties(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    assert frame.schema["properties"] == PROPERTIES_DTYPE
    columns = frame.filter(pl.col("class") == "IfcColumn").select(
        load_bearing=prop("Pset_ColumnCommon.LoadBearing", "boolean"),
        volume=prop("BaseQuantities.GrossVolume", "number"),
    )
    assert columns["load_bearing"].all()
    assert columns["volume"].min() > 0
    # IfcLogical gives True, False or "UNKNOWN", which is a text
    storeys = frame.filter(pl.col("class") == "IfcBuildingStorey")
    above_ground = "Pset_BuildingStoreyCommon.AboveGround"
    assert storeys.select(prop(above_ground, "text")).to_series().drop_nulls().unique().to_list()
    # a row holds what it has: the site only its name
    site = frame.filter(pl.col("class") == "IfcSite")
    assert set(site["properties"][0]) <= {"name"}
    walls = unnest_properties(frame.filter(pl.col("class") == "IfcWallStandardCase"))
    assert walls.schema["name"] == pl.String
    assert walls.schema["BaseQuantities.GrossVolume"] == pl.Float64
    assert "properties" not in walls.columns


def test_crs_is_a_plain_engineering_crs_in_millimetres(sixty5_structural: pl.DataFrame) -> None:
    crs = bim_projjson(sixty5_structural)
    assert crs["type"] == "EngineeringCRS"
    assert crs["name"] == "MM16169 model coordinates"
    axes = crs["coordinate_system"]["axis"]
    assert [axis["direction"] for axis in axes] == ["east", "north", "up"]
    millimetre = {"type": "LinearUnit", "name": "millimetre", "conversion_factor": 0.001}
    assert all(axis["unit"] == millimetre for axis in axes)


def test_parquet_round_trip(sixty5_structural: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "sixty5.parquet"
    write_parquet(sixty5_structural, path)
    back = read_parquet(path)
    assert back.equals(sixty5_structural)
    assert bim_projjson(back) == bim_projjson(sixty5_structural)
    assert back.schema == sixty5_structural.schema
    assert "bimpolars" in pl.read_parquet_metadata(path)


def test_read_ifc_from_a_path_equals_read_from_the_model(
    sixty5_structural: pl.DataFrame, sixty5_structural_model: ifcopenshell.file
) -> None:
    from_path = read_ifc(data.fetch(data.SIXTY5_STRUCTURAL), threads=2)
    assert from_path.equals(sixty5_structural)


def test_prefab_facade() -> None:
    bimdf = read_ifc(data.fetch(data.SIXTY5_PREFAB_FACADE))
    frame = bimdf
    counts = dict(frame["class"].value_counts().iter_rows())
    assert counts["IfcBuildingStorey"] == 18
    assert counts["IfcBuildingElementProxy"] == 702
    assert counts["IfcWall"] == 353
    assert len(frame.filter(~pl.col("class").is_in(SPATIAL))) == 1055
    faces = style_faces(frame)
    assert faces.filter(pl.col("n_faces") != pl.col("n_faces_styled")).is_empty()
    assert bim_projjson(bimdf)["coordinate_system"]["axis"][0]["unit"]["name"] == "millimetre"


def test_native_geom_holds_every_representation(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    # the 40 spatial rows and grids without a mesh: the grids have a footprint, their lines
    without_mesh = frame.filter(pl.col("mesh").is_null())["native_geom"]
    assert without_mesh.null_count() == 40 - 19
    shapes = frame.select("class", pl.col("native_geom")).explode("native_geom").drop_nulls()
    shapes = shapes.unnest("native_geom")
    roles = {(c, r): n for c, r, n in shapes.group_by("class", "role").len().iter_rows()}
    assert sum(n for (_, role), n in roles.items() if role == "body") == 2647
    assert {klass: n for (klass, role), n in roles.items() if role == "axis"} == {
        "IfcBeam": 354,
        "IfcWall": 3,
        "IfcWallStandardCase": 296,
    }
    assert {klass: n for (klass, role), n in roles.items() if role == "footprint"} == {
        "IfcGrid": 19
    }
    assert shapes["media_type"].unique().to_list() == ["application/p21"]
    assert shapes["format"].unique().to_list() == ["buildingsmart/ifc2x3"]
    # shapes that the model repeats are equal byte for byte
    assert shapes.filter(pl.col("role") == "body")["data"].n_unique() == 1853


def test_native_geom_gives_the_shape_back(sixty5_structural: pl.DataFrame) -> None:
    """Every tenth body, meshed from its own file, has the vertices of the model's mesh."""
    frame = sixty5_structural.filter(pl.col("mesh").is_not_null()).gather_every(10)
    settings = ifcopenshell.geom.settings()
    meshes = mesh_arrays(frame["mesh"])
    for row, shapes in enumerate(frame["native_geom"]):
        (body,) = [shape for shape in shapes if shape["role"] == "body"]
        file = ifcopenshell.file.from_string(body["data"].decode())
        assert file.by_id(1).is_a("IfcShapeRepresentation")
        assert unit_scale(file) == 0.001  # the units come along
        # ifcopenshell gives a loose representation in metres
        local = np.array(ifcopenshell.geom.create_shape(settings, file.by_id(1)).verts) * 1000
        matrix = np.array(body["matrix"]).reshape(4, 4, order="F")
        placed = np.c_[local.reshape(-1, 3), np.ones(len(local) // 3)] @ matrix.T
        vertices, _ = meshes.row(row)
        assert placed[:, :3].min(axis=0) == pytest.approx(vertices.min(axis=0), abs=0.02)
        assert placed[:, :3].max(axis=0) == pytest.approx(vertices.max(axis=0), abs=0.02)


def test_extrusions_reads_the_solids_of_a_body(sixty5_structural: pl.DataFrame) -> None:
    bodies = (
        sixty5_structural.select("class", "native_geom")
        .explode("native_geom")
        .drop_nulls()
        .unnest("native_geom")
        .filter(pl.col("role") == "body")
    )
    counts: dict[str, list[int]] = {}
    clipped = 0
    for klass, data_ in zip(bodies["class"], bodies["data"], strict=True):
        solids = extrusions(data_)
        row = counts.setdefault(klass, [0, 0])
        row[0] += bool(solids)
        row[1] += len(solids)
        clipped += sum(solid.clipped for solid in solids)
    # Every element whose body is extruded has its extrusions; the breps (4 beams, 8 columns, a
    # slab, the 3 IfcWalls, a footing's surface model) do not
    assert counts == {
        "IfcBeam": [350, 350],
        "IfcColumn": [379, 379],  # mapped items of the column types
        "IfcWallStandardCase": [296, 296],
        "IfcWall": [0, 0],
        "IfcSlab": [69, 69],
        "IfcFooting": [105, 106],
        "IfcPile": [146, 146],
        "IfcOpeningElement": [1284, 1284],
        "IfcBuildingElementProxy": [1, 21],  # the origin marker, a mapped block
    }
    assert clipped == 11 + 20  # clipped beams and walls


def test_the_attributes_set_holds_the_predefined_type(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    predefined = frame.select("class", t=prop(f"{ATTRIBUTES_PSET}.PredefinedType", "text"))
    counts = {tuple(key): n for *key, n in predefined.group_by("class", "t").len().iter_rows()}
    assert counts[("IfcSlab", "BASESLAB")] == 21
    assert counts[("IfcSlab", "FLOOR")] == 49
    assert counts[("IfcColumn", "COLUMN")] == 387  # IFC2X3 columns have none: their type's
    assert counts[("IfcBeam", "BEAM")] == 354
    assert counts[("IfcPile", "NOTDEFINED")] == 146
    assert counts[("IfcWallStandardCase", "STANDARD")] == 291
    assert counts[("IfcSite", None)] == 1


@pytest.mark.slow
def test_architectural() -> None:
    """The ArchiCAD export: 16,784 products and 191 per-type property sets with 35,068
    properties, of which a product has 0.5 % (see docs/agents/test-data.md)."""
    frame = read_ifc(data.fetch(data.SIXTY5_ARCHITECTURAL))
    assert len(frame) == 16_784
    assert frame["id"].n_unique() == len(frame)
    assert len(frame.filter(pl.col("class") == "IfcBuildingStorey")) > 0
    with_mesh = frame.filter(pl.col("mesh").is_not_null())
    assert len(with_mesh) == 16_760
    assert with_mesh["bbox"].null_count() == 0
    faces = style_faces(frame)
    assert faces["n_faces"].sum() == 1_671_713
    assert faces.filter(pl.col("n_faces") != pl.col("n_faces_styled")).is_empty()
    values = property_rows(frame["properties"])
    assert values.filter(pl.col("key").cast(pl.String).str.starts_with("attributes.")).height > 0
    volume = frame.select(prop("BaseQuantities.NetVolume", "number")).to_series()
    assert volume.count() == 7663
    assert volume.sum() == pytest.approx(2881.0007, abs=0.001)
