"""simple_features: footprints of synthetic meshes and of the Sixty5 models."""

from __future__ import annotations

from typing import Any

import geopolars as geo
import numpy as np
import polars as pl
import pytest
import shapely
import shapely.errors

from bimpolars import (
    FEATURE_COLUMNS,
    FOOTPRINT_DTYPE,
    data,
    element_meshes_glb,
    engineering_crs,
    level_ids,
    prop,
    read_ifc,
    simple_features,
)
from bimpolars.features import _clamp, plan_outline
from bimpolars.frame import MODEL_COLUMNS, bim_projjson
from bimpolars.geometry import crs_label, geometries
from tests.synthetic import SPATIAL, box, merged, mesh, model


def footprints(bimdf: pl.DataFrame) -> list[Any]:
    return list(geometries(bimdf["footprint"]))


def z_values(geometry: Any) -> set[float]:
    return {float(z) for z in shapely.get_coordinates(geometry, include_z=True)[:, 2]}


def test_box_footprint_lies_at_its_storey() -> None:
    column = {"id": "column", "class": "IfcColumn", "parent_id": "storey"}
    column["mesh"] = box(10, 20, 3200, 510, 820, 6000)
    bimdf = simple_features(model([*SPATIAL, column]))
    frame = bimdf
    assert frame.columns == [*MODEL_COLUMNS, *FEATURE_COLUMNS]
    assert isinstance(frame.schema["footprint"], FOOTPRINT_DTYPE)
    assert crs_label(frame.schema["footprint"]) == crs_label(frame.schema["bbox"])
    assert frame.schema["footprint_ref"] == pl.String
    assert frame["footprint_ref"].to_list() == [None, None, None, "storey"]
    assert frame["footprint"].null_count() == 3
    footprint = footprints(bimdf)[3]
    assert footprint.geom_type == "MultiPolygon"
    assert len(footprint.geoms) == 1
    assert footprint.has_z
    # the mesh's positions are float32, a few nanometres off the authored box
    assert footprint.area == pytest.approx(500 * 800)
    assert footprint.bounds == pytest.approx((10, 20, 510, 820))
    assert z_values(footprint) == {3000.0}
    assert bim_projjson(bimdf) == engineering_crs("Synthetic", unit="millimetre")


def test_element_without_a_level_lies_at_its_lowest_z() -> None:
    in_building = {"id": "a", "class": "IfcSlab", "parent_id": "building"}
    in_building["mesh"] = box(0, 0, -600, 1000, 1000, -200)
    unplaced = {"id": "b", "class": "IfcSlab", "mesh": box(0, 0, 100, 10, 10, 110)}
    bimdf = simple_features(model([*SPATIAL, in_building, unplaced]))
    assert bimdf["footprint_ref"].to_list() == [None, None, None, "a", "b"]
    a, b = footprints(bimdf)[3:]
    assert list(z_values(a)) == pytest.approx([-600.0])
    assert list(z_values(b)) == pytest.approx([100.0])


def test_solids_with_only_an_id_and_a_mesh() -> None:
    solids = [
        {"id": "a", "class": None, "mesh": box(0, 0, 100, 10, 10, 110)},
        {"id": "b", "class": None, "mesh": box(0, 0, 0, 200, 200, 4000)},
    ]
    whole = model(solids)
    bimdf = simple_features(whole.select("id", "mesh"), lightbim=True)
    assert bimdf["bbox"].equals(whole["bbox"])
    assert bimdf["footprint_ref"].to_list() == ["a", "b"]
    lowest = [min(z_values(shape)) for shape in footprints(bimdf)]
    assert lowest == pytest.approx([100, 0], abs=0.01)
    assert bimdf["lightbim_kind"].struct.field("member").to_list() == ["mass", "curve"]
    assert element_meshes_glb(whole.select("id", "mesh"))


def test_parts_and_holes_survive() -> None:
    two = {"id": "two", "class": "IfcBeam", "parent_id": "storey"}
    two["mesh"] = merged(box(0, 0, 0, 10, 10, 10), box(20, 0, 0, 30, 10, 10))
    ring = {"id": "ring", "class": "IfcSlab", "parent_id": "storey"}
    ring["mesh"] = merged(
        box(0, 0, 0, 30, 10, 5),
        box(0, 20, 0, 30, 30, 5),
        box(0, 10, 0, 10, 20, 5),
        box(20, 10, 0, 30, 20, 5),
    )
    bimdf = simple_features(model([*SPATIAL, two, ring]))
    multi, holed = footprints(bimdf)[3:]
    assert multi.geom_type == "MultiPolygon"
    assert len(multi.geoms) == 2
    assert multi.area == pytest.approx(200)
    assert holed.geom_type == "MultiPolygon"
    assert len(holed.geoms) == 1
    assert len(holed.geoms[0].interiors) == 1
    assert holed.area == pytest.approx(30 * 30 - 10 * 10)
    assert z_values(multi) == z_values(holed) == {3000.0}
    assert shapely.is_valid(multi) and shapely.is_valid(holed)


def test_vertical_mesh_has_an_empty_footprint() -> None:
    quad = {"id": "quad", "class": "IfcWall", "parent_id": "storey"}
    quad["mesh"] = mesh([[0, 0, 0], [10, 0, 0], [10, 0, 5], [0, 0, 5]], [[0, 1, 2], [0, 2, 3]])
    bimdf = simple_features(model([*SPATIAL, quad]))
    assert bimdf["footprint"].null_count() == 3
    assert footprints(bimdf)[3].is_empty
    wkt = bimdf.select(geo.to_wkt("footprint").ext.storage())["footprint"]
    assert wkt[3] == "MULTIPOLYGON Z EMPTY"
    assert bimdf["footprint_ref"][3] == "storey"


def test_slanted_triangles_project_to_their_shadow() -> None:
    vertices = np.array([[0, 0, 0], [4, 0, 3], [0, 3, 10], [4, 3, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    outline = plan_outline(vertices, faces)
    assert outline.geom_type == "Polygon"
    assert outline.area == 12
    assert not outline.has_z
    assert plan_outline(vertices, np.zeros((0, 3), dtype=int)).is_empty


def test_sliver_triangles_are_left_out() -> None:
    # A 10 by 5 wall whose top edge leans 1e-12 out of its plane: vertical up to rounding
    vertices = np.array([[0, 0, 0], [10, 0, 0], [10, 1e-12, 5], [0, 0, 5]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    assert plan_outline(vertices, faces).is_empty
    vertices[2, 1] = 1e-6  # a plan area of 5e-6 is above 1e-9 times the extent squared
    assert plan_outline(vertices, faces).area == pytest.approx(5e-6)


def test_a_failed_union_is_retried_on_a_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    # GEOS's floating-point overlay can throw on many nearly coincident triangles (an MEP
    # stair of the Speckle tests does); the retry on a grid of the sliver fraction times the
    # extent gives the same outline for a sound mesh
    calls: list[dict[str, Any]] = []
    union_all = shapely.union_all

    def failing_once(geometries: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            raise shapely.errors.GEOSException("TopologyException: found non-noded intersection")
        return union_all(geometries, **kwargs)

    monkeypatch.setattr(shapely, "union_all", failing_once)
    cube = box(0, 0, 0, 10, 10, 10)
    vertices = np.asarray(cube["vertices"]).reshape(-1, 3)
    faces = np.asarray(cube["faces"]).reshape(-1, 3)
    outline = plan_outline(vertices, faces)
    assert calls == [{}, {"grid_size": pytest.approx(1e-8)}]
    assert outline.equals(shapely.box(0, 0, 10, 10))


def test_clamp_keeps_an_outline_inside_its_box() -> None:
    low, high = np.array([0.0, 0.0]), np.array([10.0, 10.0])
    inside = shapely.box(1, 1, 9, 9)
    assert _clamp(inside, low, high) is inside
    assert _clamp(shapely.Polygon(), low, high).is_empty
    outside = shapely.box(-1e-9, 2, 10 + 1e-9, 8)
    clamped = _clamp(outside, low, high)
    assert clamped.bounds == (0, 2, 10, 8)
    assert clamped.is_valid


def test_simple_features_replaces_its_columns() -> None:
    column = {"id": "column", "class": "IfcColumn", "parent_id": "storey"}
    column["mesh"] = box(0, 0, 0, 1, 1, 1)
    once = simple_features(model([*SPATIAL, column]))
    twice = simple_features(once)
    assert twice.columns == once.columns
    assert twice.equals(once)


def test_simple_features_drops_a_stale_geog() -> None:
    """The geog of bimpolars.geobim.with_geog is the previous footprint's: a recomputation
    drops it rather than keep a column that no longer matches."""
    column = {"id": "column", "class": "IfcColumn", "parent_id": "storey"}
    column["mesh"] = box(10, 20, 3200, 510, 820, 6000)
    bimdf = simple_features(model([*SPATIAL, column]))
    stale = bimdf.with_columns(pl.Series("geog", [None] * 4, dtype=pl.Binary))
    again = simple_features(stale)
    assert again.columns == [*MODEL_COLUMNS, *FEATURE_COLUMNS]
    assert again.equals(bimdf)


def test_simple_features_checks_its_input() -> None:
    bimdf = model(SPATIAL)
    with pytest.raises(ValueError, match="lightbim=True"):
        simple_features(bimdf, kind=pl.lit("mass"))
    with pytest.raises(ValueError, match="needs the columns mesh"):
        simple_features(bimdf.drop("mesh"))
    duplicated = pl.concat([bimdf, bimdf])
    with pytest.raises(ValueError, match="unique"):
        simple_features(duplicated)


def test_a_frame_filtered_down_to_its_elements_is_refused() -> None:
    column = {"id": "column", "class": "IfcColumn", "parent_id": "storey"}
    column["mesh"] = box(0, 0, 0, 1, 1, 1)
    bimdf = model([*SPATIAL, column])
    columns_only = bimdf.filter(pl.col("class") == "IfcColumn")
    with pytest.raises(ValueError, match="'storey'"):
        simple_features(columns_only)
    # Filtering the elements while keeping the spatial rows, or filtering afterwards, is fine
    elements = bimdf.filter(pl.col("class") != "IfcOpeningElement")
    assert simple_features(elements)["footprint_ref"].to_list()[-1] == "storey"
    after = simple_features(bimdf).filter(pl.col("class") == "IfcColumn")
    assert after["footprint_ref"].to_list() == ["storey"]


def check_footprints(bimdf: pl.DataFrame) -> pl.DataFrame:
    """Asserts the invariants of every footprint and returns a frame of their measures."""
    frame = bimdf
    assert frame["footprint"].null_count() == frame["mesh"].null_count()
    assert frame.filter(pl.col("mesh").is_null())["footprint"].null_count() == len(
        frame.filter(pl.col("mesh").is_null())
    )
    assert frame["footprint_ref"].null_count() == frame["mesh"].null_count()
    with_mesh = frame.filter(pl.col("mesh").is_not_null())
    shapes = geometries(with_mesh["footprint"])
    assert shapely.is_valid(shapes).all()
    assert shapely.has_z(shapes[~shapely.is_empty(shapes)]).all()
    assert set(shapely.get_type_id(shapes)) == {6}
    bounds = shapely.bounds(shapes)
    box = with_mesh["bbox"].ext.storage().struct.unnest()
    inside = bounds[~shapely.is_empty(shapes)]
    boxes = box.filter(~pl.Series(shapely.is_empty(shapes)))
    assert (inside[:, 0] >= boxes["xmin"].to_numpy()).all()
    assert (inside[:, 1] >= boxes["ymin"].to_numpy()).all()
    assert (inside[:, 2] <= boxes["xmax"].to_numpy()).all()
    assert (inside[:, 3] <= boxes["ymax"].to_numpy()).all()
    levels = frame.select(level_id=pl.col("id"), level=pl.col("elevation"))
    refs = (
        frame.with_columns(level_ids(frame))
        .filter(pl.col("mesh").is_not_null())
        .join(levels, on="level_id", how="left", maintain_order="left")
    )
    expected_ref = pl.coalesce("level_id", "id")
    expected_z = (
        pl.when(pl.col("level").is_not_null())
        .then(pl.col("level"))
        .otherwise(pl.col("bbox").ext.storage().struct.field("zmin"))
    )
    refs = refs.with_columns(expected_ref=expected_ref, expected_z=expected_z)
    assert refs.filter(pl.col("footprint_ref") != pl.col("expected_ref")).is_empty()
    coordinates = shapely.get_coordinates(shapes, include_z=True, return_index=True)
    z_per_row = pl.DataFrame({"row": coordinates[1], "z": coordinates[0][:, 2]}).group_by("row")
    z_range = z_per_row.agg(pl.col("z").min().alias("zmin"), pl.col("z").max().alias("zmax"))
    z_range = z_range.sort("row")
    expected = refs["expected_z"].to_numpy()[z_range["row"].to_numpy()]
    assert z_range["zmin"].to_numpy() == pytest.approx(expected)
    assert z_range["zmax"].to_numpy() == pytest.approx(expected)
    return refs.select(
        "id", prop("name", "text"), "class", "level_id", "footprint_ref"
    ).with_columns(
        parts=pl.Series(shapely.get_num_geometries(shapes)),
        area=pl.Series(shapely.area(shapes)),
        empty=pl.Series(shapely.is_empty(shapes)),
    )


def test_sixty5_structural_footprints(sixty5_structural_features: pl.DataFrame) -> None:
    measures = check_footprints(sixty5_structural_features)
    assert len(measures) == 2647
    # Openings carry the mesh of their void and are outlined like any other mesh
    assert len(measures.filter(pl.col("class") == "IfcOpeningElement")) == 1284
    assert (measures["parts"] > 1).sum() == 3
    assert not measures["empty"].any()
    assert measures["area"].min() > 0
    # Every element sits in a storey with an elevation, so every footprint lies at its storey
    assert measures.filter(pl.col("footprint_ref") != pl.col("level_id")).is_empty()
    columns = measures.filter(pl.col("name").str.contains("kolom vierkant_gen_lxb 500x800"))
    assert len(columns) > 0
    assert columns["area"].to_numpy() == pytest.approx(500 * 800)


def test_sixty5_structural_filtered_to_its_elements(sixty5_structural: pl.DataFrame) -> None:
    frame = sixty5_structural
    elements = frame.filter(pl.col("class") != "IfcOpeningElement")
    bimdf = simple_features(elements)
    assert len(bimdf) == 2687 - 1284
    assert bimdf["footprint"].null_count() == 40
    assert bimdf.filter(pl.col("class") == "IfcOpeningElement").is_empty()
    columns = frame.filter(pl.col("class") == "IfcColumn")
    with pytest.raises(ValueError, match="keep the rows that others are part of"):
        simple_features(columns)


def test_sixty5_prefab_facade_footprints() -> None:
    bimdf = simple_features(read_ifc(data.fetch(data.SIXTY5_PREFAB_FACADE)))
    measures = check_footprints(bimdf)
    assert len(measures) == 1055
    # One Jordahl console is two parts that touch along an edge in plan, up to a hairline that
    # the reader's rounding of positions to 0.01 mm closes, so it comes out as one
    assert (measures["parts"] > 1).sum() == 0
    assert not measures["empty"].any()
    assert measures.filter(pl.col("footprint_ref") != pl.col("level_id")).is_empty()


@pytest.mark.slow
def test_sixty5_architectural_footprints() -> None:
    """The ArchiCAD export (see docs/agents/test-data.md)."""
    bimdf = read_ifc(data.fetch(data.SIXTY5_ARCHITECTURAL))
    bimdf = simple_features(bimdf)
    measures = check_footprints(bimdf)
    assert len(measures) == 16_760
    # 1063 before the reader rounded positions to 0.01 mm (#64): that closes the hairline gaps
    # (under 1 um) between the touching parts of 208 window frames and 6 other elements
    assert (measures["parts"] > 1).sum() == 861
    assert measures["empty"].sum() == 3
    assert measures.filter(~pl.col("empty"))["area"].min() > 0
