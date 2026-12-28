"""bimpolars.geobim: the georeferenced BIM CRS, set_crs and to_crs, on synthetic models and
on the Sixty5 structural model georeferenced as in the Sixty5 GeoBIM notebook."""

from __future__ import annotations

import json
import math
import warnings
from typing import NamedTuple

import ifcopenshell
import ifcopenshell.util.placement
import numpy as np
import polars as pl
import pyproj
import pytest
import shapely
from geopolars import BoxXYZ, MultiPolygonXYZ, to_wkb, to_wkt

from bimpolars import (
    MESH_DTYPE,
    NATIVE_GEOM_DTYPE,
    BimDataFrame,
    Mesh,
    concat,
    read_parquet,
    simple_features,
)
from bimpolars.crs import CRS84H, crs_text
from bimpolars.frame import MODEL_COLUMNS
from bimpolars.geobim import (
    AFFINE_TOLERANCE,
    ELEMENT_TOLERANCE,
    WKB_COLUMNS,
    affine_transformation,
    georeferenced_bim_crs,
    linearized_site_to_ecef,
    set_crs,
    to_crs,
    with_geog,
)
from bimpolars.geometry import GEOG_CRS, as_wkb, crs_label, geometries
from bimpolars.geoparquet import GEO_METADATA_KEY, geo_metadata, write_geoparquet
from bimpolars.lightbim import QA_DTYPE
from bimpolars.mesh import mesh_arrays
from tests.synthetic import SPATIAL, box, model, sweep, translation


class Site(NamedTuple):
    """The georeferencing of a model on EPSG:7415, as the notebooks define it."""

    name: str
    easting: float
    northing: float
    orthometric_height: float
    rotation: float
    unit: float

    def to_rd(self, points: np.ndarray) -> np.ndarray:
        """The IfcMapConversion in closed form: site units to RD New + NAP metres."""
        theta = math.radians(self.rotation)
        x, y, z = np.asarray(points, dtype=float).T
        return np.column_stack(
            [
                self.easting + self.unit * (x * math.cos(theta) - y * math.sin(theta)),
                self.northing + self.unit * (x * math.sin(theta) + y * math.cos(theta)),
                self.orthometric_height + self.unit * z,
            ]
        )

    def crs(self) -> pyproj.CRS:
        unit = {0.001: "millimetre", 1.0: "metre"}[self.unit]
        return georeferenced_bim_crs(
            "EPSG:7415",
            self.easting,
            self.northing,
            self.orthometric_height,
            self.rotation,
            unit=unit,
            name=self.name,
        )


# IFC-GeoReferencer export of the Sixty5 architectural model, EPSG:7415, with site z = 0 at
# the AHN4 ground level at the origin (sixty5_geobim.py): the x-axis is (0.6379617540893054,
# -0.7700680491484481) in the grid, so the rotation is atan2(ordinate, abscissa) = -50.36 deg
SIXTY5 = Site(
    "Sixty5",
    easting=160071.5,
    northing=384156.5,
    orthometric_height=18.625,
    rotation=math.degrees(math.atan2(-0.7700680491484481, 0.6379617540893054)),
    unit=0.001,
)

SITES = [
    pytest.param(SIXTY5, id="sixty5"),
    pytest.param(
        None,
        id="amsterdam-noord",
        marks=pytest.mark.skip(
            reason="TODO(bimpolars#6): the Amsterdam Noord georeferencing (easting, northing, "
            "orthometric height and rotation from amsterdam_noord_geobim.py's table) is still "
            "to come from joost; fill in a Site here"
        ),
    ),
]

# The Sixty5 site origin in OGC:CRS84h: Strijp-S, Eindhoven, where the Helmert fallback
# "Amersfoort to WGS 84 (4)" puts RD New (160071.5, 384156.5); RDNAPTRANS2018 (with the NSGI
# grids) lands within about a metre, 1e-5 degrees, of it. PROJ's null-shift candidate
# ("Ballpark geographic offset") would land 100 m to the north-east, at (5.46060, 51.44738)
SIXTY5_LON_LAT = (5.460153, 51.446476)

SITE_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [10_000.0, 0.0, 0.0],
        [0.0, 20_000.0, 0.0],
        [-9_202.0, -22_635.0, 4_100.0],
        [123_456.7, -98_765.4, 56_789.0],
    ]
)


@pytest.fixture(scope="module")
def sixty5_rd(sixty5_structural_features: BimDataFrame) -> BimDataFrame:
    """The Sixty5 structural model with footprints, moved to RD New + NAP."""
    return to_crs(set_crs(sixty5_structural_features, SIXTY5.crs()), "EPSG:7415")


def vertices(bdf: BimDataFrame) -> np.ndarray:
    """Every vertex of the mesh column, in its CRS."""
    return mesh_arrays(bdf.frame["mesh"]).vertices


def primitives(bdf: BimDataFrame) -> pl.Series:
    """The primitives of every mesh: positions, indices and materials, without the matrix."""
    return bdf.frame["mesh"].ext.storage().struct.field("primitives")


def matrices(bdf: BimDataFrame) -> np.ndarray:
    """The 4x4 matrix of every row with a mesh, row-major."""
    meshes = bdf.frame["mesh"].ext.storage().drop_nulls()
    return meshes.struct.field("matrix").to_numpy().reshape(-1, 4, 4).transpose(0, 2, 1)


def footprints(bdf: BimDataFrame) -> np.ndarray:
    return geometries(bdf.frame["footprint"])


def geogs(bdf: BimDataFrame) -> np.ndarray:
    return geometries(bdf.frame["geog"])


def rd_to_geog(coordinates: np.ndarray) -> np.ndarray:
    """The reference for geog: the closed-form IfcMapConversion of Sixty5 to RD New + NAP,
    then pyproj to OGC:CRS84h. It is the operation with_geog runs (to_crs goes through the
    base CRS), so the comparison is exact with or without the NSGI grids."""
    transformer = pyproj.Transformer.from_crs("EPSG:7415", "OGC:CRS84h", always_xy=True)
    return np.column_stack(transformer.transform(*SIXTY5.to_rd(coordinates).T))


def coordinates(geometries: np.ndarray) -> np.ndarray:
    return shapely.get_coordinates(geometries, include_z=True)


COLUMN_FOOTPRINT = shapely.Polygon(
    [(10, 20, 3000), (510, 20, 3000), (510, 820, 3000), (10, 820, 3000)]
)


def plain_column_model() -> BimDataFrame:
    """A 500 x 800 x 2800 mm column on the storey of SPATIAL, in a plain EngineeringCRS."""
    column = {"id": "column", "class": "IfcColumn", "container": "storey"}
    column["mesh"] = box(10, 20, 3200, 510, 820, 6000)
    return model([*SPATIAL, column])


def column_model(footprint: shapely.Polygon | None = None) -> BimDataFrame:
    """The column model georeferenced as Sixty5, with the column's footprint when given."""
    bdf = set_crs(plain_column_model(), SIXTY5.crs())
    if footprint is None:
        return bdf
    wkb = shapely.to_wkb(footprint, flavor="iso")
    column = pl.Series("footprint", [None, None, None, wkb], dtype=pl.Binary)
    return bdf.with_frame(bdf.frame.with_columns(column))


def test_georeferenced_bim_crs_is_a_compound_of_two_derived_crss() -> None:
    parsed = SIXTY5.crs()
    assert parsed.type_name == "Compound CRS"
    assert [axis.unit_name for axis in parsed.axis_info] == ["millimetre"] * 3
    assert [axis.unit_conversion_factor for axis in parsed.axis_info] == [0.001] * 3

    crs = parsed.to_json_dict()
    assert crs["type"] == "CompoundCRS"
    assert crs["name"] == "Sixty5 georeferenced BIM CRS"
    grid, height = crs["components"]
    assert grid["type"] == "DerivedProjectedCRS"
    assert grid["base_crs"]["id"] == {"authority": "EPSG", "code": 28992}
    assert grid["conversion"]["method"]["id"] == {"authority": "EPSG", "code": 9624}
    assert [p["name"] for p in grid["conversion"]["parameters"]] == [
        "A0",
        "A1",
        "A2",
        "B0",
        "B1",
        "B2",
    ]
    assert height["type"] == "DerivedVerticalCRS"
    assert height["base_crs"]["id"] == {"authority": "EPSG", "code": 5709}
    assert height["conversion"]["method"]["id"] == {"authority": "EPSG", "code": 9616}
    assert height["conversion"]["parameters"][0]["value"] == -18.625
    json.dumps(crs)


def test_georeferenced_bim_crs_takes_the_unit_of_the_model() -> None:
    """``unit=bdf`` gives the site the model's own unit, as a name or another CRS would."""
    sixty5 = SIXTY5._replace(name="Site")
    in_millimetres = sixty5.crs()
    args = ("EPSG:7415", sixty5.easting, sixty5.northing, sixty5.orthometric_height)
    for unit in (plain_column_model(), in_millimetres, in_millimetres.to_json_dict()):
        assert georeferenced_bim_crs(*args, sixty5.rotation, unit=unit) == in_millimetres
    in_metres = georeferenced_bim_crs(*args, sixty5.rotation, unit="EPSG:7415")
    assert in_metres.axis_info[0].unit_name == "metre"


@pytest.mark.parametrize("site", SITES)
def test_georeferenced_bim_crs_reproduces_the_notebook_transform(site: Site) -> None:
    to_rd = pyproj.Transformer.from_crs(site.crs(), "EPSG:7415", always_xy=True)
    moved = np.column_stack(to_rd.transform(*SITE_POINTS.T))
    assert np.abs(moved - site.to_rd(SITE_POINTS)).max() < 1e-6
    assert moved[0] == pytest.approx(
        [site.easting, site.northing, site.orthometric_height], abs=1e-6
    )
    back = np.column_stack(
        pyproj.Transformer.from_crs("EPSG:7415", site.crs(), always_xy=True).transform(*moved.T)
    )
    assert np.abs(back - SITE_POINTS).max() < 1e-6 / site.unit


def test_georeferenced_bim_crs_checks_its_arguments() -> None:
    with pytest.raises(ValueError, match="'Amersfoort / RD New' is a Projected CRS"):
        georeferenced_bim_crs("EPSG:28992", 0, 0, 0, 0, unit="metre")
    with pytest.raises(ValueError, match="'ETRS89' is a Geographic 3D CRS"):
        georeferenced_bim_crs("EPSG:4937", 0, 0, 0, 0, unit="metre")
    with pytest.raises(ValueError, match="Compound CRS of a Geographic 2D CRS and a Vertical CRS"):
        georeferenced_bim_crs("EPSG:9518", 0, 0, 0, 0, unit="metre")  # WGS 84 + EGM2008 height
    with pytest.raises(ValueError, match="of a Derived Projected CRS and a Derived Vertical CRS"):
        georeferenced_bim_crs(SIXTY5.crs(), 0, 0, 0, 0, unit="metre")  # a site is no map
    with pytest.raises(ValueError, match="unknown unit"):
        georeferenced_bim_crs("EPSG:7415", 0, 0, 0, 0, unit="furlong")
    with pytest.raises(ValueError, match="cannot read"):
        georeferenced_bim_crs("not a crs", 0, 0, 0, 0, unit="metre")


def test_set_crs_labels_without_moving() -> None:
    bdf = plain_column_model()
    labelled = set_crs(bdf, SIXTY5.crs())
    assert as_wkb(labelled.frame).equals(as_wkb(bdf.frame))  # the same values, other labels
    assert labelled.frame.columns == bdf.frame.columns
    assert labelled.crs == SIXTY5.crs()
    assert crs_label(labelled.frame.schema["bbox"]) == crs_text(SIXTY5.crs().to_json_dict())
    assert bdf.projjson["type"] == "EngineeringCRS"

    from_epsg = set_crs(bdf, "EPSG:7415")
    assert from_epsg.projjson["id"] == {"authority": "EPSG", "code": 7415}
    assert set_crs(bdf, pyproj.CRS("EPSG:7415")).crs == from_epsg.projjson
    with pytest.raises(ValueError, match="three"):
        set_crs(bdf, "EPSG:28992")
    with pytest.raises(ValueError, match="cannot read"):
        set_crs(bdf, "not a crs")


def test_set_crs_declares_the_crs_models_share_to_stack_them() -> None:
    plain, site = plain_column_model(), column_model()
    with pytest.raises(ValueError, match=r"'Synthetic', 'Sixty5 georeferenced BIM CRS'.*set_crs"):
        concat([plain, site])
    stacked = concat([set_crs(plain, SIXTY5.crs()), site])
    assert stacked.crs == SIXTY5.crs()
    assert len(stacked) == 2 * len(site)


def test_to_crs_moves_models_into_one_crs_to_stack_them() -> None:
    """A frame has one BIM CRS: models in two stack once to_crs has moved them into one."""
    site = column_model(COLUMN_FOOTPRINT)
    rd = to_crs(site, "EPSG:7415")
    with pytest.raises(ValueError, match=r"'Sixty5 georeferenced BIM CRS', 'Amersfoort.*to_crs"):
        concat([site, rd])
    moved = concat([to_crs(site, "EPSG:7415"), rd])
    assert moved.crs == rd.crs
    np.testing.assert_allclose(vertices(moved), np.vstack([vertices(rd)] * 2), atol=1e-9)


def test_to_crs_moves_the_geometry_columns_together() -> None:
    bdf = column_model(COLUMN_FOOTPRINT)
    moved = to_crs(bdf, "EPSG:7415")
    frame = moved.frame

    assert frame.columns == [*MODEL_COLUMNS, "footprint"]
    assert frame.schema["mesh"] == Mesh(crs=crs_text(moved.projjson))
    assert frame.schema["mesh"].ext_storage() == MESH_DTYPE
    assert isinstance(frame.schema["bbox"], BoxXYZ)
    assert frame.schema["native_geom"] == pl.Null
    assert frame["mesh"].null_count() == 3
    assert frame["bbox"].null_count() == 3
    assert frame["footprint"].null_count() == 3
    assert frame["id"].to_list() == bdf.frame["id"].to_list()
    assert moved.projjson["id"] == {"authority": "EPSG", "code": 7415}

    expected = SIXTY5.to_rd(vertices(bdf))
    assert np.abs(vertices(moved) - expected).max() < 1e-6
    # the move is affine, so it goes into the matrix: positions, indices and materials stay
    assert primitives(moved).equals(primitives(bdf))
    matrix = affine_transformation(bdf, "EPSG:7415")
    assert matrix is not None
    np.testing.assert_allclose(matrices(moved), matrix @ matrices(bdf), atol=1e-9)
    # The box is rotated by 50 degrees, so its bounding box is that of the moved vertices,
    # not the moved corners of the old one
    bbox = frame["bbox"][3]
    assert [bbox[k] for k in ("xmin", "ymin", "zmin")] == pytest.approx(
        expected.min(axis=0), abs=1e-6
    )
    assert [bbox[k] for k in ("xmax", "ymax", "zmax")] == pytest.approx(
        expected.max(axis=0), abs=1e-6
    )
    assert bbox["xmax"] - bbox["xmin"] > 0.8  # a 0.5 x 0.8 m box turned 50 degrees spans 0.93 m

    footprint = footprints(moved)[3]
    assert footprint.has_z
    assert footprint.area == pytest.approx(0.5 * 0.8, abs=1e-6)
    z = shapely.get_coordinates(footprint, include_z=True)[:, 2]
    assert np.abs(z - (18.625 + 3.0)).max() < 1e-9
    assert frame["elevation"].to_list() == [None, None, pytest.approx(18.625 + 3.0), None]


def inside_bbox(footprint: shapely.Geometry, bbox: dict[str, float]) -> bool:
    xmin, ymin, xmax, ymax = footprint.bounds
    return (
        bbox["xmin"] <= xmin
        and bbox["ymin"] <= ymin
        and xmax <= bbox["xmax"]
        and ymax <= bbox["ymax"]
    )


def test_to_crs_moves_bbox_from_its_corners_without_a_mesh() -> None:
    """A frame with the mesh column selected away keeps a bbox: the box around the moved
    corners of the old one, which the footprint stays inside."""
    bdf = column_model(COLUMN_FOOTPRINT)
    bdf = bdf.with_frame(bdf.frame.drop("mesh"))
    moved = to_crs(bdf, "EPSG:7415")
    frame = moved.frame
    assert frame.columns == bdf.frame.columns
    assert isinstance(frame.schema["bbox"], BoxXYZ)
    assert frame["bbox"].null_count() == 3

    old = bdf.frame["bbox"][3]
    corners = np.array(
        [
            [x, y, z]
            for x in (old["xmin"], old["xmax"])
            for y in (old["ymin"], old["ymax"])
            for z in (old["zmin"], old["zmax"])
        ]
    )
    expected = SIXTY5.to_rd(corners)
    bbox = frame["bbox"][3]
    assert [bbox[k] for k in ("xmin", "ymin", "zmin")] == pytest.approx(
        expected.min(axis=0), abs=1e-6
    )
    assert [bbox[k] for k in ("xmax", "ymax", "zmax")] == pytest.approx(
        expected.max(axis=0), abs=1e-6
    )
    # The corners of a box are its vertices, so this is the bbox the mesh would have given
    with_mesh = to_crs(column_model(COLUMN_FOOTPRINT), "EPSG:7415").frame["bbox"][3]
    assert [bbox[k] for k in bbox] == pytest.approx([with_mesh[k] for k in with_mesh], abs=1e-8)
    footprint = footprints(moved)[3]
    assert footprint.has_z
    assert footprint.area == pytest.approx(0.5 * 0.8, abs=1e-6)
    assert inside_bbox(footprint, bbox)

    # Without a bbox either, the footprint moves as it is
    bare = to_crs(bdf.with_frame(bdf.frame.drop("bbox")), "EPSG:7415")
    assert bare.frame.columns == [c for c in bdf.frame.columns if c != "bbox"]
    assert footprints(bare)[3].equals_exact(footprint, 1e-9)


def test_clamping_a_footprint_to_its_bbox_keeps_z() -> None:
    """A footprint that spills out of its bbox is pulled in on x and y and keeps its z."""
    wide = shapely.Polygon(
        [(-1000, -1000, 3000), (2000, -1000, 3000), (2000, 2000, 3000), (-1000, 2000, 3000)]
    )
    moved = to_crs(column_model(wide), "EPSG:7415")
    footprint = footprints(moved)[3]
    bbox = moved.frame["bbox"][3]
    assert footprint.has_z and not footprint.is_empty
    assert inside_bbox(footprint, bbox)
    # The wide square covered the box, so a corner of it lands on each side of the bbox
    assert footprint.bounds == pytest.approx(
        (bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]), abs=1e-9
    )
    z = shapely.get_coordinates(footprint, include_z=True)[:, 2]
    assert np.abs(z - (18.625 + 3.0)).max() < 1e-9


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_footprints_moved_to_a_geographic_crs_keep_z(
    sixty5_structural_features: BimDataFrame,
) -> None:
    """Every Sixty5 footprint in OGC:CRS84h is a MultiPolygon Z at its storey's moved level,
    inside its bbox, and the GeoParquet metadata lists Z types only."""
    georeferenced = set_crs(sixty5_structural_features, SIXTY5.crs())
    geographic = to_crs(georeferenced.drop("mesh"), "OGC:CRS84h")
    frame = geographic.frame
    moved = footprints(geographic)
    has = np.array([f is not None and not f.is_empty for f in moved])
    assert has.sum() == 2647
    assert shapely.has_z(moved[has]).all()
    levels = dict(frame.select("id", "elevation").iter_rows())
    refs = frame["footprint_ref"].to_numpy()
    for ref, footprint in zip(refs[has], moved[has], strict=True):
        z = shapely.get_coordinates(footprint, include_z=True)[:, 2]
        # The level moves at the plan centre of the model; the footprint at its own place,
        # where the height differs by what the geoid does over 100 m
        assert np.abs(z - levels[ref]).max() < 0.01
    bboxes = [bbox for bbox, present in zip(frame["bbox"], has, strict=True) if present]
    for footprint, bbox in zip(moved[has], bboxes, strict=True):
        assert inside_bbox(footprint, bbox)
    geo = geo_metadata(frame)
    assert geo is not None
    assert geo["columns"]["footprint"]["geometry_types"] == ["MultiPolygon Z"]


def test_to_crs_warns_when_the_best_transformation_needs_missing_grids() -> None:
    """Without the NSGI grids PROJ falls back to a Helmert transformation; to_crs says so."""
    bdf = column_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        group = pyproj.transformer.TransformerGroup("EPSG:7415", "OGC:CRS84h", always_xy=True)
        to_crs(bdf.drop("mesh"), "OGC:CRS84h")
        to_crs(bdf, "EPSG:7415")  # to the base CRS: an exact conversion, nothing to warn about
    about_grids = [w for w in caught if str(w.message).startswith("the best transformation")]
    if group.best_available:
        assert not about_grids
    else:
        assert len(about_grids) == 1
        message = str(about_grids[0].message)
        assert "nl_nsgi_rdtrans2018.tif" in message and "set_network_enabled" in message
        assert about_grids[0].filename == __file__  # it points at the caller of to_crs


def test_to_crs_of_sixty5_puts_the_model_where_the_notebook_does(
    sixty5_structural_model: ifcopenshell.file,
    sixty5_structural_features: BimDataFrame,
    sixty5_rd: BimDataFrame,
) -> None:
    frame = sixty5_rd.frame
    assert sixty5_rd.crs == pyproj.CRS("EPSG:7415")
    assert as_wkb(frame).schema == as_wkb(sixty5_structural_features.frame).schema
    assert frame["mesh"].null_count() == 40
    assert frame["footprint"].null_count() == 40

    # Every vertex lands where the closed-form IfcMapConversion puts it
    assert (
        np.abs(vertices(sixty5_rd) - SIXTY5.to_rd(vertices(sixty5_structural_features))).max()
        < 1e-6
    )

    # Pile heads as sixty5_piles.py extracts them: head = tip + Depth along the extrusion,
    # from the pile's placement and the solid's position. The moved pile's bounding box is
    # centred on the head in plan (to a tessellation of the circle) and tops out at it.
    heads: dict[str, np.ndarray] = {}
    for pile in sixty5_structural_model.by_type("IfcPile"):
        solid = pile.Representation.Representations[0].Items[0]
        assert solid.is_a("IfcExtrudedAreaSolid")
        placement = ifcopenshell.util.placement.get_local_placement(pile.ObjectPlacement)
        matrix = placement @ ifcopenshell.util.placement.get_axis2placement(solid.Position)
        tip = matrix @ np.array([0.0, 0.0, 0.0, 1.0])
        direction = matrix[:3, :3] @ np.array(solid.ExtrudedDirection.DirectionRatios)
        heads[pile.GlobalId] = tip[:3] + solid.Depth * direction
    assert len(heads) == 146
    piles = frame.filter(pl.col("class") == "IfcPile").select("id", "bbox").to_dicts()
    expected = SIXTY5.to_rd(np.array([heads[row["id"]] for row in piles]))
    bbox = [row["bbox"] for row in piles]
    centres = np.array([[(b["xmin"] + b["xmax"]) / 2, (b["ymin"] + b["ymax"]) / 2] for b in bbox])
    assert np.abs(centres - expected[:, :2]).max() < 1e-3
    assert np.abs(np.array([b["zmax"] for b in bbox]) - expected[:, 2]).max() < 1e-6

    # The model sits at Strijp-S: within 100 m of the site origin, between NAP -12 and +76 m
    extent = frame.select(
        pl.col("bbox").ext.storage().struct.field("xmin").min(),
        pl.col("bbox").ext.storage().struct.field("ymin").min(),
        pl.col("bbox").ext.storage().struct.field("zmin").min(),
        pl.col("bbox").ext.storage().struct.field("xmax").max(),
        pl.col("bbox").ext.storage().struct.field("ymax").max(),
        pl.col("bbox").ext.storage().struct.field("zmax").max(),
    ).row(0)
    assert abs(extent[0] - SIXTY5.easting) < 100 and abs(extent[3] - SIXTY5.easting) < 100
    assert abs(extent[1] - SIXTY5.northing) < 100 and abs(extent[4] - SIXTY5.northing) < 100
    assert -12 < extent[2] < extent[5] < 76

    # Storey levels move with the model, and the footprints keep lying at them
    levels = sixty5_structural_features.frame["elevation"].drop_nulls().to_numpy()
    moved_levels = frame["elevation"].drop_nulls().to_numpy()
    assert np.abs(moved_levels - (SIXTY5.orthometric_height + 0.001 * levels)).max() < 1e-9
    moved = footprints(sixty5_rd)
    storeys = dict(frame.select("id", "elevation").iter_rows())
    for ref, footprint in zip(frame["footprint_ref"], moved, strict=True):
        if footprint is None or footprint.is_empty:
            continue
        z = shapely.get_coordinates(footprint, include_z=True)[:, 2]
        assert np.abs(z - storeys[ref]).max() < 1e-9
    # and inside their bbox, the GeoParquet covering
    bounds = shapely.bounds(moved)
    low = frame.select(
        pl.col("bbox").ext.storage().struct.field("xmin"),
        pl.col("bbox").ext.storage().struct.field("ymin"),
    ).to_numpy()
    high = frame.select(
        pl.col("bbox").ext.storage().struct.field("xmax"),
        pl.col("bbox").ext.storage().struct.field("ymax"),
    ).to_numpy()
    has = ~np.isnan(bounds[:, 0])
    assert (bounds[has, :2] >= low[has]).all() and (bounds[has, 2:] <= high[has]).all()


def test_georeferenced_model_writes_geoparquet_in_the_target_crs(
    sixty5_rd: BimDataFrame, tmp_path
) -> None:
    path = tmp_path / "sixty5_rd.parquet"
    sixty5_rd.write_parquet(path)
    geo = json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY])
    assert pyproj.CRS.from_json_dict(geo["columns"]["footprint"]["crs"]) == pyproj.CRS("EPSG:7415")
    assert geo["columns"]["footprint"]["bbox"][0] == pytest.approx(SIXTY5.easting, abs=1)
    assert read_parquet(path).equals(sixty5_rd)


def native_geom_model() -> BimDataFrame:
    """The column model with the column's sweep in native_geom, as read_ifc fills it."""
    bdf = column_model()
    profile = shapely.box(-250, -400, 250, 400)
    native = pl.Series(
        "native_geom",
        [None, None, None, [sweep(translation(260, 420, 3200), profile, 2800)]],
        dtype=NATIVE_GEOM_DTYPE,
    )
    return bdf.with_frame(bdf.frame.with_columns(native))


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_a_non_affine_target_drops_native_geom() -> None:
    bdf = native_geom_model()
    geocentric = to_crs(bdf, "EPSG:4978")
    assert geocentric.frame.schema["native_geom"] == pl.Null
    assert geocentric.frame["native_geom"].null_count() == 4
    assert geocentric.frame.columns == bdf.frame.columns
    geographic = to_crs(bdf.drop("mesh"), "OGC:CRS84h")
    assert geographic.frame.schema["native_geom"] == pl.Null
    # A deviation in degrees means nothing: it is nulled, the rest of lightbim_qa stays
    features = simple_features(bdf, lightbim=True).drop("mesh")
    qa = to_crs(features, "OGC:CRS84h").frame["lightbim_qa"]
    assert qa.dtype == QA_DTYPE and qa.null_count() == 3
    assert qa.struct.field("deviation").null_count() == 4
    assert qa[3]["source"] == "extrusion"
    to_lon_lat = pyproj.Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    lon, lat, _ = to_lon_lat.transform(*vertices(geocentric).T)
    assert (abs(lon - 5.46) < 0.01).all() and (abs(lat - 51.45) < 0.01).all()
    assert geographic.projjson["type"] == "GeographicCRS"
    assert affine_transformation(bdf, "OGC:CRS84h") is None
    assert affine_transformation(bdf, "EPSG:4978") is None

    # Another projection is not affine either: UTM zone 31N over RD New
    utm = to_crs(bdf, "EPSG:25831+5709")
    assert utm.frame.schema["native_geom"] == pl.Null
    assert affine_transformation(bdf, "EPSG:25831+5709") is None


def two_columns_model(beam: float | None = None) -> BimDataFrame:
    """The column model with a second column 100 m to the east, or a beam ``beam`` mm long."""
    rows = [{"id": "west", "class": "IfcColumn", "container": "storey"}]
    rows[0]["mesh"] = box(10, 20, 3200, 510, 820, 6000)
    rows.append({"id": "east", "class": "IfcColumn", "container": "storey"})
    rows[1]["mesh"] = box(100_010, 20, 3200, 100_510, 820, 6000)
    if beam is not None:
        rows[1]["mesh"] = box(10, 20, 6000, 10 + beam, 520, 6400)
    return set_crs(model([*SPATIAL, *rows]), SIXTY5.crs())


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_a_non_affine_target_gives_every_element_a_matrix_of_its_own() -> None:
    """To another projection or to ECEF one matrix per element, fitted where it stands,
    places the mesh as PROJ moves every vertex, and the positions stay as they were."""
    bdf = two_columns_model()
    for target in ("EPSG:25831+5709", "EPSG:4978"):
        moved = to_crs(bdf, target)
        assert affine_transformation(bdf, target) is None
        assert primitives(moved).equals(primitives(bdf))
        west, east = matrices(moved)
        # the grid turns between two places 100 m apart, so their matrices differ
        assert np.abs(west[:3, :3] - east[:3, :3]).max() > 1e-9
        exact = pyproj.Transformer.from_crs("EPSG:7415", target, always_xy=True)
        expected = np.column_stack(exact.transform(*SIXTY5.to_rd(vertices(bdf)).T))
        assert np.abs(vertices(moved) - expected).max() < 1e-6


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_an_element_too_long_for_one_matrix_warns() -> None:
    """A matrix cannot bend: a beam of 2 km moved to ECEF strays centimetres at its ends, as
    the earth curves under it, and to_crs says so, but keeps the matrix and the positions."""
    bdf = two_columns_model(beam=2_000_000.0)
    with pytest.warns(UserWarning, match="1 of 2 meshes are too large for one matrix"):
        moved = to_crs(bdf, "EPSG:4978")
    assert ELEMENT_TOLERANCE == 1e-3
    assert primitives(moved).equals(primitives(bdf))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="the best transformation")
        to_crs(two_columns_model(beam=200_000.0), "EPSG:4978")  # 200 m stays within a mm


def test_a_mesh_is_never_in_a_geographic_crs() -> None:
    """No viewer draws a mesh in degrees: to_crs and set_crs refuse one, with_geog is the way."""
    bdf = column_model()
    with pytest.raises(ValueError, match=r"cannot move a mesh to 'WGS 84.*with_geog"):
        to_crs(bdf, "OGC:CRS84h")
    with pytest.raises(ValueError, match="a mesh cannot be in"):
        set_crs(bdf, "OGC:CRS84h")
    assert to_crs(bdf.drop("mesh"), "OGC:CRS84h").projjson["type"] == "GeographicCRS"


def test_an_affine_target_keeps_native_geom() -> None:
    bdf = native_geom_model()
    matrix = affine_transformation(bdf, "EPSG:7415")
    assert matrix is not None
    homogeneous = np.c_[SITE_POINTS, np.ones(len(SITE_POINTS))]
    assert (
        np.abs((homogeneous @ matrix.T)[:, :3] - SIXTY5.to_rd(SITE_POINTS)).max() < AFFINE_TOLERANCE
    )
    # The matrix is composed onto the sweep's placement: the profile and the depth stay in
    # the sweep's millimetres and the placement, scale included, takes them to RD metres
    rd = to_crs(bdf, "EPSG:7415")
    assert rd.frame.schema["native_geom"] == NATIVE_GEOM_DTYPE
    assert rd.frame["native_geom"].null_count() == 3
    (moved,) = rd.frame["native_geom"][3]
    (original,) = bdf.frame["native_geom"][3]
    placement = np.array(moved["placement"]).reshape(4, 4)
    origin = placement @ np.array([0.0, 0.0, 0.0, 1.0])
    assert origin[:3] == pytest.approx(SIXTY5.to_rd([[260, 420, 3200]])[0], abs=1e-6)
    assert np.linalg.norm(placement[:3, :3], axis=0) == pytest.approx(0.001)
    assert moved["profile"] == original["profile"] and moved["depth"] == 2800.0
    assert moved["direction"] == [0.0, 0.0, 1.0]
    # The LightBIM axis of the moved sweep is the moved LightBIM axis
    rd_first = simple_features(rd, lightbim=True)
    site_first = to_crs(simple_features(bdf, lightbim=True), "EPSG:7415")
    for moved_bdf in (rd_first, site_first):
        assert moved_bdf.frame["lightbim_qa"][3]["source"] == "extrusion"
    # The deviation is a length in the CRS's unit: half the diagonal of the 500 x 800 column,
    # in millimetres on the site and in metres in RD, whichever was done first (to 10 nm:
    # pyproj moves the vertices, which the reduction in RD measures, to about 5 nm)
    site_deviation = simple_features(bdf, lightbim=True).frame["lightbim_qa"][3]["deviation"]
    assert site_deviation == pytest.approx(math.hypot(250, 400))
    for moved_bdf in (rd_first, site_first):
        deviation = moved_bdf.frame["lightbim_qa"].struct.field("deviation")
        assert deviation[3] == pytest.approx(math.hypot(0.25, 0.4), abs=1e-8)
        assert deviation.null_count() == 3
    with pytest.raises(TypeError, match="QA_DTYPE"):
        to_crs(bdf.with_frame(bdf.frame.with_columns(lightbim_qa=pl.lit(1.0))), "EPSG:7415")
    axis_rd_first = shapely.from_wkb(rd_first.frame["lightbim"][3])
    axis_site_first = shapely.from_wkb(site_first.frame["lightbim"][3])
    assert shapely.get_coordinates(axis_rd_first, include_z=True) == pytest.approx(
        shapely.get_coordinates(axis_site_first, include_z=True), abs=1e-6
    )
    # A native_geom of another layout cannot be placed; an empty column passes through
    placeholder = bdf.with_frame(
        bdf.frame.with_columns(pl.Series("native_geom", [None, None, None, {"depth": 2800.0}]))
    )
    with pytest.raises(TypeError, match="NATIVE_GEOM_DTYPE"):
        to_crs(placeholder, "EPSG:7415")
    empty = bdf.with_frame(
        bdf.frame.with_columns(pl.Series("native_geom", [None] * 4, dtype=pl.Null))
    )
    assert to_crs(empty, "EPSG:7415").frame.schema["native_geom"] == pl.Null
    # Back to the site CRS is affine too, and a round trip
    back = to_crs(to_crs(empty, "EPSG:7415"), SIXTY5.crs())
    assert np.abs(vertices(back) - vertices(empty)).max() < 1e-6 / SIXTY5.unit
    assert back.crs == SIXTY5.crs()


def test_to_crs_refuses_what_pyproj_cannot_do() -> None:
    plain = plain_column_model()
    with pytest.raises(ValueError, match="set_crs"):
        to_crs(plain, "EPSG:7415")
    georeferenced = set_crs(plain, SIXTY5.crs())
    with pytest.raises(ValueError, match="three"):
        to_crs(georeferenced, "EPSG:28992")
    with pytest.raises(ValueError, match="cannot read"):
        to_crs(georeferenced, "no such crs")


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_linearized_site_to_ecef() -> None:
    matrix = linearized_site_to_ecef(SIXTY5.crs())
    # The reference: the closed-form georeferencing to RD New + NAP, then pyproj to ECEF
    rd_to_ecef = pyproj.Transformer.from_crs("EPSG:7415", "EPSG:4978", always_xy=True)

    def ecef(site_m: np.ndarray) -> np.ndarray:
        return np.column_stack(rd_to_ecef.transform(*SIXTY5.to_rd(site_m / SIXTY5.unit).T))

    origin = ecef(np.zeros((1, 3)))[0]
    assert matrix.shape == (4, 4)
    assert matrix[:3, 3] == pytest.approx(origin, abs=1e-6)
    assert matrix[3].tolist() == [0, 0, 0, 1]
    assert matrix[:3, :3] == pytest.approx(ecef(np.eye(3)).T - origin[:, None], abs=1e-6)
    # The columns are one metre along the site axes: of unit length up to the scale of RD New
    # at Eindhoven (about 1.0001) and orthogonal
    axes = matrix[:3, :3]
    assert np.linalg.norm(axes, axis=0) == pytest.approx([1, 1, 1], abs=2e-4)
    assert np.abs(axes.T @ axes - np.eye(3)).max() < 2e-4
    # The linearization holds to a tenth of a millimetre over 10 m (the earth curves 8 um)
    site_m = np.array([[10.0, -10.0, 10.0]])
    assert np.abs(matrix @ [*site_m[0], 1] - [*ecef(site_m)[0], 1]).max() < 1e-4


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_a_site_in_millimetres_and_one_in_metres_land_on_the_same_spot() -> None:
    """PROJ orders the vertical conversion of a derived CRS after a 3D Helmert, which then
    reads millimetres as metres; to_crs goes through the base CRS instead."""
    column = {"id": "column", "class": "IfcColumn", "container": "storey"}
    column["mesh"] = box(10, 20, 3200, 510, 820, 50_000)
    in_mm = set_crs(model([*SPATIAL, column]), SIXTY5.crs())
    column["mesh"] = box(0.01, 0.02, 3.2, 0.51, 0.82, 50.0)
    in_m = set_crs(model([*SPATIAL, column]), SIXTY5._replace(unit=1.0).crs())
    geographic = [to_crs(site.drop("mesh"), "OGC:CRS84h") for site in (in_mm, in_m)]
    from_mm, from_m = (site.frame["bbox"].ext.storage().struct.unnest() for site in geographic)
    difference = np.abs(from_mm.to_numpy() - from_m.to_numpy())[3]
    assert difference[[0, 1, 3, 4]].max() < 1e-8  # degrees
    assert difference[[2, 5]].max() < 1e-6  # metres
    from_mm, from_m = vertices(to_crs(in_mm, "EPSG:4978")), vertices(to_crs(in_m, "EPSG:4978"))
    assert np.abs(from_mm - from_m).max() < 1e-3
    assert (
        np.abs(
            linearized_site_to_ecef(SIXTY5.crs())
            - linearized_site_to_ecef(SIXTY5._replace(unit=1.0).crs())
        ).max()
        < 1e-3
    )


@pytest.fixture(scope="module")
def sixty5_geog(sixty5_structural_features: BimDataFrame) -> BimDataFrame:
    """The Sixty5 structural model georeferenced, with its footprints in OGC:CRS84h."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the best transformation")
        return with_geog(set_crs(sixty5_structural_features, SIXTY5.crs()))


@pytest.mark.filterwarnings("ignore:Best transformation is not available")
def test_with_geog_puts_sixty5_at_strijp_s(
    sixty5_structural_features: BimDataFrame, sixty5_geog: BimDataFrame
) -> None:
    frame = sixty5_geog.frame
    assert frame.columns == [*sixty5_structural_features.frame.columns, "geog"]
    assert isinstance(frame.schema["geog"], MultiPolygonXYZ)
    assert crs_label(frame.schema["geog"]) == GEOG_CRS
    assert sixty5_geog.crs == SIXTY5.crs()  # the model stays in its site CRS
    # set_crs labels the footprints with the site CRS and leaves their values as they are
    footprint = sixty5_structural_features.frame["footprint"]
    assert frame["footprint"].ext.storage().equals(footprint.ext.storage())
    assert (
        frame["mesh"].ext.storage().equals(sixty5_structural_features.frame["mesh"].ext.storage())
    )
    assert crs_label(frame.schema["mesh"]) == crs_text(sixty5_geog.projjson)
    assert frame["geog"].null_count() == 40
    assert (frame["geog"].is_null() == frame["footprint"].is_null()).all()

    geog = geogs(sixty5_geog)
    has = np.array([g is not None for g in geog])
    assert has.sum() == 2647
    assert shapely.has_z(geog[has]).all()
    assert not shapely.is_empty(geog[has]).any()
    site = footprints(sixty5_structural_features)
    assert shapely.get_type_id(geog[has]).tolist() == shapely.get_type_id(site[has]).tolist()
    assert shapely.get_num_coordinates(geog[has]).tolist() == (
        shapely.get_num_coordinates(site[has]).tolist()
    )

    # Where: the model is within 100 m of the site origin (0.0015 degrees of longitude at
    # 51.4 N), and the Helmert fallback without the NSGI grids is off by about a metre, 1e-5
    # degrees, so a box of 0.002 degrees around Strijp-S holds with or without the grids
    bounds = shapely.bounds(geog[has])
    assert (np.abs(bounds[:, [0, 2]] - SIXTY5_LON_LAT[0]) < 0.002).all()
    assert (np.abs(bounds[:, [1, 3]] - SIXTY5_LON_LAT[1]) < 0.002).all()

    # Exactly: every coordinate is where the reference transformation puts it
    expected = rd_to_geog(coordinates(site[has]))
    got = coordinates(geog[has])
    assert np.abs(got[:, :2] - expected[:, :2]).max() < 1e-9
    assert np.abs(got[:, 2] - expected[:, 2]).max() < 1e-6

    # Heights: the footprints lie at their storey's NAP level, and geog has that as an
    # ellipsoidal height (NAP plus the geoid, 40 to 50 m at Eindhoven) when PROJ has the
    # NSGI grids; without them its ballpark vertical step passes the NAP height through
    levels = dict(sixty5_structural_features.frame.select("id", "elevation").iter_rows())
    refs = frame["footprint_ref"].to_numpy()[has]
    nap = np.repeat(
        [SIXTY5.orthometric_height + 0.001 * levels[ref] for ref in refs],
        shapely.get_num_coordinates(geog[has]),
    )
    group = pyproj.transformer.TransformerGroup("EPSG:7415", "OGC:CRS84h", always_xy=True)
    if group.best_available:
        assert 40 < (got[:, 2] - nap).min() and (got[:, 2] - nap).max() < 50
    else:
        assert np.abs(got[:, 2] - nap).max() < 1e-6


def test_geog_is_the_primary_geoparquet_column_of_sixty5(
    sixty5_geog: BimDataFrame, tmp_path
) -> None:
    frame = sixty5_geog.frame
    geo = geo_metadata(frame)
    assert geo is not None
    assert geo["primary_column"] == "geog"
    assert list(geo["columns"]) == ["geog", "footprint"]
    geog = geo["columns"]["geog"]
    assert geog["crs"] == CRS84H
    assert pyproj.CRS.from_json_dict(geog["crs"]) == pyproj.CRS("OGC:CRS84h")
    assert geog["geometry_types"] == ["MultiPolygon Z"]
    assert "covering" not in geog  # bbox is in the site's millimetres, not in degrees
    lon0, lat0, lon1, lat1 = geog["bbox"]
    assert abs(lon0 - SIXTY5_LON_LAT[0]) < 0.002 and abs(lon1 - SIXTY5_LON_LAT[0]) < 0.002
    assert abs(lat0 - SIXTY5_LON_LAT[1]) < 0.002 and abs(lat1 - SIXTY5_LON_LAT[1]) < 0.002
    bounds = shapely.bounds(geogs(sixty5_geog))
    assert [lon0, lat0] == pytest.approx(np.nanmin(bounds[:, :2], axis=0).tolist())
    assert [lon1, lat1] == pytest.approx(np.nanmax(bounds[:, 2:], axis=0).tolist())
    footprint = geo["columns"]["footprint"]
    assert pyproj.CRS.from_json_dict(footprint["crs"]) == SIXTY5.crs()
    assert footprint["covering"]["bbox"]["xmin"] == ["bbox", "xmin"]

    path = tmp_path / "sixty5_geog.parquet"
    sixty5_geog.write_parquet(path)
    assert json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY]) == geo
    assert read_parquet(path).equals(sixty5_geog)

    geopandas = pytest.importorskip("geopandas")
    gdf = geopandas.read_parquet(path, columns=["id", "class", "geog"])
    assert gdf.geometry.name == "geog"
    assert gdf.crs == pyproj.CRS("OGC:CRS84h")
    assert gdf.geometry.isna().sum() == 40
    # GeoJSON as it is: longitude, latitude and a height in metres per coordinate
    columns = gdf[gdf["class"] == "IfcColumn"].head(1)
    feature = json.loads(columns.to_json())["features"][0]
    assert feature["geometry"]["type"] == "MultiPolygon"
    lon, lat, z = feature["geometry"]["coordinates"][0][0][0]
    assert abs(lon - SIXTY5_LON_LAT[0]) < 0.002 and abs(lat - SIXTY5_LON_LAT[1]) < 0.002
    assert -12 < z < 130  # NAP -12..76 m, plus the geoid with the grids


def test_duckdb_spatial_reads_geog_as_the_primary_column(
    sixty5_geog: BimDataFrame, tmp_path
) -> None:
    """DuckDB spatial takes geog with its CRS and gives GeoJSON from it as it is, and the
    footprint keeps its bbox covering next to it."""
    duckdb = pytest.importorskip("duckdb")
    connection = duckdb.connect()
    try:
        connection.install_extension("spatial")
        connection.load_extension("spatial")
    except duckdb.Error as error:  # the extension repository is not reachable everywhere
        pytest.skip(f"DuckDB spatial extension unavailable: {error}")
    path = tmp_path / "sixty5_geog.parquet"
    sixty5_geog.write_parquet(path)
    source = f"read_parquet('{path.as_posix()}')"
    geo = connection.execute(
        f"SELECT decode(value) FROM parquet_kv_metadata('{path.as_posix()}') "
        "WHERE decode(key) = 'geo'"
    ).fetchone()
    assert geo is not None
    assert json.loads(geo[0])["primary_column"] == "geog"
    types = connection.execute(
        f"SELECT ST_GeometryType(geog) AS type, count(*) AS n FROM {source} "
        "WHERE geog IS NOT NULL GROUP BY 1"
    ).fetchall()
    assert {str(kind): n for kind, n in types} == {"MULTIPOLYGON": 2647}
    assert connection.execute(f"SELECT count(*) FROM {source} WHERE geog IS NULL").fetchone() == (
        40,
    )
    # GeoJSON as it is: a column's footprint in longitude, latitude and height, at Strijp-S
    row = connection.execute(
        f"SELECT ST_AsGeoJSON(geog), ST_ZMin(geog), ST_ZMax(geog) FROM {source} "
        "WHERE class = 'IfcColumn' LIMIT 1"
    ).fetchone()
    assert row is not None
    feature = json.loads(row[0])
    assert feature["type"] == "MultiPolygon"
    lon, lat, height = feature["coordinates"][0][0][0]
    assert abs(lon - SIXTY5_LON_LAT[0]) < 0.002 and abs(lat - SIXTY5_LON_LAT[1]) < 0.002
    # flat at its storey's level, up to how the geoid's height changes across the column
    assert -12 < height < 130 and row[1] == pytest.approx(row[2], abs=1e-3)
    # The footprint's bbox covering still filters in the site's millimetres
    frame = sixty5_geog.frame
    column = frame.filter(pl.col("class") == "IfcColumn").row(0, named=True)["bbox"]
    window = (
        column["xmin"] - 5000,
        column["ymin"] - 5000,
        column["xmax"] + 5000,
        column["ymax"] + 5000,
    )
    bbox = pl.col("bbox").ext.storage().struct
    expected = frame.filter(
        (bbox.field("xmin") <= window[2])
        & (bbox.field("ymin") <= window[3])
        & (bbox.field("xmax") >= window[0])
        & (bbox.field("ymax") >= window[1])
    )
    in_window = connection.execute(
        f"SELECT id FROM {source} WHERE bbox.xmin <= {window[2]} AND bbox.ymin <= {window[3]} "
        f"AND bbox.xmax >= {window[0]} AND bbox.ymax >= {window[1]}"
    ).fetchall()
    assert 0 < len(in_window) < len(frame)
    assert {row[0] for row in in_window} == set(expected["id"])
    covered = connection.execute(
        f"SELECT count(*) FROM {source} WHERE footprint IS NOT NULL AND NOT "
        "ST_Within(footprint, ST_MakeEnvelope(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax))"
    )
    assert covered.fetchone() == (0,)


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_with_geog_on_a_column() -> None:
    bdf = column_model(COLUMN_FOOTPRINT)
    placed = with_geog(bdf)
    frame = placed.frame
    assert frame.columns == [*MODEL_COLUMNS, "footprint", "geog"]
    assert frame["geog"].null_count() == 3
    assert frame["footprint"].equals(bdf.frame["footprint"])
    assert placed.projjson == bdf.projjson
    geog = geogs(placed)[3]
    assert geog.geom_type == "MultiPolygon" and geog.has_z
    expected = rd_to_geog(coordinates(COLUMN_FOOTPRINT))
    got = coordinates(geog)
    assert np.abs(got[:, :2] - expected[:, :2]).max() < 1e-9
    assert np.abs(got[:, 2] - expected[:, 2]).max() < 1e-6
    # Independently of pyproj's choice of operation: the corner (10, 20) mm lies 2 cm from the
    # site origin, so it is within 1e-4 degrees (10 m) of the origin's known position whether
    # PROJ runs the Helmert or RDNAPTRANS2018, and not if it ran the null-shift ballpark
    assert np.abs(got[0, :2] - SIXTY5_LON_LAT).max() < 1e-4
    # A second call replaces the column where it is; simple_features drops it instead
    assert with_geog(placed).frame.columns == frame.columns
    assert with_geog(placed).frame["geog"].equals(frame["geog"])
    assert "geog" not in simple_features(placed).frame.columns
    # An empty footprint gives an empty geog, not a null one
    empty = with_geog(column_model(shapely.from_wkt("POLYGON Z EMPTY"))).frame
    wkt = empty.select(to_wkt("geog").ext.storage())["geog"]
    assert wkt.to_list() == [None, None, None, "MULTIPOLYGON Z EMPTY"]


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_to_crs_leaves_geog_as_it_is() -> None:
    assert "geog" not in WKB_COLUMNS
    placed = with_geog(column_model(COLUMN_FOOTPRINT))
    rd = to_crs(placed, "EPSG:7415")
    assert rd.frame.columns == placed.frame.columns
    assert rd.frame["geog"].equals(placed.frame["geog"])
    assert not rd.frame["footprint"].equals(placed.frame["footprint"])
    # with_geog on the moved model gives the same column again
    assert np.abs(coordinates(geogs(with_geog(rd))[3]) - coordinates(geogs(placed)[3])).max() < 1e-9
    # Moving the whole model to OGC:CRS84h puts the footprint where geog already is
    geographic = to_crs(placed.drop("mesh"), "OGC:CRS84h")
    assert geographic.frame["geog"].equals(placed.frame["geog"])
    moved = coordinates(footprints(geographic)[3])
    assert np.abs(moved - coordinates(geogs(placed)[3])).max() < 1e-9


def test_a_model_without_rows_moves_too() -> None:
    none = column_model(COLUMN_FOOTPRINT).head(0)
    moved = to_crs(none, "EPSG:7415")
    assert len(moved) == 0
    assert moved.crs == pyproj.CRS("EPSG:7415")  # the dtypes carry it without rows
    geog = with_geog(none)
    assert len(geog) == 0
    assert crs_label(geog.frame.schema["geog"]) == GEOG_CRS
    with pytest.raises(ValueError, match="three"):
        to_crs(none, "EPSG:28992")


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_a_web_map_of_models_in_two_crss_is_geoparquet(tmp_path) -> None:
    """geog is in OGC:CRS84h in every model, so the geog of models in two BIM CRSs stacks
    with polars and writes as GeoParquet, where the models themselves do not stack."""
    site = with_geog(column_model(COLUMN_FOOTPRINT))
    rd = to_crs(site, "EPSG:7415")
    with pytest.raises(ValueError, match="one BIM CRS"):
        concat([site, rd])
    web = pl.concat([bdf.frame.select("id", "class", "geog") for bdf in (site, rd)])
    path = tmp_path / "web.parquet"
    write_geoparquet(path, web)
    geo = json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY])
    assert list(geo["columns"]) == ["geog"]
    assert geo["columns"]["geog"]["crs"] == CRS84H
    back = pl.read_parquet(path)
    assert back["geog"].ext.storage().equals(web.select(to_wkb("geog"))["geog"].ext.storage())


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_with_geog_refuses_what_it_cannot_place() -> None:
    plain = plain_column_model()
    with pytest.raises(ValueError, match="simple_features"):
        with_geog(plain)
    # A plain EngineeringCRS says nothing about where the model is on earth
    unplaced = plain.with_frame(
        plain.frame.with_columns(pl.Series("footprint", [None] * 4, dtype=pl.Binary))
    )
    with pytest.raises(ValueError, match="set_crs"):
        with_geog(unplaced)
    assert plain.projjson["type"] == "EngineeringCRS"
    not_wkb = column_model(COLUMN_FOOTPRINT).frame.with_columns(footprint=pl.lit("POLYGON EMPTY"))
    with pytest.raises(TypeError, match="MultiPolygonXYZ or ISO WKB"):
        with_geog(not_wkb)


def test_with_geog_warns_when_the_best_transformation_needs_missing_grids() -> None:
    bdf = column_model(COLUMN_FOOTPRINT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        group = pyproj.transformer.TransformerGroup("EPSG:7415", "OGC:CRS84h", always_xy=True)
        with_geog(bdf)
    about_grids = [w for w in caught if str(w.message).startswith("the best transformation")]
    if group.best_available:
        assert not about_grids
    else:
        assert len(about_grids) == 1
        assert "nl_nsgi_rdtrans2018.tif" in str(about_grids[0].message)
        assert about_grids[0].filename == __file__  # it points at the caller of with_geog


@pytest.mark.filterwarnings("ignore:the best transformation")
def test_geog_and_lightbim_are_geoparquet_geometries_together(tmp_path) -> None:
    bdf = with_geog(simple_features(native_geom_model(), lightbim=True))
    path = tmp_path / "both.parquet"
    bdf.write_parquet(path)
    geo = json.loads(pl.read_parquet_metadata(path)[GEO_METADATA_KEY])
    assert geo["primary_column"] == "geog"
    assert list(geo["columns"]) == ["geog", "footprint", "lightbim"]
    assert geo["columns"]["lightbim"]["crs"] == bdf.projjson
    assert geo["columns"]["lightbim"]["covering"]["bbox"]["xmin"] == ["bbox", "xmin"]
    assert read_parquet(path).equals(bdf)
    # simple_features drops geog, which belonged to the old footprints, and adds lightbim again
    again = simple_features(bdf, lightbim=True)
    assert "geog" not in again.frame.columns
    assert again.frame["lightbim"].equals(bdf.frame["lightbim"])
    # to_crs moves lightbim and leaves geog as it is
    rd = to_crs(bdf, "EPSG:7415")
    assert rd.frame["geog"].equals(bdf.frame["geog"])
    assert not rd.frame["lightbim"].equals(bdf.frame["lightbim"])
