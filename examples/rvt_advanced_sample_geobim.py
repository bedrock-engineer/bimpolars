# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "bimpolars[speckle]",
#     "folium==0.20.0",
#     "geopandas==1.2.0",
#     "geopolars",
#     "mapclassify==2.11.0",
#     "marimo",
#     "matplotlib==3.11.2",
#     "polars",
#     "pyarrow",
#     "pyproj==3.8.0",
#     "shapely==2.2.0",
#     "specklepy[bundle]==2026.9.1",
#     "specklewidgets",
# ]
#
# [tool.uv.sources]
# # the last bimpolars whose BimDataFrame specklewidgets can draw, until kijkdoos replaces it
# bimpolars = { git = "https://github.com/bedrock-engineer/bimpolars", rev = "af96b573a0f1313bbc249d1776ea0d38946e0ef1" }
# specklewidgets = { git = "https://github.com/bedrock-engineer/specklestuff" }
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import tempfile
    from pathlib import Path

    import geopandas as gpd
    import geopolars as geo
    import marimo as mo
    import polars as pl
    import pyproj
    import shapely
    import shapely.affinity
    from pyproj import CRS, Transformer
    from specklepy.objects.models.units import get_scale_factor_from_string
    from specklewidgets import GeoSpeckleViewer, SpeckleViewer
    from specklewidgets.geo import osm_ground_map, pdok_3d_buildings

    import bimpolars as bim
    from bimpolars.geometry import geometries

    return (
        CRS,
        GeoSpeckleViewer,
        Path,
        SpeckleViewer,
        Transformer,
        bim,
        geo,
        geometries,
        get_scale_factor_from_string,
        gpd,
        mo,
        osm_ground_map,
        pdok_3d_buildings,
        pl,
        pyproj,
        shapely,
        tempfile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Revit Advanced Sample Project in Amsterdam Noord

    The architecture, structure and MEP models of Autodesk's Revit Advanced Sample Project, and
    Speckle's import of the architecture model's IFC export, as Speckle published them: each
    version's v3 objects and its Speckle bundle. This notebook

    1. reads each version into a BimDataFrame with `read_speckle`, with footprints and
       LightBIM features
    2. shows where each model says it is: its ground floor slab at its geolocation
    3. lines the models up on their survey points and places them in Amsterdam Noord with one
       georeferenced BIM CRS, in which they stack into one BimDataFrame
    4. combines the architecture and structure models into one model
    5. writes the models as GeoParquet and reads them back

    The versions are the bimpolars test data, so the notebook needs no Speckle account.
    bedrock-experiments' `speckle/rvt_advanced_sample_project_to_r2.py` received them from
    app.speckle.systems and pushed them to the bimpolars bucket.

    Run it from a checkout of bimpolars with
    `uvx marimo edit --sandbox examples/rvt_advanced_sample_geobim.py`: the header installs
    bimpolars and specklewidgets from GitHub, bimpolars at the last version whose BimDataFrame is a
    class, which specklewidgets needs. The NSGI grids make PROJ follow
    RDNAPTRANS™2018, and the GeoSpeckle Viewers load their surroundings from PDOK and
    OpenStreetMap. The functions are under Implementation at the bottom.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Speckle versions
    """)
    return


@app.cell
def _(bim, pl):
    # The v3 objects of the four versions are in one Parquet file, and each version has its Speckle
    # bundle (the eav.*, envelope.* and geometries tables). fetch and fetch_bundle download them
    # from the bimpolars bucket on first use, or find them in BIMPOLARS_DATA_DIR.
    speckle_v3_objects = pl.read_parquet(bim.data.fetch(bim.data.RVT_SPECKLE_V3_OBJECTS))
    _model_names = dict(speckle_v3_objects.select("version_id", "model_name").unique().iter_rows())
    speckle_versions = {
        _model_names[_version.version_id]: _version
        for _version in (
            bim.data.RVT_SPECKLE_ARCH,
            bim.data.RVT_SPECKLE_STR,
            bim.data.RVT_SPECKLE_MEP,
            bim.data.RVT_SPECKLE_IFC,
        )
    }
    bundles = {
        _name: bim.data.fetch_bundle(_version.bundle)
        for _name, _version in speckle_versions.items()
    }
    version_objects = {
        _name: bim.version_objects(speckle_v3_objects, _version.version_id)
        for _name, _version in speckle_versions.items()
    }
    pl.DataFrame(
        [
            {
                "model_name": _name,
                "model_id": _version.model_id,
                "version_id": _version.version_id,
                "speckle_v3_objects": len(version_objects[_name]),
                "speckle_bundle_tables": len(list(bundles[_name].glob("*.parquet"))),
                "speckle_bundle_mb": round(
                    sum(_path.stat().st_size for _path in bundles[_name].glob("*.parquet")) / 1e6, 1
                ),
            }
            for _name, _version in speckle_versions.items()
        ]
    )
    return bundles, version_objects


@app.cell
def _(SpeckleViewer, version_objects):
    # The versions as Speckle published them, each in its own coordinates
    SpeckleViewer(list(version_objects.values()))
    return


@app.cell
def _(bundles, mo, version_bimdataframe, version_objects):
    # Each version as a BimDataFrame with footprints and LightBIM features, read once, so that
    # editing the placement below does not read them again. read_speckle takes the categories,
    # parameters and levels from the bundle.
    speckle_bims = {
        _name: version_bimdataframe(_objects, bundles[_name])
        for _name, _objects in mo.status.progress_bar(
            version_objects.items(), title="Reading", total=len(version_objects)
        )
    }
    speckle_bims["rvt-advanced-sample-str"]
    return (speckle_bims,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Floor slab footprints

    Where each model says it is. A footprint is the outline of a model's ground floor slab: the largest
    Revit floor, or IfcSlab of type FLOOR or BASESLAB, on the lowest level. A Revit model goes from model
    coordinates to shared coordinates with its sharedCoordinates transform, so its survey point sits at
    the geolocation Revit stores. An IFC model has no such transform: its IfcSite geolocation sits at
    the model's origin. The dots are the geolocations.
    """)
    return


@app.cell(hide_code=True)
def _(bundles, gpd, ground_slab_footprint, mo, speckle_bims):
    # The ground floor slab of each model, at the geolocation of its survey point
    slab_footprints = gpd.GeoDataFrame(
        [
            ground_slab_footprint(_name, bundles[_name], _bim)
            for _name, _bim in speckle_bims.items()
        ],
        crs="EPSG:4326",
    )
    slab_model = mo.ui.radio(
        options=["All models", *slab_footprints["model_name"]],
        value=slab_footprints["model_name"].iloc[0],
        inline=True,
    )
    slab_model
    return slab_footprints, slab_model


@app.cell(hide_code=True)
def _(gpd, slab_footprints, slab_model):
    # The picked model's slab footprint, with a dot at its geolocation
    _slabs = (
        slab_footprints
        if slab_model.value == "All models"
        else slab_footprints[slab_footprints["model_name"] == slab_model.value]
    )
    _geolocations = gpd.GeoDataFrame(
        _slabs[["model_name", "latitude", "longitude"]],
        geometry=gpd.points_from_xy(_slabs["longitude"], _slabs["latitude"]),
        crs="EPSG:4326",
    )
    _map = _slabs.explore(column="model_name", style_kwds={"fillOpacity": 0.6})
    _geolocations.explore(m=_map, color="black", marker_kwds={"radius": 4})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Aligning the models in Amsterdam Noord

    The black dots above are the survey points. The architecture and structure models share theirs,
    at the bottom left of the ground floor slab, and their columns coincide to the millimeter. The MEP
    model's survey point was never set: it still sits on the internal origin, and its geolocation is
    Munich. Fitting MEP's structural columns onto the architecture model's puts the shared survey point
    at (-12.28, -12.31) m in MEP's internal coordinates, give or take 10 cm, as MEP drew its columns
    again by hand.

    With the survey points lined up, all models go to Amsterdam Noord with the parameters fitted
    from the Rhino placement of the structure model (`amsterdam_noord_geobim.py` in
    bedrock-experiments): where the architecture model's internal origin lies in RD New + NAP
    height (EPSG:7415), and how far it is rotated from grid north.

    Each model gets a georeferenced BIM CRS of its own that puts its survey point on the
    architecture model's, and `to_crs` moves it into the architecture model's georeferenced BIM
    CRS. One CRS for all of them is what lets `bim.concat` stack them: a geopolars column has one
    CRS, so a BimDataFrame has one BIM CRS.
    """)
    return


@app.cell
def _():
    # The MEP model's survey point, which Revit left on the internal origin, in internal mm
    SURVEY_POINT_CORRECTIONS = {"rvt-advanced-sample-mep": (-12275.0, -12309.0, 0.0)}
    # The architecture model's internal origin in RD New + NAP height, fitted in bedrock-experiments'
    # amsterdam_noord_geobim.py
    AMS_NOORD_GEOREF_PARAMS = {
        "compound_crs": "EPSG:7415",
        "easting": 122096,
        "northing": 488756,
        "orthometric_height": 3.3,
        "rotation": -160,
    }
    return AMS_NOORD_GEOREF_PARAMS, SURVEY_POINT_CORRECTIONS


@app.cell
def _(AMS_NOORD_GEOREF_PARAMS, mo):
    # To edit: the map below follows every change, the GeoSpeckleViewer only the Place button
    ams_noord_georef = mo.ui.dictionary(
        {
            "compound_crs": mo.ui.text(
                value=AMS_NOORD_GEOREF_PARAMS["compound_crs"], disabled=True
            ),
            "easting": mo.ui.number(
                value=AMS_NOORD_GEOREF_PARAMS["easting"],
                step=1,
                debounce=True,
            ),
            "northing": mo.ui.number(
                value=AMS_NOORD_GEOREF_PARAMS["northing"],
                step=1,
                debounce=True,
            ),
            "orthometric_height": mo.ui.number(
                value=AMS_NOORD_GEOREF_PARAMS["orthometric_height"],
                step=0.2,
                debounce=True,
            ),
            "rotation": mo.ui.number(
                value=AMS_NOORD_GEOREF_PARAMS["rotation"],
                step=2,
                debounce=True,
            ),
        },
        label="amsterdam_noord_georef_params",
    )
    # The parameters the models in the GeoSpeckleViewer are placed with: the ones above as they were when
    # Place was last pressed
    get_placed_georef, set_placed_georef = mo.state(AMS_NOORD_GEOREF_PARAMS)
    ams_noord_place = mo.ui.button(
        label="Place the models in the GeoSpeckleViewer",
        on_click=lambda _: set_placed_georef(ams_noord_georef.value),
    )
    return ams_noord_georef, ams_noord_place, get_placed_georef


@app.cell(hide_code=True)
def _(
    CRS,
    Transformer,
    ams_noord_georef,
    ams_noord_place,
    bim,
    bundles,
    gpd,
    ground_slab,
    mo,
    shapely,
    speckle_bims,
    survey_point,
):
    # The structure model's ground floor slab where the parameters below put it
    _georef = ams_noord_georef.value
    _bim_crs = bim.georeferenced_bim_crs(**_georef, unit="millimetre", name="Amsterdam Noord")
    _to_compound = Transformer.from_crs(_bim_crs, _georef["compound_crs"], always_xy=True)
    _slab = ground_slab(speckle_bims["rvt-advanced-sample-str"])
    # From the structure model's survey point to the architecture model's, where the georeferenced BIM CRS starts
    _shift = [
        _ref - _own
        for _ref, _own in zip(
            survey_point(bundles["rvt-advanced-sample-arch"]),
            survey_point(bundles["rvt-advanced-sample-str"]),
            strict=True,
        )
    ]
    _outline = shapely.affinity.translate(shapely.force_3d(_slab["footprint"]), *_shift)
    _outline = shapely.force_2d(
        shapely.transform(_outline, _to_compound.transform, include_z=True, interleaved=False)
    )
    _map = gpd.GeoDataFrame(
        [
            {
                "slab": _slab["name"],
                "level": _slab["level"],
                "area_m2": round(_slab["area_m2"]),
            }
        ],
        geometry=[_outline],
        crs=CRS(_georef["compound_crs"]).sub_crs_list[0],
    ).explore(style_kwds={"fillOpacity": 0.5})
    mo.vstack([_map, ams_noord_georef, ams_noord_place])
    return


@app.cell(hide_code=True)
def _(
    SURVEY_POINT_CORRECTIONS,
    Transformer,
    bim,
    bundles,
    get_placed_georef,
    pl,
    pyproj,
    speckle_bims,
    survey_point,
):
    # RD New + NAP to WGS 84 follows RDNAPTRANS2018 only with the NSGI grids, which PROJ fetches
    pyproj.network.set_network_enabled(True)

    # Each model in the architecture model's georeferenced BIM CRS: its own CRS puts its survey point on the
    # architecture model's, and to_crs moves its geometry from there
    _georef = get_placed_georef()
    ams_noord_bim_crs = bim.georeferenced_bim_crs(
        **_georef, unit="millimetre", name="Amsterdam Noord"
    )
    _site_to_compound = Transformer.from_crs(
        ams_noord_bim_crs, _georef["compound_crs"], always_xy=True
    )
    _reference = survey_point(bundles["rvt-advanced-sample-arch"])
    ams_noord_models = {}
    _rows = []
    for _name, _bim in speckle_bims.items():
        _survey = SURVEY_POINT_CORRECTIONS.get(_name, survey_point(bundles[_name]))
        _origin = _site_to_compound.transform(
            *(_ref - _own for _ref, _own in zip(_reference, _survey, strict=True))
        )
        _crs = bim.georeferenced_bim_crs(
            _georef["compound_crs"],
            *_origin,
            _georef["rotation"],
            unit=_bim,
            name=_name,
        )
        ams_noord_models[_name] = bim.to_crs(bim.set_crs(_bim, _crs), ams_noord_bim_crs)
        _rows.append(
            {
                "model_name": _name,
                "survey_point_mm": [round(_value, 1) for _value in _survey],
                "internal_origin_easting": round(_origin[0], 3),
                "internal_origin_northing": round(_origin[1], 3),
                "internal_origin_height": round(_origin[2], 3),
            }
        )

    # All models as one BimDataFrame in the georeferenced BIM CRS, with the model each element comes
    # from. Element ids are unique across the models; only the synthetic level ids (level-3) repeat.
    # model_name goes first and the long Revit ids last, so that a table of it reads from the model.
    ams_noord_bim = bim.concat(
        [
            _bimdf.with_columns(model_name=pl.lit(_name))
            for _name, _bimdf in ams_noord_models.items()
        ],
        how="diagonal_relaxed",
    ).select("model_name", pl.exclude("model_name", "id"), "id")
    pl.DataFrame(_rows)
    return ams_noord_bim, ams_noord_models


@app.cell
def _(ams_noord_models, osm_ground_map, pdok_3d_buildings):
    # OpenStreetMap 150 m around the architecture model, and the 3D BAG over the same area
    _arch = ams_noord_models["rvt-advanced-sample-arch"]
    ams_noord_ground_map = osm_ground_map(_arch)
    ams_noord_tilesets = [pdok_3d_buildings(_arch, ams_noord_ground_map["bounds"])]
    return ams_noord_ground_map, ams_noord_tilesets


@app.cell(hide_code=True)
def _(
    GeoSpeckleViewer,
    ams_noord_bim,
    ams_noord_ground_map,
    ams_noord_tilesets,
    bundles,
    mo,
    survey_point,
):
    # All models in Amsterdam Noord as one BimDataFrame, with axes at the shared survey point
    ams_noord_viewer = mo.ui.anywidget(
        GeoSpeckleViewer(
            ams_noord_bim,
            ground_map=ams_noord_ground_map,
            tilesets=ams_noord_tilesets,
            markers=[
                {
                    "name": "Survey Point",
                    "position": [
                        _value / 1000
                        for _value in survey_point(bundles["rvt-advanced-sample-arch"])
                    ],
                }
            ],
            height=550,
        )
    )
    ams_noord_viewer
    return (ams_noord_viewer,)


@app.cell(hide_code=True)
def _(ams_noord_bim, ams_noord_viewer, mo, pl):
    # A BimDataFrame's table names its BIM CRS above the rows, instead of showing its PROJJSON
    selected_elements_bdf = ams_noord_bim.filter(
        pl.col("id").is_in([_obj["applicationId"] for _obj in ams_noord_viewer.value["selected"]])
    )
    mo.vstack(
        [
            mo.md(f"**Selected elements**: {len(selected_elements_bdf)}"),
            selected_elements_bdf,
        ]
    )
    return


@app.cell
def _(
    GeoSpeckleViewer,
    ams_noord_ground_map,
    ams_noord_models,
    ams_noord_tilesets,
    mo,
    pl,
):
    # The structure model's elements below ground level: those whose bbox tops out at or under the
    # ground map, which lies at the site origin's height (z = 0, the placed orthometric height).
    # bbox is a geopolars BoxXYZ: its fields are those of its storage Struct.
    _str = ams_noord_models["rvt-advanced-sample-str"]
    ams_noord_str_below_ground = _str.filter(pl.col("bbox").ext.storage().struct.field("zmax") <= 0)
    ams_noord_str_below_ground_viewer = mo.ui.anywidget(
        GeoSpeckleViewer(
            ams_noord_str_below_ground,
            # Translucent, since every element here lies under the map
            ground_map={**ams_noord_ground_map, "opacity": 0.35},
            tilesets=ams_noord_tilesets,
            height=540,
        )
    )
    mo.vstack(
        [
            mo.md(
                f"{len(ams_noord_str_below_ground)} of {len(_str)} elements of the structure model lie below ground level."
            ),
            ams_noord_str_below_ground_viewer,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Combining the architecture and structure models

    One model of the building: all of the structure model, plus the elements of the architecture
    model that the structure model doesn't have already. The architecture model's site and
    placeholder content stays out (topography, planting, parking, entourage, masses, rooms,
    levels), and so does its own structure: the structure model is the structural design, and the
    architecture model's canopy, for one, is a different design (W250 columns and 8K1 joists
    against the structure model's UC356 columns, UB beams and concrete deck).

    An architecture element counts as modelled by the structure model when at least 80 % of its
    bbox lies inside the bbox of a structure element of the same class, like the hollow core
    planks inside the 300 mm slabs and the core walls inside the structure model's. Across
    classes the test is too coarse: mullions fall inside the bbox of a slab.
    """)
    return


@app.cell
def _(ams_noord_models, mo, pl):
    # Arch and str in one BimDataFrame: all of str, plus the arch elements that str doesn't model
    # already
    ARCH_SITE_CLASSES = [
        "Topography",
        "Planting",
        "Parking",
        "Entourage",
        "Mass",
        "Rooms",
        "<Room Separation>",
        "Levels",
    ]
    ARCH_STRUCTURAL_CLASSES = [
        "Structural Columns",
        "Structural Framing",
        "Structural Beam Systems",
    ]
    # Arch's 75 mm canopy roof lay on arch's canopy joists; on str's concrete deck it would float
    ARCH_CANOPY_ROOF_ID = "5d2f94ca-45eb-4b7a-a78b-f803f510b4c4-0003122e"
    _arch = ams_noord_models["rvt-advanced-sample-arch"]
    _str = ams_noord_models["rvt-advanced-sample-str"]
    _arch_frame = _arch.frame.filter(
        ~pl.col("class").cast(pl.String).is_in(ARCH_SITE_CLASSES + ARCH_STRUCTURAL_CLASSES),
        pl.col("id") != ARCH_CANOPY_ROOF_ID,
    )
    _axes = ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")

    def _boxes(frame, suffix):
        return frame.filter(pl.col("bbox").is_not_null()).select(
            pl.col("id").alias(f"id{suffix}"),
            pl.col("class").cast(pl.String),
            *(
                pl.col("bbox").ext.storage().struct.field(_axis).alias(f"{_axis}{suffix}")
                for _axis in _axes
            ),
        )

    def _extent(axis):
        return (
            pl.min_horizontal(f"{axis}max_a", f"{axis}max_s")
            - pl.max_horizontal(f"{axis}min_a", f"{axis}min_s")
        ).clip(0)

    _arch_in_str = (
        _boxes(_arch_frame, "_a")
        .join(_boxes(_str.frame, "_s"), on="class")
        .with_columns(
            _inside=_extent("x")
            * _extent("y")
            * _extent("z")
            / (
                (pl.col("xmax_a") - pl.col("xmin_a"))
                * (pl.col("ymax_a") - pl.col("ymin_a"))
                * (pl.col("zmax_a") - pl.col("zmin_a"))
            )
        )
        .filter(pl.col("_inside") >= 0.8)
        .get_column("id_a")
        .unique()
    )
    ams_noord_arch_str = _str.with_frame(
        pl.concat(
            [
                _str.frame.with_columns(model_name=pl.lit("rvt-advanced-sample-str")),
                _arch_frame.filter(~pl.col("id").is_in(_arch_in_str.implode())).with_columns(
                    model_name=pl.lit("rvt-advanced-sample-arch")
                ),
            ],
            how="diagonal_relaxed",
        )
    )
    mo.md(
        f"""
        {len(_arch.frame) - len(_arch_frame)} site, placeholder and structural elements of arch left out

        {len(_arch_in_str)} arch elements modelled by str

        {len(ams_noord_arch_str)} elements combined
        """
    )
    return (ams_noord_arch_str,)


@app.cell
def _(
    GeoSpeckleViewer,
    ams_noord_arch_str,
    ams_noord_ground_map,
    ams_noord_tilesets,
    mo,
):
    # Arch and str combined in Amsterdam Noord, colored by class
    ams_noord_arch_str_viewer = mo.ui.anywidget(
        GeoSpeckleViewer(
            ams_noord_arch_str,
            color="class",
            ground_map=ams_noord_ground_map,
            tilesets=ams_noord_tilesets,
            height=550,
        )
    )
    ams_noord_arch_str_viewer
    return (ams_noord_arch_str_viewer,)


@app.cell
def _(ams_noord_arch_str, ams_noord_arch_str_viewer, mo, pl):
    _sel_elements_bdf = ams_noord_arch_str.filter(
        pl.col("id").is_in(
            [_obj["applicationId"] for _obj in ams_noord_arch_str_viewer.value["selected"]]
        )
    )
    mo.vstack(
        [
            mo.md(f"**Selected elements**: {len(_sel_elements_bdf)}"),
            _sel_elements_bdf,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## GeoParquet

    `write_parquet` writes a BimDataFrame as GeoParquet: the geometry columns go to disk as WKB,
    and the `geo` metadata names their CRS, here the Amsterdam Noord georeferenced BIM CRS.
    `read_parquet` gives the BimDataFrame back, with the CRS in the dtypes again, and geopandas
    and DuckDB read the same file. bedrock-experiments pushes these files to the bimpolars
    bucket; here they go to a temporary folder.
    """)
    return


@app.cell
def _(Path, ams_noord_arch_str, ams_noord_models, pl, tempfile):
    # Every model and arch+str as <model_name>-bdf.parquet
    geoparquet_folder = Path(tempfile.mkdtemp(prefix="rvt-advanced-sample-"))
    for _name, _bimdf in (
        ams_noord_models | {"rvt-advanced-sample-combined-arch-str": ams_noord_arch_str}
    ).items():
        _bimdf.write_parquet(geoparquet_folder / f"{_name}-bdf.parquet", compression="zstd")
    pl.DataFrame(
        [
            {"file": _path.name, "mb": round(_path.stat().st_size / 1e6, 1)}
            for _path in sorted(geoparquet_folder.glob("*.parquet"))
        ]
    )
    return (geoparquet_folder,)


@app.cell
def _(ams_noord_arch_str, bim, geo, geoparquet_folder, gpd, pl):
    # Arch+str back from its GeoParquet, as a BimDataFrame and in geopandas. geopolars measures the
    # footprints in the plane of the BIM CRS (its default measures on the ellipsoid).
    _path = geoparquet_folder / "rvt-advanced-sample-combined-arch-str-bdf.parquet"
    _back = bim.read_parquet(_path)
    _footprints = gpd.read_parquet(_path, columns=["id", "class", "footprint"])
    _to_m = _back.crs.axis_info[0].unit_conversion_factor
    {
        "read_parquet equals what was written": _back.equals(ams_noord_arch_str),
        "geopandas CRS": _footprints.crs.name,
        "footprint area per class [m2]": _back.group_by("class")
        .agg(area_m2=geo.area("footprint", distance_method="planar").sum() * _to_m**2)
        .sort("area_m2", descending=True)
        .head(5)
        .to_dicts(),
        "rows with a footprint": int(_back.select(pl.col("footprint").is_not_null().sum()).item()),
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Implementation
    """)
    return


@app.cell
def _(bim, geo, geometries, pl):
    def version_bimdataframe(objects, bundle):
        """A Speckle version as a BimDataFrame with footprints and LightBIM features.

        Args:
            objects: The version's v3 objects, root first, from bim.version_objects.
            bundle: The folder of the version's Speckle bundle, from bim.data.fetch_bundle.

        Returns:
            The BimDataFrame of bim.simple_features(..., lightbim=True), in the model's own
            engineering CRS.
        """
        bimdf = bim.read_speckle(objects, bundle)
        # Speckle's IFC converter leaves category empty, so take the class from the IFC entity
        ifc_type = pl.col("properties").struct.field("object").struct.field("ifcType")
        if (
            "ifcType"
            in bimdf.frame.lazy()
            .select(pl.col("properties").struct.field("object").struct.unnest())
            .collect_schema()
        ):
            bimdf = bimdf.with_columns(
                pl.coalesce(ifc_type, pl.col("class").cast(pl.String))
                .cast(pl.Categorical)
                .alias("class")
            )
        return bim.simple_features(bimdf, lightbim=True)

    def ground_slab(bdf) -> dict:
        """A model's ground floor slab: the largest slab on the lowest level, as LightBIM classifies them.

        Args:
            bdf: A BimDataFrame from version_bimdataframe.

        Returns:
            The slab's row, with its footprint as a shapely geometry, its level's name as level
            and its footprint's area as area_m2.
        """
        to_m = bdf.crs.axis_info[0].unit_conversion_factor
        levels = bdf.frame.filter(pl.col("elevation").is_not_null()).select(
            pl.col("id").alias("footprint_ref"), pl.col("name").alias("level")
        )
        slabs = (
            bdf.frame.filter(pl.col("lightbim_kind").struct.field("role") == "slab")
            .join(levels, on="footprint_ref", how="left")
            .with_columns(
                bottom=pl.col("bbox").ext.storage().struct.field("zmin"),
                # In the plane of the model's engineering CRS, which geopolars' default refuses
                area_m2=geo.area("footprint", distance_method="planar") * to_m**2,
            )
        )
        lowest = slabs.sort("bottom").row(0, named=True)["footprint_ref"]
        slab = (
            slabs.filter(pl.col("footprint_ref") == lowest).sort("area_m2", descending=True).head(1)
        )
        return slab.drop("footprint").row(0, named=True) | {
            "footprint": geometries(slab["footprint"])[0]
        }

    return ground_slab, version_bimdataframe


@app.cell
def _(
    CRS,
    Transformer,
    get_scale_factor_from_string,
    ground_slab,
    model_placement,
    shapely,
):
    def ground_slab_footprint(model_name: str, bundle, bdf) -> dict:
        """The footprint of a version's ground floor slab, placed at its geolocation.

        The ground floor slab comes from ground_slab, with its footprint in model coordinates. A
        Revit bundle's sharedCoordinates transform then puts the survey point at 0,0 with the axes to true
        north; an IFC bundle has none, and its geolocation (from IfcSite) refers to the model's
        origin. A transverse Mercator projection centered on the geolocation finally gives
        longitude and latitude.

        Args:
            model_name: The version's model name.
            bundle: The folder of the version's Speckle bundle.
            bdf: The version's BimDataFrame, from version_bimdataframe.

        Returns:
            model_name, slab, level, area_m2, the geolocation's latitude and longitude, and the
            footprint as a shapely Polygon or MultiPolygon in longitude and latitude.
        """
        to_m = bdf.crs.axis_info[0].unit_conversion_factor
        slab = ground_slab(bdf)

        placement = model_placement(bundle)
        identity = "1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1"
        m = [
            float(value)
            for value in placement.get(
                "modelPlacement.options.sharedCoordinates.transform", identity
            ).split(",")
        ]
        shared_to_m = get_scale_factor_from_string(placement.get("modelPlacement.units", "m"), "m")
        # Model units to shared metres: the row-major 4x4's plan part, its translation in its own units
        outline = shapely.affinity.affine_transform(
            shapely.force_2d(slab["footprint"]),
            [
                m[0] * to_m,
                m[1] * to_m,
                m[4] * to_m,
                m[5] * to_m,
                m[3] * shared_to_m,
                m[7] * shared_to_m,
            ],
        )

        latitude = placement["geolocation.anchor.latitude"]
        longitude = placement["geolocation.anchor.longitude"]
        to_lonlat = Transformer.from_crs(
            CRS.from_proj4(
                f"+proj=tmerc +lat_0={latitude} +lon_0={longitude} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"
            ),
            "EPSG:4326",
            always_xy=True,
        )
        return {
            "model_name": model_name,
            "slab": slab["name"],
            "level": slab["level"],
            "area_m2": round(slab["area_m2"]),
            "latitude": latitude,
            "longitude": longitude,
            "geometry": shapely.transform(outline, to_lonlat.transform, interleaved=False),
        }

    return (ground_slab_footprint,)


@app.cell
def _(pl):
    def model_placement(bundle) -> dict:
        """The model-level placement values of a Speckle bundle, such as its reference points.

        Args:
            bundle: The folder of a version's Speckle bundle.

        Returns:
            Each path of the bundle's model table, such as geolocation.anchor.latitude, with its
            value: the text, or the number when there is no text.
        """
        (model_table,) = bundle.glob("*.eav.model.parquet")
        return {
            path: text if text is not None else number
            for path, text, number in pl.read_parquet(model_table)
            .select("path", "value_string", "value_double")
            .iter_rows()
        }

    def survey_point(bundle) -> tuple[float, float, float]:
        """A Revit version's survey point in internal coordinates, in the bundle's placement unit.

        Args:
            bundle: The folder of a version's Speckle bundle.

        Returns:
            x, y and z of the survey point, 0 where the bundle has none.
        """
        placement = model_placement(bundle)
        return tuple(
            float(placement.get(f"referencePoints.surveyPoint.position.{axis}", 0.0))
            for axis in "xyz"
        )

    return model_placement, survey_point


if __name__ == "__main__":
    app.run()
