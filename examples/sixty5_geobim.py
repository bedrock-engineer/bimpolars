# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "anywidget==0.11.0",
#     "bimpolars[ifc]",
#     "folium==0.20.0",
#     "ifcopenshell==0.9.0.post1",
#     "kijkdoos>=0.1",
#     "mapbox-earcut==2.1.0",
#     "marimo",
#     "numpy",
#     "polars[geo]",
#     "pyarrow==26.0.0",
#     "pyproj>=3.7",
#     "shapely==2.2.0",
#     "traitlets==5.16.1",
# ]
#
# [tool.uv.sources]
# bimpolars = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import math

    import anywidget
    import folium
    import ifcopenshell as ifc
    import kijkdoos
    import mapbox_earcut as earcut
    import marimo as mo
    import numpy as np
    import polars as pl
    import pyproj
    import shapely
    import traitlets
    from shapely.geometry import mapping

    import bimpolars as bim
    from bimpolars.geometry import crs_label, geometries

    return (
        anywidget,
        bim,
        crs_label,
        earcut,
        folium,
        geometries,
        ifc,
        kijkdoos,
        mapping,
        math,
        mo,
        np,
        pl,
        pyproj,
        shapely,
        traitlets,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sixty5 GeoBIM

    The structural IFC model of Sixty5 (Blok S1, Strijp-S, Eindhoven) in a geospatial setting. This notebook

    1. defines the model's georeferenced BIM CRS: a compound of derived CRSs on RD New + NAP (EPSG:7415) that keeps the model's millimeters
    2. turns every building element into 3D simple features: its `footprint` and LightBIM reduction in the georeferenced BIM CRS, and the footprint again as `geog` in OGC:CRS84h. They are geopolars columns, each naming its CRS in its dtype
    3. shows the model in [kijkdoos](https://github.com/bedrock-engineer/kijkdoos) on PDOK's map among the 3D BAG buildings, with the selected elements on a map and in tables
    4. places the model on the globe in CesiumJS

    It is the test dataset for the research question *how do we define an Engineering CRS in a geospatial database (PostGIS, DuckDB spatial, GeoPackage)?* The functions and widgets are under Implementation at the bottom.

    Run it from a checkout of bimpolars with `uvx marimo edit --sandbox examples/sixty5_geobim.py`: the header installs bimpolars from the checkout. The NSGI grids make PROJ follow RDNAPTRANS™2018 (see *`geom` → RD New + NAP → `geog`*), and kijkdoos loads its surroundings from PDOK and Mapterhorn.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Inputs

    - **The IFC**: IFC2X3 in millimeters. It is **not georeferenced**: there is no IfcMapConversion, and `RefLatitude`/`RefLongitude` (42°23′ N, 71°14′ W) is a Revit template default near Boston.
    """)
    return


@app.cell
def _(bim):
    # The bimpolars test data: fetch downloads the IFC from the bimpolars bucket on first use,
    # or finds it in BIMPOLARS_DATA_DIR
    ifc_path = bim.data.fetch("sixty5_O-S1-CON-structural-engineering.ifc")
    return (ifc_path,)


@app.cell
def _(ifc, ifc_path):
    model = ifc.open(ifc_path)
    _site = model.by_type("IfcSite")[0]
    {
        "schema": model.schema,
        "IfcSite.RefLatitude": _site.RefLatitude,
        "IfcSite.RefLongitude": _site.RefLongitude,
        "IfcPile count": len(model.by_type("IfcPile")),
    }
    return (model,)


@app.cell
def _(bim, model):
    # Every product of the IFC as one row: its mesh tessellated by ifcopenshell in the model's
    # millimeters, its name and property sets in properties, what it is part of in parent_id
    bimdf = bim.read_ifc(model)
    bimdf
    return (bimdf,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The georeferenced BIM CRS

    The georeferencing comes from the IFC-GeoReferencer export of the *architectural* model of the same project (`O-S1-BWK-BIM architectural - BIM bouwkundig.ifcgref.json` in the ifc-georeferencer-workshop repo). This assumes that the structural model shares the architectural model's project origin.

    The georeferenced BIM CRS is a compound of two derived CRSs:

    - horizontal: a `DerivedProjectedCRS` on RD New (EPSG:28992) with an *Affine parametric transformation* (EPSG:9624)
    - vertical: a `DerivedVerticalCRS` on NAP height (EPSG:5709) with a *Vertical Offset* (EPSG:9616)

    The axes stay in millimetres. PROJ applies a deriving conversion from the base CRS to the derived CRS, and EPSG:9624 maps base CRS values (RD, metres) straight onto derived CRS values (site, millimetres). So the factor 1000 lives in the affine coefficients, and A0 and B0 are in millimetres.

    The export has `orthogonalHeight = 0`, which would put site z = 0 at NAP 0 m, about 19 m below the ground at Sixty5. The georeferencer didn't know the height, so site z = 0 is set to the AHN4 ground level at the nulpunt instead: NAP +18.625 m.
    """)
    return


@app.cell
def _():
    # IFC-GeoReferencer export of the architectural model, EPSG:7415
    EASTINGS = 160071.5
    NORTHINGS = 384156.5
    # Not from the export (it has 0): AHN4 DTM 0.5 m at the nulpunt (EASTINGS, NORTHINGS),
    # from PDOK's WMS layer dtm_05m
    ORTHOGONAL_HEIGHT = 18.625
    X_AXIS_ABSCISSA = 0.6379617540893054
    X_AXIS_ORDINATE = -0.7700680491484481
    return (
        EASTINGS,
        NORTHINGS,
        ORTHOGONAL_HEIGHT,
        X_AXIS_ABSCISSA,
        X_AXIS_ORDINATE,
    )


@app.cell
def _(
    EASTINGS,
    NORTHINGS,
    ORTHOGONAL_HEIGHT,
    X_AXIS_ABSCISSA,
    X_AXIS_ORDINATE,
    bimdf,
    bim,
    math,
    pyproj,
):
    # RD New + NAP to ETRS89 follows RDNAPTRANS2018 only with the NSGI grids, which PROJ fetches. On here,
    # in the cell every geo cell depends on, so no transformation runs before it with NAP as ellipsoidal height
    pyproj.network.set_network_enabled(True)
    # The rotation from grid north, as IfcMapConversion gives it: the direction of the site x-axis
    # in the grid
    ROTATION = math.degrees(math.atan2(X_AXIS_ORDINATE, X_AXIS_ABSCISSA))
    bim_crs = bim.georeferenced_bim_crs(
        "EPSG:7415", EASTINGS, NORTHINGS, ORTHOGONAL_HEIGHT, ROTATION, unit=bimdf, name="Sixty5"
    )
    {
        "model unit": bim.bim_crs(bimdf).axis_info[0].unit_name,
        "rotation from grid north [deg]": ROTATION,
        "CRS type": bim_crs.type_name,
    }
    return (bim_crs,)


@app.cell
def _(mo, bim_crs):
    mo.accordion(
        {
            "WKT2": mo.md(f"```\n{bim_crs.to_wkt(pretty=True)}\n```"),
            "PROJJSON": mo.md(f"```json\n{bim_crs.to_json(pretty=True)}\n```"),
        }
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## `geom` → RD New + NAP → `geog`

    RD New + NAP → ETRS89 should follow RDNAPTRANS™2018. PROJ does that only when the NSGI grids `nl_nsgi_rdtrans2018.tif` and `nl_nsgi_nlgeo2018.tif` are available, locally or through the PROJ network. Without them it silently falls back to a Helmert transformation that is good to about a metre. The cell below enables the PROJ network and reports which operation it picked.
    """)
    return


@app.cell
def _(bim, math, mo, pyproj, bim_crs):
    _to_etrs89 = pyproj.Transformer.from_crs(bim_crs, 4937, always_xy=True, allow_ballpark=False)
    assert math.isfinite(_to_etrs89.transform(0, 0, 0)[0]), (
        "RDNAPTRANS grids unavailable: install them or allow PROJ network access"
    )
    # One 4x4 from site meters to ECEF meters (WGS 84 geocentric, which EPSG takes as equal to
    # ETRS89) for Cesium, linearized at the nulpunt (site 0, 0, 0)
    site_to_ecef = bim.linearized_site_to_ecef(bim_crs)
    mo.vstack([mo.md(f"`to_etrs89`: {_to_etrs89.description}"), site_to_ecef])
    return (site_to_ecef,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Meshes to footprints, lines and planes

    bimpolars gives every element two simpler shapes next to its mesh:

    - `with_footprint` adds `footprint`: the outline of its mesh in plan, at the bottom of the element
    - `with_lightbim` adds `lightbim`: the structural-analysis reduction of [LightBIM](https://github.com/bedrock-engineer/bimpolars): the axis of a column, beam or pile as a `LINESTRING Z`, the midplane of a slab or wall and the bearing plane of a footing as a `POLYGON Z`

    `lightbim_kind` says what each member is, and `lightbim_qa` how its reduction was found: from the extrusion in the IFC (`native_geom`, with cuts ignored) or from the mesh, and how far the mesh lies from it. `with_geog` adds `geog`, the footprint in OGC:CRS84h.

    The geometry columns are geopolars columns: `bbox` a `BoxXYZ`, `footprint` and `geog` a `MultiPolygonXYZ`, and `lightbim` a `Wkb`, since it holds lines and polygons. Each dtype names its CRS, one per column, so the CRS stays with the rows through every polars operation, and `bim.write_parquet` writes GeoParquet with it.
    """)
    return


@app.cell(hide_code=True)
def _(ifc, mo, model, pl):
    # Which shape representations does the IFC carry per element class? Body is the 3D
    # volume; Axis (centreline), FootPrint (2D outline), Box and Surface are the simple
    # geometries an exporter may add. Mapped items (type geometry) are resolved one level.
    def _item_types(representation: ifc.entity_instance) -> str:
        types = set()
        for item in representation.Items:
            if item.is_a("IfcMappedItem"):
                types |= {
                    f"mapped {mapped.is_a()}"
                    for mapped in item.MappingSource.MappedRepresentation.Items
                }
            else:
                types.add(item.is_a())
        return ", ".join(sorted(types))

    ifc_representations = (
        pl.DataFrame(
            [
                {
                    "ifc_class": _product.is_a(),
                    "identifier": _representation.RepresentationIdentifier,
                    "representation_type": _representation.RepresentationType,
                    "items": _item_types(_representation),
                }
                for _product in model.by_type("IfcProduct")
                if _product.Representation
                for _representation in _product.Representation.Representations
            ]
        )
        .group_by(pl.all())
        .len("elements")
        .sort("ifc_class", "identifier", "elements", descending=[False, False, True])
    )
    mo.vstack(
        [
            mo.md(
                f"Structural analysis model: **{len(model.by_type('IfcStructuralAnalysisModel'))}** "
                f"`IfcStructuralAnalysisModel`, {len(model.by_type('IfcStructuralCurveMember'))} "
                f"curve members, {len(model.by_type('IfcStructuralSurfaceMember'))} surface members. "
                f"Exported by `{model.by_type('IfcApplication')[0].ApplicationFullName}`."
            ),
            ifc_representations,
        ]
    )
    return


@app.cell(hide_code=True)
def _(bimdf, bim, pl, bim_crs):
    sixty5 = bim.with_lightbim(bim.with_geog(bim.with_footprint(bim.set_crs(bimdf, bim_crs))))
    sixty5.filter(pl.col("lightbim").is_not_null()).group_by(
        "class",
        member=pl.col("lightbim_kind").struct.field("member"),
        source=pl.col("lightbim_qa").struct.field("source"),
    ).len("elements").sort("class", "source")
    return (sixty5,)


@app.cell
def _(crs_label, pl, pyproj, sixty5):
    # Each geometry column's geopolars type and the CRS its dtype names
    pl.DataFrame(
        [
            {
                "column": _column,
                "geopolars type": type(_dtype).__name__,
                "crs": pyproj.CRS(crs_label(_dtype)).name,
            }
            for _column, _dtype in sixty5.schema.items()
            if _column in ("bbox", "footprint", "lightbim", "geog")
        ]
    )
    return


@app.cell
def _(MAP_COLORS, bim, folium, geometries, outline_layer, pl, sixty5):
    # Every element's footprint as bimpolars' geog: in longitude, latitude and ellipsoidal height
    # (OGC:CRS84h), what web maps and GeoJSON take
    features_plan = sixty5.filter(
        pl.col("geog").is_not_null(), pl.col("class") != "IfcOpeningElement"
    ).select("id", "class", bim.prop("name", "text"), "geog")
    _elements = outline_layer(
        geometries(features_plan["geog"]),
        features_plan.drop("geog").to_dicts(),
        name="All elements",
        color=MAP_COLORS[0],
        fill_opacity=0,
    )
    _map = folium.Map()
    _elements.add_to(_map)
    _map.fit_bounds(_elements.get_bounds())
    _map
    return (features_plan,)


@app.cell(hide_code=True)
def _(pl, sixty5):
    # Per element: its class, properties, parent, LightBIM kind and bbox, without the
    # other geometry
    element_data = sixty5.filter(
        pl.col("mesh").is_not_null() & (pl.col("class") != "IfcOpeningElement")
    ).drop("mesh", "native_geom", "footprint", "lightbim", "geog")
    element_data
    return (element_data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The model on the map

    [kijkdoos](https://github.com/bedrock-engineer/kijkdoos) shows the model on PDOK's map and Mapterhorn's terrain, among the buildings of the 3D BAG. It takes the model as it is: the CRS in the dtype of `mesh` says where it stands. Sixty5 itself is in the 3D BAG too, and kijkdoos leaves it out to make room for the model.

    The switch shows either the IFC's own geometry, colored by its materials, or the LightBIM features, colored by IFC class. kijkdoos draws meshes only, so `lightbim_meshes` turns the LightBIM lines into thin bars and the polygons into triangles.

    Click an element to select it; shift-click adds to the selection. The map and the table below follow the selection. **Below** looks at the piles from under the ground.
    """)
    return


@app.cell
def _(lightbim_meshes, sixty5):
    # The two geometries the viewer can show, each with the column to color it by
    viewer_models = {
        "IFC geometry": (sixty5, None),
        "LightBIM": (lightbim_meshes(sixty5), "class"),
    }
    return (viewer_models,)


@app.cell
def _(mo, viewer_models):
    geometry_choice = mo.ui.radio(list(viewer_models), value="IFC geometry", inline=True)
    geometry_choice
    return (geometry_choice,)


@app.cell(hide_code=True)
def _(geometry_choice, kijkdoos, mo, viewer_models):
    _model, _color_by = viewer_models[geometry_choice.value]
    viewer = mo.ui.anywidget(kijkdoos.Viewer(_model, color_by=_color_by))
    viewer
    return (viewer,)


@app.cell(hide_code=True)
def _(
    MAP_COLORS,
    features_plan,
    folium,
    geometries,
    outline_layer,
    pl,
    shapely,
    viewer,
):
    # All elements in plan in gray, the selected ones on top in a color per class and in view
    _elements = outline_layer(
        geometries(features_plan["geog"]),
        features_plan.select("class", "name").to_dicts(),
        name="All elements",
        color="#9a9a9a",
        fill_opacity=0,
    )
    _map = folium.Map()
    _elements.add_to(_map)
    selected_ids = viewer.selection["id"].to_list()
    _selected = features_plan.filter(pl.col("id").is_in(selected_ids))
    for _i, _of_class in enumerate(_selected.partition_by("class", maintain_order=True)):
        outline_layer(
            geometries(_of_class["geog"]),
            _of_class.select("class", "name", "id").to_dicts(),
            name=_of_class["class"][0],
            color=MAP_COLORS[_i % len(MAP_COLORS)],
        ).add_to(_map)
    if len(_selected):
        _west, _south, _east, _north = shapely.total_bounds(geometries(_selected["geog"]))
        _map.fit_bounds([[_south, _west], [_north, _east]], max_zoom=21)
    else:
        _map.fit_bounds(_elements.get_bounds())
    folium.LayerControl(collapsed=False).add_to(_map)
    _map
    return (selected_ids,)


@app.cell(hide_code=True)
def _(mo, pl, selected_ids, sixty5):
    # viewer.selection has the same rows, but for LightBIM with the bars and triangles as mesh
    selected_elements = sixty5.filter(pl.col("id").is_in(selected_ids))
    mo.vstack(
        [mo.md(f"**Selected elements**: {len(selected_elements)}"), selected_elements],
    )
    return


@app.cell(hide_code=True)
def _(element_data, mo):
    mo.vstack([mo.md(f"**All elements**: {element_data.height}"), element_data])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## CesiumJS GeoBIM Viewer

    CesiumJS works in ECEF (EPSG:4978). The meshes stay in local site metres, as ifcopenshell
    tessellates them, and a single 4x4 model matrix places them on the globe. That matrix is
    the exact chain (georeferenced BIM CRS, RD New + NAP, RDNAPTRANS to ETRS89, ECEF) linearised at
    the `nulpunt`, the site origin (0, 0, 0). Over this model the linearisation is off by at
    most about 0.7 mm. Keeping the vertices small and the offset in the matrix also keeps
    them precise as glTF float32.

    The terrain comes from [Re:Earth Terrain](https://terrain.reearth.land): Mapterhorn's
    DEM plus the EGM2008 geoid, so its heights are ellipsoidal like the model's. The surface
    is slightly transparent and the camera can go underground, to see the piles.

    Site z = 0 sits at the AHN4 ground level at the nulpunt (NAP +18.625 m), so the model
    stands on the terrain. Re:Earth's ground there is NAP +18.67 m: Mapterhorn's DEM and its
    EGM2008 geoid against AHN4 and RDNAPTRANS' NLGEO2018.
    """)
    return


@app.cell
def _(bim, mo, sixty5):
    cesium_glb = bim.element_meshes_glb(sixty5)
    mo.md(f"`cesium_glb`: {len(cesium_glb) / 1e6:.1f} MB of binary glTF")
    return (cesium_glb,)


@app.cell
def _(CesiumModelViewer, cesium_glb, mo, site_to_ecef):
    cesium_viewer = mo.ui.anywidget(
        CesiumModelViewer(
            glb=cesium_glb,
            model_matrix=site_to_ecef.flatten(order="F").tolist(),  # Cesium is column-major
            height=550,
        )
    )
    cesium_viewer
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Implementation

    The functions and widgets the cells above use, roughly in the order they appear.
    """)
    return


@app.cell
def _(folium, mapping, shapely):
    def outline_layer(
        outlines, properties: list[dict], name: str, color: str, fill_opacity: float = 0.4
    ) -> folium.GeoJson:
        """Polygons in longitude and latitude as a layer of a folium map.

        Args:
            outlines: Shapely polygons; a height is left out.
            properties: One dict per polygon, shown when you point at it.
            name: The layer's name in the layer control, behind a square of its color.
            color: The color of the outlines and their fill.
            fill_opacity: 0 for outlines only.

        Returns:
            The layer, to add to a folium.Map.
        """
        return folium.GeoJson(
            {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "properties": row, "geometry": mapping(outline)}
                    for outline, row in zip(shapely.force_2d(outlines), properties, strict=True)
                ],
            },
            name=f'<span style="color: {color}">&#9632;</span> {name}',
            style_function=lambda _: {
                "color": color,
                "weight": 2 if fill_opacity else 1,
                "fillOpacity": fill_opacity,
            },
            tooltip=folium.GeoJsonTooltip(list(properties[0])),
        )

    # Okabe and Ito's colors, which stay apart for color-blind readers
    MAP_COLORS = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#000000"]
    return MAP_COLORS, outline_layer


@app.cell
def _(bim, earcut, geometries, np, pl, shapely):
    # The LightBIM features as meshes, for the viewer. These meshes exist only here, not in the table.
    def _triangles(polygon: shapely.Polygon) -> tuple[np.ndarray, np.ndarray]:
        """A POLYGON Z as vertices and triangles, on the polygon's own vertices and in its own
        plane (walls are vertical)."""
        rings = [np.array(ring.coords)[:-1, :3] for ring in (polygon.exterior, *polygon.interiors)]
        vertices = np.concatenate(rings)
        origin = rings[0].mean(axis=0)
        # Newell's method: the normal of a planar polygon, whatever its orientation
        normal = np.cross(rings[0], np.roll(rings[0], -1, axis=0)).sum(axis=0)
        normal /= np.linalg.norm(normal)
        u = rings[0][np.argmax(np.linalg.norm(rings[0] - origin, axis=1))] - origin
        u -= (u @ normal) * normal
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        triangles = earcut.triangulate_float64(
            (vertices - origin) @ np.c_[u, v],
            np.cumsum([len(ring) for ring in rings]).astype(np.uint32),
        )
        return vertices, triangles.reshape(-1, 3)

    def _bar(line: shapely.LineString, width: float) -> tuple[np.ndarray, np.ndarray]:
        """A straight LINESTRING Z as the vertices and triangles of a square bar around it."""
        start, end = np.array(line.coords)[[0, -1]]
        axis = (end - start) / np.linalg.norm(end - start)
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u *= width / 2 / np.linalg.norm(u)
        v = np.cross(axis, u)
        square = [u + v, v - u, -u - v, u - v]
        vertices = np.array([point + corner for point in (start, end) for corner in square])
        sides = [
            triangle
            for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))
            for triangle in ((i, j, j + 4), (i, j + 4, i + 4))
        ]
        return vertices, np.array([*sides, (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)])

    def lightbim_meshes(bimdf: pl.DataFrame, bar_width: float = 0.15) -> pl.DataFrame:
        """A model with its LightBIM features as meshes: lines as bars, polygons as triangles.

        Args:
            bimdf: A DataFrame with the lightbim column of bim.with_lightbim.
            bar_width: The width of a bar in meters.

        Returns:
            The rows with a LightBIM feature, with that feature as their mesh.
        """
        members = bimdf.filter(pl.col("lightbim").is_not_null())
        crs = bim.bim_crs(members)
        to_m = crs.axis_info[0].unit_conversion_factor
        meshes = []
        for geom in geometries(members["lightbim"]):
            parts = [
                _bar(part, bar_width / to_m) if part.geom_type == "LineString" else _triangles(part)
                for part in shapely.get_parts(geom)
            ]
            offsets = np.cumsum([0, *(len(vertices) for vertices, _ in parts)])
            vertices = np.concatenate([vertices for vertices, _ in parts])
            triangles = np.concatenate(
                [faces + offset for (_, faces), offset in zip(parts, offsets, strict=False)]
            )
            # As in glTF: meters from the element's own origin, with y up. The matrix, column by
            # column, turns them to z up and puts them in the BIM CRS.
            x, y, z = origin = vertices.mean(axis=0)
            local = (vertices - origin)[:, [0, 2, 1]] * [to_m, to_m, -to_m]
            k = 1 / to_m
            meshes.append(
                {
                    "matrix": [k, 0, 0, 0, 0, 0, k, 0, 0, -k, 0, 0, x, y, z, 1],
                    "primitives": [
                        {
                            "positions": local.tolist(),
                            "normals": None,
                            "indices": triangles.ravel().tolist(),
                            "material": {
                                "name": "LightBIM",
                                "base_color": [0.5, 0.5, 0.5, 1],
                                "metallic": 0,
                                "roughness": 1,
                                "double_sided": True,
                            },
                        }
                    ],
                }
            )
        return bim.set_crs(members.with_columns(mesh=pl.Series(meshes, dtype=bim.MESH_DTYPE)), crs)

    return (lightbim_meshes,)


@app.cell
def _(anywidget, np, traitlets):
    CESIUM_VIEWER_ESM = """
    const CESIUM = "https://cdn.jsdelivr.net/npm/cesium@1.146.0/Build/Cesium/";

    async function render({ model, el }) {
      // Cesium loads its web workers and assets relative to CESIUM_BASE_URL
      window.CESIUM_BASE_URL = CESIUM;
      const Cesium = await import(`${CESIUM}index.js`);
      const css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = `${CESIUM}Widgets/widgets.css`;
      el.appendChild(css);
      const container = document.createElement("div");
      container.style.cssText = `width: 100%; height: ${model.get("height")}px;`;
      el.appendChild(container);

      // OpenStreetMap on a quantized-mesh terrain with ellipsoidal heights: nothing that
      // needs a Cesium ion token
      Cesium.Ion.defaultAccessToken = null;
      const terrainUrl = model.get("terrain_url");
      const viewer = new Cesium.Viewer(container, {
        baseLayer: new Cesium.ImageryLayer(
          new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" })
        ),
        terrain: terrainUrl
          ? new Cesium.Terrain(
              Cesium.CesiumTerrainProvider.fromUrl(terrainUrl, { requestVertexNormals: true })
            )
          : undefined,
        baseLayerPicker: false,
        geocoder: false,
        homeButton: false,
        sceneModePicker: false,
        navigationHelpButton: false,
        fullscreenButton: false,
        animation: false,
        timeline: false,
        infoBox: false,
        selectionIndicator: false,
      });

      // See-through surface and a camera that can go underground
      // https://cesium.com/blog/2020/06/16/visualizing-underground/
      const { globe } = viewer.scene;
      globe.depthTestAgainstTerrain = true;
      globe.translucency.enabled = true;
      globe.translucency.frontFaceAlpha = model.get("globe_alpha");
      globe.translucency.backFaceAlpha = 1.0; // don't look through to the far side of the Earth
      globe.undergroundColor = Cesium.Color.fromCssColorString("#e8e4e0");
      viewer.scene.screenSpaceCameraController.enableCollisionDetection = false;

      // Light along the view direction, so the model is lit whatever the time of day
      viewer.scene.light = new Cesium.DirectionalLight({ direction: viewer.scene.camera.directionWC });
      viewer.scene.preRender.addEventListener((scene) => {
        scene.light.direction = Cesium.Cartesian3.clone(scene.camera.directionWC, scene.light.direction);
      });

      let current;
      async function load() {
        if (current) viewer.scene.primitives.remove(current);
        current = undefined;
        const bytes = model.get("glb");
        if (!bytes || bytes.byteLength === 0) return;
        const url = URL.createObjectURL(new Blob([bytes], { type: "model/gltf-binary" }));
        current = await Cesium.Model.fromGltfAsync({
          url,
          modelMatrix: Cesium.Matrix4.fromArray(model.get("model_matrix")),
          forwardAxis: Cesium.Axis.X,
        });
        viewer.scene.primitives.add(current);
        current.readyEvent.addEventListener(() => {
          const sphere = current.boundingSphere;
          viewer.camera.flyToBoundingSphere(sphere, {
            duration: 0,
            offset: new Cesium.HeadingPitchRange(0, -0.35, sphere.radius * 3),
          });
        });
      }
      model.on("change:glb", load);
      model.on("change:model_matrix", load);
      await load();
      return () => viewer.destroy();
    }

    export default { render };
    """

    class CesiumModelViewer(anywidget.AnyWidget):
        """A CesiumJS globe with one glTF model, placed by a 4x4 model-to-ECEF matrix."""

        _esm = CESIUM_VIEWER_ESM
        glb = traitlets.Bytes(b"").tag(sync=True)
        model_matrix = traitlets.List(np.eye(4).flatten().tolist()).tag(sync=True)  # column-major
        height = traitlets.Int(600).tag(sync=True)
        # Quantized-mesh terrain with heights above the WGS84 ellipsoid; "" for none
        terrain_url = traitlets.Unicode("https://terrain.reearth.land/cesium-mesh/ellipsoid").tag(
            sync=True
        )
        globe_alpha = traitlets.Float(0.7).tag(sync=True)  # opacity of the terrain surface

    return (CesiumModelViewer,)


if __name__ == "__main__":
    app.run()
