"""Building Information Models in polars DataFrames with geometry columns.

A BIM DataFrame holds building elements: a polars DataFrame with one row per element and an
id, whose geometry columns carry one CRS, the BIM CRS, in their dtypes, as PROJJSON text.
``bim_crs`` reads it as a ``pyproj.CRS``. Polars and geopolars work on the frame directly, and
``concat`` stacks models in one CRS. ``read_ifc`` fills one from an IFC file and
``read_speckle`` from the v3 objects of a Speckle version (``version_objects``),
``with_footprint`` adds the plan footprint of every element and ``with_lightbim`` the element as
a line or a plane for structural analysis, ``element_meshes_glb`` writes
the meshes as glTF, and ``write_parquet`` and ``read_parquet`` keep a model in (Geo)Parquet.
``georeferenced_bim_crs``, ``set_crs``, ``to_crs`` and ``with_geog`` (from
``bimpolars.geobim``) georeference a model, and ``bimpolars.data`` fetches the test
models.

``read_ifc`` needs ifcopenshell, the extra ``bimpolars[ifc]``: ``bimpolars.ifc`` is imported
when ``read_ifc`` is first looked up, so the rest of the package works without it.
"""

from importlib.metadata import version
from typing import TYPE_CHECKING, Any

from bimpolars import data
from bimpolars.crs import CRSLike, LinearUnit, engineering_crs
from bimpolars.features import FOOTPRINT_DTYPE, plan_outline, with_footprint
from bimpolars.frame import (
    BBOX_DTYPE,
    MATERIAL_DTYPE,
    MESH_DTYPE,
    NATIVE_GEOM_DTYPE,
    NATIVE_SHAPE_DTYPE,
    PRIMITIVE_DTYPE,
    Mesh,
    bim_crs,
    concat,
    read_parquet,
    write_parquet,
)
from bimpolars.geobim import (
    affine_transformation,
    georeferenced_bim_crs,
    linearized_site_to_ecef,
    set_crs,
    to_crs,
    with_geog,
)
from bimpolars.gltf import element_meshes_glb, triangles_glb
from bimpolars.lightbim import LIGHTBIM_COLUMNS, with_lightbim
from bimpolars.properties import (
    PROPERTIES_DTYPE,
    prop,
    properties_series,
    unnest_properties,
)
from bimpolars.speckle import read_speckle, version_objects

if TYPE_CHECKING:
    from bimpolars.ifc import read_ifc

__version__ = version("bimpolars")
"""The installed version: pyproject.toml holds it, ``uv run task release`` bumps it."""

__all__ = [
    "BBOX_DTYPE",
    "FOOTPRINT_DTYPE",
    "LIGHTBIM_COLUMNS",
    "MATERIAL_DTYPE",
    "MESH_DTYPE",
    "NATIVE_GEOM_DTYPE",
    "NATIVE_SHAPE_DTYPE",
    "PRIMITIVE_DTYPE",
    "PROPERTIES_DTYPE",
    "CRSLike",
    "LinearUnit",
    "Mesh",
    "affine_transformation",
    "bim_crs",
    "concat",
    "data",
    "element_meshes_glb",
    "engineering_crs",
    "georeferenced_bim_crs",
    "linearized_site_to_ecef",
    "plan_outline",
    "prop",
    "properties_series",
    "read_ifc",
    "read_parquet",
    "read_speckle",
    "set_crs",
    "to_crs",
    "triangles_glb",
    "unnest_properties",
    "version_objects",
    "with_footprint",
    "with_geog",
    "with_lightbim",
    "write_parquet",
]


def __getattr__(name: str) -> Any:
    """Imports ``bimpolars.ifc``, and so ifcopenshell, when ``read_ifc`` is first used."""
    if name == "read_ifc":
        from bimpolars.ifc import read_ifc

        return read_ifc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
