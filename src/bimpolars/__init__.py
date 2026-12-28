"""Building Information Models in polars DataFrames with geometry columns.

A ``BimDataFrame`` holds one BIM model: a geopolars DataFrame with one row per element, whose
geometry columns carry the BIM CRS in their dtypes, as PROJJSON text, read as a
``pyproj.CRS``. Polars and geopolars work on it directly, and ``concat`` stacks models in one
CRS.
``read_ifc`` fills it from
an IFC file and ``read_speckle`` from the v3 objects of a Speckle version
(``version_objects``), ``simple_features`` adds the plan footprint of every element,
``element_meshes_glb`` writes the meshes as glTF, and ``read_parquet`` reads a model
back from the (Geo)Parquet that ``BimDataFrame.write_parquet`` wrote.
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
from bimpolars.features import FEATURE_COLUMNS, FOOTPRINT_DTYPE, plan_outline, simple_features
from bimpolars.frame import (
    BBOX_DTYPE,
    MATERIAL_DTYPE,
    MESH_DTYPE,
    NATIVE_GEOM_DTYPE,
    PRIMITIVE_DTYPE,
    SWEEP_DTYPE,
    BimDataFrame,
    Mesh,
    concat,
    read_parquet,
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
from bimpolars.lightbim import LIGHTBIM_COLUMNS
from bimpolars.properties import properties_series
from bimpolars.speckle import read_speckle, version_objects

if TYPE_CHECKING:
    from bimpolars.ifc import read_ifc

__version__ = version("bimpolars")
"""The installed version: pyproject.toml holds it, ``uv run task release`` bumps it."""

__all__ = [
    "BBOX_DTYPE",
    "FEATURE_COLUMNS",
    "FOOTPRINT_DTYPE",
    "LIGHTBIM_COLUMNS",
    "MATERIAL_DTYPE",
    "MESH_DTYPE",
    "NATIVE_GEOM_DTYPE",
    "PRIMITIVE_DTYPE",
    "SWEEP_DTYPE",
    "BimDataFrame",
    "CRSLike",
    "LinearUnit",
    "Mesh",
    "affine_transformation",
    "concat",
    "data",
    "element_meshes_glb",
    "engineering_crs",
    "georeferenced_bim_crs",
    "linearized_site_to_ecef",
    "plan_outline",
    "properties_series",
    "read_ifc",
    "read_parquet",
    "read_speckle",
    "set_crs",
    "simple_features",
    "to_crs",
    "triangles_glb",
    "version_objects",
    "with_geog",
]


def __getattr__(name: str) -> Any:
    """Imports ``bimpolars.ifc``, and so ifcopenshell, when ``read_ifc`` is first used."""
    if name == "read_ifc":
        from bimpolars.ifc import read_ifc

        return read_ifc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
