import ifcopenshell
import polars as pl
import pytest

from bimpolars import data, read_ifc, simple_features


@pytest.fixture(scope="session")
def sixty5_structural_model() -> ifcopenshell.file:
    return ifcopenshell.open(str(data.fetch(data.SIXTY5_STRUCTURAL)))


@pytest.fixture(scope="session")
def sixty5_structural(sixty5_structural_model: ifcopenshell.file) -> pl.DataFrame:
    return read_ifc(sixty5_structural_model)


@pytest.fixture(scope="session")
def sixty5_structural_features(sixty5_structural: pl.DataFrame) -> pl.DataFrame:
    return simple_features(sixty5_structural)
