from pathlib import Path

import pytest

from simplex_nav.backend import SimBackend
from simplex_nav.sim import WarehouseSim, WorldSpec

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def small_spec() -> WorldSpec:
    return WorldSpec.from_yaml(ROOT / "configs/worlds/warehouse_small.yaml")


@pytest.fixture(scope="session")
def cross_spec() -> WorldSpec:
    return WorldSpec.from_yaml(ROOT / "configs/worlds/warehouse_cross.yaml")


@pytest.fixture
def sim(small_spec) -> WarehouseSim:
    return WarehouseSim(small_spec, seed=0)


@pytest.fixture
def backend(sim) -> SimBackend:
    return SimBackend(sim)
