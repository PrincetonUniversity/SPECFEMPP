from pathlib import Path

import pytest

from okada.fault import load_fault
from okada.reference import StationTable

data_directory = Path(__file__).resolve().parent / "data"


@pytest.fixture
def package_directory(path_scripts_root):
    return path_scripts_root / "okada"


@pytest.fixture
def fault_path(package_directory):
    return package_directory / "fault.yaml"


@pytest.fixture
def fault(fault_path):
    return load_fault(fault_path)


@pytest.fixture
def stations(package_directory):
    return StationTable.load(package_directory / "reference" / "stations.txt")


@pytest.fixture
def general_fault():
    return load_fault(data_directory / "fault_strike30_dip60_rake30.yaml")


@pytest.fixture
def general_stations():
    return StationTable.load(data_directory / "stations_strike30_dip60_rake30.txt")
