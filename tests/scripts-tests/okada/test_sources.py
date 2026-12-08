import dataclasses

import numpy as np
import pytest
import yaml

from okada.cli import main
from okada.halfspace_point_source import verify_closed_forms
from okada.point_sources import fault_point_sources, scalar_moment
from okada.tensor_check import CLOSED_FORM_TOLERANCE, check_moment_tensor

TENSOR_NAMES = ("Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz")
TENSOR_INDICES = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def test_shipped_fault_sources(fault):
    sources = fault_point_sources(fault)
    assert len(sources) == 160

    mean_position = np.mean([source.position for source in sources], axis=0)
    np.testing.assert_allclose(mean_position, fault.centre, atol=1e-9)

    expected = (
        fault.shear_modulus
        * fault.patch_size**2
        * np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    for source in sources:
        np.testing.assert_allclose(
            source.moment_tensor,
            expected,
            rtol=1e-9,
            atol=1e-9 * np.abs(expected).max(),
        )

    assert scalar_moment(sources) == pytest.approx(
        fault.shear_modulus * fault.length * fault.width * fault.slip, rel=1e-9
    )


def test_patch_size_must_divide_fault(fault):
    with pytest.raises(ValueError):
        fault_point_sources(dataclasses.replace(fault, patch_size=300.0))


def test_shipped_sources_match_okada_stations(fault, stations):
    sources = fault_point_sources(fault)
    result = check_moment_tensor(fault, sources, stations)
    assert result.passed

    defects = verify_closed_forms(fault.shear_modulus, fault.poisson_ratio)
    assert max(defects.values()) < CLOSED_FORM_TOLERANCE


def test_mirrored_dip_fails_check(fault, stations):
    mirrored = dataclasses.replace(fault, strike=fault.strike + 180.0)
    sources = fault_point_sources(mirrored)
    assert not check_moment_tensor(fault, sources, stations).passed


def test_general_sources_match_okada_stations(general_fault, general_stations):
    sources = fault_point_sources(general_fault)
    result = check_moment_tensor(general_fault, sources, general_stations)
    assert result.passed


@pytest.mark.parametrize(
    "changes", [{"rake": 150.0}, {"strike": -30.0}], ids=["flipped_slip", "mirrored"]
)
def test_general_wrong_sources_fail_check(general_fault, general_stations, changes):
    wrong = dataclasses.replace(general_fault, **changes)
    sources = fault_point_sources(wrong)
    assert not check_moment_tensor(general_fault, sources, general_stations).passed


def test_negated_tensors_fail_check(fault, stations):
    negated = [
        dataclasses.replace(source, moment_tensor=-source.moment_tensor)
        for source in fault_point_sources(fault)
    ]
    assert not check_moment_tensor(fault, negated, stations).passed


def assert_entries_match(fault, entries):
    sources = fault_point_sources(fault)
    assert len(entries) == len(sources)
    for entry, source in zip(entries, sources):
        assert list(entry) == ["moment-tensor"]
        values = entry["moment-tensor"]
        assert set(values) == {"x", "y", "z", "source_surf", *TENSOR_NAMES}
        assert values["source_surf"] is False
        np.testing.assert_allclose(
            [values[name] for name in ("x", "y", "z")], source.position, rtol=1e-12
        )
        scale = np.linalg.norm(source.moment_tensor)
        np.testing.assert_allclose(
            [values[name] for name in TENSOR_NAMES],
            [source.moment_tensor[index] for index in TENSOR_INDICES],
            rtol=1e-12,
            atol=1e-12 * scale,
        )


def test_static_sources_file(fault, fault_path, tmp_path):
    assert main(["sources", str(fault_path), "--output-directory", str(tmp_path)]) == 0
    assert (tmp_path / "DATA" / "STATIONS").is_file()
    document = yaml.safe_load((tmp_path / "sources.yaml").read_text())
    assert document["number-of-sources"] == 160
    assert_entries_match(fault, document["sources"])


def test_stations_file(fault_path, stations, tmp_path):
    main(["sources", str(fault_path), "--output-directory", str(tmp_path)])
    lines = (tmp_path / "DATA" / "STATIONS").read_text().splitlines()
    assert len(lines) == 243
    rows = [line.split() for line in lines]
    assert [row[0] for row in rows] == stations.names()
    values = np.array([[float(item) for item in row[2:6]] for row in rows])
    expected = np.column_stack(
        (
            stations.points[:, 1],
            stations.points[:, 0],
            np.zeros(len(rows)),
            stations.points[:, 2],
        )
    )
    np.testing.assert_array_equal(values, expected)


def test_sources_default_fault(tmp_path):
    assert main(["sources", "--output-directory", str(tmp_path)]) == 0
    assert (tmp_path / "sources.yaml").is_file()
