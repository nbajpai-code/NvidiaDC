"""Unit tests for nvidiadc.cooling."""

import pytest

from nvidiadc.cooling import calculate_rack_cooling


def test_calculate_rack_cooling_gb200_nvl72_120kw() -> None:
    plan = calculate_rack_cooling(rack_it_kw=120.0, liquid_capture_fraction=0.88, delta_t_c=10.0, pue=1.10)
    assert plan.liquid_heat_kw == 105.6
    assert plan.air_heat_kw == 14.4
    assert 140.0 < plan.required_cdu_flow_lpm < 180.0
    assert plan.facility_total_kw == 132.0


def test_cooling_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        calculate_rack_cooling(-10.0)
    with pytest.raises(ValueError):
        calculate_rack_cooling(100.0, pue=0.95)
