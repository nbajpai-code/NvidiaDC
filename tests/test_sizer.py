"""Unit tests for NVIDIA AI Factory GPU cluster sizing engine."""

from __future__ import annotations

import pytest

from nvidiadc.sizer import GPU_CATALOG, size_ai_cluster


def test_h100_cluster_sizing_for_70b_model() -> None:
    res = size_ai_cluster("H100-SXM5", num_gpus=16, model_params_b=70.0, precision_bytes=2.0)
    assert res["nodes_required"] == 2
    assert res["total_hbm_gb"] == 1280
    assert res["fits_inference"] is True
    assert res["fits_training"] is True
    assert res["scale_out_ports"] == 16
    assert res["facility_power_kw"] > res["it_load_kw"]


def test_gb200_nvl72_liquid_cooling_and_compute() -> None:
    res = size_ai_cluster("GB200-NVL72", num_gpus=72, model_params_b=405.0, precision_bytes=1.0)
    assert res["nodes_required"] == 1
    assert res["cooling_mode"] == "direct_liquid_cooling"
    assert res["total_fp8_pflops"] == 720.0
    assert res["fits_inference"] is True
    assert res["fits_training"] is True


def test_invalid_inputs_raise_value_error() -> None:
    assert "B200-SXM" in GPU_CATALOG
    with pytest.raises(ValueError):
        size_ai_cluster("UNKNOWN-GPU", num_gpus=8)
    with pytest.raises(ValueError):
        size_ai_cluster("H100-SXM5", num_gpus=0)
