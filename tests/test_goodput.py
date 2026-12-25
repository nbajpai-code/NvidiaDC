"""Unit tests for nvidiadc.goodput."""

import pytest

from nvidiadc.goodput import estimate_training_goodput


def test_estimate_training_goodput_scales_with_cluster_size() -> None:
    small = estimate_training_goodput(gpu_count=128, storage_bandwidth_gb_s=200.0)
    large = estimate_training_goodput(gpu_count=4096, storage_bandwidth_gb_s=200.0)
    assert small.cluster_mtbf_hours > large.cluster_mtbf_hours
    assert small.effective_training_time_ratio > large.effective_training_time_ratio
    assert 0.5 < large.effective_training_time_ratio < 1.0


def test_goodput_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        estimate_training_goodput(0)
    with pytest.raises(ValueError):
        estimate_training_goodput(64, recovery_restart_min=-1.0)
