"""Unit tests for NVIDIA GPU fabric bandwidth modeler and health auditor."""

from __future__ import annotations

import pytest

from nvidiadc.fabric import (
    NodeTelemetry,
    audit_gpu_fabric,
    estimate_ring_allreduce,
    sample_cluster_telemetry,
)


def test_ring_allreduce_scaling() -> None:
    res = estimate_ring_allreduce(num_ranks=64, message_size_mb=512.0, link_bandwidth_gbps=400.0)
    assert res["total_time_ms"] > 0
    assert res["busbw_gbytes_per_s"] > res["algbw_gbytes_per_s"]
    with pytest.raises(ValueError):
        estimate_ring_allreduce(num_ranks=1, message_size_mb=10.0)


def test_gpu_fabric_audit_flags_xid_and_is_deterministic() -> None:
    report = audit_gpu_fabric(sample_cluster_telemetry())
    assert report["total_nodes"] == 3
    assert report["healthy_nodes"] == 2
    assert report["drain_nodes"] == ["hgx-node-03"]
    assert report["cluster_status"] == "ACTION_REQUIRED"
    assert len(report["attestation_sha256"]) == 64

    report2 = audit_gpu_fabric(sample_cluster_telemetry())
    assert report["attestation_sha256"] == report2["attestation_sha256"]


def test_healthy_cluster_scores_100() -> None:
    clean = audit_gpu_fabric([NodeTelemetry("gb200-rack-01", gpu_temp_c=52.0)])
    assert clean["health_score"] == 100.0
    assert clean["cluster_status"] == "READY"
