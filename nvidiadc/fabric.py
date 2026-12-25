"""InfiniBand/NVLink Collective Bandwidth Modeler & GPU Fabric Health Auditor.

Zero-dependency (Python 3.9+ stdlib):
- Models Ring AllReduce collective transfer time & effective bus bandwidth (busbw)
- Audits GPU node telemetry for critical XID errors, uncorrectable ECC faults,
  NVLink replay/CRC anomalies, and thermal throttling
- Produces a deterministic SHA-256 cluster readiness attestation digest
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

CRITICAL_XIDS = {
    48: "Double-Bit ECC Error (DBE) - drain and RMA/reset GPU",
    63: "ECC page retirement or row remapping recording event",
    64: "ECC page retirement or row remapping recording failure",
    74: "NVLink Error - check NVSwitch / cable / bridge integrity",
    79: "GPU has fallen off the bus - inspect PCIe/power rail",
    94: "Contained ECC error",
    95: "Uncontained ECC error - immediate node drain required",
}


@dataclass(frozen=True)
class NodeTelemetry:
    node_id: str
    gpu_temp_c: float
    ecc_dbe_count: int = 0
    nvlink_crc_errors: int = 0
    ib_link_down_ports: int = 0
    xid_codes: Tuple[int, ...] = ()



def estimate_ring_allreduce(
    num_ranks: int,
    message_size_mb: float,
    link_bandwidth_gbps: float = 400.0,
    hop_latency_us: float = 2.5,
) -> Dict[str, float]:
    """Estimate Ring AllReduce algorithm time and effective bus bandwidth."""
    if num_ranks < 2:
        raise ValueError("num_ranks must be >= 2")
    if message_size_mb <= 0 or link_bandwidth_gbps <= 0:
        raise ValueError("message_size_mb and link_bandwidth_gbps must be > 0")

    # Ring AllReduce sends 2 * (N-1)/N * M bytes per rank across 2*(N-1) steps
    factor = 2.0 * (num_ranks - 1) / float(num_ranks)
    payload_gbits = (message_size_mb * 8.0) / 1000.0
    transfer_time_ms = ((factor * payload_gbits) / link_bandwidth_gbps) * 1000.0
    latency_time_ms = (2.0 * (num_ranks - 1) * hop_latency_us) / 1000.0
    total_time_ms = transfer_time_ms + latency_time_ms
    algbw_gbps = (message_size_mb / 1000.0) / (total_time_ms / 1000.0)
    busbw_gbps = algbw_gbps * factor

    return {
        "num_ranks": float(num_ranks),
        "message_size_mb": message_size_mb,
        "transfer_time_ms": round(transfer_time_ms, 4),
        "latency_overhead_ms": round(latency_time_ms, 4),
        "total_time_ms": round(total_time_ms, 4),
        "algbw_gbytes_per_s": round(algbw_gbps, 3),
        "busbw_gbytes_per_s": round(busbw_gbps, 3),
    }


def audit_gpu_fabric(nodes: Sequence[NodeTelemetry]) -> Dict[str, Any]:
    """Audit GPU cluster node telemetry and emit a SHA-256 attested health report."""
    findings: List[Dict[str, Any]] = []
    drain_nodes: List[str] = []
    penalty = 0.0

    for node in nodes:
        issues: List[Dict[str, str]] = []
        if node.ecc_dbe_count > 0:
            issues.append({"severity": "critical", "code": "ECC_DBE", "detail": f"{node.ecc_dbe_count} uncorrectable DBEs"})
            penalty += 30.0
        if node.ib_link_down_ports > 0:
            issues.append({"severity": "critical", "code": "IB_LINK_DOWN", "detail": f"{node.ib_link_down_ports} InfiniBand port(s) down"})
            penalty += 25.0
        for xid in node.xid_codes:
            if xid in CRITICAL_XIDS:
                issues.append({"severity": "critical", "code": f"XID_{xid}", "detail": CRITICAL_XIDS[xid]})
                penalty += 25.0
        if node.nvlink_crc_errors > 10:
            issues.append({"severity": "high", "code": "NVLINK_CRC", "detail": f"{node.nvlink_crc_errors} NVLink CRC errors"})
            penalty += 12.0
        if node.gpu_temp_c >= 83.0:
            issues.append({"severity": "high", "code": "THERMAL_THROTTLE", "detail": f"GPU temp {node.gpu_temp_c}C >= 83C"})
            penalty += 10.0

        status = "DRAIN_REQUIRED" if any(i["severity"] == "critical" for i in issues) else ("DEGRADED" if issues else "HEALTHY")
        if status == "DRAIN_REQUIRED":
            drain_nodes.append(node.node_id)

        findings.append({**asdict(node), "status": status, "issues": issues})

    health_score = max(0.0, round(100.0 - penalty, 2))
    core = {
        "total_nodes": len(nodes),
        "healthy_nodes": sum(1 for f in findings if f["status"] == "HEALTHY"),
        "drain_nodes": drain_nodes,
        "health_score": health_score,
        "cluster_status": "READY" if not drain_nodes and health_score >= 85.0 else "ACTION_REQUIRED",
        "findings": findings,
    }
    canonical = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**core, "attestation_sha256": hashlib.sha256(canonical).hexdigest()}


def sample_cluster_telemetry() -> List[NodeTelemetry]:
    return [
        NodeTelemetry("hgx-node-01", gpu_temp_c=64.0),
        NodeTelemetry("hgx-node-02", gpu_temp_c=68.5, nvlink_crc_errors=2),
        NodeTelemetry("hgx-node-03", gpu_temp_c=85.0, ecc_dbe_count=1, xid_codes=(74, 79)),
    ]
