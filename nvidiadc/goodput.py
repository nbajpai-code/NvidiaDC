"""Cluster-scale GPU checkpoint I/O bandwidth and MTBF Effective Training Time Ratio (ETTR)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class GoodputReport:
    """Training goodput and Young-Daly optimal checkpoint interval at cluster scale."""

    gpu_count: int
    cluster_mtbf_hours: float
    checkpoint_write_min: float
    optimal_checkpoint_interval_min: float
    effective_training_time_ratio: float
    wasted_compute_percent: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def estimate_training_goodput(
    gpu_count: int,
    per_gpu_mtbf_hours: float = 20_000.0,
    checkpoint_size_tb: float = 2.0,
    storage_bandwidth_gb_s: float = 100.0,
    recovery_restart_min: float = 8.0,
) -> GoodputReport:
    """Estimate cluster MTBF, Young-Daly optimal checkpoint period, and ETTR goodput."""
    if gpu_count <= 0 or per_gpu_mtbf_hours <= 0 or checkpoint_size_tb <= 0 or storage_bandwidth_gb_s <= 0:
        raise ValueError("gpu_count, per_gpu_mtbf_hours, checkpoint_size_tb, and storage_bandwidth_gb_s must be positive.")
    if recovery_restart_min < 0:
        raise ValueError("recovery_restart_min must be non-negative.")

    cluster_mtbf_h = per_gpu_mtbf_hours / gpu_count
    cluster_mtbf_min = cluster_mtbf_h * 60.0
    # 1 TB = 1000 GB
    ckpt_write_sec = (checkpoint_size_tb * 1000.0) / storage_bandwidth_gb_s
    ckpt_write_min = ckpt_write_sec / 60.0

    # Young's formula: optimal checkpoint interval tau* = sqrt(2 * delta * M)
    opt_interval_min = math.sqrt(2.0 * ckpt_write_min * cluster_mtbf_min)

    # Overhead fraction: checkpoint write overhead + rollback rework (tau/2) + restart overhead
    write_overhead = ckpt_write_min / (opt_interval_min + ckpt_write_min)
    failure_loss_min = 0.5 * opt_interval_min + recovery_restart_min
    failure_overhead = min(0.95, failure_loss_min / max(cluster_mtbf_min, 1e-6))
    ettr = max(0.0, 1.0 - write_overhead - failure_overhead)

    return GoodputReport(
        gpu_count=gpu_count,
        cluster_mtbf_hours=round(cluster_mtbf_h, 3),
        checkpoint_write_min=round(ckpt_write_min, 3),
        optimal_checkpoint_interval_min=round(opt_interval_min, 2),
        effective_training_time_ratio=round(ettr, 4),
        wasted_compute_percent=round((1.0 - ettr) * 100.0, 2),
    )
