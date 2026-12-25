"""Zero-dependency NVIDIA AI Factory & GPU Cluster Sizing Engine (Python 3.9+ stdlib).

Models H100 SXM5, H200 SXM, B200 SXM, and GB200 NVL72 clusters:
- Total HBM capacity, FP8/BF16 compute PFLOPS, and NVLink domain bisection bandwidth
- LLM model weight + KV-cache memory planning (training & inference)
- InfiniBand NDR/XDR rail-optimized fabric port counts
- Facility power (kW), PUE overhead, and liquid vs. air cooling classification
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class GPUSku:
    name: str
    hbm_gb: int
    fp8_pflops: float
    bf16_pflops: float
    tdp_watts: int
    nvlink_gbps: int
    gpus_per_node: int
    ib_ports_per_gpu: int
    ib_port_gbps: int
    liquid_cooled: bool


GPU_CATALOG: Dict[str, GPUSku] = {
    "H100-SXM5": GPUSku("H100-SXM5", 80, 3.958, 1.979, 700, 900, 8, 1, 400, False),
    "H200-SXM": GPUSku("H200-SXM", 141, 3.958, 1.979, 700, 900, 8, 1, 400, False),
    "B200-SXM": GPUSku("B200-SXM", 180, 9.0, 4.5, 1000, 1800, 8, 1, 800, True),
    "GB200-NVL72": GPUSku("GB200-NVL72", 192, 10.0, 5.0, 1200, 1800, 72, 1, 800, True),
}


def size_ai_cluster(
    sku_name: str,
    num_gpus: int,
    model_params_b: float = 70.0,
    precision_bytes: float = 2.0,
    pue: float = 1.25,
    rack_power_budget_kw: float = 40.0,
) -> Dict[str, Any]:
    """Compute compute, HBM, networking, and power/cooling sizing for a GPU cluster."""
    key = sku_name.strip().upper()
    if key not in GPU_CATALOG:
        raise ValueError(f"Unsupported GPU SKU {sku_name!r}; expected one of {sorted(GPU_CATALOG)}")
    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")
    if model_params_b <= 0 or precision_bytes <= 0:
        raise ValueError("model_params_b and precision_bytes must be > 0")
    if pue < 1.0 or rack_power_budget_kw <= 0:
        raise ValueError("pue must be >= 1.0 and rack_power_budget_kw > 0")

    sku = GPU_CATALOG[key]
    nodes = int(math.ceil(num_gpus / sku.gpus_per_node))
    total_hbm_gb = num_gpus * sku.hbm_gb
    total_fp8_pflops = round(num_gpus * sku.fp8_pflops, 2)
    total_bf16_pflops = round(num_gpus * sku.bf16_pflops, 2)

    # Approximate inference model weights + 25% KV-cache / activation headroom
    model_weights_gb = round(model_params_b * precision_bytes, 2)
    inference_footprint_gb = round(model_weights_gb * 1.25, 2)
    min_gpus_for_inference = int(math.ceil(inference_footprint_gb / sku.hbm_gb))
    fits_inference = total_hbm_gb >= inference_footprint_gb

    # Training memory (AdamW mixed precision: ~16 bytes/param across weights, grads, states)
    training_footprint_gb = round(model_params_b * 16.0, 2)
    fits_training = total_hbm_gb >= training_footprint_gb

    # Power & cooling (GPU TDP + ~35% host CPU/NIC/PSU overhead)
    it_load_kw = round((num_gpus * sku.tdp_watts * 1.35) / 1000.0, 2)
    facility_power_kw = round(it_load_kw * pue, 2)
    effective_rack_kw = 120.0 if sku.liquid_cooled and rack_power_budget_kw < 120.0 else rack_power_budget_kw
    estimated_racks = int(math.ceil(it_load_kw / effective_rack_kw))

    # Rail-optimized InfiniBand / Spectrum-X scale-out fabric
    scale_out_ports = num_gpus * sku.ib_ports_per_gpu
    scale_out_bisection_tbps = round((scale_out_ports * sku.ib_port_gbps) / 1000.0, 2)

    return {
        "sku": asdict(sku),
        "num_gpus": num_gpus,
        "nodes_required": nodes,
        "total_hbm_gb": total_hbm_gb,
        "total_fp8_pflops": total_fp8_pflops,
        "total_bf16_pflops": total_bf16_pflops,
        "model_params_b": model_params_b,
        "model_weights_gb": model_weights_gb,
        "inference_footprint_gb": inference_footprint_gb,
        "min_gpus_for_inference": min_gpus_for_inference,
        "fits_inference": fits_inference,
        "training_footprint_gb": training_footprint_gb,
        "fits_training": fits_training,
        "it_load_kw": it_load_kw,
        "facility_power_kw": facility_power_kw,
        "cooling_mode": "direct_liquid_cooling" if sku.liquid_cooled else "high_density_air_or_dlc",
        "estimated_racks": estimated_racks,
        "scale_out_ports": scale_out_ports,
        "scale_out_bisection_tbps": scale_out_bisection_tbps,
    }
