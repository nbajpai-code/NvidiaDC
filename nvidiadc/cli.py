"""Command-line interface for nvidiadc (GPU cluster sizer & fabric health auditor)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from nvidiadc import __version__
from nvidiadc.fabric import audit_gpu_fabric, estimate_ring_allreduce, sample_cluster_telemetry
from nvidiadc.sizer import size_ai_cluster


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nvidiadc-cli",
        description="NVIDIA Data Center AI Factory Sizer & GPU Fabric Health Auditor",
    )
    parser.add_argument("--version", action="version", version=f"nvidiadc-cli {__version__}")

    sub = parser.add_subparsers(dest="command")

    size_p = sub.add_parser("size", help="Size a GPU cluster for LLM inference/training")
    size_p.add_argument("--sku", default="GB200-NVL72")
    size_p.add_argument("--gpus", type=int, default=72)
    size_p.add_argument("--params-b", type=float, default=405.0)

    ar_p = sub.add_parser("allreduce", help="Estimate Ring AllReduce collective performance")
    ar_p.add_argument("--ranks", type=int, default=64)
    ar_p.add_argument("--mb", type=float, default=512.0)
    ar_p.add_argument("--bw-gbps", type=float, default=400.0)

    sub.add_parser("fabric-audit", help="Run sample GPU/NVLink/InfiniBand health audit")

    args = parser.parse_args(argv)
    if args.command == "size":
        result = size_ai_cluster(args.sku, num_gpus=args.gpus, model_params_b=args.params_b)
    elif args.command == "allreduce":
        result = estimate_ring_allreduce(
            num_ranks=args.ranks,
            message_size_mb=args.mb,
            link_bandwidth_gbps=args.bw_gbps,
        )
    elif args.command == "fabric-audit":
        result = audit_gpu_fabric(sample_cluster_telemetry())
    else:
        parser.print_help()
        return 0

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
