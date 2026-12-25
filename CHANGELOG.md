# Changelog

All notable changes to this project are documented in this file.

## [1.1.0] - 2026-12-25

### Added
- **DGX Liquid-Cooling Thermal & CDU Flow Calculator (`nvidiadc/cooling.py`, #4, #7):** Models PG25 water-glycol CDU flow rate (LPM), liquid/air heat rejection split, ΔT, and facility PUE power for high-density racks.
- **GPU Cluster Checkpoint I/O & MTBF Goodput Estimator (`nvidiadc/goodput.py`, #5, #8):** Computes cluster MTBF, Young-Daly optimal checkpoint interval, and Effective Training Time Ratio (ETTR).

## [1.0.0] - 2026-12-25

### Added
- **GPU AI Factory Cluster Sizer** (`nvidiadc/sizer.py`): models H100-SXM5, H200-SXM, B200-SXM, and GB200-NVL72 HBM/FP8/BF16 capacity, LLM inference/training memory fit, InfiniBand scale-out bisection Tbps, IT/facility power (PUE), and liquid vs. air cooling.
- **Fabric Collective Modeler & Health Auditor** (`nvidiadc/fabric.py`): Ring AllReduce algbw/busbw latency modeling plus XID, ECC DBE, NVLink CRC, InfiniBand link-down, and thermal triage with canonical SHA-256 cluster readiness attestation.
- **Packaged CLI** (`nvidiadc-cli` via `pyproject.toml` and `nvidiadc/cli.py`): `--version`, `size`, `allreduce`, and `fabric-audit` commands.
- **CI & Automated Release Pipeline** (`.github/workflows/ci.yml`, `.github/workflows/release.yml`): Ruff, Bandit, pytest, wheel/sdist build, clean install smoke test, `SHA256SUMS.txt`, and GitHub Release publishing.
- **MIT License & Security Policy** (`LICENSE`, `SECURITY.md`).
