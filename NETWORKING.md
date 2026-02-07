# NVIDIA Networking Resources

NVIDIA offers two distinct networking stacks: InfiniBand (Quantum) for HPC/AI, and Ethernet (Spectrum) for Cloud/AI.

## 1. InfiniBand (Quantum)

The gold standard for low-latency AI training clusters.

### Key Products
*   **Quantum-2 (NDR):** 400Gb/s switches. High-radix (64 ports).
*   **Quantum-X800:** Next-gen 800Gb/s InfiniBand (XDR).
*   **SHARP (Scalable Hierarchical Aggregation and Reduction Protocol):** In-network computing that offloads collective operations (AllReduce) from the CPU/GPU to the switch.

## 2. Spectrum Ethernet (Spectrum-X)

A new class of Ethernet designed specifically for AI.

### Spectrum-X Platform
*   **Switches:** Spectrum-4 (51.2Tb/s capacity).
*   **NICs:** BlueField-3 SuperNIC.
*   **Key Features:** Adaptive Routing, Congestion Control (RoCEv2 extensions) to prevent tail latency in AI workloads.

## 3. Data Processing Units (DPU)

### BlueField-3
*   **Function:** Offloads networking, security, and storage tasks from the host CPU.
*   **Specs:** 400Gb/s connectivity, 16x Arm cores.
*   **Security:** Zero Trust enforcement at the edge of every server.
