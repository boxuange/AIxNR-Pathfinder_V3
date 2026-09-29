#!/usr/bin/env bash
# Compatible with both:  bash run_3gpu.sh   and   sh run_3gpu.sh
set -eu

# Three-A800 single-node DDP launch.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"

# Stable 20k configuration: physics-preserving speedups + restored baseline optimisation behaviour.
CONFIG="${1:-factor_0_optimized_all.yaml}"

torchrun --standalone --nnodes=1 --nproc_per_node=3 \
  -m NumRelSR.train.main "$CONFIG"
