#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Usage after installing this checkout: serve-fp8.sh MODEL [vllm serve options]
set -euo pipefail
model=${1:?Pass the FP8_DYNAMIC checkpoint path as the first argument}
shift
export VLLM_MOE_ROUTER_GEMV_MAX_TOKENS=16
# Set VLLM_PREFILL_MERGE_MIN_REQS=4 to add the adaptive 170 ms hold.
export VLLM_PREFILL_MERGE_MIN_REQS="${VLLM_PREFILL_MERGE_MIN_REQS:-0}"
export VLLM_PREFILL_MERGE_MAX_WAIT_MS=170
export VLLM_PREFILL_MERGE_ADAPTIVE=1
exec vllm serve "$model" \
    --host 127.0.0.1 --served-model-name omni_w8a8 \
    --trust-remote-code --limit-mm-per-prompt '{"image":0,"video":0}' \
    --performance-mode interactivity --attention-backend TRITON_ATTN \
    --prefill-schedule-interval 16 \
    --compilation-config '{"max_cudagraph_capture_size":1024,"pass_config":{"fuse_norm_quant":true}}' \
    "$@"
