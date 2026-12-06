# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the default fused MoE M tile for FP8 W8A8 with per-channel weight and
dynamic per-token activation scales.

Compares `get_default_config` with the previous rule, which switched to 128-row
tiles above 512 tokens regardless of how many rows each expert gets. Each
`fused_moe_kernel` launch (w13 and w2) is timed with CUPTI (torch.profiler) under
CUDA graph replay. The graph cycles through distinct weight copies so every launch
reads its weights cold from DRAM, as consecutive layers do.

Usage:
    python benchmarks/kernels/benchmark_fused_moe_fp8_block_m.py
    python benchmarks/kernels/benchmark_fused_moe_fp8_block_m.py \
        --shape mixtral-tp2 --batch-sizes 640 2048
"""

import argparse
import statistics

import torch

from vllm.model_executor.layers.fused_moe import fused_topk, override_config
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts,
    get_default_config,
)
from vllm.platforms import current_platform

# name: (num_experts, intermediate size N, hidden size K, topk)
SHAPES = {
    "qwen3-30b-a3b": (128, 768, 2048, 8),
    "mixtral-tp2": (8, 7168, 4096, 2),
}
BATCH_SIZES = [384, 512, 640, 768, 1024, 1536, 2048]


def previous_config(M, E, N, K, topk):
    config = get_default_config(M, E, N, K, topk, "fp8_w8a8")
    if M > 512:
        config["BLOCK_SIZE_M"] = 128
    return config


def make_weights(E, N, K, copies):
    fp8 = current_platform.fp8_dtype()
    w1 = [torch.randn(E, 2 * N, K).to(fp8) for _ in range(copies)]
    w2 = [torch.randn(E, K, N).to(fp8) for _ in range(copies)]
    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=torch.rand(E, 2 * N, 1) / K**0.5,
        w2_scale=torch.rand(E, K, 1) / N**0.5,
        per_act_token_quant=True,
        per_out_ch_quant=True,
    )
    return w1, w2, quant_config


def run(config, x, w1, w2, topk_weights, topk_ids, quant_config):
    with override_config(config):
        return fused_experts(
            x, w1, w2, topk_weights, topk_ids, quant_config=quant_config
        )


def bench_us(config, x, w1s, w2s, topk_weights, topk_ids, quant_config, replays):
    def step():
        for w1, w2 in zip(w1s, w2s):
            run(config, x, w1, w2, topk_weights, topk_ids, quant_config)

    step()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    graph.replay()
    torch.accelerator.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        for _ in range(replays):
            graph.replay()
        torch.accelerator.synchronize()
    launches = sorted(
        (
            e
            for e in p.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
            and e.name == "fused_moe_kernel"
        ),
        key=lambda e: e.time_range.start,
    )
    assert len(launches) == 2 * len(w1s) * replays
    us = [e.time_range.elapsed_us() for e in launches]
    return statistics.median(us[0::2]), statistics.median(us[1::2])


def main(args):
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    E, N, K, topk = SHAPES[args.shape]
    layer_bytes = 3 * E * N * K
    copies = max(2, min(args.max_copies, args.max_weight_gib * 2**30 // layer_bytes))
    w1s, w2s, quant_config = make_weights(E, N, K, copies)
    print(f"{args.shape}: E={E} N={N} K={K} topk={topk}, {copies} weight copies")
    print(
        f"{'M':>6} {'rows/expert':>11} | {'BLOCK_M':>11} | "
        f"{'w13 us':>17} | {'w2 us':>17} | {'sum':>6}"
    )
    for M in args.batch_sizes:
        x = torch.randn(M, K, dtype=torch.bfloat16)
        topk_weights, topk_ids, _ = fused_topk(
            x, torch.randn(M, E), topk, renormalize=True
        )
        old = previous_config(M, E, N, K, topk)
        new = get_default_config(M, E, N, K, topk, "fp8_w8a8")
        inputs = (x, w1s[0], w2s[0], topk_weights, topk_ids, quant_config)
        torch.testing.assert_close(run(old, *inputs), run(new, *inputs), atol=0, rtol=0)
        t_old = bench_us(
            old, x, w1s, w2s, topk_weights, topk_ids, quant_config, args.replays
        )
        t_new = bench_us(
            new, x, w1s, w2s, topk_weights, topk_ids, quant_config, args.replays
        )
        print(
            f"{M:>6} {M * topk / E:>11.1f} | "
            f"{old['BLOCK_SIZE_M']:>4} -> {new['BLOCK_SIZE_M']:>4} | "
            f"{t_old[0]:>7.1f} -> {t_new[0]:>7.1f} | "
            f"{t_old[1]:>7.1f} -> {t_new[1]:>7.1f} | "
            f"{sum(t_new) / sum(t_old):>6.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=SHAPES, default="qwen3-30b-a3b")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=BATCH_SIZES)
    parser.add_argument("--max-copies", type=int, default=48)
    parser.add_argument("--max-weight-gib", type=int, default=24)
    parser.add_argument("--replays", type=int, default=10)
    main(parser.parse_args())
