# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the fused SiLU-and-mul + dynamic per-token FP8 quant used between the
two GEMMs of `TritonExperts`, against `silu_and_mul` followed by
`scaled_fp8_quant(use_per_token_if_dynamic=True)`.

Rows are `tokens * topk`. The input is timed warm in L2, as it is in the MoE where
the first GEMM has just written it. CUPTI timing under CUDA graph replay.

Usage:
    python benchmarks/kernels/benchmark_silu_mul_token_quant.py
    python benchmarks/kernels/benchmark_silu_mul_token_quant.py --hidden 768 1536
"""

import argparse
import statistics

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.silu_mul_token_quant import (
    silu_mul_token_quant,
)


def unfused(x, act):
    torch.ops._C.silu_and_mul(act, x)
    return ops.scaled_fp8_quant(act, None, use_per_token_if_dynamic=True)


def bench_us(fn):
    times = bench_gpu_time_with_cupti(fn, use_cuda_graph=True, cold_l2_cache=False)
    return statistics.median(times) * 1e3


def main(args):
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    print(
        f"{'hidden':>6} {'tokens':>6} {'rows':>6} | {'unfused us':>10} | "
        f"{'fused us':>8} | {'GB/s':>6}"
    )
    for hidden in args.hidden:
        for tokens in args.tokens:
            rows = tokens * args.topk
            x = torch.randn(rows, 2 * hidden, dtype=torch.bfloat16) * 3
            act = torch.empty(rows, hidden, dtype=torch.bfloat16)
            ref_q, ref_s = unfused(x, act)
            q, s = silu_mul_token_quant(x)
            assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
            assert torch.equal(s, ref_s)
            t_unfused = bench_us(lambda x=x, act=act: unfused(x, act))
            t_fused = bench_us(lambda x=x: silu_mul_token_quant(x))
            moved = x.nbytes + q.nbytes + s.nbytes
            print(
                f"{hidden:>6} {tokens:>6} {rows:>6} | {t_unfused:>10.2f} | "
                f"{t_fused:>8.2f} | {moved / t_fused / 1e3:>6.0f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, nargs="+", default=[768])
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 8, 16, 64, 256, 640, 1024, 2048]
    )
    main(parser.parse_args())
