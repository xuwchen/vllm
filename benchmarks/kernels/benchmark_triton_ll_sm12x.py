# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-M FP8 linear on SM12x: CUTLASS `cutlass_scaled_mm` vs the Triton
kernel in `triton_ll_sm12x`, alone and together with the per-token
activation quantization that precedes it.

Each measurement captures one CUDA graph that calls the op once for each of
48 distinct weights (as across 48 decoder layers), so every call reads its
weight cold from DRAM. Times are CUPTI kernel durations from torch.profiler
(median over calls); "wall" is graph replay time divided by 48 and includes
the gaps between kernels. Bandwidth counts the weight, activations and
output once.

Run `python benchmarks/kernels/benchmark_triton_ll_sm12x.py`.
"""

import argparse
import time

import torch
from torch.profiler import ProfilerActivity, profile

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm import triton_ll_sm12x as ll

LAYERS = 48
# Qwen3-30B-A3B (and Qwen3-Omni thinker) attention projections, [N, K].
SHAPES = {"qkv_proj": (5120, 2048), "o_proj": (2048, 4096)}


def make_inputs(n: int, k: int, m: int) -> list[tuple]:
    g = torch.Generator(device="cuda").manual_seed(0)
    inputs = []
    for _ in range(LAYERS):
        w = torch.randn(n, k, device="cuda", generator=g)
        w_s = w.abs().amax(1, keepdim=True) / 448
        w_q = (w / w_s).to(torch.float8_e4m3fn).t()
        x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
        x_q, x_s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        inputs.append((x, x_q, x_s, w_q, w_s))
    return inputs


def bench(fn, inputs, reps: int = 30) -> tuple[float, float]:
    """Returns (median per-call kernel time, graph wall time per call) in us."""

    def body():
        return [fn(*args) for args in inputs]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = body()
    # Bring clocks up before timing.
    deadline = time.monotonic() + 0.05
    while time.monotonic() < deadline:
        graph.replay()
        torch.accelerator.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    torch.accelerator.synchronize()
    wall = start.elapsed_time(end) * 1e3 / (reps * LAYERS)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            graph.replay()
        torch.accelerator.synchronize()
    durs = [
        e.device_time
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    per_call = len(durs) // (reps * LAYERS)
    calls = sorted(sum(durs[i : i + per_call]) for i in range(0, len(durs), per_call))
    del graph, outs
    return calls[len(calls) // 2], wall


def cutlass_gemm(x, x_q, x_s, w_q, w_s):
    return ops.cutlass_scaled_mm(x_q, w_q, x_s, w_s, torch.bfloat16)


def triton_gemm(x, x_q, x_s, w_q, w_s):
    return ll.fp8_ll_scaled_mm(x_q, w_q, x_s, w_s, torch.bfloat16)


def with_quant(gemm):
    def fn(x, x_q, x_s, w_q, w_s):
        x_q, x_s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        return gemm(x, x_q, x_s, w_q, w_s)

    return fn


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--m", default="1,2,4,8,12,16,32")
    parser.add_argument("--peak-gbps", type=float, default=1344.0)
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(
        f"# {props.name}, {props.multi_processor_count} SMs, "
        f"L2 {props.L2_cache_size >> 20} MB, peak {args.peak_gbps:.0f} GB/s"
    )
    pct = lambda nbytes, t: f"{nbytes / t / 1e3 / args.peak_gbps:.0%}"
    for name, (n, k) in SHAPES.items():
        print(f"\n## {name} N={n} K={k}, GEMM only")
        print("| M | CUTLASS us | BW | Triton us | BW | CUTLASS wall | Triton wall |")
        print("|---|---|---|---|---|---|---|")
        rows = []
        for m in map(int, args.m.split(",")):
            inputs = make_inputs(n, k, m)
            nbytes = n * k + m * k + 2 * m * n
            tc, wc = bench(cutlass_gemm, inputs)
            tt, wt = bench(triton_gemm, inputs)
            qc, qwc = bench(with_quant(cutlass_gemm), inputs)
            qt, qwt = bench(with_quant(triton_gemm), inputs)
            rows.append((m, qc, qwc, qt, qwt))
            print(
                f"| {m} | {tc:.2f} | {pct(nbytes, tc)} | {tt:.2f} | "
                f"{pct(nbytes, tt)} | {wc:.2f} | {wt:.2f} |",
                flush=True,
            )
        print(f"\n## {name}, per-token quant + GEMM")
        print("| M | CUTLASS kernels us | wall | Triton kernels us | wall |")
        print("|---|---|---|---|---|")
        for m, qc, qwc, qt, qwt in rows:
            print(f"| {m} | {qc:.2f} | {qwc:.2f} | {qt:.2f} | {qwt:.2f} |")


if __name__ == "__main__":
    main()
