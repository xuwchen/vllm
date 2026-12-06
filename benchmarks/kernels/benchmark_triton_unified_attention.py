# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton unified attention (`TRITON_ATTN`) on decode and prefill batches.

`decode`: one query token per request, split-KV (3D kernel plus
`reduce_segments`, 16 segments, 64 for a single request as the SM120 backend
picks) vs the single-pass 2D kernel, over requests x context length.

`prefill`: batches with prefill tokens, the launch `unified_attention` picks vs
the default 16-row Q tile (forced through batch-invariant mode). The `mix*`
shapes are mixed steps: prefills of ~105 new tokens after a 480-token cached
prefix plus 8 decode rows at 600 tokens.

Shapes default to Qwen3-30B-A3B / Qwen3-Omni attention (32 Q heads, 4 KV heads,
head size 128, bf16 KV, block size 16). Requests share the first 480 tokens of
KV blocks, as prefix-cache hits do. Each measurement captures one CUDA graph
that calls the op on 48 distinct layers (fewer for large KV) and reports graph
replay time per call; outputs are checked against an fp32 reference first.

Run `python benchmarks/kernels/benchmark_triton_unified_attention.py prefill`.
"""

import argparse
import functools
import math

import torch

from vllm.v1.attention.ops import triton_unified_attention as attention

BLOCK_SIZE = 16
PREFIX = 480


def make_layer(args, query_lens, kv_lens, gen):
    num_blocks = [math.ceil(n / BLOCK_SIZE) for n in kv_lens]
    shared = min(PREFIX, min(kv_lens) - max(query_lens)) // BLOCK_SIZE
    shared = max(shared, 0)
    kv = torch.randn(
        (1 + shared + sum(num_blocks), 2, BLOCK_SIZE, args.kv_heads, 128),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    block_table = torch.zeros((len(kv_lens), max(num_blocks)), dtype=torch.int32)
    next_block = 1 + shared
    for i, n in enumerate(num_blocks):
        block_table[i, :shared] = torch.arange(1, 1 + shared)
        block_table[i, shared:n] = torch.arange(next_block, next_block + n - shared)
        next_block += n - shared
    query = torch.randn(
        (sum(query_lens), args.q_heads, 128),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    return dict(
        q=query,
        k=kv[:, 0],
        v=kv[:, 1],
        out=torch.empty_like(query),
        cu_seqlens_q=torch.tensor([0, *query_lens]).cumsum(0).int().cuda(),
        max_seqlen_q=max(query_lens),
        seqused_k=torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
        max_seqlen_k=max(kv_lens),
        block_table=block_table.cuda(),
    )


def split_kv_scratch(num_tokens, num_heads, segments):
    def empty(*shape):
        return torch.empty(shape, dtype=torch.float32, device="cuda")

    return dict(
        seq_threshold_3D=1 << 20,
        num_par_softmax_segments=segments,
        softmax_segm_output=empty(num_tokens, num_heads, segments, 128),
        softmax_segm_max=empty(num_tokens, num_heads, segments),
        softmax_segm_expsum=empty(num_tokens, num_heads, segments),
    )


def run(layer, split_kv=None):
    attention.unified_attention(
        **layer,
        softmax_scale=128**-0.5,
        causal=True,
        window_size=(-1, -1),
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        **(split_kv or {}),
    )


def reference(layer):
    out = []
    cu = layer["cu_seqlens_q"].tolist()
    for i, kv_len in enumerate(layer["seqused_k"].tolist()):
        blocks = layer["block_table"][i, : math.ceil(kv_len / BLOCK_SIZE)].long()
        q = layer["q"][cu[i] : cu[i + 1]].float()
        group = q.shape[1] // layer["k"].shape[2]
        k, v = (
            x[blocks].flatten(0, 1)[:kv_len].float().repeat_interleave(group, 1)
            for x in (layer["k"], layer["v"])
        )
        s = torch.einsum("qhd,khd->hqk", q, k) * 128**-0.5
        pos = torch.arange(kv_len - q.shape[0], kv_len, device="cuda")[:, None]
        s.masked_fill_(torch.arange(kv_len, device="cuda") > pos, float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), v))
    return torch.cat(out)


def time_us(fn, layers, reps=20):
    """Graph replay time per call, median over `reps` replays."""
    for layer in layers:
        fn(layer)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer in layers:
            fn(layer)
    for _ in range(3):
        graph.replay()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / len(layers))
    return sorted(times)[reps // 2]


def make_layers(args, query_lens, kv_lens):
    gen = torch.Generator(device="cuda").manual_seed(0)
    first = make_layer(args, query_lens, kv_lens, gen)
    kv_bytes = first["k"].numel() * 4
    count = max(4, min(48, (1 << 30) // kv_bytes))
    layers = [first] + [
        make_layer(args, query_lens, kv_lens, gen) for _ in range(count - 1)
    ]
    ref = reference(first)
    return layers, ref


def check(layer, ref):
    torch.testing.assert_close(layer["out"].float(), ref, atol=1.5e-2, rtol=1e-2)


def bench_decode(args):
    print("requests  context  split-KV us  2D us  2D/split-KV")
    for kv_len in args.contexts:
        for num_seqs in args.requests:
            layers, ref = make_layers(args, [1] * num_seqs, [kv_len] * num_seqs)
            segments = 64 if num_seqs == 1 else 16
            split_kv = split_kv_scratch(num_seqs, args.q_heads, segments)
            times = []
            for fn in (functools.partial(run, split_kv=split_kv), run):
                fn(layers[0])
                check(layers[0], ref)
                times.append(time_us(fn, layers))
            print(
                f"{num_seqs:8d} {kv_len:8d} {times[0]:12.2f} {times[1]:6.2f} "
                f"{times[1] / times[0]:12.2f}"
            )


def mixed(rows, decode=8):
    num_prefills = round((rows - decode) / 100)
    base, extra = divmod(rows - decode, num_prefills)
    query_lens = [base + (i < extra) for i in range(num_prefills)]
    return (
        query_lens + [1] * decode,
        [PREFIX + n for n in query_lens] + [600] * decode,
    )


PREFILL_SHAPES = {
    "mix600": mixed(600),
    "mix850": mixed(850),
    "mix1500": mixed(1500),
    "4x48+8dec": ([48] * 4 + [1] * 8, [528] * 4 + [600] * 8),
    "4x128": ([128] * 4, [608] * 4),
    "64x16": ([16] * 64, [600] * 64),
    "1x2048": ([2048], [2048]),
    "2x4096": ([4096] * 2, [4096] * 2),
}


def bench_prefill(args):
    default_batch_invariant = attention.is_batch_invariant
    print("shape       tokens  16-row us  selected us  speedup  TFLOPS")
    for name in args.shapes:
        query_lens, kv_lens = PREFILL_SHAPES[name]
        layers, ref = make_layers(args, query_lens, kv_lens)
        times = []
        for batch_invariant in (True, False):
            attention.is_batch_invariant = batch_invariant
            run(layers[0])
            check(layers[0], ref)
            times.append(time_us(run, layers))
        attention.is_batch_invariant = default_batch_invariant
        flops = sum(
            4 * args.q_heads * 128 * (kv - q) * q + 2 * args.q_heads * 128 * q * (q + 1)
            for q, kv in zip(query_lens, kv_lens)
        )
        print(
            f"{name:10s} {sum(query_lens):7d} {times[0]:10.2f} {times[1]:12.2f} "
            f"{times[0] / times[1]:8.2f} {flops / times[1] / 1e6:7.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["decode", "prefill"])
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--requests", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument(
        "--contexts", type=int, nargs="+", default=[256, 600, 2000, 8000]
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        choices=list(PREFILL_SHAPES),
        default=list(PREFILL_SHAPES),
    )
    args = parser.parse_args()
    if args.mode == "decode":
        bench_decode(args)
    else:
        bench_prefill(args)
