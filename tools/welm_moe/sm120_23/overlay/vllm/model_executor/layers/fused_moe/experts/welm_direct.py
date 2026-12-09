# SPDX-License-Identifier: Apache-2.0
# Adapted from triple-mu/sglang-welm f76fd456c38:
# welm_moe.py (Apex direct routes) and welm_fp8_direct/{fp8_direct,down_prolog}.py.
"""Small-batch expert projections for Qwen3-Omni on SM120."""

import torch
from vllm.model_executor.layers.fused_moe import sample_row_count
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _welm_direct_projection(
    X,
    W,
    Ids,
    Prob,
    XS,
    WS,
    Out,
    RealRows,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    GATE_UP: tl.constexpr,
    FP8: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    route = tl.program_id(0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    if RealRows is not None:
        if route // TOPK >= tl.load(RealRows):
            tl.store(Out + route * N + col, tl.full((BN,), 0, tl.float32))
            return
    expert = tl.load(Ids + route).to(tl.int64)
    valid = (expert >= 0) & (expert < E)
    expert = tl.maximum(0, tl.minimum(expert, E - 1))
    row = route // TOPK if GATE_UP else route
    channels: tl.constexpr = 2 * N if GATE_UP else N
    wrow = expert * channels + col
    lane = tl.arange(0, 16)
    inner = tl.arange(0, BK)
    acc = tl.full((16, BN), 0.0, tl.float32)
    if GATE_UP:
        up = tl.full((16, BN), 0.0, tl.float32)
    quantize_down: tl.constexpr = FP8 and not GATE_UP and XS is None
    if quantize_down:
        idx = tl.arange(0, triton.next_power_of_2(K))
        row_values = tl.load(X + route * K + idx, idx < K, 0.0).to(tl.float32)
        # Same E4M3 scale floor as dynamic_per_token_scaled_fp8_quant.
        sa = tl.maximum(
            tl.div_rn(tl.max(tl.abs(row_values), 0), 448.0), 1.0 / (448.0 * 512.0)
        )
    for start in range(0, K, BK):
        k = start + inner
        if quantize_down:
            values = tl.load(X + route * K + k).to(tl.float32)
            q = tl.minimum(448.0, tl.maximum(-448.0, tl.div_rn(values, sa))).to(
                tl.float8e4nv
            )
            a = tl.where(((lane == 0) & valid)[:, None], q[None, :], 0.0).to(
                tl.float8e4nv
            )
        else:
            a = tl.load(
                X + row * K + k[None, :] + tl.zeros((16, 1), tl.int32),
                ((lane == 0) & valid)[:, None],
                0.0,
            )
        ptr = W + wrow[None, :] * K + k[:, None]
        w = tl.load(ptr)
        if FP8:
            acc = tl.dot(a, w, acc=acc)
        else:
            acc += tl.dot(a, w)
        if GATE_UP:
            u = tl.load(ptr + N * K)
            if FP8:
                up = tl.dot(a, u, acc=up)
            else:
                up += tl.dot(a, u)
    if FP8:
        # Customer W8A8 has one scale per input row and output channel.
        if not quantize_down:
            sa = tl.load(XS + row)
        acc = acc * sa * tl.load(WS + wrow)[None, :]
        if GATE_UP:
            up = up * sa * tl.load(WS + wrow + N)[None, :]
    if GATE_UP:
        g = acc.to(tl.bfloat16).to(tl.float32)
        u = up.to(tl.bfloat16).to(tl.float32)
        result = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32) * u
    else:
        result = acc * tl.load(Prob + route)
    tl.store(
        Out + route * N + col[None, :] + tl.zeros((16, 1), tl.int32),
        tl.where(valid, result, 0.0),
        (lane == 0)[:, None],
    )


def project(x, weight, ids, probabilities, x_scale, w_scale, out, *, gate_up):
    experts, width, inner = weight.shape
    cols = width // 2 if gate_up else width
    fp8 = weight.dtype == torch.float8_e4m3fn
    if not gate_up and fp8 and ids.shape==(2,8) and experts==128 and x_scale is None:
        from .vertical_runtime import try_down
        if try_down(x,weight,ids,probabilities,w_scale,out):
            return
    if gate_up and fp8 and ids.shape[1]==8 and ids.shape[0]<=16 and inner==2048 and cols==768 and experts==128:
        from .vertical_runtime import try_gate
        if try_gate(x,weight,ids,x_scale,w_scale,out,sample_row_count.rows if ids.shape[0]>2 else None):
            return
    if (gate_up and fp8 and experts==128 and ids.shape in ((2,8),(4,8))
            and inner==2048 and cols==768):
        from .shared_decode import project as shared_up
        real = sample_row_count.rows if ids.shape[0]>2 else None
        return shared_up(x,weight,ids,probabilities,x_scale,w_scale,out,real,True,32,128,False)
    _welm_direct_projection[(ids.numel(), cols // 32)](
        x,
        weight,
        ids,
        probabilities,
        x_scale,
        w_scale,
        out,
        sample_row_count.rows if ids.shape[0] > 2 else None,
        experts,
        ids.size(1),
        inner,
        cols,
        gate_up,
        fp8,
        128 if fp8 else 64,
        32,
        num_warps=4,
        num_stages=4 if gate_up else 3,
        enable_fp_fusion=False,
    )
