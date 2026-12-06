# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M router gate logits as a single Triton launch.

cuBLAS picks a slow kernel for bf16 router GEMMs with 2 <= M <= ~8 (on
RTX PRO 5000 / sm120 about 13 us vs 2.3 us for the M=1 gemv). This kernel
loads a [BLOCK_E, K] weight tile once per CTA and reduces it against each
row, accumulating in fp32. Adapted from sglang's router_gate_matvec.
"""

import torch

from vllm.triton_utils import tl, triton

_BLOCK_E = 4
_BLOCK_M = 1
_NUM_WARPS = 8
_MAX_K = 4096


@triton.jit(do_not_specialize=["M"])
def _router_gate_gemv_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    K,
    E,
    stride_xm,
    stride_we,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_e = tl.program_id(1)
    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    w = tl.load(
        w_ptr + e_offs[:, None] * stride_we + k_offs[None, :],
        mask=e_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    for i in tl.static_range(BLOCK_M):
        m = pid_m * BLOCK_M + i
        x = tl.load(
            x_ptr + m * stride_xm + k_offs, mask=k_mask & (m < M), other=0.0
        ).to(tl.float32)
        acc = tl.sum(w * x[None, :], axis=1)
        tl.store(
            out_ptr + m * stride_om + e_offs,
            acc.to(out_ptr.dtype.element_ty),
            mask=e_mask & (m < M),
        )


def router_gate_gemv_supported(weight: torch.Tensor) -> bool:
    return (
        weight.dim() == 2
        and weight.dtype in (torch.bfloat16, torch.float16)
        and weight.is_contiguous()
        and weight.shape[1] <= _MAX_K
    )


def router_gate_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    block_m: int = _BLOCK_M,
    block_e: int = _BLOCK_E,
    num_warps: int = _NUM_WARPS,
) -> torch.Tensor:
    """Computes `x @ weight.T` with the same dtype and shape as `F.linear`."""
    M, K = x.shape
    E = weight.shape[0]
    out = torch.empty((M, E), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, block_m), triton.cdiv(E, block_e))
    _router_gate_gemv_kernel[grid](
        x,
        weight,
        out,
        M,
        K,
        E,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_M=block_m,
        BLOCK_E=block_e,
        BLOCK_K=triton.next_power_of_2(K),
        num_warps=num_warps,
    )
    return out
