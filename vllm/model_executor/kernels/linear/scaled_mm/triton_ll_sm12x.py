# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-M FP8 GEMM for SM120/SM121: per-token scaled FP8 activations times
per-channel scaled FP8 weights for wide output projections.
At M <= 16 CUTLASS uses 16x64 tiles, one CTA per 64 output columns; on the
110-SM RTX PRO 5000 that streams Qwen3-30B's qkv_proj and o_proj weights at
60-66% of peak bandwidth."""

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

from .ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)

MAX_M = 32


@triton.jit(do_not_specialize=["M"])
def _fp8_ll_gemm_kernel(
    X,
    XS,
    W,
    WS,
    Bias,
    Y,
    M,
    N,
    K,
    SXM,
    SWN,
    SYM,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rows = tl.arange(0, MP)
    cols = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    w_ptrs = W + (cols[None, :].to(tl.int64) * SWN + ks[:, None])
    x_ptrs = X + (rows[:, None].to(tl.int64) * SXM + ks[None, :])
    # Issued up front so that their DRAM latency is hidden by the main loop.
    xs = tl.load(XS + rows, rows < M, other=0)
    ws = tl.load(WS + cols, cols < N, other=0)
    if Bias is not None:
        bias = tl.load(Bias + cols, cols < N, other=0).to(tl.float32)
    acc = tl.zeros((MP, BN), tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0.0)
        x = tl.load(x_ptrs, (rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BK
        w_ptrs += BK
        ks += BK

    out_mask = (rows[:, None] < M) & (cols[None, :] < N)
    acc = xs[:, None] * (ws[None, :] * acc)
    if Bias is not None:
        acc += bias[None, :]
    tl.store(Y + rows[:, None] * SYM + cols[None, :], acc, out_mask)


def fp8_ll_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """`(scale_a * a) @ (scale_b * b)` (+ `bias`) for FP8 `a` `[M, K]` with
    M <= `MAX_M` and per-token `scale_a` `[M, 1]`, and column-major FP8 `b`
    `[K, N]` with per-channel `scale_b` `[N, 1]`, accumulated in fp32."""
    m, k = a.shape
    n = b.shape[1]
    bn = 32
    n_tiles = triton.cdiv(n, bn)
    num_sms = num_compute_units(a.get_device())
    if m > MAX_M or 2 * n_tiles < num_sms:
        return ops.cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)

    mp = max(16, triton.next_power_of_2(m))
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    _fp8_ll_gemm_kernel[(n_tiles,)](
        a,
        scale_a,
        b,
        scale_b,
        bias,
        out,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        out.stride(0),
        BN=bn,
        BK=min(256, max(32, triton.next_power_of_2(k))),
        MP=mp,
        num_warps=4,
        num_stages=4 if n_tiles < num_sms else 2,
    )
    return out


# (N, K, output dtype, weight scale dtype, has bias) of each layer.
_warmup_shapes: set[tuple[int, int, torch.dtype, torch.dtype, bool]] = set()


def warmup() -> None:
    """JIT the kernel for every registered layer shape. M is not
    specialized, but the padded row count is: 16 up to 16 rows, else 32."""
    fp8 = current_platform.fp8_dtype()
    for n, k, out_dtype, scale_dtype, has_bias in _warmup_shapes:
        b = torch.zeros(n, k, dtype=fp8, device="cuda").t()
        scale_b = torch.ones(n, 1, dtype=scale_dtype, device="cuda")
        bias = torch.zeros(n, dtype=out_dtype, device="cuda") if has_bias else None
        for m in (1, MAX_M):
            a = torch.zeros(m, k, dtype=fp8, device="cuda")
            scale_a = torch.ones(m, 1, device="cuda")
            fp8_ll_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)


def _ll_fp8_scaled_mm_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """A custom op so that torch.compile does not fix the branch on M."""
    return fp8_ll_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)


def _ll_fp8_scaled_mm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)


direct_register_custom_op(
    op_name="sm12x_ll_fp8_scaled_mm",
    op_func=_ll_fp8_scaled_mm_impl,
    fake_impl=_ll_fp8_scaled_mm_fake,
)


class TritonLowMSm12xFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    """The low-M Triton GEMM up to `MAX_M` rows, CUTLASS above."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "requires CUDA."
        if compute_capability is None:
            is_sm12x = current_platform.is_device_capability_family(120)
        else:
            is_sm12x = compute_capability // 10 == 12
        if not is_sm12x:
            return False, "requires SM12x."
        return True, None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_quant_key != kFp8StaticChannelSym:
            return False, "requires per-channel weight scales."
        if c.activation_quant_key != kFp8DynamicTokenSym:
            return False, "requires dynamic per-token activation scales."
        if any(d % 16 for d in c.weight_shape):
            return False, "requires weight dimensions divisible by 16."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        out_dtype = self.config.out_dtype or self.config.input_dtype
        scale_dtype = getattr(layer, self.layer_param_names[1]).dtype
        has_bias = getattr(layer, "bias", None) is not None
        _warmup_shapes.add(
            (*self.config.weight_shape, out_dtype, scale_dtype, has_bias)
        )

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        out = torch.ops.vllm.sm12x_ll_fp8_scaled_mm(A, B, As, Bs, bias, out_dtype)
        return out.view(*output_shape)
