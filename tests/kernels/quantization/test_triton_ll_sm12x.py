# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-M FP8 GEMM on SM12x: matches CUTLASS and the fp32 reference to within
a bf16 ulp, is deterministic, and hands M > MAX_M to CUTLASS even under
torch.compile.

Run `pytest tests/kernels/quantization/test_triton_ll_sm12x.py`.
"""

import pytest
import torch

from tests.kernels.utils import to_fp8
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.triton_ll_sm12x import MAX_M
from vllm.platforms import current_platform

if not current_platform.is_device_capability_family(120):
    pytest.skip("requires SM12x", allow_module_level=True)

# Qwen3-30B-A3B qkv_proj and o_proj, and a narrow layer served by CUTLASS.
NK = [(5120, 2048), (2048, 4096), (256, 512)]


def _operands(m: int, n: int, k: int, row_offset: int = 0):
    """FP8 a `[m, k]` (a row-offset view if `row_offset`), column-major b
    `[k, n]`, per-token and per-channel scales spanning five decades."""
    torch.manual_seed(0)
    a = to_fp8(torch.randn(m + row_offset, k, device="cuda") * 64)[row_offset:]
    b = to_fp8(torch.randn(n, k, device="cuda") * 64).t()
    scale_a = 10 ** torch.empty(m, 1, device="cuda").uniform_(-4, 1)
    scale_b = 10 ** torch.empty(n, 1, device="cuda").uniform_(-4, 0)
    return a, b, scale_a, scale_b


def _reference(a, b, scale_a, scale_b, bias=None) -> torch.Tensor:
    """fp32 product of the dequantized operands plus bias, rounded once."""
    out = (a.float() * scale_a) @ (b.float() * scale_b.t())
    if bias is not None:
        out += bias.float()
    return out.to(torch.bfloat16)


def _assert_within_ulp(out, ref, a, b, scale_a, scale_b) -> None:
    """Within one bf16 ulp of `ref`, plus fp32 accumulation-order slack for
    outputs that cancel to near zero."""
    ref = ref.float()
    mag = (a.float().abs() * scale_a) @ (b.float().abs() * scale_b.t())
    tol = torch.finfo(torch.bfloat16).eps * ref.abs() + 2**-20 * mag
    assert ((out.float() - ref).abs() <= tol).all()


@pytest.mark.parametrize("m", [1, 2, 3, 7, 8, 15, 16, 17, 32])
@pytest.mark.parametrize("n,k", NK)
@pytest.mark.parametrize("use_bias", [False, True])
def test_matches_cutlass_and_reference(m, n, k, use_bias):
    a, b, scale_a, scale_b = _operands(m, n, k)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if use_bias else None
    args = (a, b, scale_a, scale_b, bias, torch.bfloat16)
    out = torch.ops.vllm.sm12x_ll_fp8_scaled_mm(*args)
    cutlass = ops.cutlass_scaled_mm(a, b, scale_a, scale_b, torch.bfloat16, bias)
    ref = _reference(a, b, scale_a, scale_b, bias)
    _assert_within_ulp(out, cutlass, a, b, scale_a, scale_b)
    _assert_within_ulp(out, ref, a, b, scale_a, scale_b)
    assert torch.equal(out, torch.ops.vllm.sm12x_ll_fp8_scaled_mm(*args))


@pytest.mark.parametrize("m", [1, 7, 17])
def test_row_offset_view(m):
    n, k = NK[0]
    a, b, scale_a, scale_b = _operands(m, n, k, row_offset=3)
    out = torch.ops.vllm.sm12x_ll_fp8_scaled_mm(
        a, b, scale_a, scale_b, None, torch.bfloat16
    )
    ref = _reference(a, b, scale_a, scale_b)
    _assert_within_ulp(out, ref, a, b, scale_a, scale_b)


def test_compiled_dispatch_follows_m():
    """M is dynamic under torch.compile; rows above MAX_M must reach CUTLASS."""
    n, k = NK[1]

    @torch.compile(dynamic=True, fullgraph=True)
    def f(a, b, scale_a, scale_b):
        return torch.ops.vllm.sm12x_ll_fp8_scaled_mm(
            a, b, scale_a, scale_b, None, torch.bfloat16
        )

    for m in (8, MAX_M + 1, 64):
        a, b, scale_a, scale_b = _operands(m, n, k)
        cutlass = ops.cutlass_scaled_mm(a, b, scale_a, scale_b, torch.bfloat16)
        out = f(a, b, scale_a, scale_b)
        if m > MAX_M:
            assert torch.equal(out, cutlass)
        else:
            _assert_within_ulp(out, cutlass, a, b, scale_a, scale_b)


def test_narrow_graphs_match_cutlass_in_any_order():
    """Narrow layers use CUTLASS for every captured batch size."""
    n, k = NK[2]
    graphs = []
    for m in (MAX_M, 8):
        a, b, scale_a, scale_b = _operands(m, n, k)
        args = (a, b, scale_a, scale_b, None, torch.bfloat16)
        expected = ops.cutlass_scaled_mm(a, b, scale_a, scale_b, torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = torch.ops.vllm.sm12x_ll_fp8_scaled_mm(*args)
        # A replay reads the captured inputs, so they have to stay alive.
        graphs.append((graph, args, out, expected))
    for graph, _, out, expected in reversed(graphs):
        graph.replay()
        assert torch.equal(out, expected)
