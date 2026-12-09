"""Fixed-shape activation quantization and eight-expert reduction for SM120."""
import ctypes
from pathlib import Path

import torch

_kernels = ctypes.CDLL(str(Path(__file__).with_name("prefill_pointwise_kernels.so")))
_ptr = ctypes.c_void_p
_kernels.token_quant_launch.argtypes = [_ptr] * 3 + [ctypes.c_int] * 3 + [_ptr]
_kernels.vector_sum_launch.argtypes = [_ptr] * 3 + [ctypes.c_int] * 4 + [_ptr]


def quantize(x, quantized, scales):
    rows = x.shape[0]
    error = _kernels.token_quant_launch(
        x.data_ptr(), quantized.data_ptr(), scales.data_ptr(),
        rows, 1, 2 if rows >= 192*8 else 1, torch.cuda.current_stream().cuda_stream,
    )
    if error:
        raise RuntimeError("prefill activation quantization", error)


def reduce_experts(weighted, output, valid_rows):
    start, end = weighted.data_ptr(), output.data_ptr()
    overlap = start < end + output.numel()*output.element_size() and end < start + weighted.numel()*weighted.element_size()
    result = torch.empty_like(output) if overlap else output
    error = _kernels.vector_sum_launch(
        start, result.data_ptr(), valid_rows.data_ptr(), output.shape[0], 2, 128, 3,
        torch.cuda.current_stream().cuda_stream,
    )
    if error:
        raise RuntimeError("prefill expert sum", error)
    if overlap:
        output.copy_(result)
