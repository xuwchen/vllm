"""SM120 fused input quantization and top-eight routing for the customer FP8 graph."""
import ctypes
from pathlib import Path

import torch

_library = ctypes.CDLL(str(Path(__file__).with_name("warp_route.so")))
_kernel = _library.warp_route_launch
_kernel.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
_kernel.restype = ctypes.c_int


_mapped = ctypes.CDLL(str(Path(__file__).with_name("mapped_route.so"))).shuffle_route_launch
_mapped.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_void_p]
_mapped.restype = ctypes.c_int


def route(hidden_states, logits, quantized, scales, expert_ids, probabilities, physical=None):
    rows = hidden_states.shape[0]
    if physical is not None:
        tensors = (hidden_states, logits, quantized, scales, expert_ids, probabilities)
        err = _mapped(*(t.data_ptr() for t in tensors), ctypes.addressof(physical._packed_slots), rows, torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f'Physical routing failed: {err}')
        return
    warps = 4 if rows == 1 or rows >= 192 else 2
    tensors = (hidden_states, logits, quantized, scales, expert_ids, probabilities)
    error = _kernel(
        *(tensor.data_ptr() for tensor in tensors),
        rows, warps, 1, 1, 0, torch.cuda.current_stream().cuda_stream,
    )
    if error:
        raise RuntimeError(f"CUDA warp routing failed with error {error}")
