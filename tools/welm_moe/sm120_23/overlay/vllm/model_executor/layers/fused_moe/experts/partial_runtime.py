"""Retain tile maxima from the gate for the next FP8 activation scale."""
import ctypes
from pathlib import Path

import torch
from .vertical_runtime import _registry

_directory = Path(__file__).parent
_gate = ctypes.CDLL(str(_directory / "partial_gate.so")).partial_gate_launch
from .vertical_runtime import gate_scale_buffers
_small_gates = {}
_bf16_scale_rows = set()
_small_gates[2] = ctypes.CDLL(str(_directory / "partial_scale_row2.so")).partial_gate_launch
_bf16_scale_rows.add(2)
_down = ctypes.CDLL(str(_directory / "partial_sum.so")).partial_sum_launch


def try_partial_decode(x, w1, w2, ids, prob, x_scale, s1, s2, mix, out):
    gate = _registry.get(w1.data_ptr())
    down = _registry.get(w2.data_ptr())
    if gate is None or down is None:
        return False
    rows = ids.shape[0]
    maxima = torch.empty((rows * 8, 96), dtype=torch.float32, device=x.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    def pointers(tensors):
        return [ctypes.c_void_p(tensor.data_ptr()) for tensor in tensors]
    channel_scale = gate_scale_buffers[w1.data_ptr()][1][0] if rows in _bf16_scale_rows else s1
    launch = _small_gates.get(rows, _gate)
    err = launch(*pointers((x, gate[1], gate[2], ids, x_scale, channel_scale, mix, maxima)),
                None, rows*8, stream)
    if err:
        raise RuntimeError("partial gate and activation maximum", err)
    from .next_gate_runtime import successor, full
    args = pointers((mix, down[1], down[2], ids, prob, s2, out, maxima))
    target = successor.get(w1.data_ptr())
    if target is not None and rows in (1, 2):
        from .next_gate_runtime import conditional_kernel, conditional_tables
        table = conditional_tables.get(w1.data_ptr()) if rows==1 else None
        if table is not None:
            err = conditional_kernel(*args, target, table.data_ptr(), rows, stream)
        elif rows == 2:
            err = full(*args, target, rows, stream)
        else:
            err = _down(*args, None, rows, 1, 1, 1, stream)
    else:
        err = _down(*args, None, rows, 1, 1, 1, stream)
    if err:
        raise RuntimeError("partial maximum, down and sum", err)
    return True
