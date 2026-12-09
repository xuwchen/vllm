"""Look up the next real layer's most frequent expert in a static, reordered model."""
import ctypes
import re
from pathlib import Path


def kernel(name):
    fn=ctypes.CDLL(str(Path(__file__).with_name(name+'.so'))).next_gate_launch
    fn.argtypes=[ctypes.c_void_p]*9+[ctypes.c_int,ctypes.c_void_p]
    return fn


full=kernel('hint_full')
import json
import torch

conditional_kernel=ctypes.CDLL(str(Path(__file__).with_name('conditional_hint.so'))).next_gate_launch
conditional_kernel.argtypes=[ctypes.c_void_p]*10+[ctypes.c_int,ctypes.c_void_p]
conditional_tables={}
slot_values=json.loads(Path(__file__).with_name('conditional_slots.json').read_text())
layers={}
successor={}


def remember(layer):
    router=getattr(layer,'_ordered_router_ref',lambda:None)()
    if getattr(router,'_customer_physical_ids',None) is None:
        return
    name=layer.layer_name
    match=re.search(r'(?:^|\.)layers\.(\d+)(?:\.|$)',name)
    i=int(match.group(1))
    group=(name[:match.start(1)],name[match.end(1):],layer.w13_weight.device)
    # The canonical tensor starts with the packed gate/up payload for slot zero.
    ptr=layer.w13_weight.data_ptr()
    from .vertical_runtime import bind_gate_scales
    bind_gate_scales(ptr,layer.w13_weight_scale)
    from .vertical_runtime import bind_down_channel
    bind_down_channel(layer.w2_weight,layer.w2_weight_scale)

    from .vertical_runtime import decode8_grid_weights
    if i in (38, 39, 41, 42, 44, 45, 47):
        decode8_grid_weights.add(layer.w2_weight.data_ptr())
    else:
        decode8_grid_weights.discard(layer.w2_weight.data_ptr())
    from .vertical_runtime import shared_gate4_weights
    if i in (42, 44, 45, 46, 47):
        shared_gate4_weights.add(ptr)
    else:
        shared_gate4_weights.discard(ptr)
    if i<len(slot_values):
        conditional_tables[ptr]=torch.tensor(slot_values[i],dtype=torch.int16,device=layer.w13_weight.device)
    layers[group,i]=ptr
    if (group,i-1) in layers:
        successor[layers[group,i-1]]=ptr
    if (group,i+1) in layers:
        successor[ptr]=layers[group,i+1]
