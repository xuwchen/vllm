"""Physical slot order for the isolated single-GPU customer service."""
import json
import ctypes
import re
from pathlib import Path

import torch


def layer_permutation(layer_name, device):
    match = re.search(r'(?:^|\.)layers\.(\d+)(?:\.|$)', layer_name)
    if match is None:
        raise ValueError(f'Missing layer index in {layer_name}')
    orders = json.loads(Path(__file__).with_name('expert_frequency.json').read_text())
    order = orders[int(match.group(1))]
    if sorted(order) != list(range(128)):
        raise ValueError(f'Invalid expert order for {layer_name}')
    permutation = torch.tensor(order, device=device, dtype=torch.long)
    inverse = [0] * len(order)
    for slot, logical in enumerate(order):
        inverse[logical] = slot
    physical = torch.tensor(inverse, device=device, dtype=torch.int32)
    physical._packed_slots = (ctypes.c_uint8 * 128)(*inverse)
    return permutation, physical


def reorder_weights(layer, replace_parameter):
    router = getattr(layer, '_ordered_router_ref', lambda: None)()
    if router is None:
        return
    order, physical = layer_permutation(layer.layer_name, layer.w13_weight.device)
    for name in ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale'):
        tensor = getattr(layer, name)
        assert tensor.shape[0] == 128, (name,tensor.shape)
        replace_parameter(layer, name, tensor.index_select(0, order))
    router._customer_physical_ids = physical
    print(f'Installed physical expert order for {layer.layer_name}', flush=True)
