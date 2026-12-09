"""Replay the 23-library release's layer-zero output checks against recorded hashes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from vllm.model_executor.layers.fused_moe import sample_row_count
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType, fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import next_gate_runtime, vertical_runtime
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input

ROOT = Path(__file__).resolve().parent


def layer_weights(checkpoint):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "thinker.model.layers.0.mlp.experts."
    weights = {}
    for filename in sorted({shard for key, shard in index.items() if key.startswith(prefix)}):
        with safe_open(checkpoint / filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key.startswith(prefix):
                    weights[key[len(prefix):]] = shard.get_tensor(key)

    def stack(parts, suffix):
        experts = [torch.cat([weights[f"{i}.{part}_proj.{suffix}"] for part in parts])
                   for i in range(128)]
        return torch.stack(experts).cuda()

    gate, down = ("gate", "up"), ("down",)
    return (stack(gate, "weight"), stack(down, "weight"),
            stack(gate, "weight_scale").float(), stack(down, "weight_scale").float())


def digest(*tensors):
    result = hashlib.sha256()
    for tensor in tensors:
        result.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return result.hexdigest()


def check(checkpoint):
    w1, w2, scale1, scale2 = layer_weights(checkpoint)
    config = FusedMoEConfig(
        num_experts=128, experts_per_token=8, hidden_dim=2048, intermediate_size=768,
        num_local_experts=128, num_logical_experts=128,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(), activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16, device="cuda", routing_method=RoutingMethodType.TopK, max_num_tokens=512,
    )
    quant = fp8_w8a8_moe_quant_config(w1_scale=scale1, w2_scale=scale2,
                                      per_act_token_quant=True, per_out_ch_quant=True)
    expert = TritonExperts(config, quant)
    if not expert.welm_direct:
        raise RuntimeError("Set VLLM_WELM_DIRECT_MOE=1 and use the restored vLLM")
    w1 = vertical_runtime.canonical_weight(w1)
    vertical_runtime.prepare(w2)
    vertical_runtime.bind_gate_scales(w1.data_ptr(), scale1)
    vertical_runtime.bind_down_channel(w2, scale2)
    channel_table = vertical_runtime.down_channel_buffers[w2.data_ptr()]
    prediction = torch.tensor(next_gate_runtime.slot_values[0], device="cuda", dtype=torch.int16)

    with (ROOT / "validation/reference_outputs.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    total = 0
    for ref in cases:
        m, real, mode = int(ref["step_or_rows"]), int(ref["real"]), ref["case"]
        next_gate_runtime.successor.clear()
        next_gate_runtime.conditional_tables.clear()
        if mode.startswith("successor"):
            next_gate_runtime.successor[w1.data_ptr()] = w1.data_ptr()
        if mode == "successor_with_table":
            next_gate_runtime.conditional_tables[w1.data_ptr()] = prediction
        vertical_runtime.down_channel_buffers[w2.data_ptr()] = channel_table
        if mode == "without_scale":
            del vertical_runtime.down_channel_buffers[w2.data_ptr()]

        rng = np.random.default_rng(724 + m)
        x = torch.from_numpy(rng.standard_normal((m, 2048), dtype=np.float32)).cuda().bfloat16()
        x, scale = moe_kernel_quantize_input(x, None, expert.quant_dtype, True, None)
        ids = np.stack([rng.choice(128, 8, replace=False) for _ in range(m)]).astype(np.int32)
        ids = torch.from_numpy(ids).cuda()
        probs = rng.random((m, 8), dtype=np.float32)
        probs = torch.from_numpy(probs / probs.sum(1, keepdims=True)).cuda()
        limit = torch.tensor([real], device="cuda", dtype=torch.int32)
        if digest(x, scale, ids, probs, limit) != ref["inputs"]:
            raise ValueError(f"Input hash mismatch at {m} rows, {mode}")
        sample_row_count.rows = limit
        tmp = torch.zeros(m, 8, 2048, dtype=torch.bfloat16, device="cuda")
        out = torch.full((m, 2048), float("nan"), dtype=torch.bfloat16, device="cuda")
        expert.apply(output=out, hidden_states=x, w1=w1, w2=w2, topk_weights=probs, topk_ids=ids,
                     activation=MoEActivation.SILU, global_num_experts=128, expert_map=None,
                     a1q_scale=scale, a2_scale=None, workspace13=torch.zeros_like(tmp), workspace2=tmp,
                     expert_tokens_meta=None, apply_router_weight_on_input=False)
        if digest(out[:real]) != ref["forward_output"]:
            raise ValueError(f"Output hash mismatch at {m} rows, {mode}")
        total += out[:real].numel()
        print(f"PASS  rows={m} real={real} branch={mode}", flush=True)
    print(f"Verified {len(cases)} cases and {total:,} BF16 output elements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    with torch.inference_mode():
        check(parser.parse_args().checkpoint)
