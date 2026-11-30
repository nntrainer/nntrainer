# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file semantic_capabilities.py
# @brief Semantic-level nntrainer capabilities, separate from the op table.
# @author prachi-t17 <prachi.t@samsung.com>

"""
Semantic-level nntrainer capabilities, separate from the primitive
op_table (api.compatibility.op_table).

op_table answers "does nntrainer have a layer for this exact torch
module class". This answers a different question: "does nntrainer's
mha_core / reshaped_rms_norm / gated-MLP lowering path support this
architectural *feature*". A model can be 100% supported here despite
its raw module tree containing classes op_table has never heard of
(Qwen3RotaryEmbedding, Qwen3RMSNorm, ...) -- those get fused into
mha_core / reshaped_rms_norm by the lowering stage rather than mapped
1:1, so judging them against op_table would report a false gap.
"""
from api.semantic.model import CausalLMIR


def describe(model_ir: CausalLMIR) -> dict:
    """Human-readable per-feature support report for the compatibility
    panel, e.g. {"attention": {"gqa": "supported", "qk_norm": "custom
    registered layer", "kv_cache": "host managed"}, ...}."""
    if not model_ir.decoder_layers:
        return {}

    # A hybrid model's layers are of two kinds: describe the first of each.
    layer = next((l for l in model_ir.decoder_layers if l.attention is not None), None)
    conv_layer = next((l for l in model_ir.decoder_layers if l.conv is not None), None)
    report = {}
    if layer is not None:
        report.update(_attention(layer))
    if conv_layer is not None:
        conv = conv_layer.conv
        kinds = [l.kind for l in model_ir.decoder_layers]
        report["short_convolution"] = {
            "layers": f"{kinds.count('conv')} of {len(kinds)} (the others are attention)",
            "causal_conv1d": (
                f"custom registered layer (causal_conv1d, kernel {conv.kernel_size}, depthwise)"
            ),
            "conv_state": f"the last {conv.kernel_size - 1} tokens, kept inside the layer",
            "gating": "custom registered layer (custom_multiply: B * x before, C * conv after)",
        }
        layer = layer or conv_layer
    report["normalization"] = {
        "input_norm": layer.input_norm.norm_type,
        "post_attention_norm": layer.post_attention_norm.norm_type,
    }
    report["mlp"] = {
        "gated": "supported (SwiGLU-style gate * up)" if layer.mlp.gated else "not gated",
        "activation": layer.mlp.activation,
    }
    return report


def _attention(layer) -> dict:
    attn = layer.attention
    return {
        "attention": {
            "multi_head_attention": "supported by mha_core",
            "grouped_query_attention": (
                "supported (num_heads_kv != num_heads)"
                if attn.num_kv_heads != attn.num_heads
                else "not used by this model"
            ),
            "rope": "supported by mha_core" if attn.rope_theta else "not used by this model",
            "kv_cache": "host managed",
            "sliding_window": (
                f"supported (window={attn.sliding_window})"
                if attn.sliding_window
                else "not used by this model"
            ),
            "qk_norm": (
                "custom registered layer (reshaped_rms_norm)"
                if (attn.q_norm or attn.k_norm)
                else "not used by this model"
            ),
        },
    }
