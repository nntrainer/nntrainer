# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file lfm2.py
# @brief LFM2 adapter -- a hybrid of short-convolution and attention layers.
# @author prachi-t17 <prachi.t@samsung.com>

"""
LFM2 adapter (Liquid AI's LFM2 and LFM2.5, `model_type` "lfm2").

LFM2's decoder layers are of two kinds, listed in config.layer_types (Hugging
Face derives that list from full_attn_idxs when a config has only those):
  * "conv": RMSNorm (operator_norm) -> a gated short convolution (conv.in_proj
    makes B, C and x; B * x goes through a depthwise causal convolution over
    the last conv_L_cache tokens; that times C goes through conv.out_proj) ->
    residual add;
  * "full_attention": RMSNorm (operator_norm) -> grouped-query attention with
    a per-head RMSNorm on Q and K (q_layernorm / k_layernorm, as in Qwen3) and
    RoPE -> self_attn.out_proj -> residual add.
Both then go RMSNorm (ffn_norm) -> SwiGLU feed-forward (w1 gate, w3 up, w2
down) -> residual add. The final norm is model.embedding_norm, and the
output head shares the embedding.
"""
from __future__ import annotations

from typing import Any

from api.adapters.base import ArchitectureAdapter
from api.adapters.llama_family import linear_projection, rms_norm_ir, rope_theta
from api.semantic.model import AttentionIR, CausalLMIR, DecoderLayerIR, MLPIR, ShortConvIR


class Lfm2Adapter(ArchitectureAdapter):
    """Adapter for LFM2 models (short-convolution and attention layers)."""
    model_types = ("lfm2",)

    def build_semantic_ir(self, config: Any, model: Any) -> CausalLMIR:
        hidden = int(config.hidden_size)
        eps = float(getattr(config, "norm_eps", 1e-5))
        layers = []
        for index, decoder in enumerate(model.layers):
            prefix = f"model.layers.{index}"
            conv = getattr(decoder, "conv", None)
            layers.append(
                DecoderLayerIR(
                    index=index,
                    input_norm=rms_norm_ir(
                        f"{prefix}.operator_norm", decoder.operator_norm, hidden, eps
                    ),
                    attention=(
                        None
                        if conv is not None
                        else self._attention(index, decoder.self_attn, config, hidden, eps)
                    ),
                    post_attention_norm=rms_norm_ir(
                        f"{prefix}.ffn_norm", decoder.ffn_norm, hidden, eps
                    ),
                    mlp=self._mlp(index, decoder.feed_forward),
                    conv=self._conv(index, conv, config) if conv is not None else None,
                )
            )
        return CausalLMIR(
            architecture=getattr(config, "model_type", "lfm2"),
            hidden_size=hidden,
            vocab_size=int(getattr(config, "vocab_size", 0)),
            num_layers=int(getattr(config, "num_hidden_layers", len(layers))),
            embedding_name="model.embed_tokens",
            decoder_layers=layers,
            final_norm=rms_norm_ir("model.embedding_norm", model.embedding_norm, hidden, eps),
            lm_head_name="lm_head",
            tied_embeddings=bool(getattr(config, "tie_word_embeddings", True)),
        )

    @staticmethod
    def _attention(index, attn, config, hidden, eps) -> AttentionIR:
        prefix = f"model.layers.{index}.self_attn"
        heads = int(config.num_attention_heads)
        kv_heads = int(getattr(config, "num_key_value_heads", None) or heads)
        head_dim = int(
            getattr(attn, "head_dim", None) or getattr(config, "head_dim", None) or hidden // heads
        )
        return AttentionIR(
            source_name=prefix,
            q_proj=linear_projection(f"{prefix}.q_proj", attn.q_proj),
            k_proj=linear_projection(f"{prefix}.k_proj", attn.k_proj),
            v_proj=linear_projection(f"{prefix}.v_proj", attn.v_proj),
            o_proj=linear_projection(f"{prefix}.out_proj", attn.out_proj),
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            # Per head, on the reshaped projection (nntrainer's reshaped_rms_norm).
            q_norm=rms_norm_ir(
                f"{prefix}.q_layernorm", attn.q_layernorm, head_dim, eps, reshaped=True
            ),
            k_norm=rms_norm_ir(
                f"{prefix}.k_layernorm", attn.k_layernorm, head_dim, eps, reshaped=True
            ),
            rope_theta=rope_theta(config),
            max_position_embeddings=getattr(config, "max_position_embeddings", None),
            sliding_window=None,
            causal=True,
            use_kv_cache=True,
        )

    @staticmethod
    def _conv(index, conv, config) -> ShortConvIR:
        prefix = f"model.layers.{index}.conv"
        layer = conv.conv  # nn.Conv1d, depthwise: weight [channels, 1, kernel]
        weight = getattr(layer, "weight", None)
        channels = getattr(layer, "out_channels", None) or (
            int(weight.shape[0]) if weight is not None else 0
        )
        kernel = getattr(layer, "kernel_size", None)
        if isinstance(kernel, (tuple, list)):
            kernel = kernel[0] if kernel else None
        if not kernel and weight is not None:
            kernel = int(weight.shape[-1])
        return ShortConvIR(
            source_name=prefix,
            in_proj=linear_projection(f"{prefix}.in_proj", conv.in_proj),
            out_proj=linear_projection(f"{prefix}.out_proj", conv.out_proj),
            channels=int(channels),
            kernel_size=int(kernel or getattr(config, "conv_L_cache", 3)),
            bias=getattr(layer, "bias", None) is not None,
            conv_weight_name=f"{prefix}.conv.weight",
        )

    @staticmethod
    def _mlp(index, mlp) -> MLPIR:
        prefix = f"model.layers.{index}.feed_forward"
        return MLPIR(
            source_name=prefix,
            up_proj=linear_projection(f"{prefix}.w3", mlp.w3),
            down_proj=linear_projection(f"{prefix}.w2", mlp.w2),
            activation="silu",
            gated=True,
            gate_proj=linear_projection(f"{prefix}.w1", mlp.w1),
        )
