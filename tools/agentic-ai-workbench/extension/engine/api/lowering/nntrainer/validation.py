# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file validation.py
# @brief Validates the lowered nntrainer graph before it reaches the C++ generator.
# @author prachi-t17 <prachi.t@samsung.com>

"""
Validates the lowered nntrainer graph before it reaches the C++
generator. Each decoder layer's checks are independent of every other
layer's -- validating layer 7 needs nothing from layer 3 -- so they
run concurrently on a thread pool instead of a plain for-loop. Results
are collected via `executor.map`, which preserves input order, so
diagnostics come back in layer order without needing a lock: each
worker only ever reads its own layer's nodes and returns a list, it
never touches shared mutable state.

Fails (returns ok=False) rather than letting the C++ generator emit
TODO-filled code silently -- catching a structurally broken graph here
is much cheaper than debugging wrong-but-compiling C++ later.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from api.graph.graph import Graph
from api.semantic.model import CausalLMIR

_MAX_WORKERS = 8


@dataclass
class Diagnostic:
    """One validation finding (error or warning), with its decoder layer."""
    severity: str  # "error" | "warning"
    layer_index: int | None
    message: str

    def to_dict(self) -> dict:
        """The finding as JSON-ready data."""
        return {"severity": self.severity, "layer_index": self.layer_index, "message": self.message}


class ValidationResult:
    """All findings of one validation run."""
    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics

    @property
    def passed(self) -> bool:
        """True when no finding is an error."""
        return not any(d.severity == "error" for d in self.diagnostics)

    def to_dict(self) -> dict:
        """The result as JSON-ready data."""
        return {"ok": self.passed, "diagnostics": [d.to_dict() for d in self.diagnostics]}


def _nodes_by_group(graph: Graph, group_id: str):
    return [n for n in graph.get_nodes() if n.group_id == group_id]


def _validate_gated_mlp(nodes, layer_index: int) -> list[Diagnostic]:
    if not any(n.template_id.endswith(".gate") for n in nodes):
        return []
    gate = [n for n in nodes if n.template_id.endswith(".gate")]
    up_proj = [n for n in nodes if n.template_id.endswith(".up")]
    mul = [n for n in nodes if n.node_type == "multiply"]
    if gate and up_proj and mul:
        return []
    return [Diagnostic(
        "error", layer_index,
        f"decoder layer {layer_index}: gated MLP missing gate/up/multiply branch",
    )]


def _validate_conv_layer(graph: Graph, layer_index: int) -> list[Diagnostic]:
    """A short-convolution layer (LFM2): in_proj -> split -> B*x -> causal_conv1d
    -> C*conv -> out_proj, two residual adds and two norms."""
    nodes = _nodes_by_group(graph, f"decoder_{layer_index}")
    by_tag = {n.template_id.rsplit(".", 1)[-1]: n for n in nodes}
    diags: list[Diagnostic] = []

    def error(message):
        diags.append(Diagnostic("error", layer_index, f"decoder layer {layer_index}: {message}"))

    for tag, what in (("input_norm", "input norm"), ("in_proj", "conv input projection"),
                      ("split", "split into B, C and x"), ("bx_mul", "B * x multiply"),
                      ("conv", "causal_conv1d"), ("cy_mul", "C * conv multiply"),
                      ("out_proj", "conv output projection"), ("ffn_norm", "feed-forward norm")):
        if tag not in by_tag:
            error(f"conv layer missing {what}")
    if not diags:
        chain = [("in_proj", "split"), ("split", "bx_mul"), ("bx_mul", "conv"),
                 ("split", "cy_mul"), ("conv", "cy_mul"), ("cy_mul", "out_proj")]
        for src, dst in chain:
            if by_tag[src].id not in by_tag[dst].inputs:
                error(f"conv layer: {src} must feed {dst}")
    adds = [n for n in nodes if n.node_type == "addition"]
    if len(adds) != 2:
        error(f"has {len(adds)} residual add(s), expected 2")
    return diags + _validate_gated_mlp(nodes, layer_index)


# pylint: disable-next=too-many-locals
def _validate_layer(graph: Graph, layer_index: int, kind: str = "attention") -> list[Diagnostic]:
    if kind == "conv":
        return _validate_conv_layer(graph, layer_index)
    group_id = f"decoder_{layer_index}"
    nodes = _nodes_by_group(graph, group_id)
    by_type = {}
    for node in nodes:
        by_type.setdefault(node.node_type, []).append(node)
    diags: list[Diagnostic] = []

    def require(node_type, what):
        if node_type not in by_type:
            diags.append(
                Diagnostic("error", layer_index, f"decoder layer {layer_index} missing {what}")
            )

    require("fully_connected", "linear projection(s)")
    require("mha_core", "attention core")
    require("addition", "residual add(s)")

    wq_nodes = [n for n in nodes if n.template_id.endswith(".wq")]
    wk_nodes = [n for n in nodes if n.template_id.endswith(".wk")]
    wv_nodes = [n for n in nodes if n.template_id.endswith(".wv")]
    if wq_nodes and wk_nodes and wv_nodes:
        q_in, k_in, v_in = wq_nodes[0].inputs, wk_nodes[0].inputs, wv_nodes[0].inputs
        if q_in != k_in or k_in != v_in:
            diags.append(Diagnostic(
                "error", layer_index,
                f"decoder layer {layer_index}: Q, K and V projections must share the same input",
            ))
    else:
        diags.append(
            Diagnostic("error", layer_index, f"decoder layer {layer_index} missing Q/K/V branches")
        )

    residual_adds = [n for n in nodes if n.node_type == "addition"]
    if len(residual_adds) != 2:
        diags.append(Diagnostic(
            "error", layer_index,
            f"decoder layer {layer_index} has {len(residual_adds)} residual add(s), expected 2",
        ))

    norms = [n for n in nodes if n.node_type in ("rms_norm", "reshaped_rms_norm")]
    input_norms = [n for n in norms if n.template_id.endswith(".input_norm")]
    post_norms = [n for n in norms if n.template_id.endswith(".post_attention_norm")]
    if not input_norms:
        diags.append(
            Diagnostic("error", layer_index, f"decoder layer {layer_index} missing input norm")
        )
    if not post_norms:
        diags.append(
            Diagnostic(
                "error", layer_index, f"decoder layer {layer_index} missing post-attention norm"
            )
        )

    wo_nodes = [n for n in nodes if n.template_id.endswith(".wo")]
    if not wo_nodes:
        diags.append(
            Diagnostic(
                "error",
                layer_index,
                f"decoder layer {layer_index} missing attention output projection",
            )
        )

    return diags + _validate_gated_mlp(nodes, layer_index)


def _validate_acyclic(graph: Graph) -> list[Diagnostic]:
    """Excludes host_managed (KV-cache) edges, which are explicitly
    stateful across timesteps and not part of the single-pass DAG."""
    adjacency = {n.id: [] for n in graph.get_nodes()}
    for edge in graph.get_edges():
        src_node = graph.get_node(edge.source)
        if src_node and src_node.status == "host_managed":
            continue
        adjacency.setdefault(edge.source, []).append(edge.target)

    visiting, visited = set(), set()

    def dfs(node_id):
        if node_id in visited:
            return False
        if node_id in visiting:
            return True
        visiting.add(node_id)
        for nxt in adjacency.get(node_id, []):
            if dfs(nxt):
                return True
        visiting.discard(node_id)
        visited.add(node_id)
        return False

    for node in graph.get_nodes():
        if dfs(node.id):
            return [
                Diagnostic("error", None, "target graph contains a cycle outside of KV-cache edges")
            ]
    return []


def validate(graph: Graph, model_ir: CausalLMIR) -> ValidationResult:
    """Check the lowered graph against the IR before any C++ is generated."""
    diagnostics: list[Diagnostic] = []

    if not model_ir.decoder_layers:
        diagnostics.append(Diagnostic("error", None, "model has no decoder layers"))
    else:
        with ThreadPoolExecutor(
            max_workers=min(_MAX_WORKERS, len(model_ir.decoder_layers)),
            thread_name_prefix="nntrainer-validate-layer",
        ) as pool:
            kinds = [layer.kind for layer in model_ir.decoder_layers]
            per_layer = pool.map(
                lambda i: _validate_layer(graph, i, kinds[i]), range(len(model_ir.decoder_layers))
            )
            for layer_diags in per_layer:
                diagnostics.extend(layer_diags)

    if not any(n.template_id == "final.final_norm" for n in graph.get_nodes()):
        diagnostics.append(Diagnostic("error", None, "missing final norm"))
    if not any(n.semantic_type == "lm_head" for n in graph.get_nodes()):
        diagnostics.append(Diagnostic("error", None, "missing lm head"))

    diagnostics.extend(_validate_acyclic(graph))

    unsupported = [n for n in graph.get_nodes() if n.status == "unsupported"]
    for bad_node in unsupported:
        diagnostics.append(
            Diagnostic("error", None, f"unsupported node reached target graph: {bad_node.name}")
        )

    return ValidationResult(diagnostics)
