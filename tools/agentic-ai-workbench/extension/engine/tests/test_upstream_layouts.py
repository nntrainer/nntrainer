# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_upstream_layouts.py
# @brief Tests for reading both the older and the newer Applications/CausalLM layout.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time (some only after installing stand-ins), which pylint
# cannot follow when it checks this file on its own.
# pylint: disable=protected-access,import-error,wrong-import-position,import-outside-toplevel

"""
The workbench reads upstream's Applications/CausalLM as it is in the checkout,
which may be older or newer than the workbench. Newer upstream:
  * registers every model in models/model_registry.cpp (main.cpp calls
    registerAllModels()) instead of in main.cpp;
  * has GPU variants of layers that declare the same layer type
    (rms_norm_gpu.h next to rms_norm.h);
  * passes new layer properties (`engine` on every layer, mha_core's
    use_gemm_attention, ...), some through a named vector;
  * moved lm_head and tie_word_embeddings into nntrainer itself.
Synthetic inputs here cover both layouts whatever the checkout is.
Standard library only.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

_ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ENGINE_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_checklist as tc  # noqa: E402  (captured bank)
import test_codegen as tg  # noqa: E402  (a Qwen3 spec and its files)
from knowledge import capture_causallm as cc  # noqa: E402
from knowledge.causallm_kb import allowed_props  # noqa: E402
from knowledge.codegen_validator import _call_properties, validate  # noqa: E402

_TMP = tempfile.mkdtemp(prefix="layouts_test_")
atexit.register(lambda: shutil.rmtree(_TMP, ignore_errors=True))

REGISTER = '''Factory::Instance().registerModel(
    "{arch}", [](json cfg, json generation_cfg, json nntr_cfg) {{
      return std::make_unique<causallm::{cls}>(cfg, generation_cfg, nntr_cfg);
    }});
'''


def _causallm(main_cpp: str, registry_cpp: str = "") -> Path:
    root = Path(tempfile.mkdtemp(dir=_TMP)) / "CausalLM"
    (root / "models").mkdir(parents=True)
    (root / "main.cpp").write_text(main_cpp, encoding="utf-8")
    if registry_cpp:
        (root / "models" / "model_registry.cpp").write_text(registry_cpp, encoding="utf-8")
    return root


def test_registrations_are_read_from_main_cpp_in_older_checkouts():
    """Older upstream registers the models in main.cpp."""
    root = _causallm(REGISTER.format(arch="Qwen3ForCausalLM", cls="Qwen3CausalLM"))
    assert cc._registrations(root) == {"Qwen3ForCausalLM": "Qwen3CausalLM"}


def test_registrations_are_read_from_model_registry_in_newer_checkouts():
    """Newer upstream's main.cpp only calls registerAllModels()."""
    registry = "void registerAllModels() {\n" + "".join(
        REGISTER.format(arch=a, cls=c)
        for a, c in (("Qwen3ForCausalLM", "Qwen3CausalLM"), ("Lfm2ForCausalLM", "Lfm2CausalLM"))
    ) + "}\n"
    root = _causallm("int main() { causallm::registerAllModels(); }\n", registry)
    assert cc._registrations(root) == {
        "Qwen3ForCausalLM": "Qwen3CausalLM",
        "Lfm2ForCausalLM": "Lfm2CausalLM",
    }


def test_the_captured_bank_knows_which_classes_are_registered():
    """Whatever the layout, the reference-tested models are verified."""
    bank = tc._captured_bank()
    assert bank.get("model:qwen3")["status"] == "verified"
    regs = bank.get("model:qwen3")["evidence"]["registered_architectures"]
    assert regs.get("Qwen3ForCausalLM") == "Qwen3CausalLM"


def test_a_layer_variant_of_the_same_type_gets_its_own_id():
    """rms_norm_gpu declares rms_norm too; it does not overwrite layer:rms_norm."""
    stems = {
        "layers/rms_norm": {"layers/rms_norm.h": ""},
        "layers/rms_norm_gpu": {"layers/rms_norm_gpu.h": ""},
        "layers/tie_word_embedding": {"layers/tie_word_embedding.h": ""},
        "models/qwen3_moe/qwen_moe_layer": {"models/qwen3_moe/qwen_moe_layer.h": ""},
        "layers/two_types": {"layers/two_types.h": ""},
    }
    types = {"layers/rms_norm.h": ["rms_norm"], "layers/rms_norm_gpu.h": ["rms_norm"],
             "layers/tie_word_embedding.h": ["tie_word_embeddings"],
             "models/qwen3_moe/qwen_moe_layer.h": ["qwen_moe"],
             "layers/two_types.h": ["a_type", "b_type"]}
    assert cc._layer_ids(stems, types) == {
        "layers/rms_norm": "layer:rms_norm",
        "layers/rms_norm_gpu": "layer:rms_norm_gpu",
        "layers/tie_word_embedding": "layer:tie_word_embeddings",
        "models/qwen3_moe/qwen_moe_layer": "layer:qwen_moe",
        "layers/two_types": "layer:two_types",
    }


def test_capturing_twice_changes_nothing():
    """No two bank entries share an id, so capture is repeatable."""
    bank = tc._bank_copy()
    again = cc.capture(cc.find_nntrainer_root(), bank)
    assert set(again["writes"]) == {"unchanged"}, again["writes"]


HEADER = '''
namespace props {
class UseGemmAttention : public nntrainer::Property<bool> {
public:
  static constexpr const char *key =
    "use_gemm_attention";
};
class FeatureSize : public nntrainer::PositiveIntegerProperty {
public:
  static constexpr const char *key = "feature_size";
};
} // namespace props
class MyLayer : public nntrainer::LayerImpl {
private:
  std::tuple<props::UseGemmAttention, nntrainer::props::Epsilon,
             props::FeatureSize>
    my_props;
  std::tuple<int, float> not_properties;
};
'''


def test_layer_properties_are_read_from_the_header():
    """The props classes of a layer's std::tuple, resolved to their keys."""
    keys = cc.property_keys(HEADER)
    assert keys == {"UseGemmAttention": "use_gemm_attention", "FeatureSize": "feature_size"}
    keys["Epsilon"] = "Epsilon"          # nntrainer's own; keys are matched without case
    assert cc.layer_properties(HEADER, keys) == ["epsilon", "feature_size", "use_gemm_attention"]


def test_the_captured_layers_carry_their_header_properties():
    """mha_core and rms_norm in the bank list what their headers declare."""
    bank = tc._captured_bank()
    mha = set(bank.get("layer:mha_core")["evidence"]["properties"])
    assert {"num_heads", "num_heads_kv", "max_timestep", "rope_theta", "is_causal"} <= mha
    assert "epsilon" in bank.get("layer:rms_norm")["evidence"]["properties"]


def test_engine_is_a_property_of_every_layer():
    """Newer upstream passes withKey("engine", causallm_engine()) to every layer."""
    assert "engine" in allowed_props("fully_connected") and "engine" in allowed_props("mha_core")


def test_properties_given_through_a_named_vector_are_checked():
    """std::vector<std::string> q_norm_params = {...}; createLayer("...", q_norm_params)."""
    text = (
        'std::vector<std::string> q_norm_params = {\n  withKey("name", "q"),\n'
        '  withKey("epsilon", "1e-6")};\nLayerHandle q(createLayer("rms_norm", q_norm_params));\n'
    )
    call = text[text.index('createLayer("rms_norm"'):text.index("));") + 1]
    assert _call_properties(call, text) == ["name", "epsilon"]
    assert _call_properties('createLayer("rms_norm", elsewhere)', text) is None
    inline = 'createLayer("fully_connected", {withKey("name", "x"), withKey("unit", 3)})'
    assert _call_properties(inline, inline) == ["name", "unit"]


def test_a_layer_nntrainer_registers_itself_needs_no_registration():
    """tie_word_embeddings moved into nntrainer: the model need not register it."""
    bank = tc._captured_bank()
    spec, files = tg._spec_and_files(bank)
    spec.known_layer_types = [t for t in spec.known_layer_types if t != "tie_word_embeddings"]
    spec.core_layer_types = sorted(set(spec.core_layer_types) | {"tie_word_embeddings"})
    files["qwen3_workbench_causallm.cpp"] += (
        '\nvoid helper() { auto t = createLayer("tie_word_embeddings", {withKey("name", "t")}); }\n'
    )
    errors = validate(files, spec, bank).errors
    assert not any("TieWordEmbedding is not registered" in e for e in errors), errors
