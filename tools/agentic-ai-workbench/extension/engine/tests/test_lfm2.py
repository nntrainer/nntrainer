# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file test_lfm2.py
# @brief Tests for LFM2 support: converter, configs, fixture, bank rules and graphs.
# @author prachi-t17 <prachi.t@samsung.com>

# Tests call private helpers and import the engine from the folder that run_all.py
# puts on sys.path at run time (some only after installing stand-ins), which pylint
# cannot follow when it checks this file on its own.
# pylint: disable=protected-access,import-error,wrong-import-position,import-outside-toplevel

"""
LFM2 (Liquid AI's convolution + attention hybrid) end to end, without torch,
transformers or the network:
  * the whole-model copy gets a weight converter written by Claude (a
    stand-in LLM here), checked, retried, regenerated and re-checked;
  * the config keys Hugging Face derives (layer_types, tie_word_embeddings)
    are written for upstream's C++, in res/config.json and in a run's folder;
  * Verify's tiny fixture shrinks LFM2's own size keys;
  * the code bank counts a reference test as verification only when its
    fixture was made with transformers, and keeps the workbench's own proof;
  * the semantic adapter, the lowering, the validation, the two graph panes
    and the old C++ step handle the hybrid layers.
The last tests use torch and a transformers that knows LFM2 (4.54+) when they
are installed, and do nothing without them (as in CI).
"""
import atexit
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ENGINE_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_checklist as tc  # noqa: E402  (captured bank, temporary banks)
from agents import cpp_generator_agent, graph_views, nntrainer_lowering  # noqa: E402
from agents.causallm_codegen import capture_reason  # noqa: E402
from api.adapters import registry  # noqa: E402
from api.adapters.lfm2 import Lfm2Adapter  # noqa: E402
from api.compatibility.semantic_capabilities import describe  # noqa: E402
from api.lowering.nntrainer.lowerer import NNTrainerLowerer  # noqa: E402
from api.lowering.nntrainer.validation import validate as validate_graph  # noqa: E402
from api.semantic.model import CausalLMIR  # noqa: E402
from knowledge import checklist as ck  # noqa: E402
from knowledge import codegen as cg  # noqa: E402
from knowledge import run_model as rm  # noqa: E402
from knowledge import verify_fixture as vf  # noqa: E402
from knowledge.capture_causallm import (  # noqa: E402
    CAPTURE_RULES,
    capture,
    find_nntrainer_root,
    keep_workbench_verification,
)

_TMP = tempfile.mkdtemp(prefix="lfm2_test_")
atexit.register(lambda: shutil.rmtree(_TMP, ignore_errors=True))

#: LiquidAI/LFM2-350M's config.json (only full_attn_idxs; no layer_types, no
#: intermediate_size and no tie key).
LFM2_350M = {
    "architectures": ["Lfm2ForCausalLM"],
    "block_auto_adjust_ff_dim": True,
    "block_dim": 1024,
    "block_ff_dim": 6656,
    "block_ffn_dim_multiplier": 1.0,
    "block_mlp_init_scale": 1.0,
    "block_multiple_of": 256,
    "block_norm_eps": 1e-05,
    "block_out_init_scale": 1.0,
    "block_use_swiglu": True,
    "block_use_xavier_init": True,
    "bos_token_id": 1,
    "conv_L_cache": 3,
    "conv_bias": False,
    "conv_dim": 1024,
    "conv_dim_out": 1024,
    "conv_use_xavier_init": True,
    "eos_token_id": 7,
    "full_attn_idxs": [2, 5, 8, 10, 12, 14],
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "max_position_embeddings": 128000,
    "model_type": "lfm2",
    "norm_eps": 1e-05,
    "num_attention_heads": 16,
    "num_heads": 16,
    "num_hidden_layers": 16,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "rope_theta": 1000000.0,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.54.0.dev0",
    "use_cache": True,
    "use_pos_enc": True,
    "vocab_size": 65536,
}
ATTN_350M = [2, 5, 8, 10, 12, 14]

#: A converter as Claude might write it (the stand-in LLM's reply).
CONVERTER_OK = '''"""LFM2 weight converter."""
import numpy as np


def _save(file, tensor, transpose=False):
    arr = tensor.detach().cpu().float().numpy()
    np.ascontiguousarray(arr.T if transpose else arr).tofile(file)


def save_lfm2_for_nntrainer(params, config, dtype, file):
    """The weights in the order Lfm2CausalLM creates its layers."""
    _save(file, params["model.embed_tokens.weight"])
    for i, kind in enumerate(config.layer_types):
        prefix = f"model.layers.{i}."
        _save(file, params[prefix + "operator_norm.weight"])
        if kind == "conv":
            _save(file, params[prefix + "conv.in_proj.weight"], transpose=True)
            _save(file, params[prefix + "conv.conv.weight"][:, 0, :].flip(-1).T)
            _save(file, params[prefix + "conv.out_proj.weight"], transpose=True)
        else:
            _save(file, params[prefix + "self_attn.q_proj.weight"], transpose=True)
            _save(file, params[prefix + "self_attn.q_layernorm.weight"])
            _save(file, params[prefix + "self_attn.k_proj.weight"], transpose=True)
            _save(file, params[prefix + "self_attn.k_layernorm.weight"])
            _save(file, params[prefix + "self_attn.v_proj.weight"], transpose=True)
            _save(file, params[prefix + "self_attn.out_proj.weight"], transpose=True)
        _save(file, params[prefix + "ffn_norm.weight"])
        for name in ("w3", "w1", "w2"):
            _save(file, params[prefix + f"feed_forward.{name}.weight"], transpose=True)
    _save(file, params["model.embedding_norm.weight"])
'''


def fake_llm(*replies):
    """A stand-in for Claude: answers with `replies` in turn; llm.calls records
    every (system, user)."""
    queue = list(replies)

    def llm(system, user):
        llm.calls.append((system, user))
        return queue.pop(0) if queue else ""

    llm.calls = []
    return llm


def _reply(code):
    return f"<<<FILE: weight_converter.py>>>\n{code}<<<END FILE>>>"


def _out():
    return tempfile.mkdtemp(dir=_TMP)


def _quiet(func):
    """Run func with the event bus's stdout captured; (result, events)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = func()
    return result, [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith("{")]


# ------------------------------------------------------------ a tiny LFM2
KINDS = ("conv", "conv", "full_attention", "conv")
HID, HEADS, KV, FFN, VOCAB = 64, 4, 2, 256, 100
HEAD_DIM = HID // HEADS


def _config(kinds=KINDS):
    return {
        "architectures": ["Lfm2ForCausalLM"], "model_type": "lfm2", "hidden_size": HID,
        "num_hidden_layers": len(kinds), "num_attention_heads": HEADS,
        "num_key_value_heads": KV, "vocab_size": VOCAB, "conv_L_cache": 3, "conv_bias": False,
        "conv_dim": HID, "block_ff_dim": FFN, "block_auto_adjust_ff_dim": True,
        "block_multiple_of": 256, "norm_eps": 1e-5, "rope_theta": 1e6,
        "max_position_embeddings": 128,
        "full_attn_idxs": [i for i, kind in enumerate(kinds) if kind != "conv"],
    }


def _tensors(kinds=KINDS):
    out = {"model.embed_tokens.weight": [VOCAB, HID], "model.embedding_norm.weight": [HID]}
    for i, kind in enumerate(kinds):
        pre = f"model.layers.{i}."
        out.update({pre + "operator_norm.weight": [HID], pre + "ffn_norm.weight": [HID],
                    pre + "feed_forward.w1.weight": [FFN, HID],
                    pre + "feed_forward.w3.weight": [FFN, HID],
                    pre + "feed_forward.w2.weight": [HID, FFN]})
        if kind == "conv":
            out.update({pre + "conv.in_proj.weight": [3 * HID, HID],
                        pre + "conv.conv.weight": [HID, 1, 3],
                        pre + "conv.out_proj.weight": [HID, HID]})
        else:
            out.update({pre + "self_attn.q_proj.weight": [HID, HID],
                        pre + "self_attn.k_proj.weight": [KV * HEAD_DIM, HID],
                        pre + "self_attn.v_proj.weight": [KV * HEAD_DIM, HID],
                        pre + "self_attn.out_proj.weight": [HID, HID],
                        pre + "self_attn.q_layernorm.weight": [HEAD_DIM],
                        pre + "self_attn.k_layernorm.weight": [HEAD_DIM]})
    return out


def _facts():
    return ck.make_facts("LiquidAI/LFM2-test", _config(), _tensors(), "test tensors")


def _generate(bank, llm):
    return cg.generate(_facts(), bank, llm, out_root=_out(), raw_config=_config(),
                       model_id="LiquidAI/LFM2-test", log=lambda m: None)


# ----------------------------------------------------- config for upstream
def test_config_for_upstream_writes_the_keys_hf_derives():
    """LFM2-350M: layer_types from full_attn_idxs and tie_word_embeddings (HF's default)."""
    cfg, changed = cg.config_for_upstream(LFM2_350M)
    assert cfg["layer_types"] == [
        "full_attention" if i in ATTN_350M else "conv" for i in range(16)
    ]
    assert cfg["tie_word_embeddings"] is True and "full_attn_idxs" not in cfg
    assert changed == ["layer_types (from full_attn_idxs)", "tie_word_embeddings"]
    assert LFM2_350M["full_attn_idxs"] == ATTN_350M          # the input is not changed
    assert cg.config_for_upstream(cfg) == (cfg, [])         # nothing left to add


def test_config_for_upstream_reads_tie_embedding_and_leaves_other_models_alone():
    """LFM2.5's tie_embedding becomes tie_word_embeddings; a Qwen config is untouched."""
    lfm25 = dict(LFM2_350M, layer_types=["conv"] * 16, tie_embedding=False)
    del lfm25["full_attn_idxs"]
    cfg, changed = cg.config_for_upstream(lfm25)
    assert cfg["tie_word_embeddings"] is False and "tie_embedding" not in cfg
    assert changed == ["tie_word_embeddings (from tie_embedding)"]
    qwen = {"model_type": "qwen3", "num_hidden_layers": 2}
    assert cg.config_for_upstream(qwen) == (qwen, [])


def test_run_folder_config_gets_the_keys_upstream_reads():
    """Build & Run copies the model's own config.json; upstream's C++ needs layer_types."""
    model_dir, out_dir, run_dir = Path(_out()), Path(_out()), Path(_out()) / "run"
    (model_dir / "config.json").write_text(json.dumps(LFM2_350M), encoding="utf-8")
    (out_dir / "res").mkdir()
    (out_dir / "res" / "nntr_config.json").write_text("{}", encoding="utf-8")
    rm.prepare_run_dir({"out_dir": str(out_dir)}, model_dir, run_dir, run_dir / "w.bin", 8)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["layer_types"][2] == "full_attention" and cfg["layer_types"][0] == "conv"
    assert cfg["tie_word_embeddings"] is True


def test_kv_cache_estimate_counts_only_attention_layers():
    """LFM2-350M: 6 of 16 layers have a KV cache (8 KV heads of 64)."""
    assert rm.kv_cache_bytes(LFM2_350M, 100) == 2 * 6 * 8 * 64 * 100 * 4


# --------------------------------------------------------- verify fixture
def test_fixture_shrinks_lfm2_size_keys():
    """conv_dim, conv_dim_out, block_dim, block_ff_dim and num_heads shrink with the model."""
    tiny = vf.shrink_config(cg.config_for_upstream(LFM2_350M)[0])
    assert tiny["hidden_size"] == vf.HIDDEN
    assert tiny["conv_dim"] == tiny["conv_dim_out"] == tiny["block_dim"] == vf.HIDDEN
    assert tiny["block_ff_dim"] == 256                     # a multiple of block_multiple_of
    assert tiny["num_heads"] == tiny["num_attention_heads"] == vf.HEADS
    assert tiny["layer_types"] == ["conv", "full_attention"] and tiny["num_hidden_layers"] == 2


def test_fixture_ffn_size_is_a_multiple_when_auto_adjust_is_off():
    """LFM2-2.6B: HF does not round when block_auto_adjust_ff_dim is off, upstream does."""
    cfg = dict(LFM2_350M, block_auto_adjust_ff_dim=False, block_ff_dim=10752,
               intermediate_size=10752)
    tiny = vf.shrink_config(cfg)
    assert tiny["block_ff_dim"] == tiny["intermediate_size"] == 256


def test_fixture_keeps_full_attn_idxs_in_step_with_the_tiny_layers():
    """A config with only full_attn_idxs keeps one attention and one conv layer."""
    tiny = vf.shrink_config(LFM2_350M)
    assert tiny["full_attn_idxs"] == [1]


# ------------------------------------------------------------ bank rules
def test_capture_counts_only_reference_tests_made_with_transformers():
    """LFM2's upstream fixture is a pure-PyTorch copy of nntrainer's maths: not verified."""
    bank = tc._captured_bank()
    assert "unittest_causallm_lfm2_reference.cpp" in tc._BANK["summary"][
        "reference_tests_not_from_hf"]
    for eid in ("model:lfm2", "layer:causal_conv1d", "converter:fixture-generator/lfm2",
                "hook:Lfm2Transformer::createConvBlock"):
        assert bank.get(eid)["status"] == "approved", eid
    assert "not made with Hugging Face transformers" in bank.get("model:lfm2")["notes"]
    assert bank.get("model:qwen3")["status"] == "verified"
    assert bank.get_meta("capture_rules") == CAPTURE_RULES


def test_capturing_again_keeps_a_verification_the_workbench_made():
    """The workbench's own Verify (hf-logits) is not undone by the next capture."""
    bank = tc._bank_copy()
    bank.mark_verified("model:lfm2", {"method": "hf-logits", "max_abs_diff": 0.001})
    _quiet(lambda: capture(find_nntrainer_root(), bank))
    entry = bank.get("model:lfm2")
    assert entry["status"] == "verified" and entry["verification"]["method"] == "hf-logits"
    changed = {"code": "something else", "files": entry["files"]}
    keep_workbench_verification(entry, changed)
    assert "status" not in changed                          # changed code is not kept


def test_bank_is_captured_again_when_its_rules_change():
    """First run, older capture rules, or nothing to do."""
    assert capture_reason(tc._new_bank(), None) == "first run"
    bank, root = tc._bank_copy(), find_nntrainer_root()
    assert capture_reason(bank, root) == ""
    bank.set_meta("capture_rules", 1)
    assert "rules" in capture_reason(bank, root)
    assert capture_reason(bank, None) == ""                 # no checkout: keep the bank


# ------------------------------------------------- whole model + converter
def test_whole_model_plan_copies_the_approved_lfm2_code_for_verification():
    """Upstream's LFM2 code is copied as it is, to be proved by Verify."""
    bank, facts = tc._bank_copy(), _facts()
    report = ck.run_checklist(facts, bank.learned_features())
    plan = ck.match_bank(report, bank)
    assert plan["whole_model"]["entry"] == "model:lfm2"
    assert plan["whole_model"]["state"] == "needs_verification"
    assert all(h["unverified_matches"] == ["model:lfm2"] for h in plan["hooks"].values())
    assert cg.converter_needs_writing(plan)
    spec = cg.make_spec("LiquidAI/LFM2-test", facts, report, plan, bank)
    assert spec.whole_model and spec.converter_action == "write"
    assert {h.action for h in spec.hooks.values()} == {"copy"}
    assert {h.entry_id for h in spec.hooks.values()} == {"model:lfm2"}


def test_whole_model_converter_is_written_by_claude():
    """Claude gets the copied C++, the layer headers and the fixture generator; writes the file."""
    bank, llm = tc._bank_copy(), fake_llm(_reply(CONVERTER_OK))
    review = _generate(bank, llm)
    out = Path(review["out_dir"])
    assert review["generator"] == (
        "copied from the code bank (whole-model match); weight converter: claude-cli"
    )
    assert review["validation"]["ok"] and len(llm.calls) == 1
    conv = next(p for p in review["parts"] if p["id"] == "weight_converter")
    assert conv["status"] == "generated" and "save_lfm2_for_nntrainer" in conv["code"]
    assert (out / "weight_converter.py").read_text(encoding="utf-8") == CONVERTER_OK
    system, user = llm.calls[0]
    assert "save_lfm2_for_nntrainer(params, config, dtype, file)" in system
    assert "class Lfm2WorkbenchCausalLM" in user and "### causal_conv1d_layer.h" in user
    assert "fixture generator" in user and "e.g. model.layers.0.conv.conv.weight" in user
    assert "### lfm2_causallm_workbench.cpp" in user
    assert "# Example converter of another model" in user
    assert "converter:res/gemma3" not in user            # it adds 1 to its norm weights
    cfg = json.loads((out / "res" / "config.json").read_text(encoding="utf-8"))
    assert cfg["layer_types"] == list(KINDS) and cfg["tie_word_embeddings"] is True
    hooks = [p for p in review["parts"] if p["kind"] == "hook"]
    assert {p["status"] for p in hooks} == {"needs_verification"}
    assert {p["source_entry"] for p in hooks} == {"model:lfm2"}
    entry = bank.get(conv["entry_id"])
    assert entry["status"] == "generated" and "lfm2_model" in entry["features"]
    assert (out / ".codegen" / "converter_user_prompt.txt").is_file()


def test_whole_model_converter_is_retried_with_the_failed_checks():
    """A converter without the verifier's entry point goes back to Claude."""
    bad = CONVERTER_OK.replace("def save_lfm2_for_nntrainer", "def convert")
    llm = fake_llm(_reply(bad), _reply(CONVERTER_OK))
    review = _generate(tc._bank_copy(), llm)
    assert review["validation"]["ok"] and review["attempts"] == 2
    assert "save_<model>_for_nntrainer" in llm.calls[1][1]       # the error went back


def test_whole_model_without_claude_says_the_converter_is_missing():
    """The C++ is still copied; the review explains why nothing can be verified yet."""
    review = _generate(tc._bank_copy(), None)
    assert review["generator"] == "copied from the code bank (whole-model match)"
    assert cg.NO_CONVERTER_LLM in review["validation"]["errors"]
    conv = next(p for p in review["parts"] if p["id"] == "weight_converter")
    assert conv["status"] == "failed_checks" and not conv["code"]
    passed, why = cg.compile_readiness(review)
    assert not passed and "failed its checks" in why


def test_whole_model_converter_is_regenerated_and_rechecked():
    """Regenerate and Fix-after-Verify change only the converter; edits are re-checked."""
    bank = tc._bank_copy()
    review = _generate(bank, fake_llm(_reply(CONVERTER_OK)))
    path = review["review_path"]
    better = CONVERTER_OK.replace('"""LFM2 weight converter."""', '"""LFM2 converter, v2."""')
    llm = fake_llm(_reply(better), _reply(better))
    again = cg.regenerate(path, "weight_converter", "say v2", bank, llm, log=lambda m: None)
    ask = llm.calls[0][1]
    assert "Reviewer feedback on the weight converter" in ask and "say v2" in ask
    assert "# Current weight_converter.py" in ask
    assert "v2" in (Path(again["out_dir"]) / "weight_converter.py").read_text(encoding="utf-8")
    cg.regenerate(path, cg.VERIFY_PART, "logits differ", bank, llm, log=lambda m: None)
    assert "Fix the mismatch against Hugging Face" in llm.calls[1][1]
    try:
        cg.regenerate(path, "createAttention", "x", bank, llm, log=lambda m: None)
        raise AssertionError("a copied hook was regenerated")
    except cg.CodegenError as exc:
        assert "upstream's code" in str(exc)
    conv_path = Path(again["out_dir"]) / "weight_converter.py"
    conv_path.write_text(better.replace("def save_lfm2_for_nntrainer", "def convert"),
                         encoding="utf-8")
    checked = cg.recheck(path, bank)
    assert not checked["validation"]["ok"]
    assert any("save_<model>_for_nntrainer" in e for e in checked["validation"]["errors"])


# ------------------------------------------------------------ the graphs
def _linear(out_features, in_features):
    return SimpleNamespace(out_features=out_features, in_features=in_features, bias=None)


def _norm():
    return SimpleNamespace(variance_epsilon=1e-5)


def _hf_model(kinds):
    """A stand-in for transformers' Lfm2Model: the attributes the adapter reads."""
    layers = []
    for kind in kinds:
        layer = SimpleNamespace(
            operator_norm=_norm(), ffn_norm=_norm(),
            feed_forward=SimpleNamespace(w1=_linear(FFN, HID), w3=_linear(FFN, HID),
                                         w2=_linear(HID, FFN)),
        )
        if kind == "conv":
            layer.conv = SimpleNamespace(
                in_proj=_linear(3 * HID, HID), out_proj=_linear(HID, HID),
                conv=SimpleNamespace(out_channels=HID, kernel_size=(3,), bias=None,
                                     weight=SimpleNamespace(shape=(HID, 1, 3))),
            )
        else:
            layer.self_attn = SimpleNamespace(
                q_proj=_linear(HID, HID), k_proj=_linear(KV * HEAD_DIM, HID),
                v_proj=_linear(KV * HEAD_DIM, HID), out_proj=_linear(HID, HID),
                q_layernorm=_norm(), k_layernorm=_norm(), head_dim=HEAD_DIM,
            )
        layers.append(layer)
    config = SimpleNamespace(
        model_type="lfm2", hidden_size=HID, num_attention_heads=HEADS, num_key_value_heads=KV,
        norm_eps=1e-5, vocab_size=VOCAB, num_hidden_layers=len(kinds),
        max_position_embeddings=128, rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        tie_word_embeddings=True, conv_L_cache=3,
    )
    return config, SimpleNamespace(layers=layers, embedding_norm=_norm())


def _ir(kinds=KINDS) -> CausalLMIR:
    config, model = _hf_model(kinds)
    return Lfm2Adapter().build_semantic_ir(config, model)


def test_lfm2_adapter_builds_a_hybrid_ir():
    """Conv and attention layers, LFM2's module names, RoPE base from rope_parameters."""
    model_ir = _ir()
    kinds = [layer.kind for layer in model_ir.decoder_layers]
    assert kinds == ["conv", "conv", "attention", "conv"]
    conv = model_ir.decoder_layers[0].conv
    assert conv.in_proj.output_size == 3 * HID and conv.kernel_size == 3
    assert conv.channels == HID and conv.conv_weight_name == "model.layers.0.conv.conv.weight"
    attn = model_ir.decoder_layers[2].attention
    assert attn.o_proj.source_name == "model.layers.2.self_attn.out_proj"
    assert attn.q_norm.reshaped and attn.q_norm.feature_size == HEAD_DIM
    assert attn.rope_theta == 1e6 and attn.num_kv_heads == KV
    mlp = model_ir.decoder_layers[0].mlp
    assert (mlp.gate_proj.source_name, mlp.up_proj.source_name, mlp.down_proj.source_name) == (
        "model.layers.0.feed_forward.w1", "model.layers.0.feed_forward.w3",
        "model.layers.0.feed_forward.w2")
    assert model_ir.final_norm.source_name == "model.embedding_norm" and model_ir.tied_embeddings
    assert model_ir.is_hybrid and model_ir.uniform_layer_signature() is None
    assert CausalLMIR.from_dict(model_ir.to_dict()) == model_ir


def test_registry_knows_lfm2():
    """lfm2 is a known architecture, so its graphs come from the semantic adapter."""
    assert isinstance(registry.select_adapter(SimpleNamespace(model_type="lfm2"), None),
                      Lfm2Adapter)
    assert "lfm2" in registry.KNOWN_MODEL_TYPES


def test_lfm2_lowering_builds_upstreams_conv_block():
    """in_proj -> split -> B*x -> causal_conv1d -> C*conv -> out_proj, then norm + MLP."""
    graph = NNTrainerLowerer(_ir()).lower()
    conv_nodes = [n for n in graph.get_nodes() if n.group_id == "decoder_0"]
    by_tag = {n.template_id.rsplit(".", 1)[-1]: n for n in conv_nodes}
    assert [by_tag[t].node_type for t in ("input_norm", "in_proj", "split", "bx_mul", "conv",
                                          "cy_mul", "out_proj", "ffn_norm")] == [
        "rms_norm", "fully_connected", "split", "custom_multiply", "causal_conv1d",
        "custom_multiply", "fully_connected", "rms_norm"]
    assert by_tag["in_proj"].attributes["unit"] == 3 * HID
    assert by_tag["split"].attributes["split_number"] == 3
    assert by_tag["split"].id in by_tag["bx_mul"].inputs
    assert {by_tag["split"].id, by_tag["conv"].id} <= set(by_tag["cy_mul"].inputs)
    assert by_tag["conv"].weight_name == "model.layers.0.conv.conv.weight"
    attn_types = {n.node_type for n in graph.get_nodes() if n.group_id == "decoder_2"}
    assert {"mha_core", "reshaped_rms_norm"} <= attn_types and "causal_conv1d" not in attn_types
    assert graph.metadata["hybrid"] and graph.metadata["layer_kinds"][2] == "attention"
    assert validate_graph(graph, _ir()).passed


def test_validation_catches_broken_conv_wiring():
    """causal_conv1d's output must reach the C * conv multiply."""
    model_ir = _ir()
    graph = NNTrainerLowerer(model_ir).lower()
    nodes = [n for n in graph.get_nodes() if n.group_id == "decoder_1"]
    conv = next(n for n in nodes if n.node_type == "causal_conv1d")
    gate = next(n for n in nodes if n.template_id.endswith(".cy_mul"))
    gate.inputs.remove(conv.id)
    result = validate_graph(graph, model_ir)
    assert not result.passed
    assert any("conv must feed cy_mul" in d.message for d in result.diagnostics)


def test_hybrid_views_keep_one_layer_of_each_kind_expanded():
    """Both panes expand the first conv layer, the first attention layer and the last layer."""
    kinds = ("conv", "conv", "full_attention", "conv", "full_attention", "conv")
    model_ir = _ir(kinds)
    model_view = graph_views.build_model_graph_view(model_ir)
    ids = {n["id"] for n in model_view["nodes"]}
    assert {"decoder_0.conv", "decoder_0.split", "decoder_2.attention", "decoder_5.conv"} <= ids
    labels = {n["id"]: n["label"] for n in model_view["nodes"]}
    assert labels["decoder_1_collapsed"] == "Conv Layer 1"
    assert labels["decoder_4_collapsed"] == "Decoder Layer 4"
    graph = NNTrainerLowerer(model_ir).lower()
    view = graph_views.build_nntrainer_graph_view(graph.export())
    collapsed = {n["label"] for n in view["nodes"] if n["type"] == "decoder_layer"}
    assert collapsed == {"Conv Layer 1 (collapsed)", "Conv Layer 3 (collapsed)",
                         "Decoder Layer 4 (collapsed)"}
    mappings = graph_views.build_node_mappings(graph, model_view)
    sources = {m["sourceIds"][0] for m in mappings}
    assert {"decoder_0.conv", "decoder_0.cy_mul", "decoder_0.ffn_norm",
            "decoder_2.attention", "decoder_1_collapsed"} <= sources
    assert sources <= ids


def test_semantic_capabilities_describe_both_layer_kinds():
    """The compatibility panel lists the short convolution next to the attention."""
    report = describe(_ir())
    assert report["short_convolution"]["layers"] == "3 of 4 (the others are attention)"
    assert "causal_conv1d" in report["short_convolution"]["causal_conv1d"]
    assert report["attention"]["qk_norm"].startswith("custom registered layer")
    assert report["mlp"]["gated"].startswith("supported")


def test_pipeline_steps_handle_a_hybrid_model():
    """Lowering publishes both graphs without errors; the old C++ step skips the model."""
    state = {"semantic_ir": _ir().to_dict(), "hf_config": {"torch_dtype": "bfloat16"},
             "out_dir": _out()}
    state, events = _quiet(lambda: nntrainer_lowering.run(state))
    assert state["lowering_diagnostics"]["ok"] and state["node_mappings"]
    assert any(n["type"] == "causal_conv1d" for n in state["nntrainer_graph_view"]["nodes"])
    assert not any(e.get("level") == "error" for e in events)
    state, events = _quiet(lambda: cpp_generator_agent.run(state))
    assert "cpp_code" not in state
    assert any(e.get("event") == "agent_status" and e.get("status") == "skipped"
               for e in events)


# ------------------------------------------- with torch and transformers
def _have_lfm2() -> bool:
    """torch, numpy and a transformers that has LFM2 (4.54+) are installed."""
    if not all(importlib.util.find_spec(m) for m in ("torch", "numpy", "transformers")):
        return False
    try:
        return importlib.util.find_spec("transformers.models.lfm2") is not None
    except (ImportError, ValueError):
        return False


def _hf_config(cfg: dict):
    """transformers' own config object for a config.json dict."""
    from transformers import AutoConfig
    folder = Path(_out())
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return AutoConfig.from_pretrained(str(folder))


def test_config_for_upstream_agrees_with_transformers():
    """The keys written for upstream are what transformers derives itself."""
    if not _have_lfm2():
        return
    hf_config = _hf_config(LFM2_350M)
    cfg = cg.config_for_upstream(LFM2_350M)[0]
    assert list(hf_config.layer_types) == cfg["layer_types"]
    assert bool(hf_config.tie_word_embeddings) is cfg["tie_word_embeddings"]
    lfm25 = dict(LFM2_350M, layer_types=list(hf_config.layer_types), tie_embedding=False)
    del lfm25["full_attn_idxs"]
    assert bool(_hf_config(lfm25).tie_word_embeddings) is False
    assert cg.config_for_upstream(lfm25)[0]["tie_word_embeddings"] is False


def test_adapter_reads_transformers_lfm2_model():
    """The adapter on transformers' own Lfm2Model: every graph weight is a real tensor."""
    if not _have_lfm2():
        return
    from transformers import AutoModel
    cfg = cg.config_for_upstream(dict(_config(), intermediate_size=FFN))[0]
    hf_config = _hf_config(cfg)
    model = AutoModel.from_config(hf_config)
    adapter = registry.select_adapter(hf_config, model)
    assert isinstance(adapter, Lfm2Adapter)
    model_ir = adapter.build_semantic_ir(hf_config, model)
    assert [layer.kind for layer in model_ir.decoder_layers] == ["conv", "conv", "attention",
                                                                  "conv"]
    assert model_ir.decoder_layers[2].attention.rope_theta == 1e6
    graph = NNTrainerLowerer(model_ir).lower()
    assert validate_graph(graph, model_ir).passed
    tensors = {f"model.{name}" for name in model.state_dict()}
    weights = {n.weight_name for n in graph.get_nodes() if n.weight_name}
    weights.discard("lm_head.weight")
    assert weights and weights <= tensors, sorted(weights - tensors)


def test_fixture_and_converter_write_every_weight_once():
    """Verify's tiny HF fixture through a converter: one float per parameter."""
    if not _have_lfm2():
        return
    work = Path(_out())
    (work / "config.json").write_text(
        json.dumps(cg.config_for_upstream(LFM2_350M)[0]), encoding="utf-8"
    )
    (work / "nntr_config.json").write_text("{}", encoding="utf-8")
    (work / "weight_converter.py").write_text(CONVERTER_OK, encoding="utf-8")
    summary = vf.build(work / "config.json", work / "weight_converter.py",
                       work / "nntr_config.json", work / "lfm2_tiny")
    assert summary["ok"] and summary["converter_fn"] == "save_lfm2_for_nntrainer"
    assert (work / "lfm2_tiny" / "nntr_lfm2_tiny_fp32.bin").stat().st_size == 4 * summary["params"]
    meta = json.loads((work / "lfm2_tiny" / "meta.json").read_text(encoding="utf-8"))
    assert meta["transformers_version"] and len(summary["tokens"]) == vf.N_GEN
