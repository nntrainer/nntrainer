// SPDX-License-Identifier: Apache-2.0
/**
 * @file unittest_causallm_dropkv_feedback.cpp
 * @date 15 December 2026
 * @brief Regression tests for DropKV review feedback.
 * @author Racul <james1990a@sasa.hs.kr>
 * @bug No known bugs except for NYI items
 */
#include <causallm_test_utils.h>
#include <clocale>
#include <dropkv.h>
#include <gtest/gtest.h>
#include <layer_context.h>
#include <mha_core.h>
#include <qwen3_causallm.h>

namespace {
using nntrainer::Tdatatype;
using nntrainer::Tensor;
using TinyQwen3 = causallm_test::CausalLMTestAdapter<causallm::Qwen3CausalLM>;

causallm::json feedbackModelConfig() {
  return {{"model_type", "qwen3"},
          {"architectures", {"Qwen3ForCausalLM"}},
          {"bos_token_id", 0},
          {"eos_token_id", {31}},
          {"head_dim", 8},
          {"hidden_size", 64},
          {"intermediate_size", 64},
          {"is_causal", true},
          {"max_position_embeddings", 16},
          {"num_attention_heads", 8},
          {"num_hidden_layers", 1},
          {"num_key_value_heads", 4},
          {"rms_norm_eps", 1e-5},
          {"rope_theta", 10000},
          {"tie_word_embeddings", true},
          {"vocab_size", 32}};
}

causallm::json
feedbackNntrainerConfig(const causallm_test::TinyCausalLMFiles &files,
                        bool enabled = true) {
  auto config = causallm_test::makeTinyNntrainerConfig(
    files.tokenizer_path, causallm_test::makeTinyFp32DataType());
  config["init_seq_len"] = 7;
  config["max_seq_len"] = 16;
  config["num_to_generate"] = 3;
  config["dropkv"] = {
    {"enabled", enabled}, {"keep_ratio", 0.5}, {"window", 2}, {"kernel", 1}};
  return config;
}

class FeedbackQwen : public TinyQwen3 {
public:
  FeedbackQwen(causallm::json &cfg, causallm::json &generation,
               causallm::json &settings) :
    causallm::Transformer(cfg, generation, settings,
                          causallm::ModelType::CAUSALLM),
    TinyQwen3(cfg, generation, settings) {}

  void prepareCache() {
    allocateAndBindKVCache();
    for (int i = 0; i < NUM_LAYERS; ++i) {
      if (kv_cache.isCompact())
        kv_cache.getCompactCache(i).allocate(1, getKVCacheWidth(i));
      kv_cache.getKeyCache(i).setZero();
      kv_cache.getValueCache(i).setZero();
    }
  }

  const causallm::CompactKVCache &compactCache() {
    return kv_cache.getCompactCache(0);
  }

  std::vector<uint16_t> cacheSnapshot() {
    std::vector<uint16_t> data;
    for (int i = 0; i < NUM_LAYERS; ++i) {
      for (const auto *tensor :
           {&kv_cache.getKeyCache(i), &kv_cache.getValueCache(i)}) {
        const auto *values =
          reinterpret_cast<const uint16_t *>(tensor->getData());
        data.insert(data.end(), values,
                    values + tensor->bytes() / sizeof(uint16_t));
      }
    }
    return data;
  }
};

void zeroWeights(FeedbackQwen &model) {
  model.forEachLayer(
    [](ml::train::Layer &layer, nntrainer::RunLayerContext &ctx, void *) {
      for (unsigned int i = 0; i < ctx.getNumWeights(); ++i) {
        auto &weight = ctx.getWeight(i);
        if (weight.getDataType() == Tdatatype::FP32)
          weight.setValue(
            causallm_test::isRmsNormLayerType(layer.getType()) ? 1.0f : 0.0f);
      }
    });
}

template <typename T> std::vector<T *> feedbackPointers(std::vector<T> &items) {
  std::vector<T *> result;
  for (auto &item : items)
    result.push_back(&item);
  return result;
}

class FeedbackAttention {
public:
  explicit FeedbackAttention(double keep_ratio, bool gemm = false,
                             bool reverse_properties = false) {
    std::vector<std::string> props = {"num_heads=4",
                                      "num_heads_kv=2",
                                      "max_timestep=16",
                                      "init_seq_len=6",
                                      "max_position_embeddings=16",
                                      "rope_theta=10000",
                                      "is_causal=true",
                                      std::string("use_gemm_attention=") +
                                        (gemm ? "true" : "false")};
    if (keep_ratio > 0) {
      props.insert(props.end(),
                   {"dropkv_enabled=true",
                    "dropkv_keep_ratio=" + std::to_string(keep_ratio),
                    "dropkv_window=2", "dropkv_kernel=1"});
    }
    if (reverse_properties)
      std::reverse(props.begin(), props.end());
    layer.setProperty(props);
    const auto fp32 = Tdatatype::FP32;
#ifdef ENABLE_FP16
    const auto half = Tdatatype::FP16;
#else
    const auto half = Tdatatype::UINT16;
#endif
    auto dim = [](unsigned int rows, unsigned int width, Tdatatype dtype) {
      return nntrainer::TensorDim(
        {1, 1, rows, width, nntrainer::Tformat::NCHW, dtype});
    };
    std::vector<nntrainer::TensorDim> input_dims = {
      dim(6, 32, fp32), dim(6, 16, fp32), dim(6, 16, fp32)};
    if (keep_ratio <= 0) {
      input_dims.push_back(dim(16, 16, half));
      input_dims.push_back(dim(16, 16, half));
    }
    nntrainer::InitLayerContext init(
      input_dims, {true}, false, "feedback_attention", "", 0.0f,
      {"NCHW", "FP32", "FP32"}, 1.0f, ml::train::ExecutionMode::INFERENCE);
    layer.finalize(init);
    if (keep_ratio > 0) {
      manager.initializeCompact(16, {16});
      begin(6, 3);
    }
    for (const auto &spec : init.getWeightsSpec())
      weights.emplace_back(spec, true);
    for (const auto &spec : init.getTensorsSpec())
      tensors.emplace_back(spec, true);
    for (const auto &d : init.getInputDimensions())
      inputs.emplace_back(d, nntrainer::Initializer::ZEROS, false, true, "in");
    outputs.emplace_back(init.getOutSpecs()[0].variable_spec.dim,
                         nntrainer::Initializer::ZEROS, false, true, "out");
    context = std::make_unique<nntrainer::RunLayerContext>(
      "feedback_attention", false, 0.0f, false, 1.0f, nullptr, false,
      feedbackPointers(weights), feedbackPointers(inputs),
      feedbackPointers(outputs), feedbackPointers(tensors));
  }

  std::vector<float> step(unsigned int from, unsigned int rows,
                          const std::vector<float> &q,
                          const std::vector<float> &k,
                          const std::vector<float> &v) {
    std::copy(q.begin(), q.end(), context->getInput(0).getData<float>());
    std::copy(k.begin(), k.end(), context->getInput(1).getData<float>());
    std::copy(v.begin(), v.end(), context->getInput(2).getData<float>());
    layer.incremental_forwarding(*context, from, from + rows, false);
    const auto *out = context->getOutput(0).getData<float>();
    return {out, out + rows * 32};
  }

  void begin(unsigned int prompt, unsigned int reserve) {
    layer.beginCompactSequence(manager.getCompactCache(0), prompt, reserve);
  }
  const causallm::CompactKVCache &cache() { return manager.getCompactCache(0); }
  unsigned int position() const { return layer.getCacheIndex(); }
  nntrainer::Tensor &managerKey() { return manager.getKeyCache(0); }
  nntrainer::Tensor readView(unsigned int rows) {
    return manager.getKeyCacheReadView(0, 0, rows);
  }
  nntrainer::Tensor writeView(unsigned int rows) {
    return manager.getValueCacheWriteView(0, 0, rows);
  }
  void setProperties(const std::vector<std::string> &properties) {
    layer.setProperty(properties);
  }

private:
  causallm::KVCacheManager manager;
  causallm::MHACoreLayer layer;
  std::vector<nntrainer::Weight> weights;
  std::vector<nntrainer::Var_Grad> tensors, inputs, outputs;
  std::unique_ptr<nntrainer::RunLayerContext> context;
};

std::vector<float> feedbackValues(unsigned int from, unsigned int rows,
                                  unsigned int width, float phase) {
  std::vector<float> values(rows * width);
  for (unsigned int r = 0; r < rows; ++r)
    for (unsigned int c = 0; c < width; ++c)
      values[r * width + c] =
        0.6f * std::sin(phase + (from + r) * 0.7f + c * 0.31f);
  return values;
}

class FeedbackEnv {
public:
  FeedbackEnv(const char *name, const char *value) : name(name) {
    if (const auto *old = std::getenv(name)) {
      present = true;
      previous = old;
    }
    set(value);
  }
  ~FeedbackEnv() { set(present ? previous.c_str() : nullptr); }

private:
  void set(const char *value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
      setenv(name, value, 1);
    else
      unsetenv(name);
#endif
  }
  const char *name;
  bool present = false;
  std::string previous;
};

TEST(DropKVFeedback, EngineResolvedAtSetup_p) {
  FeedbackEnv initial("NNTR_ENGINE", "cpu");
  FeedbackAttention attention(1.0);
  FeedbackEnv changed("NNTR_ENGINE", "cuda");
  EXPECT_NO_THROW(attention.step(0, 6, feedbackValues(0, 6, 32, 0.2f),
                                 feedbackValues(0, 6, 16, 0.8f),
                                 feedbackValues(0, 6, 16, 1.7f)));
  EXPECT_THROW(FeedbackAttention unsupported(0.5), std::invalid_argument);
}

TEST(DropKVFeedback, ManagerViewsAndSequenceLifecycle_p) {
  FeedbackAttention attention(0.5, false, true);
  auto q = feedbackValues(0, 6, 32, 0.2f);
  auto k = feedbackValues(0, 6, 16, 0.8f);
  auto v = feedbackValues(0, 6, 16, 1.7f);
  ASSERT_NO_THROW(attention.step(0, 6, q, k, v));
  EXPECT_EQ(&attention.managerKey(), &attention.cache().key);
  EXPECT_EQ(attention.cache().live, 3u);
  EXPECT_EQ(attention.cache().next, 6u);
  EXPECT_EQ(attention.cache().key.height(), 6u);
  auto view_dim = attention.managerKey().getDim();
  view_dim.height(1);
  auto old_view = attention.managerKey().getSharedDataTensor(view_dim, 0, true);
  std::weak_ptr<nntrainer::MemoryData> owner = old_view.getMemoryData();
  const auto first = *reinterpret_cast<const uint16_t *>(old_view.getData());
  EXPECT_THROW(attention.begin(0, 3), std::invalid_argument);
  EXPECT_EQ(attention.position(), 6u);
  ASSERT_NO_THROW(attention.begin(4, 8));
  EXPECT_EQ(attention.position(), 0u);
  EXPECT_EQ(attention.cache().reserve, 8u);
  EXPECT_FALSE(owner.expired());
  EXPECT_EQ(*reinterpret_cast<const uint16_t *>(old_view.getData()), first);
  old_view = Tensor();
  EXPECT_TRUE(owner.expired());
  q = feedbackValues(0, 4, 32, 0.2f);
  k = feedbackValues(0, 4, 16, 0.8f);
  v = feedbackValues(0, 4, 16, 1.7f);
  ASSERT_NO_THROW(attention.step(0, 4, q, k, v));
  EXPECT_EQ(attention.cache().key.height(), 10u);
  EXPECT_EQ(attention.cache().live, 2u);
  EXPECT_EQ(attention.position(), 4u);
  EXPECT_THROW(attention.step(5, 1, q, k, v), std::invalid_argument);
  EXPECT_EQ(attention.position(), 4u);
  EXPECT_EQ(attention.cache().next, 4u);
  EXPECT_THROW(attention.setProperties({"dropkv_prompt_length=4"}),
               std::exception);
  EXPECT_THROW(attention.setProperties({"dropkv_max_new_tokens=8"}),
               std::exception);
}

TEST(DropKVFeedback, FailedPrefillLeavesManagerStorageUntouched_n) {
  FeedbackAttention attention(0.5);
  auto q = feedbackValues(0, 6, 32, 0.2f);
  auto k = feedbackValues(0, 6, 16, 0.8f);
  auto v = feedbackValues(0, 6, 16, 1.7f);
  q[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(attention.step(0, 6, q, k, v), std::invalid_argument);
  EXPECT_EQ(attention.position(), 0u);
  EXPECT_EQ(attention.cache().next, 0u);
  EXPECT_EQ(attention.cache().live, 0u);
  EXPECT_EQ(attention.managerKey().getMemoryData(), nullptr);
  q = feedbackValues(0, 6, 32, 0.2f);
  EXPECT_NO_THROW(attention.step(0, 6, q, k, v));
}

TEST(DropKVFeedback, ManagerViewsUsePhysicalLength_p) {
  FeedbackAttention attention(0.5);
  ASSERT_NO_THROW(attention.step(0, 6, feedbackValues(0, 6, 32, 0.2f),
                                 feedbackValues(0, 6, 16, 0.8f),
                                 feedbackValues(0, 6, 16, 1.7f)));
  const auto read = attention.readView(3);
  EXPECT_EQ(read.getData(), attention.cache().key.getData());
  const auto write = attention.writeView(1);
  EXPECT_EQ(
    reinterpret_cast<const uint16_t *>(write.getData()),
    reinterpret_cast<const uint16_t *>(attention.cache().value.getData()) +
      3 * 16);
  EXPECT_THROW(attention.readView(4), std::out_of_range);
  EXPECT_THROW(attention.writeView(4), std::out_of_range);
  EXPECT_THROW(attention.setProperties({"dropkv_keep_ratio=0.75"}),
               std::invalid_argument);
}

TEST(DropKVFeedback, ConcurrentCompressionConfigsReject_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("DropKVFeedback", "policies", "FP32");
  auto cfg = feedbackModelConfig();
  auto generation = causallm_test::makeTinyGenerationConfig();
  for (const auto *other : {"manifoldkv", "rkv"}) {
    auto settings = feedbackNntrainerConfig(files);
    settings[other] = {{"enabled", true}};
    EXPECT_THROW(FeedbackQwen model(cfg, generation, settings),
                 std::invalid_argument);
  }
  // The R-KV config selects a budget or a ratio without an enabled flag.
  // Even ratio zero runs the keep-all page-release policy.
  for (const auto &rkv :
       {causallm::json{{"budget", 16}}, causallm::json{{"ratio", 0.5}},
        causallm::json{{"ratio", 0}}}) {
    for (bool drop : {true, false}) {
      auto settings = feedbackNntrainerConfig(files, drop);
      settings["manifoldkv"] = {{"enabled", !drop}};
      settings["rkv"] = rkv;
      EXPECT_THROW(FeedbackQwen model(cfg, generation, settings),
                   std::invalid_argument)
        << settings.dump();
    }
  }
  auto settings = feedbackNntrainerConfig(files);
  settings["manifoldkv"] = {{"enabled", false}};
  EXPECT_NO_THROW(FeedbackQwen model(cfg, generation, settings));
}

std::vector<float> referenceHalf(std::vector<float> data) {
  for (float &x : data)
    x = nntrainer::compute_fp16_to_fp32(nntrainer::compute_fp32_to_fp16(x));
  return data;
}

TEST(DropKVFeedback, UnprunedDecodeMatchesBaseline_p) {
  for (bool gemm : {false, true}) {
    FeedbackAttention baseline(0, gemm), unpruned(1.0, gemm);
    for (unsigned int from : {0u, 6u, 7u}) {
      const unsigned int rows = from == 0 ? 6 : 1;
      const auto q = feedbackValues(from, rows, 32, 0.2f);
      const auto k = feedbackValues(from, rows, 16, 0.8f);
      const auto v = feedbackValues(from, rows, 16, 1.7f);
      const auto expected = baseline.step(from, rows, q, k, v);
      const auto actual = unpruned.step(from, rows, q, k, v);
#if ENABLE_FP16 && defined(__ANDROID__)
      // The ordinary Android worker widens its FP16 output to FP32.
      EXPECT_EQ(actual, referenceHalf(actual));
#endif
      ASSERT_EQ(actual.size(), expected.size());
      for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i],
                    1e-5f + 1e-4f * std::abs(expected[i]))
          << "from=" << from << " i=" << i << " gemm=" << gemm;
    }
  }
}

// Independent scalar oracle: direct squared output perturbation, then
// attention over original absolute token ids. No production scorer/gather.
void referenceRotate(float *head, unsigned int position) {
  for (unsigned int j = 0; j < 4; ++j) {
    const float angle = position / std::pow(10000.0f, j / 4.0f);
    const float a = head[j], b = head[j + 4];
    head[j] = a * std::cos(angle) - b * std::sin(angle);
    head[j + 4] = a * std::sin(angle) + b * std::cos(angle);
  }
}

std::vector<float> referenceRotated(std::vector<float> data, unsigned int heads,
                                    unsigned int from, bool half) {
  for (size_t row = 0; row < data.size() / (heads * 8); ++row)
    for (unsigned int h = 0; h < heads; ++h)
      referenceRotate(data.data() + (row * heads + h) * 8, from + row);
  if (half)
    for (float &x : data)
      x = nntrainer::compute_fp16_to_fp32(nntrainer::compute_fp32_to_fp16(x));
  return data;
}

std::vector<double>
referenceProbabilities(const float *query, const std::vector<float> &keys,
                       unsigned int head, const std::vector<unsigned int> &ids,
                       double scale = 1.0 / std::sqrt(8.0)) {
  std::vector<double> p;
  for (const auto row : ids) {
    double score = 0;
    for (unsigned int j = 0; j < 8; ++j)
      score += query[j] * keys[(row * 2 + head) * 8 + j];
    p.push_back(score * scale);
  }
  const double top = *std::max_element(p.begin(), p.end());
  double sum = 0;
  for (double &x : p) {
    x = std::exp(x - top);
    sum += x;
  }
  for (double &x : p)
    x /= sum;
  return p;
}

std::vector<std::vector<unsigned int>>
referenceSelection(const std::vector<float> &q, const std::vector<float> &k,
                   const std::vector<float> &v) {
  std::vector<std::vector<unsigned int>> kept(2);
  for (unsigned int h = 0; h < 2; ++h) {
    std::vector<double> score(6, 0);
    for (unsigned int g = 0; g < 2; ++g)
      for (unsigned int t = 4; t < 6; ++t) {
        std::vector<unsigned int> visible(t + 1);
        std::iota(visible.begin(), visible.end(), 0u);
        const auto p = referenceProbabilities(
          q.data() + (t * 4 + h * 2 + g) * 8, k, h, visible);
        double out[8] = {};
        for (unsigned int i = 0; i <= t; ++i)
          for (unsigned int j = 0; j < 8; ++j)
            out[j] += p[i] * v[(i * 2 + h) * 8 + j];
        for (unsigned int i = 0; i <= t; ++i) {
          double distance = 0;
          for (unsigned int j = 0; j < 8; ++j) {
            const double delta = out[j] - v[(i * 2 + h) * 8 + j];
            distance += delta * delta;
          }
          const double ratio = p[i] / (1 - p[i] + 1e-6);
          score[i] += ratio * ratio * distance / 2;
        }
      }
    const auto best = std::max_element(score.begin(), score.begin() + 4);
    kept[h] = {static_cast<unsigned int>(best - score.begin()), 4, 5};
  }
  return kept;
}

std::vector<float>
referenceMaskedOutput(const std::vector<float> &query,
                      const std::vector<float> &keys,
                      const std::vector<float> &values,
                      const std::vector<std::vector<unsigned int>> &kept) {
  std::vector<float> out(32, 0);
  for (unsigned int h = 0; h < 4; ++h) {
    const auto &ids = kept[h / 2];
    const auto p =
      referenceProbabilities(query.data() + h * 8, keys, h / 2, ids);
    for (size_t i = 0; i < ids.size(); ++i)
      for (unsigned int j = 0; j < 8; ++j)
        out[h * 8 + j] += p[i] * values[(ids[i] * 2 + h / 2) * 8 + j];
  }
  return out;
}

TEST(DropKVFeedback, PrunedDecodeMatchesMaskedReference_p) {
  for (bool gemm : {false, true}) {
    FeedbackAttention compressed(0.5, gemm);
    const auto q = feedbackValues(0, 6, 32, 0.2f);
    const auto k = feedbackValues(0, 6, 16, 0.8f);
    const auto v = feedbackValues(0, 6, 16, 1.7f);
    auto keys = referenceRotated(k, 2, 0, true);
    auto values = referenceHalf(v);
    auto kept =
      referenceSelection(referenceRotated(q, 4, 0, false), keys, values);
    ASSERT_NO_THROW(compressed.step(0, 6, q, k, v));
#if ENABLE_FP16 && defined(__ANDROID__)
    // Check the selected values exactly, independently of FP16 attention
    // rounding.
    for (unsigned h = 0; h < 2; ++h) {
      std::vector<float> k_rows, v_rows;
      compressed.cache().head(h, 2, 8, k_rows, v_rows);
      ASSERT_EQ(v_rows.size(), kept[h].size() * 8);
      for (size_t r = 0; r < kept[h].size(); ++r)
        for (unsigned j = 0; j < 8; ++j)
          ASSERT_EQ(v_rows[r * 8 + j], values[(kept[h][r] * 2 + h) * 8 + j]);
    }
#endif
    for (unsigned int from : {6u, 7u}) {
      const auto dq = feedbackValues(from, 1, 32, 0.2f);
      const auto dk = feedbackValues(from, 1, 16, 0.8f);
      const auto dv = feedbackValues(from, 1, 16, 1.7f);
      const auto rotated = referenceRotated(dk, 2, from, true);
      const auto half = referenceHalf(dv);
      keys.insert(keys.end(), rotated.begin(), rotated.end());
      values.insert(values.end(), half.begin(), half.end());
      for (auto &ids : kept)
        ids.push_back(from);
      const auto expected = referenceMaskedOutput(
        referenceRotated(dq, 4, from, false), keys, values, kept);
      const auto actual = compressed.step(from, 1, dq, dk, dv);
      ASSERT_EQ(actual.size(), expected.size());
      // The masked oracle accumulates in FP32. Android also rounds Q/K/V,
      // scores and output to half. Allow one binary16 epsilon at unit scale.
      for (size_t i = 0; i < actual.size(); ++i)
#if ENABLE_FP16 && defined(__ANDROID__)
        EXPECT_NEAR(actual[i], expected[i], 1.0f / 1024)
#else
        EXPECT_NEAR(actual[i], expected[i],
                    1e-5f + 1e-4f * std::abs(expected[i]))
#endif
          << "from=" << from << " i=" << i << " gemm=" << gemm;
      // Sensitivity checks: replacing a retained row or shifting RoPE must
      // change the oracle by much more than its comparison tolerance.
      auto wrong_ids = kept;
      for (auto &ids : wrong_ids)
        ids[0] = (ids[0] + 1) % 4;
      const auto wrong_row = referenceMaskedOutput(
        referenceRotated(dq, 4, from, false), keys, values, wrong_ids);
      const auto wrong_rope = referenceMaskedOutput(
        referenceRotated(dq, 4, from + 1, false), keys, values, kept);
      float row_error = 0, rope_error = 0;
      for (size_t i = 0; i < actual.size(); ++i) {
        row_error = std::max(row_error, std::abs(actual[i] - wrong_row[i]));
        rope_error = std::max(rope_error, std::abs(actual[i] - wrong_rope[i]));
      }
      EXPECT_GT(row_error, 1e-3f);
      EXPECT_GT(rope_error, 1e-3f);
    }
  }
}

TEST(DropKVFeedback, FiniteHalfOverflowDoesNotAbort_p) {
  for (bool overflow_key : {false, true})
    for (float value : {-70000.0f, -65504.0f, 65504.0f, 70000.0f}) {
      FeedbackAttention baseline(0), compressed(0.5), unpruned(1.0);
      const auto q = feedbackValues(0, 6, 32, 0.2f);
      auto k = feedbackValues(0, 6, 16, 0.8f);
      auto v = feedbackValues(0, 6, 16, 1.7f);
      (overflow_key ? k : v)[0] = value;
      ASSERT_NO_THROW(baseline.step(0, 6, q, k, v));
      ASSERT_NO_THROW(compressed.step(0, 6, q, k, v))
        << "key=" << overflow_key << " value=" << value;
      const auto output = unpruned.step(0, 6, q, k, v);
      for (const auto x : output)
        EXPECT_TRUE(std::isfinite(x));
      const auto &stored =
        overflow_key ? unpruned.cache().key : unpruned.cache().value;
      EXPECT_EQ(*reinterpret_cast<const uint16_t *>(stored.getData()),
                nntrainer::compute_fp32_to_fp16(
                  std::max(-65504.0f, std::min(65504.0f, value))));
#ifdef ENABLE_FP16
      EXPECT_EQ(stored.getDataType(), Tdatatype::FP16);
#else
      EXPECT_EQ(stored.getDataType(), Tdatatype::UINT16);
#endif
      for (unsigned int from : {6u, 7u}) {
        const auto dq = feedbackValues(from, 1, 32, 0.2f);
        const auto dk = feedbackValues(from, 1, 16, 0.8f);
        const auto dv = feedbackValues(from, 1, 16, 1.7f);
        EXPECT_NO_THROW(baseline.step(from, 1, dq, dk, dv));
        EXPECT_NO_THROW(compressed.step(from, 1, dq, dk, dv));
      }
    }
}

TEST(DropKVFeedback, WrappedHeadGeometryRejects_n) {
  causallm::CompactKVCache cache;
  cache.allocate(1, 2);
  cache.live = 1;
  cache.key.setZero();
  cache.value.setZero();
  std::vector<float> key, value;
  const unsigned int heads = std::numeric_limits<unsigned int>::max() / 2 + 2;
  EXPECT_THROW(cache.head(0, heads, 2, key, value), std::invalid_argument);
}

TEST(DropKVFeedback, ValidHeadGeometryPreservesValues_p) {
  causallm::CompactKVCache cache;
  cache.allocate(2, 4);
  cache.live = 2;
  for (unsigned int i = 0; i < 8; ++i) {
    reinterpret_cast<uint16_t *>(cache.key.getData())[i] =
      nntrainer::compute_fp32_to_fp16(static_cast<float>(i + 1));
    reinterpret_cast<uint16_t *>(cache.value.getData())[i] =
      nntrainer::compute_fp32_to_fp16(static_cast<float>(i + 11));
  }
  std::vector<float> key, value;
  cache.head(1, 2, 2, key, value);
  EXPECT_EQ(key, (std::vector<float>{3, 4, 7, 8}));
  EXPECT_EQ(value, (std::vector<float>{13, 14, 17, 18}));
}

TEST(DropKVFeedback, ResumeRejectsBeforeMutation_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("DropKVFeedback", "resume", "FP32");
  auto cfg = feedbackModelConfig();
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto settings = feedbackNntrainerConfig(files);
  FeedbackQwen model(cfg, generation, settings);
  model.initializeModel();
  zeroWeights(model);
  model.prepareCache();
  const auto before = model.cacheSnapshot();

  causallm::KVCacheManager saved;
#ifdef ENABLE_FP16
  const auto dtype = Tdatatype::FP16;
#else
  const auto dtype = Tdatatype::UINT16;
#endif
  saved.allocate(1, 1, 1, 4, 8, dtype);
  for (auto *tensor : {&saved.getKeyCache(0), &saved.getValueCache(0)})
    for (unsigned int i = 0; i < 32; ++i)
      reinterpret_cast<uint16_t *>(tensor->getData())[i] =
        nntrainer::compute_fp32_to_fp16(0.25f + i);
  const auto path = (files.dir / "resume.kv").string();
  saved.save(path, 1, model.kvCacheModelTag());
  ASSERT_TRUE(std::filesystem::exists(path));

  EXPECT_THROW(model.resumeFromKVCacheFile(path, 1), std::invalid_argument);
  EXPECT_EQ(model.getKvLen(), 0);
  EXPECT_EQ(model.getSessionTokenPosition(), 0u);
  EXPECT_EQ(model.cacheSnapshot(), before);
  EXPECT_NO_THROW(model.runPrompt("hello tok4"));
  EXPECT_TRUE(model.hasRun());
}

TEST(DropKVFeedback, EmptyPrecomputedPathResets_p) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("DropKVFeedback", "reset", "FP32");
  auto cfg = feedbackModelConfig();
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto settings = feedbackNntrainerConfig(files);
  FeedbackQwen model(cfg, generation, settings);
  model.initializeModel();
  zeroWeights(model);
  ASSERT_NO_THROW(model.runPrompt("hello tok4"));
  ASSERT_GT(model.getSessionTokenPosition(), 0u);
  ASSERT_NO_THROW(model.setPrecomputedKVCache("", 0));
  EXPECT_EQ(model.getSessionTokenPosition(), 0u);
  EXPECT_EQ(model.getKvLen(), 0);
  EXPECT_EQ(model.compactCache().live, 0u);
  EXPECT_EQ(model.compactCache().next, 0u);
  EXPECT_NO_THROW(model.runPrompt("tok4 hello"));
  EXPECT_TRUE(model.hasRun());
}

TEST(DropKVFeedback, NonemptyPrecomputedPathRejects_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("DropKVFeedback", "path", "FP32");
  auto cfg = feedbackModelConfig();
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto settings = feedbackNntrainerConfig(files);
  FeedbackQwen model(cfg, generation, settings);
  EXPECT_THROW(model.setPrecomputedKVCache("unused.kv", 1),
               std::invalid_argument);
  EXPECT_EQ(model.getSessionTokenPosition(), 0u);
}

TEST(DropKVFeedback, SaveCacheRejectsBeforeInitialization_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("DropKVFeedback", "save", "FP32");
  auto cfg = feedbackModelConfig();
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto settings = feedbackNntrainerConfig(files);
  const auto path = (files.dir / "must_not_be_created.kv").string();
  settings["system_prompt"] = {
    {"kvcache",
     {{"pre_computed_cache_path", path}, {"sys_prompt_token_size", 1}}}};
  EXPECT_THROW(FeedbackQwen model(cfg, generation, settings),
               std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(path));
}

unsigned int allocationCalls = 0;
Tensor failSecondAllocation(const ml::train::TensorDim &dim) {
  if (++allocationCalls == 2)
    throw std::bad_alloc();
  return causallm::CompactKVCache::createTensor(dim);
}

TEST(DropKVFeedback, SecondAllocationFailurePreservesState_n) {
  for (bool gather : {false, true}) {
    causallm::CompactKVCache cache;
    cache.reset(4);
    cache.allocate(4, 2);
    cache.live = cache.next = 4;
    cache.key.setValue(123);
    cache.value.setValue(456);
    const auto key = cache.key;
    const auto value = cache.value;
    allocationCalls = 0;
    if (gather)
      EXPECT_THROW(cache.compact({{1, 3}}, 2, 3, failSecondAllocation),
                   std::bad_alloc);
    else
      EXPECT_THROW(cache.allocate(3, 2, failSecondAllocation), std::bad_alloc);
    EXPECT_EQ(allocationCalls, 2u);
    EXPECT_EQ(cache.key.getMemoryData(), key.getMemoryData());
    EXPECT_EQ(cache.value.getMemoryData(), value.getMemoryData());
    EXPECT_EQ(cache.key.getDim(), key.getDim());
    EXPECT_EQ(cache.value.getDim(), value.getDim());
    EXPECT_EQ(cache.live, 4u);
    EXPECT_EQ(cache.next, 4u);
    EXPECT_NO_THROW(cache.compact({{1, 3}}, 2, 3));
    EXPECT_EQ(cache.live, 2u);
  }
}

TEST(DropKVFeedback, ScoringFailurePreservesCursors_n) {
  causallm::DropKVState state;
  causallm::CompactKVCache cache;
  state.config = {0.5, 1, 1, "max"};
  cache.reset(3);
  cache.reserve = 2;
  cache.allocate(3, 2);
  cache.key.setZero();
  cache.value.setZero();
  const auto key_owner = cache.key.getMemoryData();
  const auto value_owner = cache.value.getMemoryData();
  Tensor query(1, 1, 3, 2);
  query.setValue(std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW(
    state.afterAttention(cache, query, 1, 1, 2, 3, 1.0f / std::sqrt(2.0f)),
    std::invalid_argument);
  EXPECT_EQ(cache.live, 0u);
  EXPECT_EQ(cache.next, 0u);
  EXPECT_EQ(cache.key.getMemoryData(), key_owner);
  EXPECT_EQ(cache.value.getMemoryData(), value_owner);
  query.setValue(0.25f);
  EXPECT_NO_THROW(
    state.afterAttention(cache, query, 1, 1, 2, 3, 1.0f / std::sqrt(2.0f)));
  EXPECT_EQ(cache.live, 1u);
  EXPECT_EQ(cache.next, 3u);
}

TEST(DropKVFeedback, RatioParserIgnoresLocale_p) {
  const std::string original = std::setlocale(LC_NUMERIC, nullptr);
  struct RestoreLocale {
    std::string name;
    ~RestoreLocale() { std::setlocale(LC_NUMERIC, name.c_str()); }
  } restore{original};
  bool selected = false;
  for (const auto *name :
       {"de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "German_Germany.1252"}) {
    if (std::setlocale(LC_NUMERIC, name) &&
        std::string(std::localeconv()->decimal_point) == ",") {
      selected = true;
      break;
    }
  }
  if (!selected)
    GTEST_SKIP() << "A comma-decimal locale is required for this regression";
  EXPECT_DOUBLE_EQ(causallm::kvRatio("0.5"), 0.5);
  EXPECT_THROW(causallm::kvRatio("0,5"), std::invalid_argument);
}

TEST(DropKVFeedback, ConfiguredScaleMatchesReference_p) {
  const std::vector<float> q = {0.25f, -1, 0.25f, 0.25f};
  const std::vector<float> k = {0.25f, -0.5f, 1, 1, 1, -1, -1, 0.25f};
  const std::vector<float> v = {-2, 1, 3, 1, -2, -0.5f, 1, 3};
  for (const float scale : {1.0f / std::sqrt(2.0f), 3.0f}) {
    std::vector<double> expected(4, 0);
    for (unsigned int h = 0; h < 2; ++h) {
      double p[4], out[2] = {}, sum = 0;
      for (unsigned int i = 0; i < 4; ++i) {
        p[i] =
          std::exp(scale * (q[h * 2] * k[i * 2] + q[h * 2 + 1] * k[i * 2 + 1]));
        sum += p[i];
      }
      for (unsigned int i = 0; i < 4; ++i) {
        p[i] /= sum;
        for (unsigned int j = 0; j < 2; ++j)
          out[j] += p[i] * v[i * 2 + j];
      }
      for (unsigned int i = 0; i < 4; ++i) {
        const double ratio = p[i] / (1 - p[i] + 1e-6);
        for (unsigned int j = 0; j < 2; ++j)
          expected[i] += ratio * ratio * std::pow(out[j] - v[i * 2 + j], 2) / 2;
      }
    }
    const auto actual =
      causallm::DropKVState::scores(q, k, v, 4, 2, 2, 1, scale);
    for (size_t i = 0; i < actual.size(); ++i)
      EXPECT_NEAR(actual[i], expected[i], 1e-5 + 1e-4 * expected[i]);

    causallm::DropKVState state;
    state.config = {0.5, 1, 1, "max"};
    causallm::CompactKVCache cache;
    cache.reset(4);
    cache.reserve = 1;
    cache.allocate(4, 2);
    for (size_t i = 0; i < k.size(); ++i) {
      reinterpret_cast<uint16_t *>(cache.key.getData())[i] =
        nntrainer::compute_fp32_to_fp16(k[i]);
      reinterpret_cast<uint16_t *>(cache.value.getData())[i] =
        nntrainer::compute_fp32_to_fp16(v[i]);
    }
    Tensor query(1, 1, 4, 4);
    query.setZero();
    std::copy(q.begin(), q.end(), query.getData<float>() + 12);
    state.afterAttention(cache, query, 2, 1, 2, 4, scale);
    const auto selected = nntrainer::compute_fp16_to_fp32(
      *reinterpret_cast<const uint16_t *>(cache.value.getData()));
    EXPECT_EQ(selected, scale == 3.0f ? 3.0f : -2.0f);
  }
}
} // namespace
