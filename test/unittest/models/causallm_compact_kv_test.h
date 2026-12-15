// SPDX-License-Identifier: Apache-2.0
/** @file causallm_compact_kv_test.h
 * @brief Shared Qwen3, attention and independent reference fixtures.
 */
#pragma once
#include <causallm_test_utils.h>
#include <clocale>
#include <compact_kv.h>
#include <gtest/gtest.h>
#include <layer_context.h>
#include <mha_core.h>
#include <qwen3_causallm.h>

namespace {
using nntrainer::Tdatatype;
using nntrainer::Tensor;
using TinyQwen3 = causallm_test::CausalLMTestAdapter<causallm::Qwen3CausalLM>;

inline causallm::json feedbackModelConfig() {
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

class FeedbackQwen : public TinyQwen3 {
public:
  FeedbackQwen(causallm::json &cfg, causallm::json &generation,
               causallm::json &settings) :
    causallm::Transformer(cfg, generation, settings,
                          causallm::ModelType::CAUSALLM),
    TinyQwen3(cfg, generation, settings) {}

  bool hasExternalPlanes() {
    return kv_cache.isAllocated() && !kv_cache.isCompact() &&
           kv_cache.getKeyCache(0).height() >= 6 &&
           kv_cache.getValueCache(0).height() >= 6;
  }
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

inline void zeroWeights(FeedbackQwen &model) {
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
                             bool reverse_properties = false,
                             int centroid_window = -1) {
    std::vector<std::string> props = {"num_heads=4",
                                      "num_heads_kv=2",
                                      "max_timestep=16",
                                      "init_seq_len=6",
                                      "max_position_embeddings=16",
                                      "rope_theta=10000",
                                      "is_causal=true",
                                      std::string("use_gemm_attention=") +
                                        (gemm ? "true" : "false")};
    if (keep_ratio > 0 && centroid_window >= 0) {
      props.insert(
        props.end(),
        {"manifoldkv_enabled=true",
         "manifoldkv_keep_ratio=" + std::to_string(keep_ratio),
         "manifoldkv_centroid_window=" + std::to_string(centroid_window)});
    } else if (keep_ratio > 0) {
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
  nntrainer::Tensor &external(unsigned i) { return context->getInput(i); }
  void beginRKV(const std::string &settings, unsigned prompt) {
    layer.beginRKVSequence(settings, prompt);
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

std::vector<float> referenceHalf(std::vector<float> data) {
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

} // namespace
