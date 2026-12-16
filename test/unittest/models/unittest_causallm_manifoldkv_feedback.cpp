// SPDX-License-Identifier: Apache-2.0
/** @file unittest_causallm_manifoldkv_feedback.cpp
 * @brief ManifoldKV policy and manager regression tests.
 */
#include "causallm_compact_kv_test.h"
#include <manifoldkv.h>

namespace {
causallm::json
feedbackNntrainerConfig(const causallm_test::TinyCausalLMFiles &files,
                        bool enabled = true) {
  auto config = causallm_test::makeTinyNntrainerConfig(
    files.tokenizer_path, causallm_test::makeTinyFp32DataType());
  config["init_seq_len"] = 7;
  config["max_seq_len"] = 16;
  config["num_to_generate"] = 3;
  config["manifoldkv"] = {
    {"enabled", enabled}, {"keep_ratio", 0.5}, {"centroid_window", 0}};
  return config;
}

class ManifoldAttention : public FeedbackAttention {
public:
  explicit ManifoldAttention(double ratio, bool gemm = false,
                             bool reverse = false, int window = 0) :
    FeedbackAttention(ratio, gemm, reverse, window) {}
};
TEST(ManifoldKVFeedback, KeyOnlyScoringIgnoresValues_p) {
  for (uint16_t bits : {uint16_t(0x3c00), uint16_t(0x7c00)}) {
    causallm::ManifoldKVState policy;
    policy.config.keep_ratio = 0.5;
    causallm::CompactKVCache cache;
    cache.reset(4);
    cache.reserve = 2;
    cache.allocate(4, 1);
    const float keys[] = {0, 0, 0, 8};
    for (unsigned i = 0; i < 4; ++i) {
      reinterpret_cast<uint16_t *>(cache.key.getData())[i] =
        nntrainer::compute_fp32_to_fp16(keys[i]);
      reinterpret_cast<uint16_t *>(cache.value.getData())[i] =
        i == 0 ? bits : nntrainer::compute_fp32_to_fp16(float(i));
    }
    ASSERT_NO_THROW(policy.afterAttention(cache, 1, 1, 4));
    ASSERT_EQ(cache.live, 2u);
    const auto *v = reinterpret_cast<const uint16_t *>(cache.value.getData());
    EXPECT_EQ(v[0], bits);
    EXPECT_EQ(v[1], nntrainer::compute_fp32_to_fp16(3.f));
  }
}

TEST(ManifoldKVFeedback, ScoringFailurePreservesCursors_n) {
  causallm::ManifoldKVState policy;
  policy.config.keep_ratio = 0.5;
  causallm::CompactKVCache cache;
  cache.reset(4);
  cache.reserve = 2;
  cache.allocate(4, 1);
  cache.key.setZero();
  cache.value.setZero();
  auto old = cache.key.getMemoryData();
  *reinterpret_cast<uint16_t *>(cache.key.getData()) = 0x7c00;
  EXPECT_THROW(policy.afterAttention(cache, 1, 1, 4), std::invalid_argument);
  EXPECT_EQ(cache.next, 0u);
  EXPECT_EQ(cache.live, 0u);
  EXPECT_EQ(cache.key.getMemoryData(), old);
  cache.key.setZero();
  ASSERT_NO_THROW(policy.afterAttention(cache, 1, 1, 4));
  EXPECT_EQ(cache.next, 4u);
  EXPECT_EQ(cache.live, 2u);
}
TEST(ManifoldKVFeedback, EngineResolvedAtSetup_p) {
  FeedbackEnv initial("NNTR_ENGINE", "cpu");
  ManifoldAttention attention(1.0);
  FeedbackEnv changed("NNTR_ENGINE", "cuda");
  EXPECT_NO_THROW(attention.step(0, 6, feedbackValues(0, 6, 32, 0.2f),
                                 feedbackValues(0, 6, 16, 0.8f),
                                 feedbackValues(0, 6, 16, 1.7f)));
  EXPECT_THROW(ManifoldAttention unsupported(0.5), std::invalid_argument);
}

TEST(ManifoldKVFeedback, ManagerViewsAndSequenceLifecycle_p) {
  ManifoldAttention attention(0.5, false, true);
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
  EXPECT_THROW(attention.setProperties({"manifoldkv_prompt_length=4"}),
               std::exception);
  EXPECT_THROW(attention.setProperties({"manifoldkv_max_new_tokens=8"}),
               std::exception);
}

TEST(ManifoldKVFeedback, FailedPrefillLeavesManagerStorageUntouched_n) {
  ManifoldAttention attention(0.5);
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

TEST(ManifoldKVFeedback, ManagerViewsUsePhysicalLength_p) {
  ManifoldAttention attention(0.5);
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
  EXPECT_THROW(attention.setProperties({"manifoldkv_keep_ratio=0.75"}),
               std::invalid_argument);
}

TEST(ManifoldKVFeedback, UnprunedDecodeMatchesBaseline_p) {
  for (bool gemm : {false, true}) {
    ManifoldAttention baseline(0, gemm), unpruned(1.0, gemm);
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

TEST(ManifoldKVFeedback, FiniteHalfOverflowDoesNotAbort_p) {
  for (bool overflow_key : {false, true})
    for (float value : {-70000.0f, -65504.0f, 65504.0f, 70000.0f}) {
      ManifoldAttention baseline(0), compressed(0.5), unpruned(1.0);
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

TEST(ManifoldKVFeedback, WrappedHeadGeometryRejects_n) {
  causallm::CompactKVCache cache;
  cache.allocate(1, 2);
  cache.live = 1;
  cache.key.setZero();
  cache.value.setZero();
  std::vector<float> key, value;
  const unsigned int heads = std::numeric_limits<unsigned int>::max() / 2 + 2;
  EXPECT_THROW(cache.head(0, heads, 2, key, value), std::invalid_argument);
}

TEST(ManifoldKVFeedback, ValidHeadGeometryPreservesValues_p) {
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

TEST(ManifoldKVFeedback, ResumeRejectsBeforeMutation_n) {
  const auto files = causallm_test::makeTinyCausalLMFiles("ManifoldKVFeedback",
                                                          "resume", "FP32");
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

TEST(ManifoldKVFeedback, EmptyPrecomputedPathResets_p) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKVFeedback", "reset", "FP32");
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

TEST(ManifoldKVFeedback, NonemptyPrecomputedPathRejects_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKVFeedback", "path", "FP32");
  auto cfg = feedbackModelConfig();
  auto generation = causallm_test::makeTinyGenerationConfig();
  auto settings = feedbackNntrainerConfig(files);
  FeedbackQwen model(cfg, generation, settings);
  EXPECT_THROW(model.setPrecomputedKVCache("unused.kv", 1),
               std::invalid_argument);
  EXPECT_EQ(model.getSessionTokenPosition(), 0u);
}

TEST(ManifoldKVFeedback, SaveCacheRejectsBeforeInitialization_n) {
  const auto files =
    causallm_test::makeTinyCausalLMFiles("ManifoldKVFeedback", "save", "FP32");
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

TEST(ManifoldKVFeedback, SecondAllocationFailurePreservesState_n) {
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

TEST(ManifoldKVFeedback, RatioParserIgnoresLocale_p) {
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

TEST(ManifoldKVFeedback, RaisedGenerationCapReservesRows_p) {
  ManifoldAttention a(0.5);
  a.begin(6, 6);
  for (unsigned from : {0u, 6u, 7u, 8u, 9u, 10u, 11u}) {
    auto n = from ? 1u : 6u;
    ASSERT_NO_THROW(a.step(from, n, feedbackValues(from, n, 32, 0.2f),
                           feedbackValues(from, n, 16, 0.8f),
                           feedbackValues(from, n, 16, 1.7f)));
    EXPECT_EQ(a.cache().key.height(), 9u);
  }
  EXPECT_EQ(a.cache().live, 9u);
  EXPECT_EQ(a.cache().next, 12u);
}

// Independent per-head centroid oracle. Sort by squared distance with
// chronological ties, then restore cache order before masked attention.
std::vector<std::vector<unsigned int>>
referenceCentroid(const std::vector<float> &keys, unsigned window) {
  std::vector<std::vector<unsigned int>> result;
  for (size_t h = 0; h < 2; ++h) {
    std::vector<double> scores(6);
    for (size_t t = 0; t < 6; ++t) {
      const size_t first = window ? t / window * window : 0;
      const size_t end = window ? std::min<size_t>(6, first + window) : 6;
      for (size_t j = 0; j < 8; ++j) {
        const auto key = [&](size_t row) { return keys[16 * row + 8 * h + j]; };
        double mean = 0;
        for (size_t i = first; i < end; ++i)
          mean += key(i);
        const double delta = key(t) - mean / (end - first);
        scores[t] += delta * delta;
      }
    }
    std::vector<unsigned> ids = {0, 1, 2, 3, 4, 5};
    std::stable_sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
      return scores[a] > scores[b];
    });
    ids.resize(3);
    std::sort(ids.begin(), ids.end());
    result.push_back(ids);
  }
  return result;
}
TEST(ManifoldKVFeedback, PrunedDecodeMatchesMaskedReference_p) {
  for (int window : {0, 4})
    for (bool gemm : {false, true}) {
      ManifoldAttention compressed(0.5, gemm, false, window);
      const auto q = feedbackValues(0, 6, 32, 0.2f);
      const auto k = feedbackValues(0, 6, 16, 0.8f);
      const auto v = feedbackValues(0, 6, 16, 1.7f);
      auto keys = referenceRotated(k, 2, 0, true);
      auto values = referenceHalf(v);
      auto kept = referenceCentroid(keys, window);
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
          rope_error =
            std::max(rope_error, std::abs(actual[i] - wrong_rope[i]));
        }
        EXPECT_GT(row_error, 1e-3f);
        EXPECT_GT(rope_error, 1e-3f);
      }
    }
}

} // namespace
