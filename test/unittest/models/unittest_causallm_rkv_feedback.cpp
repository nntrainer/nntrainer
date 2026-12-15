// SPDX-License-Identifier: Apache-2.0
/** @file unittest_causallm_rkv_feedback.cpp
 * @brief Check absolute RoPE and pre-compaction attention through repeated R-KV
 * events.
 */
#include "causallm_compact_kv_test.h"
#include <rkv.h>

namespace {
TEST(RKVFeedback, RepeatedAttentionMatchesMask_p) {
  for (bool gemm : {false, true}) {
    FeedbackAttention attention(0, gemm);
    causallm::RKVConfig cfg;
    cfg.window = 2;
    cfg.budget = 3;
    cfg.buffer = 2;
    cfg.kernel = 1;
    attention.beginRKV(cfg.serialize(), 6);
    std::vector<float> keys, values;
    std::vector<std::vector<unsigned>> ids(2);
    for (unsigned from : {0u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u}) {
      const unsigned step = from ? 1u : 6u;
      auto q = feedbackValues(from, step, 32, 0.2f);
      auto k = feedbackValues(from, step, 16, 0.8f);
      auto v = feedbackValues(from, step, 16, 1.7f);
      for (unsigned t = 0; t < step; ++t)
        for (unsigned h = 0; h < 2; ++h)
          v[16 * t + 8 * h] = static_cast<float>(from + t);
      auto kr = referenceRotated(k, 2, from, true);
      auto vr = referenceHalf(v);
      keys.insert(keys.end(), kr.begin(), kr.end());
      values.insert(values.end(), vr.begin(), vr.end());
      for (auto &head : ids)
        for (unsigned t = 0; t < step; ++t)
          head.push_back(from + t);
      const auto actual = attention.step(from, step, q, k, v);
      if (from) {
        const auto expected = referenceMaskedOutput(
          referenceRotated(q, 4, from, false), keys, values, ids);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t j = 0; j < expected.size(); ++j) {
          EXPECT_NEAR(actual[j], expected[j],
                      1e-5f + 1e-4f * std::abs(expected[j]))
            << from << " index " << j;
        }
      }
      ASSERT_EQ(attention.position(), from + step);
      // Fixed events at prefill and absolute positions 6, 8, 10, 12.
      // V[0] identifies the original token. Verify all K/V components before
      // using the retained ids as the next step's independent attention mask.
      const bool event =
        from == 0 || from == 6 || from == 8 || from == 10 || from == 12;
      const auto &key = attention.external(3), &value = attention.external(4);
      for (unsigned h = 0; h < 2; ++h) {
        std::vector<unsigned> next;
        for (size_t row = 0; row < (event ? 3 : ids[h].size()); ++row) {
          const auto at = row * 16 + h * 8;
          const float id = causallm::RKVView::of(value).at(row, h * 8);
          ASSERT_GE(id, 0);
          ASSERT_LT(id, from + step);
          const auto token = static_cast<unsigned>(id);
          ASSERT_NE(std::find(ids[h].begin(), ids[h].end(), token),
                    ids[h].end());
          if (row) {
            ASSERT_LT(next.back(), token);
          }
          next.push_back(token);
          for (size_t j = 0; j < 8; ++j) {
            EXPECT_EQ(causallm::RKVView::of(key).at(row, h * 8 + j),
                      keys[token * 16 + h * 8 + j])
              << at;
            EXPECT_EQ(causallm::RKVView::of(value).at(row, h * 8 + j),
                      values[token * 16 + h * 8 + j]);
          }
        }
        ASSERT_EQ(next.back(), from + step - 1);
        EXPECT_EQ(next[next.size() - 2], from + step - 2);
        ids[h] = next;
      }
    }
  }
}
} // namespace
