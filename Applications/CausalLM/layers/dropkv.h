// SPDX-License-Identifier: Apache-2.0
/**
 * @file dropkv.h
 * @date 22 October 2026
 * @brief DropKV CPU reference scorer, arXiv:2610.22130v1.
 * @author jm020827 <jmsmlove02@snu.ac.kr>
 * @bug No known bugs except for NYI items
 */
#ifndef __CAUSALLM_DROPKV_H__
#define __CAUSALLM_DROPKV_H__
#include "compact_kv.h"
#ifndef WIN_EXPORT
#ifdef _WIN32
#define WIN_EXPORT __declspec(dllexport)
#else
#define WIN_EXPORT
#endif
#endif

namespace causallm {
struct DropKVConfig {
  double keep_ratio = 0.1;
  unsigned int window = 8, kernel = 11;
  std::string pooling = "max";
  void validate() const {
    if (!std::isfinite(keep_ratio) || keep_ratio <= 0 || keep_ratio > 1 ||
        !window || !kernel || !(kernel % 2) || kernel > 65535 ||
        (pooling != "max" && pooling != "avg"))
      throw std::invalid_argument("DropKV requires keep_ratio in (0,1], "
                                  "positive window, odd kernel <= 65535");
  }
};

class DropKVState {
public:
  DropKVConfig config;
  bool active = false;
  bool enabled() const { return active; }

  /**
   * @brief Sum squared single-token output perturbations, then mean over GQA.
   * @details Q is [group,window,dim], K/V [sequence,dim]. One attention row is
   * materialized at a time; values are converted once per KV head. The CPU
   * port uses FP32 Q and half K/V, without GPU/BF16 probability rounding.
   */
  WIN_EXPORT static std::vector<double>
  scores(const std::vector<float> &q, const std::vector<float> &k,
         const std::vector<float> &v, unsigned int n, unsigned int d,
         unsigned int group, unsigned int window, float attention_scale);

  /** @brief Paper Algorithm 1 uses max; standalone code uses padded average. */
  WIN_EXPORT static std::vector<double> pool(const std::vector<double> &s,
                                             unsigned int kernel,
                                             const std::string &kind = "max");

  WIN_EXPORT void afterAttention(CompactKVCache &cache,
                                 nntrainer::Tensor &query, unsigned int hq,
                                 unsigned int hk, unsigned int d,
                                 unsigned int step, float attention_scale);
};
} // namespace causallm
#endif
