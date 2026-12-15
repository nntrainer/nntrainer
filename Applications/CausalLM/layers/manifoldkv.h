// SPDX-License-Identifier: Apache-2.0
/**
 * @file manifoldkv.h
 * @date 22 October 2026
 * @brief ManifoldKV Algorithms 1/2, arXiv:2602.08343v1.
 * @author jm020827 <jmsmlove02@snu.ac.kr>
 * @bug No known bugs except for NYI items
 */
#ifndef __CAUSALLM_MANIFOLDKV_H__
#define __CAUSALLM_MANIFOLDKV_H__
#include "compact_kv.h"
#ifndef WIN_EXPORT
#ifdef _WIN32
#define WIN_EXPORT __declspec(dllexport)
#else
#define WIN_EXPORT
#endif
#endif

namespace causallm {
struct ManifoldKVConfig {
  double keep_ratio = 0.8;
  unsigned int centroid_window = 0;
  void validate() const {
    if (!std::isfinite(keep_ratio) || keep_ratio <= 0 || keep_ratio > 1)
      throw std::invalid_argument("ManifoldKV keep_ratio must be in (0, 1]");
  }
};

class ManifoldKVState {
public:
  ManifoldKVConfig config;

  WIN_EXPORT static std::vector<double> scores(const std::vector<float> &keys,
                                               unsigned int n, unsigned int d,
                                               unsigned int window);
  WIN_EXPORT void afterAttention(CompactKVCache &cache, unsigned int heads,
                                 unsigned int dim, unsigned int step) const;
};
} // namespace causallm
#endif
