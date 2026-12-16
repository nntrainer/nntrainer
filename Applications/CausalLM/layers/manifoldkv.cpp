// SPDX-License-Identifier: Apache-2.0
/** @file manifoldkv.cpp
 * @brief Euclidean distance from the global or window-local centroid.
 * @author jm020827 <jmsmlove02@snu.ac.kr>
 */
#include "manifoldkv.h"
#include <nntrainer_log.h>

namespace causallm {
std::vector<double> ManifoldKVState::scores(const std::vector<float> &keys,
                                            unsigned int n, unsigned int d,
                                            unsigned int window) {
  if (!n || !d || keys.size() != static_cast<size_t>(n) * d)
    throw std::invalid_argument("Invalid ManifoldKV key geometry");
  kvFinite(keys);
  std::vector<double> result(n), mean(d);
  const auto width = window ? window : n;
  for (unsigned int start = 0; start < n;) {
    const auto end = start + std::min(width, n - start);
    std::fill(mean.begin(), mean.end(), 0.0);
    for (unsigned int t = start; t < end; ++t)
      for (unsigned int j = 0; j < d; ++j)
        mean[j] += keys[static_cast<size_t>(t) * d + j] / (end - start);
    for (unsigned int t = start; t < end; ++t) {
      double sum = 0;
      for (unsigned int j = 0; j < d; ++j) {
        const double delta = keys[static_cast<size_t>(t) * d + j] - mean[j];
        sum += delta * delta;
      }
      result[t] = std::sqrt(sum);
    }
    start = end;
  }
  return result;
}

void ManifoldKVState::afterAttention(CompactKVCache &cache, unsigned int heads,
                                     unsigned int dim,
                                     unsigned int step) const {
  auto pending = cache;
  pending.live += step;
  if (!pending.next) {
    const auto keep = std::max(1u, static_cast<unsigned int>(std::floor(
                                     config.keep_ratio * pending.live)));
    std::vector<std::vector<unsigned int>> ids(heads);
    for (unsigned h = 0; h < heads; ++h) {
      std::vector<float> keys;
      pending.keyHead(h, heads, dim, keys);
      ids[h] =
        kvTop(scores(keys, pending.live, dim, config.centroid_window), keep);
    }
    pending.compact(ids, dim, keep + pending.reserve);
    if (!pending.layer)
      ml_logi(
        "[ManifoldKV layer=%u] prompt=%u retained=%u allocated_kv_bytes=%zu",
        pending.layer, pending.prompt, pending.live, pending.bytes());
  }
  pending.next += step;
  cache = std::move(pending);
}
} // namespace causallm
