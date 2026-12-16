// SPDX-License-Identifier: Apache-2.0
/**
 * @file dropkv.cpp
 * @date 15 December 2026
 * @brief DropKV importance scoring and post-prefill selection.
 * @author jm020827 <jmsmlove02@snu.ac.kr>
 */
#include "dropkv.h"
#include <cpu_backend.h>
#include <nntrainer_log.h>

namespace causallm {
std::vector<double> DropKVState::scores(const std::vector<float> &q,
                                        const std::vector<float> &k,
                                        const std::vector<float> &v,
                                        unsigned int n, unsigned int d,
                                        unsigned int group, unsigned int window,
                                        float attention_scale) {
  if (!n || !d || !group || !window || window > n ||
      !std::isfinite(attention_scale) || attention_scale <= 0 ||
      k.size() != static_cast<size_t>(n) * d || v.size() != k.size() ||
      q.size() != static_cast<size_t>(group) * window * d)
    throw std::invalid_argument("Invalid DropKV score geometry");
  kvFinite(q);
  kvFinite(k);
  kvFinite(v);
  std::vector<double> result(n, 0.0), norm(n, 0.0);
  std::vector<float> p(n), output(d), dot(n);
  for (unsigned int t = 0; t < n; ++t)
    for (unsigned int j = 0; j < d; ++j) {
      const double a = v[static_cast<size_t>(t) * d + j];
      norm[t] += a * a;
    }
  for (unsigned int h = 0; h < group; ++h)
    for (unsigned int t = 0; t < window; ++t) {
      const auto *query = q.data() + (static_cast<size_t>(h) * window + t) * d;
      const auto visible = n - window + t + 1; // Tail-aligned causal mask.
      nntrainer::sgemv(0, false, visible, d, attention_scale, k.data(), d,
                       query, 1, 0.0f, p.data(), 1);
      double largest = -std::numeric_limits<double>::infinity();
      for (unsigned int i = 0; i < visible; ++i)
        largest = std::max(largest, static_cast<double>(p[i]));
      double sum = 0;
      for (unsigned int i = 0; i < visible; ++i) {
        p[i] = std::exp(p[i] - largest);
        sum += p[i];
      }
      if (!std::isfinite(sum) || sum <= 0)
        throw std::invalid_argument("Non-finite DropKV attention logits");
      for (unsigned int i = 0; i < visible; ++i)
        p[i] /= sum;
      nntrainer::sgemv(0, true, visible, d, 1.0f, v.data(), d, p.data(), 1,
                       0.0f, output.data(), 1);
      nntrainer::sgemv(0, false, visible, d, 1.0f, v.data(), d, output.data(),
                       1, 0.0f, dot.data(), 1);
      const double onorm =
        std::inner_product(output.begin(), output.end(), output.begin(), 0.0);
      for (unsigned int i = 0; i < visible; ++i) {
        const double distance = std::max(0.0, onorm + norm[i] - 2 * dot[i]);
        const double ratio = p[i] / (1.0 - p[i] + 1e-6);
        result[i] += ratio * ratio * distance / group;
      }
    }
  return result;
}

std::vector<double> DropKVState::pool(const std::vector<double> &s,
                                      unsigned int kernel,
                                      const std::string &kind) {
  if (!kernel || !(kernel % 2) || kernel > 65535 ||
      (kind != "max" && kind != "avg"))
    throw std::invalid_argument("DropKV pooling kernel must be positive odd");
  std::vector<double> result(s.size());
  const auto radius = kernel / 2;
  for (size_t i = 0; i < s.size(); ++i) {
    const auto start = i > radius ? i - radius : 0;
    const auto end = std::min(s.size(), i + radius + 1);
    if (kind == "max")
      result[i] = -std::numeric_limits<double>::infinity();
    for (size_t j = start; j < end; ++j)
      if (kind == "max")
        result[i] = std::max(result[i], s[j]);
      else
        result[i] += s[j] / kernel;
  }
  return result;
}

void DropKVState::afterAttention(CompactKVCache &cache,
                                 nntrainer::Tensor &query, unsigned int hq,
                                 unsigned int hk, unsigned int d,
                                 unsigned int step, float attention_scale) {
  auto pending = cache;
  pending.live += step;
  if (pending.next == 0) {
    const auto w = std::min(config.window, pending.prompt);
    const auto keep =
      std::min(pending.prompt,
               std::max(w, static_cast<unsigned int>(
                             std::floor(config.keep_ratio * pending.prompt))));
    const auto group = hq / hk;
    std::vector<std::vector<unsigned int>> ids(hk);
    const bool half_query =
      query.getDataType() == ml::train::TensorDim::DataType::FP16;
    for (unsigned int h = 0; h < hk; ++h) {
      std::vector<float> k, v, q(static_cast<size_t>(group) * w * d);
      pending.head(h, hk, d, k, v);
      for (unsigned int g = 0; g < group; ++g)
        for (unsigned int t = 0; t < w; ++t) {
          const size_t src =
            (static_cast<size_t>(pending.prompt - w + t) * hq + h * group + g) *
            d;
          float *dst = q.data() + (static_cast<size_t>(g) * w + t) * d;
          if (half_query) {
            const auto *bits = query.getData<uint16_t>();
            for (unsigned int j = 0; j < d; ++j)
              dst[j] = nntrainer::compute_fp16_to_fp32(bits[src + j]);
          } else {
            std::copy_n(query.getData<float>() + src, d, dst);
          }
        }
      auto s =
        pool(scores(q, k, v, pending.prompt, d, group, w, attention_scale),
             config.kernel, config.pooling);
      for (unsigned int t = pending.prompt - w; t < pending.prompt; ++t)
        s[t] = std::numeric_limits<double>::infinity();
      ids[h] = kvTop(s, keep);
    }
    pending.compact(ids, d, keep + cache.reserve);
    // One line per prefill: every layer keeps the same number of rows.
    if (pending.layer == 0)
      ml_logi("[DropKV layer=%u] prompt=%u retained=%u window=%u "
              "gqa=post_score_mean pool=%s allocated_kv_bytes=%zu",
              pending.layer, pending.prompt, pending.live, w,
              config.pooling.c_str(), pending.bytes());
  }
  pending.next += step;
  cache = std::move(pending);
}
} // namespace causallm
