// SPDX-License-Identifier: Apache-2.0
/**
 * @file compact_kv.h
 * @date 22 October 2026
 * @brief Manager-owned, physically compact half-precision KV storage.
 * @author jm020827 <jmsmlove02@snu.ac.kr>
 * @bug No known bugs except for NYI items
 */
#ifndef __CAUSALLM_COMPACT_KV_H__
#define __CAUSALLM_COMPACT_KV_H__

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fp16.h>
#include <tensor.h>

namespace causallm {

inline unsigned int kvUnsigned(const std::string &s) {
  if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("KV setting requires an unsigned integer");
  const auto n = std::stoull(s);
  if (n > std::numeric_limits<unsigned int>::max())
    throw std::out_of_range("KV setting exceeds unsigned int");
  return static_cast<unsigned int>(n);
}

inline double kvRatio(const std::string &s) {
  std::istringstream input(s);
  input.imbue(std::locale::classic());
  double n;
  if (!(input >> std::noskipws >> n) || !input.eof() || !std::isfinite(n) ||
      n <= 0 || n > 1)
    throw std::invalid_argument("KV keep_ratio must be in (0, 1]");
  return n;
}

inline void kvFinite(const std::vector<float> &values) {
  for (const auto x : values)
    if (!std::isfinite(x))
      throw std::invalid_argument("Non-finite compressed KV input");
}

/** @brief Saturate finite FP32 values that overflow the half storage format.
 * @details Call only after validating the FP32 source and before attention
 * reads the cache. Ordinary half values remain bit-for-bit unchanged.
 */
inline void kvSaturateHalf(nntrainer::Tensor &tensor) {
  auto *bits = reinterpret_cast<uint16_t *>(tensor.getData());
  for (size_t i = 0; i < tensor.size(); ++i)
    if ((bits[i] & 0x7fff) == 0x7c00)
      bits[i] = (bits[i] & 0x8000) | 0x7bff;
}

/** @brief Stable top-k, followed by chronological physical storage. */
inline std::vector<unsigned int> kvTop(const std::vector<double> &scores,
                                       unsigned int keep) {
  if (keep > scores.size())
    throw std::invalid_argument("KV budget exceeds candidate count");
  for (const auto s : scores)
    if (std::isnan(s))
      throw std::invalid_argument("Non-finite KV importance score");
  std::vector<unsigned int> ids(scores.size());
  std::iota(ids.begin(), ids.end(), 0u);
  std::partial_sort(ids.begin(), ids.begin() + keep, ids.end(),
                    [&](unsigned int a, unsigned int b) {
                      return scores[a] == scores[b] ? a < b
                                                    : scores[a] > scores[b];
                    });
  ids.resize(keep);
  std::sort(ids.begin(), ids.end());
  return ids;
}

/**
 * @brief Per-layer storage owned by KVCacheManager.
 * @details Attention borrows this object for a sequence and creates only
 * short-lived tensor views. next is the absolute RoPE position; live is the
 * physical cache length. Replacements commit both tensors together.
 */
class CompactKVCache {
public:
  using Allocator = nntrainer::Tensor (*)(const ml::train::TensorDim &);
  static nntrainer::Tensor createTensor(const ml::train::TensorDim &dim) {
    return nntrainer::Tensor(dim, true);
  }
  nntrainer::Tensor key, value;
  unsigned int prompt = 0, next = 0, live = 0, layer = 0;
  unsigned int reserve = 0;

  void reset(unsigned int length) {
    if (!length)
      throw std::invalid_argument("Compressed KV requires a nonempty prompt");
    prompt = length;
    next = live = 0;
    key = nntrainer::Tensor();
    value = nntrainer::Tensor();
  }

  void checkStep(unsigned int from, unsigned int step,
                 unsigned int limit) const {
    if (!prompt || from != next || !step || step != (next ? 1u : prompt))
      throw std::invalid_argument(
        "Compressed KV requires full fresh prefill then consecutive decode");
    if (from >= limit || step > limit - from)
      throw std::out_of_range("Compressed KV exceeds logical sequence limit");
  }

  void allocate(unsigned int rows, unsigned int width,
                Allocator allocator = createTensor) {
    if (!rows || !width)
      throw std::invalid_argument("Empty compressed KV allocation");
#ifdef ENABLE_FP16
    const auto dtype = ml::train::TensorDim::DataType::FP16;
#else
    const auto dtype = ml::train::TensorDim::DataType::UINT16;
#endif
    const ml::train::TensorDim dim(1, 1, rows, width,
                                   ml::train::TensorDim::Format::NCHW, dtype);
    auto new_key = allocator(dim);
    auto new_value = allocator(dim);
    key = std::move(new_key);
    value = std::move(new_value);
  }

  /** @brief Materialize one head once, outside the scoring inner loops. */
  void head(unsigned int h, unsigned int heads, unsigned int dim,
            std::vector<float> &k, std::vector<float> &v) const {
    readHead(h, heads, dim, k, &v);
  }

  /** @brief Materialize keys only for centroid scoring. */
  void keyHead(unsigned h, unsigned heads, unsigned dim,
               std::vector<float> &k) const {
    readHead(h, heads, dim, k, nullptr);
  }

private:
  void readHead(unsigned h, unsigned heads, unsigned dim, std::vector<float> &k,
                std::vector<float> *v) const {
    if (!heads || h >= heads || !dim ||
        static_cast<size_t>(heads) > std::numeric_limits<size_t>::max() / dim ||
        key.width() != static_cast<size_t>(heads) * dim || live > key.height())
      throw std::invalid_argument("Invalid compressed KV head geometry");
    k.resize(static_cast<size_t>(live) * dim);
    if (v)
      v->resize(k.size());
    const auto *kp = reinterpret_cast<const uint16_t *>(key.getData());
    const auto *vp =
      v ? reinterpret_cast<const uint16_t *>(value.getData()) : nullptr;
    for (unsigned int t = 0; t < live; ++t)
      for (unsigned int j = 0; j < dim; ++j) {
        const size_t src = static_cast<size_t>(t) * key.width() +
                           static_cast<size_t>(h) * dim + j;
        const size_t dst = static_cast<size_t>(t) * dim + j;
        k[dst] = nntrainer::compute_fp16_to_fp32(kp[src]);
        if (v)
          (*v)[dst] = nntrainer::compute_fp16_to_fp32(vp[src]);
      }
    kvFinite(k);
    if (v)
      kvFinite(*v);
  }

public:
  /** @brief Gather identical K/V indices per head into a smaller allocation. */
  void compact(const std::vector<std::vector<unsigned int>> &ids,
               unsigned int dim, unsigned int capacity,
               Allocator allocator = createTensor) {
    if (ids.empty() || !dim ||
        ids.size() > std::numeric_limits<size_t>::max() / dim ||
        key.width() != ids.size() * dim || ids.front().empty() ||
        capacity < ids.front().size())
      throw std::invalid_argument("Invalid compressed KV selection geometry");
    const auto keep = ids.front().size();
    for (const auto &head_ids : ids) {
      if (head_ids.size() != keep ||
          !std::is_sorted(head_ids.begin(), head_ids.end()) ||
          std::adjacent_find(head_ids.begin(), head_ids.end()) !=
            head_ids.end())
        throw std::invalid_argument("KV indices must be unique and ordered");
      for (const auto id : head_ids)
        if (id >= live)
          throw std::out_of_range("KV selection exceeds live rows");
    }
    CompactKVCache replacement;
    replacement.allocate(capacity, key.width(), allocator);
    const auto *kp = reinterpret_cast<const uint16_t *>(key.getData());
    const auto *vp = reinterpret_cast<const uint16_t *>(value.getData());
    auto *ko = reinterpret_cast<uint16_t *>(replacement.key.getData());
    auto *vo = reinterpret_cast<uint16_t *>(replacement.value.getData());
    for (size_t h = 0; h < ids.size(); ++h)
      for (size_t t = 0; t < keep; ++t) {
        const size_t src =
          static_cast<size_t>(ids[h][t]) * key.width() + h * dim;
        const size_t dst = t * key.width() + h * dim;
        std::memcpy(ko + dst, kp + src, dim * sizeof(uint16_t));
        std::memcpy(vo + dst, vp + src, dim * sizeof(uint16_t));
      }
    key = std::move(replacement.key);
    value = std::move(replacement.value);
    live = static_cast<unsigned int>(keep);
  }

  size_t bytes() const {
    return static_cast<size_t>(key.height()) * key.width() * 2 *
           sizeof(uint16_t);
  }
};
} // namespace causallm
#endif
