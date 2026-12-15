// SPDX-License-Identifier: Apache-2.0
/**
 * @file rkv.h
 * @date 18 November 2026
 * @author Racul <james1990a@sasa.hs.kr>
 * @bug No known bugs except for NYI items
 * @brief R-KV redundancy-aware KV cache compression for CPU causal attention
 * @note C++ implementation of "R-KV: Redundancy-aware KV Cache Compression
 *       for Reasoning Models" (Cai et al., NeurIPS 2025, arXiv 2505.24133)
 *       after its official HuggingFace code (github.com/Zefan-Cai/R-KV:
 *       rkv/compression/r1_kv.py, rkv/utils.py, rkv/modeling.py):
 *       decoding-time compression with a budget and a buffer (Sec. 3.1),
 *       the observation query window (Sec. 3.2), importance from the
 *       observation attention with GQA pooling (Eq. 1-4, App. A.2),
 *       redundancy from key cosine similarity with the recent-copy retention
 *       (Eq. 5-6) and the joint selection Z = lambda I - (1 - lambda) R
 *       (Eq. 7, Alg. 1). The redundancy equals cal_similarity() without the
 *       n x n matrix: column sums come from the summed unit keys and only the
 *       retained entries are searched, newest first.
 * @note Compression bounds the attended rows on every platform. Returning the
 *       freed rows to the system (madvise) is POSIX only: on Windows and in
 *       CUDA builds rkvReleaseRows() is a no-op and peak memory does not drop.
 */
#ifndef __CAUSALLM_RKV_H__
#define __CAUSALLM_RKV_H__

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <fp16.h>
#include <tensor.h>

#ifndef WIN_EXPORT
#ifdef _WIN32
#define WIN_EXPORT __declspec(dllexport)
#else
#define WIN_EXPORT
#endif
#endif

namespace causallm {

/** @brief Keys per transposed block of the similarity kernels. */
constexpr unsigned int kRKVLanes = 8;

/**
 * @brief Runtime settings of the "rkv" nntr_config object. Exactly one of
 * ratio or budget enables R-KV; ratio 0 keeps every row (page release only).
 */
struct WIN_EXPORT RKVConfig {
  double ratio = -1.0;         /**< < 0: unset, 0: keep, else 1 - B / prompt */
  unsigned int budget = 0;     /**< 0: unset, else the fixed B_budget */
  unsigned int window = 8;     /**< alpha: observation queries and kept tail */
  unsigned int buffer = 128;   /**< B_buffer: decode re-compression interval */
  unsigned int kernel = 7;     /**< importance max-pool size (odd) */
  double threshold = 0.5;      /**< T: similar-token threshold */
  unsigned int retain = 1;     /**< beta: recent similar tokens retained */
  double lambda = 0.1;         /**< importance weight of Z */
  bool decode_compress = true; /**< false: compress after the prefill only */

  bool enabled() const { return ratio >= 0.0 || budget != 0; }
  bool keepOnly() const { return ratio == 0.0; }

  /** @brief B for a prompt: the fixed budget, or max(window + 1, t (1 - r)).
   */
  unsigned int budgetFor(unsigned int prompt) const {
    if (budget)
      return budget;
    const auto kept =
      static_cast<unsigned int>(static_cast<double>(prompt) * (1.0 - ratio));
    return std::max(window + 1, kept);
  }

  static std::string stripQuotes(const std::string &text);

  /** @brief Parse a finite number. */
  static double parseNumber(const std::string &text);

  /** @brief Parse an unsigned int without truncation or wraparound. */
  static unsigned int parseUnsigned(const std::string &text);

  static bool parseBool(const std::string &text);

  /** @brief Shortest text that parses back to the same double. */
  static std::string number(double value);

  /** @brief Apply one setting given as its JSON key and textual value. */
  void set(const std::string &key, const std::string &raw);

  /** @brief Reject settings outside the ranges of the paper and the code. */
  void validate() const;

  /** @brief One-line form for a layer property ("key:value;..."). */
  std::string serialize() const;

  static RKVConfig parse(const std::string &serialized);

  /** @brief Body of the "[R-KV] ..." run log line. */
  std::string describe(unsigned int prompt) const;
};

/* ------------------------------------------------------------------------ */
/* Pure helpers                                                             */
/* ------------------------------------------------------------------------ */

/**
 * @brief Read-only view of a [rows, width] cache or query buffer of FP32,
 * FP16 bits in UINT16 (ENABLE_FP16 off) or _FP16 storage.
 */
struct RKVView {
  const unsigned char *data = nullptr;
  nntrainer::Tdatatype dtype = nntrainer::Tdatatype::FP32;
  size_t width = 0; /**< elements per row */

  static RKVView of(const nntrainer::Tensor &tensor) {
    RKVView view;
    view.data = tensor.getData<unsigned char>();
    view.dtype = tensor.getDataType();
    view.width = tensor.width();
    if (view.dtype != nntrainer::Tdatatype::FP32 && !view.half())
      throw std::invalid_argument("R-KV needs FP32 or 16-bit tensors");
    return view;
  }

  bool half() const {
    return dtype == nntrainer::Tdatatype::UINT16
#ifdef ENABLE_FP16
           || dtype == nntrainer::Tdatatype::FP16
#endif
      ;
  }

  size_t elementSize() const { return half() ? 2 : 4; }

  float at(size_t row, size_t column) const {
    const size_t index = row * width + column;
    if (!half())
      return reinterpret_cast<const float *>(data)[index];
    return nntrainer::compute_fp16_to_fp32(
      reinterpret_cast<const uint16_t *>(data)[index]);
  }
};

/**
 * @brief Keys of every KV head in FP32, transposed in blocks of 8 rows:
 * [heads][ceil(rows / 8)][dim][8], zero padded. One copy serves the
 * importance (raw keys) and then the redundancy (normalized in place).
 */
struct WIN_EXPORT RKVPacked {
  unsigned int rows = 0;
  unsigned int heads = 0;
  unsigned int dim = 0;
  unsigned int blocks = 0;
  std::vector<float> data;

  size_t headSize() const {
    return static_cast<size_t>(blocks) * dim * kRKVLanes;
  }
  float *head(unsigned int g) { return data.data() + g * headSize(); }
  const float *head(unsigned int g) const {
    return data.data() + g * headSize();
  }
  float at(unsigned int g, unsigned int row, unsigned int d) const {
    return head(
      g)[(static_cast<size_t>(row / kRKVLanes) * dim + d) * kRKVLanes +
         row % kRKVLanes];
  }

  /** @brief Pack rows [0, n) of a [rows, heads_kv * head_dim] cache. */
  void pack(const RKVView &key, unsigned int n, unsigned int heads_kv,
            unsigned int head_dim);
};

/**
 * @brief F.max_pool1d(x, kernel, stride=1, padding=kernel // 2) of one row:
 * the padding never wins (it is -inf).
 */
WIN_EXPORT void rkvMaxPool1d(const float *in, unsigned int n,
                             unsigned int kernel, float *out);

/**
 * @brief M3 on packed raw keys. For every KV head: the logits of the a
 * observation queries over the cand candidate keys (/ sqrt(D)), max-pooled
 * over the GQA group, softmax over the candidates, mean over the observations,
 * then the 1D max-pool (r1_kv.py with compute_attention_scores()).
 * @param obs_q rotated observation queries [a][heads_q * dim], FP32
 * @param out [heads * cand]
 */
WIN_EXPORT void rkvImportancePacked(const float *obs_q, unsigned int a,
                                    unsigned int heads_q, const RKVPacked &key,
                                    unsigned int cand, unsigned int kernel,
                                    std::vector<float> &out);

/**
 * @brief M4 on packed keys, which are normalized in place. Equals
 * cal_similarity(threshold, retain_direction="last") for beta = 1 on the
 * code axis: k / (|k| + 1e-8), S = K K^T with a zero diagonal, S[i, j*] = 0
 * for the largest j* with S[i, j*] > T (j* = 0 when there is none), then the
 * softmax over j of the column means. Column sums come from k_j . sum_i k_i;
 * each row searches its newest similar keys and stops after beta of them.
 * @param out [heads * rows]
 */
WIN_EXPORT void rkvRedundancyPacked(RKVPacked &key, float threshold,
                                    unsigned int beta, std::vector<float> &out);

/**
 * @brief M5. Z = lambda I - (1 - lambda) R over the candidates [0, n -
 * window); each KV head keeps its top (budget - window) candidates (ties: the
 * smaller index) and the last window rows, in ascending order (r1_kv.py).
 * @param importance [heads_kv * (n - window)], unused when lambda == 0
 * @param redundancy [heads_kv * n], unused when lambda == 1
 */
WIN_EXPORT std::vector<std::vector<unsigned int>>
rkvSelect(const std::vector<float> &importance,
          const std::vector<float> &redundancy, unsigned int n,
          unsigned int window, unsigned int heads_kv, unsigned int budget,
          double lambda);

/**
 * @brief Move each KV head's kept rows of a [rows, Hkv * head_bytes] buffer
 * to the front: row r of head g becomes old row keep[g][r]. Kept rows ascend,
 * so every source row is read before it can be overwritten.
 */
WIN_EXPORT void rkvCompact(unsigned char *data, size_t row_bytes,
                           size_t head_bytes,
                           const std::vector<std::vector<unsigned int>> &keep);

/**
 * @brief Return the physical pages of rows [first_row, rows) of a contiguous
 * [rows, row_bytes] buffer to the system. The rows read as zero on Linux and
 * are faulted in again when written. Only whole pages are released.
 * @note No-op on Windows and in CUDA builds, whose KV may be managed memory.
 * @return released bytes
 */
WIN_EXPORT size_t rkvReleaseRows(void *base, size_t row_bytes, size_t first_row,
                                 size_t rows);

/** @brief rkvReleaseRows() on a [1, 1, rows, width] cache tensor. */
WIN_EXPORT size_t rkvReleaseRows(nntrainer::Tensor &cache, size_t first_row);

/* ------------------------------------------------------------------------ */
/* Per-layer state                                                          */
/* ------------------------------------------------------------------------ */

/**
 * @brief Layer-local R-KV state (M1, M2). After each step's attention it
 * records the rotated queries of the observation window and, after the
 * prefill and at every decode position divisible by the buffer, compresses
 * the cache to the budget: each KV head's kept rows move to the front in
 * position order and the freed rows are released. Physical row of an
 * absolute position u is u - removed(); RoPE keeps the absolute position.
 */
class WIN_EXPORT RKVState {
public:
  bool enabled() const { return config_.enabled(); }
  const RKVConfig &config() const { return config_; }

  /**
   * @brief Consume "rkv" (serialized config) and "rkv_run" (the prompt
   * length); both reset the per-run state.
   */
  bool consumeProperty(const std::string &key, const std::string &value) {
    if (key == "rkv") {
      config_ = RKVConfig::parse(value);
    } else if (key == "rkv_run") {
      prompt_ = RKVConfig::parseUnsigned(value);
      if (!prompt_)
        throw std::invalid_argument("Invalid rkv_run " + value);
    } else {
      return false;
    }
    resetRun();
    return true;
  }

  /** @brief Validate a step before K/V are written or RoPE is applied and
   * record the next absolute position. */
  void checkStep(unsigned int from, unsigned int step, size_t capacity,
                 unsigned int max_position) {
    if (!enabled())
      return;
    if (!prompt_ || from != next_ || step != (next_ ? 1u : prompt_))
      throw std::invalid_argument("R-KV requires one full prefill followed "
                                  "by consecutive single tokens");
    if (from > max_position || step > max_position - from)
      throw std::out_of_range("R-KV step exceeds the RoPE position limit");
    const size_t row = from - removed_;
    if (row > capacity || step > capacity - row)
      throw std::out_of_range("R-KV step exceeds the cache capacity");
    next_ = from + step;
  }

  /**
   * @brief After a step's attention (which read the uncompressed cache):
   * update the observation queries, then compress when due.
   * @param rotated_q this step's query after RoPE [1, 1, step, Hq * D]
   * @param key, value full cache tensors [1, 1, capacity, Hkv * D]
   * @param from absolute position of the step's first token
   */
  void afterAttention(const nntrainer::Tensor &rotated_q,
                      nntrainer::Tensor &key, nntrainer::Tensor &value,
                      unsigned int heads_q, unsigned int heads_kv,
                      unsigned int head_dim, unsigned int from,
                      unsigned int step);

  size_t removed() const { return removed_; }
  unsigned int rows() const { return rows_; }
  unsigned int budget() const { return budget_; }
  unsigned int events() const { return events_; }

  /** @brief Observation queries [rows][Hq * D], oldest first. */
  std::vector<float> observations() const;

private:
  void resetRun() {
    next_ = 0;
    removed_ = 0;
    rows_ = 0;
    events_ = 0;
    budget_ = enabled() && prompt_ ? config_.budgetFor(prompt_) : 0;
    heads_q_ = heads_kv_ = head_dim_ = 0;
    ring_.clear();
    ring_rows_ = ring_head_ = 0;
  }

  void pushQueries(const nntrainer::Tensor &rotated_q, unsigned int step);
  void compress(nntrainer::Tensor &key, nntrainer::Tensor &value,
                unsigned int n);

  RKVConfig config_;
  unsigned int prompt_ = 0;
  unsigned int budget_ = 0;
  unsigned int next_ = 0;
  unsigned int rows_ = 0;
  unsigned int events_ = 0;
  size_t removed_ = 0;
  unsigned int heads_q_ = 0;
  unsigned int heads_kv_ = 0;
  unsigned int head_dim_ = 0;
  std::vector<float> ring_; /**< [window][Hq * D], circular */
  unsigned int ring_rows_ = 0;
  unsigned int ring_head_ = 0; /**< next slot */
};

} // namespace causallm

#endif // __CAUSALLM_RKV_H__
