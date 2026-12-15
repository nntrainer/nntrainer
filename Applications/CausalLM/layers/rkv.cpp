// SPDX-License-Identifier: Apache-2.0
/**
 * @file rkv.cpp
 * @date 18 November 2026
 * @author Racul <james1990a@sasa.hs.kr>
 * @bug No known bugs except for NYI items
 * @brief R-KV redundancy-aware KV cache compression for CPU causal attention
 * @see rkv.h
 */
#include <rkv.h>

#include <climits>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <thread_manager.h>

namespace causallm {

std::string RKVConfig::stripQuotes(const std::string &text) {
  if (text.size() >= 2 && text.front() == '"' && text.back() == '"')
    return text.substr(1, text.size() - 2);
  return text;
}

double RKVConfig::parseNumber(const std::string &text) {
  size_t used = 0;
  double number = 0.0;
  try {
    number = std::stod(text, &used);
  } catch (const std::exception &) {
    used = 0;
  }
  if (text.empty() || used != text.size() || !std::isfinite(number))
    throw std::invalid_argument("R-KV expects a number, got " + text);
  return number;
}

unsigned int RKVConfig::parseUnsigned(const std::string &text) {
  if (text.empty() || text.size() > 10 ||
      text.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("R-KV expects an unsigned integer, got " +
                                text);
  const unsigned long long value = std::stoull(text);
  if (value > UINT_MAX)
    throw std::invalid_argument("R-KV integer out of range: " + text);
  return static_cast<unsigned int>(value);
}

bool RKVConfig::parseBool(const std::string &text) {
  if (text == "true" || text == "1")
    return true;
  if (text == "false" || text == "0")
    return false;
  throw std::invalid_argument("R-KV expects a boolean, got " + text);
}

std::string RKVConfig::number(double value) {
  std::ostringstream text;
  text << std::setprecision(17) << value;
  const std::string exact = text.str();
  for (int digits = 1; digits < 17; ++digits) {
    std::ostringstream shorter;
    shorter << std::setprecision(digits) << value;
    if (std::stod(shorter.str()) == value)
      return shorter.str();
  }
  return exact;
}

void RKVConfig::set(const std::string &key, const std::string &raw) {
  const std::string value = stripQuotes(raw);
  if (key == "ratio") {
    ratio = parseNumber(value);
    if (!(ratio >= 0.0 && ratio < 1.0))
      throw std::invalid_argument("R-KV ratio must be in [0, 1), got " + value);
  } else if (key == "budget") {
    budget = parseUnsigned(value);
    if (!budget)
      throw std::invalid_argument("R-KV budget must be positive");
  } else if (key == "window") {
    window = parseUnsigned(value);
  } else if (key == "buffer") {
    buffer = parseUnsigned(value);
  } else if (key == "kernel") {
    kernel = parseUnsigned(value);
  } else if (key == "threshold") {
    threshold = parseNumber(value);
  } else if (key == "retain") {
    retain = parseUnsigned(value);
  } else if (key == "lambda") {
    lambda = parseNumber(value);
  } else if (key == "decode_compress") {
    decode_compress = parseBool(value);
  } else {
    throw std::invalid_argument("Unknown R-KV setting " + key);
  }
}

void RKVConfig::validate() const {
  if (!enabled())
    throw std::invalid_argument("R-KV requires ratio or budget");
  if (ratio >= 0.0 && budget)
    throw std::invalid_argument("R-KV takes ratio or budget, not both");
  if (!window || !buffer)
    throw std::invalid_argument("R-KV window and buffer must be positive");
  if (budget && budget <= window)
    throw std::invalid_argument("R-KV budget must exceed the window");
  if (kernel % 2 == 0)
    throw std::invalid_argument("R-KV kernel must be odd");
  if (!retain)
    throw std::invalid_argument("R-KV retain must be positive");
  if (!(lambda >= 0.0 && lambda <= 1.0))
    throw std::invalid_argument("R-KV lambda must be in [0, 1]");
  if (!(threshold >= -1.0 && threshold <= 1.0))
    throw std::invalid_argument("R-KV threshold must be in [-1, 1]");
}

std::string RKVConfig::serialize() const {
  std::ostringstream text;
  if (ratio >= 0.0)
    text << "ratio:" << number(ratio) << ';';
  if (budget)
    text << "budget:" << budget << ';';
  text << "window:" << window << ";buffer:" << buffer << ";kernel:" << kernel
       << ";threshold:" << number(threshold) << ";retain:" << retain
       << ";lambda:" << number(lambda)
       << ";decode_compress:" << (decode_compress ? 1 : 0);
  return text.str();
}

RKVConfig RKVConfig::parse(const std::string &serialized) {
  RKVConfig config;
  std::stringstream stream(serialized);
  std::string item;
  while (std::getline(stream, item, ';')) {
    const auto colon = item.find(':');
    if (colon == std::string::npos)
      throw std::invalid_argument("Malformed R-KV setting " + item);
    config.set(item.substr(0, colon), item.substr(colon + 1));
  }
  config.validate();
  return config;
}

std::string RKVConfig::describe(unsigned int prompt) const {
  std::ostringstream text;
  if (keepOnly()) {
    text << "keep prompt=" << prompt;
    return text.str();
  }
  if (ratio >= 0.0)
    text << "ratio=" << ratio << ' ';
  text << "budget=" << budgetFor(prompt) << " window=" << window
       << " buffer=" << buffer << " kernel=" << kernel << " lambda=" << lambda
       << " threshold=" << threshold << " retain=" << retain
       << " decode=" << (decode_compress ? 1 : 0) << " prompt=" << prompt;
  return text.str();
}

/**
 * @brief out[l] = sum_d x[d] * block[d * 8 + l]: dot products of x with the
 * 8 keys of one transposed [dim][8] block.
 */
static void rkvBlockDot(const float *x, const float *block, unsigned int dim,
                        float *out) {
#if defined(__AVX2__)
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                   _mm256_setzero_ps(), _mm256_setzero_ps()};
  unsigned int d = 0;
  for (; d + 4 <= dim; d += 4)
    for (unsigned int u = 0; u < 4; ++u) {
      const __m256 xv = _mm256_set1_ps(x[d + u]);
      const __m256 kv = _mm256_loadu_ps(block + (d + u) * kRKVLanes);
#if defined(__FMA__)
      acc[u] = _mm256_fmadd_ps(xv, kv, acc[u]);
#else
      acc[u] = _mm256_add_ps(acc[u], _mm256_mul_ps(xv, kv));
#endif
    }
  for (; d < dim; ++d)
    acc[0] = _mm256_add_ps(
      acc[0], _mm256_mul_ps(_mm256_set1_ps(x[d]),
                            _mm256_loadu_ps(block + d * kRKVLanes)));
  _mm256_storeu_ps(out, _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]),
                                      _mm256_add_ps(acc[2], acc[3])));
#elif defined(__ARM_NEON)
  float32x4_t lo[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  float32x4_t hi[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  unsigned int d = 0;
  for (; d + 2 <= dim; d += 2)
    for (unsigned int u = 0; u < 2; ++u) {
      const float *row = block + (d + u) * kRKVLanes;
#if defined(__aarch64__)
      lo[u] = vfmaq_n_f32(lo[u], vld1q_f32(row), x[d + u]);
      hi[u] = vfmaq_n_f32(hi[u], vld1q_f32(row + 4), x[d + u]);
#else
      lo[u] = vmlaq_n_f32(lo[u], vld1q_f32(row), x[d + u]);
      hi[u] = vmlaq_n_f32(hi[u], vld1q_f32(row + 4), x[d + u]);
#endif
    }
  for (; d < dim; ++d) {
    const float *row = block + d * kRKVLanes;
    lo[0] = vaddq_f32(lo[0], vmulq_n_f32(vld1q_f32(row), x[d]));
    hi[0] = vaddq_f32(hi[0], vmulq_n_f32(vld1q_f32(row + 4), x[d]));
  }
  vst1q_f32(out, vaddq_f32(lo[0], lo[1]));
  vst1q_f32(out + 4, vaddq_f32(hi[0], hi[1]));
#else
  float acc[kRKVLanes] = {0.0f};
  for (unsigned int d = 0; d < dim; ++d)
    for (unsigned int l = 0; l < kRKVLanes; ++l)
      acc[l] += x[d] * block[d * kRKVLanes + l];
  std::memcpy(out, acc, sizeof(acc));
#endif
}

void RKVPacked::pack(const RKVView &key, unsigned int n, unsigned int heads_kv,
                     unsigned int head_dim) {
  if (key.width != static_cast<size_t>(heads_kv) * head_dim)
    throw std::invalid_argument("R-KV key width mismatch");
  rows = n;
  heads = heads_kv;
  dim = head_dim;
  blocks = (n + kRKVLanes - 1) / kRKVLanes;
  data.assign(heads * headSize(), 0.0f);
  nntrainer::ThreadManager::Global().parallel_for(0, heads, [&](size_t g) {
    float *dst = head(static_cast<unsigned int>(g));
    for (unsigned int r = 0; r < n; ++r) {
      float *col = dst + static_cast<size_t>(r / kRKVLanes) * dim * kRKVLanes +
                   r % kRKVLanes;
      for (unsigned int d = 0; d < dim; ++d)
        col[d * kRKVLanes] = key.at(r, g * dim + d);
    }
  });
}

void rkvMaxPool1d(const float *in, unsigned int n, unsigned int kernel,
                  float *out) {
  const unsigned int half = kernel / 2;
  for (unsigned int c = 0; c < n; ++c) {
    const unsigned int begin = c > half ? c - half : 0;
    const unsigned int end = std::min(n, c + half + 1);
    float top = in[begin];
    for (unsigned int i = begin + 1; i < end; ++i)
      top = std::max(top, in[i]);
    out[c] = top;
  }
}

void rkvImportancePacked(const float *obs_q, unsigned int a,
                         unsigned int heads_q, const RKVPacked &key,
                         unsigned int cand, unsigned int kernel,
                         std::vector<float> &out) {
  const unsigned int heads_kv = key.heads;
  const unsigned int dim = key.dim;
  if (!a || !heads_kv || heads_q % heads_kv || cand > key.rows ||
      kernel % 2 == 0)
    throw std::invalid_argument("R-KV importance shape mismatch");
  out.assign(static_cast<size_t>(heads_kv) * cand, 0.0f);
  if (!cand)
    return;
  const unsigned int gqa = heads_q / heads_kv;
  const size_t q_width = static_cast<size_t>(heads_q) * dim;
  const unsigned int blocks = (cand + kRKVLanes - 1) / kRKVLanes;
  const float root = std::sqrt(static_cast<float>(dim));

  nntrainer::ThreadManager::Global().parallel_for(0, heads_kv, [&](size_t g) {
    const float *kt = key.head(static_cast<unsigned int>(g));
    std::vector<float> pooled(cand);
    std::vector<double> mean(cand, 0.0);
    float lane[kRKVLanes];
    for (unsigned int s = 0; s < a; ++s) {
      for (unsigned int r = 0; r < gqa; ++r) {
        const float *x = obs_q + s * q_width + (g * gqa + r) * dim;
        for (unsigned int b = 0; b < blocks; ++b) {
          rkvBlockDot(x, kt + static_cast<size_t>(b) * dim * kRKVLanes, dim,
                      lane);
          for (unsigned int l = 0; l < kRKVLanes; ++l) {
            const unsigned int c = b * kRKVLanes + l;
            if (c >= cand)
              break;
            const float v = lane[l] / root;
            pooled[c] = r == 0 ? v : std::max(pooled[c], v);
          }
        }
      }
      const float top = *std::max_element(pooled.begin(), pooled.end());
      double total = 0.0;
      for (auto &v : pooled) {
        v = std::exp(v - top);
        total += v;
      }
      for (unsigned int c = 0; c < cand; ++c)
        mean[c] += pooled[c] / total;
    }
    for (unsigned int c = 0; c < cand; ++c)
      pooled[c] = static_cast<float>(mean[c] / a);
    rkvMaxPool1d(pooled.data(), cand, kernel, out.data() + g * cand);
  });
}

void rkvRedundancyPacked(RKVPacked &key, float threshold, unsigned int beta,
                         std::vector<float> &out) {
  const unsigned int n = key.rows;
  const unsigned int heads = key.heads;
  const unsigned int dim = key.dim;
  if (!beta)
    throw std::invalid_argument("R-KV retain must be positive");
  if (!n) {
    out.clear();
    return;
  }
  // Even if every row qualifies, at most n positions can be retained.
  // Check both products before allocating any scratch or changing the output.
  const unsigned int effective_retain = std::min(beta, n);
  if (!heads || heads > std::numeric_limits<size_t>::max() / n)
    throw std::length_error("R-KV invalid redundancy geometry");
  const size_t cells = static_cast<size_t>(heads) * n;
  const size_t limit = std::min(std::vector<float>().max_size(),
                                std::vector<unsigned int>().max_size());
  if (cells > limit / effective_retain ||
      cells > std::vector<double>().max_size())
    throw std::length_error("R-KV redundancy scratch too large");
  const size_t slots = cells * effective_retain;
  out.assign(cells, 0.0f);
  auto &tm = nntrainer::ThreadManager::Global();
  std::vector<double> col(cells);

  // Unit keys in place and the uncorrected column sums sum_{i != j} S_ij.
  tm.parallel_for(0, heads, [&](size_t g) {
    float *kt = key.head(static_cast<unsigned int>(g));
    std::vector<double> sum(dim, 0.0);
    for (unsigned int j = 0; j < n; ++j) {
      float *k = kt + static_cast<size_t>(j / kRKVLanes) * dim * kRKVLanes +
                 j % kRKVLanes;
      double squares = 0.0;
      for (unsigned int d = 0; d < dim; ++d)
        squares += static_cast<double>(k[d * kRKVLanes]) * k[d * kRKVLanes];
      const float den = static_cast<float>(std::sqrt(squares)) + 1e-8f;
      for (unsigned int d = 0; d < dim; ++d) {
        k[d * kRKVLanes] /= den;
        sum[d] += k[d * kRKVLanes];
      }
    }
    for (unsigned int j = 0; j < n; ++j) {
      const float *k = kt +
                       static_cast<size_t>(j / kRKVLanes) * dim * kRKVLanes +
                       j % kRKVLanes;
      double dot = 0.0;
      double self = 0.0;
      for (unsigned int d = 0; d < dim; ++d) {
        const double v = k[d * kRKVLanes];
        dot += v * sum[d];
        self += v * v;
      }
      col[g * n + j] = dot - self;
    }
  });

  // Newest similar keys of every row, searched block by block from the end.
  const unsigned int threads = tm.getComputeThreadCount();
  const unsigned int chunks =
    std::max(1u, std::min(n, (4u * threads + heads - 1) / heads));
  std::vector<unsigned int> hit_j(slots);
  std::vector<float> hit_s(slots);
  std::vector<unsigned int> hits(cells);
  std::vector<float> first(cells); // S_i0, read when a row has no hit
  tm.parallel_for(0, static_cast<size_t>(heads) * chunks, [&](size_t u) {
    const unsigned int g = static_cast<unsigned int>(u / chunks);
    const unsigned int start = static_cast<unsigned int>(u % chunks);
    const float *kt = key.head(g);
    std::vector<float> x(dim);
    float lane[kRKVLanes];
    for (unsigned int i = start; i < n; i += chunks) {
      const float *ki = kt +
                        static_cast<size_t>(i / kRKVLanes) * dim * kRKVLanes +
                        i % kRKVLanes;
      for (unsigned int d = 0; d < dim; ++d)
        x[d] = ki[d * kRKVLanes];
      const size_t cell = static_cast<size_t>(g) * n + i;
      unsigned int found = 0;
      float s0 = 0.0f;
      for (unsigned int b = key.blocks; b-- > 0 && found < effective_retain;) {
        rkvBlockDot(x.data(), kt + static_cast<size_t>(b) * dim * kRKVLanes,
                    dim, lane);
        for (unsigned int l = kRKVLanes; l-- > 0;) {
          const unsigned int j = b * kRKVLanes + l;
          if (j >= n)
            continue;
          const float sim = j == i ? 0.0f : lane[l];
          if (j == 0)
            s0 = sim;
          if (sim > threshold) {
            hit_j[cell * effective_retain + found] = j;
            hit_s[cell * effective_retain + found] = sim;
            if (++found == effective_retain)
              break;
          }
        }
      }
      hits[cell] = found;
      first[cell] = s0;
    }
  });

  // Retention, column means and the softmax over all rows.
  tm.parallel_for(0, heads, [&](size_t g) {
    double *c = col.data() + g * n;
    for (unsigned int i = 0; i < n; ++i) {
      const size_t cell = g * n + i;
      if (!hits[cell])
        c[0] -= first[cell];
      for (unsigned int b = 0; b < hits[cell]; ++b)
        c[hit_j[cell * effective_retain + b]] -=
          hit_s[cell * effective_retain + b];
    }
    double top = -std::numeric_limits<double>::infinity();
    for (unsigned int j = 0; j < n; ++j)
      top = std::max(top, c[j] / n);
    double total = 0.0;
    for (unsigned int j = 0; j < n; ++j) {
      c[j] = std::exp(c[j] / n - top);
      total += c[j];
    }
    for (unsigned int j = 0; j < n; ++j)
      out[g * n + j] = static_cast<float>(c[j] / total);
  });
}

std::vector<std::vector<unsigned int>>
rkvSelect(const std::vector<float> &importance,
          const std::vector<float> &redundancy, unsigned int n,
          unsigned int window, unsigned int heads_kv, unsigned int budget,
          double lambda) {
  std::vector<std::vector<unsigned int>> keep(heads_kv);
  if (n <= budget || window >= budget) {
    for (auto &rows : keep) {
      rows.resize(n);
      std::iota(rows.begin(), rows.end(), 0u);
    }
    return keep;
  }
  const unsigned int cand = n - window;
  const unsigned int pick = budget - window;
  const bool use_i = lambda > 0.0;
  const bool use_r = lambda < 1.0;
  if ((use_i && importance.size() != static_cast<size_t>(heads_kv) * cand) ||
      (use_r && redundancy.size() != static_cast<size_t>(heads_kv) * n))
    throw std::invalid_argument("R-KV score size mismatch");
  const float wi = static_cast<float>(lambda);
  const float wr = static_cast<float>(1.0 - lambda);
  auto score = [&](unsigned int g, unsigned int c) {
    float z = 0.0f;
    if (use_i)
      z += importance[static_cast<size_t>(g) * cand + c] * wi;
    if (use_r)
      z -= redundancy[static_cast<size_t>(g) * n + c] * wr;
    return z;
  };
  auto top = [&](const std::vector<float> &z) {
    std::vector<unsigned int> order(cand);
    std::iota(order.begin(), order.end(), 0u);
    std::nth_element(order.begin(), order.begin() + pick, order.end(),
                     [&](unsigned int x, unsigned int y) {
                       return z[x] > z[y] || (z[x] == z[y] && x < y);
                     });
    order.resize(pick);
    std::sort(order.begin(), order.end());
    for (unsigned int r = cand; r < n; ++r)
      order.push_back(r);
    return order;
  };
  std::vector<float> z(cand);
  for (unsigned int g = 0; g < heads_kv; ++g) {
    for (unsigned int c = 0; c < cand; ++c)
      z[c] = score(g, c);
    keep[g] = top(z);
  }
  return keep;
}

void rkvCompact(unsigned char *data, size_t row_bytes, size_t head_bytes,
                const std::vector<std::vector<unsigned int>> &keep) {
  for (size_t g = 0; g < keep.size(); ++g) {
    const auto &rows = keep[g];
    for (size_t r = 0; r < rows.size(); ++r) {
      if (r && rows[r] <= rows[r - 1])
        throw std::invalid_argument("R-KV kept rows must ascend");
      if (rows[r] != r)
        std::memmove(data + r * row_bytes + g * head_bytes,
                     data + rows[r] * row_bytes + g * head_bytes, head_bytes);
    }
  }
}

size_t rkvReleaseRows(void *base, size_t row_bytes, size_t first_row,
                      size_t rows) {
#if defined(_WIN32) || (defined(ENABLE_CUDA) && ENABLE_CUDA == 1)
  (void)base;
  (void)row_bytes;
  (void)first_row;
  (void)rows;
  return 0;
#else
  const long page = ::sysconf(_SC_PAGESIZE);
  if (page <= 0 || base == nullptr || first_row >= rows)
    return 0;
  const uintptr_t mask = static_cast<uintptr_t>(page) - 1;
  const auto start = reinterpret_cast<uintptr_t>(base);
  const uintptr_t begin = (start + first_row * row_bytes + mask) & ~mask;
  const uintptr_t end = (start + rows * row_bytes) & ~mask;
  if (end <= begin || ::madvise(reinterpret_cast<void *>(begin), end - begin,
                                MADV_DONTNEED) != 0)
    return 0;
  return end - begin;
#endif
}

size_t rkvReleaseRows(nntrainer::Tensor &cache, size_t first_row) {
  if (cache.batch() != 1 || cache.channel() != 1 || cache.height() == 0)
    return 0;
  return rkvReleaseRows(cache.getData<unsigned char>(),
                        cache.bytes() / cache.height(), first_row,
                        cache.height());
}

std::vector<float> RKVState::observations() const {
  const size_t width = static_cast<size_t>(heads_q_) * head_dim_;
  std::vector<float> out(ring_rows_ * width);
  const unsigned int window = config_.window;
  const unsigned int oldest = (ring_head_ + window - ring_rows_) % window;
  for (unsigned int r = 0; r < ring_rows_; ++r)
    std::memcpy(out.data() + r * width,
                ring_.data() + ((oldest + r) % window) * width,
                width * sizeof(float));
  return out;
}

void RKVState::afterAttention(const nntrainer::Tensor &rotated_q,
                              nntrainer::Tensor &key, nntrainer::Tensor &value,
                              unsigned int heads_q, unsigned int heads_kv,
                              unsigned int head_dim, unsigned int from,
                              unsigned int step) {
  if (!enabled())
    return;
  if (from == 0) {
    heads_q_ = heads_q;
    heads_kv_ = heads_kv;
    head_dim_ = head_dim;
  }
  if (!heads_q || !heads_kv || heads_q % heads_kv || !head_dim ||
      heads_q != heads_q_ || heads_kv != heads_kv_ || head_dim != head_dim_ ||
      rotated_q.batch() != 1 || rotated_q.channel() != 1 ||
      rotated_q.height() != step ||
      rotated_q.width() != static_cast<size_t>(heads_q) * head_dim ||
      key.getDim() != value.getDim() || key.batch() != 1 ||
      key.channel() != 1 ||
      key.width() != static_cast<size_t>(heads_kv) * head_dim)
    throw std::invalid_argument("R-KV query/cache shape mismatch");

  const unsigned int n = static_cast<unsigned int>(from + step - removed_);
  rows_ = n;
  if (config_.keepOnly())
    return;
  pushQueries(rotated_q, step);

  const bool due =
    from == 0 || (config_.decode_compress && from % config_.buffer == 0);
  if (due && n > budget_)
    compress(key, value, n);
}

void RKVState::pushQueries(const nntrainer::Tensor &rotated_q,
                           unsigned int step) {
  const unsigned int window = config_.window;
  const size_t width = static_cast<size_t>(heads_q_) * head_dim_;
  if (ring_.size() != window * width) {
    ring_.assign(window * width, 0.0f);
    ring_rows_ = ring_head_ = 0;
  }
  const RKVView q = RKVView::of(rotated_q);
  for (unsigned int r = step > window ? step - window : 0; r < step; ++r) {
    float *slot = ring_.data() + ring_head_ * width;
    for (size_t c = 0; c < width; ++c)
      slot[c] = q.at(r, c);
    ring_head_ = (ring_head_ + 1) % window;
    ring_rows_ = std::min(window, ring_rows_ + 1);
  }
}

void RKVState::compress(nntrainer::Tensor &key, nntrainer::Tensor &value,
                        unsigned int n) {
  const unsigned int window = config_.window;
  // n > budget > window rows were processed, so the window is full.
  if (ring_rows_ != window || n <= window)
    throw std::logic_error("R-KV observation window is not full");
  const unsigned int cand = n - window;

  RKVPacked packed;
  packed.pack(RKVView::of(key), n, heads_kv_, head_dim_);
  std::vector<float> importance;
  if (config_.lambda > 0.0) {
    const auto obs = observations();
    rkvImportancePacked(obs.data(), window, heads_q_, packed, cand,
                        config_.kernel, importance);
  }
  std::vector<float> redundancy;
  if (config_.lambda < 1.0)
    rkvRedundancyPacked(packed, static_cast<float>(config_.threshold),
                        config_.retain, redundancy);
  packed = RKVPacked();

  const auto keep = rkvSelect(importance, redundancy, n, window, heads_kv_,
                              budget_, config_.lambda);

  const RKVView view = RKVView::of(key);
  if (RKVView::of(value).dtype != view.dtype)
    throw std::invalid_argument("R-KV key and value types differ");
  const size_t element = view.elementSize();
  const size_t row_bytes = view.width * element;
  const size_t head_bytes = static_cast<size_t>(head_dim_) * element;
  unsigned char *key_data = key.getData<unsigned char>();
  unsigned char *value_data = value.getData<unsigned char>();
  rkvCompact(key_data, row_bytes, head_bytes, keep);
  rkvCompact(value_data, row_bytes, head_bytes, keep);
  const unsigned int kept = static_cast<unsigned int>(keep[0].size());
  removed_ += n - kept;
  rows_ = kept;
  ++events_;
  rkvReleaseRows(key_data, row_bytes, kept, n);
  rkvReleaseRows(value_data, row_bytes, kept, n);
}

} // namespace causallm
