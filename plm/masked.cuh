// Leave one residue out at a time. Only the final, normalized state at the
// masked position reaches the language-model head.
#pragma once
#include "../af3/src/kshard.h"
#include "esmc.cuh"
#include "esm2.cuh"
#include "safetensors.cuh"

namespace masked {
__global__ void maskK(const int* tokens, int* ids, int length, int first, int copies, int* positions)
#if LF_OWN(0)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= length * copies) return;
  int row = i / length, pos = i % length;
  if (positions) positions[i] = pos;
  // BOS is at zero. Repeat the last mask in any unused rows of the final group.
  ids[i] = pos == min(first + row + 1, length - 2) ? 32 : tokens[pos];
}
#else
;
#endif

__global__ void biasGeluK(float* x, const float* bias, int rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)rows * C) x[i] = geluF(x[i] + bias[i % C]);
}
#else
;
#endif

// Published weights are [out, in]. Keep the head in FP32 for all tower modes.
inline void project(const float* x, const float* w, float* y, int n, int in, int out) {
  const float one = 1.f, zero = 0.f;
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w, CUDA_R_32F, in, x, CUDA_R_32F, in,
                  &zero, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}

struct Head {
  int width, vocab;
  std::vector<float> host;
  float* w = nullptr;
  size_t denseBias, scale, offset, decoder, decoderBias;

  Head(const std::string& path, int C, bool esm2) : width(C), vocab(esm2 ? 33 : 64) {
    plm::SafeTensors file("--masked-log-probs");
    file.open(path);
    // Biohub's older ESM-C heads were Sequential modules (0, GELU, 2, 3).
    bool legacy = file.positions.count("lm_head.0.weight");
    bool original = file.positions.count("sequence_head.0.weight");
    file.require(legacy + original + file.positions.count("lm_head.dense.weight") <= 1, "ambiguous head layout");
    std::string prefix = original ? "sequence_head." : "lm_head.";
    std::string dense = prefix + (legacy || original ? "0." : "dense.");
    std::string norm = prefix + (legacy || original ? "2." : "layer_norm.");
    std::string out = prefix + (legacy || original ? "3." : "decoder.");
    auto read = [&](const std::string& name, const std::vector<int>& dims) {
      size_t start = host.size(), count = file.checkShape(name, dims);
      host.resize(start + count);
      file.shard.seekg(file.positions.at(name));
      file.require(bool(file.shard.read((char*)(host.data() + start), count * sizeof(float))), "cannot read " + name);
      file.require(std::all_of(host.begin() + start, host.end(), [](float x) { return std::isfinite(x); }),
                   "non-finite " + name);
      return start;
    };
    host.reserve((size_t)(C + 3 + vocab) * C + vocab);
    read(dense + "weight", {C, C});
    denseBias = read(dense + "bias", {C});
    scale = read(norm + "weight", {C});
    offset = read(norm + "bias", {C});
    // Transformers can omit the tied decoder when saving ESM2.
    decoder = read(esm2 && !file.positions.count(out + "weight") ? "esm.embeddings.word_embeddings.weight" : out + "weight",
                   {vocab, C});
    decoderBias = read(esm2 ? "lm_head.bias" : out + "bias", {vocab});
  }

  void upload() {
    w = scratch<float>("plm.head", host.size());
    CK(cudaMemcpyAsync(w, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    std::vector<float>().swap(host);
  }

  void write(float* states, int n, FILE* file) const {
    float* h = esm2::cacheScratch<float>("plm.head.h", (size_t)n * width);
    float* y = esm2::cacheScratch<float>("plm.head.y", (size_t)n * vocab);
    project(states, w, h, n, width, width);
    biasGeluK<<<blocks((size_t)n * width), 256, 0, STREAM>>>(h, w + denseBias, n, width);
    layerNorm(h, states, n, width, w + scale, w + offset);
    project(states, w + decoder, y, n, width, vocab);
    addBias(y, w + decoderBias, n, vocab);
    auto rows = download(y, (size_t)n * vocab);
    // Normalize over the entire vocabulary, including non-residue tokens.
    for (int i = 0; i < n; ++i) {
      float* row = rows.data() + (size_t)i * vocab;
      float m = *std::max_element(row, row + vocab);
      double sum = 0;
      for (int j = 0; j < vocab; ++j) sum += std::exp(double(row[j]) - m);
      if (!std::isfinite(sum)) throw std::runtime_error("non-finite masked logits");
      double logSum = std::log(sum);
      for (int j = 0; j < vocab; ++j) {
        row[j] = (float)((double(row[j]) - m) - logSum);
        if (!std::isfinite(row[j])) throw std::runtime_error("non-finite masked log probability");
      }
    }
    fwrite(rows.data(), sizeof(float), rows.size(), file);
  }
};
}  // namespace masked
