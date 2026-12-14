// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include "rocm/skinny_gemms_fp8_blockscale_impl.cuh"

namespace {

#if defined(__GFX11__) || defined(__GFX12__)
template <int TOKENS, int CHUNK_K>
__global__ __launch_bounds__(512) void wvBlockScaleChunkBF16HigherMAutoKernel(
    const uint8_t* __restrict__ weight, const uint8_t* __restrict__ activation,
    const float* __restrict__ activation_scale,
    const float* __restrict__ weight_scale, __hip_bfloat16* __restrict__ out,
    int N, int K, int64_t weight_stride_n) {
  static_assert(TOKENS >= 9 && TOKENS <= kMaxKernelTokens);
  static_assert(CHUNK_K >= 128 && CHUNK_K <= 2048 &&
                (CHUNK_K & (CHUNK_K - 1)) == 0);
  constexpr int kWaves = 16;
  constexpr int kYTile = 2;
  constexpr int kFragmentsPerRow = CHUNK_K / kAChunk;
  constexpr int kActivationFragments = TOKENS * kFragmentsPerRow;
  const int lane = threadIdx.x;
  const int wave = threadIdx.y;
  const int linear_tid = wave * kWaveSize + lane;
  const int k_groups = K / kGroupK;
  extern __shared__ __align__(16) unsigned char chunk_storage[];
  auto* sA_bf16 = reinterpret_cast<bf16_16_t*>(chunk_storage);

  // N is a multiple of128: every wave follows the same complete32-row tile.
  for (int tile_n = blockIdx.x * kWaves * kYTile; tile_n < N;
       tile_n += gridDim.x * kWaves * kYTile) {
    const int out_n = tile_n + wave * kYTile;
    float sum[TOKENS][kYTile] = {};
    for (int chunk_begin = 0; chunk_begin < K; chunk_begin += CHUNK_K) {
      for (int idx = linear_tid; idx < kActivationFragments;
           idx += kWaveSize * kWaves) {
        const int token = idx / kFragmentsPerRow;
        const int local_k = (idx % kFragmentsPerRow) * kAChunk;
        const auto* a = activation + static_cast<int64_t>(token) * K +
                        chunk_begin + local_k;
        sA_bf16[idx] = fp8x16_to_bf16(*reinterpret_cast<const uint4*>(a));
      }
      __syncthreads();

      for (int k_base = 0; k_base < CHUNK_K; k_base += kWaveSize * kAChunk) {
        const int local_k = k_base + lane * kAChunk;
        const int logical_k = chunk_begin + local_k;
        const int k_group = logical_k / kGroupK;
        bf16_16_t weight_frag[kYTile];
  #pragma unroll
        for (int y = 0; y < kYTile; ++y) {
          const auto* w = weight +
                          static_cast<int64_t>(out_n + y) * weight_stride_n +
                          logical_k;
          weight_frag[y] = fp8x16_to_bf16(*reinterpret_cast<const uint4*>(w));
        }
        float ws[kYTile] = {};
        if ((lane & 7) == 0) {
  #pragma unroll
          for (int y = 0; y < kYTile; ++y) {
            const int n_group = (out_n + y) / kGroupK;
            ws[y] = weight_scale[n_group * k_groups + k_group];
          }
        }
  #pragma unroll
        for (int token = 0; token < TOKENS; ++token) {
          const auto act_frag = sA_bf16[(token * CHUNK_K + local_k) / kAChunk];
          float as = 0.0f;
          if ((lane & 7) == 0) {
            as = activation_scale[token * k_groups + k_group];
          }
  #pragma unroll
          for (int y = 0; y < kYTile; ++y) {
            float partial = dot16_bf16(act_frag, weight_frag[y]);
            partial = subgroup8_reduce_sum(partial);
            if ((lane & 7) == 0) {
              sum[token][y] += (partial * as) * ws[y];
            }
          }
        }
      }
      __syncthreads();
    }
  #pragma unroll
    for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
      for (int y = 0; y < kYTile; ++y) {
        sum[token][y] = wave32_reduce_sum(sum[token][y]);
      }
    }
    if (lane == kWaveSize - 1) {
  #pragma unroll
      for (int token = 0; token < TOKENS; ++token) {
  #pragma unroll
        for (int y = 0; y < kYTile; ++y) {
          out[token * N + out_n + y] = __float2bfloat16(sum[token][y]);
        }
      }
    }
  }
}
#else
template <int TOKENS, int CHUNK_K>
__global__ void wvBlockScaleChunkBF16HigherMAutoKernel(
    const uint8_t*, const uint8_t*, const float*, const float*, __hip_bfloat16*,
    int, int, int64_t) {}
#endif

template <int TOKENS, int CHUNK_K>
void launch_higher_m_chunk_bf16(const at::Tensor& weight,
                                const at::Tensor& activation,
                                const at::Tensor& activation_scale,
                                const at::Tensor& weight_scale, at::Tensor& out,
                                int grid_size) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(activation));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const size_t lds_bytes = 2 * TOKENS * CHUNK_K;
  const dim3 grid(static_cast<unsigned int>(grid_size));
  const dim3 block(kWaveSize, 16);
  wvBlockScaleChunkBF16HigherMAutoKernel<TOKENS, CHUNK_K>
      <<<grid, block, lds_bytes, stream>>>(
          reinterpret_cast<const uint8_t*>(
              weight.data_ptr<c10::Float8_e4m3fn>()),
          reinterpret_cast<const uint8_t*>(
              activation.data_ptr<c10::Float8_e4m3fn>()),
          activation_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
          reinterpret_cast<__hip_bfloat16*>(out.data_ptr<c10::BFloat16>()),
          static_cast<int>(weight.size(0)),
          static_cast<int>(activation.size(1)), weight.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
