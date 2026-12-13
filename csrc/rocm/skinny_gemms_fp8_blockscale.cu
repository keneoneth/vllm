// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "core/cuda_compat.h"
#include "quantization/w8a8/fp8/amd/quant_utils.cuh"

#include "skinny_gemms_fp8_blockscale_impl.cuh"
#include "skinny_gemms_fp8_blockscale_launch.h"

namespace {
bool auto_config_is_compiled(int64_t m, const SkinnyLaunchConfig& config) {
  if (m <= kMaxTokens) {
    return true;
  }
#ifdef VLLM_GFX1151_HIGHER_M
  return m <= kMaxKernelTokens && config.waves == 16 && config.y_tile == 2 &&
         config.k_waves == 1 && !config.pipeline &&
         (config.staging == ActivationStaging::PreconvertedBF16 ||
          config.staging == ActivationStaging::ChunkedBF16);
#else
  return false;
#endif
}

#ifdef VLLM_GFX1151_HIGHER_M
void launch_higher_m(const SkinnyLaunchConfig& config, const at::Tensor& weight,
                     const at::Tensor& activation,
                     const at::Tensor& activation_scale,
                     const at::Tensor& weight_scale, at::Tensor& out) {
  switch (activation.size(0)) {
  #define VLLM_FP8_HIGHER_M(M)                                       \
    case M:                                                          \
      gfx1151_fp8::launch_m##M(weight, activation, activation_scale, \
                               weight_scale, out, config.grid_size,  \
                               static_cast<int>(config.staging));    \
      return;
  #include "skinny_gemms_fp8_blockscale_instances.inc"
  #undef VLLM_FP8_HIGHER_M
    default:
      TORCH_CHECK(false, "unsupported higher-M skinny dispatch");
  }
}
#endif

template <int TOKENS, ActivationStaging STORAGE, bool PIPELINED, typename fp8_t>
bool try_launch_skinny(const SkinnyLaunchConfig& config,
                       const at::Tensor& weight, const at::Tensor& activation,
                       const at::Tensor& activation_scale,
                       const at::Tensor& weight_scale, at::Tensor& out) {
#define VLLM_TRY_SKINNY_CASE(_WAVES, _Y_TILE, _K_WAVES)                      \
  if (config.waves == _WAVES && config.y_tile == _Y_TILE &&                  \
      config.k_waves == _K_WAVES) {                                          \
    launch_skinny<TOKENS, _WAVES, _Y_TILE, _K_WAVES, STORAGE, PIPELINED,     \
                  fp8_t>(weight, activation, activation_scale, weight_scale, \
                         out, config.grid_size);                             \
    return true;                                                             \
  }

  VLLM_TRY_SKINNY_CASE(4, 2, 1)
  VLLM_TRY_SKINNY_CASE(4, 2, 2)
  VLLM_TRY_SKINNY_CASE(4, 2, 4)
  VLLM_TRY_SKINNY_CASE(4, 4, 1)
  VLLM_TRY_SKINNY_CASE(4, 4, 2)
  VLLM_TRY_SKINNY_CASE(4, 4, 4)
  VLLM_TRY_SKINNY_CASE(8, 2, 1)
  VLLM_TRY_SKINNY_CASE(8, 2, 2)
  VLLM_TRY_SKINNY_CASE(8, 2, 4)
  VLLM_TRY_SKINNY_CASE(8, 4, 1)
  VLLM_TRY_SKINNY_CASE(8, 4, 2)
  VLLM_TRY_SKINNY_CASE(8, 4, 4)
  VLLM_TRY_SKINNY_CASE(8, 8, 1)
  VLLM_TRY_SKINNY_CASE(8, 8, 2)
  VLLM_TRY_SKINNY_CASE(8, 8, 4)
  VLLM_TRY_SKINNY_CASE(16, 2, 1)
  VLLM_TRY_SKINNY_CASE(16, 2, 2)
  VLLM_TRY_SKINNY_CASE(16, 2, 4)
  VLLM_TRY_SKINNY_CASE(16, 4, 1)
  VLLM_TRY_SKINNY_CASE(16, 4, 2)
  VLLM_TRY_SKINNY_CASE(16, 4, 4)
  VLLM_TRY_SKINNY_CASE(16, 8, 1)
  VLLM_TRY_SKINNY_CASE(16, 8, 2)
  VLLM_TRY_SKINNY_CASE(16, 8, 4)

#undef VLLM_TRY_SKINNY_CASE
  return false;
}

template <int TOKENS, typename fp8_t>
void launch_wvsplitk_blockscale_gfx1151(const SkinnyLaunchConfig& config,
                                        const at::Tensor& weight,
                                        const at::Tensor& activation,
                                        const at::Tensor& activation_scale,
                                        const at::Tensor& weight_scale,
                                        at::Tensor& out) {
  if (config.staging == ActivationStaging::PreconvertedBF16) {
    if (config.pipeline) {
      if (try_launch_skinny<TOKENS, ActivationStaging::PreconvertedBF16, true,
                            fp8_t>(config, weight, activation, activation_scale,
                                   weight_scale, out)) {
        return;
      }
    } else {
      if (try_launch_skinny<TOKENS, ActivationStaging::PreconvertedBF16, false,
                            fp8_t>(config, weight, activation, activation_scale,
                                   weight_scale, out)) {
        return;
      }
    }
  } else if (config.staging == ActivationStaging::PackedFP8) {
    if (config.pipeline) {
      if (try_launch_skinny<TOKENS, ActivationStaging::PackedFP8, true, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    } else {
      if (try_launch_skinny<TOKENS, ActivationStaging::PackedFP8, false, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    }
  } else {
    if (config.pipeline) {
      if (try_launch_skinny<TOKENS, ActivationStaging::Direct, true, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    } else {
      if (try_launch_skinny<TOKENS, ActivationStaging::Direct, false, fp8_t>(
              config, weight, activation, activation_scale, weight_scale,
              out)) {
        return;
      }
    }
  }
  TORCH_CHECK(false, "unsupported skinny launch config");
}

template <typename fp8_t>
void dispatch_wvsplitk_blockscale_gfx1151(const SkinnyLaunchConfig& config,
                                          const at::Tensor& weight,
                                          const at::Tensor& activation,
                                          const at::Tensor& activation_scale,
                                          const at::Tensor& weight_scale,
                                          at::Tensor& out) {
  switch (activation.size(0)) {
    case 1:
      launch_wvsplitk_blockscale_gfx1151<1, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 2:
      launch_wvsplitk_blockscale_gfx1151<2, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 3:
      launch_wvsplitk_blockscale_gfx1151<3, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 4:
      launch_wvsplitk_blockscale_gfx1151<4, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 5:
      launch_wvsplitk_blockscale_gfx1151<5, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 6:
      launch_wvsplitk_blockscale_gfx1151<6, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 7:
      launch_wvsplitk_blockscale_gfx1151<7, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    case 8:
      launch_wvsplitk_blockscale_gfx1151<8, fp8_t>(
          config, weight, activation, activation_scale, weight_scale, out);
      break;
    default:
      TORCH_CHECK(false, "unsupported M=", activation.size(0));
  }
}

SkinnyLaunchConfig prepare_default_launch_config(const at::Tensor& weight,
                                                 const at::Tensor& activation,
                                                 int64_t cu_count) {
  const auto lds_capacity = static_cast<size_t>(
      at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock);
  return select_launch_config(static_cast<int>(activation.size(0)),
                              static_cast<int>(weight.size(0)),
                              static_cast<int>(activation.size(1)),
                              static_cast<int>(cu_count), lds_capacity);
}

SkinnyLaunchConfig prepare_configured_launch_config(
    const at::Tensor& weight, const at::Tensor& activation, int64_t cu_count,
    int64_t waves, int64_t y_tile, int64_t k_waves, int64_t grid_size,
    int64_t staging_code, bool pipeline) {
  TORCH_CHECK(waves == 4 || waves == 8 || waves == 16,
              "waves must be 4, 8 or 16, got ", waves);
  TORCH_CHECK(y_tile == 2 || y_tile == 4 || y_tile == 8,
              "y_tile must be 2, 4 or 8, got ", y_tile);
  TORCH_CHECK(k_waves == 1 || k_waves == 2 || k_waves == 4,
              "k_waves must be 1, 2 or 4, got ", k_waves);
  TORCH_CHECK(grid_size > 0 && grid_size <= cu_count,
              "grid_size must be in [1, launch_budget], got grid_size=",
              grid_size, " launch_budget=", cu_count);
  TORCH_CHECK(staging_code >= 0 && staging_code <= 2,
              "invalid skinny launch staging code=", staging_code);
  const auto lds_capacity = static_cast<size_t>(
      at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock);
  return configured_launch_config(
      static_cast<int>(activation.size(0)), static_cast<int>(weight.size(0)),
      static_cast<int>(activation.size(1)), static_cast<int>(cu_count),
      lds_capacity, static_cast<int>(waves), static_cast<int>(y_tile),
      static_cast<int>(k_waves), static_cast<int>(grid_size),
      static_cast<int>(staging_code), pipeline);
}

}  // namespace

std::vector<int64_t> wvSplitKQBlockScaleConfig(int64_t m, int64_t n, int64_t k,
                                               int64_t launch_budget,
                                               int64_t lds_capacity) {
  validate_index_domain(m, n, k, launch_budget);
  TORCH_CHECK(lds_capacity > 0, "invalid skinny LDS capacity");
  const auto config = select_launch_config(
      static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
      static_cast<int>(launch_budget), static_cast<size_t>(lds_capacity));
  return {config.waves,
          config.y_tile,
          config.k_waves,
          config.grid_size,
          static_cast<int64_t>(config.staging),
          config.pipeline};
}

std::vector<int64_t> wvSplitKQBlockScaleLaunchInfo(int64_t m, int64_t n,
                                                   int64_t k,
                                                   int64_t launch_budget,
                                                   int64_t lds_capacity) {
  validate_index_domain(m, n, k, launch_budget, kMaxKernelTokens);
  TORCH_CHECK(lds_capacity > 0, "invalid skinny LDS capacity");
  const auto config = select_launch_config(
      static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
      static_cast<int>(launch_budget), static_cast<size_t>(lds_capacity));
  return {config.waves,
          config.y_tile,
          config.k_waves,
          config.grid_size,
          static_cast<int64_t>(config.staging),
          config.pipeline,
          static_cast<int64_t>(total_lds_bytes(
              config.staging, config.waves, config.k_waves, static_cast<int>(m),
              static_cast<int>(k), config.y_tile)),
          auto_config_is_compiled(m, config),
          config.staging == ActivationStaging::ChunkedBF16
              ? higher_m_chunk_k(static_cast<int>(m))
              : 0};
}

void wvSplitKQBlockScale(const at::Tensor& weight, const at::Tensor& activation,
                         const at::Tensor& activation_scale,
                         const at::Tensor& weight_scale, at::Tensor& out,
                         const int64_t CuCount) {
  TORCH_CHECK(weight.is_cuda() && activation.is_cuda() &&
                  activation_scale.is_cuda() && weight_scale.is_cuda() &&
                  out.is_cuda(),
              "wvSplitKQBlockScale expects HIP tensors");
  TORCH_CHECK(weight.device() == activation.device() &&
                  weight.device() == activation_scale.device() &&
                  weight.device() == weight_scale.device() &&
                  weight.device() == out.device(),
              "wvSplitKQBlockScale tensors must share a device");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(activation));
  TORCH_CHECK(on_gfx1151(), "wvSplitKQBlockScale is supported on gfx1151 only");
  const c10::ScalarType fp8_type = c10::ScalarType::Float8_e4m3fn;
  TORCH_CHECK(
      weight.scalar_type() == fp8_type && activation.scalar_type() == fp8_type,
      "weight and activation must use the native ROCm fp8 dtype");
  TORCH_CHECK(activation_scale.scalar_type() == at::kFloat &&
                  weight_scale.scalar_type() == at::kFloat,
              "block scales must be float32");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16,
              "wvSplitKQBlockScale output must be bfloat16");

  TORCH_CHECK(weight.dim() == 2 && activation.dim() == 2 &&
                  activation_scale.dim() == 2 && weight_scale.dim() == 2 &&
                  out.dim() == 2,
              "wvSplitKQBlockScale expects rank-2 tensors");
  // ROCm's default FP8 padding keeps [N,K] logically row-major, but may
  // give each physical row a physical tail (e.g. stride [4352,1] for K=4096).
  // Do not materialize a contiguous copy: AITER consumes the same view.
  const int64_t M = activation.size(0);
  const int64_t K = activation.size(1);
  const int64_t N = weight.size(0);
  validate_index_domain(M, N, K, CuCount, kMaxKernelTokens);
  TORCH_CHECK(weight.size(1) == K,
              "activation K must match weight.size(1); got activation K ", K,
              " and weight sizes ", weight.sizes());
  const int64_t KGroups = K / kGroupK;
  const int64_t NGroups = N / kGroupK;

  TORCH_CHECK(weight.stride(1) == 1 && weight.stride(0) >= K &&
                  weight.stride(0) % kVecLoadBytes == 0,
              "weight must have unit K stride and aligned row stride >= K; "
              "got strides ",
              weight.strides());
  TORCH_CHECK(activation.is_contiguous(),
              "activation must be contiguous [M,K]");
  TORCH_CHECK(activation_scale.is_contiguous(),
              "activation_scale must be contiguous [M,K/128]");
  TORCH_CHECK(weight_scale.is_contiguous(),
              "weight_scale must be contiguous [N/128,K/128]");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous [M,N]");

  TORCH_CHECK(
      activation_scale.size(0) == M && activation_scale.size(1) == KGroups,
      "activation_scale must be [M,K/128], got ", activation_scale.sizes());
  TORCH_CHECK(
      weight_scale.size(0) == NGroups && weight_scale.size(1) == KGroups,
      "weight_scale must be [N/128,K/128], got ", weight_scale.sizes());
  TORCH_CHECK(out.size(0) == M && out.size(1) == N, "out must be [M,N], got ",
              out.sizes());
  TORCH_CHECK(
      CuCount > 0 &&
          CuCount <=
              at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
      "CuCount must be in [1, device CU count]");

  TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % kVecLoadBytes ==
              0 &&
          reinterpret_cast<std::uintptr_t>(activation.data_ptr()) %
                  kVecLoadBytes ==
              0,
      "fp8 inputs must be 16-byte aligned");

  const auto config =
      prepare_default_launch_config(weight, activation, CuCount);
  TORCH_CHECK(auto_config_is_compiled(M, config),
              "AUTO config is not compiled for gfx1151 skinny GEMM");
#ifdef VLLM_GFX1151_HIGHER_M
  if (M > kMaxTokens) {
    launch_higher_m(config, weight, activation, activation_scale, weight_scale,
                    out);
    return;
  }
#endif
  dispatch_wvsplitk_blockscale_gfx1151<c10::Float8_e4m3fn>(
      config, weight, activation, activation_scale, weight_scale, out);
}

void wvSplitKQBlockScaleConfigured(
    const at::Tensor& weight, const at::Tensor& activation,
    const at::Tensor& activation_scale, const at::Tensor& weight_scale,
    at::Tensor& out, const int64_t CuCount, const int64_t waves,
    const int64_t y_tile, const int64_t k_waves, const int64_t grid_size,
    const int64_t staging_code, const bool pipeline) {
  TORCH_CHECK(weight.is_cuda() && activation.is_cuda() &&
                  activation_scale.is_cuda() && weight_scale.is_cuda() &&
                  out.is_cuda(),
              "wvSplitKQBlockScaleConfigured expects HIP tensors");
  TORCH_CHECK(weight.device() == activation.device() &&
                  weight.device() == activation_scale.device() &&
                  weight.device() == weight_scale.device() &&
                  weight.device() == out.device(),
              "wvSplitKQBlockScaleConfigured tensors must share a device");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(activation));
  TORCH_CHECK(on_gfx1151(),
              "wvSplitKQBlockScaleConfigured is supported on gfx1151 only");
  const c10::ScalarType fp8_type = c10::ScalarType::Float8_e4m3fn;
  TORCH_CHECK(
      weight.scalar_type() == fp8_type && activation.scalar_type() == fp8_type,
      "weight and activation must use the native ROCm fp8 dtype");
  TORCH_CHECK(activation_scale.scalar_type() == at::kFloat &&
                  weight_scale.scalar_type() == at::kFloat,
              "block scales must be float32");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16,
              "wvSplitKQBlockScaleConfigured output must be bfloat16");
  TORCH_CHECK(weight.dim() == 2 && activation.dim() == 2 &&
                  activation_scale.dim() == 2 && weight_scale.dim() == 2 &&
                  out.dim() == 2,
              "wvSplitKQBlockScaleConfigured expects rank-2 tensors");
  TORCH_CHECK(
      CuCount > 0 &&
          CuCount <=
              at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
      "CuCount must be in [1, device CU count]");
  const int64_t M = activation.size(0);
  const int64_t K = activation.size(1);
  const int64_t N = weight.size(0);
  validate_index_domain(M, N, K, CuCount);
  TORCH_CHECK(weight.size(1) == K,
              "activation K must match weight.size(1); got activation K ", K,
              " and weight sizes ", weight.sizes());
  const int64_t KGroups = K / kGroupK;
  const int64_t NGroups = N / kGroupK;
  TORCH_CHECK(weight.stride(1) == 1 && weight.stride(0) >= K &&
                  weight.stride(0) % kVecLoadBytes == 0,
              "weight must have unit K stride and aligned row stride >= K; "
              "got strides ",
              weight.strides());
  TORCH_CHECK(activation.is_contiguous(),
              "activation must be contiguous [M,K]");
  TORCH_CHECK(activation_scale.is_contiguous(),
              "activation_scale must be contiguous [M,K/128]");
  TORCH_CHECK(weight_scale.is_contiguous(),
              "weight_scale must be contiguous [N/128,K/128]");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous [M,N]");
  TORCH_CHECK(
      activation_scale.size(0) == M && activation_scale.size(1) == KGroups,
      "activation_scale must be [M,K/128], got ", activation_scale.sizes());
  TORCH_CHECK(
      weight_scale.size(0) == NGroups && weight_scale.size(1) == KGroups,
      "weight_scale must be [N/128,K/128], got ", weight_scale.sizes());
  TORCH_CHECK(out.size(0) == M && out.size(1) == N, "out must be [M,N], got ",
              out.sizes());
  TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % kVecLoadBytes ==
              0 &&
          reinterpret_cast<std::uintptr_t>(activation.data_ptr()) %
                  kVecLoadBytes ==
              0,
      "fp8 inputs must be 16-byte aligned");

  const auto config = prepare_configured_launch_config(
      weight, activation, CuCount, waves, y_tile, k_waves, grid_size,
      staging_code, pipeline);
  dispatch_wvsplitk_blockscale_gfx1151<c10::Float8_e4m3fn>(
      config, weight, activation, activation_scale, weight_scale, out);
}
