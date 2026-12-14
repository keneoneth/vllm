// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

std::vector<int64_t> wvSplitKQBlockScaleLaunchInfo(int64_t m, int64_t n,
                                                   int64_t k,
                                                   int64_t launch_budget,
                                                   int64_t lds_capacity);

namespace gfx1151_fp8 {

#define VLLM_FP8_HIGHER_M(M)                                               \
  void launch_m##M(const at::Tensor& weight, const at::Tensor& activation, \
                   const at::Tensor& activation_scale,                     \
                   const at::Tensor& weight_scale, at::Tensor& out,        \
                   int grid_size, int staging_code);
#include "skinny_gemms_fp8_blockscale_instances.inc"
#undef VLLM_FP8_HIGHER_M

}  // namespace gfx1151_fp8
