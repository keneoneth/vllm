// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include "skinny_gemms_fp8_blockscale_chunk.cuh"
#include "skinny_gemms_fp8_blockscale_launch.h"

namespace gfx1151_fp8 {

template <int M>
void launch(const at::Tensor& weight, const at::Tensor& activation,
            const at::Tensor& activation_scale, const at::Tensor& weight_scale,
            at::Tensor& out, int grid_size, int staging_code) {
  if (staging_code == 2) {
    launch_skinny<M, 16, 2, 1, ActivationStaging::PreconvertedBF16, false,
                  c10::Float8_e4m3fn>(weight, activation, activation_scale,
                                      weight_scale, out, grid_size);
  } else {
    TORCH_CHECK(staging_code == 3, "unsupported higher-M skinny staging");
    launch_higher_m_chunk_bf16<M, higher_m_chunk_k(M)>(
        weight, activation, activation_scale, weight_scale, out, grid_size);
  }
}

}  // namespace gfx1151_fp8
