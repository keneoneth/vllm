// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "skinny_gemms_fp8_blockscale_higher.cuh"

namespace gfx1151_fp8 {

void launch_m20(const at::Tensor& weight, const at::Tensor& activation,
                const at::Tensor& activation_scale,
                const at::Tensor& weight_scale, at::Tensor& out, int grid_size,
                int staging_code) {
  launch<20>(weight, activation, activation_scale, weight_scale, out, grid_size,
             staging_code);
}

}  // namespace gfx1151_fp8
