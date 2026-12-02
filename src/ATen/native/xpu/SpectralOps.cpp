/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#if defined(USE_ONEMKL_XPU)
#include <ATen/native/xpu/mkl/SpectralOps.h>
#else
#include <ATen/native/Resize.h>
#include <ATen/ops/_fft_c2c_native.h>
#include <ATen/ops/_fft_c2r_native.h>
#include <ATen/ops/_fft_r2c_native.h>
#endif // USE_ONEMKL_XPU
#include <ATen/native/xpu/sycl/FFTKernelFunctor.h>
#include <c10/util/env.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_map>

namespace at::native {
namespace {

bool to_bool(std::string str) {
  static const std::unordered_map<std::string, bool> bool_map = {
      {"1", true},
      {"0", false},
      {"on", true},
      {"off", false},
      {"true", true},
      {"false", false}};

  std::transform(str.begin(), str.end(), str.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });

  auto it = bool_map.find(str);
  if (it != bool_map.end()) {
    return it->second;
  }
  return false;
}

bool use_sycl_spectral() {
  const bool enabled = [] {
    auto env = c10::utils::get_env("USE_SYCL_SPECTRAL");
    return env.has_value() && to_bool(*env);
  }();
  return enabled;
}

} // anonymous namespace

Tensor _fft_c2c_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward) {
  TORCH_CHECK(self.is_complex());

  if (use_sycl_spectral() &&
      native::xpu::_is_fft_size_supported_sycl(self, dim)) {
    return native::xpu::_fft_c2c_sycl(self, dim, normalization, forward);
  }
#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2c_mkl(self, dim, normalization, forward);
#else
  // Mirror the USE_ONEMKL_XPU path on the CPU fallback: CPU MKL FFT only
  // accepts float/complex tensors, so promote low-precision inputs and, for
  // a promoted complex-half input, cast the unnormalized transform back
  // before applying normalization (cast-then-normalize ordering).
  if (dim.empty()) {
    return self.clone();
  }
  auto input_cpu = xpu::impl::promote_fft_input(self).to(Device(at::kCPU));
  if (input_cpu.scalar_type() != self.scalar_type()) {
    Tensor out_cpu =
        native::_fft_c2c_mkl(input_cpu, dim, /*normalization=*/0, forward);
    auto result = out_cpu.to(self.scalar_type()).to(Device(at::kXPU));
    xpu::impl::_fft_apply_normalization(
        result, normalization, self.sizes(), dim);
    return result;
  }
  Tensor out_cpu = native::_fft_c2c_mkl(input_cpu, dim, normalization, forward);
  return out_cpu.to(Device(at::kXPU));
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_c2c_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool forward,
    Tensor& out) {
  TORCH_CHECK(self.is_complex());

  if (use_sycl_spectral() &&
      native::xpu::_is_fft_size_supported_sycl(self, dim)) {
    return native::xpu::_fft_c2c_sycl_out(
        self, dim, normalization, forward, out);
  }
#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2c_mkl_out(self, dim, normalization, forward, out);
#else
  // The out= contract is functional-result-then-copy.
  auto result = _fft_c2c_xpu(self, dim, normalization, forward);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
#endif // USE_ONEMKL_XPU
}

Tensor _fft_c2r_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size) {
  TORCH_CHECK(self.is_complex());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2r_mkl(self, dim, normalization, last_dim_size);
#else
  // Same mirroring as _fft_c2c_xpu above: promote low-precision inputs,
  // normalize only after casting the promoted transform back.
  if (dim.empty()) {
    return self.clone();
  }
  auto input_cpu = xpu::impl::promote_fft_input(self).to(Device(at::kCPU));
  if (input_cpu.scalar_type() != self.scalar_type()) {
    Tensor out_cpu = native::_fft_c2r_mkl(
        input_cpu, dim, /*normalization=*/0, last_dim_size);
    auto result = out_cpu.to(c10::toRealValueType(self.scalar_type()))
                      .to(Device(at::kXPU));
    auto out_sizes = self.sizes().vec();
    out_sizes[dim.back()] = last_dim_size;
    xpu::impl::_fft_apply_normalization(
        result, normalization, out_sizes, dim);
    return result;
  }
  Tensor out_cpu =
      native::_fft_c2r_mkl(input_cpu, dim, normalization, last_dim_size);
  return out_cpu.to(Device(at::kXPU));
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_c2r_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    int64_t last_dim_size,
    Tensor& out) {
  TORCH_CHECK(self.is_complex());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_c2r_mkl_out(
      self, dim, normalization, last_dim_size, out);
#else
  // The out= contract is functional-result-then-copy.
  auto result = _fft_c2r_xpu(self, dim, normalization, last_dim_size);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
#endif // USE_ONEMKL_XPU
}

Tensor _fft_r2c_xpu(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided) {
  TORCH_CHECK(self.is_floating_point());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_r2c_mkl(self, dim, normalization, onesided);
#else
  // Same mirroring as _fft_c2c_xpu above. The r2c path normalizes at the
  // transform precision and casts afterwards; half reports complex half
  // while bfloat16 reports complex float.
  if (dim.empty()) {
    return self.clone();
  }
  auto input_cpu = xpu::impl::promote_fft_input(self).to(Device(at::kCPU));
  Tensor out_cpu = native::_fft_r2c_mkl(input_cpu, dim, normalization, onesided);
  const auto out_dtype = self.scalar_type() == ScalarType::Half
      ? ScalarType::ComplexHalf
      : c10::toComplexType(input_cpu.scalar_type());
  return out_cpu.to(out_dtype).to(Device(at::kXPU));
#endif // USE_ONEMKL_XPU
}

Tensor& _fft_r2c_xpu_out(
    const Tensor& self,
    IntArrayRef dim,
    int64_t normalization,
    bool onesided,
    Tensor& out) {
  TORCH_CHECK(self.is_floating_point());

#if defined(USE_ONEMKL_XPU)
  return native::xpu::_fft_r2c_mkl_out(self, dim, normalization, onesided, out);
#else
  // The out= contract is functional-result-then-copy.
  auto result = _fft_r2c_xpu(self, dim, normalization, onesided);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
#endif // USE_ONEMKL_XPU
}

} // namespace at::native
