/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/native/TensorIterator.h>
#include <c10/util/complex.h>
#include <limits>
#include <sycl/sycl.hpp>

namespace at::native::xpu {

// Shared with other TUs (e.g. the foreach kernels) so that reciprocal keeps
// the exact same numerics and numpy-compatibility extreme-case handling
// everywhere.
template <typename scalar_t>
inline scalar_t reciprocal_wrapper(scalar_t a) {
  return static_cast<scalar_t>(1) / a;
}

template <typename T>
inline c10::complex<T> reciprocal_wrapper(c10::complex<T> v) {
  // Handle extreme cases for numpy compatibility
  auto both_inf = [](T real, T imag) {
    return (sycl::isinf(real) && sycl::isinf(imag));
  };

  auto either_inf = [](T real, T imag) {
    return sycl::isinf(real) || sycl::isinf(imag);
  };

  auto either_nan = [](T real, T imag) {
    return sycl::isnan(real) || sycl::isnan(imag);
  };

  if (either_nan(v.real(), v.imag()) || both_inf(v.real(), v.imag())) {
    // If either is Nan or both are infinite, return {nan, nan}
    return {
        std::numeric_limits<T>::quiet_NaN(),
        std::numeric_limits<T>::quiet_NaN()};
  } else if (either_inf(v.real(), v.imag())) {
    // If either is Inf, return {0, 0}
    return {0, 0};
  }
  const c10::complex<T> one = c10::complex<T>(1.0, 0);
  return one / v;
}

TORCH_XPU_API void reciprocal_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void floor_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void ceil_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void round_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void round_decimals_kernel(
    TensorIteratorBase& iter,
    int64_t decimals);

TORCH_XPU_API void frac_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void trunc_kernel(TensorIteratorBase& iter);

} // namespace at::native::xpu
