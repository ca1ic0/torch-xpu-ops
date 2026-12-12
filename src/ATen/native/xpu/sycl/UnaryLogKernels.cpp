/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/TensorIterator.h>
#include <c10/core/ScalarType.h>

#include <c10/util/complex.h>

#include <ATen/native/xpu/sycl/CopyKernel.h>
#include <ATen/native/xpu/sycl/Loops.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/UnaryLogKernels.h>

namespace at::native::xpu {

template <typename scalar_t>
struct LogFunctor {
  scalar_t operator()(scalar_t a) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      return std::log(a);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::log(static_cast<opmath_t>(a));
    }
  }
};

void log_kernel(TensorIteratorBase& iter) {
  auto common_dtype = iter.common_dtype();
  if (at::isComplexType(common_dtype)) {
    AT_DISPATCH_V2(
        iter.common_dtype(),
        "log_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          gpu_kernel(iter, LogFunctor<opmath_t>());
        }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        iter.common_dtype(),
        "log_xpu",
        AT_WRAP([&]() { gpu_kernel(iter, LogFunctor<scalar_t>()); }),
        AT_EXPAND(AT_FLOATING_TYPES),
        ScalarType::Half,
        ScalarType::BFloat16);
  }
}

template <typename scalar_t>
struct Log10Functor {
  scalar_t operator()(scalar_t x) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      return std::log10(x);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::log10(static_cast<opmath_t>(x));
    }
  }
};

void log10_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "log10_xpu",
      [&]() { gpu_kernel(iter, Log10Functor<scalar_t>()); });
}

// |1+z|^2 - 1 kept in the upstream x*(x+2) + y*y form so that tiny inputs
// preserve their 2*x term (computing (1+x)^2 first would round it away), but
// the branch is selected on |r| instead of |z|: near the unit circle the
// plain log(hypot(1+x, y)) fallback cancels log|1+z| away, while log1p(r)
// stays accurate (the x*(x+2) form avoids the 1+x rounding). This mirrors
// the upstream MPS remedy for the same defect (pytorch#201093, #5723).
template <typename T>
c10::complex<T> log1p_compensated(const c10::complex<T>& z) {
  T x = z.real();
  T y = z.imag();
  T theta = std::atan2(y, x + T(1));
  T r = x * (T(2) + x) + y * y;
  // Take the log1p(r) branch near the unit circle (|r| small, where the
  // hypot fallback cancels) and everywhere the old |z| < 0.5 gate already
  // used it, so no input changes branch in a way that loses accuracy.
  if (sycl::fabs(r) < T(0.5) || std::abs(z) < T(0.5)) {
    if (r == T(0)) {
      // |1+z|^2 == 1 exactly (also reachable outside the old |z| < 0.5
      // gate, e.g. z = -2): the real part is log(|1+z|) = log(1) = 0.
      return {T(0), theta};
    }
    return {T(0.5) * std::log1p(r), theta};
  }
  return {std::log(sycl::hypot(x + T(1), y)), theta};
}

template <typename scalar_t>
struct Log1pFunctor {
  scalar_t operator()(scalar_t x) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      // Complex log1p has no low-precision shortcut: the float32 device
      // formula loses the real part near the unit circle while the CPU
      // result is computed in double. Upcast so complex64 matches CPU.
      return static_cast<scalar_t>(log1p_compensated<double>(
          static_cast<c10::complex<double>>(x)));
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::log1p(static_cast<opmath_t>(x));
    }
  }
};

void log1p_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "log1p_xpu",
      [&]() { gpu_kernel(iter, Log1pFunctor<scalar_t>()); });
}

template <typename scalar_t>
struct Log2Functor {
  scalar_t operator()(scalar_t x) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      return std::log2(x);
    } else {
      using opmath_t = at::opmath_type<scalar_t>;
      return sycl::log2(static_cast<opmath_t>(x));
    }
  }
};

void log2_kernel(TensorIteratorBase& iter) {
  AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      ScalarType::Half,
      ScalarType::BFloat16,
      iter.common_dtype(),
      "log2_xpu",
      [&]() { gpu_kernel(iter, Log2Functor<scalar_t>()); });
}

} // namespace at::native::xpu
