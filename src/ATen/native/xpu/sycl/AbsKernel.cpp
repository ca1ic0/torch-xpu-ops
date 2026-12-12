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
#include <ATen/OpMathType.h>
#include <ATen/native/TensorIterator.h>
#include <c10/core/ScalarType.h>

#include <ATen/native/xpu/sycl/Loops.h>

#include <ATen/native/xpu/sycl/AbsKernel.h>

namespace at::native::xpu {

template <typename scalar_t>
struct AbsFunctor {
  scalar_t operator()(const scalar_t a) const {
    if constexpr (c10::is_complex<scalar_t>::value) {
      using T = typename scalar_t::value_type;
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        // The device math library abs (cabs/hypot) can round 1 ulp away from
        // the correctly rounded value in both float and double, which flips
        // exact-threshold checks such as the isclose boundary cases (#5979).
        // Compute sqrt(x^2 + y^2) with error-free transforms in double (for
        // float inputs the upcast is exact and rounding the double result
        // back to float is correctly rounded): s = s_hi + s_lo is an exact
        // expansion of x^2 + y^2 and the refinement step rounds the root to
        // <1 ulp. Scaling-free arithmetic overflows/underflows for extreme
        // magnitudes, so the plain library abs (hypot) handles those (and
        // the inf/nan IEEE semantics).
        double x = static_cast<double>(a.real());
        double y = static_cast<double>(a.imag());
        double m = sycl::fmax(sycl::fabs(x), sycl::fabs(y));
        if (m > 1e-150 && m < 1e150) {
          double p = x * x;
          double q = y * y;
          double s_hi, s_lo;
          if (p >= q) {
            s_hi = p + q;
            s_lo = q - (s_hi - p);
          } else {
            s_hi = q + p;
            s_lo = p - (s_hi - q);
          }
          s_lo += std::fma(x, x, -p) + std::fma(y, y, -q);
          double r = sycl::sqrt(s_hi);
          // r += ((s_hi + s_lo) - r^2) / (2r); fma(r, r, -s_hi) is the
          // (exactly representable) r^2 - s_hi remainder.
          r = std::fma(0.5, (s_lo - std::fma(r, r, -s_hi)) / r, r);
          return scalar_t(static_cast<T>(r), T(0));
        }
      }
    }
    return std::abs(a);
  }
};

void abs_kernel(TensorIteratorBase& iter) {
  auto dtype = iter.dtype();
  if (at::isComplexType(dtype)) {
    AT_DISPATCH_V2(
        dtype,
        "abs_xpu",
        AT_WRAP([&]() {
          using opmath_t = at::opmath_type<scalar_t>;
          gpu_kernel(iter, AbsFunctor<opmath_t>());
        }),
        AT_EXPAND(AT_COMPLEX_TYPES),
        kComplexHalf,
        kBComplex32);
  } else {
    AT_DISPATCH_V2(
        iter.dtype(),
        "abs_xpu",
        AT_WRAP([&]() { gpu_kernel(iter, AbsFunctor<scalar_t>()); }),
        AT_EXPAND(AT_ALL_TYPES),
        ScalarType::Half,
        ScalarType::BFloat16,
        ScalarType::Bool,
        ScalarType::Float8_e5m2);
  }
}

} // namespace at::native::xpu
