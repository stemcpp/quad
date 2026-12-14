#pragma once

#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/static_array.h"

namespace stem::quad {

using keel::Allocator;
using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f32;
using keel::f64;
using keel::FunctionRef;
using keel::i32;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::MutStridedVecRef;
using keel::Result;
using keel::StaticArray;
using keel::StridedVecRef;
using keel::usize;

// ============================================================================
// 15-point Gauss-Kronrod (G7/K15) nodes and weights on [-1, 1]
// Source: Davis & Rabinowitz, "Methods of Numerical Integration".
// ============================================================================

inline constexpr StaticArray<f64, 15> kKronrodX = {{
    -0.99145537112081264, -0.94910791234275852, -0.86486442335976907, -0.74153118559939444,
    -0.58608723546769113, -0.40584515137739717, -0.20778495500789847, 0.0,
    0.20778495500789847,  0.40584515137739717,  0.58608723546769113,  0.74153118559939444,
    0.86486442335976907,  0.94910791234275852,  0.99145537112081264,
}};

inline constexpr StaticArray<f64, 15> kKronrodW = {{
    0.022935322010529225, 0.063092092629978553, 0.10479001032225018,  0.14065325971552592,
    0.16900472663926790,  0.19035057806478541,  0.20443294007529889,  0.20948214108472783,
    0.20443294007529889,  0.19035057806478541,  0.16900472663926790,  0.14065325971552592,
    0.10479001032225018,  0.063092092629978553, 0.022935322010529225,
}};

inline constexpr StaticArray<f64, 7> kGaussW = {{
    0.12948496616886969, 0.27970539148927667, 0.38183005050511894, 0.41795918367346939,
    0.38183005050511894, 0.27970539148927667, 0.12948496616886969,
}};

// ============================================================================
// Adaptive Gauss-Kronrod Quadrature (1D, 2D, 3D)
// ============================================================================

using Fn1 = FunctionRef<f64(f64)>;
using Fn1C = FunctionRef<c64(f64)>;
using ContourFnC = FunctionRef<c64(c64)>;
using VecFn1C = FunctionRef<bool(f64 x, MutArrayRef<c64> out)>;
using Fn2 = FunctionRef<f64(f64, f64)>;
using Fn2C = FunctionRef<c64(f64, f64)>;
/// Optional vectorized 15x15 (225-point) batch evaluator for 2D quadrature.
/// `xs`, `ys`, and `out` each have length 225, indexed as `j * 15 + i` where
/// `i` indexes the x-node and `j` indexes the y-node.
/// Return `true` if `out` was populated; return `false` to fall back to `scalar_fn`.
using BatchFn2C = FunctionRef<bool(ArrayRef<f64> xs, ArrayRef<f64> ys, MutArrayRef<c64> out)>;
using Fn3 = FunctionRef<f64(f64, f64, f64)>;
using Fn3C = FunctionRef<c64(f64, f64, f64)>;

struct IntegralResultC64 {
    c64 value;
    f64 err_bound = 0.0;
    usize func_evals = 0;
};

/// Single-panel (non-adaptive) 15-point Gauss-Kronrod integral over [a, b].
[[nodiscard]] Result<f64> integral_gk15(Fn1 fn, f64 a, f64 b);
[[nodiscard]] Result<c64> integral_gk15_c64(Fn1C fn, f64 a, f64 b);

/// Adaptive 15-point Gauss-Kronrod definite integral over [a, b] (real integrand).
[[nodiscard]] Result<f64> integral(Fn1 fn, f64 a, f64 b, f64 abs_tol = 1e-10, i32 max_depth = 20);

/// Adaptive 15-point Gauss-Kronrod definite integral over [a, b] (complex integrand).
[[nodiscard]] Result<c64> integral_c64(Fn1C fn, f64 a, f64 b, f64 abs_tol = 1e-10,
                                       i32 max_depth = 20);

/// Adaptive 15-point Gauss-Kronrod integral over [a, b] with accumulated error bound (complex).
[[nodiscard]] Result<IntegralResultC64> integral_err_c64(Fn1C fn, f64 a, f64 b,
                                                         f64 abs_tol = 1e-10, f64 rel_tol = 0.0,
                                                         i32 max_depth = 20);

/// Adaptive 15-point Gauss-Kronrod integral along real piecewise path `[a, waypoints..., b]`.
/// All waypoints must be finite with zero imaginary part.
[[nodiscard]] Result<IntegralResultC64> integral_waypoints_c64(
    Fn1C fn, f64 a, f64 b, ArrayRef<c64> waypoints, f64 abs_tol = 1e-10, f64 rel_tol = 0.0,
    i32 max_depth = 20);

/// Adaptive 15-point Gauss-Kronrod contour integral along straight segments `[a, waypoints..., b]`
/// in the complex plane (`z(t) = z0 + t * (z1 - z0)`).
[[nodiscard]] Result<IntegralResultC64> integral_contour_c64(
    ContourFnC fn, c64 a, c64 b, ArrayRef<c64> waypoints = {}, f64 abs_tol = 1e-10,
    f64 rel_tol = 0.0, i32 max_depth = 20);

/// Vector-valued (`ArrayValued`) 1D adaptive 15-point Gauss-Kronrod integral over `[a, b]`.
/// Subdivides when `max_i |K_i - G_i|` exceeds tolerance across all `dim` components.
[[nodiscard]] Error integral_array_c64(VecFn1C fn, usize dim, f64 a, f64 b, f64 abs_tol,
                                     f64 rel_tol, i32 max_depth, MutArrayRef<c64> out_vals,
                                     f64* err_bound_out = nullptr, usize* func_evals_out = nullptr,
                                     Allocator* alloc = nullptr);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral over [a, b] x [c, d] (real).
[[nodiscard]] Result<f64> integral2(Fn2 fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol = 1e-10,
                                    i32 max_depth = 18);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral over [a, b] x [c, d] (complex).
[[nodiscard]] Result<c64> integral2_c64(Fn2C fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol = 1e-10,
                                        i32 max_depth = 18);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral with an optional
/// 225-point vectorized batch evaluator and a scalar fallback (complex).
[[nodiscard]] Result<c64> integral2_batch_c64(BatchFn2C batch_fn, Fn2C scalar_fn, f64 a, f64 b,
                                              f64 c, f64 d, f64 abs_tol = 1e-10,
                                              i32 max_depth = 18);

/// Adaptive 2D tensor-product 15x15 Gauss-Kronrod integral with batch evaluator and error bound.
[[nodiscard]] Result<IntegralResultC64> integral2_batch_err_c64(
    BatchFn2C batch_fn, Fn2C scalar_fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol = 1e-10,
    f64 rel_tol = 0.0, i32 max_depth = 18);

/// Adaptive 3D nested Gauss-Kronrod integral over [a, b] x [c, d] x [e, f] (real).
[[nodiscard]] Result<f64> integral3(Fn3 fn, f64 a, f64 b, f64 c, f64 d, f64 e, f64 f,
                                    f64 abs_tol = 1e-10, i32 max_depth_outer = 20,
                                    i32 max_depth_inner = 18);

/// Adaptive 3D nested Gauss-Kronrod integral over [a, b] x [c, d] x [e, f] (complex).
[[nodiscard]] Result<c64> integral3_c64(Fn3C fn, f64 a, f64 b, f64 c, f64 d, f64 e, f64 f,
                                        f64 abs_tol = 1e-10, i32 max_depth_outer = 20,
                                        i32 max_depth_inner = 18);

// ============================================================================
// Discrete Trapezoidal Integration (real & complex, contiguous & strided)
// ============================================================================

/// Contiguous trapezoidal integral with uniform spacing `dx` (default `1.0`).
[[nodiscard]] f64 trapz(ArrayRef<f64> y, f64 dx = 1.0) noexcept;
[[nodiscard]] c64 trapz(ArrayRef<c64> y, f64 dx = 1.0) noexcept;

/// Contiguous trapezoidal integral with explicit coordinates `x` (`x.size() == y.size()`).
[[nodiscard]] Result<f64> trapz(ArrayRef<f64> x, ArrayRef<f64> y) noexcept;
[[nodiscard]] Result<c64> trapz(ArrayRef<f64> x, ArrayRef<c64> y) noexcept;

/// Strided trapezoidal integral with uniform spacing `dx` (default `1.0`).
[[nodiscard]] f64 trapz_strided(StridedVecRef<f64> y, f64 dx = 1.0) noexcept;
[[nodiscard]] c64 trapz_strided(StridedVecRef<c64> y, f64 dx = 1.0) noexcept;

/// Strided trapezoidal integral with explicit coordinates `x` (`x.size() == y.size()`).
[[nodiscard]] Result<f64> trapz_strided(StridedVecRef<f64> x, StridedVecRef<f64> y) noexcept;
[[nodiscard]] Result<c64> trapz_strided(StridedVecRef<f64> x, StridedVecRef<c64> y) noexcept;

/// Matrix column-wise trapezoidal integral (`out.size() >= y.cols()`).
[[nodiscard]] Error trapz_cols(MatRef<f64> y, ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error trapz_cols(MatRef<c64> y, ArrayRef<f64> x, MutArrayRef<c64> out) noexcept;

/// Matrix row-wise trapezoidal integral (`out.size() >= y.rows()`).
[[nodiscard]] Error trapz_rows(MatRef<f64> y, ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error trapz_rows(MatRef<c64> y, ArrayRef<f64> x, MutArrayRef<c64> out) noexcept;

/// Contiguous cumulative trapezoidal integral (`out.size() >= y.size()`, alias-safe).
[[nodiscard]] Error cumtrapz(ArrayRef<f64> y, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<f64> y, f64 dx, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<c64> y, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<c64> y, f64 dx, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz(ArrayRef<f64> x, ArrayRef<c64> y, MutArrayRef<c64> out) noexcept;

/// Strided cumulative trapezoidal integral (`out.size() >= y.size()`, alias-safe).
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> y, MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> y, f64 dx,
                                     MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<c64> y, MutStridedVecRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<c64> y, f64 dx,
                                     MutStridedVecRef<c64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> x, StridedVecRef<f64> y,
                                     MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_strided(StridedVecRef<f64> x, StridedVecRef<c64> y,
                                     MutStridedVecRef<c64> out) noexcept;

/// Matrix column-wise cumulative trapezoidal integral (unit spacing, vector `x_vec`, or matrix `x_mat`).
[[nodiscard]] Error cumtrapz_cols(MatRef<f64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                                  MutMatRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_cols(MatRef<c64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                                  MutMatRef<c64> out) noexcept;

/// Matrix row-wise cumulative trapezoidal integral (unit spacing, vector `x_vec`, or matrix `x_mat`).
[[nodiscard]] Error cumtrapz_rows(MatRef<f64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                                  MutMatRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_rows(MatRef<c64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                                  MutMatRef<c64> out) noexcept;

/// General N-D column-major axis trapezoidal integral (`out.size() >= inner_stride * outer_count`).
[[nodiscard]] Error trapz_along_axis(ArrayRef<f64> y, ArrayRef<f64> x, usize inner_stride,
                                     usize axis_len, usize outer_count,
                                     MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error trapz_along_axis(ArrayRef<c64> y, ArrayRef<f64> x, usize inner_stride,
                                     usize axis_len, usize outer_count,
                                     MutArrayRef<c64> out) noexcept;

/// General N-D column-major axis cumulative trapezoidal integral (unit, vector `x_vec`, or tensor `x_full`), alias-safe.
[[nodiscard]] Error cumtrapz_along_axis(ArrayRef<f64> y, ArrayRef<f64> x_vec,
                                        ArrayRef<f64> x_full, usize inner_stride, usize axis_len,
                                        usize outer_count, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error cumtrapz_along_axis(ArrayRef<c64> y, ArrayRef<f64> x_vec,
                                        ArrayRef<f64> x_full, usize inner_stride, usize axis_len,
                                        usize outer_count, MutArrayRef<c64> out) noexcept;

// ============================================================================
// Finite-Difference Calculus (gradient, del2)
// ============================================================================

/// Contiguous 1D gradient (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error gradient_1d(ArrayRef<f64> src, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error gradient_1d(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error gradient_1d(ArrayRef<f64> src, ArrayRef<f64> x, MutArrayRef<f64> out) noexcept;

/// Strided 1D gradient (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error gradient_strided(StridedVecRef<f64> src, MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error gradient_strided(StridedVecRef<f64> src, f64 h,
                                     MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error gradient_strided(StridedVecRef<f64> src, ArrayRef<f64> x,
                                     MutStridedVecRef<f64> out) noexcept;

/// Column-major 2D gradients along dim-2 (across columns) and dim-1 (down columns), alias-safe.
[[nodiscard]] Error gradient_2d_cols(MatRef<f64> src, f64 hx, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error gradient_2d_rows(MatRef<f64> src, f64 hy, MutMatRef<f64> out) noexcept;

/// General N-D column-major axis gradient with uniform spacing `h > 0`, alias-safe.
[[nodiscard]] Error gradient_along_axis(ArrayRef<f64> src, usize inner_stride, usize axis_len,
                                        usize outer_count, f64 h, MutArrayRef<f64> out) noexcept;

/// General N-D column-major axis gradient with explicit coordinate vector `x`, alias-safe.
[[nodiscard]] Error gradient_along_axis_coords(ArrayRef<f64> src, ArrayRef<f64> x,
                                               usize inner_stride, usize axis_len,
                                               usize outer_count, MutArrayRef<f64> out) noexcept;

/// Contiguous 1D discrete-Laplacian term (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error del2_1d(ArrayRef<f64> src, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error del2_1d(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept;
/// Scaled 1D vector discrete Laplacian (`0.5 * del2_1d`, matching 2D vector convention).
[[nodiscard]] Error del2_1d_scaled(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept;

/// Strided 1D discrete-Laplacian term (`out.size() >= src.size()`, alias-safe).
[[nodiscard]] Error del2_strided(StridedVecRef<f64> src, MutStridedVecRef<f64> out) noexcept;
[[nodiscard]] Error del2_strided(StridedVecRef<f64> src, f64 h,
                                 MutStridedVecRef<f64> out) noexcept;

/// Column-major 2D discrete Laplacian `0.5 * (del2_cols + del2_rows)` (`out` matches `src` shape).
[[nodiscard]] Error del2_2d(MatRef<f64> src, f64 h, MutMatRef<f64> out,
                            Allocator* scratch_alloc = nullptr);
[[nodiscard]] Error del2_2d(MatRef<f64> src, f64 hx, f64 hy, MutMatRef<f64> out,
                            Allocator* scratch_alloc = nullptr);

[[nodiscard]] Error del2_1d_scaled_f32(ArrayRef<f32> src, f32 h, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error del2_2d_f32(MatRef<f32> src, f32 h, MutMatRef<f32> out,
                                Allocator* scratch_alloc = nullptr);
[[nodiscard]] Error del2_2d_f32(MatRef<f32> src, f32 hx, f32 hy, MutMatRef<f32> out,
                                Allocator* scratch_alloc = nullptr);

} // namespace stem::quad
