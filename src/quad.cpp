#include "stem/quad.h"

#include "keel/arena.h"
#include "keel/array.h"

using namespace keel;

namespace stem::quad {

namespace {

constexpr i32 kMaxDepth1D = 50;
constexpr i32 kMaxDepth2D = 32;
constexpr f64 kRoundoffFloor = 4.0 * 2.2204460492503131e-16;

// ============================================================================
// 1D Adaptive Gauss-Kronrod G7/K15
// ============================================================================

struct Gk15PairF64 {
    f64 k;
    f64 g;
};

struct Gk15PairC64 {
    c64 k;
    c64 g;
};

[[nodiscard]] Result<Gk15PairF64> gk15_f64(Fn1 fn, f64 a, f64 b) {
    const f64 half = 0.5 * (b - a);
    const f64 mid = a + half;
    f64 k_sum = 0.0;
    f64 g_sum = 0.0;
    for (usize i = 0; i < 15; ++i) {
        const f64 x = mid + half * kKronrodX[i];
        const f64 fv = fn(x);
        if (!is_finite(fv)) return ErrorCode::InvalidArgument;
        k_sum += kKronrodW[i] * fv;
        if ((i & 1u) == 1u) {
            g_sum += kGaussW[i / 2] * fv;
        }
    }
    const f64 kv = half * k_sum;
    const f64 gv = half * g_sum;
    if (!is_finite(kv) || !is_finite(gv)) return ErrorCode::InvalidArgument;
    return Gk15PairF64{kv, gv};
}

[[nodiscard]] Result<f64> adaptive_1d_f64(Fn1 fn, f64 a, f64 b, f64 abs_tol, i32 depth,
                                          i32 max_depth) {
    KEEL_TRY_ASSIGN(const Gk15PairF64 p, gk15_f64(fn, a, b));
    const f64 err = keel::abs(p.k - p.g);
    if (!is_finite(err)) return ErrorCode::InvalidArgument;
    const f64 eff_tol = max(abs_tol, kRoundoffFloor * keel::abs(p.k));
    if (err <= eff_tol) {
        return p.k;
    }
    if (depth >= max_depth) {
        return ErrorCode::NotConverged;
    }
    const f64 mid = a + 0.5 * (b - a);
    if (mid <= a || mid >= b) {
        return ErrorCode::NotConverged;
    }
    KEEL_TRY_ASSIGN(const f64 left, adaptive_1d_f64(fn, a, mid, abs_tol * 0.5, depth + 1, max_depth));
    KEEL_TRY_ASSIGN(const f64 right, adaptive_1d_f64(fn, mid, b, abs_tol * 0.5, depth + 1, max_depth));
    return left + right;
}

[[nodiscard]] Result<Gk15PairC64> gk15_c64(Fn1C fn, f64 a, f64 b) {
    const f64 half = 0.5 * (b - a);
    const f64 mid = a + half;
    c64 k_sum(0.0, 0.0);
    c64 g_sum(0.0, 0.0);
    for (usize i = 0; i < 15; ++i) {
        const f64 x = mid + half * kKronrodX[i];
        const c64 fv = fn(x);
        if (!is_finite(fv.real()) || !is_finite(fv.imag())) return ErrorCode::InvalidArgument;
        k_sum += kKronrodW[i] * fv;
        if ((i & 1u) == 1u) {
            g_sum += kGaussW[i / 2] * fv;
        }
    }
    const c64 kv = half * k_sum;
    const c64 gv = half * g_sum;
    if (!is_finite(kv.real()) || !is_finite(kv.imag()) || !is_finite(gv.real()) ||
        !is_finite(gv.imag())) {
        return ErrorCode::InvalidArgument;
    }
    return Gk15PairC64{kv, gv};
}

[[nodiscard]] Result<IntegralResultC64> adaptive_1d_err_c64(Fn1C fn, f64 a, f64 b, f64 abs_tol,
                                                      f64 rel_tol, i32 depth, i32 max_depth) {
    KEEL_TRY_ASSIGN(const Gk15PairC64 p, gk15_c64(fn, a, b));
    const f64 err = abs(p.k - p.g);
    if (!is_finite(err)) return ErrorCode::InvalidArgument;
    const f64 eff_tol = max(abs_tol, max(rel_tol, kRoundoffFloor) * abs(p.k));
    if (err <= eff_tol) {
        return IntegralResultC64{p.k, err, usize{15}};
    }
    if (depth >= max_depth) {
        return ErrorCode::NotConverged;
    }
    const f64 mid = a + 0.5 * (b - a);
    if (mid <= a || mid >= b) {
        return ErrorCode::NotConverged;
    }
    KEEL_TRY_ASSIGN(const IntegralResultC64 left,
                    adaptive_1d_err_c64(fn, a, mid, abs_tol * 0.5, rel_tol, depth + 1, max_depth));
    KEEL_TRY_ASSIGN(const IntegralResultC64 right,
                    adaptive_1d_err_c64(fn, mid, b, abs_tol * 0.5, rel_tol, depth + 1, max_depth));
    return IntegralResultC64{left.value + right.value, left.err_bound + right.err_bound,
                             usize{15} + left.func_evals + right.func_evals};
}

[[nodiscard]] Error adaptive_1d_array_c64(VecFn1C fn, usize dim, f64 a, f64 b, f64 abs_tol,
                                          f64 rel_tol, i32 depth, i32 max_depth,
                                          MutArrayRef<c64> out_vals, MutArrayRef<c64> fv,
                                          MutArrayRef<c64> k_vals, MutArrayRef<c64> g_vals,
                                          Array<Array<c64>>& depth_bufs, Allocator* salloc,
                                          f64& err_bound_out, usize& evals_out) {
    const f64 half = 0.5 * (b - a);
    const f64 mid = a + half;
    for (usize j = 0; j < dim; ++j) {
        k_vals[j] = c64(0.0, 0.0);
        g_vals[j] = c64(0.0, 0.0);
    }
    for (usize i = 0; i < 15; ++i) {
        const f64 x = mid + half * kKronrodX[i];
        if (!fn(x, fv)) {
            return ErrorCode::InvalidArgument;
        }
        const f64 kw = kKronrodW[i];
        const bool is_gauss = ((i & 1u) == 1u);
        const f64 gw = is_gauss ? kGaussW[i / 2] : 0.0;
        for (usize j = 0; j < dim; ++j) {
            const c64 sample = fv[j];
            if (!is_finite(sample.real()) || !is_finite(sample.imag())) {
                return ErrorCode::InvalidArgument;
            }
            k_vals[j] += kw * sample;
            if (is_gauss) {
                g_vals[j] += gw * sample;
            }
        }
    }

    f64 max_err = 0.0;
    f64 max_k = 0.0;
    for (usize j = 0; j < dim; ++j) {
        k_vals[j] *= half;
        g_vals[j] *= half;
        if (!is_finite(k_vals[j].real()) || !is_finite(k_vals[j].imag()) ||
            !is_finite(g_vals[j].real()) || !is_finite(g_vals[j].imag())) {
            return ErrorCode::InvalidArgument;
        }
        const f64 ej = abs(k_vals[j] - g_vals[j]);
        const f64 kj = abs(k_vals[j]);
        if (!is_finite(ej) || !is_finite(kj)) {
            return ErrorCode::InvalidArgument;
        }
        if (ej > max_err) max_err = ej;
        if (kj > max_k) max_k = kj;
    }

    const f64 eff_tol = max(abs_tol, max(rel_tol, kRoundoffFloor) * max_k);
    if (max_err <= eff_tol) {
        for (usize j = 0; j < dim; ++j) {
            out_vals[j] = k_vals[j];
        }
        err_bound_out = max_err;
        evals_out = 15;
        return Error::ok();
    }
    if (depth >= max_depth) {
        return ErrorCode::NotConverged;
    }
    const f64 split_mid = a + 0.5 * (b - a);
    if (split_mid <= a || split_mid >= b) {
        return ErrorCode::NotConverged;
    }

    const usize d_idx = as<usize>(depth);
    while (depth_bufs.size() <= d_idx) {
        depth_bufs.push_back(Array<c64>(dim, salloc));
    }
    MutArrayRef<c64> right_vals = depth_bufs[d_idx].as_mut_ref();

    f64 left_err = 0.0;
    f64 right_err = 0.0;
    usize left_evals = 0;
    usize right_evals = 0;
    KEEL_TRY(adaptive_1d_array_c64(fn, dim, a, split_mid, abs_tol * 0.5, rel_tol, depth + 1,
                                   max_depth, out_vals, fv, k_vals, g_vals, depth_bufs, salloc,
                                   left_err, left_evals));
    KEEL_TRY(adaptive_1d_array_c64(fn, dim, split_mid, b, abs_tol * 0.5, rel_tol, depth + 1,
                                   max_depth, right_vals, fv, k_vals, g_vals, depth_bufs, salloc,
                                   right_err, right_evals));
    for (usize j = 0; j < dim; ++j) {
        out_vals[j] += right_vals[j];
    }
    err_bound_out = left_err + right_err;
    evals_out = usize{15} + left_evals + right_evals;
    return Error::ok();
}

[[nodiscard]] Result<c64> adaptive_1d_c64(Fn1C fn, f64 a, f64 b, f64 abs_tol, i32 depth,
                                          i32 max_depth) {
    KEEL_TRY_ASSIGN(const IntegralResultC64 res,
                    adaptive_1d_err_c64(fn, a, b, abs_tol, 0.0, depth, max_depth));
    return res.value;
}

// ============================================================================
// 2D Adaptive Tensor-Product 15x15 Gauss-Kronrod
// ============================================================================

[[nodiscard]] Result<f64> adaptive_2d_f64(Fn2 fn, f64 x0, f64 x1, f64 y0, f64 y1, f64 tol,
                                          i32 depth, i32 max_depth) {
    const f64 half_x = 0.5 * (x1 - x0);
    const f64 mid_x = x0 + half_x;
    const f64 half_y = 0.5 * (y1 - y0);
    const f64 mid_y = y0 + half_y;

    f64 z[15][15];
    for (usize i = 0; i < 15; ++i) {
        const f64 xv = mid_x + half_x * kKronrodX[i];
        for (usize j = 0; j < 15; ++j) {
            const f64 yv = mid_y + half_y * kKronrodX[j];
            const f64 fv = fn(xv, yv);
            if (!is_finite(fv)) return ErrorCode::InvalidArgument;
            z[i][j] = fv;
        }
    }

    f64 kxy = 0.0;
    f64 gxky = 0.0;
    f64 kxgy = 0.0;
    f64 gxy = 0.0;
    for (usize i = 0; i < 15; ++i) {
        f64 ky = 0.0;
        f64 gy = 0.0;
        for (usize j = 0; j < 15; ++j) {
            ky += kKronrodW[j] * z[i][j];
            if ((j & 1u) == 1u) {
                gy += kGaussW[j / 2] * z[i][j];
            }
        }
        kxy += kKronrodW[i] * ky;
        kxgy += kKronrodW[i] * gy;
        if ((i & 1u) == 1u) {
            gxky += kGaussW[i / 2] * ky;
            gxy += kGaussW[i / 2] * gy;
        }
    }

    const f64 area_scale = half_x * half_y;
    kxy *= area_scale;
    gxky *= area_scale;
    kxgy *= area_scale;
    gxy *= area_scale;

    const f64 err_x = keel::abs(kxy - gxky);
    const f64 err_y = keel::abs(kxy - kxgy);
    const f64 err = max(keel::abs(kxy - gxy), max(err_x, err_y));
    if (!is_finite(kxy) || !is_finite(err)) return ErrorCode::InvalidArgument;
    const f64 eff_tol = max(tol, kRoundoffFloor * keel::abs(kxy));
    if (err <= eff_tol) {
        return kxy;
    }
    if (depth >= max_depth) {
        return ErrorCode::NotConverged;
    }

    const bool can_split_x = (mid_x > x0 && mid_x < x1);
    const bool can_split_y = (mid_y > y0 && mid_y < y1);
    if (!can_split_x && !can_split_y) {
        return ErrorCode::NotConverged;
    }

    const bool prefer_x =
        (err_x > err_y * 1.25 || (err_y <= err_x * 1.25 && (x1 - x0) >= (y1 - y0)));
    if ((prefer_x && can_split_x) || !can_split_y) {
        KEEL_TRY_ASSIGN(const f64 left,
                        adaptive_2d_f64(fn, x0, mid_x, y0, y1, tol * 0.5, depth + 1, max_depth));
        KEEL_TRY_ASSIGN(const f64 right,
                        adaptive_2d_f64(fn, mid_x, x1, y0, y1, tol * 0.5, depth + 1, max_depth));
        return left + right;
    }
    KEEL_TRY_ASSIGN(const f64 bot,
                    adaptive_2d_f64(fn, x0, x1, y0, mid_y, tol * 0.5, depth + 1, max_depth));
    KEEL_TRY_ASSIGN(const f64 top,
                    adaptive_2d_f64(fn, x0, x1, mid_y, y1, tol * 0.5, depth + 1, max_depth));
    return bot + top;
}

[[nodiscard]] Result<IntegralResultC64> adaptive_2d_err_c64(
    BatchFn2C batch_fn, Fn2C scalar_fn, f64 x0, f64 x1, f64 y0, f64 y1, f64 tol, f64 rel_tol,
    i32 depth, i32 max_depth, bool& batch_ok) {
    const f64 half_x = 0.5 * (x1 - x0);
    const f64 mid_x = x0 + half_x;
    const f64 half_y = 0.5 * (y1 - y0);
    const f64 mid_y = y0 + half_y;

    c64 z[15][15];
    bool evaluated = false;

    if (batch_ok && !batch_fn.empty()) {
        f64 xs[225];
        f64 ys[225];
        for (usize j = 0; j < 15; ++j) {
            const f64 yv = mid_y + half_y * kKronrodX[j];
            for (usize i = 0; i < 15; ++i) {
                xs[j * 15 + i] = mid_x + half_x * kKronrodX[i];
                ys[j * 15 + i] = yv;
            }
        }
        if (batch_fn(ArrayRef<f64>(xs, 225), ArrayRef<f64>(ys, 225),
                     MutArrayRef<c64>(&z[0][0], 225))) {
            evaluated = true;
        } else {
            batch_ok = false;
        }
    }

    if (!evaluated) {
        if (scalar_fn.empty()) {
            return ErrorCode::InvalidArgument;
        }
        for (usize j = 0; j < 15; ++j) {
            const f64 yv = mid_y + half_y * kKronrodX[j];
            for (usize i = 0; i < 15; ++i) {
                const f64 xv = mid_x + half_x * kKronrodX[i];
                z[j][i] = scalar_fn(xv, yv);
            }
        }
    }

    for (usize j = 0; j < 15; ++j) {
        for (usize i = 0; i < 15; ++i) {
            if (!is_finite(z[j][i].real()) || !is_finite(z[j][i].imag())) {
                return ErrorCode::InvalidArgument;
            }
        }
    }

    c64 kxy(0.0, 0.0);
    c64 gxky(0.0, 0.0);
    c64 kxgy(0.0, 0.0);
    c64 gxy(0.0, 0.0);
    for (usize i = 0; i < 15; ++i) {
        c64 ky(0.0, 0.0);
        c64 gy(0.0, 0.0);
        for (usize j = 0; j < 15; ++j) {
            ky += kKronrodW[j] * z[j][i];
            if ((j & 1u) == 1u) {
                gy += kGaussW[j / 2] * z[j][i];
            }
        }
        kxy += kKronrodW[i] * ky;
        kxgy += kKronrodW[i] * gy;
        if ((i & 1u) == 1u) {
            gxky += kGaussW[i / 2] * ky;
            gxy += kGaussW[i / 2] * gy;
        }
    }

    const f64 area_scale = half_x * half_y;
    kxy *= area_scale;
    gxky *= area_scale;
    kxgy *= area_scale;
    gxy *= area_scale;

    const f64 err_x = abs(kxy - gxky);
    const f64 err_y = abs(kxy - kxgy);
    const f64 err = max(abs(kxy - gxy), max(err_x, err_y));
    if (!is_finite(err) || !is_finite(kxy.real()) || !is_finite(kxy.imag())) {
        return ErrorCode::InvalidArgument;
    }
    const f64 eff_tol = max(tol, max(rel_tol, kRoundoffFloor) * abs(kxy));
    if (err <= eff_tol) {
        return IntegralResultC64{kxy, err, usize{225}};
    }
    if (depth >= max_depth) {
        return ErrorCode::NotConverged;
    }

    const bool can_split_x = (mid_x > x0 && mid_x < x1);
    const bool can_split_y = (mid_y > y0 && mid_y < y1);
    if (!can_split_x && !can_split_y) {
        return ErrorCode::NotConverged;
    }

    const bool prefer_x =
        (err_x > err_y * 1.25 || (err_y <= err_x * 1.25 && (x1 - x0) >= (y1 - y0)));
    if ((prefer_x && can_split_x) || !can_split_y) {
        KEEL_TRY_ASSIGN(const IntegralResultC64 left,
                        adaptive_2d_err_c64(batch_fn, scalar_fn, x0, mid_x, y0, y1, tol * 0.5,
                                            rel_tol, depth + 1, max_depth, batch_ok));
        KEEL_TRY_ASSIGN(const IntegralResultC64 right,
                        adaptive_2d_err_c64(batch_fn, scalar_fn, mid_x, x1, y0, y1, tol * 0.5,
                                            rel_tol, depth + 1, max_depth, batch_ok));
        return IntegralResultC64{left.value + right.value, left.err_bound + right.err_bound,
                                 usize{225} + left.func_evals + right.func_evals};
    }
    KEEL_TRY_ASSIGN(const IntegralResultC64 bot,
                    adaptive_2d_err_c64(batch_fn, scalar_fn, x0, x1, y0, mid_y, tol * 0.5, rel_tol,
                                        depth + 1, max_depth, batch_ok));
    KEEL_TRY_ASSIGN(const IntegralResultC64 top,
                    adaptive_2d_err_c64(batch_fn, scalar_fn, x0, x1, mid_y, y1, tol * 0.5, rel_tol,
                                        depth + 1, max_depth, batch_ok));
    return IntegralResultC64{bot.value + top.value, bot.err_bound + top.err_bound,
                             usize{225} + bot.func_evals + top.func_evals};
}

template <typename T>
[[nodiscard]] Error trapz_cols_impl(MatRef<T> y, ArrayRef<f64> x, MutArrayRef<T> out) noexcept {
    if (out.size() < y.cols()) return ErrorCode::InvalidArgument;
    const bool has_x = !x.empty();
    if (has_x && x.size() != y.rows()) return ErrorCode::InvalidArgument;
    if (y.empty()) return Error::ok();
    for (usize c = 0; c < y.cols(); ++c) {
        if (has_x) {
            KEEL_TRY_ASSIGN(const T val, trapz(x, y.col(c)));
            out[c] = val;
        } else {
            out[c] = trapz(y.col(c), 1.0);
        }
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error trapz_rows_impl(MatRef<T> y, ArrayRef<f64> x, MutArrayRef<T> out) noexcept {
    if (out.size() < y.rows()) return ErrorCode::InvalidArgument;
    const bool has_x = !x.empty();
    if (has_x && x.size() != y.cols()) return ErrorCode::InvalidArgument;
    if (y.empty()) return Error::ok();
    const StridedVecRef<f64> x_strided = has_x ? StridedVecRef<f64>(x) : StridedVecRef<f64>();
    for (usize r = 0; r < y.rows(); ++r) {
        if (has_x) {
            KEEL_TRY_ASSIGN(const T val, trapz_strided(x_strided, y.row(r)));
            out[r] = val;
        } else {
            out[r] = trapz_strided(y.row(r), 1.0);
        }
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error cumtrapz_cols_impl(MatRef<T> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                                       MutMatRef<T> out) noexcept {
    if (out.rows() != y.rows() || out.cols() != y.cols()) return ErrorCode::InvalidArgument;
    const bool has_vec = !x_vec.empty();
    const bool has_mat = !x_mat.empty();
    if (has_vec && has_mat) return ErrorCode::InvalidArgument;
    if (has_vec && x_vec.size() != y.rows()) return ErrorCode::InvalidArgument;
    if (has_mat && (x_mat.rows() != y.rows() || x_mat.cols() != y.cols())) {
        return ErrorCode::InvalidArgument;
    }
    if (y.empty()) return Error::ok();
    for (usize c = 0; c < y.cols(); ++c) {
        if (has_vec) {
            KEEL_TRY(cumtrapz(x_vec, y.col(c), out.col(c)));
        } else if (has_mat) {
            KEEL_TRY(cumtrapz(x_mat.col(c), y.col(c), out.col(c)));
        } else {
            KEEL_TRY(cumtrapz(y.col(c), out.col(c)));
        }
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error cumtrapz_rows_impl(MatRef<T> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                                       MutMatRef<T> out) noexcept {
    if (out.rows() != y.rows() || out.cols() != y.cols()) return ErrorCode::InvalidArgument;
    const bool has_vec = !x_vec.empty();
    const bool has_mat = !x_mat.empty();
    if (has_vec && has_mat) return ErrorCode::InvalidArgument;
    if (has_vec && x_vec.size() != y.cols()) return ErrorCode::InvalidArgument;
    if (has_mat && (x_mat.rows() != y.rows() || x_mat.cols() != y.cols())) {
        return ErrorCode::InvalidArgument;
    }
    if (y.empty()) return Error::ok();
    const StridedVecRef<f64> x_vec_strided = has_vec ? StridedVecRef<f64>(x_vec) : StridedVecRef<f64>();
    for (usize r = 0; r < y.rows(); ++r) {
        if (has_vec) {
            KEEL_TRY(cumtrapz_strided(x_vec_strided, y.row(r), out.row(r)));
        } else if (has_mat) {
            KEEL_TRY(cumtrapz_strided(x_mat.row(r), y.row(r), out.row(r)));
        } else {
            KEEL_TRY(cumtrapz_strided(y.row(r), out.row(r)));
        }
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error trapz_along_axis_impl(ArrayRef<T> y, ArrayRef<f64> x, usize inner_stride,
                                          usize axis_len, usize outer_count,
                                          MutArrayRef<T> out) noexcept {
    if (inner_stride == 0 || axis_len == 0 || outer_count == 0) return Error::ok();
    if (inner_stride > Limits<usize>::kMax / axis_len) return ErrorCode::InvalidArgument;
    const usize block_stride = inner_stride * axis_len;
    if (block_stride > Limits<usize>::kMax / outer_count) return ErrorCode::InvalidArgument;
    const usize total = block_stride * outer_count;
    if (y.size() < total) return ErrorCode::InvalidArgument;
    if (inner_stride > Limits<usize>::kMax / outer_count) return ErrorCode::InvalidArgument;
    const usize out_total = inner_stride * outer_count;
    if (out.size() < out_total) return ErrorCode::InvalidArgument;

    const bool has_x = !x.empty();
    if (has_x && x.size() != axis_len) return ErrorCode::InvalidArgument;
    if (axis_len <= 1) {
        for (usize k = 0; k < out_total; ++k) out[k] = T{0};
        return Error::ok();
    }
    const StridedVecRef<f64> x_ref = has_x ? StridedVecRef<f64>(x) : StridedVecRef<f64>();
    for (usize o = 0; o < outer_count; ++o) {
        const usize o_base = o * block_stride;
        const usize out_base = o * inner_stride;
        for (usize in = 0; in < inner_stride; ++in) {
            const usize base = o_base + in;
            const StridedVecRef<T> fiber(ArrayRef<T>(y.data() + base, total - base), axis_len,
                                         inner_stride);
            if (has_x) {
                KEEL_TRY_ASSIGN(const T val, trapz_strided(x_ref, fiber));
                out[out_base + in] = val;
            } else {
                out[out_base + in] = trapz_strided(fiber, 1.0);
            }
        }
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error cumtrapz_along_axis_impl(ArrayRef<T> y, ArrayRef<f64> x_vec,
                                             ArrayRef<f64> x_full, usize inner_stride,
                                             usize axis_len, usize outer_count,
                                             MutArrayRef<T> out) noexcept {
    if (inner_stride == 0 || axis_len == 0 || outer_count == 0) return Error::ok();
    if (inner_stride > Limits<usize>::kMax / axis_len) return ErrorCode::InvalidArgument;
    const usize block_stride = inner_stride * axis_len;
    if (block_stride > Limits<usize>::kMax / outer_count) return ErrorCode::InvalidArgument;
    const usize total = block_stride * outer_count;
    if (y.size() < total || out.size() < total) return ErrorCode::InvalidArgument;

    const bool has_vec = !x_vec.empty();
    const bool has_full = !x_full.empty();
    if (has_vec && has_full) return ErrorCode::InvalidArgument;
    if (has_vec && x_vec.size() != axis_len) return ErrorCode::InvalidArgument;
    if (has_full && x_full.size() < total) return ErrorCode::InvalidArgument;

    if (axis_len <= 1) {
        for (usize k = 0; k < total; ++k) out[k] = T{0};
        return Error::ok();
    }
    const StridedVecRef<f64> x_vec_ref =
        has_vec ? StridedVecRef<f64>(x_vec) : StridedVecRef<f64>();
    for (usize o = 0; o < outer_count; ++o) {
        const usize o_base = o * block_stride;
        for (usize in = 0; in < inner_stride; ++in) {
            const usize base = o_base + in;
            const usize rem = total - base;
            const StridedVecRef<T> y_fiber(ArrayRef<T>(y.data() + base, rem), axis_len,
                                           inner_stride);
            const MutStridedVecRef<T> out_fiber(MutArrayRef<T>(out.data() + base, rem), axis_len,
                                                inner_stride);
            if (has_vec) {
                KEEL_TRY(cumtrapz_strided(x_vec_ref, y_fiber, out_fiber));
            } else if (has_full) {
                const StridedVecRef<f64> x_fiber(ArrayRef<f64>(x_full.data() + base, rem),
                                                 axis_len, inner_stride);
                KEEL_TRY(cumtrapz_strided(x_fiber, y_fiber, out_fiber));
            } else {
                KEEL_TRY(cumtrapz_strided(y_fiber, out_fiber));
            }
        }
    }
    return Error::ok();
}

} // namespace

// ============================================================================
// Public Adaptive Quadrature API
// ============================================================================

Result<f64> integral_gk15(Fn1 fn, f64 a, f64 b) {
    if (fn.empty() || !is_finite(a) || !is_finite(b)) {
        return ErrorCode::InvalidArgument;
    }
    if (a == b) return 0.0;
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -1.0;
    }
    KEEL_TRY_ASSIGN(const Gk15PairF64 p, gk15_f64(fn, a, b));
    return sign * p.k;
}

Result<c64> integral_gk15_c64(Fn1C fn, f64 a, f64 b) {
    if (fn.empty() || !is_finite(a) || !is_finite(b)) {
        return ErrorCode::InvalidArgument;
    }
    if (a == b) return c64(0.0, 0.0);
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -1.0;
    }
    KEEL_TRY_ASSIGN(const Gk15PairC64 p, gk15_c64(fn, a, b));
    return sign * p.k;
}

Result<f64> integral(Fn1 fn, f64 a, f64 b, f64 abs_tol, i32 max_depth) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !(abs_tol > 0.0) || !is_finite(abs_tol) ||
        max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -1.0;
    }
    if (a == b) return 0.0;
    const i32 depth_limit = min(max_depth, kMaxDepth1D);
    KEEL_TRY_ASSIGN(const f64 val, adaptive_1d_f64(fn, a, b, abs_tol, 0, depth_limit));
    return sign * val;
}

Result<c64> integral_c64(Fn1C fn, f64 a, f64 b, f64 abs_tol, i32 max_depth) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !(abs_tol > 0.0) || !is_finite(abs_tol) ||
        max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(const IntegralResultC64 res,
                    integral_err_c64(fn, a, b, abs_tol, 0.0, max_depth));
    return res.value;
}

Result<IntegralResultC64> integral_err_c64(Fn1C fn, f64 a, f64 b, f64 abs_tol, f64 rel_tol,
                                           i32 max_depth) {
    if (fn.empty() || is_nan(a) || is_nan(b) || !is_finite(abs_tol) ||
        !is_finite(rel_tol) || abs_tol < 0.0 || rel_tol < 0.0 ||
        (abs_tol == 0.0 && rel_tol == 0.0) || max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -1.0;
    }
    if (a == b) return IntegralResultC64{c64(0.0, 0.0), 0.0, 0};
    const i32 depth_limit = min(max_depth, kMaxDepth1D);

    if (is_inf(a) && is_inf(b)) {
        const f64 half_abs = (abs_tol > 0.0) ? (0.5 * abs_tol) : 0.0;
        KEEL_TRY_ASSIGN(const IntegralResultC64 left,
                        integral_err_c64(fn, a, 0.0, half_abs, rel_tol, depth_limit));
        KEEL_TRY_ASSIGN(const IntegralResultC64 right,
                        integral_err_c64(fn, 0.0, b, half_abs, rel_tol, depth_limit));
        IntegralResultC64 res{
            sign * (left.value + right.value),
            left.err_bound + right.err_bound,
            left.func_evals + right.func_evals,
        };
        return res;
    }

    if (is_inf(b)) {
        auto mapped = [&fn, a](f64 t) -> c64 {
            const f64 omt = 1.0 - t;
            if (omt <= 0.0) return c64(0.0, 0.0);
            const f64 u = t / omt;
            const f64 x = a + u * u;
            const f64 jac = (2.0 * t) / (omt * omt * omt);
            return fn(x) * jac;
        };
        KEEL_TRY_ASSIGN(IntegralResultC64 res,
                        adaptive_1d_err_c64(Fn1C(mapped), 0.0, 1.0, abs_tol, rel_tol, 0,
                                            depth_limit));
        res.value *= sign;
        return res;
    }

    if (is_inf(a)) {
        auto mapped = [&fn, b](f64 t) -> c64 {
            const f64 omt = 1.0 - t;
            if (omt <= 0.0) return c64(0.0, 0.0);
            const f64 u = t / omt;
            const f64 x = b - u * u;
            const f64 jac = (2.0 * t) / (omt * omt * omt);
            return fn(x) * jac;
        };
        KEEL_TRY_ASSIGN(IntegralResultC64 res,
                        adaptive_1d_err_c64(Fn1C(mapped), 0.0, 1.0, abs_tol, rel_tol, 0,
                                            depth_limit));
        res.value *= sign;
        return res;
    }

    KEEL_TRY_ASSIGN(IntegralResultC64 res,
                    adaptive_1d_err_c64(fn, a, b, abs_tol, rel_tol, 0, depth_limit));
    res.value *= sign;
    return res;
}

Result<IntegralResultC64> integral_waypoints_c64(Fn1C fn, f64 a, f64 b, ArrayRef<c64> waypoints,
                                                 f64 abs_tol, f64 rel_tol, i32 max_depth) {
    if (fn.empty() || is_nan(a) || is_nan(b) || !is_finite(abs_tol) ||
        !is_finite(rel_tol) || abs_tol < 0.0 || rel_tol < 0.0 ||
        (abs_tol == 0.0 && rel_tol == 0.0) || max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < waypoints.size(); ++i) {
        const c64 w = waypoints[i];
        if (!is_finite(w.real()) || !is_finite(w.imag()) || w.imag() != 0.0) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (waypoints.empty()) {
        return integral_err_c64(fn, a, b, abs_tol, rel_tol, max_depth);
    }

    const usize n_seg = waypoints.size() + 1;
    const f64 seg_abs_tol = (abs_tol > 0.0) ? (abs_tol / as<f64>(n_seg)) : 0.0;
    IntegralResultC64 total{c64(0.0, 0.0), 0.0, 0};
    for (usize k = 0; k < n_seg; ++k) {
        const f64 s0 = (k == 0) ? a : waypoints[k - 1].real();
        const f64 s1 = (k == waypoints.size()) ? b : waypoints[k].real();
        KEEL_TRY_ASSIGN(const IntegralResultC64 seg,
                        integral_err_c64(fn, s0, s1, seg_abs_tol, rel_tol, max_depth));
        total.value += seg.value;
        total.err_bound += seg.err_bound;
        total.func_evals += seg.func_evals;
    }
    return total;
}

Result<IntegralResultC64> integral_contour_c64(ContourFnC fn, c64 a, c64 b, ArrayRef<c64> waypoints,
                                               f64 abs_tol, f64 rel_tol, i32 max_depth) {
    if (fn.empty() || !is_finite(a.real()) || !is_finite(a.imag()) || !is_finite(b.real()) ||
        !is_finite(b.imag()) || !is_finite(abs_tol) || !is_finite(rel_tol) || abs_tol < 0.0 ||
        rel_tol < 0.0 || (abs_tol == 0.0 && rel_tol == 0.0) || max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < waypoints.size(); ++i) {
        const c64 w = waypoints[i];
        if (!is_finite(w.real()) || !is_finite(w.imag())) {
            return ErrorCode::InvalidArgument;
        }
    }

    const usize n_seg = waypoints.size() + 1;
    const f64 seg_abs_tol = (abs_tol > 0.0) ? (abs_tol / as<f64>(n_seg)) : 0.0;
    IntegralResultC64 total{c64(0.0, 0.0), 0.0, 0};
    for (usize k = 0; k < n_seg; ++k) {
        const c64 z0 = (k == 0) ? a : waypoints[k - 1];
        const c64 z1 = (k == waypoints.size()) ? b : waypoints[k];
        const c64 dz = z1 - z0;
        if (dz.real() == 0.0 && dz.imag() == 0.0) {
            continue;
        }
        auto param_fn = [&](f64 t) -> c64 { return fn(z0 + t * dz) * dz; };
        KEEL_TRY_ASSIGN(const IntegralResultC64 seg,
                        integral_err_c64(param_fn, 0.0, 1.0, seg_abs_tol, rel_tol, max_depth));
        total.value += seg.value;
        total.err_bound += seg.err_bound;
        total.func_evals += seg.func_evals;
    }
    return total;
}

Error integral_array_c64(VecFn1C fn, usize dim, f64 a, f64 b, f64 abs_tol, f64 rel_tol,
                         i32 max_depth, MutArrayRef<c64> out_vals, f64* err_bound_out,
                         usize* func_evals_out, Allocator* alloc) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !is_finite(abs_tol) ||
        !is_finite(rel_tol) || abs_tol < 0.0 || rel_tol < 0.0 ||
        (abs_tol == 0.0 && rel_tol == 0.0) || max_depth < 0 || out_vals.size() < dim) {
        return ErrorCode::InvalidArgument;
    }
    if (dim == 0) {
        if (err_bound_out) *err_bound_out = 0.0;
        if (func_evals_out) *func_evals_out = 0;
        return Error::ok();
    }
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -1.0;
    }
    if (a == b) {
        for (usize j = 0; j < dim; ++j) {
            out_vals[j] = c64(0.0, 0.0);
        }
        if (err_bound_out) *err_bound_out = 0.0;
        if (func_evals_out) *func_evals_out = 0;
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<c64> fv(dim, salloc);
    Array<c64> k_vals(dim, salloc);
    Array<c64> g_vals(dim, salloc);
    Array<Array<c64>> depth_bufs(salloc);

    const i32 depth_limit = min(max_depth, kMaxDepth1D);
    f64 err_bound = 0.0;
    usize evals = 0;
    KEEL_TRY(adaptive_1d_array_c64(fn, dim, a, b, abs_tol, rel_tol, 0, depth_limit, out_vals,
                                   fv.as_mut_ref(), k_vals.as_mut_ref(), g_vals.as_mut_ref(),
                                   depth_bufs, salloc, err_bound, evals));
    if (sign < 0.0) {
        for (usize j = 0; j < dim; ++j) {
            out_vals[j] *= sign;
        }
    }
    if (err_bound_out) *err_bound_out = err_bound;
    if (func_evals_out) *func_evals_out = evals;
    return Error::ok();
}

Result<f64> integral2(Fn2 fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol, i32 max_depth) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !is_finite(c) || !is_finite(d) ||
        !(abs_tol > 0.0) || !is_finite(abs_tol) || max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -sign;
    }
    if (d < c) {
        swap(c, d);
        sign = -sign;
    }
    if (a == b || c == d) return 0.0;
    const i32 depth_limit = min(max_depth, kMaxDepth2D);
    KEEL_TRY_ASSIGN(const f64 val, adaptive_2d_f64(fn, a, b, c, d, abs_tol, 0, depth_limit));
    return sign * val;
}

Result<c64> integral2_c64(Fn2C fn, f64 a, f64 b, f64 c, f64 d, f64 abs_tol, i32 max_depth) {
    return integral2_batch_c64(nullptr, fn, a, b, c, d, abs_tol, max_depth);
}

Result<c64> integral2_batch_c64(BatchFn2C batch_fn, Fn2C scalar_fn, f64 a, f64 b, f64 c, f64 d,
                                f64 abs_tol, i32 max_depth) {
    if ((scalar_fn.empty() && batch_fn.empty()) || !is_finite(a) || !is_finite(b) ||
        !is_finite(c) || !is_finite(d) || !(abs_tol > 0.0) || !is_finite(abs_tol) ||
        max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(const IntegralResultC64 res,
                    integral2_batch_err_c64(batch_fn, scalar_fn, a, b, c, d, abs_tol, 0.0, max_depth));
    return res.value;
}

Result<IntegralResultC64> integral2_batch_err_c64(BatchFn2C batch_fn, Fn2C scalar_fn, f64 a, f64 b,
                                                  f64 c, f64 d, f64 abs_tol, f64 rel_tol,
                                                  i32 max_depth) {
    if ((scalar_fn.empty() && batch_fn.empty()) || !is_finite(a) || !is_finite(b) ||
        !is_finite(c) || !is_finite(d) || !is_finite(abs_tol) || !is_finite(rel_tol) ||
        abs_tol < 0.0 || rel_tol < 0.0 || (abs_tol == 0.0 && rel_tol == 0.0) || max_depth < 0) {
        return ErrorCode::InvalidArgument;
    }
    f64 sign = 1.0;
    if (b < a) {
        swap(a, b);
        sign = -sign;
    }
    if (d < c) {
        swap(c, d);
        sign = -sign;
    }
    if (a == b || c == d) return IntegralResultC64{c64(0.0, 0.0), 0.0};
    const i32 depth_limit = min(max_depth, kMaxDepth2D);
    bool batch_ok = !batch_fn.empty();
    KEEL_TRY_ASSIGN(IntegralResultC64 res,
                    adaptive_2d_err_c64(batch_fn, scalar_fn, a, b, c, d, abs_tol, rel_tol, 0,
                                        depth_limit, batch_ok));
    res.value *= sign;
    return res;
}

Result<f64> integral3(Fn3 fn, f64 a, f64 b, f64 c, f64 d, f64 e, f64 f, f64 abs_tol,
                      i32 max_depth_outer, i32 max_depth_inner) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !is_finite(c) || !is_finite(d) ||
        !is_finite(e) || !is_finite(f) || !(abs_tol > 0.0) || !is_finite(abs_tol) ||
        max_depth_outer < 0 || max_depth_inner < 0) {
        return ErrorCode::InvalidArgument;
    }
    if (a == b || c == d || e == f) return 0.0;

    const f64 span_x = max(1.0, keel::abs(b - a));
    const f64 inner_tol = max(1e-15, (0.25 * abs_tol) / span_x);
    Error inner_err = Error::ok();
    auto outer_fn = [&](f64 x) -> f64 {
        if (!inner_err.is_ok()) return kNaN;
        auto inner_fn = [&](f64 y, f64 z) -> f64 { return fn(x, y, z); };
        auto r = integral2(inner_fn, c, d, e, f, inner_tol, max_depth_inner);
        if (!r.is_ok()) {
            inner_err = r.error();
            return kNaN;
        }
        return r.value();
    };
    auto out_res = integral(outer_fn, a, b, abs_tol, max_depth_outer);
    if (!inner_err.is_ok()) return inner_err;
    return out_res;
}

Result<c64> integral3_c64(Fn3C fn, f64 a, f64 b, f64 c, f64 d, f64 e, f64 f, f64 abs_tol,
                          i32 max_depth_outer, i32 max_depth_inner) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !is_finite(c) || !is_finite(d) ||
        !is_finite(e) || !is_finite(f) || !(abs_tol > 0.0) || !is_finite(abs_tol) ||
        max_depth_outer < 0 || max_depth_inner < 0) {
        return ErrorCode::InvalidArgument;
    }
    if (a == b || c == d || e == f) return c64(0.0, 0.0);

    const f64 span_x = max(1.0, keel::abs(b - a));
    const f64 inner_tol = max(1e-15, (0.25 * abs_tol) / span_x);
    Error inner_err = Error::ok();
    auto outer_fn = [&](f64 x) -> c64 {
        if (!inner_err.is_ok()) return c64(kNaN, kNaN);
        auto inner_fn = [&](f64 y, f64 z) -> c64 { return fn(x, y, z); };
        auto r = integral2_c64(inner_fn, c, d, e, f, inner_tol, max_depth_inner);
        if (!r.is_ok()) {
            inner_err = r.error();
            return c64(kNaN, kNaN);
        }
        return r.value();
    };
    auto out_res = integral_c64(outer_fn, a, b, abs_tol, max_depth_outer);
    if (!inner_err.is_ok()) return inner_err;
    return out_res;
}

// ============================================================================
// Discrete Trapezoidal Integration
// ============================================================================

f64 trapz_strided(StridedVecRef<f64> y, f64 dx) noexcept {
    const usize n = y.size();
    if (n < 2) return 0.0;
    f64 sum = 0.0;
    for (usize i = 1; i < n; ++i) {
        sum += 0.5 * (y(i - 1) + y(i));
    }
    return sum * dx;
}

c64 trapz_strided(StridedVecRef<c64> y, f64 dx) noexcept {
    const usize n = y.size();
    if (n < 2) return c64(0.0, 0.0);
    c64 sum(0.0, 0.0);
    for (usize i = 1; i < n; ++i) {
        sum += 0.5 * (y(i - 1) + y(i));
    }
    return sum * dx;
}

Result<f64> trapz_strided(StridedVecRef<f64> x, StridedVecRef<f64> y) noexcept {
    const usize n = y.size();
    if (x.size() != n) return ErrorCode::InvalidArgument;
    if (n < 2) return 0.0;
    f64 sum = 0.0;
    for (usize i = 1; i < n; ++i) {
        sum += 0.5 * (y(i - 1) + y(i)) * (x(i) - x(i - 1));
    }
    return sum;
}

Result<c64> trapz_strided(StridedVecRef<f64> x, StridedVecRef<c64> y) noexcept {
    const usize n = y.size();
    if (x.size() != n) return ErrorCode::InvalidArgument;
    if (n < 2) return c64(0.0, 0.0);
    c64 sum(0.0, 0.0);
    for (usize i = 1; i < n; ++i) {
        sum += 0.5 * (y(i - 1) + y(i)) * (x(i) - x(i - 1));
    }
    return sum;
}

f64 trapz(ArrayRef<f64> y, f64 dx) noexcept {
    return trapz_strided(StridedVecRef<f64>(y, y.size(), 1), dx);
}

c64 trapz(ArrayRef<c64> y, f64 dx) noexcept {
    return trapz_strided(StridedVecRef<c64>(y, y.size(), 1), dx);
}

Result<f64> trapz(ArrayRef<f64> x, ArrayRef<f64> y) noexcept {
    if (x.size() != y.size()) return ErrorCode::InvalidArgument;
    return trapz_strided(StridedVecRef<f64>(x, x.size(), 1), StridedVecRef<f64>(y, y.size(), 1));
}

Result<c64> trapz(ArrayRef<f64> x, ArrayRef<c64> y) noexcept {
    if (x.size() != y.size()) return ErrorCode::InvalidArgument;
    return trapz_strided(StridedVecRef<f64>(x, x.size(), 1), StridedVecRef<c64>(y, y.size(), 1));
}

Error cumtrapz_strided(StridedVecRef<f64> y, MutStridedVecRef<f64> out) noexcept {
    return cumtrapz_strided(y, 1.0, out);
}

Error cumtrapz_strided(StridedVecRef<f64> y, f64 dx, MutStridedVecRef<f64> out) noexcept {
    if (!is_finite(dx)) return ErrorCode::InvalidArgument;
    const usize n = y.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    f64 prev_y = y(0);
    f64 acc = 0.0;
    out(0) = 0.0;
    for (usize i = 1; i < n; ++i) {
        const f64 cur_y = y(i);
        acc += 0.5 * (prev_y + cur_y) * dx;
        out(i) = acc;
        prev_y = cur_y;
    }
    return Error::ok();
}

Error cumtrapz_strided(StridedVecRef<c64> y, MutStridedVecRef<c64> out) noexcept {
    return cumtrapz_strided(y, 1.0, out);
}

Error cumtrapz_strided(StridedVecRef<c64> y, f64 dx, MutStridedVecRef<c64> out) noexcept {
    if (!is_finite(dx)) return ErrorCode::InvalidArgument;
    const usize n = y.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    c64 prev_y = y(0);
    c64 acc(0.0, 0.0);
    out(0) = c64(0.0, 0.0);
    for (usize i = 1; i < n; ++i) {
        const c64 cur_y = y(i);
        acc += 0.5 * (prev_y + cur_y) * dx;
        out(i) = acc;
        prev_y = cur_y;
    }
    return Error::ok();
}

Error cumtrapz_strided(StridedVecRef<f64> x, StridedVecRef<f64> y,
                       MutStridedVecRef<f64> out) noexcept {
    const usize n = y.size();
    if (x.size() != n || out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    f64 prev_y = y(0);
    f64 acc = 0.0;
    out(0) = 0.0;
    for (usize i = 1; i < n; ++i) {
        const f64 cur_y = y(i);
        acc += 0.5 * (prev_y + cur_y) * (x(i) - x(i - 1));
        out(i) = acc;
        prev_y = cur_y;
    }
    return Error::ok();
}

Error cumtrapz_strided(StridedVecRef<f64> x, StridedVecRef<c64> y,
                       MutStridedVecRef<c64> out) noexcept {
    const usize n = y.size();
    if (x.size() != n || out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    c64 prev_y = y(0);
    c64 acc(0.0, 0.0);
    out(0) = c64(0.0, 0.0);
    for (usize i = 1; i < n; ++i) {
        const c64 cur_y = y(i);
        acc += 0.5 * (prev_y + cur_y) * (x(i) - x(i - 1));
        out(i) = acc;
        prev_y = cur_y;
    }
    return Error::ok();
}

Error cumtrapz(ArrayRef<f64> y, MutArrayRef<f64> out) noexcept {
    return cumtrapz(y, 1.0, out);
}

Error cumtrapz(ArrayRef<f64> y, f64 dx, MutArrayRef<f64> out) noexcept {
    if (!is_finite(dx) || out.size() < y.size()) return ErrorCode::InvalidArgument;
    if (y.empty()) return Error::ok();
    return cumtrapz_strided(StridedVecRef<f64>(y, y.size(), 1), dx,
                            MutStridedVecRef<f64>(out, y.size(), 1));
}

Error cumtrapz(ArrayRef<c64> y, MutArrayRef<c64> out) noexcept {
    return cumtrapz(y, 1.0, out);
}

Error cumtrapz(ArrayRef<c64> y, f64 dx, MutArrayRef<c64> out) noexcept {
    if (!is_finite(dx) || out.size() < y.size()) return ErrorCode::InvalidArgument;
    if (y.empty()) return Error::ok();
    return cumtrapz_strided(StridedVecRef<c64>(y, y.size(), 1), dx,
                            MutStridedVecRef<c64>(out, y.size(), 1));
}

Error cumtrapz(ArrayRef<f64> x, ArrayRef<f64> y, MutArrayRef<f64> out) noexcept {
    if (x.size() != y.size() || out.size() < y.size()) return ErrorCode::InvalidArgument;
    if (y.empty()) return Error::ok();
    return cumtrapz_strided(StridedVecRef<f64>(x, x.size(), 1), StridedVecRef<f64>(y, y.size(), 1),
                            MutStridedVecRef<f64>(out, y.size(), 1));
}

Error cumtrapz(ArrayRef<f64> x, ArrayRef<c64> y, MutArrayRef<c64> out) noexcept {
    if (x.size() != y.size() || out.size() < y.size()) return ErrorCode::InvalidArgument;
    if (y.empty()) return Error::ok();
    return cumtrapz_strided(StridedVecRef<f64>(x, x.size(), 1), StridedVecRef<c64>(y, y.size(), 1),
                            MutStridedVecRef<c64>(out, y.size(), 1));
}

Error trapz_cols(MatRef<f64> y, ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    return trapz_cols_impl(y, x, out);
}

Error trapz_cols(MatRef<c64> y, ArrayRef<f64> x, MutArrayRef<c64> out) noexcept {
    return trapz_cols_impl(y, x, out);
}

Error trapz_rows(MatRef<f64> y, ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    return trapz_rows_impl(y, x, out);
}

Error trapz_rows(MatRef<c64> y, ArrayRef<f64> x, MutArrayRef<c64> out) noexcept {
    return trapz_rows_impl(y, x, out);
}

Error cumtrapz_cols(MatRef<f64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                    MutMatRef<f64> out) noexcept {
    return cumtrapz_cols_impl(y, x_vec, x_mat, out);
}

Error cumtrapz_cols(MatRef<c64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                    MutMatRef<c64> out) noexcept {
    return cumtrapz_cols_impl(y, x_vec, x_mat, out);
}

Error cumtrapz_rows(MatRef<f64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                    MutMatRef<f64> out) noexcept {
    return cumtrapz_rows_impl(y, x_vec, x_mat, out);
}

Error cumtrapz_rows(MatRef<c64> y, ArrayRef<f64> x_vec, MatRef<f64> x_mat,
                    MutMatRef<c64> out) noexcept {
    return cumtrapz_rows_impl(y, x_vec, x_mat, out);
}

Error trapz_along_axis(ArrayRef<f64> y, ArrayRef<f64> x, usize inner_stride, usize axis_len,
                       usize outer_count, MutArrayRef<f64> out) noexcept {
    return trapz_along_axis_impl(y, x, inner_stride, axis_len, outer_count, out);
}

Error trapz_along_axis(ArrayRef<c64> y, ArrayRef<f64> x, usize inner_stride, usize axis_len,
                       usize outer_count, MutArrayRef<c64> out) noexcept {
    return trapz_along_axis_impl(y, x, inner_stride, axis_len, outer_count, out);
}

Error cumtrapz_along_axis(ArrayRef<f64> y, ArrayRef<f64> x_vec, ArrayRef<f64> x_full,
                          usize inner_stride, usize axis_len, usize outer_count,
                          MutArrayRef<f64> out) noexcept {
    return cumtrapz_along_axis_impl(y, x_vec, x_full, inner_stride, axis_len, outer_count, out);
}

Error cumtrapz_along_axis(ArrayRef<c64> y, ArrayRef<f64> x_vec, ArrayRef<f64> x_full,
                          usize inner_stride, usize axis_len, usize outer_count,
                          MutArrayRef<c64> out) noexcept {
    return cumtrapz_along_axis_impl(y, x_vec, x_full, inner_stride, axis_len, outer_count, out);
}

// ============================================================================
// Finite-Difference Calculus
// ============================================================================

Error gradient_strided(StridedVecRef<f64> src, MutStridedVecRef<f64> out) noexcept {
    return gradient_strided(src, 1.0, out);
}

Error gradient_strided(StridedVecRef<f64> src, f64 h, MutStridedVecRef<f64> out) noexcept {
    if (!(h != 0.0) || !is_finite(h)) return ErrorCode::InvalidArgument;
    const usize n = src.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    if (n == 1) {
        out(0) = 0.0;
        return Error::ok();
    }
    const f64 inv2h = 0.5 / h;
    const f64 inv_h = 1.0 / h;
    f64 prev = src(0);
    f64 curr = src(1);
    out(0) = (curr - prev) * inv_h;
    for (usize i = 1; i + 1 < n; ++i) {
        const f64 next = src(i + 1);
        out(i) = (next - prev) * inv2h;
        prev = curr;
        curr = next;
    }
    out(n - 1) = (curr - prev) * inv_h;
    return Error::ok();
}

Error gradient_1d(ArrayRef<f64> src, MutArrayRef<f64> out) noexcept {
    return gradient_1d(src, 1.0, out);
}

Error gradient_1d(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept {
    if (!(h != 0.0) || !is_finite(h) || out.size() < src.size()) return ErrorCode::InvalidArgument;
    if (src.empty()) return Error::ok();
    return gradient_strided(StridedVecRef<f64>(src, src.size(), 1), h,
                            MutStridedVecRef<f64>(out, src.size(), 1));
}

Error gradient_strided(StridedVecRef<f64> src, ArrayRef<f64> x,
                       MutStridedVecRef<f64> out) noexcept {
    const usize n = src.size();
    if (x.size() != n || out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    if (n == 1) {
        out(0) = 0.0;
        return Error::ok();
    }
    f64 prev = src(0);
    f64 curr = src(1);
    out(0) = (curr - prev) / (x[1] - x[0]);
    for (usize i = 1; i + 1 < n; ++i) {
        const f64 next = src(i + 1);
        out(i) = (next - prev) / (x[i + 1] - x[i - 1]);
        prev = curr;
        curr = next;
    }
    out(n - 1) = (curr - prev) / (x[n - 1] - x[n - 2]);
    return Error::ok();
}

Error gradient_1d(ArrayRef<f64> src, ArrayRef<f64> x, MutArrayRef<f64> out) noexcept {
    const usize n = src.size();
    if (x.size() != n || out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    return gradient_strided(StridedVecRef<f64>(src, n, 1), x, MutStridedVecRef<f64>(out, n, 1));
}

Error gradient_2d_cols(MatRef<f64> src, f64 hx, MutMatRef<f64> out) noexcept {
    if (out.rows() != src.rows() || out.cols() != src.cols() || !(hx > 0.0) || !is_finite(hx)) {
        return ErrorCode::InvalidArgument;
    }
    if (src.empty()) return Error::ok();
    for (usize r = 0; r < src.rows(); ++r) {
        KEEL_TRY(gradient_strided(src.row(r), hx, out.row(r)));
    }
    return Error::ok();
}

Error gradient_2d_rows(MatRef<f64> src, f64 hy, MutMatRef<f64> out) noexcept {
    if (out.rows() != src.rows() || out.cols() != src.cols() || !(hy > 0.0) || !is_finite(hy)) {
        return ErrorCode::InvalidArgument;
    }
    if (src.empty()) return Error::ok();
    for (usize c = 0; c < src.cols(); ++c) {
        KEEL_TRY(gradient_1d(src.col(c), hy, out.col(c)));
    }
    return Error::ok();
}

Error gradient_along_axis(ArrayRef<f64> src, usize inner_stride, usize axis_len, usize outer_count,
                          f64 h, MutArrayRef<f64> out) noexcept {
    if (!(h > 0.0) || !is_finite(h)) return ErrorCode::InvalidArgument;
    if (inner_stride == 0 || axis_len == 0 || outer_count == 0) return Error::ok();
    if (inner_stride > Limits<usize>::kMax / axis_len) return ErrorCode::InvalidArgument;
    const usize block_stride = inner_stride * axis_len;
    if (block_stride > Limits<usize>::kMax / outer_count) return ErrorCode::InvalidArgument;
    const usize total = block_stride * outer_count;
    if (src.size() < total || out.size() < total) return ErrorCode::InvalidArgument;

    if (axis_len == 1) {
        for (usize i = 0; i < total; ++i) out[i] = 0.0;
        return Error::ok();
    }
    if (inner_stride == 1) {
        for (usize o = 0; o < outer_count; ++o) {
            const usize off = o * axis_len;
            KEEL_TRY(gradient_1d(src.slice(off, axis_len), h, out.slice(off, axis_len)));
        }
        return Error::ok();
    }
    for (usize o = 0; o < outer_count; ++o) {
        const usize o_base = o * block_stride;
        for (usize in = 0; in < inner_stride; ++in) {
            const usize base = o_base + in;
            const usize rem = total - base;
            KEEL_TRY(gradient_strided(
                StridedVecRef<f64>(ArrayRef<f64>(src.data() + base, rem), axis_len, inner_stride),
                h,
                MutStridedVecRef<f64>(MutArrayRef<f64>(out.data() + base, rem), axis_len,
                                      inner_stride)));
        }
    }
    return Error::ok();
}

Error gradient_along_axis_coords(ArrayRef<f64> src, ArrayRef<f64> x, usize inner_stride,
                                 usize axis_len, usize outer_count,
                                 MutArrayRef<f64> out) noexcept {
    if (inner_stride == 0 || axis_len == 0 || outer_count == 0) {
        return x.size() == axis_len ? Error::ok() : ErrorCode::InvalidArgument;
    }
    if (x.size() != axis_len) return ErrorCode::InvalidArgument;
    if (inner_stride > Limits<usize>::kMax / axis_len) return ErrorCode::InvalidArgument;
    const usize block_stride = inner_stride * axis_len;
    if (block_stride > Limits<usize>::kMax / outer_count) return ErrorCode::InvalidArgument;
    const usize total = block_stride * outer_count;
    if (src.size() < total || out.size() < total) return ErrorCode::InvalidArgument;

    if (axis_len == 1) {
        for (usize i = 0; i < total; ++i) out[i] = 0.0;
        return Error::ok();
    }
    if (inner_stride == 1) {
        for (usize o = 0; o < outer_count; ++o) {
            const usize off = o * axis_len;
            KEEL_TRY(gradient_1d(src.slice(off, axis_len), x, out.slice(off, axis_len)));
        }
        return Error::ok();
    }
    for (usize o = 0; o < outer_count; ++o) {
        const usize o_base = o * block_stride;
        for (usize in = 0; in < inner_stride; ++in) {
            const usize base = o_base + in;
            const usize rem = total - base;
            KEEL_TRY(gradient_strided(
                StridedVecRef<f64>(ArrayRef<f64>(src.data() + base, rem), axis_len, inner_stride),
                x,
                MutStridedVecRef<f64>(MutArrayRef<f64>(out.data() + base, rem), axis_len,
                                      inner_stride)));
        }
    }
    return Error::ok();
}

template <typename T>
Error del2_strided_impl(StridedVecRef<T> src, T h, MutStridedVecRef<T> out) noexcept {
    if (!(h != as<T>(0)) || !is_finite(h)) return ErrorCode::InvalidArgument;
    const usize n = src.size();
    if (out.size() < n) return ErrorCode::InvalidArgument;
    if (n == 0) return Error::ok();
    if (n < 3) {
        for (usize i = 0; i < n; ++i) {
            out(i) = as<T>(0);
        }
        return Error::ok();
    }
    const T inv = as<T>(1) / (as<T>(2) * h * h);
    T prev = src(0);
    T curr = src(1);
    for (usize i = 1; i + 1 < n; ++i) {
        const T next = src(i + 1);
        out(i) = ((next - curr) - (curr - prev)) * inv;
        prev = curr;
        curr = next;
    }
    if (n == 3) {
        out(0) = out(1);
        out(2) = out(1);
    } else {
        out(0) = as<T>(2) * out(1) - out(2);
        out(n - 1) = as<T>(2) * out(n - 2) - out(n - 3);
    }
    return Error::ok();
}

template <typename T>
Error del2_1d_impl(ArrayRef<T> src, T h, MutArrayRef<T> out) noexcept {
    if (!(h != as<T>(0)) || !is_finite(h) || out.size() < src.size()) return ErrorCode::InvalidArgument;
    if (src.empty()) return Error::ok();
    return del2_strided_impl<T>(StridedVecRef<T>(src, src.size(), 1), h,
                                MutStridedVecRef<T>(out, src.size(), 1));
}

template <typename T>
Error del2_1d_scaled_impl(ArrayRef<T> src, T h, MutArrayRef<T> out) noexcept {
    if (!(h > as<T>(0)) || !is_finite(h) || out.size() < src.size()) return ErrorCode::InvalidArgument;
    if (src.empty()) return Error::ok();
    KEEL_TRY(del2_1d_impl<T>(src, h, out));
    for (usize i = 0; i < src.size(); ++i) {
        out[i] *= as<T>(0.5);
    }
    return Error::ok();
}

template <typename T>
Error del2_2d_impl(MatRef<T> src, T hx, T hy, MutMatRef<T> out, Allocator* scratch_alloc) {
    if (out.rows() != src.rows() || out.cols() != src.cols() || !(hx > as<T>(0)) || !is_finite(hx) ||
        !(hy > as<T>(0)) || !is_finite(hy)) {
        return ErrorCode::InvalidArgument;
    }
    if (src.empty()) return Error::ok();

    const usize rows = src.rows();
    const usize cols = src.cols();
    const usize total = rows * cols;
    Allocator* alloc = scratch_alloc ? scratch_alloc : default_allocator();
    Array<T> g_cols(alloc);
    Array<T> g_rows(alloc);
    g_cols.resize(total);
    g_rows.resize(total);

    MutMatRef<T> cols_mat(g_cols.as_mut_ref(), rows, cols);
    MutMatRef<T> rows_mat(g_rows.as_mut_ref(), rows, cols);
    for (usize c = 0; c < cols; ++c) {
        KEEL_TRY(del2_1d_impl<T>(src.col(c), hy, cols_mat.col(c)));
    }
    for (usize r = 0; r < rows; ++r) {
        KEEL_TRY(del2_strided_impl<T>(src.row(r), hx, rows_mat.row(r)));
    }
    T* out_ptr = out.data();
    for (usize k = 0; k < total; ++k) {
        out_ptr[k] = as<T>(0.5) * (g_cols[k] + g_rows[k]);
    }
    return Error::ok();
}

Error del2_strided(StridedVecRef<f64> src, MutStridedVecRef<f64> out) noexcept {
    return del2_strided_impl<f64>(src, 1.0, out);
}

Error del2_strided(StridedVecRef<f64> src, f64 h, MutStridedVecRef<f64> out) noexcept {
    return del2_strided_impl<f64>(src, h, out);
}

Error del2_1d(ArrayRef<f64> src, MutArrayRef<f64> out) noexcept {
    return del2_1d_impl<f64>(src, 1.0, out);
}

Error del2_1d(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept {
    return del2_1d_impl<f64>(src, h, out);
}

Error del2_1d_scaled(ArrayRef<f64> src, f64 h, MutArrayRef<f64> out) noexcept {
    return del2_1d_scaled_impl<f64>(src, h, out);
}

Error del2_2d(MatRef<f64> src, f64 h, MutMatRef<f64> out, Allocator* scratch_alloc) {
    return del2_2d_impl<f64>(src, h, h, out, scratch_alloc);
}

Error del2_2d(MatRef<f64> src, f64 hx, f64 hy, MutMatRef<f64> out, Allocator* scratch_alloc) {
    return del2_2d_impl<f64>(src, hx, hy, out, scratch_alloc);
}

Error del2_1d_scaled_f32(ArrayRef<f32> src, f32 h, MutArrayRef<f32> out) noexcept {
    return del2_1d_scaled_impl<f32>(src, h, out);
}

Error del2_2d_f32(MatRef<f32> src, f32 h, MutMatRef<f32> out, Allocator* scratch_alloc) {
    return del2_2d_impl<f32>(src, h, h, out, scratch_alloc);
}

Error del2_2d_f32(MatRef<f32> src, f32 hx, f32 hy, MutMatRef<f32> out, Allocator* scratch_alloc) {
    return del2_2d_impl<f32>(src, hx, hy, out, scratch_alloc);
}

} // namespace stem::quad
