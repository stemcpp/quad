#include "keel/core.h"
#include "keel/format.h"
#include "keel/math.h"
#include <stem/quad.h>
#include "keel/string.h"

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.3g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_integral_1d() {
    auto r0 = stem::quad::integral([](keel::f64) { return 1.0; }, -1.0, 1.0);
    check(r0.is_ok(), "integral const ok");
    check_near(r0.value(), 2.0, 1e-15, "integral const 17-digit weights");

    auto r1 = stem::quad::integral([](keel::f64 x) { return keel::sin(x); }, 0.0, keel::kPi);
    check(r1.is_ok(), "integral sin ok");
    check_near(r1.value(), 2.0, 1e-14, "integral sin(0..pi) == 2");

    auto r2 = stem::quad::integral([](keel::f64 x) { return x * x; }, 2.0, 0.0);
    check(r2.is_ok(), "integral reversed ok");
    check_near(r2.value(), -8.0 / 3.0, 1e-14, "integral x^2 reversed");

    auto rc = stem::quad::integral_c64(
        [](keel::f64 x) { return keel::c64(keel::cos(x), keel::sin(x)); }, 0.0, keel::kPi);
    check(rc.is_ok(), "integral_c64 ok");
    check_near(rc.value().real(), 0.0, 1e-14, "integral_c64 real");
    check_near(rc.value().imag(), 2.0, 1e-14, "integral_c64 imag");

    keel::i32 nan_evals = 0;
    auto rnan = stem::quad::integral(
        [&](keel::f64) {
            ++nan_evals;
            return keel::kNaN;
        },
        0.0, 1.0);
    check(rnan.error() == keel::ErrorCode::InvalidArgument && nan_evals == 1,
          "NaN integrand returns InvalidArgument immediately");

    auto rnc = stem::quad::integral([](keel::f64 x) { return keel::sin(100.0 * x); }, 0.0, 1.0,
                                    1e-14, 0);
    check(rnc.error() == keel::ErrorCode::NotConverged, "unconverged integral -> NotConverged");
    check(stem::quad::integral([](keel::f64 x) { return x; }, 0.0, 1.0, 1e-10, -1).error() ==
              keel::ErrorCode::InvalidArgument,
          "negative max_depth -> InvalidArgument");

    auto rgk = stem::quad::integral_gk15([](keel::f64 x) { return 3.0 * x * x; }, 0.0, 2.0);
    check(rgk.is_ok(), "integral_gk15 ok");
    check_near(rgk.value(), 8.0, 1e-14, "integral_gk15 exact cubic");

    check(!stem::quad::integral(nullptr, 0.0, 1.0).is_ok(), "null callback");
    check(!stem::quad::integral([](keel::f64 x) { return x; }, 0.0, keel::kInf).is_ok(),
          "inf bound");
    check(!stem::quad::integral([](keel::f64 x) { return x; }, 0.0, 1.0, -1e-6).is_ok(),
          "negative tol");
}

void test_integral_2d_and_3d() {
    auto r2 = stem::quad::integral2([](keel::f64 x, keel::f64 y) { return x * y * y; }, 0.0, 1.0,
                                    0.0, 2.0);
    check(r2.is_ok(), "integral2 ok");
    check_near(r2.value(), 4.0 / 3.0, 1e-14, "integral2 x*y^2");

    keel::i32 batch_calls = 0;
    auto batch_fn = [&](keel::ArrayRef<keel::f64> xs, keel::ArrayRef<keel::f64> ys,
                        keel::MutArrayRef<keel::c64> out) -> bool {
        ++batch_calls;
        for (keel::usize k = 0; k < xs.size(); ++k) {
            out[k] = keel::c64(xs[k] + ys[k], xs[k] * ys[k]);
        }
        return true;
    };
    auto scalar_fn = [](keel::f64 x, keel::f64 y) { return keel::c64(x + y, x * y); };
    auto r2b = stem::quad::integral2_batch_c64(batch_fn, scalar_fn, 0.0, 1.0, 0.0, 2.0);
    check(r2b.is_ok(), "integral2_batch_c64 ok");
    check(batch_calls > 0, "batch_fn called");
    check_near(r2b.value().real(), 3.0, 1e-13, "integral2_batch_c64 real");
    check_near(r2b.value().imag(), 1.0, 1e-13, "integral2_batch_c64 imag");

    auto fail_batch = [](keel::ArrayRef<keel::f64>, keel::ArrayRef<keel::f64>,
                         keel::MutArrayRef<keel::c64>) -> bool { return false; };
    auto r2fail = stem::quad::integral2_batch_c64(fail_batch, nullptr, 0.0, 1.0, 0.0, 2.0);
    check(!r2fail.is_ok(), "batch false + null scalar -> InvalidArgument");

    auto r3 = stem::quad::integral3(
        [](keel::f64 x, keel::f64 y, keel::f64 z) { return x * y * z; }, 0.0, 1.0, 0.0, 2.0, 0.0,
        3.0, 1e-10);
    check(r3.is_ok(), "integral3 ok");
    check_near(r3.value(), 4.5, 1e-11, "integral3 x*y*z");

    auto r3z = stem::quad::integral3(
        [](keel::f64 x, keel::f64 y, keel::f64 z) { return x + y + z; }, 0.0, 1.0, 2.0, 2.0, 0.0,
        3.0);
    check(r3z.is_ok() && r3z.value() == 0.0, "integral3 zero-width");
}

void test_trapz_and_cumtrapz() {
    const keel::f64 x[4] = {0.0, 1.0, 3.0, 6.0};
    const keel::f64 y[4] = {1.0, 2.0, 4.0, 7.0};
    auto t_nu = stem::quad::trapz(x, y);
    check(t_nu.is_ok(), "trapz nonuniform ok");
    check_near(t_nu.value(), 24.0, 1e-14, "trapz nonuniform");
    check_near(stem::quad::trapz(y), 10.0, 1e-14, "trapz unit");
    check_near(stem::quad::trapz(y, 0.5), 5.0, 1e-14, "trapz dx=0.5");
    check(!stem::quad::trapz(keel::ArrayRef<keel::f64>(x, 3), y).is_ok(), "trapz mismatched x");

    keel::f64 out[4] = {};
    check(stem::quad::cumtrapz(x, y, out).is_ok(), "cumtrapz ok");
    check_near(out[0], 0.0, 1e-14, "cumtrapz[0]");
    check_near(out[1], 1.5, 1e-14, "cumtrapz[1]");
    check_near(out[2], 7.5, 1e-14, "cumtrapz[2]");
    check_near(out[3], 24.0, 1e-14, "cumtrapz[3]");

    keel::f64 ip[4] = {1.0, 2.0, 4.0, 7.0};
    check(stem::quad::cumtrapz(x, ip, ip).is_ok(), "cumtrapz in-place ok");
    for (keel::usize i = 0; i < 4; ++i) {
        check_near(ip[i], out[i], 1e-14, "cumtrapz in-place");
    }

    const keel::c64 yc[3] = {keel::c64(1.0, 2.0), keel::c64(3.0, 4.0), keel::c64(5.0, 6.0)};
    const keel::c64 tc = stem::quad::trapz(yc);
    check_near(tc.real(), 6.0, 1e-14, "trapz c64 real");
    check_near(tc.imag(), 8.0, 1e-14, "trapz c64 imag");

    keel::c64 outc[3] = {keel::c64(1.0, 2.0), keel::c64(3.0, 4.0), keel::c64(5.0, 6.0)};
    check(stem::quad::cumtrapz(outc, outc).is_ok(), "cumtrapz c64 in-place ok");
    check_near(outc[2].real(), 6.0, 1e-14, "cumtrapz c64 in-place real");
    check_near(outc[2].imag(), 8.0, 1e-14, "cumtrapz c64 in-place imag");

    // Strided view test (step = 2)
    const keel::f64 interleaved[8] = {1.0, 99.0, 2.0, 99.0, 4.0, 99.0, 7.0, 99.0};
    check_near(stem::quad::trapz_strided(keel::StridedVecRef<keel::f64>(interleaved, 4, 2)), 10.0,
               1e-14, "trapz_strided step 2");
}

void test_gradient_and_del2() {
    const keel::f64 y[5] = {0.0, 0.25, 1.0, 2.25, 4.0};
    keel::f64 g[5] = {};
    check(stem::quad::gradient_1d(y, 0.5, g).is_ok(), "gradient_1d ok");
    check_near(g[0], 0.5, 1e-14, "gradient forward boundary");
    check_near(g[1], 1.0, 1e-14, "gradient interior 1");
    check_near(g[2], 2.0, 1e-14, "gradient interior 2");
    check_near(g[3], 3.0, 1e-14, "gradient interior 3");
    check_near(g[4], 3.5, 1e-14, "gradient backward boundary");

    keel::f64 gip[5] = {0.0, 0.25, 1.0, 2.25, 4.0};
    check(stem::quad::gradient_1d(gip, 0.5, gip).is_ok(), "gradient_1d in-place ok");
    for (keel::usize i = 0; i < 5; ++i) {
        check_near(gip[i], g[i], 1e-14, "gradient in-place");
    }

    keel::f64 d2[5] = {};
    check(stem::quad::del2_strided(keel::StridedVecRef<keel::f64>(y, 5, 1), 0.5,
                                   keel::MutStridedVecRef<keel::f64>(d2, 5, 1))
              .is_ok(),
          "del2_strided ok");
    keel::f64 d2ip[5] = {0.0, 0.25, 1.0, 2.25, 4.0};
    check(stem::quad::del2_1d(d2ip, 0.5, d2ip).is_ok(), "del2_1d in-place ok");
    for (keel::usize i = 0; i < 5; ++i) {
        check_near(d2[i], 1.0, 1e-13, "del2_strided quadratic");
        check_near(d2ip[i], d2[i], 1e-14, "del2_1d in-place");
    }

    // Non-uniform gradient_1d
    const keel::f64 gx[4] = {0.0, 1.0, 3.0, 6.0};
    const keel::f64 gy_nu[4] = {0.0, 1.0, 9.0, 36.0}; // y = x^2
    keel::f64 g_nu[4] = {};
    check(stem::quad::gradient_1d(gy_nu, gx, g_nu).is_ok(), "gradient_1d nonuniform ok");
    check_near(g_nu[0], 1.0, 1e-14, "gradient_1d nonuniform[0]");
    check_near(g_nu[1], 3.0, 1e-14, "gradient_1d nonuniform[1]");
    check_near(g_nu[2], 7.0, 1e-14, "gradient_1d nonuniform[2]");
    check_near(g_nu[3], 9.0, 1e-14, "gradient_1d nonuniform[3]");

    keel::f64 g_nu_ip[4] = {0.0, 1.0, 9.0, 36.0};
    check(stem::quad::gradient_1d(g_nu_ip, gx, g_nu_ip).is_ok(), "gradient_1d nonuniform in-place");
    for (keel::usize i = 0; i < 4; ++i) {
        check_near(g_nu_ip[i], g_nu[i], 1e-14, "gradient_1d nonuniform in-place match");
    }
    const keel::f64 g_one_x[1] = {2.5};
    const keel::f64 g_one_y[1] = {7.0};
    keel::f64 g_one_out[1] = {99.0};
    check(stem::quad::gradient_1d(g_one_y, g_one_x, g_one_out).is_ok(), "gradient_1d n==1 ok");
    check_near(g_one_out[0], 0.0, 1e-15, "gradient_1d n==1 zero");
    check(stem::quad::gradient_1d(keel::ArrayRef<keel::f64>(), keel::ArrayRef<keel::f64>(),
                                  keel::MutArrayRef<keel::f64>())
              .is_ok(),
          "gradient_1d empty ok");
    check(!stem::quad::gradient_1d(gy_nu, keel::ArrayRef<keel::f64>(gx, 3), g_nu).is_ok(),
          "gradient_1d nonuniform x mismatch");

    // del2_1d_scaled
    keel::f64 d2s[5] = {};
    check(stem::quad::del2_1d_scaled(y, 0.5, d2s).is_ok(), "del2_1d_scaled ok");
    for (keel::usize i = 0; i < 5; ++i) {
        check_near(d2s[i], 0.5, 1e-13, "del2_1d_scaled quadratic");
    }
    check(!stem::quad::del2_1d_scaled(y, 0.0, d2s).is_ok(), "del2_1d_scaled h==0 rejected");
    check(!stem::quad::del2_1d_scaled(y, -1.0, d2s).is_ok(), "del2_1d_scaled h<0 rejected");
}

void test_matrix_and_nd_calculus() {
    // 3x4 column-major matrix: f(r, c) = 2*r + 3*c
    const keel::usize rows = 3;
    const keel::usize cols = 4;
    keel::f64 mat_data[12] = {};
    for (keel::usize c = 0; c < cols; ++c) {
        for (keel::usize r = 0; r < rows; ++r) {
            mat_data[c * rows + r] =
                2.0 * keel::as<keel::f64>(r) + 3.0 * keel::as<keel::f64>(c);
        }
    }
    keel::MatRef<keel::f64> src(mat_data, rows, cols);
    keel::f64 gx_buf[12] = {};
    keel::f64 gy_buf[12] = {};
    keel::MutMatRef<keel::f64> gx_out(gx_buf, rows, cols);
    keel::MutMatRef<keel::f64> gy_out(gy_buf, rows, cols);

    check(stem::quad::gradient_2d_cols(src, 0.5, gx_out).is_ok(), "gradient_2d_cols ok");
    check(stem::quad::gradient_2d_rows(src, 0.25, gy_out).is_ok(), "gradient_2d_rows ok");
    for (keel::usize k = 0; k < 12; ++k) {
        check_near(gx_buf[k], 6.0, 1e-13, "gradient_2d_cols constant slope");
        check_near(gy_buf[k], 8.0, 1e-13, "gradient_2d_rows constant slope");
    }
    check(!stem::quad::gradient_2d_cols(src, 0.0, gx_out).is_ok(), "gradient_2d_cols hx==0");
    check(!stem::quad::gradient_2d_rows(src, -1.0, gy_out).is_ok(), "gradient_2d_rows hy<0");
    keel::f64 bad_shape[6] = {};
    check(!stem::quad::gradient_2d_cols(src, 1.0, keel::MutMatRef<keel::f64>(bad_shape, 2, 3))
               .is_ok(),
          "gradient_2d_cols shape mismatch");

    // gradient_along_axis on 2x3x4 tensor: f(i, j, k) = 1*i + 2*j + 5*k
    keel::f64 t3[24] = {};
    for (keel::usize k = 0; k < 4; ++k) {
        for (keel::usize j = 0; j < 3; ++j) {
            for (keel::usize i = 0; i < 2; ++i) {
                t3[(k * 3 + j) * 2 + i] = keel::as<keel::f64>(i) + 2.0 * keel::as<keel::f64>(j) +
                                          5.0 * keel::as<keel::f64>(k);
            }
        }
    }
    keel::f64 g_ax[24] = {};
    check(stem::quad::gradient_along_axis(t3, 1, 2, 12, 1.0, g_ax).is_ok(),
          "gradient_along_axis dim0");
    for (keel::usize idx = 0; idx < 24; ++idx) {
        check_near(g_ax[idx], 1.0, 1e-13, "gradient_along_axis dim0 val");
    }
    check(stem::quad::gradient_along_axis(t3, 2, 3, 4, 0.5, g_ax).is_ok(),
          "gradient_along_axis dim1");
    for (keel::usize idx = 0; idx < 24; ++idx) {
        check_near(g_ax[idx], 4.0, 1e-13, "gradient_along_axis dim1 val");
    }
    check(stem::quad::gradient_along_axis(t3, 6, 4, 1, 2.0, g_ax).is_ok(),
          "gradient_along_axis dim2");
    for (keel::usize idx = 0; idx < 24; ++idx) {
        check_near(g_ax[idx], 2.5, 1e-13, "gradient_along_axis dim2 val");
    }
    check(stem::quad::gradient_along_axis(t3, 1, 1, 24, 1.0, g_ax).is_ok(),
          "gradient_along_axis len==1");
    for (keel::usize idx = 0; idx < 24; ++idx) {
        check_near(g_ax[idx], 0.0, 1e-15, "gradient_along_axis len==1 zero");
    }
    check(stem::quad::gradient_along_axis(keel::ArrayRef<keel::f64>(), 1, 0, 2, 1.0,
                                          keel::MutArrayRef<keel::f64>())
              .is_ok(),
          "gradient_along_axis empty");
    check(!stem::quad::gradient_along_axis(t3, 2, 3, 4, 0.0, g_ax).is_ok(),
          "gradient_along_axis h==0");

    // del2_2d on 4x5 grid: f(r, c) = (r*h)^2 + (c*h)^2 -> del2 == 1.0 everywhere
    const keel::f64 h = 0.5;
    keel::f64 qmat[20] = {};
    for (keel::usize c = 0; c < 5; ++c) {
        for (keel::usize r = 0; r < 4; ++r) {
            const keel::f64 yr = keel::as<keel::f64>(r) * h;
            const keel::f64 xc = keel::as<keel::f64>(c) * h;
            qmat[c * 4 + r] = yr * yr + xc * xc;
        }
    }
    keel::f64 lmat[20] = {};
    check(stem::quad::del2_2d(keel::MatRef<keel::f64>(qmat, 4, 5), h,
                              keel::MutMatRef<keel::f64>(lmat, 4, 5))
              .is_ok(),
          "del2_2d ok");
    for (keel::usize idx = 0; idx < 20; ++idx) {
        check_near(lmat[idx], 1.0, 1e-13, "del2_2d quadratic");
    }
    check(stem::quad::del2_2d(keel::MatRef<keel::f64>(), h, keel::MutMatRef<keel::f64>()).is_ok(),
          "del2_2d empty ok");
    check(!stem::quad::del2_2d(keel::MatRef<keel::f64>(qmat, 4, 5), -0.5,
                               keel::MutMatRef<keel::f64>(lmat, 4, 5))
               .is_ok(),
          "del2_2d negative h rejected");

    // trapz_cols / trapz_rows (f64 & c64)
    // 3x2 col-major: col0 = [1, 2, 4], col1 = [2, 4, 6]
    const keel::f64 ty_mat[6] = {1.0, 2.0, 4.0, 2.0, 4.0, 6.0};
    const keel::f64 tx_rows[3] = {0.0, 1.0, 3.0};
    const keel::f64 tx_cols[2] = {0.0, 2.0};
    keel::MatRef<keel::f64> ym(ty_mat, 3, 2);
    keel::f64 tc_out[2] = {};
    check(stem::quad::trapz_cols(ym, keel::ArrayRef<keel::f64>(), tc_out).is_ok(),
          "trapz_cols unit ok");
    check_near(tc_out[0], 4.5, 1e-14, "trapz_cols unit[0]");
    check_near(tc_out[1], 8.0, 1e-14, "trapz_cols unit[1]");
    check(stem::quad::trapz_cols(ym, tx_rows, tc_out).is_ok(), "trapz_cols x ok");
    check_near(tc_out[0], 7.5, 1e-14, "trapz_cols x[0]");
    check_near(tc_out[1], 13.0, 1e-14, "trapz_cols x[1]");

    keel::f64 tr_out[3] = {};
    check(stem::quad::trapz_rows(ym, keel::ArrayRef<keel::f64>(), tr_out).is_ok(),
          "trapz_rows unit ok");
    check_near(tr_out[0], 1.5, 1e-14, "trapz_rows unit[0]");
    check_near(tr_out[1], 3.0, 1e-14, "trapz_rows unit[1]");
    check_near(tr_out[2], 5.0, 1e-14, "trapz_rows unit[2]");
    check(stem::quad::trapz_rows(ym, tx_cols, tr_out).is_ok(), "trapz_rows x ok");
    check_near(tr_out[0], 3.0, 1e-14, "trapz_rows x[0]");
    check_near(tr_out[1], 6.0, 1e-14, "trapz_rows x[1]");
    check_near(tr_out[2], 10.0, 1e-14, "trapz_rows x[2]");

    const keel::c64 cy_mat[6] = {keel::c64(1.0, 1.0), keel::c64(2.0, -1.0), keel::c64(4.0, 3.0),
                                 keel::c64(2.0, 0.0), keel::c64(4.0, 2.0),  keel::c64(6.0, 4.0)};
    keel::MatRef<keel::c64> cym(cy_mat, 3, 2);
    keel::c64 ctc_out[2] = {};
    check(stem::quad::trapz_cols(cym, tx_rows, ctc_out).is_ok(), "trapz_cols c64 ok");
    check_near(ctc_out[0].real(), 7.5, 1e-14, "trapz_cols c64[0] real");
    check_near(ctc_out[0].imag(), 2.0, 1e-14, "trapz_cols c64[0] imag");
    keel::c64 ctr_out[3] = {};
    check(stem::quad::trapz_rows(cym, tx_cols, ctr_out).is_ok(), "trapz_rows c64 ok");
    check_near(ctr_out[0].real(), 3.0, 1e-14, "trapz_rows c64[0] real");
    check_near(ctr_out[0].imag(), 1.0, 1e-14, "trapz_rows c64[0] imag");

    // cumtrapz_cols / cumtrapz_rows (3 modes + c64 + error checks)
    keel::f64 ct_mat[6] = {};
    keel::MutMatRef<keel::f64> ctm(ct_mat, 3, 2);
    check(stem::quad::cumtrapz_cols(ym, keel::ArrayRef<keel::f64>(), keel::MatRef<keel::f64>(), ctm)
              .is_ok(),
          "cumtrapz_cols unit ok");
    check_near(ctm(0, 0), 0.0, 1e-14, "cumtrapz_cols unit (0,0)");
    check_near(ctm(1, 0), 1.5, 1e-14, "cumtrapz_cols unit (1,0)");
    check_near(ctm(2, 0), 4.5, 1e-14, "cumtrapz_cols unit (2,0)");
    check_near(ctm(2, 1), 8.0, 1e-14, "cumtrapz_cols unit (2,1)");

    check(stem::quad::cumtrapz_cols(ym, tx_rows, keel::MatRef<keel::f64>(), ctm).is_ok(),
          "cumtrapz_cols x_vec ok");
    check_near(ctm(2, 0), 7.5, 1e-14, "cumtrapz_cols x_vec (2,0)");
    check_near(ctm(2, 1), 13.0, 1e-14, "cumtrapz_cols x_vec (2,1)");

    const keel::f64 x_mat_data[6] = {0.0, 1.0, 3.0, 0.0, 2.0, 6.0};
    keel::MatRef<keel::f64> xm(x_mat_data, 3, 2);
    check(stem::quad::cumtrapz_cols(ym, keel::ArrayRef<keel::f64>(), xm, ctm).is_ok(),
          "cumtrapz_cols x_mat ok");
    check_near(ctm(2, 0), 7.5, 1e-14, "cumtrapz_cols x_mat (2,0)");
    check_near(ctm(2, 1), 26.0, 1e-14, "cumtrapz_cols x_mat (2,1)");

    check(stem::quad::cumtrapz_rows(ym, tx_cols, keel::MatRef<keel::f64>(), ctm).is_ok(),
          "cumtrapz_rows x_vec ok");
    check_near(ctm(0, 0), 0.0, 1e-14, "cumtrapz_rows x_vec (0,0)");
    check_near(ctm(0, 1), 3.0, 1e-14, "cumtrapz_rows x_vec (0,1)");
    check_near(ctm(2, 1), 10.0, 1e-14, "cumtrapz_rows x_vec (2,1)");

    check(stem::quad::cumtrapz_rows(ym, keel::ArrayRef<keel::f64>(), xm, ctm).is_ok(),
          "cumtrapz_rows x_mat ok");
    check_near(ctm(1, 1), 3.0, 1e-14, "cumtrapz_rows x_mat (1,1)");
    check_near(ctm(2, 1), 15.0, 1e-14, "cumtrapz_rows x_mat (2,1)");

    keel::c64 cct_mat[6] = {};
    keel::MutMatRef<keel::c64> cctm(cct_mat, 3, 2);
    check(stem::quad::cumtrapz_cols(cym, tx_rows, keel::MatRef<keel::f64>(), cctm).is_ok(),
          "cumtrapz_cols c64 ok");
    check_near(cctm(2, 0).real(), 7.5, 1e-14, "cumtrapz_cols c64 (2,0) real");
    check_near(cctm(2, 0).imag(), 2.0, 1e-14, "cumtrapz_cols c64 (2,0) imag");
    check(stem::quad::cumtrapz_rows(cym, tx_cols, keel::MatRef<keel::f64>(), cctm).is_ok(),
          "cumtrapz_rows c64 ok");
    check_near(cctm(0, 1).real(), 3.0, 1e-14, "cumtrapz_rows c64 (0,1) real");
    check_near(cctm(0, 1).imag(), 1.0, 1e-14, "cumtrapz_rows c64 (0,1) imag");

    check(!stem::quad::cumtrapz_cols(ym, tx_rows, xm, ctm).is_ok(),
          "cumtrapz_cols both x_vec and x_mat rejected");
    check(!stem::quad::cumtrapz_rows(ym, tx_cols, xm, ctm).is_ok(),
          "cumtrapz_rows both x_vec and x_mat rejected");

    // integral_err_c64 & integral2_batch_err_c64
    auto i1_err = stem::quad::integral_err_c64(
        [](keel::f64 x) { return keel::c64(x * x * x, keel::sin(x)); }, 0.0, 2.0, 1e-12, 1e-10);
    check(i1_err.is_ok(), "integral_err_c64 ok");
    check_near(i1_err->value.real(), 4.0, 1e-12, "integral_err_c64 real");
    check_near(i1_err->value.imag(), 1.0 - keel::cos(2.0), 1e-11, "integral_err_c64 imag");
    check(i1_err->err_bound >= 0.0 && i1_err->err_bound <= 1e-10, "integral_err_c64 bound");
    check(i1_err->func_evals >= 15 && (i1_err->func_evals % 15) == 0,
          "integral_err_c64 func_evals");

    // Verify func_evals matches actual callback count
    keel::usize counted_evals = 0;
    auto i1_cnt = stem::quad::integral_err_c64(
        [&](keel::f64 x) {
            ++counted_evals;
            return keel::c64(keel::exp(-20.0 * x), keel::sin(10.0 * x));
        },
        0.0, 2.0, 1e-11, 0.0);
    check(i1_cnt.is_ok(), "integral_err_c64 counted ok");
    check(i1_cnt->func_evals == counted_evals, "integral_err_c64 func_evals exact");

    auto i2_err = stem::quad::integral2_batch_err_c64(
        nullptr, [](keel::f64 x, keel::f64 y) { return keel::c64(x * y, x + y); }, 0.0, 2.0, 0.0,
        3.0, 1e-12, 1e-10);
    check(i2_err.is_ok(), "integral2_batch_err_c64 ok");
    check_near(i2_err->value.real(), 9.0, 1e-12, "integral2_batch_err_c64 real");
    check_near(i2_err->value.imag(), 15.0, 1e-12, "integral2_batch_err_c64 imag");
    check(i2_err->err_bound >= 0.0 && i2_err->err_bound <= 1e-10, "integral2_batch_err_c64 bound");
    check(i2_err->func_evals >= 225 && (i2_err->func_evals % 225) == 0,
          "integral2_batch_err_c64 func_evals");

    // integral_waypoints_c64: real waypoint splitting at discontinuity / cusp
    const keel::c64 real_wps[1] = {keel::c64(0.5, 0.0)};
    auto wp_res = stem::quad::integral_waypoints_c64(
        [](keel::f64 x) { return keel::c64(x < 0.5 ? 1.0 : 3.0, x); }, 0.0, 1.0, real_wps, 1e-12);
    check(wp_res.is_ok(), "integral_waypoints_c64 real discontinuity ok");
    check_near(wp_res->value.real(), 2.0, 1e-12, "integral_waypoints_c64 real");
    check_near(wp_res->value.imag(), 0.5, 1e-12, "integral_waypoints_c64 imag");
    check(wp_res->func_evals == 30, "integral_waypoints_c64 two segments = 30 evals");

    const keel::c64 bad_wps[1] = {keel::c64(0.5, 1.0)};
    check(stem::quad::integral_waypoints_c64([](keel::f64 x) { return keel::c64(x, 0.0); }, 0.0,
                                             1.0, bad_wps)
              .error() == keel::ErrorCode::InvalidArgument,
          "integral_waypoints_c64 rejects complex waypoint");

    // integral_contour_c64: Cauchy residue 1/z around square 1 -> i -> -1 -> -i -> 1 == 2*pi*i
    const keel::c64 sq_wps[3] = {keel::c64(0.0, 1.0), keel::c64(-1.0, 0.0), keel::c64(0.0, -1.0)};
    auto cnt_res = stem::quad::integral_contour_c64(
        [](keel::c64 z) { return keel::c64(1.0, 0.0) / z; }, keel::c64(1.0, 0.0),
        keel::c64(1.0, 0.0), sq_wps, 1e-12, 0.0, 20);
    check(cnt_res.is_ok(), "integral_contour_c64 1/z residue ok");
    check_near(cnt_res->value.real(), 0.0, 1e-11, "integral_contour_c64 1/z real == 0");
    check_near(cnt_res->value.imag(), 2.0 * keel::kPi, 1e-11,
               "integral_contour_c64 1/z imag == 2*pi");
    check(cnt_res->func_evals >= 60, "integral_contour_c64 evals >= 60");

    // integral_array_c64: vector-valued [1, x, sin(50*x) + i*exp(-15*x)] over [0, pi]
    keel::c64 arr_out[3] = {};
    keel::f64 arr_err = -1.0;
    keel::usize arr_evals = 0;
    keel::usize counted_arr_evals = 0;
    auto arr_fn = [&](keel::f64 x, keel::MutArrayRef<keel::c64> out) -> bool {
        ++counted_arr_evals;
        out[0] = keel::c64(1.0, 0.0);
        out[1] = keel::c64(x, 0.0);
        out[2] = keel::c64(keel::sin(50.0 * x), keel::exp(-15.0 * x));
        return true;
    };
    check(stem::quad::integral_array_c64(arr_fn, 3, 0.0, keel::kPi, 1e-11, 0.0, 20, arr_out,
                                         &arr_err, &arr_evals)
              .is_ok(),
          "integral_array_c64 ok");
    check_near(arr_out[0].real(), keel::kPi, 1e-11, "integral_array_c64[0] real");
    check_near(arr_out[1].real(), 0.5 * keel::kPi * keel::kPi, 1e-11, "integral_array_c64[1] real");
    check_near(arr_out[2].real(), 0.0, 1e-11, "integral_array_c64[2] real");
    check_near(arr_out[2].imag(), (1.0 - keel::exp(-15.0 * keel::kPi)) / 15.0, 1e-11,
               "integral_array_c64[2] imag");
    check(arr_err >= 0.0 && arr_err <= 1e-10, "integral_array_c64 err_bound");
    check(arr_evals > 15 && arr_evals == counted_arr_evals && (arr_evals % 15) == 0,
          "integral_array_c64 func_evals");

    // Reversed bounds in integral_array_c64
    keel::c64 arr_rev[2] = {};
    check(stem::quad::integral_array_c64(
              [](keel::f64 x, keel::MutArrayRef<keel::c64> out) -> bool {
                  out[0] = keel::c64(x * x, 2.0 * x);
                  out[1] = keel::c64(1.0, -1.0);
                  return true;
              },
              2, 2.0, 0.0, 1e-12, 0.0, 20, arr_rev)
              .is_ok(),
          "integral_array_c64 reversed ok");
    check_near(arr_rev[0].real(), -8.0 / 3.0, 1e-12, "integral_array_c64 rev[0] real");
    check_near(arr_rev[0].imag(), -4.0, 1e-12, "integral_array_c64 rev[0] imag");
    check_near(arr_rev[1].real(), -2.0, 1e-12, "integral_array_c64 rev[1] real");
    check_near(arr_rev[1].imag(), 2.0, 1e-12, "integral_array_c64 rev[1] imag");

    // Callback returning false -> InvalidArgument
    check(stem::quad::integral_array_c64(
              [](keel::f64, keel::MutArrayRef<keel::c64>) -> bool { return false; }, 2, 0.0, 1.0,
              1e-10, 0.0, 20, arr_rev) == keel::ErrorCode::InvalidArgument,
          "integral_array_c64 false callback -> InvalidArgument");

    // N-D trapz_along_axis & cumtrapz_along_axis on 2x3x2 tensor
    const keel::f64 nd_x[3] = {0.0, 1.0, 3.0};
    keel::f64 nd_y[12] = {};
    for (keel::usize k = 0; k < 2; ++k) {
        for (keel::usize j = 0; j < 3; ++j) {
            for (keel::usize i = 0; i < 2; ++i) {
                nd_y[(k * 3 + j) * 2 + i] =
                    keel::as<keel::f64>(i + 1) + nd_x[j] + 10.0 * keel::as<keel::f64>(k);
            }
        }
    }
    keel::f64 nd_trapz_out[4] = {};
    check(stem::quad::trapz_along_axis({nd_y, 12}, {nd_x, 3}, 2, 3, 2, {nd_trapz_out, 4}).is_ok(),
          "trapz_along_axis dim2 ok");
    // Fiber (i=0, k=0): y=[1, 2, 4] on x=[0, 1, 3] => 0.5*(1+2)*1 + 0.5*(2+4)*2 = 7.5
    check_near(nd_trapz_out[0], 7.5, 1e-13, "trapz_along_axis (0,0)");
    // Fiber (i=1, k=1): y=[12, 13, 15] on x=[0, 1, 3] => 12.5 + 28 = 40.5
    check_near(nd_trapz_out[3], 40.5, 1e-13, "trapz_along_axis (1,1)");

    keel::f64 nd_cum_out[12] = {};
    check(stem::quad::cumtrapz_along_axis({nd_y, 12}, {nd_x, 3}, {}, 2, 3, 2, {nd_cum_out, 12})
              .is_ok(),
          "cumtrapz_along_axis ok");
    check_near(nd_cum_out[0], 0.0, 1e-14, "cumtrapz_along_axis start");
    check_near(nd_cum_out[4], 7.5, 1e-13, "cumtrapz_along_axis end (i=0,k=0)");
    check_near(nd_cum_out[11], 40.5, 1e-13, "cumtrapz_along_axis end (i=1,k=1)");

    // gradient_along_axis_coords on 2x3x2
    keel::f64 nd_grad_out[12] = {};
    check(stem::quad::gradient_along_axis_coords({nd_y, 12}, {nd_x, 3}, 2, 3, 2, {nd_grad_out, 12})
              .is_ok(),
          "gradient_along_axis_coords ok");
    for (keel::usize idx = 0; idx < 12; ++idx) {
        check_near(nd_grad_out[idx], 1.0, 1e-13, "gradient_along_axis_coords slope==1");
    }

    // Anisotropic del2_2d(src, hx, hy) on f(r, c) = (r*hy)^2 + (c*hx)^2 -> 1.0
    const keel::f64 hx = 0.25;
    const keel::f64 hy = 0.5;
    keel::f64 amat[20] = {};
    for (keel::usize c = 0; c < 5; ++c) {
        for (keel::usize r = 0; r < 4; ++r) {
            const keel::f64 yr = keel::as<keel::f64>(r) * hy;
            const keel::f64 xc = keel::as<keel::f64>(c) * hx;
            amat[c * 4 + r] = yr * yr + xc * xc;
        }
    }
    keel::f64 almat[20] = {};
    check(stem::quad::del2_2d(keel::MatRef<keel::f64>(amat, 4, 5), hx, hy,
                              keel::MutMatRef<keel::f64>(almat, 4, 5))
              .is_ok(),
          "del2_2d anisotropic ok");
    for (keel::usize idx = 0; idx < 20; ++idx) {
        check_near(almat[idx], 1.0, 1e-12, "del2_2d anisotropic quadratic");
    }
}

void dump_f64_array(const char* name, keel::ArrayRef<keel::f64> v) {
    keel::print("%s:", name);
    for (keel::usize i = 0; i < v.size(); ++i) {
        keel::print(" %.17g", v[i]);
    }
    keel::println("");
}

void dump_reference() {
    auto i1 = stem::quad::integral([](keel::f64 x) { return keel::exp(-x * x) * keel::cos(3.0 * x); },
                                   -1.5, 2.5, 1e-13);
    auto i2 = stem::quad::integral(
        [](keel::f64 x) { return 1.0 / (1.0 + 100.0 * (x - 0.3) * (x - 0.3)); }, 0.0, 1.0, 1e-12);
    auto i3 = stem::quad::integral([](keel::f64 x) { return keel::sqrt(x) * keel::log(x + 1.0); },
                                   0.0, 2.0, 1e-11);
    auto ic = stem::quad::integral_c64(
        [](keel::f64 x) {
            return keel::c64(keel::exp(-x) * keel::cos(5.0 * x),
                             keel::exp(-x) * keel::sin(5.0 * x));
        },
        0.0, 3.0, 1e-13);
    keel::println("int1_smooth: %.17g", i1.value());
    keel::println("int1_peaked: %.17g", i2.value());
    keel::println("int1_sqrtlog: %.17g", i3.value());
    keel::println("int1_c64: %.17g %.17g", ic.value().real(), ic.value().imag());

    auto i2d = stem::quad::integral2(
        [](keel::f64 x, keel::f64 y) { return keel::sin(x * y) * keel::exp(-0.5 * (x + y)); }, 0.0,
        2.0, -1.0, 1.5, 1e-12);
    auto i2dc = stem::quad::integral2_c64(
        [](keel::f64 x, keel::f64 y) { return keel::c64(keel::cos(x + y), keel::sin(x * y)); },
        0.0, 1.5, 0.0, 2.0, 1e-12);
    keel::println("int2_real: %.17g", i2d.value());
    keel::println("int2_c64: %.17g %.17g", i2dc.value().real(), i2dc.value().imag());

    auto i3d = stem::quad::integral3(
        [](keel::f64 x, keel::f64 y, keel::f64 z) {
            return keel::exp(-(x + 0.5 * y + 0.25 * z)) * keel::cos(x * y * z);
        },
        0.0, 1.0, 0.0, 1.5, 0.0, 2.0, 1e-10);
    auto i3dc = stem::quad::integral3_c64(
        [](keel::f64 x, keel::f64 y, keel::f64 z) { return keel::c64(x * y + z, y * z - x); }, 0.0,
        1.0, -1.0, 1.0, 0.5, 2.5, 1e-10);
    keel::println("int3_real: %.17g", i3d.value());
    keel::println("int3_c64: %.17g %.17g", i3dc.value().real(), i3dc.value().imag());

    const keel::f64 tx[6] = {0.0, 0.3, 0.9, 1.4, 2.2, 3.0};
    const keel::f64 ty[6] = {1.0, 1.4, 2.1, 0.7, -0.5, 1.8};
    keel::println("trapz_nonunif: %.17g", stem::quad::trapz(tx, ty).value());
    keel::println("trapz_unif: %.17g", stem::quad::trapz(ty));
    keel::f64 ct[6] = {};
    keel::discard(stem::quad::cumtrapz(tx, ty, ct));
    dump_f64_array("cumtrapz_nonunif", ct);

    const keel::f64 gy[7] = {0.0, 0.125, 1.0, 3.375, 8.0, 15.625, 27.0};
    keel::f64 grad_out[7] = {};
    keel::discard(stem::quad::gradient_1d(gy, 0.5, grad_out));
    dump_f64_array("gradient_1d", grad_out);

    keel::f64 del2_out[7] = {};
    keel::discard(stem::quad::del2_1d(gy, 0.5, del2_out));
    dump_f64_array("del2_1d", del2_out);
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_integral_1d();
    test_integral_2d_and_3d();
    test_trapz_and_cumtrapz();
    test_gradient_and_del2();
    test_matrix_and_nd_calculus();
    if (g_failures == 0) {
        keel::println("ALL stem::quad TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
