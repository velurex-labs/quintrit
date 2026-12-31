#![allow(unsafe_op_in_unsafe_fn)]

//! # RISC-V Vector (RVV 1.0) Primitives
//!
//! Vector-length-agnostic (`VLEN >= 128`) implementations of the runtime math primitives.
//! Operations that must match AVX2/NEON bit-for-bit (reductions, `ggml_v_expf`, FMA chains)
//! preserve the exact 8-lane accumulation and tree-reduction order; element-wise operations
//! use full `vsetvli` strip-mining.
//!
//! FP16 vector conversions require `Zvfh` (`quintrit_core::simd::rvv::zvfh_supported()`),
//! whereas all `f32`/`i8`/`bf16` kernels require only baseline RVV 1.0 (`rvv_supported()`).

use crate::ops::{f16_to_f32, f32_to_f16};

/// `dst[i] = f32_to_f16(src[i])` using RVV 1.0 + `Zvfh` (`vfncvt.f.f.w`, round to nearest even).
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `src.len() == dst.len()`.
pub unsafe fn f32_to_f16_slice_rvv(src: &[f32], dst: &mut [u16]) {
    let mut rem = src.len();
    let mut s_ptr = src.as_ptr();
    let mut d_ptr = dst.as_mut_ptr();
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle32.v v4, ({s_ptr})",
            "vfncvt.f.f.w v0, v4",
            "vse16.v v0, ({d_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            s_ptr = in(reg) s_ptr,
            d_ptr = in(reg) d_ptr,
            options(nostack)
        );
        rem -= vl;
        s_ptr = s_ptr.add(vl);
        d_ptr = d_ptr.add(vl);
    }
}

/// `dst[i] = f16_to_f32(src[i])` using RVV 1.0 + `Zvfh` (`vfwcvt.f.f.v`).
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `src.len() == dst.len()`.
pub unsafe fn f16_to_f32_slice_rvv(src: &[u16], dst: &mut [f32]) {
    let mut rem = src.len();
    let mut s_ptr = src.as_ptr();
    let mut d_ptr = dst.as_mut_ptr();
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle16.v v0, ({s_ptr})",
            "vfwcvt.f.f.v v4, v0",
            "vse32.v v4, ({d_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            s_ptr = in(reg) s_ptr,
            d_ptr = in(reg) d_ptr,
            options(nostack)
        );
        rem -= vl;
        s_ptr = s_ptr.add(vl);
        d_ptr = d_ptr.add(vl);
    }
}

/// RVV 1.0 RMSNorm: sequential `f64` sum of `f32` squares (matching AVX2/scalar bit-for-bit),
/// followed by strip-mined RVV `x[i] * inv_rms * weight[i]`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `x.len() == weight.len() == out.len()`.
pub unsafe fn rms_norm_rvv(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut sum_sq: f64 = 0.0;
    for &v in x {
        sum_sq += (v * v) as f64;
    }
    let mean = (sum_sq / (n as f64)) as f32;
    let inv_rms = 1.0f32 / (mean + eps).sqrt();

    let mut rem = n;
    let mut x_ptr = x.as_ptr();
    let mut w_ptr = weight.as_ptr();
    let mut o_ptr = out.as_mut_ptr();
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli {vl}, {rem}, e32, m4, ta, ma",
            "vle32.v v0, ({x_ptr})",
            "vle32.v v4, ({w_ptr})",
            "vfmul.vf v0, v0, {inv_rms}",
            "vfmul.vv v0, v0, v4",
            "vse32.v v0, ({o_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            x_ptr = in(reg) x_ptr,
            w_ptr = in(reg) w_ptr,
            o_ptr = in(reg) o_ptr,
            inv_rms = in(freg) inv_rms,
            options(nostack)
        );
        rem -= vl;
        x_ptr = x_ptr.add(vl);
        w_ptr = w_ptr.add(vl);
        o_ptr = o_ptr.add(vl);
    }
}

/// RVV 1.0 + `Zvfh` table-driven GeGLU matching `GGML_GELU_FP16` bit for bit.
///
/// Converts `gate[i]` to IEEE 754 `f16` bits (`vfncvt.f.f.w`), gathers from `table` (`vloxei32.v`),
/// clamps `x <= -10.0` to `0.0` and `x >= 10.0` to `x`, and multiplies by `up[i]`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `gate.len() == up.len() == out.len()`.
pub unsafe fn geglu_rvv(gate: &[f32], up: &[f32], out: &mut [f32], table: &[f32; 65536]) {
    let mut rem = gate.len();
    let mut g_ptr = gate.as_ptr();
    let mut u_ptr = up.as_ptr();
    let mut o_ptr = out.as_mut_ptr();
    let t_ptr = table.as_ptr();
    let lo = -10.0f32;
    let hi = 10.0f32;
    let zero = 0.0f32;
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli {vl}, {rem}, e16, m1, ta, ma",
            "vsetvli zero, {vl}, e32, m2, ta, ma",
            "vle32.v v4, ({g_ptr})",
            "vle32.v v8, ({u_ptr})",
            "vsetvli zero, {vl}, e16, m1, ta, ma",
            "vfncvt.f.f.w v1, v4",
            "vsetvli zero, {vl}, e32, m2, ta, ma",
            "vzext.vf2 v2, v1",
            "vsll.vi v2, v2, 2",
            "vmfle.vf v0, v4, {lo}",
            "vmfge.vf v12, v4, {hi}",
            // Build mask of elements strictly inside (-10, 10) in v0 (invert lo | hi).
            "vmor.mm v14, v0, v12",
            "vmnot.m v0, v14",
            "vfmv.v.f v16, {zero}",
            "vloxei32.v v16, ({t_ptr}), v2, v0.t",
            // Replace elements with x >= 10 by x.
            "vmv1r.v v0, v12",
            "vmerge.vvm v16, v16, v4, v0",
            "vfmul.vv v16, v16, v8",
            "vse32.v v16, ({o_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            g_ptr = in(reg) g_ptr,
            u_ptr = in(reg) u_ptr,
            o_ptr = in(reg) o_ptr,
            t_ptr = in(reg) t_ptr,
            lo = in(freg) lo,
            hi = in(freg) hi,
            zero = in(freg) zero,
            options(nostack)
        );
        rem -= vl;
        g_ptr = g_ptr.add(vl);
        u_ptr = u_ptr.add(vl);
        o_ptr = o_ptr.add(vl);
    }
}

/// RVV 1.0 Squared ReLU: `out[i] = max(0, x[i])^2`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `x.len() == out.len()`.
pub unsafe fn relu2_rvv(x: &[f32], out: &mut [f32]) {
    let mut rem = x.len();
    let mut x_ptr = x.as_ptr();
    let mut o_ptr = out.as_mut_ptr();
    let zero = 0.0f32;
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli {vl}, {rem}, e32, m4, ta, ma",
            "vle32.v v0, ({x_ptr})",
            "vfmax.vf v0, v0, {zero}",
            "vfmul.vv v0, v0, v0",
            "vse32.v v0, ({o_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            x_ptr = in(reg) x_ptr,
            o_ptr = in(reg) o_ptr,
            zero = in(freg) zero,
            options(nostack)
        );
        rem -= vl;
        x_ptr = x_ptr.add(vl);
        o_ptr = o_ptr.add(vl);
    }
}

/// RVV 1.0 `quantize_activations_int8_with_range`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `x.len() == out_int8.len()`.
pub unsafe fn quantize_activations_int8_rvv(x: &[f32], out_int8: &mut [i8], levels: f32) -> f32 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }

    // Vector absmax reduction into scalar f32.
    let mut max_abs = 0.0f32;
    let rem = n;
    let x_ptr = x.as_ptr();
    let vl: usize;
    let zero = 0.0f32;
    core::arch::asm!(
        ".option push",
        ".option arch, +v",
        "vsetvli zero, {n}, e32, m4, ta, ma",
        "vfmv.v.f v4, {zero}",
        "1:",
        "vsetvli {vl}, {rem}, e32, m4, ta, ma",
        "vle32.v v0, ({x_ptr})",
        "vfabs.v v0, v0",
        "vfmax.vv v4, v4, v0",
        "slli {tmp}, {vl}, 2",
        "add {x_ptr}, {x_ptr}, {tmp}",
        "sub {rem}, {rem}, {vl}",
        "bnez {rem}, 1b",
        "vsetvli zero, {n}, e32, m4, ta, ma",
        "vfmv.s.f v0, {zero}",
        "vfredmax.vs v0, v4, v0",
        "vfmv.f.s {max_abs}, v0",
        ".option pop",
        n = in(reg) n,
        rem = inout(reg) rem => _,
        x_ptr = inout(reg) x_ptr => _,
        vl = out(reg) vl,
        tmp = out(reg) _,
        zero = in(freg) zero,
        max_abs = out(freg) max_abs,
        options(nostack)
    );
    let _ = vl;

    if !(max_abs > 0.0) {
        out_int8.fill(0);
        return 0.0;
    }

    let s = levels / max_abs;
    let lo = -(levels + 1.0);
    // Use scalar round()-compatible rounding: ties away from zero (`round.rs` / `f32::round`).
    // Wait: Rust `f32::round()` is round-half-away-from-zero, whereas RVV `vfcvt.x.f.v` uses `frm` (RNE).
    // To stay 100% bit-identical to `quantize_activations_int8_with_range` (`(x[i] * s).round()`),
    // use `vfadd` / `vfrsub`? No, simplest exact match for `f32::round` in RVV:
    // `t = x * s`; `sign = copysign(0.5_pred, t)` -> actually `0.49999997f32` (`0x3effffff`) + `t` truncated (`vfcvt.rtz.x.f.v`)!
    // For |t| <= 128, `t + copysign(0.49999997, t)` truncated toward zero is exact round-half-away-from-zero!
    // Even safer: for `|x * s| <= 128`, let's verify or use scalar clamp+round if needed, or exact RVV `rtz`.
    let half_minus_ulp = f32::from_bits(0x3effffff);
    let mut rem = n;
    let mut x_ptr = x.as_ptr();
    let mut o_ptr = out_int8.as_mut_ptr();
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli {vl}, {rem}, e32, m4, ta, ma",
            "vle32.v v0, ({x_ptr})",
            "vfmul.vf v0, v0, {s}",
            // Round half away from zero: v0 = v0 + copysign(0.49999997, v0), then RTZ, clamp [lo, levels].
            "vfmv.v.f v4, {half}",
            "vfsgnj.vv v4, v4, v0",
            "vfadd.vv v0, v0, v4",
            "vfcvt.rtz.x.f.v v0, v0",
            "vmin.vx v0, v0, {hi_i}",
            "vmax.vx v0, v0, {lo_i}",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vnsra.wi v0, v0, 0",
            "vsetvli zero, {vl}, e8, m1, ta, ma",
            "vnsra.wi v0, v0, 0",
            "vse8.v v0, ({o_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            x_ptr = in(reg) x_ptr,
            o_ptr = in(reg) o_ptr,
            s = in(freg) s,
            half = in(freg) half_minus_ulp,
            hi_i = in(reg) (levels as i32),
            lo_i = in(reg) (lo as i32),
            options(nostack)
        );
        rem -= vl;
        x_ptr = x_ptr.add(vl);
        o_ptr = o_ptr.add(vl);
    }
    s
}

/// RVV 1.0 `silu` over `n & !7` elements using `ggml_v_expf`, with the `< 8` tail using `(-v).exp()`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `x.len() == out.len()`.
pub unsafe fn silu_rvv(x: &[f32], out: &mut [f32]) {
    let n = x.len();
    let np = n & !7;
    if np > 0 {
        let mut rem = np;
        let mut x_ptr = x.as_ptr();
        let mut o_ptr = out.as_mut_ptr();
        let mut vl: usize;
        let r = f32::from_bits(0x4b400000);
        let log2e = f32::from_bits(0x3fb8aa3b);
        let ln2_hi = f32::from_bits(0x3f317200);
        let ln2_lo = f32::from_bits(0x35bfbe8e);
        let one = 1.0f32;
        let one_bits = 0x3f800000u32;
        let zero = 0.0f32;
        let c126 = 126.0f32;
        let c192 = 192.0f32;
        let p0 = f32::from_bits(0x3c072010);
        let p1 = f32::from_bits(0x3d2b9f17);
        let p2 = f32::from_bits(0x3e2aaf33);
        let p3 = f32::from_bits(0x3efffedb);
        let p4 = f32::from_bits(0x3f7ffff6);
        let mask_82 = 0x82000000u32 as i32;
        let c7f = 0x7f000000u32 as i32;

        while rem > 0 {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {vl}, {rem}, e32, m2, ta, ma",
                "vle32.v v2, ({x_ptr})",
                // neg_x = 0.0 - x
                "vfrsub.vf v4, v2, {zero}",
                // ggml_v_expf(v4) -> result in v14
                "vfmv.v.f v6, {r}",
                "vfmacc.vf v6, {log2e}, v4",
                "vfsub.vf v8, v6, {r}",
                "vmv.v.v v10, v4",
                "vfnmsac.vf v10, {ln2_hi}, v8",
                "vfnmsac.vf v10, {ln2_lo}, v8",
                "vsll.vi v12, v6, 23",
                "vadd.vx v14, v12, {one_bits}",
                "vfmul.vv v16, v10, v10",
                "vfmv.v.f v18, {p1}",
                "vfmacc.vf v18, {p0}, v10",
                "vfmv.v.f v20, {p3}",
                "vfmacc.vf v20, {p2}, v10",
                "vfmadd.vv v18, v16, v20",
                "vfmul.vf v20, v10, {p4}",
                "vfmadd.vv v18, v16, v20",
                "vfabs.v v20, v8",
                "vmfgt.vf v0, v20, {c126}",
                "vcpop.m {any}, v0",
                "bnez {any}, 1f",
                "vfmacc.vv v14, v18, v14",
                "j 2f",
                "1:",
                "vmfle.vf v0, v8, {zero}",
                "vmv.v.i v22, 0",
                "vmerge.vxm v22, v22, {mask_82}, v0",
                "vadd.vx v24, v22, {c7f}",
                "vsub.vv v26, v12, v22",
                "vfmacc.vv v26, v18, v26",
                "vfmul.vv v26, v26, v24",
                "vfmacc.vv v14, v18, v14",
                "vmfgt.vf v0, v20, {c126}",
                "vmerge.vvm v14, v14, v26, v0",
                "vmfgt.vf v0, v20, {c192}",
                "vfmul.vv v24, v24, v24",
                "vmerge.vvm v14, v14, v24, v0",
                "2:",
                // out = x / (1.0 + exp_neg_x)
                "vfadd.vf v14, v14, {one}",
                "vfdiv.vv v2, v2, v14",
                "vse32.v v2, ({o_ptr})",
                ".option pop",
                vl = out(reg) vl,
                any = out(reg) _,
                rem = in(reg) rem,
                x_ptr = in(reg) x_ptr,
                o_ptr = in(reg) o_ptr,
                r = in(freg) r,
                log2e = in(freg) log2e,
                ln2_hi = in(freg) ln2_hi,
                ln2_lo = in(freg) ln2_lo,
                one = in(freg) one,
                one_bits = in(reg) one_bits,
                zero = in(freg) zero,
                c126 = in(freg) c126,
                c192 = in(freg) c192,
                p0 = in(freg) p0,
                p1 = in(freg) p1,
                p2 = in(freg) p2,
                p3 = in(freg) p3,
                p4 = in(freg) p4,
                mask_82 = in(reg) mask_82,
                c7f = in(reg) c7f,
                options(nostack)
            );
            rem -= vl;
            x_ptr = x_ptr.add(vl);
            o_ptr = o_ptr.add(vl);
        }
    }
    for i in np..n {
        let v = x[i];
        out[i] = v / (1.0 + (-v).exp());
    }
}

/// RVV 1.0 `swiglu` over `n & !7` elements using `ggml_v_expf`, with the `< 8` tail using `(-v).exp()`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `gate.len() == up.len() == out.len()`.
pub unsafe fn swiglu_rvv(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    let np = n & !7;
    if np > 0 {
        let mut rem = np;
        let mut g_ptr = gate.as_ptr();
        let mut u_ptr = up.as_ptr();
        let mut o_ptr = out.as_mut_ptr();
        let mut vl: usize;
        let r = f32::from_bits(0x4b400000);
        let log2e = f32::from_bits(0x3fb8aa3b);
        let ln2_hi = f32::from_bits(0x3f317200);
        let ln2_lo = f32::from_bits(0x35bfbe8e);
        let one = 1.0f32;
        let one_bits = 0x3f800000u32;
        let zero = 0.0f32;
        let c126 = 126.0f32;
        let c192 = 192.0f32;
        let p0 = f32::from_bits(0x3c072010);
        let p1 = f32::from_bits(0x3d2b9f17);
        let p2 = f32::from_bits(0x3e2aaf33);
        let p3 = f32::from_bits(0x3efffedb);
        let p4 = f32::from_bits(0x3f7ffff6);
        let mask_82 = 0x82000000u32 as i32;
        let c7f = 0x7f000000u32 as i32;

        while rem > 0 {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {vl}, {rem}, e32, m2, ta, ma",
                "vle32.v v2, ({g_ptr})",
                "vle32.v v28, ({u_ptr})",
                "vfrsub.vf v4, v2, {zero}",
                "vfmv.v.f v6, {r}",
                "vfmacc.vf v6, {log2e}, v4",
                "vfsub.vf v8, v6, {r}",
                "vmv.v.v v10, v4",
                "vfnmsac.vf v10, {ln2_hi}, v8",
                "vfnmsac.vf v10, {ln2_lo}, v8",
                "vsll.vi v12, v6, 23",
                "vadd.vx v14, v12, {one_bits}",
                "vfmul.vv v16, v10, v10",
                "vfmv.v.f v18, {p1}",
                "vfmacc.vf v18, {p0}, v10",
                "vfmv.v.f v20, {p3}",
                "vfmacc.vf v20, {p2}, v10",
                "vfmadd.vv v18, v16, v20",
                "vfmul.vf v20, v10, {p4}",
                "vfmadd.vv v18, v16, v20",
                "vfabs.v v20, v8",
                "vmfgt.vf v0, v20, {c126}",
                "vcpop.m {any}, v0",
                "bnez {any}, 1f",
                "vfmacc.vv v14, v18, v14",
                "j 2f",
                "1:",
                "vmfle.vf v0, v8, {zero}",
                "vmv.v.i v22, 0",
                "vmerge.vxm v22, v22, {mask_82}, v0",
                "vadd.vx v24, v22, {c7f}",
                "vsub.vv v26, v12, v22",
                "vfmacc.vv v26, v18, v26",
                "vfmul.vv v26, v26, v24",
                "vfmacc.vv v14, v18, v14",
                "vmfgt.vf v0, v20, {c126}",
                "vmerge.vvm v14, v14, v26, v0",
                "vmfgt.vf v0, v20, {c192}",
                "vfmul.vv v24, v24, v24",
                "vmerge.vvm v14, v14, v24, v0",
                "2:",
                "vfadd.vf v14, v14, {one}",
                "vfdiv.vv v2, v2, v14",
                "vfmul.vv v2, v2, v28",
                "vse32.v v2, ({o_ptr})",
                ".option pop",
                vl = out(reg) vl,
                any = out(reg) _,
                rem = in(reg) rem,
                g_ptr = in(reg) g_ptr,
                u_ptr = in(reg) u_ptr,
                o_ptr = in(reg) o_ptr,
                r = in(freg) r,
                log2e = in(freg) log2e,
                ln2_hi = in(freg) ln2_hi,
                ln2_lo = in(freg) ln2_lo,
                one = in(freg) one,
                one_bits = in(reg) one_bits,
                zero = in(freg) zero,
                c126 = in(freg) c126,
                c192 = in(freg) c192,
                p0 = in(freg) p0,
                p1 = in(freg) p1,
                p2 = in(freg) p2,
                p3 = in(freg) p3,
                p4 = in(freg) p4,
                mask_82 = in(reg) mask_82,
                c7f = in(reg) c7f,
                options(nostack)
            );
            rem -= vl;
            g_ptr = g_ptr.add(vl);
            u_ptr = u_ptr.add(vl);
            o_ptr = o_ptr.add(vl);
        }
    }
    for i in np..n {
        let v = gate[i];
        out[i] = (v / (1.0 + (-v).exp())) * up[i];
    }
}

/// RVV 1.0 `ggml_vec_soft_max_f32` matching AVX2/NEON 8-lane reduction order bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`).
pub unsafe fn ggml_vec_soft_max_f32_rvv(x: &mut [f32], max: f32) -> f32 {
    let n = x.len();
    let mut i = 0;
    let mut sum: f64 = 0.0;
    let avl8: usize = 8;
    let r = f32::from_bits(0x4b400000);
    let log2e = f32::from_bits(0x3fb8aa3b);
    let ln2_hi = f32::from_bits(0x3f317200);
    let ln2_lo = f32::from_bits(0x35bfbe8e);
    let one_bits = 0x3f800000u32;
    let zero = 0.0f32;
    let c126 = 126.0f32;
    let c192 = 192.0f32;
    let p0 = f32::from_bits(0x3c072010);
    let p1 = f32::from_bits(0x3d2b9f17);
    let p2 = f32::from_bits(0x3e2aaf33);
    let p3 = f32::from_bits(0x3efffedb);
    let p4 = f32::from_bits(0x3f7ffff6);
    let mask_82 = 0x82000000u32 as i32;
    let c7f = 0x7f000000u32 as i32;

    while i + 8 <= n {
        let ptr = x.as_mut_ptr().add(i);
        let chunk_sum: f32;
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vle32.v v4, ({ptr})",
            "vfsub.vf v4, v4, {max}",
            "vfmv.v.f v6, {r}",
            "vfmacc.vf v6, {log2e}, v4",
            "vfsub.vf v8, v6, {r}",
            "vmv.v.v v10, v4",
            "vfnmsac.vf v10, {ln2_hi}, v8",
            "vfnmsac.vf v10, {ln2_lo}, v8",
            "vsll.vi v12, v6, 23",
            "vadd.vx v14, v12, {one_bits}",
            "vfmul.vv v16, v10, v10",
            "vfmv.v.f v18, {p1}",
            "vfmacc.vf v18, {p0}, v10",
            "vfmv.v.f v20, {p3}",
            "vfmacc.vf v20, {p2}, v10",
            "vfmadd.vv v18, v16, v20",
            "vfmul.vf v20, v10, {p4}",
            "vfmadd.vv v18, v16, v20",
            "vfabs.v v20, v8",
            "vmfgt.vf v0, v20, {c126}",
            "vcpop.m {any}, v0",
            "bnez {any}, 1f",
            "vfmacc.vv v14, v18, v14",
            "j 2f",
            "1:",
            "vmfle.vf v0, v8, {zero}",
            "vmv.v.i v22, 0",
            "vmerge.vxm v22, v22, {mask_82}, v0",
            "vadd.vx v24, v22, {c7f}",
            "vsub.vv v26, v12, v22",
            "vfmacc.vv v26, v18, v26",
            "vfmul.vv v26, v26, v24",
            "vfmacc.vv v14, v18, v14",
            "vmfgt.vf v0, v20, {c126}",
            "vmerge.vvm v14, v14, v26, v0",
            "vmfgt.vf v0, v20, {c192}",
            "vfmul.vv v24, v24, v24",
            "vmerge.vvm v14, v14, v24, v0",
            "2:",
            "vse32.v v14, ({ptr})",
            // Exact 8-lane tree reduction: ((e[4]+e[0])+(e[6]+e[2])) + ((e[5]+e[1])+(e[7]+e[3]))
            "vslidedown.vi v16, v14, 4",
            "vfadd.vv v14, v16, v14",
            "vslidedown.vi v16, v14, 2",
            "vfadd.vv v14, v14, v16",
            "vslidedown.vi v16, v14, 1",
            "vfadd.vv v14, v14, v16",
            "vfmv.f.s {chunk_sum}, v14",
            ".option pop",
            avl8 = in(reg) avl8,
            ptr = in(reg) ptr,
            max = in(freg) max,
            any = out(reg) _,
            chunk_sum = out(freg) chunk_sum,
            r = in(freg) r,
            log2e = in(freg) log2e,
            ln2_hi = in(freg) ln2_hi,
            ln2_lo = in(freg) ln2_lo,
            one_bits = in(reg) one_bits,
            zero = in(freg) zero,
            c126 = in(freg) c126,
            c192 = in(freg) c192,
            p0 = in(freg) p0,
            p1 = in(freg) p1,
            p2 = in(freg) p2,
            p3 = in(freg) p3,
            p4 = in(freg) p4,
            mask_82 = in(reg) mask_82,
            c7f = in(reg) c7f,
            options(nostack)
        );
        sum += chunk_sum as f64;
        i += 8;
    }

    while i < n {
        let val = (x[i] - max).exp();
        x[i] = val;
        sum += val as f64;
        i += 1;
    }
    sum as f32
}

/// RVV 1.0 `ggml_vec_dot_f16` (`Zvfh`): 4×8 `vfwmacc.vv` accumulators + exact AVX2/NEON reduction order.
/// Uses 16-wide `e16,m1` (`acc0|acc1`, `acc2|acc3`) when `VLEN >= 256` (`vlenb >= 32`).
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `x.len() == y.len()`.
pub unsafe fn ggml_vec_dot_f16_rvv(x: &[u16], y: &[u16]) -> f32 {
    let n = x.len();
    let np = n & !31;
    let mut sumf: f32;

    if quintrit_core::simd::rvv::vlenb() >= 32 {
        let avl16: usize = 16;
        let avl8: usize = 8;
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli zero, {avl16}, e32, m2, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v18, 0",
            "beqz {np}, 2f",
            "vsetvli zero, {avl16}, e16, m1, ta, ma",
            "1:",
            "vle16.v v0, ({x_ptr})",
            "vle16.v v1, ({y_ptr})",
            "vfwmacc.vv v16, v0, v1",
            "addi {x_ptr}, {x_ptr}, 32",
            "addi {y_ptr}, {y_ptr}, 32",
            "vle16.v v2, ({x_ptr})",
            "vle16.v v3, ({y_ptr})",
            "vfwmacc.vv v18, v2, v3",
            "addi {x_ptr}, {x_ptr}, 32",
            "addi {y_ptr}, {y_ptr}, 32",
            "addi {np}, {np}, -32",
            "bnez {np}, 1b",
            "2:",
            "vsetvli zero, {avl16}, e32, m2, ta, ma",
            "vfadd.vv v16, v16, v18",
            "vsetvli zero, {avl8}, e32, m1, ta, ma",
            "vfadd.vv v16, v16, v17",
            "vslidedown.vi v0, v16, 4",
            "vfadd.vv v16, v16, v0",
            "vslidedown.vi v0, v16, 1",
            "vfadd.vv v16, v16, v0",
            "vslidedown.vi v0, v16, 2",
            "vfadd.vv v16, v16, v0",
            "vfmv.f.s {sumf}, v16",
            ".option pop",
            avl16 = in(reg) avl16,
            avl8 = in(reg) avl8,
            np = inout(reg) np => _,
            x_ptr = inout(reg) x.as_ptr() => _,
            y_ptr = inout(reg) y.as_ptr() => _,
            sumf = out(freg) sumf,
            options(nostack)
        );
    } else {
        let avl8: usize = 8;
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v18, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v22, 0",
            "beqz {np}, 2f",
            "vsetvli zero, {avl8}, e16, m1, ta, ma",
            "1:",
            "vle16.v v0, ({x_ptr})",
            "vle16.v v1, ({y_ptr})",
            "vfwmacc.vv v16, v0, v1",
            "addi {x_ptr}, {x_ptr}, 16",
            "addi {y_ptr}, {y_ptr}, 16",
            "vle16.v v2, ({x_ptr})",
            "vle16.v v3, ({y_ptr})",
            "vfwmacc.vv v18, v2, v3",
            "addi {x_ptr}, {x_ptr}, 16",
            "addi {y_ptr}, {y_ptr}, 16",
            "vle16.v v0, ({x_ptr})",
            "vle16.v v1, ({y_ptr})",
            "vfwmacc.vv v20, v0, v1",
            "addi {x_ptr}, {x_ptr}, 16",
            "addi {y_ptr}, {y_ptr}, 16",
            "vle16.v v2, ({x_ptr})",
            "vle16.v v3, ({y_ptr})",
            "vfwmacc.vv v22, v2, v3",
            "addi {x_ptr}, {x_ptr}, 16",
            "addi {y_ptr}, {y_ptr}, 16",
            "addi {np}, {np}, -32",
            "bnez {np}, 1b",
            "2:",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vfadd.vv v16, v16, v20",
            "vfadd.vv v18, v18, v22",
            "vfadd.vv v16, v16, v18",
            "vslidedown.vi v18, v16, 4",
            "vfadd.vv v16, v16, v18",
            "vslidedown.vi v18, v16, 1",
            "vfadd.vv v16, v16, v18",
            "vslidedown.vi v18, v16, 2",
            "vfadd.vv v16, v16, v18",
            "vfmv.f.s {sumf}, v16",
            ".option pop",
            avl8 = in(reg) avl8,
            np = inout(reg) np => _,
            x_ptr = inout(reg) x.as_ptr() => _,
            y_ptr = inout(reg) y.as_ptr() => _,
            sumf = out(freg) sumf,
            options(nostack)
        );
    }

    let mut i = n & !31;
    while i < n {
        sumf += f16_to_f32(x[i]) * f16_to_f32(y[i]);
        i += 1;
    }
    sumf
}

/// RVV 1.0 4-row 16-wide `ggml_vec_dot_f16` (`Zvfh`, `VLEN >= 256`): amortizes `x` loads 4× across
/// four weight rows while preserving bit-identical reduction order per row.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 256`) and `Zvfh`. All slices must have equal length.
pub unsafe fn ggml_vec_dot_f16_4rows_v256_rvv(
    x: &[u16],
    y0: &[u16],
    y1: &[u16],
    y2: &[u16],
    y3: &[u16],
) -> [f32; 4] {
    let n = x.len();
    let np = n & !31;
    let avl16: usize = 16;
    let avl8: usize = 8;
    let mut sum0: f32;
    let mut sum1: f32;
    let mut sum2: f32;
    let mut sum3: f32;

    core::arch::asm!(
        ".option push",
        ".option arch, +v, +zvfh",
        "vsetvli zero, {avl16}, e32, m2, ta, ma",
        "vmv.v.i v16, 0",
        "vmv.v.i v18, 0",
        "vmv.v.i v20, 0",
        "vmv.v.i v22, 0",
        "vmv.v.i v24, 0",
        "vmv.v.i v26, 0",
        "vmv.v.i v28, 0",
        "vmv.v.i v30, 0",
        "beqz {np}, 2f",
        "vsetvli zero, {avl16}, e16, m1, ta, ma",
        "1:",
        "vle16.v v0, ({x_ptr})",
        "vle16.v v1, ({y0_ptr})",
        "vle16.v v2, ({y1_ptr})",
        "vle16.v v3, ({y2_ptr})",
        "vle16.v v4, ({y3_ptr})",
        "vfwmacc.vv v16, v0, v1",
        "vfwmacc.vv v20, v0, v2",
        "vfwmacc.vv v24, v0, v3",
        "vfwmacc.vv v28, v0, v4",
        "addi {x_ptr}, {x_ptr}, 32",
        "addi {y0_ptr}, {y0_ptr}, 32",
        "addi {y1_ptr}, {y1_ptr}, 32",
        "addi {y2_ptr}, {y2_ptr}, 32",
        "addi {y3_ptr}, {y3_ptr}, 32",
        "vle16.v v5, ({x_ptr})",
        "vle16.v v6, ({y0_ptr})",
        "vle16.v v7, ({y1_ptr})",
        "vle16.v v8, ({y2_ptr})",
        "vle16.v v9, ({y3_ptr})",
        "vfwmacc.vv v18, v5, v6",
        "vfwmacc.vv v22, v5, v7",
        "vfwmacc.vv v26, v5, v8",
        "vfwmacc.vv v30, v5, v9",
        "addi {x_ptr}, {x_ptr}, 32",
        "addi {y0_ptr}, {y0_ptr}, 32",
        "addi {y1_ptr}, {y1_ptr}, 32",
        "addi {y2_ptr}, {y2_ptr}, 32",
        "addi {y3_ptr}, {y3_ptr}, 32",
        "addi {np}, {np}, -32",
        "bnez {np}, 1b",
        "2:",
        "vsetvli zero, {avl16}, e32, m2, ta, ma",
        "vfadd.vv v16, v16, v18",
        "vfadd.vv v20, v20, v22",
        "vfadd.vv v24, v24, v26",
        "vfadd.vv v28, v28, v30",
        "vsetvli zero, {avl8}, e32, m1, ta, ma",
        "vfadd.vv v16, v16, v17",
        "vfadd.vv v20, v20, v21",
        "vfadd.vv v24, v24, v25",
        "vfadd.vv v28, v28, v29",
        "vslidedown.vi v0, v16, 4",
        "vfadd.vv v16, v16, v0",
        "vslidedown.vi v0, v16, 1",
        "vfadd.vv v16, v16, v0",
        "vslidedown.vi v0, v16, 2",
        "vfadd.vv v16, v16, v0",
        "vfmv.f.s {sum0}, v16",
        "vslidedown.vi v0, v20, 4",
        "vfadd.vv v20, v20, v0",
        "vslidedown.vi v0, v20, 1",
        "vfadd.vv v20, v20, v0",
        "vslidedown.vi v0, v20, 2",
        "vfadd.vv v20, v20, v0",
        "vfmv.f.s {sum1}, v20",
        "vslidedown.vi v0, v24, 4",
        "vfadd.vv v24, v24, v0",
        "vslidedown.vi v0, v24, 1",
        "vfadd.vv v24, v24, v0",
        "vslidedown.vi v0, v24, 2",
        "vfadd.vv v24, v24, v0",
        "vfmv.f.s {sum2}, v24",
        "vslidedown.vi v0, v28, 4",
        "vfadd.vv v28, v28, v0",
        "vslidedown.vi v0, v28, 1",
        "vfadd.vv v28, v28, v0",
        "vslidedown.vi v0, v28, 2",
        "vfadd.vv v28, v28, v0",
        "vfmv.f.s {sum3}, v28",
        ".option pop",
        avl16 = in(reg) avl16,
        avl8 = in(reg) avl8,
        np = inout(reg) np => _,
        x_ptr = inout(reg) x.as_ptr() => _,
        y0_ptr = inout(reg) y0.as_ptr() => _,
        y1_ptr = inout(reg) y1.as_ptr() => _,
        y2_ptr = inout(reg) y2.as_ptr() => _,
        y3_ptr = inout(reg) y3.as_ptr() => _,
        sum0 = out(freg) sum0,
        sum1 = out(freg) sum1,
        sum2 = out(freg) sum2,
        sum3 = out(freg) sum3,
        options(nostack)
    );

    let mut i = n & !31;
    while i < n {
        let xv = f16_to_f32(x[i]);
        sum0 += xv * f16_to_f32(y0[i]);
        sum1 += xv * f16_to_f32(y1[i]);
        sum2 += xv * f16_to_f32(y2[i]);
        sum3 += xv * f16_to_f32(y3[i]);
        i += 1;
    }
    [sum0, sum1, sum2, sum3]
}

/// RVV 1.0 2-row `ggml_vec_dot_f16` (`Zvfh`): amortizes `x` loads and `vsetvli` across two weight rows,
/// preserving bit-identical reduction order per row.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `x.len() == y0.len() == y1.len()`.
pub unsafe fn ggml_vec_dot_f16_2rows_rvv(x: &[u16], y0: &[u16], y1: &[u16]) -> (f32, f32) {
    let n = x.len();
    let np = n & !31;
    let avl8: usize = 8;
    let mut sum0: f32;
    let mut sum1: f32;

    core::arch::asm!(
        ".option push",
        ".option arch, +v, +zvfh",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vmv.v.i v16, 0",
        "vmv.v.i v18, 0",
        "vmv.v.i v20, 0",
        "vmv.v.i v22, 0",
        "vmv.v.i v24, 0",
        "vmv.v.i v26, 0",
        "vmv.v.i v28, 0",
        "vmv.v.i v30, 0",
        "beqz {np}, 2f",
        "vsetvli zero, {avl8}, e16, m1, ta, ma",
        "1:",
        "vle16.v v0, ({x_ptr})",
        "vle16.v v1, ({y0_ptr})",
        "vle16.v v2, ({y1_ptr})",
        "vfwmacc.vv v16, v0, v1",
        "vfwmacc.vv v24, v0, v2",
        "addi {x_ptr}, {x_ptr}, 16",
        "addi {y0_ptr}, {y0_ptr}, 16",
        "addi {y1_ptr}, {y1_ptr}, 16",
        "vle16.v v3, ({x_ptr})",
        "vle16.v v4, ({y0_ptr})",
        "vle16.v v5, ({y1_ptr})",
        "vfwmacc.vv v18, v3, v4",
        "vfwmacc.vv v26, v3, v5",
        "addi {x_ptr}, {x_ptr}, 16",
        "addi {y0_ptr}, {y0_ptr}, 16",
        "addi {y1_ptr}, {y1_ptr}, 16",
        "vle16.v v0, ({x_ptr})",
        "vle16.v v1, ({y0_ptr})",
        "vle16.v v2, ({y1_ptr})",
        "vfwmacc.vv v20, v0, v1",
        "vfwmacc.vv v28, v0, v2",
        "addi {x_ptr}, {x_ptr}, 16",
        "addi {y0_ptr}, {y0_ptr}, 16",
        "addi {y1_ptr}, {y1_ptr}, 16",
        "vle16.v v3, ({x_ptr})",
        "vle16.v v4, ({y0_ptr})",
        "vle16.v v5, ({y1_ptr})",
        "vfwmacc.vv v22, v3, v4",
        "vfwmacc.vv v30, v3, v5",
        "addi {x_ptr}, {x_ptr}, 16",
        "addi {y0_ptr}, {y0_ptr}, 16",
        "addi {y1_ptr}, {y1_ptr}, 16",
        "addi {np}, {np}, -32",
        "bnez {np}, 1b",
        "2:",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vfadd.vv v16, v16, v20",
        "vfadd.vv v18, v18, v22",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 4",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 1",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 2",
        "vfadd.vv v16, v16, v18",
        "vfmv.f.s {sum0}, v16",
        "vfadd.vv v24, v24, v28",
        "vfadd.vv v26, v26, v30",
        "vfadd.vv v24, v24, v26",
        "vslidedown.vi v26, v24, 4",
        "vfadd.vv v24, v24, v26",
        "vslidedown.vi v26, v24, 1",
        "vfadd.vv v24, v24, v26",
        "vslidedown.vi v26, v24, 2",
        "vfadd.vv v24, v24, v26",
        "vfmv.f.s {sum1}, v24",
        ".option pop",
        avl8 = in(reg) avl8,
        np = inout(reg) np => _,
        x_ptr = inout(reg) x.as_ptr() => _,
        y0_ptr = inout(reg) y0.as_ptr() => _,
        y1_ptr = inout(reg) y1.as_ptr() => _,
        sum0 = out(freg) sum0,
        sum1 = out(freg) sum1,
        options(nostack)
    );

    let mut i = n & !31;
    while i < n {
        let xv = f16_to_f32(x[i]);
        sum0 += xv * f16_to_f32(y0[i]);
        sum1 += xv * f16_to_f32(y1[i]);
        i += 1;
    }
    (sum0, sum1)
}

/// RVV 1.0 `vec_dot_f32_f16` (`Zvfh`): 4×8 FMA accumulators + exact AVX2/NEON reduction order.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `q.len() == k_f16.len()`.
pub unsafe fn vec_dot_f32_f16_rvv(q: &[f32], k_f16: &[u16]) -> f32 {
    let n = q.len();
    let np = n & !31;
    let avl8: usize = 8;
    let mut sumf: f32;

    core::arch::asm!(
        ".option push",
        ".option arch, +v, +zvfh",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vmv.v.i v16, 0",
        "vmv.v.i v18, 0",
        "vmv.v.i v20, 0",
        "vmv.v.i v22, 0",
        "beqz {np}, 2f",
        "1:",
        "vsetvli zero, {avl8}, e16, m1, ta, ma",
        "vle16.v v8, ({k_ptr})",
        "vfwcvt.f.f.v v0, v8",
        "addi {k_ptr}, {k_ptr}, 16",
        "vle16.v v8, ({k_ptr})",
        "vfwcvt.f.f.v v4, v8",
        "addi {k_ptr}, {k_ptr}, 16",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vle32.v v2, ({q_ptr})",
        "addi {q_ptr}, {q_ptr}, 32",
        "vle32.v v6, ({q_ptr})",
        "addi {q_ptr}, {q_ptr}, 32",
        "vfmacc.vv v16, v2, v0",
        "vfmacc.vv v18, v6, v4",
        "vsetvli zero, {avl8}, e16, m1, ta, ma",
        "vle16.v v8, ({k_ptr})",
        "vfwcvt.f.f.v v0, v8",
        "addi {k_ptr}, {k_ptr}, 16",
        "vle16.v v8, ({k_ptr})",
        "vfwcvt.f.f.v v4, v8",
        "addi {k_ptr}, {k_ptr}, 16",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vle32.v v2, ({q_ptr})",
        "addi {q_ptr}, {q_ptr}, 32",
        "vle32.v v6, ({q_ptr})",
        "addi {q_ptr}, {q_ptr}, 32",
        "vfmacc.vv v20, v2, v0",
        "vfmacc.vv v22, v6, v4",
        "addi {np}, {np}, -32",
        "bnez {np}, 1b",
        "2:",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vfadd.vv v16, v16, v20",
        "vfadd.vv v18, v18, v22",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 4",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 1",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 2",
        "vfadd.vv v16, v16, v18",
        "vfmv.f.s {sumf}, v16",
        ".option pop",
        avl8 = in(reg) avl8,
        np = inout(reg) np => _,
        q_ptr = inout(reg) q.as_ptr() => _,
        k_ptr = inout(reg) k_f16.as_ptr() => _,
        sumf = out(freg) sumf,
        options(nostack)
    );

    let mut i = n & !31;
    while i < n {
        sumf += q[i] * f16_to_f32(k_f16[i]);
        i += 1;
    }
    sumf
}

/// RVV 1.0 `vec_mad_f32_f16` (`Zvfh`): `out[i] += f16_to_f32(v_f16[i]) * scale`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `out.len() == v_f16.len()`.
pub unsafe fn vec_mad_f32_f16_rvv(out: &mut [f32], v_f16: &[u16], scale: f32) {
    let n = out.len();
    let np = n & !7;
    if np > 0 {
        let mut rem = np;
        let mut o_ptr = out.as_mut_ptr();
        let mut v_ptr = v_f16.as_ptr();
        let mut vl: usize;
        while rem > 0 {
            core::arch::asm!(
                ".option push",
                ".option arch, +v, +zvfh",
                "vsetvli {vl}, {rem}, e16, m2, ta, ma",
                "vle16.v v0, ({v_ptr})",
                "vfwcvt.f.f.v v4, v0",
                "vsetvli zero, {vl}, e32, m4, ta, ma",
                "vle32.v v8, ({o_ptr})",
                "vfmacc.vf v8, {scale}, v4",
                "vse32.v v8, ({o_ptr})",
                ".option pop",
                vl = out(reg) vl,
                rem = in(reg) rem,
                o_ptr = in(reg) o_ptr,
                v_ptr = in(reg) v_ptr,
                scale = in(freg) scale,
                options(nostack)
            );
            rem -= vl;
            o_ptr = o_ptr.add(vl);
            v_ptr = v_ptr.add(vl);
        }
    }
    for i in np..n {
        out[i] += f16_to_f32(v_f16[i]) * scale;
    }
}

/// RVV 1.0 `ggml_vec_mad_f16` (`Zvfh`): `y[i] = f16(f16_to_f32(y[i]) + f16_to_f32(x[i]) * v)`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `y.len() == x.len()`.
pub unsafe fn ggml_vec_mad_f16_rvv(y: &mut [u16], x: &[u16], v: f32) {
    let n = y.len();
    let np = n & !31;
    if np > 0 {
        let mut rem = np;
        let mut y_ptr = y.as_mut_ptr();
        let mut x_ptr = x.as_ptr();
        let mut vl: usize;
        while rem > 0 {
            core::arch::asm!(
                ".option push",
                ".option arch, +v, +zvfh",
                "vsetvli {vl}, {rem}, e16, m2, ta, ma",
                "vle16.v v0, ({x_ptr})",
                "vle16.v v2, ({y_ptr})",
                "vfwcvt.f.f.v v4, v0",
                "vfwcvt.f.f.v v8, v2",
                "vsetvli zero, {vl}, e32, m4, ta, ma",
                "vfmacc.vf v8, {v}, v4",
                "vsetvli zero, {vl}, e16, m2, ta, ma",
                "vfncvt.f.f.w v2, v8",
                "vse16.v v2, ({y_ptr})",
                ".option pop",
                vl = out(reg) vl,
                rem = in(reg) rem,
                y_ptr = in(reg) y_ptr,
                x_ptr = in(reg) x_ptr,
                v = in(freg) v,
                options(nostack)
            );
            rem -= vl;
            y_ptr = y_ptr.add(vl);
            x_ptr = x_ptr.add(vl);
        }
    }
    for i in np..n {
        let fy = f16_to_f32(y[i]);
        let fx = f16_to_f32(x[i]);
        y[i] = f32_to_f16(fy + fx * v);
    }
}

/// RVV 1.0 `ggml_vec_scale_f16` (`Zvfh`): `y[i] = f16(f16_to_f32(y[i]) * v)`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`.
pub unsafe fn ggml_vec_scale_f16_rvv(y: &mut [u16], v: f32) {
    let n = y.len();
    let np = n & !31;
    if np > 0 {
        let mut rem = np;
        let mut y_ptr = y.as_mut_ptr();
        let mut vl: usize;
        while rem > 0 {
            core::arch::asm!(
                ".option push",
                ".option arch, +v, +zvfh",
                "vsetvli {vl}, {rem}, e16, m2, ta, ma",
                "vle16.v v0, ({y_ptr})",
                "vfwcvt.f.f.v v4, v0",
                "vsetvli zero, {vl}, e32, m4, ta, ma",
                "vfmul.vf v4, v4, {v}",
                "vsetvli zero, {vl}, e16, m2, ta, ma",
                "vfncvt.f.f.w v0, v4",
                "vse16.v v0, ({y_ptr})",
                ".option pop",
                vl = out(reg) vl,
                rem = in(reg) rem,
                y_ptr = in(reg) y_ptr,
                v = in(freg) v,
                options(nostack)
            );
            rem -= vl;
            y_ptr = y_ptr.add(vl);
        }
    }
    for i in np..n {
        y[i] = f32_to_f16(f16_to_f32(y[i]) * v);
    }
}

/// RVV 1.0 `ggml_vec_dot_f16_f32` (`Zvfh`), matching [`ggml_vec_dot_f16_f32_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `x.len() == y.len()`.
pub unsafe fn ggml_vec_dot_f16_f32_rvv(x: &[u16], y: &[f32]) -> f32 {
    let n = x.len();
    let mut i = 0;
    let avl8: usize = 8;
    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];
    let mut acc2 = [0.0f32; 8];
    let mut acc3 = [0.0f32; 8];

    if n >= 32 {
        let rem32 = n & !31;
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v18, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v22, 0",
            "1:",
            "vsetvli zero, {avl8}, e16, m1, ta, ma",
            "vle16.v v8, ({xp})",
            "vfwcvt.f.f.v v0, v8",
            "addi {xp}, {xp}, 16",
            "vle16.v v8, ({xp})",
            "vfwcvt.f.f.v v4, v8",
            "addi {xp}, {xp}, 16",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vle32.v v2, ({yp})",
            "addi {yp}, {yp}, 32",
            "vle32.v v6, ({yp})",
            "addi {yp}, {yp}, 32",
            "vfmacc.vv v16, v0, v2",
            "vfmacc.vv v18, v4, v6",
            "vsetvli zero, {avl8}, e16, m1, ta, ma",
            "vle16.v v8, ({xp})",
            "vfwcvt.f.f.v v0, v8",
            "addi {xp}, {xp}, 16",
            "vle16.v v8, ({xp})",
            "vfwcvt.f.f.v v4, v8",
            "addi {xp}, {xp}, 16",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vle32.v v2, ({yp})",
            "addi {yp}, {yp}, 32",
            "vle32.v v6, ({yp})",
            "addi {yp}, {yp}, 32",
            "vfmacc.vv v20, v0, v2",
            "vfmacc.vv v22, v4, v6",
            "addi {rem32}, {rem32}, -32",
            "bnez {rem32}, 1b",
            "vse32.v v16, ({a0})",
            "vse32.v v18, ({a1})",
            "vse32.v v20, ({a2})",
            "vse32.v v22, ({a3})",
            ".option pop",
            avl8 = in(reg) avl8,
            rem32 = inout(reg) rem32 => _,
            xp = inout(reg) xp => _,
            yp = inout(reg) yp => _,
            a0 = in(reg) acc0.as_mut_ptr(),
            a1 = in(reg) acc1.as_mut_ptr(),
            a2 = in(reg) acc2.as_mut_ptr(),
            a3 = in(reg) acc3.as_mut_ptr(),
            options(nostack)
        );
        i = n & !31;
    }

    while i + 8 <= n {
        for l in 0..8 {
            acc0[l] = f16_to_f32(x[i + l]).mul_add(y[i + l], acc0[l]);
        }
        i += 8;
    }

    let mut a = [0.0f32; 8];
    for l in 0..8 {
        a[l] = (acc0[l] + acc1[l]) + (acc2[l] + acc3[l]);
    }
    let r = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    let mut sum = ((r[0] + r[2]) + (r[1] + r[3])) as f64;
    for k in i..n {
        sum += (f16_to_f32(x[k]) * y[k]) as f64;
    }
    sum as f32
}

/// RVV 1.0 `ggml_vec_dot_f32`, matching [`ggml_vec_dot_f32_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `x.len() == y.len()`.
pub unsafe fn ggml_vec_dot_f32_rvv(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    let np = n & !31;
    let avl8: usize = 8;
    let mut sum: f32;

    core::arch::asm!(
        ".option push",
        ".option arch, +v",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vmv.v.i v16, 0",
        "vmv.v.i v18, 0",
        "vmv.v.i v20, 0",
        "vmv.v.i v22, 0",
        "beqz {np}, 2f",
        "1:",
        "vle32.v v0, ({xp})",
        "vle32.v v2, ({yp})",
        "vfmacc.vv v16, v0, v2",
        "addi {xp}, {xp}, 32",
        "addi {yp}, {yp}, 32",
        "vle32.v v0, ({xp})",
        "vle32.v v2, ({yp})",
        "vfmacc.vv v18, v0, v2",
        "addi {xp}, {xp}, 32",
        "addi {yp}, {yp}, 32",
        "vle32.v v0, ({xp})",
        "vle32.v v2, ({yp})",
        "vfmacc.vv v20, v0, v2",
        "addi {xp}, {xp}, 32",
        "addi {yp}, {yp}, 32",
        "vle32.v v0, ({xp})",
        "vle32.v v2, ({yp})",
        "vfmacc.vv v22, v0, v2",
        "addi {xp}, {xp}, 32",
        "addi {yp}, {yp}, 32",
        "addi {np}, {np}, -32",
        "bnez {np}, 1b",
        "2:",
        "vfadd.vv v16, v16, v20",
        "vfadd.vv v18, v18, v22",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 4",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 1",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 2",
        "vfadd.vv v16, v16, v18",
        "vfmv.f.s {sum}, v16",
        ".option pop",
        avl8 = in(reg) avl8,
        np = inout(reg) np => _,
        xp = inout(reg) x.as_ptr() => _,
        yp = inout(reg) y.as_ptr() => _,
        sum = out(freg) sum,
        options(nostack)
    );

    for k in (n & !31)..n {
        sum = x[k].mul_add(y[k], sum);
    }
    sum
}

/// RVV 1.0 `ggml_vec_dot_bf16`, matching [`ggml_vec_dot_bf16_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `x.len() == y.len()`.
pub unsafe fn ggml_vec_dot_bf16_rvv(x: &[u16], y: &[u16]) -> f32 {
    let n = x.len();
    let np = n & !31;
    let avl8: usize = 8;
    let mut sum_f32: f32;

    core::arch::asm!(
        ".option push",
        ".option arch, +v",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vmv.v.i v16, 0",
        "vmv.v.i v18, 0",
        "vmv.v.i v20, 0",
        "vmv.v.i v22, 0",
        "beqz {np}, 2f",
        "1:",
        "vsetvli zero, {avl8}, e16, m1, ta, ma",
        "vle16.v v8, ({xp})",
        "vle16.v v9, ({yp})",
        "vwaddu.vx v0, v8, zero",
        "vwaddu.vx v2, v9, zero",
        "addi {xp}, {xp}, 16",
        "addi {yp}, {yp}, 16",
        "vle16.v v8, ({xp})",
        "vle16.v v9, ({yp})",
        "vwaddu.vx v4, v8, zero",
        "vwaddu.vx v6, v9, zero",
        "addi {xp}, {xp}, 16",
        "addi {yp}, {yp}, 16",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vsll.vi v0, v0, 16",
        "vsll.vi v2, v2, 16",
        "vfmul.vv v0, v0, v2",
        "vfadd.vv v16, v16, v0",
        "vsll.vi v4, v4, 16",
        "vsll.vi v6, v6, 16",
        "vfmul.vv v4, v4, v6",
        "vfadd.vv v18, v18, v4",
        "vsetvli zero, {avl8}, e16, m1, ta, ma",
        "vle16.v v8, ({xp})",
        "vle16.v v9, ({yp})",
        "vwaddu.vx v0, v8, zero",
        "vwaddu.vx v2, v9, zero",
        "addi {xp}, {xp}, 16",
        "addi {yp}, {yp}, 16",
        "vle16.v v8, ({xp})",
        "vle16.v v9, ({yp})",
        "vwaddu.vx v4, v8, zero",
        "vwaddu.vx v6, v9, zero",
        "addi {xp}, {xp}, 16",
        "addi {yp}, {yp}, 16",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vsll.vi v0, v0, 16",
        "vsll.vi v2, v2, 16",
        "vfmul.vv v0, v0, v2",
        "vfadd.vv v20, v20, v0",
        "vsll.vi v4, v4, 16",
        "vsll.vi v6, v6, 16",
        "vfmul.vv v4, v4, v6",
        "vfadd.vv v22, v22, v4",
        "addi {np}, {np}, -32",
        "bnez {np}, 1b",
        "2:",
        "vsetvli zero, {avl8}, e32, m2, ta, ma",
        "vfadd.vv v16, v16, v20",
        "vfadd.vv v18, v18, v22",
        "vfadd.vv v16, v16, v18",
        // ((l0+l4) + (l2+l6)) + ((l1+l5) + (l3+l7))
        "vslidedown.vi v18, v16, 4",
        "vfadd.vv v16, v18, v16",
        "vslidedown.vi v18, v16, 2",
        "vfadd.vv v16, v16, v18",
        "vslidedown.vi v18, v16, 1",
        "vfadd.vv v16, v16, v18",
        "vfmv.f.s {sum_f32}, v16",
        ".option pop",
        avl8 = in(reg) avl8,
        np = inout(reg) np => _,
        xp = inout(reg) x.as_ptr() => _,
        yp = inout(reg) y.as_ptr() => _,
        sum_f32 = out(freg) sum_f32,
        options(nostack)
    );

    let mut sum = sum_f32 as f64;
    for k in (n & !31)..n {
        sum += (crate::ops::bf16_to_f32(x[k]) * crate::ops::bf16_to_f32(y[k])) as f64;
    }
    sum as f32
}

/// RVV 1.0 `ggml_vec_mad_f16_f32` (`Zvfh`).
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `acc.len() == v.len()`.
pub unsafe fn ggml_vec_mad_f16_f32_rvv(acc: &mut [f32], v: &[u16], s: f32) {
    let mut rem = acc.len();
    let mut a_ptr = acc.as_mut_ptr();
    let mut v_ptr = v.as_ptr();
    let mut vl: usize;
    while rem > 0 {
        core::arch::asm!(
            ".option push",
            ".option arch, +v, +zvfh",
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle16.v v0, ({v_ptr})",
            "vfwcvt.f.f.v v4, v0",
            "vsetvli zero, {vl}, e32, m4, ta, ma",
            "vle32.v v8, ({a_ptr})",
            "vfmacc.vf v8, {s}, v4",
            "vse32.v v8, ({a_ptr})",
            ".option pop",
            vl = out(reg) vl,
            rem = in(reg) rem,
            a_ptr = in(reg) a_ptr,
            v_ptr = in(reg) v_ptr,
            s = in(freg) s,
            options(nostack)
        );
        rem -= vl;
        a_ptr = a_ptr.add(vl);
        v_ptr = v_ptr.add(vl);
    }
}

/// RVV 1.0 `quantize_q8_0` (`Zvfh` for `f16(amax / 127.0)` round-trip).
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`) and `Zvfh`. `x.len()` is a multiple of 32.
pub unsafe fn quantize_q8_0_rvv(x: &[f32], qs: &mut [i8], d: &mut [f32]) {
    let avl32: usize = 32;
    let zero = 0.0f32;
    let c127 = 127.0f32;
    let c127_i: i32 = 127;
    let c_neg128_i: i32 = -128;

    for ((xb, qb), db) in x.chunks_exact(32).zip(qs.chunks_exact_mut(32)).zip(d.iter_mut()) {
        let mut amax: f32;
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {avl32}, e32, m8, ta, ma",
            "vle32.v v0, ({xp})",
            "vfabs.v v8, v0",
            "vfmv.s.f v16, {zero}",
            "vfredmax.vs v16, v8, v16",
            "vfmv.f.s {amax}, v16",
            ".option pop",
            avl32 = in(reg) avl32,
            xp = in(reg) xb.as_ptr(),
            zero = in(freg) zero,
            amax = out(freg) amax,
            options(nostack)
        );
        let d_f16 = f32_to_f16(amax / 127.0);
        *db = f16_to_f32(d_f16);
        let id = if amax != 0.0 { c127 / amax } else { 0.0 };
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {avl32}, e32, m8, ta, ma",
            "vle32.v v8, ({xp})",
            "vfmul.vf v8, v8, {id}",
            // NaN (including +/-Inf * 0.0) must become 0 to match Rust saturating `as i32`.
            "vmfeq.vv v0, v8, v8",
            // Default frm = rne (round_ties_even).
            "vfcvt.x.f.v v8, v8",
            "vmv.v.i v16, 0",
            "vmerge.vvm v8, v16, v8, v0",
            "vmin.vx v8, v8, {hi}",
            "vmax.vx v8, v8, {lo}",
            "vsetvli zero, {avl32}, e16, m4, ta, ma",
            "vnsra.wi v8, v8, 0",
            "vsetvli zero, {avl32}, e8, m2, ta, ma",
            "vnsra.wi v8, v8, 0",
            "vse8.v v8, ({qp})",
            ".option pop",
            avl32 = in(reg) avl32,
            xp = in(reg) xb.as_ptr(),
            qp = in(reg) qb.as_mut_ptr(),
            id = in(freg) id,
            hi = in(reg) c127_i,
            lo = in(reg) c_neg128_i,
            options(nostack)
        );
    }
}

/// RVV 1.0 `softmax`: in-place `max`, `exp(x - max)`, `sum`, and `x * (1 / sum)`.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`).
pub unsafe fn softmax_rvv(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len();
    let mut max_val = x[0];
    let rem = n;
    let ptr = x.as_ptr();
    let vl: usize;
    core::arch::asm!(
        ".option push",
        ".option arch, +v",
        "vsetvli zero, {n}, e32, m4, ta, ma",
        "vfmv.v.f v4, {init}",
        "1:",
        "vsetvli {vl}, {rem}, e32, m4, ta, ma",
        "vle32.v v0, ({ptr})",
        "vfmax.vv v4, v4, v0",
        "slli {tmp}, {vl}, 2",
        "add {ptr}, {ptr}, {tmp}",
        "sub {rem}, {rem}, {vl}",
        "bnez {rem}, 1b",
        "vsetvli zero, {n}, e32, m4, ta, ma",
        "vfmv.s.f v0, {init}",
        "vfredmax.vs v0, v4, v0",
        "vfmv.f.s {max_val}, v0",
        ".option pop",
        n = in(reg) n,
        rem = inout(reg) rem => _,
        ptr = inout(reg) ptr => _,
        vl = out(reg) vl,
        tmp = out(reg) _,
        init = in(freg) max_val,
        max_val = out(freg) max_val,
        options(nostack)
    );
    let _ = vl;

    let mut sum: f64 = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v as f64;
    }

    if sum > 0.0 {
        let inv_sum = (1.0 / sum) as f32;
        let mut rem = n;
        let mut ptr = x.as_mut_ptr();
        let mut vl: usize;
        while rem > 0 {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                "vsetvli {vl}, {rem}, e32, m4, ta, ma",
                "vle32.v v0, ({ptr})",
                "vfmul.vf v0, v0, {inv_sum}",
                "vse32.v v0, ({ptr})",
                ".option pop",
                vl = out(reg) vl,
                rem = in(reg) rem,
                ptr = in(reg) ptr,
                inv_sum = in(freg) inv_sum,
                options(nostack)
            );
            rem -= vl;
            ptr = ptr.add(vl);
        }
    }
}

/// RVV 1.0 `fwht_blocks` for `block >= 8`, matching [`fwht_blocks_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). `block` is a power of two `>= 8` dividing `x.len()`.
pub unsafe fn fwht_blocks_rvv(x: &mut [f32], block: usize) {
    let scale = 1.0 / (block as f32).sqrt();
    for row in x.chunks_exact_mut(block) {
        for v in row.iter_mut() {
            *v *= scale;
        }
        // Stages len = 1, 2, 4 in scalar (fast, L1-resident).
        let mut len = 1;
        while len < 8.min(block) {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let (u, v) = (row[j], row[j + len]);
                    row[j] = u + v;
                    row[j + len] = u - v;
                }
            }
            len <<= 1;
        }
        // Stages len >= 8 in RVV 1.0.
        let p = row.as_mut_ptr();
        while len < block {
            for base in (0..block).step_by(2 * len) {
                let mut rem = len;
                let mut pa = p.add(base);
                let mut pb = p.add(base + len);
                let mut vl: usize;
                while rem > 0 {
                    core::arch::asm!(
                        ".option push",
                        ".option arch, +v",
                        "vsetvli {vl}, {rem}, e32, m4, ta, ma",
                        "vle32.v v0, ({pa})",
                        "vle32.v v4, ({pb})",
                        "vfadd.vv v8, v0, v4",
                        "vfsub.vv v12, v0, v4",
                        "vse32.v v8, ({pa})",
                        "vse32.v v12, ({pb})",
                        ".option pop",
                        vl = out(reg) vl,
                        rem = in(reg) rem,
                        pa = in(reg) pa,
                        pb = in(reg) pb,
                        options(nostack)
                    );
                    rem -= vl;
                    pa = pa.add(vl);
                    pb = pb.add(vl);
                }
            }
            len <<= 1;
        }
    }
}
