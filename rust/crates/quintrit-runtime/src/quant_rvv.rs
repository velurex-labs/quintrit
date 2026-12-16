#![allow(unsafe_op_in_unsafe_fn)]

//! # RISC-V Vector (RVV 1.0) Quantized Dot Products
//!
//! Vector-length-agnostic (`VLEN >= 128`) implementations of `dot_q8_0`, `dot_q4_0_q8_0`,
//! and `dot_q6_k_q8_k`, preserving the exact 8-lane `i32` reduction and `hsum_float_8`
//! order of the AVX2/NEON/scalar definitions.

use crate::quant::{QK_8_0, QK_K, hsum_float_8};

/// RVV 1.0 `dot_q8_0`, matching [`crate::quant::dot_q8_0_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). Slice lengths must match `dot_q8_0` invariants.
pub unsafe fn dot_q8_0_rvv(w: &[i8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    let nb = w.len() / QK_8_0;
    let avl32: usize = 32;
    let avl16: usize = 16;
    let avl8: usize = 8;
    let c32: usize = 32;
    let mut acc = [0.0f32; 8];

    if nb > 0 {
        let wp = w.as_ptr();
        let ap = a.as_ptr();
        let wdp = wd.as_ptr();
        let adp = ad.as_ptr();
        let rem = nb;
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vmv.v.i v16, 0",
            "1:",
            "flw {dw}, 0({wdp})",
            "flw {da}, 0({adp})",
            "fmul.s {d}, {dw}, {da}",
            "vsetvli zero, {avl32}, e8, m2, ta, ma",
            "vle8.v v0, ({wp})",
            "vle8.v v2, ({ap})",
            "vwmul.vv v4, v0, v2",
            // Pairwise sum 32x i16 -> 16x i32 in v8..v11.
            "vsetvli zero, {avl16}, e32, m4, ta, ma",
            "vsll.vi v8, v4, 16",
            "vsra.vi v8, v8, 16",
            "vsra.vi v12, v4, 16",
            "vadd.vv v8, v8, v12",
            // Pairwise sum 16x i32 -> 8x i32 in v12..v13.
            "vsetvli zero, {avl8}, e64, m4, ta, ma",
            "vsrl.vx v12, v8, {c32}",
            "vadd.vv v8, v8, v12",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vnsra.wi v12, v8, 0",
            "vfcvt.f.x.v v12, v12",
            "vfmacc.vf v16, {d}, v12",
            "addi {wp}, {wp}, 32",
            "addi {ap}, {ap}, 32",
            "addi {wdp}, {wdp}, 4",
            "addi {adp}, {adp}, 4",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 1b",
            "vse32.v v16, ({acc_ptr})",
            ".option pop",
            avl32 = in(reg) avl32,
            avl16 = in(reg) avl16,
            avl8 = in(reg) avl8,
            c32 = in(reg) c32,
            wp = inout(reg) wp => _,
            ap = inout(reg) ap => _,
            wdp = inout(reg) wdp => _,
            adp = inout(reg) adp => _,
            rem = inout(reg) rem => _,
            acc_ptr = in(reg) acc.as_mut_ptr(),
            dw = out(freg) _,
            da = out(freg) _,
            d = out(freg) _,
            options(nostack)
        );
    }
    hsum_float_8(&acc)
}

/// RVV 1.0 `dot_q4_0_q8_0`, matching [`crate::quant::dot_q4_0_q8_0_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). Slice lengths must match `dot_q4_0_q8_0` invariants.
pub unsafe fn dot_q4_0_q8_0_rvv(w: &[u8], wd: &[f32], a: &[i8], ad: &[f32]) -> f32 {
    let nb = a.len() / QK_8_0;
    let avl16: usize = 16;
    let avl8: usize = 8;
    let avl4: usize = 4;
    let c32: usize = 32;
    let mut acc = [0.0f32; 8];

    if nb > 0 {
        let wp = w.as_ptr();
        let ap = a.as_ptr();
        let wdp = wd.as_ptr();
        let adp = ad.as_ptr();
        let rem = nb;
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {avl4}, e32, m1, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v17, 0",
            "1:",
            "flw {dw}, 0({wdp})",
            "flw {da}, 0({adp})",
            "fmul.s {d}, {dw}, {da}",
            // Load 16 nibble bytes -> lo (v2) and hi (v3), subtract 8.
            "vsetvli zero, {avl16}, e8, m1, ta, ma",
            "vle8.v v0, ({wp})",
            "vand.vi v2, v0, 15",
            "vsrl.vi v3, v0, 4",
            "vadd.vi v2, v2, -8",
            "vadd.vi v3, v3, -8",
            "vle8.v v0, ({ap})",
            "addi {ap}, {ap}, 16",
            "vle8.v v1, ({ap})",
            "addi {ap}, {ap}, 16",
            // lo: 16x i8*i8 -> 16x i16 (v4..v5) -> 8x i32 (v8..v9) -> 4x i32 (v12)
            "vwmul.vv v4, v2, v0",
            "vwmul.vv v6, v3, v1",
            "vsetvli zero, {avl8}, e32, m2, ta, ma",
            "vsll.vi v8, v4, 16",
            "vsra.vi v8, v8, 16",
            "vsra.vi v10, v4, 16",
            "vadd.vv v8, v8, v10",
            "vsll.vi v12, v6, 16",
            "vsra.vi v12, v12, 16",
            "vsra.vi v14, v6, 16",
            "vadd.vv v12, v12, v14",
            // 8x i32 -> 4x i32 via e64, m2
            "vsetvli zero, {avl4}, e64, m2, ta, ma",
            "vsrl.vx v10, v8, {c32}",
            "vadd.vv v8, v8, v10",
            "vsrl.vx v14, v12, {c32}",
            "vadd.vv v12, v12, v14",
            "vsetvli zero, {avl4}, e32, m1, ta, ma",
            "vnsra.wi v8, v8, 0",
            "vnsra.wi v12, v12, 0",
            "vfcvt.f.x.v v8, v8",
            "vfcvt.f.x.v v12, v12",
            "vfmacc.vf v16, {d}, v8",
            "vfmacc.vf v17, {d}, v12",
            "addi {wp}, {wp}, 16",
            "addi {wdp}, {wdp}, 4",
            "addi {adp}, {adp}, 4",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 1b",
            "vse32.v v16, ({acc_lo})",
            "vse32.v v17, ({acc_hi})",
            ".option pop",
            avl16 = in(reg) avl16,
            avl8 = in(reg) avl8,
            avl4 = in(reg) avl4,
            c32 = in(reg) c32,
            wp = inout(reg) wp => _,
            ap = inout(reg) ap => _,
            wdp = inout(reg) wdp => _,
            adp = inout(reg) adp => _,
            rem = inout(reg) rem => _,
            acc_lo = in(reg) acc.as_mut_ptr(),
            acc_hi = in(reg) acc.as_mut_ptr().add(4),
            dw = out(freg) _,
            da = out(freg) _,
            d = out(freg) _,
            options(nostack)
        );
    }
    hsum_float_8(&acc)
}

/// RVV 1.0 `dot_q6_k_q8_k`, matching [`crate::quant::dot_q6_k_q8_k_scalar`] bit-for-bit.
///
/// # Safety
/// The CPU must support RVV 1.0 (`VLEN >= 128`). Slice lengths must match `dot_q6_k_q8_k` invariants.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dot_q6_k_q8_k_rvv(
    w_ql: &[u8],
    w_qh: &[u8],
    w_scales: &[i8],
    w_d: &[f32],
    a_qs: &[i8],
    a_bsums: &[i16],
    a_d: &[f32],
) -> f32 {
    let nb = w_d.len();
    let avl32: usize = 32;
    let avl16: usize = 16;
    let avl8: usize = 8;
    let c32: usize = 32;
    let mut acc = [0.0f32; 8];

    for i in 0..nb {
        let d = a_d[i] * w_d[i];
        let ql_b = &w_ql[i * 128..(i + 1) * 128];
        let qh_b = &w_qh[i * 64..(i + 1) * 64];
        let sc_b = &w_scales[i * 16..(i + 1) * 16];
        let q8_b = &a_qs[i * QK_K..(i + 1) * QK_K];
        let bs_b = &a_bsums[i * 16..(i + 1) * 16];

        let mut sumi = [0i32; 8];
        for j in 0..2 {
            let ql = ql_b.as_ptr().add(j * 64);
            let qh = qh_b.as_ptr().add(j * 32);
            let q8 = q8_b.as_ptr().add(j * 128);
            let is_base = j * 8;

            let mut p0 = [0i32; 8];
            let mut p1 = [0i32; 8];
            let mut p2 = [0i32; 8];
            let mut p3 = [0i32; 8];
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                // Load ql[0..32] (v0), ql[32..64] (v2), qh[0..32] (v4).
                "vsetvli zero, {avl32}, e8, m2, ta, ma",
                "vle8.v v0, ({ql0})",
                "vle8.v v2, ({ql32})",
                "vle8.v v4, ({qh})",
                // Group 0: (ql0 & 15) | ((qh & 3) << 4)
                "vand.vi v6, v0, 15",
                "vand.vi v8, v4, 3",
                "vsll.vi v8, v8, 4",
                "vor.vv v6, v6, v8",
                "vle8.v v10, ({q8_0})",
                "vwmul.vv v12, v6, v10",
                "vsetvli zero, {avl16}, e32, m4, ta, ma",
                "vsll.vi v16, v12, 16",
                "vsra.vi v16, v16, 16",
                "vsra.vi v20, v12, 16",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e64, m4, ta, ma",
                "vsrl.vx v20, v16, {c32}",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e32, m2, ta, ma",
                "vnsra.wi v20, v16, 0",
                "vse32.v v20, ({p0})",
                // Group 1: (ql32 & 15) | (((qh >> 2) & 3) << 4)
                "vsetvli zero, {avl32}, e8, m2, ta, ma",
                "vand.vi v6, v2, 15",
                "vsrl.vi v8, v4, 2",
                "vand.vi v8, v8, 3",
                "vsll.vi v8, v8, 4",
                "vor.vv v6, v6, v8",
                "vle8.v v10, ({q8_32})",
                "vwmul.vv v12, v6, v10",
                "vsetvli zero, {avl16}, e32, m4, ta, ma",
                "vsll.vi v16, v12, 16",
                "vsra.vi v16, v16, 16",
                "vsra.vi v20, v12, 16",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e64, m4, ta, ma",
                "vsrl.vx v20, v16, {c32}",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e32, m2, ta, ma",
                "vnsra.wi v20, v16, 0",
                "vse32.v v20, ({p1})",
                // Group 2: (ql0 >> 4) | (((qh >> 4) & 3) << 4)
                "vsetvli zero, {avl32}, e8, m2, ta, ma",
                "vsrl.vi v6, v0, 4",
                "vsrl.vi v8, v4, 4",
                "vand.vi v8, v8, 3",
                "vsll.vi v8, v8, 4",
                "vor.vv v6, v6, v8",
                "vle8.v v10, ({q8_64})",
                "vwmul.vv v12, v6, v10",
                "vsetvli zero, {avl16}, e32, m4, ta, ma",
                "vsll.vi v16, v12, 16",
                "vsra.vi v16, v16, 16",
                "vsra.vi v20, v12, 16",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e64, m4, ta, ma",
                "vsrl.vx v20, v16, {c32}",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e32, m2, ta, ma",
                "vnsra.wi v20, v16, 0",
                "vse32.v v20, ({p2})",
                // Group 3: (ql32 >> 4) | (((qh >> 6) & 3) << 4)
                "vsetvli zero, {avl32}, e8, m2, ta, ma",
                "vsrl.vi v6, v2, 4",
                "vsrl.vi v8, v4, 6",
                "vsll.vi v8, v8, 4",
                "vor.vv v6, v6, v8",
                "vle8.v v10, ({q8_96})",
                "vwmul.vv v12, v6, v10",
                "vsetvli zero, {avl16}, e32, m4, ta, ma",
                "vsll.vi v16, v12, 16",
                "vsra.vi v16, v16, 16",
                "vsra.vi v20, v12, 16",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e64, m4, ta, ma",
                "vsrl.vx v20, v16, {c32}",
                "vadd.vv v16, v16, v20",
                "vsetvli zero, {avl8}, e32, m2, ta, ma",
                "vnsra.wi v20, v16, 0",
                "vse32.v v20, ({p3})",
                ".option pop",
                avl32 = in(reg) avl32,
                avl16 = in(reg) avl16,
                avl8 = in(reg) avl8,
                c32 = in(reg) c32,
                ql0 = in(reg) ql,
                ql32 = in(reg) ql.add(32),
                qh = in(reg) qh,
                q8_0 = in(reg) q8,
                q8_32 = in(reg) q8.add(32),
                q8_64 = in(reg) q8.add(64),
                q8_96 = in(reg) q8.add(96),
                p0 = in(reg) p0.as_mut_ptr(),
                p1 = in(reg) p1.as_mut_ptr(),
                p2 = in(reg) p2.as_mut_ptr(),
                p3 = in(reg) p3.as_mut_ptr(),
                options(nostack)
            );

            for l in 0..8 {
                let s0 = sc_b[is_base + (l / 4)] as i32;
                let s1 = sc_b[is_base + 2 + (l / 4)] as i32;
                let s2 = sc_b[is_base + 4 + (l / 4)] as i32;
                let s3 = sc_b[is_base + 6 + (l / 4)] as i32;
                sumi[l] += p0[l] * s0 + p1[l] * s1 + p2[l] * s2 + p3[l] * s3;
            }
        }

        for l in 0..8 {
            let sub = ((bs_b[2 * l] as i32 * sc_b[2 * l] as i32)
                + (bs_b[2 * l + 1] as i32 * sc_b[2 * l + 1] as i32))
                << 5;
            sumi[l] -= sub;
            acc[l] = d.mul_add(sumi[l] as f32, acc[l]);
        }
    }
    hsum_float_8(&acc)
}
