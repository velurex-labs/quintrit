#![allow(unsafe_op_in_unsafe_fn)]

//! # 32-Row Tiled 2-Table Activation-LUT GEMV RISC-V Vector (RVV 1.0) Kernels
//!
//! Evaluates 32-row blocks of velurex-encoded ternary weights (5 trits per byte) against
//! precomputed 2-table activation LUTs (`tbl_34` and `tbl_012`) using vector-length-agnostic
//! RVV 1.0 instructions (`VLEN >= 128`).

use crate::lut::{MAP_012, MAP_34};
use crate::pack::column_activation_index;

/// Returns `true` if the CPU supports the RISC-V Vector extension (`V`, RVV 1.0) with `VLEN >= 128`.
#[inline]
pub fn rvv_supported() -> bool {
    if cfg!(target_feature = "v") {
        return true;
    }
    use core::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = detect_rvv();
            STATE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

#[cfg(target_os = "linux")]
fn detect_rvv() -> bool {
    const AT_HWCAP: usize = 16;
    const HWCAP_ISA_V: usize = 1 << (b'V' - b'A');
    unsafe extern "C" {
        fn getauxval(type_: usize) -> usize;
    }
    // SAFETY: `getauxval` is a standard libc query returning 0 if unavailable.
    if (unsafe { getauxval(AT_HWCAP) } & HWCAP_ISA_V) == 0 {
        return false;
    }
    let vlenb: usize;
    // SAFETY: `HWCAP_ISA_V` is set, so the `vlenb` CSR (vector register length in bytes) is valid.
    unsafe {
        core::arch::asm!(
            ".option push",
            ".option arch, +v",
            "csrr {vlenb}, vlenb",
            ".option pop",
            vlenb = out(reg) vlenb,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    vlenb >= 16
}

#[cfg(not(target_os = "linux"))]
fn detect_rvv() -> bool {
    false
}

/// Builds the 2-table QLUT layout (`tbl_34` + `tbl_012_lo` + `tbl_012_hi`) used by the RVV kernels.
///
/// Matches the 64-byte-per-column memory layout of the NEON 2-table builder so that
/// `tbl_34` sits at `base + 0..16`, `tbl_012` at `base + 16..48`, zero padding at `base + 48..64`,
/// and `a2` at `a2_offset + c`.
pub(crate) fn build_activation_lut_2table(
    activations: &[i8],
    cols: usize,
    bytes_per_row: usize,
    a2_offset: usize,
    qlut: &mut [i8],
) {
    for c in 0..bytes_per_row {
        let get_act = |p: usize| -> i16 {
            let idx = column_activation_index(cols, c, p);
            if idx < cols { activations[idx] as i16 } else { 0 }
        };

        let a0 = get_act(0);
        let a1 = get_act(1);
        let a2 = get_act(2);
        let a3 = get_act(3);
        let a4 = get_act(4);

        let base = c * 64;

        for s in 0..16 {
            let (t3, t4) = MAP_34[s];
            let val = t3 as i16 * a3 + t4 as i16 * a4;
            qlut[base + s] = val.clamp(-128, 127) as i8;
        }

        for s in 0..32 {
            let (t0, t1, t2) = MAP_012[s];
            let val = t0 as i16 * a0 + t1 as i16 * a1 + t2 as i16 * a2;
            qlut[base + 16 + s] = val.clamp(-128, 127) as i8;
        }

        qlut[base + 48..base + 64].fill(0);
        qlut[a2_offset + c] = a2 as i8;
    }
}

/// Evaluates a 32-row block of tiled weights against a single 2-table QLUT using RVV 1.0 (`VLEN >= 128`).
///
/// Accumulates `p34` and `p012` separately into `i16` over chunks of up to 32 columns before
/// widening into `i32` so arbitrary clamping-safe activations never overflow `i8` or `i16`.
///
/// # Safety
/// - The CPU must support RVV 1.0 (`rvv_supported() == true`, `VLEN >= 128`).
/// - `block_weights` must be valid for `32 * bytes_per_row` bytes.
/// - `qlut` must be valid for `bytes_per_row * 64` bytes built by [`build_activation_lut_2table`].
/// - `out_32` must be valid for `32` `f32` elements.
#[inline(never)]
pub unsafe fn gemv_lut_block32_rvv(
    block_weights: *const u8,
    qlut: *const i8,
    bytes_per_row: usize,
    out_32: *mut f32,
) {
    let avl32: usize = 32;
    let c28: usize = 28;
    let stride_w: usize = 32;
    let stride_lut: usize = 64;

    core::arch::asm!(
        ".option push",
        ".option arch, +v",
        // Zero 32x i32 row accumulators in v24..v31 (m8).
        "vsetvli zero, {avl32}, e32, m8, ta, ma",
        "vmv.v.i v24, 0",
        "beqz {rem}, 3f",
        "1:",
        // chunk = min(rem, 32)
        "li {chunk}, 32",
        "bltu {chunk}, {rem}, 2f",
        "mv {chunk}, {rem}",
        "2:",
        "sub {rem}, {rem}, {chunk}",
        // Zero 32x i16 chunk accumulator in v16..v19 (m4).
        "vsetvli zero, {avl32}, e16, m4, ta, ma",
        "vmv.v.i v16, 0",
        "vsetvli zero, {avl32}, e8, m2, ta, ma",
        "4:",
        "vle8.v v0, ({w_ptr})",
        "addi {lut16}, {lut_ptr}, 16",
        // Decode h34 = (w >> 2 + w >> 5 + 1) >> 3 in 0..=8, r3 = w - 28 * h34 in 0..=26.
        "vsrl.vi v2, v0, 2",
        "vsrl.vi v6, v0, 5",
        "vadd.vv v2, v2, v6",
        "vadd.vi v2, v2, 1",
        "vsrl.vi v2, v2, 3",
        "vmv.v.v v4, v0",
        "vnmsac.vx v4, {c28}, v2",
        // Lookup tbl_34 (16 entries) and tbl_012 (32 entries).
        "vle8.v v8, ({lut_ptr})",
        "vle8.v v10, ({lut16})",
        "vrgather.vv v12, v8, v2",
        "vrgather.vv v14, v10, v4",
        // Widen both signed i8 terms separately into i16 (max 32 * 256 = 8192 < 32767).
        "vwadd.wv v16, v16, v12",
        "vwadd.wv v16, v16, v14",
        "add {w_ptr}, {w_ptr}, {stride_w}",
        "add {lut_ptr}, {lut_ptr}, {stride_lut}",
        "addi {chunk}, {chunk}, -1",
        "bnez {chunk}, 4b",
        // Flush i16 chunk accumulator into i32 row accumulators.
        "vsetvli zero, {avl32}, e16, m4, ta, ma",
        "vwadd.wv v24, v24, v16",
        "bnez {rem}, 1b",
        "3:",
        // Convert 32x i32 to f32 and store.
        "vsetvli zero, {avl32}, e32, m8, ta, ma",
        "vfcvt.f.x.v v24, v24",
        "vse32.v v24, ({out_ptr})",
        ".option pop",
        w_ptr = inout(reg) block_weights => _,
        lut_ptr = inout(reg) qlut => _,
        rem = inout(reg) bytes_per_row => _,
        chunk = out(reg) _,
        lut16 = out(reg) _,
        avl32 = in(reg) avl32,
        c28 = in(reg) c28,
        stride_w = in(reg) stride_w,
        stride_lut = in(reg) stride_lut,
        out_ptr = in(reg) out_32,
        options(nostack)
    );
}

/// Evaluates a 32-row block of tiled weights against split `[lo | hi]` 2-table QLUTs using RVV 1.0 (`VLEN >= 128`).
///
/// Decodes each velurex byte once per column, looks up both `lo` and `hi` tables, widens to `i16`
/// across up to 32-column chunks, combines `lo + 16 * hi`, and accumulates into `i32`.
///
/// # Safety
/// - The CPU must support RVV 1.0 (`rvv_supported() == true`, `VLEN >= 128`).
/// - `block_weights` must be valid for `32 * bytes_per_row` bytes.
/// - `lo_qlut` and `hi_qlut` must each be valid for `bytes_per_row * 64` bytes built by [`build_activation_lut_2table`].
/// - `out_32` must be valid for `32` `f32` elements.
#[inline(never)]
pub unsafe fn gemv_lut_block32_wide_rvv(
    block_weights: *const u8,
    lo_qlut: *const i8,
    hi_qlut: *const i8,
    bytes_per_row: usize,
    out_32: *mut f32,
) {
    let avl32: usize = 32;
    let c28: usize = 28;
    let stride_w: usize = 32;
    let stride_lut: usize = 64;

    core::arch::asm!(
        ".option push",
        ".option arch, +v",
        // Zero 32x i32 row accumulators in v24..v31 (m8).
        "vsetvli zero, {avl32}, e32, m8, ta, ma",
        "vmv.v.i v24, 0",
        "beqz {rem}, 3f",
        "1:",
        // chunk = min(rem, 32)
        "li {chunk}, 32",
        "bltu {chunk}, {rem}, 2f",
        "mv {chunk}, {rem}",
        "2:",
        "sub {rem}, {rem}, {chunk}",
        // Zero lo (v16..v19) and hi (v20..v23) i16 chunk accumulators.
        "vsetvli zero, {avl32}, e16, m4, ta, ma",
        "vmv.v.i v16, 0",
        "vmv.v.i v20, 0",
        "vsetvli zero, {avl32}, e8, m2, ta, ma",
        "4:",
        "vle8.v v0, ({w_ptr})",
        "addi {tmp16}, {lo_ptr}, 16",
        // Decode h34 in 0..=8 and r3 in 0..=26 once for both lo and hi tables.
        "vsrl.vi v2, v0, 2",
        "vsrl.vi v6, v0, 5",
        "vadd.vv v2, v2, v6",
        "vadd.vi v2, v2, 1",
        "vsrl.vi v2, v2, 3",
        "vmv.v.v v4, v0",
        "vnmsac.vx v4, {c28}, v2",
        // lo lookup: |p34 + p012| <= 40 <= 127, exact in i8.
        "vle8.v v8, ({lo_ptr})",
        "vle8.v v10, ({tmp16})",
        "vrgather.vv v12, v8, v2",
        "vrgather.vv v14, v10, v4",
        "vadd.vv v12, v12, v14",
        "vwadd.wv v16, v16, v12",
        // hi lookup: |p34 + p012| <= 40 <= 127, exact in i8.
        "addi {tmp16}, {hi_ptr}, 16",
        "vle8.v v8, ({hi_ptr})",
        "vle8.v v10, ({tmp16})",
        "vrgather.vv v12, v8, v2",
        "vrgather.vv v14, v10, v4",
        "vadd.vv v12, v12, v14",
        "vwadd.wv v20, v20, v12",
        "add {w_ptr}, {w_ptr}, {stride_w}",
        "add {lo_ptr}, {lo_ptr}, {stride_lut}",
        "add {hi_ptr}, {hi_ptr}, {stride_lut}",
        "addi {chunk}, {chunk}, -1",
        "bnez {chunk}, 4b",
        // Flush (lo + 16 * hi) into i32 row accumulators (max 32 * 40 * 17 = 21760 < 32767).
        "vsetvli zero, {avl32}, e16, m4, ta, ma",
        "vsll.vi v20, v20, 4",
        "vadd.vv v16, v16, v20",
        "vwadd.wv v24, v24, v16",
        "bnez {rem}, 1b",
        "3:",
        // Convert 32x i32 to f32 and store.
        "vsetvli zero, {avl32}, e32, m8, ta, ma",
        "vfcvt.f.x.v v24, v24",
        "vse32.v v24, ({out_ptr})",
        ".option pop",
        w_ptr = inout(reg) block_weights => _,
        lo_ptr = inout(reg) lo_qlut => _,
        hi_ptr = inout(reg) hi_qlut => _,
        rem = inout(reg) bytes_per_row => _,
        chunk = out(reg) _,
        tmp16 = out(reg) _,
        avl32 = in(reg) avl32,
        c28 = in(reg) c28,
        stride_w = in(reg) stride_w,
        stride_lut = in(reg) stride_lut,
        out_ptr = in(reg) out_32,
        options(nostack)
    );
}
