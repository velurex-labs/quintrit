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

/// Returns the hardware vector register length in bytes (`vlenb`, e.g. 16 for VLEN=128, 32 for VLEN=256),
/// or 0 if RVV is not supported.
#[inline]
pub fn vlenb() -> usize {
    if !rvv_supported() {
        return 0;
    }
    #[cfg(target_os = "linux")]
    {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static VLENB: AtomicUsize = AtomicUsize::new(0);
        let cached = VLENB.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        let v: usize;
        // SAFETY: `rvv_supported()` is true, so `vlenb` CSR is valid.
        unsafe {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                "csrr {v}, vlenb",
                ".option pop",
                v = out(reg) v,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        VLENB.store(v, Ordering::Relaxed);
        v
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Returns `true` if the CPU supports RVV 1.0 (`V`, `VLEN >= 128`) and the vector FP16 extension (`Zvfh`).
#[inline]
pub fn zvfh_supported() -> bool {
    if !rvv_supported() {
        return false;
    }
    if cfg!(target_feature = "zvfh") {
        return true;
    }
    use core::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = detect_zvfh();
            STATE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

#[cfg(target_os = "linux")]
fn detect_zvfh() -> bool {
    #[repr(C)]
    struct RiscvHwprobe {
        key: i64,
        value: u64,
    }
    const NR_RISCV_HWPROBE: core::ffi::c_long = 258;
    const RISCV_HWPROBE_KEY_IMA_EXT_0: i64 = 4;
    const RISCV_HWPROBE_EXT_ZVFH: u64 = 1 << 30;
    unsafe extern "C" {
        fn syscall(number: core::ffi::c_long, ...) -> core::ffi::c_long;
    }
    let mut pair = RiscvHwprobe {
        key: RISCV_HWPROBE_KEY_IMA_EXT_0,
        value: 0,
    };
    // SAFETY: `riscv_hwprobe` writes into `pair` for `pair_count = 1` with `cpusetsize = 0, cpus = NULL, flags = 0`.
    let rc = unsafe { syscall(NR_RISCV_HWPROBE, &mut pair as *mut RiscvHwprobe, 1usize, 0usize, 0usize, 0u32) };
    rc == 0 && (pair.value & RISCV_HWPROBE_EXT_ZVFH) != 0
}

#[cfg(not(target_os = "linux"))]
fn detect_zvfh() -> bool {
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

    macro_rules! run_lut32 {
        ($m8:literal, $m16:literal, $m32:literal) => {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                concat!("vsetvli zero, {avl32}, e32, ", $m32, ", ta, ma"),
                "vmv.v.i v24, 0",
                "beqz {rem}, 3f",
                "1:",
                "li {chunk}, 32",
                "bltu {chunk}, {rem}, 2f",
                "mv {chunk}, {rem}",
                "2:",
                "sub {rem}, {rem}, {chunk}",
                concat!("vsetvli zero, {avl32}, e16, ", $m16, ", ta, ma"),
                "vmv.v.i v16, 0",
                concat!("vsetvli zero, {avl32}, e8, ", $m8, ", ta, ma"),
                "4:",
                "vle8.v v0, ({w_ptr})",
                "addi {lut16}, {lut_ptr}, 16",
                "vsrl.vi v2, v0, 2",
                "vsrl.vi v6, v0, 5",
                "vadd.vv v2, v2, v6",
                "vadd.vi v2, v2, 1",
                "vsrl.vi v2, v2, 3",
                "vmv.v.v v4, v0",
                "vnmsac.vx v4, {c28}, v2",
                "vle8.v v8, ({lut_ptr})",
                "vle8.v v10, ({lut16})",
                "vrgather.vv v12, v8, v2",
                "vrgather.vv v14, v10, v4",
                "vwadd.wv v16, v16, v12",
                "vwadd.wv v16, v16, v14",
                "add {w_ptr}, {w_ptr}, {stride_w}",
                "add {lut_ptr}, {lut_ptr}, {stride_lut}",
                "addi {chunk}, {chunk}, -1",
                "bnez {chunk}, 4b",
                concat!("vsetvli zero, {avl32}, e16, ", $m16, ", ta, ma"),
                "vwadd.wv v24, v24, v16",
                "bnez {rem}, 1b",
                "3:",
                concat!("vsetvli zero, {avl32}, e32, ", $m32, ", ta, ma"),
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
            )
        };
    }

    if vlenb() >= 32 {
        run_lut32!("m1", "m2", "m4");
    } else {
        run_lut32!("m2", "m4", "m8");
    }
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

    macro_rules! run_lut32_wide {
        ($m8:literal, $m16:literal, $m32:literal) => {
            core::arch::asm!(
                ".option push",
                ".option arch, +v",
                concat!("vsetvli zero, {avl32}, e32, ", $m32, ", ta, ma"),
                "vmv.v.i v24, 0",
                "beqz {rem}, 3f",
                "1:",
                "li {chunk}, 32",
                "bltu {chunk}, {rem}, 2f",
                "mv {chunk}, {rem}",
                "2:",
                "sub {rem}, {rem}, {chunk}",
                concat!("vsetvli zero, {avl32}, e16, ", $m16, ", ta, ma"),
                "vmv.v.i v16, 0",
                "vmv.v.i v20, 0",
                concat!("vsetvli zero, {avl32}, e8, ", $m8, ", ta, ma"),
                "4:",
                "vle8.v v0, ({w_ptr})",
                "addi {tmp16}, {lo_ptr}, 16",
                "vsrl.vi v2, v0, 2",
                "vsrl.vi v6, v0, 5",
                "vadd.vv v2, v2, v6",
                "vadd.vi v2, v2, 1",
                "vsrl.vi v2, v2, 3",
                "vmv.v.v v4, v0",
                "vnmsac.vx v4, {c28}, v2",
                "vle8.v v8, ({lo_ptr})",
                "vle8.v v10, ({tmp16})",
                "vrgather.vv v12, v8, v2",
                "vrgather.vv v14, v10, v4",
                "vadd.vv v12, v12, v14",
                "vwadd.wv v16, v16, v12",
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
                concat!("vsetvli zero, {avl32}, e16, ", $m16, ", ta, ma"),
                "vsll.vi v20, v20, 4",
                "vadd.vv v16, v16, v20",
                "vwadd.wv v24, v24, v16",
                "bnez {rem}, 1b",
                "3:",
                concat!("vsetvli zero, {avl32}, e32, ", $m32, ", ta, ma"),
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
            )
        };
    }

    if vlenb() >= 32 {
        run_lut32_wide!("m1", "m2", "m4");
    } else {
        run_lut32_wide!("m2", "m4", "m8");
    }
}
