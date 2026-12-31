// SpacemiT K3 A100 IME2 2-bit Q2_0 GEMV backend and zero-oversubscription worker pool.
//
// Two packed N32 tile layouts are supported:
//   - K64 (576 B, 2.25 bpw):  [0..256) K0..31, [256..512) K32..63, [512..576) 32 f16 scales.
//   - K128 (1088 B, 2.125 bpw): [0..256) K0..31, [256..512) K32..63, [512..576) 32 f16 scales,
//                               [576..832) K64..95, [832..1088) K96..127.
//
// Weight allocations use 2 MiB aligned buffers with `MADV_HUGEPAGE` because Bianbu defaults to
// `transparent_hugepage = [madvise]`, which otherwise leaves 1+ GiB of weights on 4 KiB pages.
//
// The same TU also provides A100 `vlenb=128` (`e32, m1` = 32 lanes) RVV helpers for single-pass
// `quantize_q8_0` + negative activation sums, RMSNorm, SwiGLU, and register-resident attention so
// non-GEMV work does not starve the 7 spinning pool workers.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

static inline void gemv_q2_0_2bit_n32_ime2_k64(
    const int8_t* __restrict__ a_q,
    const int16_t* __restrict__ a_sum,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ b_data,
    float* __restrict__ c_out,
    size_t n_rows,
    size_t k64_blks) {
    constexpr size_t b_k64_bytes = 576;
    for (size_t n = 0; n < n_rows; n += 32) {
        size_t nblks = std::min<size_t>(n_rows - n, 32);
        const uint8_t* b = b_data + (n / 32) * k64_blks * b_k64_bytes;
        float* c = c_out + n;
        asm volatile(
            "mv t3, %[K64]\n\t"
            "mv t4, %[NBLKS]\n\t"
            "mv s2, %[pA]\n\t"
            "mv s3, %[pASUM]\n\t"
            "mv s4, %[pASC]\n\t"
            "mv s5, %[pB]\n\t"
            "mv s6, %[pC]\n\t"
            "li t1, 0x33\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vmv.v.x v14, t1\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v2, v2, v2\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl2r.v v12, (s5)\n\t"
            ".align 4\n\t"
            "1:\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vand.vv v4, v12, v14\n\t"
            "vsrl.vi v5, v12, 2\n\t"
            "vand.vv v5, v5, v14\n\t"
            "vand.vv v6, v13, v14\n\t"
            "vsrl.vi v7, v13, 2\n\t"
            "vand.vv v7, v7, v14\n\t"
            "addi s7, s5, 256\n\t"
            "vl2r.v v12, (s7)\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v3, (s2)\n\t"
            "lh t2, 0(s3)\n\t"
            "flw f0, 0(s4)\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v24, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v24, v24, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v24, v16, v18, 2\n\t"
            "vpack.vv v26, v20, v22, 2\n\t"
            "vpack.vv v16, v24, v26, 3\n\t"
            "addi s7, s5, 512\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vle16.v v30, (s7)\n\t"
            "vfwcvt.f.f.v v24, v30\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vadd.vx v16, v16, t2\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vfmul.vv v20, v20, v24\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vand.vv v4, v12, v14\n\t"
            "vsrl.vi v5, v12, 2\n\t"
            "vand.vv v5, v5, v14\n\t"
            "vand.vv v6, v13, v14\n\t"
            "vsrl.vi v7, v13, 2\n\t"
            "vand.vv v7, v7, v14\n\t"
            "addi s5, s5, 576\n\t"
            "addi t3, t3, -1\n\t"
            "blez t3, 2f\n\t"
            "vl2r.v v12, (s5)\n\t"
            "2:\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "addi s7, s2, 32\n\t"
            "vle8.v v3, (s7)\n\t"
            "lh t2, 2(s3)\n\t"
            "flw f0, 4(s4)\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v28, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v28, v28, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v26, v16, v18, 2\n\t"
            "vpack.vv v28, v20, v22, 2\n\t"
            "vpack.vv v16, v26, v28, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vadd.vx v16, v16, t2\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vfmul.vv v20, v20, v24\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "addi s2, s2, 64\n\t"
            "addi s3, s3, 4\n\t"
            "addi s4, s4, 8\n\t"
            "bgtz t3, 1b\n\t"
            "vsetvli t0, t4, e32, m1\n\t"
            "vse32.v v2, (s6)\n\t"
            :
            : [K64] "r"(k64_blks), [NBLKS] "r"(nblks),
              [pA] "r"(a_q), [pASUM] "r"(a_sum), [pASC] "r"(a_scale),
              [pB] "r"(b), [pC] "r"(c)
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "f0",
              "s2", "s3", "s4", "s5", "s6", "s7");
    }
}

// Compact K128: 1088 bytes per N32xK128 block.
// Even K64 iteration stores 32 f16 scales at +512 and advances s5 by 576 total;
// odd K64 iteration reuses v24 and advances s5 by 512 total.
static inline void gemv_q2_0_2bit_n32_ime2_k128(
    const int8_t* __restrict__ a_q,
    const int16_t* __restrict__ a_sum,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ b_data,
    float* __restrict__ c_out,
    size_t n_rows,
    size_t k64_blks) {
    constexpr size_t b_k128_bytes = 1088;
    size_t k128_blks = k64_blks / 2;
    for (size_t n = 0; n < n_rows; n += 32) {
        size_t nblks = std::min<size_t>(n_rows - n, 32);
        const uint8_t* b = b_data + (n / 32) * k128_blks * b_k128_bytes;
        float* c = c_out + n;
        asm volatile(
            "mv t3, %[K64]\n\t"
            "mv t4, %[NBLKS]\n\t"
            "mv s2, %[pA]\n\t"
            "mv s3, %[pASUM]\n\t"
            "mv s4, %[pASC]\n\t"
            "mv s5, %[pB]\n\t"
            "mv s6, %[pC]\n\t"
            "li t1, 0x33\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vmv.v.x v14, t1\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v2, v2, v2\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl2r.v v12, (s5)\n\t"
            ".align 4\n\t"
            "1:\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vand.vv v4, v12, v14\n\t"
            "vsrl.vi v5, v12, 2\n\t"
            "vand.vv v5, v5, v14\n\t"
            "vand.vv v6, v13, v14\n\t"
            "vsrl.vi v7, v13, 2\n\t"
            "vand.vv v7, v7, v14\n\t"
            "addi s7, s5, 256\n\t"
            "vl2r.v v12, (s7)\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v3, (s2)\n\t"
            "lh t2, 0(s3)\n\t"
            "flw f0, 0(s4)\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v26, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v26, v26, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v26, v16, v18, 2\n\t"
            "vpack.vv v28, v20, v22, 2\n\t"
            "vpack.vv v16, v26, v28, 3\n\t"
            "andi t5, t3, 1\n\t"
            "bnez t5, 3f\n\t"
            "addi s7, s5, 512\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            "vle16.v v30, (s7)\n\t"
            "vfwcvt.f.f.v v24, v30\n\t"
            "addi s5, s5, 64\n\t"
            "3:\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vadd.vx v16, v16, t2\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vfmul.vv v20, v20, v24\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vand.vv v4, v12, v14\n\t"
            "vsrl.vi v5, v12, 2\n\t"
            "vand.vv v5, v5, v14\n\t"
            "vand.vv v6, v13, v14\n\t"
            "vsrl.vi v7, v13, 2\n\t"
            "vand.vv v7, v7, v14\n\t"
            "addi s5, s5, 512\n\t"
            "addi t3, t3, -1\n\t"
            "blez t3, 2f\n\t"
            "vl2r.v v12, (s5)\n\t"
            "2:\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "addi s7, s2, 32\n\t"
            "vle8.v v3, (s7)\n\t"
            "lh t2, 2(s3)\n\t"
            "flw f0, 4(s4)\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v28, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v28, v28, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v26, v16, v18, 2\n\t"
            "vpack.vv v28, v20, v22, 2\n\t"
            "vpack.vv v16, v26, v28, 3\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vadd.vx v16, v16, t2\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vfmul.vv v20, v20, v24\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "addi s2, s2, 64\n\t"
            "addi s3, s3, 4\n\t"
            "addi s4, s4, 8\n\t"
            "bgtz t3, 1b\n\t"
            "vsetvli t0, t4, e32, m1\n\t"
            "vse32.v v2, (s6)\n\t"
            :
            : [K64] "r"(k64_blks), [NBLKS] "r"(nblks),
              [pA] "r"(a_q), [pASUM] "r"(a_sum), [pASC] "r"(a_scale),
              [pB] "r"(b), [pC] "r"(c)
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "f0",
              "s2", "s3", "s4", "s5", "s6", "s7");
    }
}

extern "C" struct K3GemvTask {
    const uint8_t* b_data;
    float* out;
    size_t rows;
    size_t n_tiles;
    size_t k64;
    uint32_t is_k128;
    uint32_t _pad;
};

using K3ForEachFn = void (*)(size_t idx, void* ctx);

static thread_local bool g_a100_pinned = false;

namespace {
struct Ime2Pool {
    int n_threads = 0;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    int mode = 0;
    const int8_t* a_q = nullptr;
    const int16_t* a_sum = nullptr;
    const float* a_sc = nullptr;
    const K3GemvTask* tasks = nullptr;
    int n_tasks = 0;
    size_t total_tiles = 0;
    size_t fe_count = 0;
    K3ForEachFn fe_fn = nullptr;
    void* fe_ctx = nullptr;
    std::vector<std::thread> workers;

    explicit Ime2Pool(int nth) : n_threads(nth) {
        // Register process for K3 A100 affinity before pinning workers to CPUs 8..15.
        FILE* f = fopen("/proc/set_ai_thread", "w");
        if (f) {
            fprintf(f, "%d\n", static_cast<int>(getpid()));
            fclose(f);
        }
        cpu_set_t set0;
        CPU_ZERO(&set0);
        CPU_SET(8, &set0);
        sched_setaffinity(0, sizeof(set0), &set0);
        for (int t = 1; t < nth; ++t) {
            workers.emplace_back([this, t]() {
                FILE* wf = fopen("/proc/set_ai_thread", "w");
                if (wf) {
                    fprintf(wf, "%ld\n", static_cast<long>(syscall(SYS_gettid)));
                    fclose(wf);
                }
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(8 + t, &set);
                sched_setaffinity(0, sizeof(set), &set);
                g_a100_pinned = true;
                uint64_t seen = 0;
                while (true) {
                    uint64_t cur;
                    while ((cur = epoch.load(std::memory_order_acquire)) == seen) {
                        asm volatile("" ::: "memory");
                    }
                    seen = cur;
                    exec_slice(t);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void exec_slice(int t) {
        if (mode == 0) {
            for (size_t gi = static_cast<size_t>(t); gi < total_tiles; gi += static_cast<size_t>(n_threads)) {
                size_t rem = gi;
                for (int i = 0; i < n_tasks; ++i) {
                    if (rem < tasks[i].n_tiles) {
                        size_t nr = std::min<size_t>(32, tasks[i].rows - rem * 32);
                        if (tasks[i].is_k128) {
                            size_t k128 = tasks[i].k64 / 2;
                            gemv_q2_0_2bit_n32_ime2_k128(
                                a_q, a_sum, a_sc,
                                tasks[i].b_data + rem * k128 * 1088,
                                tasks[i].out + rem * 32, nr, tasks[i].k64);
                        } else {
                            gemv_q2_0_2bit_n32_ime2_k64(
                                a_q, a_sum, a_sc,
                                tasks[i].b_data + rem * tasks[i].k64 * 576,
                                tasks[i].out + rem * 32, nr, tasks[i].k64);
                        }
                        break;
                    }
                    rem -= tasks[i].n_tiles;
                }
            }
        } else {
            for (size_t i = static_cast<size_t>(t); i < fe_count; i += static_cast<size_t>(n_threads)) {
                fe_fn(i, fe_ctx);
            }
        }
    }

    void run_group(const int8_t* aq, const int16_t* as, const float* asc,
                   const K3GemvTask* ts, int nt) {
        mode = 0;
        a_q = aq;
        a_sum = as;
        a_sc = asc;
        tasks = ts;
        n_tasks = nt;
        size_t tot = 0;
        for (int i = 0; i < nt; ++i) tot += ts[i].n_tiles;
        total_tiles = tot;
        done.store(0, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_acq_rel);
        exec_slice(0);
        while (done.load(std::memory_order_acquire) < n_threads - 1) {
            asm volatile("" ::: "memory");
        }
    }

    void run_for_each(size_t count, K3ForEachFn fn, void* ctx) {
        mode = 1;
        fe_count = count;
        fe_fn = fn;
        fe_ctx = ctx;
        done.store(0, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_acq_rel);
        exec_slice(0);
        while (done.load(std::memory_order_acquire) < n_threads - 1) {
            asm volatile("" ::: "memory");
        }
    }
};

Ime2Pool& get_pool(int nth) {
    // Intentionally heap-leaked so process exit does not race Rust teardown.
    static Ime2Pool* pool = new Ime2Pool(std::max(1, std::min(nth, 8)));
    return *pool;
}
}  // namespace

extern "C" uint8_t* quintrit_k3_alloc_huge(size_t bytes) {
    // Bump-allocate from contiguous 2 MiB-aligned THP arenas so all 253 tensors share
    // minimal TLB entries and avoid ~250 MiB of per-tensor rounding waste.
    constexpr size_t kAlign = 2ULL * 1024 * 1024;
    constexpr size_t kArenaBytes = 1280ULL * 1024 * 1024; // 1.25 GiB fits 4B Q2_0 easily
    static uint8_t* arena_base = nullptr;
    static size_t arena_off = 0;
    static size_t arena_cap = 0;
    size_t rounded = (bytes + 127) & ~127ULL;
    if (rounded == 0) rounded = 128;
    if (!arena_base && bytes <= kArenaBytes) {
        void* p = aligned_alloc(kAlign, kArenaBytes);
        if (p) {
            madvise(p, kArenaBytes, MADV_HUGEPAGE);
            arena_base = static_cast<uint8_t*>(p);
            arena_cap = kArenaBytes;
            arena_off = 0;
        }
    }
    if (arena_base && arena_off + rounded <= arena_cap) {
        uint8_t* ret = arena_base + arena_off;
        arena_off += rounded;
        return ret;
    }
    size_t big = (bytes + kAlign - 1) & ~(kAlign - 1);
    void* ptr = aligned_alloc(kAlign, big);
    if (!ptr) return nullptr;
    madvise(ptr, big, MADV_HUGEPAGE);
    return static_cast<uint8_t*>(ptr);
}

extern "C" void quintrit_k3_free_huge(uint8_t* /*ptr*/) {
    // Arena-backed allocations are freed only at process exit.
}

// Single-pass A100 RVV (vlenb=128 => e32,m1 holds 32 floats) Q8_0 quantizer + negative block sum.
extern "C" void quintrit_k3_quantize_q8_0_and_neg_sum(
    const float* __restrict__ x,
    int8_t* __restrict__ qs,
    int16_t* __restrict__ a_sum,
    float* __restrict__ d,
    size_t n) {
    constexpr size_t avl32 = 32;
    const size_t nb = n / 32;
    const float zero = 0.0f;
    const float c127 = 127.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        int8_t* qb = qs + b * 32;
        float amax;
        asm volatile(
            "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
            "vle32.v v1, (%[xp])\n\t"
            "vfabs.v v2, v1\n\t"
            "vfmv.s.f v3, %[z]\n\t"
            "vfredmax.vs v3, v2, v3\n\t"
            "vfmv.f.s %[amax], v3\n\t"
            : [amax] "=f"(amax)
            : [avl] "r"(avl32), [xp] "r"(xb), [z] "f"(zero));
        _Float16 dh = static_cast<_Float16>(amax / c127);
        d[b] = static_cast<float>(dh);
        float id = (amax != 0.0f) ? (c127 / amax) : 0.0f;
        int32_t sum_q = 0;
        asm volatile(
            "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
            "vfmul.vf v1, v1, %[id]\n\t"
            "vmfeq.vv v0, v1, v1\n\t"
            "vfcvt.x.f.v v1, v1\n\t"
            "vmv.v.i v2, 0\n\t"
            "vmerge.vvm v1, v2, v1, v0\n\t"
            "vmin.vx v1, v1, %[hi]\n\t"
            "vmax.vx v1, v1, %[lo]\n\t"
            "vmv.s.x v3, zero\n\t"
            "vredsum.vs v3, v1, v3\n\t"
            "vmv.x.s %[sumq], v3\n\t"
            "vsetvli zero, %[avl], e16, mf2, ta, ma\n\t"
            "vnsra.wi v1, v1, 0\n\t"
            "vsetvli zero, %[avl], e8, mf4, ta, ma\n\t"
            "vnsra.wi v1, v1, 0\n\t"
            "vse8.v v1, (%[qp])\n\t"
            : [sumq] "=r"(sum_q)
            : [avl] "r"(avl32), [qp] "r"(qb), [id] "f"(id),
              [hi] "r"(127), [lo] "r"(-128)
            : "memory");
        a_sum[b] = static_cast<int16_t>(-sum_q);
    }
}

extern "C" void quintrit_k3_ensure_a100_pinned() {
    // Register the calling thread TID (not just process PID) with /proc/set_ai_thread and pin
    // it to CPU 8 (A100, vlenb=128) BEFORE any e32,m1 RVV or IME2 instruction executes.
    if (__builtin_expect(!g_a100_pinned, 0)) {
        g_a100_pinned = true;
        FILE* f = fopen("/proc/set_ai_thread", "w");
        if (f) {
            fprintf(f, "%ld\n", static_cast<long>(syscall(SYS_gettid)));
            fclose(f);
        }
        cpu_set_t set0;
        CPU_ZERO(&set0);
        CPU_SET(8, &set0);
        sched_setaffinity(0, sizeof(set0), &set0);
    }
}

// Fast A100 RVV RMSNorm (single-pass vector sum-of-squares + scale).
extern "C" void quintrit_k3_rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float eps,
    float* __restrict__ out,
    size_t n) {
    if (n == 0) return;
    quintrit_k3_ensure_a100_pinned();
    float sum_sq = 0.0f;
    size_t rem = n;
    const float* xp = x;
    asm volatile(
        "vsetvli zero, %[n], e32, m1, ta, ma\n\t"
        "vmv.v.i v2, 0\n\t"
        "1:\n\t"
        "vsetvli t0, %[rem], e32, m1, tu, ma\n\t"
        "vle32.v v1, (%[xp])\n\t"
        "vfmacc.vv v2, v1, v1\n\t"
        "slli t1, t0, 2\n\t"
        "add %[xp], %[xp], t1\n\t"
        "sub %[rem], %[rem], t0\n\t"
        "bnez %[rem], 1b\n\t"
        "vsetvli zero, %[n], e32, m1, ta, ma\n\t"
        "vmv.s.x v3, zero\n\t"
        "vfredusum.vs v3, v2, v3\n\t"
        "vfmv.f.s %[sum], v3\n\t"
        : [xp] "+&r"(xp), [rem] "+&r"(rem), [sum] "=f"(sum_sq)
        : [n] "r"(n)
        : "t0", "t1", "v1", "v2", "v3", "memory");
    float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    rem = n;
    xp = x;
    const float* wp = w;
    float* op = out;
    while (rem > 0) {
        size_t vl;
        asm volatile(
            "vsetvli %[vl], %[rem], e32, m2, ta, ma\n\t"
            "vle32.v v0, (%[xp])\n\t"
            "vle32.v v2, (%[wp])\n\t"
            "vfmul.vf v0, v0, %[inv]\n\t"
            "vfmul.vv v0, v0, v2\n\t"
            "vse32.v v0, (%[op])\n\t"
            : [vl] "=r"(vl)
            : [rem] "r"(rem), [xp] "r"(xp), [wp] "r"(wp), [op] "r"(op), [inv] "f"(inv_rms)
            : "v0", "v1", "v2", "v3", "memory");
        rem -= vl;
        xp += vl;
        wp += vl;
        op += vl;
    }
}

// Fast A100 RVV SwiGLU using ggml's exact polynomial expf in e32,m1 (vl=32).
extern "C" void quintrit_k3_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n) {
    const float r = 12582912.0f;         // 0x4b400000
    const float log2e = 1.44269502f;     // 0x3fb8aa3b
    const float ln2_hi = 0.69314575f;    // 0x3f317200
    const float ln2_lo = 1.42860677e-6f; // 0x35bfbe8e
    const float p0 = 0.00824739039f;     // 0x3c072010
    const float p1 = 0.0419002511f;      // 0x3d2b9f17
    const float p2 = 0.166684002f;       // 0x3e2aaf33
    const float p3 = 0.499991268f;       // 0x3efffedb
    const float p4 = 0.999999404f;       // 0x3f7ffff6
    const float one = 1.0f;
    const float zero = 0.0f;
    const uint32_t one_bits = 0x3f800000u;

    size_t rem = n;
    const float* gp = gate;
    const float* up_p = up;
    float* op = out;
    while (rem > 0) {
        size_t vl;
        asm volatile(
            "vsetvli %[vl], %[rem], e32, m1, ta, ma\n\t"
            "vle32.v v1, (%[gp])\n\t"
            "vle32.v v2, (%[up])\n\t"
            "vfrsub.vf v3, v1, %[zero]\n\t"
            "vfmv.v.f v4, %[r]\n\t"
            "vfmacc.vf v4, %[log2e], v3\n\t"
            "vfsub.vf v5, v4, %[r]\n\t"
            "vmv.v.v v6, v3\n\t"
            "vfnmsac.vf v6, %[ln2_hi], v5\n\t"
            "vfnmsac.vf v6, %[ln2_lo], v5\n\t"
            "vsll.vi v7, v4, 23\n\t"
            "vadd.vx v7, v7, %[oneb]\n\t"
            "vfmv.v.f v8, %[p0]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p1]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p2]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p3]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p4]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[one]\n\t"
            "vfmul.vv v8, v8, v7\n\t"
            // Clamp extreme -gate -> exp(-gate): if gate < -88.0 -> 0, if gate > 88.0 -> gate * up
            "vfmv.v.f v9, %[minx]\n\t"
            "vmflt.vv v0, v3, v9\n\t"
            "vfmerge.vfm v8, v8, %[zero], v0\n\t"
            "vfadd.vf v8, v8, %[one]\n\t"
            "vfmul.vv v1, v1, v2\n\t"
            "vfdiv.vv v1, v1, v8\n\t"
            "vfmv.v.f v9, %[maxx]\n\t"
            "vmfgt.vv v0, v3, v9\n\t"
            "vfmerge.vfm v1, v1, %[zero], v0\n\t"
            "vse32.v v1, (%[op])\n\t"
            : [vl] "=r"(vl)
            : [rem] "r"(rem), [gp] "r"(gp), [up] "r"(up_p), [op] "r"(op),
              [zero] "f"(zero), [one] "f"(one), [r] "f"(r), [log2e] "f"(log2e),
              [ln2_hi] "f"(ln2_hi), [ln2_lo] "f"(ln2_lo),
              [p0] "f"(p0), [p1] "f"(p1), [p2] "f"(p2), [p3] "f"(p3), [p4] "f"(p4),
              [oneb] "r"(one_bits), [minx] "f"(-88.0f), [maxx] "f"(88.0f)
            : "memory");
        rem -= vl;
        gp += vl;
        up_p += vl;
        op += vl;
    }
}

// Fast inline RVV expf matching ggml_v_expf for `e32, m1` (vl = count <= 32).
static inline void vexpf_f32_vec(const float* in, float* out, size_t n) {
    const float r = 12582912.0f;         // 0x4b400000
    const float log2e = 1.44269502f;     // 0x3fb8aa3b
    const float ln2_hi = 0.69314575f;    // 0x3f317200
    const float ln2_lo = 1.42860677e-6f; // 0x35bfbe8e
    const float p0 = 0.00824739039f;
    const float p1 = 0.0419002511f;
    const float p2 = 0.166684002f;
    const float p3 = 0.499991268f;
    const float p4 = 0.999999404f;
    const float one = 1.0f;
    const float zero = 0.0f;
    const uint32_t one_bits = 0x3f800000u;
    size_t rem = n;
    while (rem > 0) {
        size_t vl;
        asm volatile(
            "vsetvli %[vl], %[rem], e32, m1, ta, ma\n\t"
            "vle32.v v3, (%[ip])\n\t"
            "vfmv.v.f v4, %[r]\n\t"
            "vfmacc.vf v4, %[log2e], v3\n\t"
            "vfsub.vf v5, v4, %[r]\n\t"
            "vmv.v.v v6, v3\n\t"
            "vfnmsac.vf v6, %[ln2_hi], v5\n\t"
            "vfnmsac.vf v6, %[ln2_lo], v5\n\t"
            "vsll.vi v7, v4, 23\n\t"
            "vadd.vx v7, v7, %[oneb]\n\t"
            "vfmv.v.f v8, %[p0]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p1]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p2]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p3]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[p4]\n\t"
            "vfmul.vv v8, v8, v6\n\t"
            "vfadd.vf v8, v8, %[one]\n\t"
            "vfmul.vv v8, v8, v7\n\t"
            "vfmv.v.f v9, %[minx]\n\t"
            "vmflt.vv v0, v3, v9\n\t"
            "vfmerge.vfm v8, v8, %[zero], v0\n\t"
            "vse32.v v8, (%[op])\n\t"
            : [vl] "=r"(vl)
            : [rem] "r"(rem), [ip] "r"(in), [op] "r"(out),
              [zero] "f"(zero), [one] "f"(one), [r] "f"(r), [log2e] "f"(log2e),
              [ln2_hi] "f"(ln2_hi), [ln2_lo] "f"(ln2_lo),
              [p0] "f"(p0), [p1] "f"(p1), [p2] "f"(p2), [p3] "f"(p3), [p4] "f"(p4),
              [oneb] "r"(one_bits), [minx] "f"(-88.0f)
            : "memory");
        rem -= vl;
        in += vl;
        out += vl;
    }
}

// GQA-grouped register-resident flash attention for head_dim == 128 (`vlenb=128`).
// Processes all `gqa_ratio` (4) query heads sharing one `kv_head` together so each K[p] and V[p]
// is loaded and converted from FP16 ONCE instead of 4 times. Uses vectorized `ggml_v_expf` in
// pass 2 instead of per-position `libm::expf` calls.
extern "C" int quintrit_k3_attend_kv_group_f32_hd128(
    const float* __restrict__ q_group,
    const uint16_t* __restrict__ k_base,
    const uint16_t* __restrict__ v_base,
    size_t kv_stride,
    size_t seq_len,
    size_t gqa_ratio,
    float scale,
    float* __restrict__ out_group,
    size_t head_dim) {
    if (head_dim != 128 || gqa_ratio != 4 || seq_len == 0) return 0;
    quintrit_k3_ensure_a100_pinned();
    constexpr size_t avl32 = 32;
    const float zero = 0.0f;

    float stack_scores[4 * 256];
    static thread_local std::vector<float> heap_scores;
    float* scores = stack_scores;
    if (seq_len > 256) {
        if (heap_scores.size() < 4 * seq_len) heap_scores.resize(4 * seq_len);
        scores = heap_scores.data();
    }
    float* s0 = scores;
    float* s1 = scores + seq_len;
    float* s2 = scores + 2 * seq_len;
    float* s3 = scores + 3 * seq_len;

    // Pass 1: load 4 query heads into v0..v15 and stream K[p] ONCE for all 4 dot products.
    const float* q0 = q_group;
    const float* q1 = q_group + 128;
    const float* q2 = q_group + 256;
    const float* q3 = q_group + 384;
    asm volatile(
        "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
        "vle32.v v0, (%[q0])\n\t"
        "addi t0, %[q0], 128\n\t" "vle32.v v1, (t0)\n\t"
        "addi t0, %[q0], 256\n\t" "vle32.v v2, (t0)\n\t"
        "addi t0, %[q0], 384\n\t" "vle32.v v3, (t0)\n\t"
        "vle32.v v4, (%[q1])\n\t"
        "addi t0, %[q1], 128\n\t" "vle32.v v5, (t0)\n\t"
        "addi t0, %[q1], 256\n\t" "vle32.v v6, (t0)\n\t"
        "addi t0, %[q1], 384\n\t" "vle32.v v7, (t0)\n\t"
        "vle32.v v12, (%[q2])\n\t"
        "addi t0, %[q2], 128\n\t" "vle32.v v13, (t0)\n\t"
        "addi t0, %[q2], 256\n\t" "vle32.v v14, (t0)\n\t"
        "addi t0, %[q2], 384\n\t" "vle32.v v15, (t0)\n\t"
        "vle32.v v16, (%[q3])\n\t"
        "addi t0, %[q3], 128\n\t" "vle32.v v17, (t0)\n\t"
        "addi t0, %[q3], 256\n\t" "vle32.v v18, (t0)\n\t"
        "addi t0, %[q3], 384\n\t" "vle32.v v19, (t0)\n\t"
        :
        : [avl] "r"(avl32), [q0] "r"(q0), [q1] "r"(q1), [q2] "r"(q2), [q3] "r"(q3)
        : "t0");

    float m0 = -1e38f, m1 = -1e38f, m2 = -1e38f, m3 = -1e38f;
    const uint16_t* kp = k_base;
    for (size_t p = 0; p < seq_len; ++p) {
        float d0, d1, d2, d3;
        asm volatile(
            "vsetvli zero, %[avl], e16, mf2, ta, ma\n\t"
            "vle16.v v28, (%[kp])\n\t" "vfwcvt.f.f.v v8, v28\n\t"
            "addi t0, %[kp], 64\n\t"  "vle16.v v28, (t0)\n\t" "vfwcvt.f.f.v v9, v28\n\t"
            "addi t0, %[kp], 128\n\t" "vle16.v v28, (t0)\n\t" "vfwcvt.f.f.v v10, v28\n\t"
            "addi t0, %[kp], 192\n\t" "vle16.v v28, (t0)\n\t" "vfwcvt.f.f.v v11, v28\n\t"
            "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
            "vfmul.vv v20, v0, v8\n\t"  "vfmul.vv v21, v4, v8\n\t"
            "vfmul.vv v22, v12, v8\n\t" "vfmul.vv v23, v16, v8\n\t"
            "vfmacc.vv v20, v1, v9\n\t"  "vfmacc.vv v21, v5, v9\n\t"
            "vfmacc.vv v22, v13, v9\n\t" "vfmacc.vv v23, v17, v9\n\t"
            "vfmacc.vv v20, v2, v10\n\t" "vfmacc.vv v21, v6, v10\n\t"
            "vfmacc.vv v22, v14, v10\n\t""vfmacc.vv v23, v18, v10\n\t"
            "vfmacc.vv v20, v3, v11\n\t" "vfmacc.vv v21, v7, v11\n\t"
            "vfmacc.vv v22, v15, v11\n\t""vfmacc.vv v23, v19, v11\n\t"
            "vfmv.s.f v24, %[z]\n\t"
            "vfredusum.vs v25, v20, v24\n\t" "vfmv.f.s %[d0], v25\n\t"
            "vfredusum.vs v25, v21, v24\n\t" "vfmv.f.s %[d1], v25\n\t"
            "vfredusum.vs v25, v22, v24\n\t" "vfmv.f.s %[d2], v25\n\t"
            "vfredusum.vs v25, v23, v24\n\t" "vfmv.f.s %[d3], v25\n\t"
            : [d0] "=f"(d0), [d1] "=f"(d1), [d2] "=f"(d2), [d3] "=f"(d3)
            : [avl] "r"(avl32), [kp] "r"(kp), [z] "f"(zero)
            : "t0");
        d0 *= scale; s0[p] = d0; if (d0 > m0) m0 = d0;
        d1 *= scale; s1[p] = d1; if (d1 > m1) m1 = d1;
        d2 *= scale; s2[p] = d2; if (d2 > m2) m2 = d2;
        d3 *= scale; s3[p] = d3; if (d3 > m3) m3 = d3;
        kp += kv_stride;
    }

    // Vectorized softmax weights: w = exp(score - max), normalize by 1/sum.
    float* s_arr[4] = {s0, s1, s2, s3};
    float m_arr[4] = {m0, m1, m2, m3};
    for (int h = 0; h < 4; ++h) {
        float* sp = s_arr[h];
        float mh = m_arr[h];
        for (size_t p = 0; p < seq_len; ++p) sp[p] -= mh;
        vexpf_f32_vec(sp, sp, seq_len);
        float sum = 0.0f;
        for (size_t p = 0; p < seq_len; ++p) sum += sp[p];
        float inv = (sum == 0.0f) ? 0.0f : (1.0f / sum);
        for (size_t p = 0; p < seq_len; ++p) sp[p] *= inv;
    }

    // Pass 2: zero 4 accumulators (v0..v3, v4..v7, v12..v15, v16..v19) and stream V[p] ONCE.
    asm volatile(
        "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
        "vxor.vv v0, v0, v0\n\t"   "vxor.vv v1, v1, v1\n\t"
        "vxor.vv v2, v2, v2\n\t"   "vxor.vv v3, v3, v3\n\t"
        "vxor.vv v4, v4, v4\n\t"   "vxor.vv v5, v5, v5\n\t"
        "vxor.vv v6, v6, v6\n\t"   "vxor.vv v7, v7, v7\n\t"
        "vxor.vv v12, v12, v12\n\t""vxor.vv v13, v13, v13\n\t"
        "vxor.vv v14, v14, v14\n\t""vxor.vv v15, v15, v15\n\t"
        "vxor.vv v16, v16, v16\n\t""vxor.vv v17, v17, v17\n\t"
        "vxor.vv v18, v18, v18\n\t""vxor.vv v19, v19, v19\n\t"
        :
        : [avl] "r"(avl32));

    const uint16_t* vp = v_base;
    for (size_t p = 0; p < seq_len; ++p) {
        float w0 = s0[p], w1 = s1[p], w2 = s2[p], w3 = s3[p];
        asm volatile(
            "vsetvli zero, %[avl], e16, mf2, ta, ma\n\t"
            "vle16.v v28, (%[vp])\n\t" "vfwcvt.f.f.v v8, v28\n\t"
            "addi t0, %[vp], 64\n\t"  "vle16.v v28, (t0)\n\t" "vfwcvt.f.f.v v9, v28\n\t"
            "addi t0, %[vp], 128\n\t" "vle16.v v28, (t0)\n\t" "vfwcvt.f.f.v v10, v28\n\t"
            "addi t0, %[vp], 192\n\t" "vle16.v v28, (t0)\n\t" "vfwcvt.f.f.v v11, v28\n\t"
            "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
            "vfmacc.vf v0, %[w0], v8\n\t"  "vfmacc.vf v1, %[w0], v9\n\t"
            "vfmacc.vf v2, %[w0], v10\n\t" "vfmacc.vf v3, %[w0], v11\n\t"
            "vfmacc.vf v4, %[w1], v8\n\t"  "vfmacc.vf v5, %[w1], v9\n\t"
            "vfmacc.vf v6, %[w1], v10\n\t" "vfmacc.vf v7, %[w1], v11\n\t"
            "vfmacc.vf v12, %[w2], v8\n\t" "vfmacc.vf v13, %[w2], v9\n\t"
            "vfmacc.vf v14, %[w2], v10\n\t""vfmacc.vf v15, %[w2], v11\n\t"
            "vfmacc.vf v16, %[w3], v8\n\t" "vfmacc.vf v17, %[w3], v9\n\t"
            "vfmacc.vf v18, %[w3], v10\n\t""vfmacc.vf v19, %[w3], v11\n\t"
            :
            : [avl] "r"(avl32), [vp] "r"(vp),
              [w0] "f"(w0), [w1] "f"(w1), [w2] "f"(w2), [w3] "f"(w3)
            : "t0");
        vp += kv_stride;
    }

    float* o0 = out_group;
    float* o1 = out_group + 128;
    float* o2 = out_group + 256;
    float* o3 = out_group + 384;
    asm volatile(
        "vsetvli zero, %[avl], e32, m1, ta, ma\n\t"
        "vse32.v v0, (%[o0])\n\t"
        "addi t0, %[o0], 128\n\t" "vse32.v v1, (t0)\n\t"
        "addi t0, %[o0], 256\n\t" "vse32.v v2, (t0)\n\t"
        "addi t0, %[o0], 384\n\t" "vse32.v v3, (t0)\n\t"
        "vse32.v v4, (%[o1])\n\t"
        "addi t0, %[o1], 128\n\t" "vse32.v v5, (t0)\n\t"
        "addi t0, %[o1], 256\n\t" "vse32.v v6, (t0)\n\t"
        "addi t0, %[o1], 384\n\t" "vse32.v v7, (t0)\n\t"
        "vse32.v v12, (%[o2])\n\t"
        "addi t0, %[o2], 128\n\t" "vse32.v v13, (t0)\n\t"
        "addi t0, %[o2], 256\n\t" "vse32.v v14, (t0)\n\t"
        "addi t0, %[o2], 384\n\t" "vse32.v v15, (t0)\n\t"
        "vse32.v v16, (%[o3])\n\t"
        "addi t0, %[o3], 128\n\t" "vse32.v v17, (t0)\n\t"
        "addi t0, %[o3], 256\n\t" "vse32.v v18, (t0)\n\t"
        "addi t0, %[o3], 384\n\t" "vse32.v v19, (t0)\n\t"
        :
        : [avl] "r"(avl32), [o0] "r"(o0), [o1] "r"(o1), [o2] "r"(o2), [o3] "r"(o3)
        : "t0", "memory");
    return 1;
}

extern "C" void quintrit_k3_gemv_q2_2bit_group(
    const K3GemvTask* tasks,
    size_t n_tasks,
    const int8_t* a_q,
    const int16_t* a_sum,
    const float* a_scale,
    size_t num_threads) {
    if (n_tasks == 0) return;
    quintrit_k3_ensure_a100_pinned();
    if (num_threads <= 1) {
        for (size_t i = 0; i < n_tasks; ++i) {
            if (tasks[i].is_k128) {
                gemv_q2_0_2bit_n32_ime2_k128(a_q, a_sum, a_scale, tasks[i].b_data, tasks[i].out, tasks[i].rows, tasks[i].k64);
            } else {
                gemv_q2_0_2bit_n32_ime2_k64(a_q, a_sum, a_scale, tasks[i].b_data, tasks[i].out, tasks[i].rows, tasks[i].k64);
            }
        }
        return;
    }
    get_pool(static_cast<int>(num_threads)).run_group(a_q, a_sum, a_scale, tasks, static_cast<int>(n_tasks));
}

extern "C" void quintrit_k3_pool_for_each(
    size_t count,
    K3ForEachFn fn,
    void* ctx,
    size_t num_threads) {
    quintrit_k3_ensure_a100_pinned();
    if (num_threads <= 1 || count <= 1) {
        for (size_t i = 0; i < count; ++i) fn(i, ctx);
        return;
    }
    get_pool(static_cast<int>(num_threads)).run_for_each(count, fn, ctx);
}

extern "C" uint32_t quintrit_k3_argmax(const float* __restrict__ logits, size_t n) {
    if (n == 0) return 0;
    quintrit_k3_ensure_a100_pinned();
    float max_val = logits[0];
    size_t i = 0;
    if (n >= 128) {
        size_t full = n / 128;
        const float* p = logits;
        float init = max_val;
        asm volatile(
            "vsetvli zero, %[vl], e32, m4, ta, ma\n\t"
            "vfmv.v.f v4, %[init]\n\t"
            "1:\n\t"
            "vle32.v v0, (%[p])\n\t"
            "vfmax.vv v4, v4, v0\n\t"
            "addi %[p], %[p], 512\n\t"
            "addi %[cnt], %[cnt], -1\n\t"
            "bnez %[cnt], 1b\n\t"
            "vfmv.s.f v0, %[init]\n\t"
            "vfredmax.vs v0, v4, v0\n\t"
            "vfmv.f.s %[mv], v0\n\t"
            : [p] "+r"(p), [cnt] "+r"(full), [mv] "=&f"(max_val)
            : [vl] "r"(static_cast<size_t>(128)), [init] "f"(init)
            : "memory");
        i = (n / 128) * 128;
    }
    for (; i < n; ++i) {
        if (logits[i] > max_val) max_val = logits[i];
    }
    for (size_t j = 0; j < n; ++j) {
        if (logits[j] == max_val) return static_cast<uint32_t>(j);
    }
    return 0;
}

extern "C" void quintrit_k3_swiglu_parallel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n,
    size_t num_threads) {
    quintrit_k3_ensure_a100_pinned();
    if (num_threads <= 1 || n < 4096) {
        quintrit_k3_swiglu(gate, up, out, n);
        return;
    }
    struct SwCtx { const float* g; const float* u; float* o; size_t n; size_t nt; };
    SwCtx ctx{gate, up, out, n, std::max<size_t>(1, std::min<size_t>(num_threads, 8))};
    auto fn = [](size_t t, void* raw) {
        auto* c = static_cast<SwCtx*>(raw);
        size_t lo = (c->n * t) / c->nt;
        size_t hi = (c->n * (t + 1)) / c->nt;
        if (hi > lo) quintrit_k3_swiglu(c->g + lo, c->u + lo, c->o + lo, hi - lo);
    };
    get_pool(static_cast<int>(ctx.nt)).run_for_each(ctx.nt, fn, &ctx);
}

extern "C" void quintrit_k3_quantize_q8_0_and_neg_sum_parallel(
    const float* __restrict__ x,
    int8_t* __restrict__ qs,
    int16_t* __restrict__ a_sum,
    float* __restrict__ d,
    size_t n,
    size_t num_threads) {
    quintrit_k3_ensure_a100_pinned();
    if (num_threads <= 1 || n < 4096) {
        quintrit_k3_quantize_q8_0_and_neg_sum(x, qs, a_sum, d, n);
        return;
    }
    struct QCtx { const float* x; int8_t* qs; int16_t* a_sum; float* d; size_t nb; size_t nt; };
    QCtx ctx{x, qs, a_sum, d, n / 32, std::max<size_t>(1, std::min<size_t>(num_threads, 8))};
    auto fn = [](size_t t, void* raw) {
        auto* c = static_cast<QCtx*>(raw);
        size_t lo = (c->nb * t) / c->nt;
        size_t hi = (c->nb * (t + 1)) / c->nt;
        if (hi > lo) {
            quintrit_k3_quantize_q8_0_and_neg_sum(
                c->x + lo * 32, c->qs + lo * 32, c->a_sum + lo, c->d + lo, (hi - lo) * 32);
        }
    };
    get_pool(static_cast<int>(ctx.nt)).run_for_each(ctx.nt, fn, &ctx);
}
