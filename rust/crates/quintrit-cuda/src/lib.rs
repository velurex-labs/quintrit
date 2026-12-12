//! # Quintrit CUDA (`quintrit-cuda`)
//!
//! Optional NVIDIA GPU backend of Quintrit: CUDA kernels for velurex-encoded ternary matrices (five trits per byte)
//! and a small safe layer over the CUDA driver API.
//!
//! - The driver library (`libcuda.so.1`, `nvcuda.dll`) is loaded at run time. Nothing of NVIDIA is linked at build
//!   time, so the crate builds and its CPU-side tests pass on machines without CUDA.
//! - The kernels in `kernels/` are compiled by `build.rs` with `nvcc` when the CUDA toolkit is found, for `sm_80`,
//!   `sm_86` and `sm_89` (and PTX for newer GPUs). Without the toolkit the crate contains no kernels and loading one
//!   returns [`Error::NoKernels`].
//! - The minimum supported GPU is compute capability 8.0 (Ampere: A100, RTX 30xx and newer). [`Device::open`] rejects
//!   older devices with [`Error::Unsupported`].
//! - Kernel configurations are chosen by device resources (multiprocessor count and L2 size), see [`profile`].
//!
//! ## Example
//!
//! ```no_run
//! use quintrit_cuda::Device;
//!
//! # fn main() -> Result<(), quintrit_cuda::Error> {
//! let device = Device::open(0)?;
//! let info = device.info();
//! println!("{}: compute capability {}.{}, {} SMs", info.name, info.compute_capability.0, info.compute_capability.1, info.sm_count);
//! # Ok(())
//! # }
//! ```

pub mod device;
pub mod driver;
pub mod error;
pub mod fast_attn;
pub mod fast_hybrid;
pub mod fast_prefill_q2;
pub mod fast_q2;
pub mod gemv;
pub mod hybrid;
pub mod kernels;
pub mod layer;
pub mod nemotron;
pub mod pack;
pub mod prefill;
pub mod prefill_hybrid;
pub mod prefill_layer;
pub mod prefill_nemotron;
pub mod prefill_q2;
pub mod q2;
pub mod profile;
pub mod quant;

pub use device::{
    device_count, Args, Arena, Device, DeviceBuffer, DeviceInfo, DevicePtr, Event, Function, Graph, GraphExec, Module, PinnedBuffer, Stream, Upload,
    ARENA_ALIGN, MIN_COMPUTE_CAPABILITY, MIN_SHARED_MEMORY_OPTIN,
};
pub use error::{Error, Result};
pub use fast_attn::{FastAttentionKernels, FastAttentionWorkspace, FAST_ATTN_SPLITS};
pub use fast_hybrid::FastHybridKernels;
pub use fast_prefill_q2::FastPrefillQ2;
pub use fast_q2::FastBlockScaledKernels;
pub use gemv::{Activation, Gemv, RopeLayout};
pub use nemotron::{BlockScaledExperts, MambaLayout, NemotronKernels, Q8Matrix};
pub use hybrid::{DeltaNetLayout, HybridKernels, ValueHeadPermutation, MAX_HADAMARD_BLOCK};
pub use q2::{BlockScaledKernels, BlockScaledMatrix};
pub use layer::{AttentionLayout, AttentionWorkspace, LayerKernels, RopeKvLayout, RopeMode};
pub use prefill::Prefill;
pub use prefill_hybrid::PrefillHybrid;
pub use prefill_layer::{AttentionBatchWorkspace, PrefillLayer};
pub use prefill_nemotron::{expert_tile_bound, expert_tile_words, PrefillNemotron};
pub use prefill_q2::{activation_pair_words, PrefillQ2, EXPERT_TILE_ENTRIES};
pub use profile::{DeviceProfile, GemvConfig, Role};
pub use quant::{Q4_0Matrix, Q6KMatrix, QuantKernels};

/// Compiles the Rust examples of the crate README as doctests, so that they cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
