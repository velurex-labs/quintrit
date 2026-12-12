//! The GPU decoder against the CPU decoder on the tiny synthetic model of the C API tests: every logit of every position and the greedy text must be
//! bit-identical. No model download is needed. The tests skip themselves (and print why) without a supported NVIDIA GPU or without GPU kernels.
#![cfg(feature = "cuda")]

mod common;

use common::synth::*;
use quintrit_runtime::{FinishReason, GpuMode, InferenceEngine, SamplingConfig};

/// A GPU engine for the model in `Exact` mode (bit-identical reference), or `None` (with a message) when this machine cannot run one.
fn gpu_engine(path: &std::path::Path) -> Option<InferenceEngine> {
    gpu_engine_with_mode(path, GpuMode::Exact)
}

/// A GPU engine for the model in the requested `GpuMode`.
fn gpu_engine_with_mode(path: &std::path::Path, mode: GpuMode) -> Option<InferenceEngine> {
    match InferenceEngine::load_from_gguf_on_gpu_with_mode(path, 0, None, mode) {
        Ok(e) => Some(e),
        Err(msg) if msg.contains("CUDA driver") || msg.contains("unsupported GPU") || msg.contains("no GPU kernels") => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(msg) => panic!("loading on the GPU failed: {msg}"),
    }
}

/// A token whose embedding row is all zero quantizes to the activation scale 0. The CPU runtime fills the outputs of such a projection with zeros; the GPU
/// must do the same (a quotient `weight scale / 0` would turn the zero sums into NaN, which the cache would then carry to every later position). The token
/// stands at the first position (every vector of the pass is zero there) and later in the prompt, token by token and in the batched pass.
#[test]
fn an_all_zero_embedding_row_gives_the_cpu_logits() {
    const ZERO: usize = 5;
    let dir = TempDir::new("engine-gpu-zero-row");
    let path = dir.path("model.gguf");
    write_model(&path, 51, &Flaws { zero_embedding_row: Some(ZERO), ..Flaws::default() });
    let Some(mut gpu) = gpu_engine(&path) else { return };
    let mut cpu = InferenceEngine::load_from_gguf(&path, 1, None).unwrap();
    let mut tokens: Vec<u32> = (0..30).map(|i| ((i * 29 + 7) % 256) as u32).collect();
    for pos in [0, 11, 12, 20] {
        tokens[pos] = ZERO as u32;
    }
    let bits = |l: &[f32]| l.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

    let (mut want, mut got) = (vec![0f32; VOCAB], vec![0f32; VOCAB]);
    let mut per_position = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        cpu.forward_token(t, pos, &mut want).unwrap();
        assert!(want.iter().all(|v| v.is_finite()), "the CPU logits are finite");
        per_position.push(bits(&want));
    }
    for (pos, &t) in tokens.iter().enumerate() {
        gpu.forward_token(t, pos, &mut got).unwrap();
        assert_eq!(bits(&got), per_position[pos], "logits of position {pos}");
    }
    for split in [1, tokens.len() - 1] {
        gpu.kv_cache.reset();
        gpu.prefill_tokens(&tokens[..split], 0).unwrap();
        for (pos, &t) in tokens.iter().enumerate().skip(split) {
            gpu.forward_token(t, pos, &mut got).unwrap();
            assert_eq!(bits(&got), per_position[pos], "logits of position {pos} after a prefill of {split} tokens");
        }
    }
}

#[test]
fn gpu_logits_equal_cpu_logits_position_by_position() {
    let dir = TempDir::new("engine-gpu");
    let path = dir.path("model.gguf");
    write_model(&path, 21, &Flaws::default());
    let Some(mut gpu) = gpu_engine(&path) else { return };
    let mut cpu = InferenceEngine::load_from_gguf(&path, 1, None).unwrap();
    assert!(gpu.gpu_device_name().is_some() && cpu.gpu_device_name().is_none());

    let (mut lc, mut lg) = (vec![0f32; VOCAB], vec![0f32; VOCAB]);
    // A sequence that fills the context window: 44 positions of a context of 48, tokens covering the byte vocabulary.
    let tokens: Vec<u32> = (0..44).map(|i| ((i * 37 + 11) % 256) as u32).collect();
    for (pos, &t) in tokens.iter().enumerate() {
        cpu.forward_token(t, pos, &mut lc).unwrap();
        gpu.forward_token(t, pos, &mut lg).unwrap();
        let (bc, bg): (Vec<u32>, Vec<u32>) = (lc.iter().map(|v| v.to_bits()).collect(), lg.iter().map(|v| v.to_bits()).collect());
        assert_eq!(bc, bg, "logits differ at position {pos}");
    }
    // Restarting from a shorter prefix overwrites the device cache positions and must again agree.
    for (pos, &t) in tokens.iter().enumerate().take(10) {
        cpu.forward_token(t ^ 1, pos, &mut lc).unwrap();
        gpu.forward_token(t ^ 1, pos, &mut lg).unwrap();
        assert_eq!(lc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), lg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "restart, position {pos}");
    }
    // A position beyond the window is an error, not a wrong result.
    assert!(gpu.forward_token(1, 48, &mut lg).is_err());
}

/// Prompt tokens other than the last one run without the final norm and the vocabulary projection (a second CUDA graph on the GPU): the cache they
/// leave must be the one of the full pass, so the logits of the last token and of the tokens that follow stay bit-identical.
#[test]
fn prefill_without_the_head_leaves_the_cache_of_the_full_pass() {
    let dir = TempDir::new("engine-gpu-prefill");
    let path = dir.path("model.gguf");
    write_model(&path, 21, &Flaws::default());
    let Some(mut gpu) = gpu_engine(&path) else { return };
    let mut cpu = InferenceEngine::load_from_gguf(&path, 1, None).unwrap();
    let tokens: Vec<u32> = (0..40).map(|i| ((i * 37 + 11) % 256) as u32).collect();
    let bits = |l: &[f32]| l.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

    // Reference: the full pass on the CPU.
    let mut want = vec![0f32; VOCAB];
    for (pos, &t) in tokens.iter().enumerate() {
        cpu.forward_token(t, pos, &mut want).unwrap();
    }
    let mut next_want = vec![0f32; VOCAB];
    cpu.forward_token(7, tokens.len(), &mut next_want).unwrap();

    for (name, engine) in [("CPU", &mut cpu), ("GPU", &mut gpu)] {
        let mut got = vec![0f32; VOCAB];
        let (last, head) = tokens.split_last().unwrap();
        for (pos, &t) in head.iter().enumerate() {
            engine.prefill_token(t, pos).unwrap();
        }
        engine.forward_token(*last, head.len(), &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want), "{name}: logits of the last prompt token");
        engine.forward_token(7, tokens.len(), &mut got).unwrap();
        assert_eq!(bits(&got), bits(&next_want), "{name}: logits of the token after the prompt");
    }
}

/// The batched prompt pass (`prefill_tokens`: chunks of 256 tokens through all layers together on the GPU) must leave the cache of the CPU's full pass.
/// The prompt crosses the chunk borders and the borders at which the attention splits the key-value axis, and it is fed in two calls so that the second one
/// starts in the middle of a chunk and attends to the cache of the first.
#[test]
fn batched_prefill_equals_the_full_pass_over_a_long_context() {
    const CONTEXT_LONG: usize = 1280;
    const PROMPT: usize = 1000;
    let dir = TempDir::new("engine-gpu-batched");
    let path = dir.path("model.gguf");
    write_model_with_context(&path, 41, &Flaws::default(), CONTEXT_LONG);
    let Some(mut gpu) = gpu_engine(&path) else { return };
    assert!(gpu.batched_prefill(), "the synthetic model has per-tensor scales and tiling row counts");
    let mut cpu = InferenceEngine::load_from_gguf(&path, 4, None).unwrap();
    let tokens: Vec<u32> = (0..PROMPT).map(|i| ((i * 41 + 3) % 256) as u32).collect();
    let bits = |l: &[f32]| l.iter().map(|v| v.to_bits()).collect::<Vec<_>>();

    let mut want = vec![0f32; VOCAB];
    for (pos, &t) in tokens.iter().enumerate() {
        cpu.forward_token(t, pos, &mut want).unwrap();
    }
    let mut next_want = vec![0f32; VOCAB];
    cpu.forward_token(9, PROMPT, &mut next_want).unwrap();

    let (last, head) = tokens.split_last().unwrap();
    // One chunk of 1 token, one below a chunk, one with a tail, and the rest: every split of the head must give the same cache.
    for splits in [vec![head.len()], vec![1, 100, 300, head.len() - 401]] {
        gpu.kv_cache.reset();
        let mut first = 0;
        for n in splits {
            gpu.prefill_tokens(&head[first..first + n], first).unwrap();
            first += n;
        }
        assert_eq!(first, head.len());
        let mut got = vec![0f32; VOCAB];
        gpu.forward_token(*last, head.len(), &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want), "logits of the last prompt token");
        gpu.forward_token(9, PROMPT, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&next_want), "logits of the token after the prompt");
    }
}

/// A cancellation in the prompt of a GPU engine acts between the steps of the batched pass: the cache then holds whole steps (chunks of 256 tokens, the last
/// one shorter), and the generation that resumes from it equals the CPU's.
#[test]
fn a_prompt_cancelled_on_the_gpu_resumes_to_the_cpu_result() {
    const CONTEXT_LONG: usize = 1280;
    const STEP: usize = 256;
    let dir = TempDir::new("engine-gpu-cancel");
    let path = dir.path("model.gguf");
    write_model_with_context(&path, 41, &Flaws::default(), CONTEXT_LONG);
    let Some(mut gpu) = gpu_engine(&path) else { return };
    assert!(gpu.batched_prefill(), "the synthetic model has per-tensor scales and tiling row counts");
    let mut cpu = InferenceEngine::load_from_gguf(&path, 4, None).unwrap();
    // The byte-level vocabulary: one token per byte, after the beginning-of-sequence token.
    let prompt: String = (0..600).map(|i| char::from(b'a' + ((i * 41 + 3) % 26) as u8)).collect();
    let head = gpu.prompt_token_count(&prompt) - 1;
    assert!(head > 2 * STEP, "the head of the prompt takes more than two steps");
    let sampling = SamplingConfig { temperature: 0.8, top_k: 40, top_p: 0.95, seed: 3 };
    let want = cpu.generate_streaming(&prompt, 20, &sampling, |_| {}).unwrap();
    // One call before each step of the head and one before the last token.
    for allowed in 0..head.div_ceil(STEP) + 1 {
        gpu.kv_cache.reset();
        let mut asked = 0;
        let cancelled = gpu
            .generate_cancellable(&prompt, 20, &sampling, &[], |_| {
                asked += 1;
                asked <= allowed
            })
            .unwrap();
        assert_eq!((cancelled.finish_reason, asked), (FinishReason::Cancelled, allowed + 1));
        let computed = (allowed * STEP).min(head);
        assert_eq!(gpu.kv_cache.len(), computed, "cancelled after {allowed} steps");

        let resumed = gpu.generate_cancellable(&prompt, 20, &sampling, &[], |_| true).unwrap();
        assert_eq!(resumed.stats.reused_prompt_tokens, computed);
        assert_eq!(resumed.text, want, "resumed after {allowed} steps");
    }
}

/// The whole decoder over a long context. The attended key-value axis is split into four chunks from 512 padded positions on (the first position that
/// attends more than 256 positions is position 256), which the context-48 model above never reaches. The model declares a context of 1280 positions,
/// a multiple of 256, so the CPU cache (the model's full length) and the GPU window give the same padded axis at every position, and 1100 positions
/// cross the chunk borders of the padded axes 512, 768, 1024 and 1280.
///
/// Limits: the synthetic model has a head dimension of 32 and two query heads per key-value head; the head dimensions 64, 128 and 256, other
/// group sizes and every chunk and tile border of the attention kernel are covered by `gpu_layers` in `quintrit-runtime`, not here.
#[test]
fn gpu_logits_equal_cpu_logits_over_a_long_context() {
    const CONTEXT_LONG: usize = 1280;
    const POSITIONS: usize = 1100;
    let dir = TempDir::new("engine-gpu-long");
    let path = dir.path("model.gguf");
    write_model_with_context(&path, 31, &Flaws::default(), CONTEXT_LONG);
    let Some(mut gpu) = gpu_engine(&path) else { return };
    let mut cpu = InferenceEngine::load_from_gguf(&path, 1, None).unwrap();
    assert!(gpu.gpu_device_name().is_some() && cpu.gpu_device_name().is_none());

    let (mut lc, mut lg) = (vec![0f32; VOCAB], vec![0f32; VOCAB]);
    for pos in 0..POSITIONS {
        // A deterministic pseudo-random sequence over the byte vocabulary.
        let t = ((pos * 7919 + 13) % 256) as u32;
        cpu.forward_token(t, pos, &mut lc).unwrap();
        gpu.forward_token(t, pos, &mut lg).unwrap();
        if let Some(i) = (0..VOCAB).find(|&i| lc[i].to_bits() != lg[i].to_bits()) {
            panic!("logits differ at position {pos}, first at vocabulary entry {i}: CPU {:#010x}, GPU {:#010x}", lc[i].to_bits(), lg[i].to_bits());
        }
    }
    // The last window position is accepted, the one beyond it is an error.
    gpu.forward_token(1, CONTEXT_LONG - 1, &mut lg).unwrap();
    assert!(gpu.forward_token(1, CONTEXT_LONG, &mut lg).is_err());
}

#[test]
fn gpu_generation_equals_cpu_generation() {
    let dir = TempDir::new("engine-gpu-gen");
    let path = dir.path("model.gguf");
    write_model(&path, 5, &Flaws::default());
    let Some(mut gpu) = gpu_engine(&path) else { return };
    let mut cpu = InferenceEngine::load_from_gguf(&path, 1, None).unwrap();
    for sampling in [SamplingConfig::greedy(), SamplingConfig { temperature: 0.8, top_k: 40, top_p: 0.95, seed: 3 }] {
        let a = cpu.generate_streaming("hello there", 20, &sampling, |_| {}).unwrap();
        let b = gpu.generate_streaming("hello there", 20, &sampling, |_| {}).unwrap();
        assert_eq!(a, b);
        // A second turn that extends the first one reuses the cached prefix on both.
        let a2 = cpu.generate_streaming("hello there, and more", 10, &sampling, |_| {}).unwrap();
        let b2 = gpu.generate_streaming("hello there, and more", 10, &sampling, |_| {}).unwrap();
        assert_eq!(a2, b2);
        assert_eq!(gpu.last_generation_stats().reused_prompt_tokens, cpu.last_generation_stats().reused_prompt_tokens);
    }
}

#[test]
fn unsupported_models_are_rejected_with_a_reason() {
    let dir = TempDir::new("engine-gpu-flaws");
    let path = dir.path("model.gguf");
    write_model(&path, 3, &Flaws { odd_i2s_cols: true, ..Flaws::default() });
    // The damaged file is rejected by the common validation before the GPU is involved.
    assert!(InferenceEngine::load_from_gguf_on_gpu(&path, 0, None).is_err());
    // A device that does not exist.
    let ok = dir.path("ok.gguf");
    write_model(&ok, 3, &Flaws::default());
    if gpu_engine(&ok).is_some() {
        let err = InferenceEngine::load_from_gguf_on_gpu(&ok, 99, None).err().expect("device 99 does not exist");
        assert!(err.contains("does not exist"), "{err}");
    }
}

#[test]
fn fast_gpu_mode_is_close_to_cpu_logits_over_a_long_context() {
    const CONTEXT_LONG: usize = 1280;
    const POSITIONS: usize = 400;
    let dir = TempDir::new("engine-gpu-fast-long");
    let path = dir.path("model.gguf");
    write_model_with_context(&path, 31, &Flaws::default(), CONTEXT_LONG);
    let Some(mut gpu) = gpu_engine_with_mode(&path, GpuMode::Fast) else { return };
    assert_eq!(gpu.gpu_mode(), Some(GpuMode::Fast));
    let mut cpu = InferenceEngine::load_from_gguf(&path, 1, None).unwrap();

    let (mut lc, mut lg) = (vec![0f32; VOCAB], vec![0f32; VOCAB]);
    for pos in 0..POSITIONS {
        let t = ((pos * 7919 + 13) % 256) as u32;
        cpu.forward_token(t, pos, &mut lc).unwrap();
        gpu.forward_token(t, pos, &mut lg).unwrap();
        let (mut sq_diff, mut sq_ref, mut dot, mut sq_fast) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in lc.iter().zip(lg.iter()) {
            let (fa, fb) = (a as f64, b as f64);
            let d = fa - fb;
            sq_diff += d * d;
            sq_ref += fa * fa;
            sq_fast += fb * fb;
            dot += fa * fb;
        }
        let rel_rms = if sq_ref > 0.0 { (sq_diff / sq_ref).sqrt() } else { sq_diff.sqrt() };
        let cos_sim = if sq_ref > 0.0 && sq_fast > 0.0 { dot / (sq_ref.sqrt() * sq_fast.sqrt()) } else { 1.0 };
        assert!(rel_rms < 1e-2 && cos_sim > 0.999, "fast GPU rel_rms={rel_rms} cos_sim={cos_sim} at pos {pos}");
    }
}
