//! The hybrid architectures (Qwen3.5 with a Gated DeltaNet layer; Nemotron-H with Mamba-2 and mixture-of-experts
//! layers) through the runtime level of the C API, on tiny synthetic models. A session of such a model holds a
//! recurrent state next to the KV cache, which every call has to continue or to reset, and its context window is capped.
//! The ground truth is the engine of `quintrit-runtime` and sessions that see the same tokens in one call.

mod common;

use common::synth::*;
use common::*;
use quintrit_c::*;
use quintrit_runtime::hybrid::MAX_HYBRID_CONTEXT;
use quintrit_runtime::{InferenceEngine, SamplingConfig};
use std::ffi::c_char;
use std::path::PathBuf;
use std::ptr::{null, null_mut};

const KINDS: [Hybrid; 2] = [Hybrid::Qwen35, Hybrid::NemotronHMoe];
const SEED: u64 = 23;
/// Long enough for the chunked prompt pass on the CPUs that have it.
const PROMPT: &str = "The quick brown fox jumps over the lazy dog, and the dog does not mind at all.";
const CONTINUATION: &str = " Then both of them sleep.";
const TOKENS: u32 = 24;

struct Model {
    _dir: TempDir,
    path: PathBuf,
    handle: *mut ModelHandle,
}

impl Model {
    fn new(kind: Hybrid, context: usize, threads: u32) -> Self {
        let dir = TempDir::new(&format!("hybrid-{kind:?}-{context}-{threads}"));
        let path = dir.path("model.gguf");
        write_hybrid_model(&path, SEED, kind, context);
        let opts = ModelOptions { struct_size: size_of::<ModelOptions>() as u32, num_threads: threads, kernel: QUINTRIT_KERNEL_AUTO, flags: 0 };
        let p = cstr(path.to_str().unwrap());
        let mut handle: *mut ModelHandle = null_mut();
        expect_status(unsafe { quintrit_model_open(p.as_ptr(), &opts, &mut handle) }, QUINTRIT_OK);
        Self { _dir: dir, path, handle }
    }

    fn session(&self, context: u32) -> Session {
        let opts = SessionOptions { struct_size: size_of::<SessionOptions>() as u32, context_length: context };
        let mut s: *mut SessionHandle = null_mut();
        expect_status(unsafe { quintrit_session_create(self.handle, &opts, &mut s) }, QUINTRIT_OK);
        Session(s)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { quintrit_model_free(self.handle) };
    }
}

struct Session(*mut SessionHandle);

impl Session {
    /// Greedy generation of up to `max_tokens` tokens; `keep` continues the cached sequence.
    fn generate(&self, prompt: &str, max_tokens: u32, keep: bool) -> (String, GenerateResult) {
        let mut p: GenerateParams = unsafe { std::mem::zeroed() };
        expect_status(unsafe { quintrit_generate_params_default(&mut p) }, QUINTRIT_OK);
        p.max_tokens = max_tokens;
        p.flags = if keep { QUINTRIT_GENERATE_KEEP_CONTEXT } else { 0 };
        let mut out = vec![0 as c_char; 8192];
        let mut len = 0usize;
        let mut r = GenerateResult { struct_size: size_of::<GenerateResult>() as u32, finish_reason: -1, prompt_tokens: 0, generated_tokens: 0, text_bytes: 0 };
        expect_status(
            unsafe { quintrit_session_generate(self.0, prompt.as_ptr() as *const c_char, prompt.len(), &p, None, null_mut(), out.as_mut_ptr(), out.len(), &mut len, &mut r) },
            QUINTRIT_OK,
        );
        assert!(len < out.len());
        (from_c(out.as_ptr()), r)
    }

    fn info(&self) -> SessionInfo {
        let mut i: SessionInfo = unsafe { std::mem::zeroed() };
        i.struct_size = size_of::<SessionInfo>() as u32;
        expect_status(unsafe { quintrit_session_info(self.0, &mut i) }, QUINTRIT_OK);
        i
    }

    fn reset(&self) {
        expect_status(unsafe { quintrit_session_reset(self.0) }, QUINTRIT_OK);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { quintrit_session_free(self.0) };
    }
}

#[test]
fn greedy_generation_matches_the_engine() {
    for kind in KINDS {
        let m = Model::new(kind, 256, 2);
        let mut engine = InferenceEngine::load_from_gguf(&m.path, 2, None).unwrap();
        let want = engine.generate_streaming(PROMPT, TOKENS as usize, &SamplingConfig::greedy(), |_| {}).unwrap();
        let (text, r) = m.session(0).generate(PROMPT, TOKENS, false);
        assert!(r.generated_tokens > 4, "{kind:?}: the synthetic model ends after {} tokens; take another seed", r.generated_tokens);
        assert_eq!(text, want, "{kind:?}");
        // A model that repeats one token would make the comparisons of this file meaningless.
        let distinct: std::collections::HashSet<char> = want.chars().collect();
        assert!(distinct.len() > 4, "{kind:?}: degenerate output {want:?}; take another seed");

        // The thread count does not change the result.
        let one = Model::new(kind, 256, 1);
        assert_eq!(one.session(0).generate(PROMPT, TOKENS, false).0, want, "{kind:?}, 1 thread");
    }
}

#[test]
fn keep_context_continues_the_recurrent_state() {
    for kind in KINDS {
        let m = Model::new(kind, 256, 2);
        let whole = m.session(0);
        let (want, want_r) = whole.generate(&format!("{PROMPT}{CONTINUATION}"), TOKENS, false);

        // The same tokens in two calls, the first one without generating.
        let split = m.session(0);
        let (nothing, first) = split.generate(PROMPT, 0, false);
        assert_eq!((nothing.as_str(), first.generated_tokens), ("", 0));
        assert_eq!(split.info().position, first.prompt_tokens as u64);
        let (text, second) = split.generate(CONTINUATION, TOKENS, true);
        assert_eq!(first.prompt_tokens + second.prompt_tokens, want_r.prompt_tokens, "{kind:?}");
        assert_eq!(text, want, "{kind:?}");

        // The earlier tokens matter: without them the continuation reads differently.
        assert_ne!(m.session(0).generate(CONTINUATION, TOKENS, false).0, want, "{kind:?}");
    }
}

#[test]
fn reset_and_new_prompts_clear_the_recurrent_state() {
    for kind in KINDS {
        let m = Model::new(kind, 256, 2);
        let fresh = m.session(0).generate(PROMPT, TOKENS, false).0;
        let s = m.session(0);
        s.generate(CONTINUATION, TOKENS, false);
        // A call without `KEEP_CONTEXT` starts over.
        assert_eq!(s.generate(PROMPT, TOKENS, false).0, fresh, "{kind:?}, new prompt");
        s.generate(CONTINUATION, TOKENS, true);
        s.reset();
        assert_eq!(s.info().position, 0);
        // After a reset the first `KEEP_CONTEXT` call sees an empty state too (it only leaves out the BOS token).
        let after_reset = s.generate(PROMPT, TOKENS, true).0;
        let untouched = m.session(0).generate(PROMPT, TOKENS, true).0;
        assert_eq!(after_reset, untouched, "{kind:?}, reset");
    }
}

#[test]
fn sessions_of_one_model_are_independent() {
    for kind in KINDS {
        let m = Model::new(kind, 256, 2);
        let alone = m.session(0);
        alone.generate(PROMPT, 0, false);
        let want = alone.generate(CONTINUATION, TOKENS, true).0;

        let (a, b) = (m.session(0), m.session(0));
        a.generate(PROMPT, 0, false);
        b.generate("Something else entirely.", TOKENS, false);
        assert_eq!(a.generate(CONTINUATION, TOKENS, true).0, want, "{kind:?}");
    }
}

#[test]
fn small_context_windows_fill_up() {
    for kind in KINDS {
        let m = Model::new(kind, 256, 1);
        let s = m.session(12);
        assert_eq!(s.info().context_length, 12);
        let (_, r) = s.generate("abc", 100, false);
        assert!(
            r.finish_reason == QUINTRIT_FINISH_CONTEXT_FULL || r.finish_reason == QUINTRIT_FINISH_EOS,
            "{kind:?}: {} tokens, reason {}",
            r.generated_tokens,
            r.finish_reason
        );
        assert!(s.info().position <= 12);
        let long = "x".repeat(20);
        expect_status(
            unsafe { quintrit_session_generate(s.0, long.as_ptr() as *const c_char, long.len(), null(), None, null_mut(), null_mut(), 0, null_mut(), null_mut()) },
            QUINTRIT_ERR_CONTEXT_OVERFLOW,
        );
    }
}

/// The hybrid models declare windows of hundreds of thousands of positions; the runtime allocates at most
/// [`MAX_HYBRID_CONTEXT`] of them, in the C API as in the engine.
#[test]
fn large_context_windows_are_capped() {
    for kind in KINDS {
        let m = Model::new(kind, 4 * MAX_HYBRID_CONTEXT, 1);
        let mut info: ModelInfo = unsafe { std::mem::zeroed() };
        info.struct_size = size_of::<ModelInfo>() as u32;
        expect_status(unsafe { quintrit_model_info(m.handle, &mut info) }, QUINTRIT_OK);
        assert_eq!(info.context_length as usize, MAX_HYBRID_CONTEXT, "{kind:?}");
        let engine = InferenceEngine::load_from_gguf(&m.path, 1, None).unwrap();
        assert_eq!(engine.context_length(), MAX_HYBRID_CONTEXT, "{kind:?}");

        assert_eq!(m.session(0).info().context_length as usize, MAX_HYBRID_CONTEXT, "{kind:?}");
        let too_big = SessionOptions { struct_size: size_of::<SessionOptions>() as u32, context_length: MAX_HYBRID_CONTEXT as u32 + 1 };
        let mut s: *mut SessionHandle = std::ptr::dangling_mut::<SessionHandle>();
        expect_status(unsafe { quintrit_session_create(m.handle, &too_big, &mut s) }, QUINTRIT_ERR_INVALID_ARGUMENT);
        assert!(s.is_null());
    }
}
