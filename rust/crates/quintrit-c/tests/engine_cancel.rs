//! `InferenceEngine::generate_cancellable` of the Rust engine (`quintrit-runtime`) on the tiny synthetic model of the C
//! API tests: finish reasons, token counts, cancellation in the prompt and in the answer, and the KV cache that stays
//! usable after a cancelled call.

mod common;

use common::synth::*;
use quintrit_runtime::{FinishReason, GenerationOutcome, InferenceEngine, SamplingConfig};

/// A context window that leaves room for long prompts and answers.
const ROOM: usize = 200;

fn engine(tag: &str, context: usize) -> (TempDir, InferenceEngine, InferenceEngine) {
    let dir = TempDir::new(tag);
    let path = dir.path("model.gguf");
    write_model_with_context(&path, 21, &Flaws::default(), context);
    let load = || InferenceEngine::load_from_gguf(&path, 1, None).unwrap();
    let (first, second) = (load(), load());
    (dir, first, second)
}

fn sampled(seed: u64) -> SamplingConfig {
    SamplingConfig { temperature: 0.8, top_k: 40, top_p: 0.95, seed }
}

/// Calls of the callback that a prompt of `tokens` tokens takes with `reused` of them in the cache: one before every
/// step of the prompt (a token, or a chunk of the batched prompt pass on this CPU) and one before its last token.
fn prompt_calls(engine: &InferenceEngine, tokens: usize, reused: usize) -> usize {
    (tokens - 1 - reused).div_ceil(engine.prefill_step_len()) + 1
}

/// Generates to the end and checks that the callback saw exactly the returned text.
fn run(
    engine: &mut InferenceEngine,
    prompt: &str,
    max_tokens: usize,
    sampling: &SamplingConfig,
    stops: &[&str],
) -> GenerationOutcome {
    let mut seen = String::new();
    let outcome = engine
        .generate_cancellable(prompt, max_tokens, sampling, stops, |text| {
            seen.push_str(text);
            true
        })
        .unwrap();
    assert_eq!(seen, outcome.text);
    assert_eq!(outcome.stats, engine.last_generation_stats());
    outcome
}

/// The result with an empty cache.
fn fresh(engine: &mut InferenceEngine, prompt: &str, max_tokens: usize, sampling: &SamplingConfig) -> GenerationOutcome {
    engine.kv_cache.reset();
    run(engine, prompt, max_tokens, sampling, &[])
}

#[test]
fn the_result_equals_the_generation_without_cancellation() {
    let (_dir, mut a, mut b) = engine("cancel-equal", ROOM);
    for sampling in [SamplingConfig::greedy(), sampled(5), sampled(6)] {
        for (prompt, max_tokens) in [("hi", 12), ("a longer prompt, please", 30), ("x", 0)] {
            a.kv_cache.reset();
            b.kv_cache.reset();
            let plain = b.generate_streaming(prompt, max_tokens, &sampling, |_| {}).unwrap();
            let outcome = run(&mut a, prompt, max_tokens, &sampling, &[]);
            assert_eq!(outcome.text, plain, "{prompt:?}");
            let (mine, theirs) = (outcome.stats, b.last_generation_stats());
            assert_eq!(mine.prompt_tokens, theirs.prompt_tokens);
            assert_eq!(mine.generated_tokens, theirs.generated_tokens);
            assert_eq!(mine.prompt_tokens, a.prompt_token_count(prompt));
            assert_eq!(a.kv_cache.len(), b.kv_cache.len(), "both leave the same positions behind");
        }
    }
    assert_eq!(a.context_length(), ROOM);
    // The byte-level vocabulary: one token per byte, after the beginning-of-sequence token.
    assert_eq!(a.prompt_token_count("abc"), 4);
}

#[test]
fn the_callback_is_asked_for_every_step_and_token() {
    let (_dir, mut a, _) = engine("cancel-calls", ROOM);
    let greedy = SamplingConfig::greedy();
    let mut calls = 0;
    // A stop sequence that never appears, but whose beginning may: text is held back and the calls go on.
    let outcome = a
        .generate_cancellable("abcdef", 10, &greedy, &["\u{1}never"], |_| {
            calls += 1;
            true
        })
        .unwrap();
    let prompt = prompt_calls(&a, outcome.stats.prompt_tokens, 0);
    assert!(calls >= prompt + outcome.stats.generated_tokens, "{calls} calls");
}

#[test]
fn finish_reasons() {
    let (_dir, mut a, _) = engine("cancel-reasons", CONTEXT);
    let greedy = SamplingConfig::greedy();

    // Find a prompt whose greedy answer neither ends early nor is empty.
    let (prompt, long) = (0..200)
        .map(|i| format!("p{i}"))
        .find_map(|p| {
            let outcome = fresh(&mut a, &p, 8, &greedy);
            (outcome.finish_reason == FinishReason::MaxTokens && outcome.text.len() >= 4).then_some((p, outcome))
        })
        .expect("a random model rarely ends within 8 tokens");
    assert_eq!(long.stats.generated_tokens, 8);

    // A stop sequence taken from the answer cuts it off before the sequence.
    let at = long.text.char_indices().nth(2).unwrap().0;
    let stop: String = long.text[at..].chars().take(2).collect();
    a.kv_cache.reset();
    let stopped = run(&mut a, &prompt, 8, &greedy, &[&stop]);
    assert_eq!(stopped.finish_reason, FinishReason::StopSequence);
    assert_eq!(stopped.text, long.text[..long.text.find(&stop).unwrap()]);

    // The context window ends the answer; with a limit that ends at the same token the limit is the reason.
    let prompt = "q".repeat(CONTEXT - 4);
    let (prompt_tokens, room) = (a.prompt_token_count(&prompt), CONTEXT);
    assert!(prompt_tokens < room);
    let full = (0..200)
        .map(|seed| (seed, fresh(&mut a, &prompt, 1000, &sampled(seed))))
        .find(|(_, o)| o.finish_reason == FinishReason::ContextFull)
        .expect("some seed reaches the end of the context window");
    assert_eq!(prompt_tokens + full.1.stats.generated_tokens, room + 1, "the last token is sampled, not computed");
    let exact = fresh(&mut a, &prompt, full.1.stats.generated_tokens, &sampled(full.0));
    assert_eq!(exact.finish_reason, FinishReason::MaxTokens);

    // The end-of-sequence token is one of 264, so some seed produces it.
    let ended = (0..2000)
        .map(|seed| fresh(&mut a, "end?", 40, &SamplingConfig { temperature: 50.0, top_k: 0, top_p: 1.0, seed }))
        .find(|o| o.finish_reason == FinishReason::EndOfSequence)
        .expect("some seed produces the end-of-sequence token");
    assert!(ended.stats.generated_tokens < 40);

    let nothing = fresh(&mut a, "zero", 0, &greedy);
    assert_eq!((nothing.finish_reason, nothing.text.as_str()), (FinishReason::MaxTokens, ""));
}

#[test]
fn cancelling_in_the_prompt_leaves_a_usable_cache() {
    let (_dir, mut a, mut reference) = engine("cancel-prompt", ROOM);
    // Long enough for several steps of the batched prompt pass as well.
    let prompt = "cancel me somewhere, in this step of the prompt or in a later one of the same long prompt";
    let tokens = a.prompt_token_count(prompt);
    let step = a.prefill_step_len();
    for sampling in [SamplingConfig::greedy(), sampled(9)] {
        let want = fresh(&mut reference, prompt, 10, &sampling);
        for allowed in 0..prompt_calls(&a, tokens, 0) {
            a.kv_cache.reset();
            let mut calls = 0;
            let cancelled = a
                .generate_cancellable(prompt, 10, &sampling, &[], |text| {
                    assert!(text.is_empty());
                    calls += 1;
                    calls <= allowed
                })
                .unwrap();
            assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
            assert_eq!((cancelled.text.as_str(), cancelled.stats.generated_tokens), ("", 0));
            let computed = (allowed * step).min(tokens - 1);
            assert_eq!(a.kv_cache.len(), computed, "the steps of the {allowed} calls that were allowed to continue");

            let resumed = run(&mut a, prompt, 10, &sampling, &[]);
            assert_eq!(resumed.stats.reused_prompt_tokens, computed);
            assert_eq!(resumed.text, want.text, "cancelled after {allowed} steps of the prompt");
        }
    }
}

#[test]
fn cancelling_in_the_answer_leaves_a_usable_cache() {
    let (_dir, mut a, mut reference) = engine("cancel-answer", ROOM);
    let prompt = "tell me";
    let tokens = a.prompt_token_count(prompt);
    let in_prompt = prompt_calls(&a, tokens, 0);
    for sampling in [SamplingConfig::greedy(), sampled(4)] {
        let want = fresh(&mut reference, prompt, 20, &sampling);
        for allowed in [0, 1, 5] {
            a.kv_cache.reset();
            let mut seen = String::new();
            let mut calls = 0;
            let cancelled = a
                .generate_cancellable(prompt, 20, &sampling, &[], |text| {
                    seen.push_str(text);
                    calls += 1;
                    // The calls of the prompt; then `allowed` more calls may continue.
                    calls <= in_prompt + allowed
                })
                .unwrap();
            assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
            assert_eq!(cancelled.text, seen);
            assert!(want.text.starts_with(&seen), "{seen:?} is the start of {:?}", want.text);
            assert_eq!(cancelled.stats.generated_tokens, allowed + 1);
            assert_eq!(a.kv_cache.len(), tokens + allowed);

            // A continuation of the cancelled sequence, and the same prompt again.
            let longer = format!("{prompt}{seen} and then");
            let next = run(&mut a, &longer, 10, &sampling, &[]);
            assert_eq!(next.text, fresh(&mut reference, &longer, 10, &sampling).text);
            assert_eq!(run(&mut a, prompt, 20, &sampling, &[]).text, want.text);
        }
    }
}

#[test]
fn a_prompt_that_does_not_fit_is_an_error_and_keeps_the_cache() {
    let (_dir, mut a, _) = engine("cancel-overflow", CONTEXT);
    let greedy = SamplingConfig::greedy();
    run(&mut a, "short", 4, &greedy, &[]);
    let cached = a.kv_cache.len();
    let error = a.generate_cancellable(&"y".repeat(CONTEXT), 4, &greedy, &[], |_| true).unwrap_err();
    assert!(error.contains("context window"), "{error}");
    assert_eq!(a.kv_cache.len(), cached);
}
