//! Runtime level in Rust on an NVIDIA GPU: load a ternary GGUF model onto a GPU, ask it a question and stream the answer.
//!
//! ```text
//! cargo run --release --features cuda --bin generate_gpu -- model.gguf ["question"] [gpu index]
//! ```
//!
//! Needs the CUDA toolkit at build time and an NVIDIA GPU of compute capability 8.0 or newer. The text is the same as the CPU path produces,
//! bit for bit.

use quintrit_runtime::{default_chat_stop_sequences, format_chat_prompt, ChatMessage, InferenceEngine, SamplingConfig};
use std::io::Write;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: generate_gpu model.gguf [\"question\"] [gpu index]");
        std::process::exit(2);
    };
    let question = args.next().unwrap_or_else(|| "What is ternary computing?".to_string());
    let gpu: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(0);

    // The weights are transcoded into the GPU layout while the file is read; the KV cache lives on the GPU.
    // `None` keeps the default context window (4096 tokens, or the model's maximum if that is smaller).
    let mut engine = InferenceEngine::load_from_gguf_on_gpu(&path, gpu, None)?;
    println!("running on {}", engine.gpu_device_name().unwrap_or_default());

    // The question in the chat format of the model, and the sequences that end an answer in that format.
    let architecture = engine.model.config.architecture;
    let message = ChatMessage { role: "user".to_string(), content: question, name: None };
    let prompt = format_chat_prompt(&[message], architecture);
    let stops = default_chat_stop_sequences(architecture);

    let text = engine.generate_streaming_with_stops(&prompt, 64, &SamplingConfig::greedy(), stops, |piece| {
        print!("{piece}");
        let _ = std::io::stdout().flush();
    })?;
    println!("\n[{} characters generated]", text.len());
    Ok(())
}
