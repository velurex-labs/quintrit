//! Runtime level in Rust: load a ternary GGUF model, ask it a question and stream the answer to the terminal.
//!
//! ```text
//! cargo run --release --bin generate -- model.gguf ["question"]
//! ```

use quintrit_runtime::{
    default_chat_stop_sequences, format_chat_prompt, ChatMessage, InferenceEngine, SamplingConfig, TernaryKernelType,
};
use std::io::Write;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: generate model.gguf [\"question\"]");
        std::process::exit(2);
    };
    let question = args.next().unwrap_or_else(|| "What is ternary computing?".to_string());

    // The library is silent; uncomment to see the loading progress.
    // quintrit_runtime::set_verbose(true);

    // Loading transcodes the weights into RAM. Threads: 0 would not be valid here, so use the available cores.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut engine = InferenceEngine::load_from_gguf(&path, threads, Some(TernaryKernelType::QuintritLut))?;

    // The question in the chat format of the model, and the sequences that end an answer in that format.
    let architecture = engine.model.config.architecture;
    let message = ChatMessage { role: "user".to_string(), content: question, name: None };
    let prompt = format_chat_prompt(&[message], architecture);
    let stops = default_chat_stop_sequences(architecture);

    // Greedy decoding is deterministic; the closure receives every piece of text as soon as it exists.
    let text = engine.generate_streaming_with_stops(&prompt, 64, &SamplingConfig::greedy(), stops, |piece| {
        print!("{piece}");
        let _ = std::io::stdout().flush();
    })?;
    println!("\n[{} characters generated]", text.len());
    Ok(())
}
