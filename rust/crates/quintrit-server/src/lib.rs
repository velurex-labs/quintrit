//! # Quintrit HTTP server (`quintrit-server`)
//!
//! Serves one model of the Quintrit runtime over HTTP with a subset of the OpenAI API: `GET /health`,
//! `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`,
//! and `POST /v1/embeddings`, with and without streaming. The binary
//! `quintrit-server` is the usual way to run it; this library is what the binary is made of, for programs that load the
//! engine themselves or serve the routes next to their own.
//!
//! One worker thread owns the engine and processes one request at a time; further requests wait in a first-in,
//! first-out queue of bounded length. A request whose client disconnects is cancelled, whether it is still waiting,
//! computing its prompt or generating.
//!
//! The request fields, the responses and the security model are described in the README of the crate.
//!
//! ```no_run
//! use quintrit_runtime::InferenceEngine;
//! use quintrit_server::{Server, ServerConfig};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let config = ServerConfig { model_id: "my-model".to_string(), ..ServerConfig::default() };
//! // The closure runs on the worker thread, which owns the engine from then on.
//! let server = Server::start(config, || InferenceEngine::load_from_gguf("model.gguf", 8, None))?;
//! let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
//! server.serve(listener, async { let _ = tokio::signal::ctrl_c().await; }).await?;
//! # Ok(())
//! # }
//! ```

mod api;
mod backend;
mod error;
mod prompt;
mod queue;
mod request;
mod responses;
mod server;
mod tools;

pub use backend::Backend;
pub use request::{MAX_STOP_SEQUENCES, MAX_STOP_SEQUENCE_BYTES};
pub use server::{Server, ServerConfig, MAX_REQUEST_BYTES, SHUTDOWN_GRACE};
pub use tools::ThinkingMode;

/// Compiles the Rust examples of the crate README as doctests, so that they cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
