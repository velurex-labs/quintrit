//! Shared by the integration tests of the server: a tiny synthetic model, a server on a free loopback port, a backend
//! that the test steers by hand, and a minimal HTTP client that can also hang up in the middle of a request.
#![allow(dead_code)]

use quintrit_format::decoders::i2_s::pack_gguf_i2_s;
use quintrit_format::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I2_S};
use quintrit_runtime::ops::f32_to_f16;
use quintrit_runtime::{
    FinishReason, GenerationOutcome, GenerationStats, InferenceEngine, ModelArchitecture, SamplingConfig,
};
use quintrit_server::{Backend, Server, ServerConfig};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

/// Longest a test waits for something that has to happen, unless it sets [`TestServer::patience`].
pub const PATIENCE: Duration = Duration::from_secs(60);
/// Long enough for a request on the loopback interface to reach the queue, or for the server to notice a hang-up.
pub const SETTLE: Duration = Duration::from_millis(400);

// ---------------------------------------------------------------------------------------------------------------------
// Synthetic model
// ---------------------------------------------------------------------------------------------------------------------

const HIDDEN: usize = 128;
const INTER: usize = 256;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
/// 256 byte tokens, `<s>`, `</s>` and a few spare ones.
const VOCAB: usize = 264;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

#[derive(Default)]
struct Gguf {
    meta: Vec<u8>,
    entries: u64,
    /// Name, shape, type and data of every tensor.
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

fn put_str(buffer: &mut Vec<u8>, s: &str) {
    buffer.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buffer.extend_from_slice(s.as_bytes());
}

impl Gguf {
    fn entry(&mut self, key: &str, kind: u32, value: &[u8]) {
        put_str(&mut self.meta, key);
        self.meta.extend_from_slice(&kind.to_le_bytes());
        self.meta.extend_from_slice(value);
        self.entries += 1;
    }
    fn string(&mut self, key: &str, v: &str) {
        let mut value = Vec::new();
        put_str(&mut value, v);
        self.entry(key, 8, &value);
    }
    fn u32(&mut self, key: &str, v: u32) {
        self.entry(key, 4, &v.to_le_bytes());
    }
    fn f32(&mut self, key: &str, v: f32) {
        self.entry(key, 6, &v.to_le_bytes());
    }
    fn strings(&mut self, key: &str, items: &[String]) {
        let mut value = Vec::new();
        value.extend_from_slice(&8u32.to_le_bytes());
        value.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            put_str(&mut value, item);
        }
        self.entry(key, 9, &value);
    }

    fn finish(&self) -> Vec<u8> {
        const ALIGN: usize = 32;
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.entries.to_le_bytes());
        out.extend_from_slice(&self.meta);
        let mut offset = 0usize;
        for (name, shape, kind, data) in &self.tensors {
            put_str(&mut out, name);
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for d in shape {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + data.len()).next_multiple_of(ALIGN);
        }
        out.resize(out.len().next_multiple_of(ALIGN), 0);
        for (_, _, _, data) in &self.tensors {
            out.extend_from_slice(data);
            out.resize(out.len().next_multiple_of(ALIGN), 0);
        }
        out
    }
}

/// The GPT-2 byte-to-unicode table: the vocabulary of a byte-level tokenizer.
fn byte_chars() -> Vec<char> {
    let printable: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut next = 256;
    (0..256u32)
        .map(|byte| {
            let code = if printable.contains(&byte) {
                byte
            } else {
                next += 1;
                next - 1
            };
            char::from_u32(code).unwrap()
        })
        .collect()
}

/// Writes a model of the `llama` architecture with random weights and a context window of `context` positions.
fn write_model(path: &Path, context: usize) {
    let mut random = Random(0x1234_5678_9ABC_DEF1);
    let mut g = Gguf::default();
    let mut tokens: Vec<String> = byte_chars().iter().map(char::to_string).collect();
    tokens.push("<s>".into());
    tokens.push("</s>".into());
    for i in tokens.len()..VOCAB {
        tokens.push(format!("<f{i}>"));
    }
    g.string("general.architecture", "llama");
    g.u32("llama.vocab_size", VOCAB as u32);
    g.u32("llama.embedding_length", HIDDEN as u32);
    g.u32("llama.feed_forward_length", INTER as u32);
    g.u32("llama.block_count", LAYERS as u32);
    g.u32("llama.attention.head_count", HEADS as u32);
    g.u32("llama.attention.head_count_kv", KV_HEADS as u32);
    g.f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
    g.f32("llama.rope.freq_base", 10000.0);
    g.u32("llama.context_length", context as u32);
    g.string("tokenizer.ggml.model", "gpt2");
    g.u32("tokenizer.ggml.bos_token_id", 256);
    g.u32("tokenizer.ggml.eos_token_id", 257);
    g.entry("tokenizer.ggml.add_bos_token", 7, &[1]);
    g.strings("tokenizer.ggml.tokens", &tokens);
    g.strings("tokenizer.ggml.merges", &[]);

    let table = |random: &mut Random| -> Vec<u8> {
        (0..HIDDEN * VOCAB)
            .flat_map(|_| f32_to_f16(((random.next() % 2001) as f32 / 1000.0 - 1.0) * 0.5).to_le_bytes())
            .collect()
    };
    let shape = vec![HIDDEN as u64, VOCAB as u64];
    let embedding = table(&mut random);
    g.tensors.push(("token_embd.weight".into(), shape.clone(), GGML_TYPE_F16, embedding));
    let output = table(&mut random);
    g.tensors.push(("output.weight".into(), shape, GGML_TYPE_F16, output));
    let ones: Vec<u8> = (0..HIDDEN).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    g.tensors.push(("output_norm.weight".into(), vec![HIDDEN as u64], GGML_TYPE_F32, ones.clone()));
    let head = HIDDEN / HEADS;
    for l in 0..LAYERS {
        for norm in ["attn_norm", "ffn_norm"] {
            g.tensors.push((format!("blk.{l}.{norm}.weight"), vec![HIDDEN as u64], GGML_TYPE_F32, ones.clone()));
        }
        for (name, rows, cols) in [
            ("attn_q", HEADS * head, HIDDEN),
            ("attn_k", KV_HEADS * head, HIDDEN),
            ("attn_v", KV_HEADS * head, HIDDEN),
            ("attn_output", HIDDEN, HEADS * head),
            ("ffn_gate", INTER, HIDDEN),
            ("ffn_up", INTER, HIDDEN),
            ("ffn_down", HIDDEN, INTER),
        ] {
            let trits: Vec<i8> = (0..rows * cols).map(|_| (random.next() % 3) as i8 - 1).collect();
            let mut data = pack_gguf_i2_s(&trits, rows, cols);
            data.extend_from_slice(&0.05f32.to_le_bytes());
            g.tensors.push((format!("blk.{l}.{name}.weight"), vec![cols as u64, rows as u64], GGML_TYPE_I2_S, data));
        }
    }
    std::fs::write(path, g.finish()).unwrap();
}

/// A synthetic model file that is removed on drop.
pub struct Model {
    directory: PathBuf,
    pub path: PathBuf,
}

impl Model {
    pub fn new(context: usize) -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!("quintrit-server-{}-{number}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("synthetic.gguf");
        write_model(&path, context);
        Self { directory, path }
    }

    pub fn engine(&self) -> InferenceEngine {
        InferenceEngine::load_from_gguf(&self.path, 1, None).unwrap()
    }

    pub fn server(&self, config: ServerConfig) -> TestServer {
        let path = self.path.clone();
        TestServer::new(config, move || InferenceEngine::load_from_gguf(&path, 1, None))
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A backend steered by the test
// ---------------------------------------------------------------------------------------------------------------------

pub const SCRIPTED_CONTEXT: usize = 100;

pub enum Command {
    /// Hands text to the server.
    Text(&'static str),
    Finish(FinishReason),
    Fail(&'static str),
    Panic,
}

#[derive(Debug, PartialEq)]
pub enum Seen {
    /// A generation has begun.
    Began { prompt: String, max_tokens: usize, seed: u64, stops: Vec<String> },
    /// The server asked the running generation to stop.
    Cancelled { prompt: String },
}

/// One token per byte; a generation waits for the commands of the test.
struct Scripted {
    arch: ModelArchitecture,
    context: usize,
    commands: Receiver<Command>,
    seen: Sender<Seen>,
}

impl Backend for Scripted {
    fn architecture(&self) -> ModelArchitecture {
        self.arch
    }

    fn context_length(&self) -> usize {
        self.context
    }

    fn prompt_token_count(&self, prompt: &str) -> usize {
        prompt.len()
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &SamplingConfig,
        stop_sequences: &[&str],
        callback: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationOutcome, String> {
        let began = Seen::Began {
            prompt: prompt.to_string(),
            max_tokens,
            seed: sampling.seed,
            stops: stop_sequences.iter().map(|s| s.to_string()).collect(),
        };
        self.seen.send(began).unwrap();
        let mut text = String::new();
        let mut generated_tokens = 0;
        let finish_reason = loop {
            let piece = match self.commands.recv_timeout(Duration::from_millis(5)) {
                Ok(Command::Text(piece)) => {
                    generated_tokens += 1;
                    piece
                }
                Ok(Command::Finish(reason)) => break reason,
                Ok(Command::Fail(error)) => return Err(error.to_string()),
                Ok(Command::Panic) => panic!("scripted panic"),
                Err(RecvTimeoutError::Timeout) => "",
                Err(RecvTimeoutError::Disconnected) => break FinishReason::Cancelled,
            };
            text.push_str(piece);
            if !callback(piece) {
                let _ = self.seen.send(Seen::Cancelled { prompt: prompt.to_string() });
                break FinishReason::Cancelled;
            }
        };
        let stats = GenerationStats {
            prompt_tokens: prompt.len(),
            reused_prompt_tokens: 0,
            generated_tokens,
            ..GenerationStats::default()
        };
        Ok(GenerationOutcome { text, finish_reason, stats })
    }
}

/// The side of [`Scripted`] that the test holds.
pub struct Script {
    commands: Sender<Command>,
    seen: Receiver<Seen>,
}

impl Script {
    pub fn server(config: ServerConfig) -> (TestServer, Script) {
        Self::server_with_arch_and_context(config, ModelArchitecture::BitNet, SCRIPTED_CONTEXT)
    }

    pub fn server_with_arch(config: ServerConfig, arch: ModelArchitecture) -> (TestServer, Script) {
        Self::server_with_arch_and_context(config, arch, 4096)
    }

    pub fn server_with_arch_and_context(
        config: ServerConfig,
        arch: ModelArchitecture,
        context: usize,
    ) -> (TestServer, Script) {
        let (commands, command_receiver) = channel();
        let (seen_sender, seen) = channel();
        let server = TestServer::new(config, move || {
            Ok(Scripted { arch, context, commands: command_receiver, seen: seen_sender })
        });
        (server, Script { commands, seen })
    }

    pub fn send(&self, command: Command) {
        self.commands.send(command).unwrap();
    }

    pub fn next(&self) -> Seen {
        self.seen.recv_timeout(PATIENCE).expect("the backend does something")
    }

    /// Waits for the next generation and returns its prompt.
    pub fn began(&self) -> String {
        match self.next() {
            Seen::Began { prompt, .. } => prompt,
            other => panic!("expected a new generation, saw {other:?}"),
        }
    }

    pub fn nothing_happens(&self) {
        assert_eq!(self.seen.recv_timeout(SETTLE), Err(RecvTimeoutError::Timeout));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Server and client
// ---------------------------------------------------------------------------------------------------------------------

/// A server on a free port of the loopback interface, shut down on drop.
pub struct TestServer {
    pub address: SocketAddr,
    /// Longest a connection waits for the next bytes of an answer.
    pub patience: Duration,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl TestServer {
    pub fn new<B, F>(config: ServerConfig, load: F) -> Self
    where
        B: Backend + 'static,
        F: FnOnce() -> Result<B, String> + Send + 'static,
    {
        let server = Server::start(config, load).unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let (listening, address) = channel();
        let thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            runtime.block_on(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                listening.send(listener.local_addr().unwrap()).unwrap();
                server.serve(listener, async { let _ = stopped.await; }).await.unwrap();
            });
        });
        let address = address.recv_timeout(PATIENCE).unwrap();
        Self { address, patience: PATIENCE, stop: Some(stop), thread: Some(thread) }
    }

    /// Asks the server to shut down without waiting for it.
    pub fn shut_down(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }

    /// Waits until the server has ended.
    pub fn join(&mut self) {
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }

    pub fn get(&self, path: &str) -> Response {
        self.request("GET", path, &[], b"").response()
    }

    pub fn post(&self, path: &str, body: &Value) -> Response {
        self.start_post(path, body).response()
    }

    /// Sends a JSON request and returns without reading the answer.
    pub fn start_post(&self, path: &str, body: &Value) -> Connection {
        self.request("POST", path, &[("Content-Type", "application/json")], body.to_string().as_bytes())
    }

    pub fn request(&self, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Connection {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream.set_read_timeout(Some(self.patience)).unwrap();
        let mut head = format!("{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n", self.address);
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        stream.write_all(head.as_bytes()).unwrap();
        // A server that refuses a body that is too large may close before it has all of it.
        let _ = stream.write_all(body);
        Connection { stream, received: Vec::new() }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.shut_down();
        // A test that failed must not hang on a request that is still running.
        if !std::thread::panicking() {
            self.join();
        }
    }
}

/// A request that has been sent. Dropping it hangs up.
pub struct Connection {
    stream: TcpStream,
    received: Vec<u8>,
}

impl Connection {
    /// Reads until the received bytes contain `text`.
    pub fn wait_for(&mut self, text: &str) {
        while !String::from_utf8_lossy(&self.received).contains(text) {
            let mut buffer = [0u8; 4096];
            let n = self.stream.read(&mut buffer).expect("the server answers");
            assert!(n > 0, "the connection ended before {text:?}: {}", String::from_utf8_lossy(&self.received));
            self.received.extend_from_slice(&buffer[..n]);
        }
    }

    /// Reads the whole response.
    pub fn response(mut self) -> Response {
        let mut buffer = [0u8; 4096];
        loop {
            match self.stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => self.received.extend_from_slice(&buffer[..n]),
                // A reset after the complete answer, as for a refused body.
                Err(_) if !self.received.is_empty() => break,
                Err(e) => panic!("no response: {e}"),
            }
        }
        Response::parse(&self.received)
    }
}

#[derive(Debug)]
pub struct Response {
    pub status: u16,
    headers: Vec<(String, String)>,
    pub body: String,
}

impl Response {
    fn parse(bytes: &[u8]) -> Self {
        let split = bytes.windows(4).position(|w| w == b"\r\n\r\n").expect("a complete header");
        let head = std::str::from_utf8(&bytes[..split]).unwrap();
        let mut lines = head.lines();
        let status = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
        let headers: Vec<(String, String)> = lines
            .filter_map(|l| l.split_once(':'))
            .map(|(n, v)| (n.to_ascii_lowercase(), v.trim().to_string()))
            .collect();
        let mut body = bytes[split + 4..].to_vec();
        if headers.iter().any(|(n, v)| n == "transfer-encoding" && v.contains("chunked")) {
            let mut rest = &body[..];
            let mut joined = Vec::new();
            while let Some(end) = rest.windows(2).position(|w| w == b"\r\n") {
                let size = usize::from_str_radix(std::str::from_utf8(&rest[..end]).unwrap().trim(), 16).unwrap();
                if size == 0 {
                    break;
                }
                joined.extend_from_slice(&rest[end + 2..end + 2 + size]);
                rest = &rest[end + 4 + size..];
            }
            body = joined;
        }
        Self { status, headers, body: String::from_utf8(body).unwrap() }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// The body of a successful response.
    pub fn ok(&self) -> Value {
        assert_eq!(self.status, 200, "{}", self.body);
        self.json()
    }

    /// Checks the status and the shape of an error response and returns its code.
    pub fn error(&self, status: u16) -> String {
        assert_eq!(self.status, status, "{}", self.body);
        let json = self.json();
        let error = &json["error"];
        let kind = match status {
            401 => "authentication_error",
            429 => "rate_limit_error",
            500 => "server_error",
            _ => "invalid_request_error",
        };
        assert_eq!(error["type"], kind, "{json}");
        assert!(!error["message"].as_str().unwrap().is_empty(), "{json}");
        error["code"].as_str().unwrap().to_string()
    }

    /// The data of the server-sent events of a stream.
    pub fn events(&self) -> Vec<String> {
        assert_eq!(self.status, 200, "{}", self.body);
        assert_eq!(self.header("content-type"), Some("text/event-stream"), "{}", self.body);
        self.body.lines().filter_map(|l| l.strip_prefix("data: ")).map(str::to_string).collect()
    }

    /// The chunks of a complete stream, without the closing `[DONE]`.
    pub fn chunks(&self) -> Vec<Value> {
        let mut events = self.events();
        assert_eq!(events.pop().as_deref(), Some("[DONE]"), "{}", self.body);
        events.iter().map(|e| serde_json::from_str(e).unwrap()).collect()
    }
}
