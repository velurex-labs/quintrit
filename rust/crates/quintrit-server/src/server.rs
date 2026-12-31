//! The HTTP side: routes, authentication, cross-origin policy, and the translation between the events of the worker
//! and the responses.
//!
//! Security model: every request under `/v1/` must carry the API key as `Authorization: Bearer <key>` when one is
//! configured; `/health` stays open. Cross-origin browser access is off unless origins are allowed. The request body,
//! the stop sequences and the sampling parameters are bounded, and the body must be declared as JSON, so that a web
//! page of another origin cannot start a generation with a request that a browser sends without asking first.

use crate::api::*;
use crate::backend::Backend;
use crate::error::ApiError;
use crate::queue::{work, Event, Queue, Ticket};
use crate::request::{self, Defaults, GenerationRequest};
use crate::responses;
use crate::tools::{parse_output, tool_dialect, StreamParser, StreamPiece, ThinkingMode, ToolDialect, ToolSpec};
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use axum::{Json, Router};
use quintrit_runtime::{GenerationOutcome, ModelArchitecture};
use serde::Serialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::{Future, IntoFuture};
use std::hash::{BuildHasher, RandomState};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::UnboundedReceiver;
use tower_http::cors::{AllowHeaders, AllowOrigin, CorsLayer};

/// Default largest accepted request body, in bytes (16 MiB).
pub const MAX_REQUEST_BYTES: usize = 16 << 20;
/// How long [`Server::serve`] waits for open connections to end after it has been told to shut down.
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

/// Settings of a [`Server`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Name under which `/v1/models` lists the model and which every response reports.
    pub model_id: String,
    /// Key that requests under `/v1/` must present as a bearer token; `None` accepts every request.
    pub api_key: Option<String>,
    /// Origins that browser pages may call the API from, such as `http://localhost:3000`, or `*` for every origin.
    /// Empty means no cross-origin access.
    pub cors_origins: Vec<String>,
    /// Number of requests that may wait while one is being processed; a further one is refused with `429`.
    pub max_queue: usize,
    /// Token limit of a request that names none.
    pub default_max_tokens: usize,
    /// Maximum accepted HTTP request body size, in bytes.
    pub max_body_bytes: usize,
    /// Default policy for `<think>...</think>` blocks when a request does not specify one explicitly.
    pub default_thinking: ThinkingMode,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_id: "quintrit".to_string(),
            api_key: None,
            cors_origins: Vec::new(),
            max_queue: 32,
            default_max_tokens: 512,
            max_body_bytes: MAX_REQUEST_BYTES,
            default_thinking: ThinkingMode::Auto,
        }
    }
}

struct App {
    config: ServerConfig,
    architecture: ModelArchitecture,
    queue: Arc<Queue>,
    /// Start of the server, in seconds since 1970.
    started: u64,
    /// Random for every run of the server; distinguishes the identifiers and seeds of different runs.
    run: u64,
    requests: AtomicU64,
}

impl App {
    /// A number for a new request: its sequence number and a seed that differs between requests and between runs.
    fn next_request(&self) -> (u64, u64) {
        let number = self.requests.fetch_add(1, Ordering::Relaxed);
        (number, mix(self.run.wrapping_add(number)))
    }
}

/// The finalizer of SplitMix64, a bijection that spreads neighbouring numbers over all 64 bits.
fn mix(value: u64) -> u64 {
    let mut x = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

/// A running worker with its queue, and the routes that feed it. Dropping the server stops the worker.
pub struct Server {
    app: Arc<App>,
    cors: Option<CorsLayer>,
    worker: Option<JoinHandle<()>>,
}

impl Server {
    /// Starts the worker thread, runs `load` on it and waits for the model to be ready. The backend never leaves that
    /// thread, so it does not have to be `Send`.
    ///
    /// # Errors
    /// The error of `load`, an origin that is not a valid header value, or a thread that cannot be started.
    pub fn start<B, F>(config: ServerConfig, load: F) -> Result<Self, String>
    where
        B: Backend + 'static,
        F: FnOnce() -> Result<B, String> + Send + 'static,
    {
        let cors = cors_layer(&config.cors_origins)?;
        let queue = Arc::new(Queue::new(config.max_queue));
        let (ready, loaded) = std::sync::mpsc::channel();
        let worker_queue = Arc::clone(&queue);
        let worker = std::thread::Builder::new()
            .name("quintrit-inference".to_string())
            .spawn(move || {
                let mut backend = match load() {
                    Ok(backend) => backend,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let _ = ready.send(Ok(backend.architecture()));
                work(&mut backend, &worker_queue);
            })
            .map_err(|e| format!("cannot start the inference thread: {e}"))?;
        let architecture = loaded.recv().map_err(|_| "the inference thread ended while loading".to_string())??;
        let started = unix_time();
        let app = Arc::new(App {
            config,
            architecture,
            queue,
            started,
            run: RandomState::new().hash_one(started),
            requests: AtomicU64::new(0),
        });
        Ok(Self { app, cors, worker: Some(worker) })
    }

    /// The routes of the server, for use with [`Server::serve`] or inside a larger application. The routes work while
    /// the `Server` is alive.
    pub fn router(&self) -> Router {
        let mut router = Router::new()
            .route("/health", get(health))
            .route("/v1/models", get(models))
            .route("/v1/models/{id}", get(model_by_id))
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(completions))
            .route("/v1/responses", post(responses_handler))
            .route("/v1/embeddings", post(embeddings))
            .fallback(unknown_route)
            .method_not_allowed_fallback(unknown_route)
            .layer(DefaultBodyLimit::max(self.app.config.max_body_bytes))
            .layer(from_fn_with_state(Arc::clone(&self.app), require_api_key));
        // The outermost layer: it answers the preflight requests, which carry no key, and adds its headers to errors.
        if let Some(cors) = &self.cors {
            router = router.layer(cors.clone());
        }
        router.with_state(Arc::clone(&self.app))
    }

    /// Serves the routes on `listener` until `shutdown` completes. Then no new connections are accepted, the waiting
    /// and the running request fail, and the call returns when the open connections have ended, at the latest after
    /// [`SHUTDOWN_GRACE`].
    ///
    /// # Errors
    /// The I/O errors of the HTTP server.
    pub async fn serve<S>(self, listener: tokio::net::TcpListener, shutdown: S) -> std::io::Result<()>
    where
        S: Future<Output = ()> + Send + 'static,
    {
        let queue = Arc::clone(&self.app.queue);
        let (stopping, stopped) = tokio::sync::oneshot::channel();
        let shutdown = async move {
            shutdown.await;
            queue.shut_down();
            let _ = stopping.send(());
        };
        // Without this, small chunks of a stream wait for the acknowledgement of the previous one.
        let listener = listener.tap_io(|stream| {
            let _ = stream.set_nodelay(true);
        });
        let server = axum::serve(listener, self.router()).with_graceful_shutdown(shutdown).into_future();
        tokio::select! {
            result = server => result,
            () = async {
                let _ = stopped.await;
                tokio::time::sleep(SHUTDOWN_GRACE).await;
            } => Ok(()),
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.app.queue.shut_down();
        if let Some(worker) = self.worker.take() {
            // A worker that panicked has already reported it.
            let _ = worker.join();
        }
    }
}

fn cors_layer(origins: &[String]) -> Result<Option<CorsLayer>, String> {
    if origins.is_empty() {
        return Ok(None);
    }
    let allowed = if origins.iter().any(|o| o == "*") {
        AllowOrigin::any()
    } else {
        let values = origins
            .iter()
            .map(|o| HeaderValue::from_str(o).map_err(|_| format!("'{o}' is not a valid origin")))
            .collect::<Result<Vec<_>, _>>()?;
        AllowOrigin::list(values)
    };
    Ok(Some(
        CorsLayer::new()
            .allow_origin(allowed)
            .allow_methods([Method::GET, Method::POST])
            // Client libraries add headers of their own; the origin is what is restricted.
            .allow_headers(AllowHeaders::mirror_request()),
    ))
}

/// Whether `presented` equals `key`, in a time that depends on the length of `presented` only.
fn same_secret(presented: &[u8], key: &[u8]) -> bool {
    if key.is_empty() {
        return false;
    }
    let mut difference = presented.len() ^ key.len();
    for (i, &byte) in presented.iter().enumerate() {
        difference |= usize::from(byte ^ key[i % key.len()]);
    }
    std::hint::black_box(difference) == 0
}

async fn require_api_key(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let path = request.uri().path();
    if let Some(key) = &app.config.api_key
        && (path == "/v1" || path.starts_with("/v1/"))
    {
        let token = request
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.as_bytes().split_at_checked(7))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case(b"bearer "))
            .map(|(_, token)| token);
        if !token.is_some_and(|token| same_secret(token, key.as_bytes())) {
            return ApiError::unauthorized().into_response();
        }
    }
    next.run(request).await
}

async fn unknown_route(method: Method, request: Request) -> ApiError {
    ApiError::not_found(format!("unknown route: {method} {}", request.uri().path()))
}

async fn health(State(app): State<Arc<App>>) -> Result<Json<Value>, ApiError> {
    if !app.queue.is_open() {
        return Err(ApiError::internal("the inference worker has stopped"));
    }
    Ok(Json(serde_json::json!({ "status": "ok" })))
}

fn model_card(app: &App) -> ModelCard {
    let reasoning_efforts = tool_dialect(app.architecture)
        .map(|_| vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
    ModelCard {
        id: app.config.model_id.clone(),
        object: "model",
        created: app.started,
        owned_by: "quintrit",
        reasoning_efforts,
    }
}

async fn models(State(app): State<Arc<App>>) -> Json<ModelList> {
    Json(ModelList { object: "list", data: vec![model_card(&app)] })
}

async fn model_by_id(State(app): State<Arc<App>>, AxumPath(id): AxumPath<String>) -> Result<Json<ModelCard>, ApiError> {
    if id == app.config.model_id {
        Ok(Json(model_card(&app)))
    } else {
        Err(ApiError::not_found(format!("model '{id}' not found")))
    }
}

/// The two generation routes, which differ in the shape of their request and of their answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Api {
    Chat,
    Completion,
}

async fn chat_completions(State(app): State<Arc<App>>, body: Result<Json<Value>, JsonRejection>) -> Response {
    generate(app, Api::Chat, body).await.unwrap_or_else(IntoResponse::into_response)
}

async fn completions(State(app): State<Arc<App>>, body: Result<Json<Value>, JsonRejection>) -> Response {
    generate(app, Api::Completion, body).await.unwrap_or_else(IntoResponse::into_response)
}

async fn responses_handler(State(app): State<Arc<App>>, body: Result<Json<Value>, JsonRejection>) -> Response {
    responses_inner(app, body).await.unwrap_or_else(IntoResponse::into_response)
}

async fn responses_inner(app: Arc<App>, body: Result<Json<Value>, JsonRejection>) -> Result<Response, ApiError> {
    let Json(body) = body.map_err(|r| body_error(r, app.config.max_body_bytes))?;
    let (number, seed) = app.next_request();
    let defaults = Defaults {
        max_tokens: app.config.default_max_tokens,
        seed,
        thinking: app.config.default_thinking,
    };
    let request = responses::parse_request(&body, app.architecture, defaults)?;
    let stream = request.stream;
    let thinking_open = request.thinking_open;
    let tool_dialect = request.tool_dialect;
    let tools = request.tools.clone();
    let parallel_tool_calls = request.parallel_tool_calls;

    let (ticket, mut events) = app.queue.submit(request)?;
    match events.recv().await {
        Some(Event::Started) => {}
        Some(Event::Failed(error)) => return Err(error),
        _ => return Err(ApiError::internal("the inference worker has stopped")),
    }
    let request_hash = mix(app.run ^ number.rotate_left(32));
    let id = format!("resp_{request_hash:016x}");
    let created = unix_time();
    let model = app.config.model_id.clone();

    if stream {
        let parser = (thinking_open || tool_dialect.is_some())
            .then(|| StreamParser::new(thinking_open, tool_dialect, tools));
        return Ok(responses::stream_response(
            id,
            created,
            model,
            request_hash,
            parser,
            parallel_tool_calls,
            ticket,
            events,
            tool_call_id,
        ));
    }
    loop {
        match events.recv().await {
            Some(Event::Finished(outcome)) => {
                return responses::whole_response(
                    id,
                    created,
                    model,
                    request_hash,
                    outcome,
                    thinking_open,
                    tool_dialect,
                    &tools,
                    parallel_tool_calls,
                    tool_call_id,
                );
            }
            Some(Event::Failed(error)) => return Err(error),
            Some(Event::Started | Event::Text(_)) => {}
            Some(Event::Embedded(_)) => {
                return Err(ApiError::internal("unexpected embedding event on responses request"));
            }
            None => return Err(ApiError::internal("the inference worker has stopped")),
        }
    }
}

async fn embeddings(State(app): State<Arc<App>>, body: Result<Json<Value>, JsonRejection>) -> Response {
    embeddings_inner(app, body).await.unwrap_or_else(IntoResponse::into_response)
}

async fn embeddings_inner(app: Arc<App>, body: Result<Json<Value>, JsonRejection>) -> Result<Response, ApiError> {
    let Json(body) = body.map_err(|r| body_error(r, app.config.max_body_bytes))?;
    let request = request::embedding(&body)?;
    let (_ticket, mut events) = app.queue.submit_embed(request)?;
    match events.recv().await {
        Some(Event::Started) => {}
        Some(Event::Failed(error)) => return Err(error),
        _ => return Err(ApiError::internal("the inference worker has stopped")),
    }
    match events.recv().await {
        Some(Event::Embedded(results)) => {
            let mut prompt_tokens = 0usize;
            let data = results
                .into_iter()
                .enumerate()
                .map(|(index, res)| {
                    prompt_tokens += res.prompt_tokens;
                    EmbeddingData { object: "embedding", embedding: res.embedding, index }
                })
                .collect();
            Ok(Json(EmbeddingResponse {
                object: "list",
                data,
                model: app.config.model_id.clone(),
                usage: EmbeddingUsage { prompt_tokens, total_tokens: prompt_tokens },
            })
            .into_response())
        }
        Some(Event::Failed(error)) => Err(error),
        _ => Err(ApiError::internal("the inference worker has stopped")),
    }
}

fn body_error(rejection: JsonRejection, max_bytes: usize) -> ApiError {
    if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return ApiError::bad_request(
            "request_too_large",
            format!("the request body is larger than {max_bytes} bytes"),
        );
    }
    match rejection {
        JsonRejection::MissingJsonContentType(_) => {
            ApiError::bad_request("invalid_content_type", "the header 'Content-Type: application/json' is required")
        }
        other => ApiError::bad_request("invalid_json", other.body_text()),
    }
}

async fn generate(app: Arc<App>, api: Api, body: Result<Json<Value>, JsonRejection>) -> Result<Response, ApiError> {
    let Json(body) = body.map_err(|r| body_error(r, app.config.max_body_bytes))?;
    let (number, seed) = app.next_request();
    let defaults = Defaults {
        max_tokens: app.config.default_max_tokens,
        seed,
        thinking: app.config.default_thinking,
    };
    let request: GenerationRequest = match api {
        Api::Chat => request::chat(&body, app.architecture, defaults)?,
        Api::Completion => request::completion(&body, defaults)?,
    };
    let (stream, include_usage) = (request.stream, request.include_usage);
    let thinking_open = request.thinking_open;
    let tool_dialect = request.tool_dialect;
    let tools = request.tools.clone();
    let parallel_tool_calls = request.parallel_tool_calls;

    // The ticket lives as long as somebody waits: this future, or the stream of the response. Both are dropped when the
    // client disconnects.
    let (ticket, mut events) = app.queue.submit(request)?;
    match events.recv().await {
        Some(Event::Started) => {}
        Some(Event::Failed(error)) => return Err(error),
        _ => return Err(ApiError::internal("the inference worker has stopped")),
    }
    let prefix = match api {
        Api::Chat => "chatcmpl",
        Api::Completion => "cmpl",
    };
    let request_hash = mix(app.run ^ number.rotate_left(32));
    let header = Header {
        id: format!("{prefix}-{request_hash:016x}"),
        object: match (api, stream) {
            (Api::Chat, false) => "chat.completion",
            (Api::Chat, true) => "chat.completion.chunk",
            (Api::Completion, _) => "text_completion",
        },
        created: unix_time(),
        model: app.config.model_id.clone(),
    };

    if stream {
        let parser = (api == Api::Chat && (thinking_open || tool_dialect.is_some()))
            .then(|| StreamParser::new(thinking_open, tool_dialect, tools));
        return Ok(stream_response(AnswerStream::new(
            api,
            header,
            request_hash,
            include_usage,
            parser,
            parallel_tool_calls,
            ticket,
            events,
        )));
    }
    loop {
        match events.recv().await {
            Some(Event::Finished(outcome)) => {
                return whole_response(
                    api,
                    header,
                    request_hash,
                    outcome,
                    thinking_open,
                    tool_dialect,
                    &tools,
                    parallel_tool_calls,
                );
            }
            Some(Event::Failed(error)) => return Err(error),
            Some(Event::Started | Event::Text(_)) => {}
            Some(Event::Embedded(_)) => {
                return Err(ApiError::internal("unexpected embedding event on generation request"));
            }
            None => return Err(ApiError::internal("the inference worker has stopped")),
        }
    }
}

fn finish_reason(outcome: &GenerationOutcome) -> Result<ApiFinishReason, ApiError> {
    ApiFinishReason::from_engine(outcome.finish_reason)
        .ok_or_else(|| ApiError::internal("the generation was cancelled"))
}

fn tool_call_id(request_hash: u64, index: usize) -> String {
    format!("call_{:016x}", mix(request_hash ^ (index as u64).wrapping_add(1)))
}

/// The answer of a request without streaming.
#[allow(clippy::too_many_arguments)]
fn whole_response(
    api: Api,
    header: Header,
    request_hash: u64,
    outcome: GenerationOutcome,
    thinking_open: bool,
    tool_dialect: Option<ToolDialect>,
    tools: &[ToolSpec],
    parallel_tool_calls: bool,
) -> Result<Response, ApiError> {
    let mut finish_reason = finish_reason(&outcome)?;
    let usage = Some(Some(outcome.stats.into()));
    Ok(match api {
        Api::Chat => {
            let message = if thinking_open || tool_dialect.is_some() {
                let parsed = parse_output(&outcome.text, outcome.finish_reason, thinking_open, tool_dialect, tools);
                let tool_calls = if parsed.tool_calls.is_empty() {
                    None
                } else {
                    finish_reason = ApiFinishReason::ToolCalls;
                    let limit = if parallel_tool_calls { parsed.tool_calls.len() } else { 1 };
                    Some(
                        parsed
                            .tool_calls
                            .into_iter()
                            .take(limit)
                            .enumerate()
                            .map(|(i, tc)| ApiToolCall {
                                id: tool_call_id(request_hash, i),
                                kind: "function",
                                function: ApiToolCallFunction { name: tc.name, arguments: tc.arguments },
                            })
                            .collect(),
                    )
                };
                AssistantMessage {
                    role: "assistant",
                    content: parsed.content,
                    reasoning_content: parsed.reasoning_content,
                    tool_calls,
                }
            } else {
                AssistantMessage {
                    role: "assistant",
                    content: Some(outcome.text),
                    reasoning_content: None,
                    tool_calls: None,
                }
            };
            let choice = ChatChoice { index: 0, message, logprobs: None, finish_reason };
            Json(Envelope { header, choices: vec![choice], usage }).into_response()
        }
        Api::Completion => {
            let choice = TextChoice { index: 0, text: outcome.text, logprobs: None, finish_reason: Some(finish_reason) };
            Json(Envelope { header, choices: vec![choice], usage }).into_response()
        }
    })
}

/// The server-sent events of a streaming answer.
struct AnswerStream {
    api: Api,
    header: Header,
    request_hash: u64,
    include_usage: bool,
    parser: Option<StreamParser>,
    parallel_tool_calls: bool,
    next_tool_index: usize,
    /// `None` once the last event has been queued.
    events: Option<UnboundedReceiver<Event>>,
    queued: VecDeque<SseEvent>,
    _ticket: Ticket,
}

impl AnswerStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        api: Api,
        header: Header,
        request_hash: u64,
        include_usage: bool,
        parser: Option<StreamParser>,
        parallel_tool_calls: bool,
        ticket: Ticket,
        events: UnboundedReceiver<Event>,
    ) -> Self {
        let mut stream = Self {
            api,
            header,
            request_hash,
            include_usage,
            parser,
            parallel_tool_calls,
            next_tool_index: 0,
            events: Some(events),
            queued: VecDeque::new(),
            _ticket: ticket,
        };
        // A chat stream opens with the role of the answer.
        if api == Api::Chat {
            let delta = Delta { role: Some("assistant"), content: Some(String::new()), ..Delta::default() };
            stream.queue_chat_chunk(delta, None);
        }
        stream
    }

    fn queue_json<T: Serialize>(&mut self, value: &T) {
        // The response types hold strings and numbers only; their serialization cannot fail.
        let json = serde_json::to_string(value).expect("a response serializes to JSON");
        self.queued.push_back(SseEvent::default().data(json));
    }

    fn queue_chunk<C: Serialize>(&mut self, choices: Vec<C>, usage: Option<Option<Usage>>) {
        let header = self.header.clone();
        self.queue_json(&Envelope { header, choices, usage });
    }

    /// The `usage` of a chunk that carries text: `null` where the counts follow at the end, otherwise absent.
    fn no_usage_yet(&self) -> Option<Option<Usage>> {
        self.include_usage.then_some(None)
    }

    fn queue_chat_chunk(&mut self, delta: Delta, finish_reason: Option<ApiFinishReason>) {
        let choice = ChatChunkChoice { index: 0, delta, logprobs: None, finish_reason };
        self.queue_chunk(vec![choice], self.no_usage_yet());
    }

    fn queue_stream_piece(&mut self, piece: StreamPiece) {
        match piece {
            StreamPiece::Reasoning(reasoning) => {
                self.queue_chat_chunk(Delta { reasoning_content: Some(reasoning), ..Delta::default() }, None);
            }
            StreamPiece::Content(content) => {
                self.queue_chat_chunk(Delta { content: Some(content), ..Delta::default() }, None);
            }
            StreamPiece::ToolCall(tc) => {
                if !self.parallel_tool_calls && self.next_tool_index >= 1 {
                    return;
                }
                let index = self.next_tool_index;
                self.next_tool_index += 1;
                let delta = ApiToolCallDelta {
                    index,
                    id: Some(tool_call_id(self.request_hash, index)),
                    kind: Some("function"),
                    function: ApiToolCallFunctionDelta { name: Some(tc.name), arguments: String::new() },
                };
                self.queue_chat_chunk(Delta { tool_calls: Some(vec![delta]), ..Delta::default() }, None);
                let args_delta = ApiToolCallDelta {
                    index,
                    id: None,
                    kind: None,
                    function: ApiToolCallFunctionDelta { name: None, arguments: tc.arguments },
                };
                self.queue_chat_chunk(Delta { tool_calls: Some(vec![args_delta]), ..Delta::default() }, None);
            }
        }
    }

    fn queue_piece(&mut self, text: String, finish_reason: Option<ApiFinishReason>) {
        match self.api {
            Api::Chat => {
                let content = finish_reason.is_none().then_some(text);
                self.queue_chat_chunk(Delta { content, ..Delta::default() }, finish_reason);
            }
            Api::Completion => {
                let choice = TextChoice { index: 0, text, logprobs: None, finish_reason };
                self.queue_chunk(vec![choice], self.no_usage_yet());
            }
        }
    }

    /// Turns one event of the worker into the events of the response.
    fn take(&mut self, event: Option<Event>) {
        let failure = match event {
            Some(Event::Started) => return,
            Some(Event::Text(text)) => {
                if let Some(parser) = &mut self.parser {
                    let pieces = parser.push(&text);
                    for piece in pieces {
                        self.queue_stream_piece(piece);
                    }
                    return;
                }
                return self.queue_piece(text, None);
            }
            Some(Event::Finished(outcome)) => match finish_reason(&outcome) {
                Ok(mut reason) => {
                    if let Some(parser) = &mut self.parser {
                        let pieces = parser.finish(outcome.finish_reason);
                        let saw_tool_call = parser.saw_tool_call();
                        for piece in pieces {
                            self.queue_stream_piece(piece);
                        }
                        if saw_tool_call {
                            reason = ApiFinishReason::ToolCalls;
                        }
                    }
                    self.queue_piece(String::new(), Some(reason));
                    if self.include_usage {
                        let usage = Some(Some(outcome.stats.into()));
                        match self.api {
                            Api::Chat => self.queue_chunk(Vec::<ChatChunkChoice>::new(), usage),
                            Api::Completion => self.queue_chunk(Vec::<TextChoice>::new(), usage),
                        }
                    }
                    self.queued.push_back(SseEvent::default().data("[DONE]"));
                    self.events = None;
                    return;
                }
                Err(error) => error,
            },
            Some(Event::Failed(error)) => error,
            Some(Event::Embedded(_)) => ApiError::internal("unexpected embedding event on generation stream"),
            None => ApiError::internal("the inference worker has stopped"),
        };
        // An error ends the stream; there is no `[DONE]` after it.
        self.queue_json(&failure.body());
        self.events = None;
    }

    async fn next(mut self) -> Option<(Result<SseEvent, Infallible>, Self)> {
        loop {
            if let Some(event) = self.queued.pop_front() {
                return Some((Ok(event), self));
            }
            let event = self.events.as_mut()?.recv().await;
            self.take(event);
        }
    }
}

fn stream_response(stream: AnswerStream) -> Response {
    let events = futures_util::stream::unfold(stream, AnswerStream::next);
    Sse::new(events).keep_alive(KeepAlive::default()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_compare_exactly() {
        assert!(same_secret(b"sk-123", b"sk-123"));
        for wrong in [&b""[..], b"sk-12", b"sk-1234", b"sk-124", b"SK-123", b"sk-123sk-123"] {
            assert!(!same_secret(wrong, b"sk-123"), "{wrong:?}");
        }
        assert!(!same_secret(b"", b""), "an empty key opens nothing");
    }

    #[test]
    fn mixed_numbers_differ() {
        let mut seen: Vec<u64> = (0..1000).map(mix).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 1000);
    }
}
