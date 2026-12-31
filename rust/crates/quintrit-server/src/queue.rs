//! The first-in, first-out queue in front of the one worker that owns the engine.

use crate::backend::Backend;
use crate::error::ApiError;
use crate::request::{EmbeddingRequest, GenerationRequest};
use quintrit_runtime::{EmbeddingResult, FinishReason, GenerationOutcome};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

/// What the worker tells the handler of a request. A request ends with [`Event::Finished`], [`Event::Embedded`] or
/// [`Event::Failed`].
#[derive(Debug)]
pub(crate) enum Event {
    /// The request has been accepted by the engine; from here on only the generation itself can fail.
    Started,
    /// A piece of text of a streaming request.
    Text(String),
    Finished(GenerationOutcome),
    Embedded(Vec<EmbeddingResult>),
    Failed(ApiError),
}

pub(crate) enum JobPayload {
    Generate(GenerationRequest),
    Embed(EmbeddingRequest),
}

struct Job {
    id: u64,
    payload: JobPayload,
    events: UnboundedSender<Event>,
    cancelled: Arc<AtomicBool>,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Job>,
    busy: bool,
    closed: bool,
    next_id: u64,
}

pub(crate) struct Queue {
    state: Mutex<State>,
    ready: Condvar,
    /// Requests that may wait behind the one being processed.
    max_waiting: usize,
    shutting_down: AtomicBool,
}

/// Held by the handler of a request for as long as somebody is waiting for the answer. Dropping it, which happens when
/// the client disconnects, cancels the request: a waiting one leaves the queue at once, a running one stops after the
/// token it is computing.
pub(crate) struct Ticket {
    queue: Arc<Queue>,
    id: u64,
    cancelled: Arc<AtomicBool>,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.queue.lock().waiting.retain(|job| job.id != self.id);
    }
}

impl Queue {
    pub(crate) fn new(max_waiting: usize) -> Self {
        Self { state: Mutex::default(), ready: Condvar::new(), max_waiting, shutting_down: AtomicBool::new(false) }
    }

    /// The state stays usable when a thread panicked while holding it: every change of it is a single step.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Appends a request, or refuses it when the queue is full or closed.
    pub(crate) fn submit(
        self: &Arc<Self>,
        request: GenerationRequest,
    ) -> Result<(Ticket, UnboundedReceiver<Event>), ApiError> {
        self.submit_payload(JobPayload::Generate(request))
    }

    /// Appends an embedding request, or refuses it when the queue is full or closed.
    pub(crate) fn submit_embed(
        self: &Arc<Self>,
        request: EmbeddingRequest,
    ) -> Result<(Ticket, UnboundedReceiver<Event>), ApiError> {
        self.submit_payload(JobPayload::Embed(request))
    }

    fn submit_payload(
        self: &Arc<Self>,
        payload: JobPayload,
    ) -> Result<(Ticket, UnboundedReceiver<Event>), ApiError> {
        let (events, receiver) = unbounded_channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut state = self.lock();
        if state.closed {
            return Err(self.closed_error());
        }
        if state.waiting.len() + usize::from(state.busy) > self.max_waiting {
            return Err(ApiError::queue_full());
        }
        let id = state.next_id;
        state.next_id += 1;
        state.waiting.push_back(Job { id, payload, events, cancelled: Arc::clone(&cancelled) });
        drop(state);
        self.ready.notify_one();
        Ok((Ticket { queue: Arc::clone(self), id, cancelled }, receiver))
    }

    /// Whether the queue still takes requests.
    pub(crate) fn is_open(&self) -> bool {
        !self.lock().closed
    }

    fn closed_error(&self) -> ApiError {
        if self.shutting_down.load(Ordering::Relaxed) {
            ApiError::shutting_down()
        } else {
            ApiError::internal("the inference worker has stopped")
        }
    }

    /// Takes no more requests, fails the waiting ones and asks the running one to stop.
    pub(crate) fn shut_down(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
        self.close();
    }

    fn close(&self) {
        let waiting = {
            let mut state = self.lock();
            state.closed = true;
            std::mem::take(&mut state.waiting)
        };
        for job in waiting {
            // A handler that is gone does not need to hear it.
            let _ = job.events.send(Event::Failed(self.closed_error()));
        }
        self.ready.notify_all();
    }

    /// Waits for the next request; `None` once the queue is closed.
    fn next(&self) -> Option<Job> {
        let mut state = self.lock();
        loop {
            if state.closed {
                return None;
            }
            if let Some(job) = state.waiting.pop_front() {
                state.busy = true;
                return Some(job);
            }
            state = self.ready.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn done(&self) {
        self.lock().busy = false;
    }
}

/// Closes the queue when the worker ends, however it ends, so that no request waits for it forever.
struct CloseOnExit<'a>(&'a Queue);

impl Drop for CloseOnExit<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Processes the requests of `queue` one after the other until the queue is closed.
pub(crate) fn work<B: Backend>(backend: &mut B, queue: &Queue) {
    let _close = CloseOnExit(queue);
    while let Some(job) = queue.next() {
        process(backend, queue, job);
    }
}

/// Runs one request and reports to its handler. The slot of the request is free before the final event is sent, so that
/// a client that has its answer can send the next request at once.
fn process<B: Backend>(backend: &mut B, queue: &Queue, job: Job) {
    let last = run(backend, queue, &job);
    queue.done();
    if let Some(event) = last {
        let _ = job.events.send(event);
    }
}

/// The final event of a request, or `None` when nobody is waiting for it any more.
fn run<B: Backend>(backend: &mut B, queue: &Queue, job: &Job) -> Option<Event> {
    if job.cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let request = match &job.payload {
        JobPayload::Generate(req) => req,
        JobPayload::Embed(req) => return run_embed(backend, queue, job, req),
    };
    let context = backend.context_length();
    let prompt_tokens = backend.prompt_token_count(&request.prompt);
    if prompt_tokens == 0 {
        return Some(Event::Failed(ApiError::invalid("the prompt has no tokens")));
    }
    if prompt_tokens > context {
        return Some(Event::Failed(ApiError::bad_request(
            "context_length_exceeded",
            format!("the prompt has {prompt_tokens} tokens but the context window holds {context}"),
        )));
    }
    if job.events.send(Event::Started).is_err() {
        return None;
    }

    let max_tokens = request.max_tokens.min(context - prompt_tokens);
    let stops: Vec<&str> = request.stops.iter().map(String::as_str).collect();
    let started = Instant::now();
    let result = backend.generate(&request.prompt, max_tokens, &request.sampling, &stops, &mut |text| {
        if job.cancelled.load(Ordering::Relaxed) || queue.shutting_down.load(Ordering::Relaxed) {
            return false;
        }
        // A failed send means that the handler is gone.
        !request.stream || text.is_empty() || job.events.send(Event::Text(text.to_string())).is_ok()
    });

    match result {
        Ok(outcome) => {
            let stats = outcome.stats;
            eprintln!(
                "request {}: {} prompt tokens ({} from the cache), {} generated, {:?}, {:.2} s",
                job.id,
                stats.prompt_tokens,
                stats.reused_prompt_tokens,
                stats.generated_tokens,
                outcome.finish_reason,
                started.elapsed().as_secs_f64()
            );
            if outcome.finish_reason != FinishReason::Cancelled {
                Some(Event::Finished(outcome))
            } else if queue.shutting_down.load(Ordering::Relaxed) {
                Some(Event::Failed(ApiError::shutting_down()))
            } else {
                None
            }
        }
        Err(error) => {
            eprintln!("request {}: generation failed: {error}", job.id);
            Some(Event::Failed(ApiError::internal(format!("generation failed: {error}"))))
        }
    }
}

fn run_embed<B: Backend>(backend: &mut B, queue: &Queue, job: &Job, request: &EmbeddingRequest) -> Option<Event> {
    let context = backend.context_length();
    for text in &request.inputs {
        let prompt_tokens = backend.prompt_token_count(text);
        if prompt_tokens == 0 {
            return Some(Event::Failed(ApiError::invalid("the input text has no tokens")));
        }
        if prompt_tokens > context {
            return Some(Event::Failed(ApiError::bad_request(
                "context_length_exceeded",
                format!("the input has {prompt_tokens} tokens but the context window holds {context}"),
            )));
        }
    }
    if job.events.send(Event::Started).is_err() {
        return None;
    }
    let started = Instant::now();
    let mut results = Vec::with_capacity(request.inputs.len());
    let mut total_tokens = 0usize;
    for text in &request.inputs {
        if job.cancelled.load(Ordering::Relaxed) || queue.shutting_down.load(Ordering::Relaxed) {
            return if queue.shutting_down.load(Ordering::Relaxed) {
                Some(Event::Failed(ApiError::shutting_down()))
            } else {
                None
            };
        }
        match backend.embed(text, request.options) {
            Ok(res) => {
                total_tokens += res.prompt_tokens;
                results.push(res);
            }
            Err(error) => {
                eprintln!("request {}: embedding failed: {error}", job.id);
                return Some(Event::Failed(ApiError::internal(format!("embedding failed: {error}"))));
            }
        }
    }
    eprintln!(
        "request {}: {} embedding(s), {} prompt tokens, {:?}, {:.2} s",
        job.id,
        results.len(),
        total_tokens,
        request.options.pooling,
        started.elapsed().as_secs_f64()
    );
    Some(Event::Embedded(results))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quintrit_runtime::SamplingConfig;

    fn request() -> GenerationRequest {
        GenerationRequest {
            prompt: "p".to_string(),
            max_tokens: 1,
            sampling: SamplingConfig::greedy(),
            stops: Vec::new(),
            stream: false,
            include_usage: false,
            thinking_open: false,
            tool_dialect: None,
            tools: Vec::new(),
            parallel_tool_calls: true,
        }
    }

    #[test]
    fn order_capacity_and_cancellation_of_waiting_requests() {
        let queue = Arc::new(Queue::new(2));
        let (first, _a) = queue.submit(request()).unwrap();
        let (second, _b) = queue.submit(request()).unwrap();
        let (_third, _c) = queue.submit(request()).unwrap();
        assert_eq!(queue.submit(request()).err().unwrap().code, "queue_full", "one runs and two wait");

        // A cancelled request frees its place at once.
        drop(second);
        let (_fourth, _d) = queue.submit(request()).unwrap();

        let job = queue.next().unwrap();
        assert_eq!(job.id, first.id);
        assert!(queue.submit(request()).is_err(), "the running request still counts");
        drop(first);
        assert!(job.cancelled.load(Ordering::Relaxed), "the running request learns that it is cancelled");
        queue.done();
        assert_eq!(queue.next().unwrap().id, 2, "first in, first out, without the cancelled one");
        queue.done();
        assert_eq!(queue.next().unwrap().id, 3);
    }

    #[test]
    fn a_queue_without_waiting_places_takes_one_request() {
        let queue = Arc::new(Queue::new(0));
        let (_ticket, _events) = queue.submit(request()).unwrap();
        assert!(queue.submit(request()).is_err());
    }

    #[test]
    fn shutting_down_fails_the_waiting_requests() {
        let queue = Arc::new(Queue::new(2));
        let (_ticket, mut events) = queue.submit(request()).unwrap();
        queue.shut_down();
        assert!(queue.next().is_none());
        assert!(matches!(events.try_recv(), Ok(Event::Failed(e)) if e.code == "server_shutting_down"));
        assert_eq!(queue.submit(request()).err().unwrap().code, "server_shutting_down");
        assert!(!queue.is_open());
    }
}
