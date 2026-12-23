use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::Router;
use chrono::Local;
use futures_util::{Stream, StreamExt};
use serde_json::{json, Map, Value};
use tokio::net::TcpListener;
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::models::{
    mask_header_value, pretty_json_or_raw, AppConfig, LogEntry, ProxyMode,
    ReasoningEffortOverride, RequestKind, TokenUsage,
};

/// Maximum incoming request body size (64 MiB) to support large LLM contexts and vision payloads.
const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Maximum SSE bytes retained in memory per request for UI log inspection (4 MiB).
const MAX_LOG_CAPTURE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum automatic retries in Stream Repair mode when upstream aborts before any useful output.
const STREAM_REPAIR_MAX_RETRIES: usize = 2;

/// Pause between automatic retries in Stream Repair mode.
const STREAM_REPAIR_RETRY_DELAY: Duration = Duration::from_millis(1500);

/// Shared state passed into Axum handlers.
#[derive(Clone)]
struct ProxyState {
    client: reqwest::Client,
    upstream_base_url: String,
    api_key: Option<String>,
    mode: ProxyMode,
    reasoning_effort: ReasoningEffortOverride,
    log_tx: mpsc::UnboundedSender<LogEntry>,
    egui_ctx: egui::Context,
    next_id: Arc<AtomicU64>,
}

/// Handle to a running background proxy server with graceful shutdown support.
pub struct ProxyHandle {
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
    pub bound_addr: SocketAddr,
}

impl ProxyHandle {
    /// Signals the Axum server to shut down gracefully.
    pub fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        // Detach or let the runtime finish closing gracefully.
        let _ = self.task.take();
    }
}

impl Drop for ProxyHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Validates settings, binds the local TCP port immediately, and spawns the Axum server.
pub fn start_proxy(
    runtime: &Arc<Runtime>,
    config: &AppConfig,
    log_tx: mpsc::UnboundedSender<LogEntry>,
    egui_ctx: egui::Context,
) -> Result<ProxyHandle, String> {
    let upstream_base_url = validate_base_url(&config.host_url)?;
    let listen_addr: SocketAddr = config
        .listen_addr
        .trim()
        .parse()
        .map_err(|e| format!("Некорректный адрес прослушивания '{}': {e}", config.listen_addr))?;

    let api_key = {
        let trimmed = config.api_key.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    };

    // Bind synchronously on the Tokio runtime so port conflicts surface immediately in the UI.
    let listener = runtime
        .block_on(TcpListener::bind(listen_addr))
        .map_err(|e| format!("Не удалось занять {listen_addr}: {e}"))?;

    let bound_addr = listener
        .local_addr()
        .map_err(|e| format!("Не удалось получить локальный адрес: {e}"))?;

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| format!("Не удалось создать HTTP-клиент: {e}"))?;

    let state = ProxyState {
        client,
        upstream_base_url,
        api_key,
        mode: config.mode,
        reasoning_effort: config.reasoning_effort,
        log_tx,
        egui_ctx,
        next_id: Arc::new(AtomicU64::new(1)),
    };

    let app = Router::new()
        .fallback(proxy_handler)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(state);

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let task = runtime.spawn(async move {
        let server = axum::serve(listener, app).with_graceful_shutdown(async move {
            let _ = shutdown_rx.await;
        });
        let _ = server.await;
    });

    Ok(ProxyHandle {
        shutdown_tx: Some(shutdown_tx),
        task: Some(task),
        bound_addr,
    })
}

/// Validates and normalizes the upstream base URL.
pub fn validate_base_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("Host URL не может быть пустым".to_string());
    }
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|e| format!("Некорректный Host URL '{trimmed}': {e}"))?;
    match parsed.scheme() {
        "http" | "https" => Ok(trimmed.to_string()),
        scheme => Err(format!(
            "Неподдерживаемая схема URL '{scheme}': используйте http:// или https://"
        )),
    }
}

/// Checks whether the request path targets an OpenAI-compatible chat completions endpoint.
pub fn is_chat_completions_path(path: &str) -> bool {
    let trimmed = path.trim_end_matches('/');
    trimmed == "/chat/completions" || trimmed.ends_with("/chat/completions")
}

/// Joins the configured upstream base URL with the incoming path and query without duplicating `/v1`.
pub fn build_upstream_url(base_url: &str, req_path: &str, req_query: Option<&str>) -> String {
    let base_trimmed = base_url.trim().trim_end_matches('/');

    let (base_without_query, base_query) = match base_trimmed.split_once('?') {
        Some((b, q)) => (b.trim_end_matches('/'), Some(q)),
        None => (base_trimmed, None),
    };

    // Extract path portion of base URL (after scheme://authority) to detect trailing `/v1`.
    let base_path = if let Some(after_scheme) = base_without_query.split_once("://").map(|(_, r)| r) {
        match after_scheme.find('/') {
            Some(idx) => &after_scheme[idx..],
            None => "",
        }
    } else {
        ""
    };

    let normalized_req_path = if req_path.starts_with('/') {
        req_path.to_string()
    } else if req_path.is_empty() {
        String::new()
    } else {
        format!("/{req_path}")
    };

    // Prevent duplicating `/v1` when both the base URL ends with `/v1` and the client path starts with `/v1`.
    let effective_req_path = if base_path.ends_with("/v1") {
        if normalized_req_path == "/v1" {
            ""
        } else if normalized_req_path.starts_with("/v1/") {
            &normalized_req_path[3..]
        } else {
            normalized_req_path.as_str()
        }
    } else {
        normalized_req_path.as_str()
    };

    let mut full = format!("{base_without_query}{effective_req_path}");

    match (base_query, req_query) {
        (Some(bq), Some(rq)) if !bq.is_empty() && !rq.is_empty() => {
            full.push('?');
            full.push_str(bq);
            full.push('&');
            full.push_str(rq);
        }
        (_, Some(rq)) if !rq.is_empty() => {
            full.push('?');
            full.push_str(rq);
        }
        (Some(bq), _) if !bq.is_empty() => {
            full.push('?');
            full.push_str(bq);
        }
        _ => {}
    }

    full
}

/// Converts a streaming request JSON object into a non-streaming request.
/// Sets `"stream": false` and removes `"stream_options"`.
pub fn transform_stream_to_sync(payload: &mut Value) {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("stream".to_string(), Value::Bool(false));
        obj.remove("stream_options");
    }
}

/// Ensures a request targets upstream streaming mode for Stream Repair.
/// Sets `"stream": true` and removes `"stream_options"`.
pub fn transform_stream_for_repair(payload: &mut Value) {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("stream".to_string(), Value::Bool(true));
        obj.remove("stream_options");
    }
}

/// Overrides `"reasoning_effort"` on the outgoing JSON payload when configured.
pub fn apply_reasoning_effort_override(payload: &mut Value, effort: ReasoningEffortOverride) {
    if let Some(value) = effort.as_api_value() {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "reasoning_effort".to_string(),
                Value::String(value.to_string()),
            );
        }
    }
}

/// Minimal `Stream` adapter over a Tokio `mpsc::Receiver` for `axum::body::Body::from_stream`.
struct MpscByteStream {
    rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
}

impl Stream for MpscByteStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

enum LineAction {
    /// Forward the original line bytes verbatim.
    Forward,
    /// Forward a modified line (e.g., with missing `tool_calls[i].index` populated).
    ForwardModified(Vec<u8>),
    /// Emit a synthetic chunk before forwarding the original line (`data: [DONE]`).
    PrependAndForward(Vec<u8>),
    /// Replace `data: [DONE]` with a synthetic `finish_reason: "error"` chunk and suppress `[DONE]`.
    EmitErrorAndStop(Vec<u8>),
    /// Drop the line completely (e.g., pre-commit `data: [DONE]` before any useful output).
    Suppress,
}

/// Splits a raw SSE line into `(content_without_crlf, original_line_ending)`.
fn split_line_ending(line: &[u8]) -> (&[u8], &[u8]) {
    let mut end = line.len();
    while end > 0 && (line[end - 1] == b'\n' || line[end - 1] == b'\r') {
        end -= 1;
    }
    (&line[..end], &line[end..])
}

/// Stateful line-buffered SSE inspector and repairer.
///
/// Tracks `reasoning_content`/`reasoning`, `content`, `tool_calls`, and `finish_reason`
/// across SSE lines while ignoring comment lines (such as `: ping`).
/// - Missing `tool_calls[*].index` fields are populated (`0, 1, ...`) on the fly.
/// - If upstream sends `data: [DONE]` or EOF without `valid_finish_reason`:
///   - After `content` or `tool_calls`: synthesizes `finish_reason: "tool_calls" | "stop"`
///     followed by `data: [DONE]\n\n` (`[STREAM REPAIRED]`).
///   - Before any `content` or `tool_calls`:
///     - Never synthesizes `finish_reason: "stop"`.
///     - If reasoning chunks were already seen/emitted, emits `finish_reason: "error"`
///       and suppresses `data: [DONE]` (`[REASONING ABORTED]`).
///     - Otherwise marks `aborted_before_output` so the proxy can retry before committing HTTP 200.
#[derive(Debug, Default)]
pub struct StreamRepairProcessor {
    line_buf: Vec<u8>,
    pub has_data_chunk: bool,
    pub has_reasoning: bool,
    pub has_content: bool,
    pub has_tool_calls: bool,
    pub valid_finish_reason: Option<String>,
    pub saw_done: bool,
    pub emitted_repair: bool,
    pub aborted_before_output: bool,
    pub terminal_emitted: bool,
    has_output: bool,
    tail_newlines: u8,
    pub response_id: Option<String>,
    pub model: Option<String>,
    pub usage: TokenUsage,
    raw_upstream_capture: Vec<u8>,
    raw_upstream_truncated: bool,
    output_sse_capture: Vec<u8>,
    output_sse_truncated: bool,
}

impl StreamRepairProcessor {
    pub fn new(initial_model: Option<String>) -> Self {
        Self {
            model: initial_model,
            ..Default::default()
        }
    }

    /// Returns true once the upstream has produced reasoning, content, tool_calls,
    /// or an explicit valid `finish_reason`.
    pub fn has_meaningful_chunk(&self) -> bool {
        self.has_reasoning
            || self.has_content
            || self.has_tool_calls
            || self.valid_finish_reason.is_some()
    }

    /// Final logger classification for this stream.
    pub fn final_kind(&self) -> RequestKind {
        if self.aborted_before_output {
            RequestKind::ReasoningAborted
        } else if self.emitted_repair {
            RequestKind::StreamRepaired
        } else {
            RequestKind::StreamRepair
        }
    }

    fn capture_bytes(buf: &mut Vec<u8>, truncated: &mut bool, data: &[u8]) {
        if *truncated || data.is_empty() {
            return;
        }
        let remaining = MAX_LOG_CAPTURE_BYTES.saturating_sub(buf.len());
        if remaining == 0 {
            *truncated = true;
            return;
        }
        if data.len() <= remaining {
            buf.extend_from_slice(data);
        } else {
            buf.extend_from_slice(&data[..remaining]);
            *truncated = true;
        }
    }

    fn update_tail_state(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.has_output = true;
        for &b in bytes {
            match b {
                b'\n' => self.tail_newlines = self.tail_newlines.saturating_add(1).min(2),
                b'\r' => {}
                _ => self.tail_newlines = 0,
            }
        }
    }

    fn emit_to(&mut self, out: &mut Vec<u8>, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        out.extend_from_slice(bytes);
        self.update_tail_state(bytes);
        Self::capture_bytes(
            &mut self.output_sse_capture,
            &mut self.output_sse_truncated,
            bytes,
        );
    }

    fn build_synthetic_chunk(&self, finish_reason: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        if self.has_output {
            if self.tail_newlines == 0 {
                buf.extend_from_slice(b"\n\n");
            } else if self.tail_newlines == 1 {
                buf.push(b'\n');
            }
        }
        let id_json = serde_json::to_string(
            self.response_id
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("chatcmpl-repair"),
        )
        .unwrap_or_else(|_| "\"chatcmpl-repair\"".to_string());
        let model_json = serde_json::to_string(
            self.model
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("proxy"),
        )
        .unwrap_or_else(|_| "\"proxy\"".to_string());
        let reason_json =
            serde_json::to_string(finish_reason).unwrap_or_else(|_| "\"stop\"".to_string());

        let chunk = format!(
            "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{reason_json}}}]}}\n\n"
        );
        buf.extend_from_slice(chunk.as_bytes());
        buf
    }

    /// Inspects a single SSE line (with or without trailing CR/LF).
    fn inspect_line(&mut self, line: &[u8]) -> LineAction {
        if self.terminal_emitted {
            return LineAction::Suppress;
        }

        let (trimmed, ending) = split_line_ending(line);

        // SSE comments (e.g. `: ping`) are forwarded as-is without disturbing parser state.
        if trimmed.starts_with(b":") {
            return LineAction::Forward;
        }

        let Some(after_data) = trimmed.strip_prefix(b"data:") else {
            return LineAction::Forward;
        };
        let payload = after_data.trim_ascii();

        if payload == b"[DONE]" {
            self.saw_done = true;

            if self.valid_finish_reason.is_some() {
                return LineAction::Forward;
            }

            if self.has_content || self.has_tool_calls {
                if !self.emitted_repair {
                    let reason = if self.has_tool_calls {
                        "tool_calls"
                    } else {
                        "stop"
                    };
                    self.emitted_repair = true;
                    return LineAction::PrependAndForward(self.build_synthetic_chunk(reason));
                }
                return LineAction::Forward;
            }

            // Aborted before any content or tool_calls (possibly after reasoning_content).
            self.aborted_before_output = true;
            if self.has_meaningful_chunk() {
                self.terminal_emitted = true;
                return LineAction::EmitErrorAndStop(self.build_synthetic_chunk("error"));
            }
            return LineAction::Suppress;
        }

        if let Ok(mut val) = serde_json::from_slice::<Value>(payload) {
            if val.is_object() {
                self.has_data_chunk = true;
                let mut modified = false;

                if self.response_id.is_none() {
                    if let Some(id) = val
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        self.response_id = Some(id.to_string());
                    }
                }

                if self.model.is_none() {
                    if let Some(model) = val
                        .get("model")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        self.model = Some(model.to_string());
                    }
                }

                if val.get("usage").is_some_and(Value::is_object) {
                    let parsed_usage = extract_usage(&val);
                    if parsed_usage.prompt_tokens.is_some()
                        || parsed_usage.completion_tokens.is_some()
                        || parsed_usage.total_tokens.is_some()
                    {
                        self.usage = parsed_usage;
                    }
                }

                if let Some(choices) = val.get_mut("choices").and_then(Value::as_array_mut) {
                    if let Some(first_reason) = choices
                        .first()
                        .and_then(|c| c.get("finish_reason"))
                        .and_then(Value::as_str)
                    {
                        if !first_reason.trim().is_empty() {
                            self.valid_finish_reason = Some(first_reason.to_string());
                        }
                    }

                    for choice in choices.iter_mut() {
                        if let Some(delta) = choice.get_mut("delta").and_then(Value::as_object_mut) {
                            let has_nonempty_reasoning = delta
                                .get("reasoning_content")
                                .and_then(Value::as_str)
                                .is_some_and(|s| !s.is_empty())
                                || delta
                                    .get("reasoning")
                                    .and_then(Value::as_str)
                                    .is_some_and(|s| !s.is_empty());
                            if has_nonempty_reasoning {
                                self.has_reasoning = true;
                            }

                            if delta
                                .get("content")
                                .and_then(Value::as_str)
                                .is_some_and(|s| !s.is_empty())
                            {
                                self.has_content = true;
                            }

                            if let Some(tool_calls) =
                                delta.get_mut("tool_calls").and_then(Value::as_array_mut)
                            {
                                if !tool_calls.is_empty() {
                                    self.has_tool_calls = true;
                                    for (tc_idx, tc) in tool_calls.iter_mut().enumerate() {
                                        if let Some(tc_obj) = tc.as_object_mut() {
                                            if tc_obj.get("index").is_none_or(Value::is_null) {
                                                tc_obj.insert("index".to_string(), json!(tc_idx));
                                                modified = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if modified {
                    if let Ok(serialized) = serde_json::to_string(&val) {
                        let mut new_line = Vec::with_capacity(6 + serialized.len() + ending.len());
                        new_line.extend_from_slice(b"data: ");
                        new_line.extend_from_slice(serialized.as_bytes());
                        new_line.extend_from_slice(ending);
                        return LineAction::ForwardModified(new_line);
                    }
                }
            }
        }

        LineAction::Forward
    }

    fn apply_line(&mut self, out: &mut Vec<u8>, line: &[u8]) {
        match self.inspect_line(line) {
            LineAction::Forward => self.emit_to(out, line),
            LineAction::ForwardModified(modified) => self.emit_to(out, &modified),
            LineAction::PrependAndForward(prefix) => {
                self.emit_to(out, &prefix);
                self.emit_to(out, line);
            }
            LineAction::EmitErrorAndStop(err_chunk) => {
                self.emit_to(out, &err_chunk);
            }
            LineAction::Suppress => {}
        }
    }

    /// Feeds an incoming raw byte chunk from upstream `bytes_stream()` and returns
    /// bytes ready to forward immediately to the client.
    pub fn process_chunk(&mut self, chunk: &[u8]) -> Vec<u8> {
        Self::capture_bytes(
            &mut self.raw_upstream_capture,
            &mut self.raw_upstream_truncated,
            chunk,
        );
        self.line_buf.extend_from_slice(chunk);

        let mut out = Vec::new();
        while let Some(pos) = self.line_buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.line_buf.drain(..=pos).collect();
            self.apply_line(&mut out, &line);
        }

        out
    }

    /// Finalizes the stream on EOF, flushing any buffered tail bytes and either:
    /// - synthesizing `finish_reason: "tool_calls" | "stop"` + `data: [DONE]` after useful output, or
    /// - emitting `finish_reason: "error"` without `data: [DONE]` if reasoning aborted before output, or
    /// - marking `aborted_before_output` if no meaningful chunk arrived at all (allowing retry).
    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = Vec::new();

        if !self.line_buf.is_empty() {
            let tail = std::mem::take(&mut self.line_buf);
            self.apply_line(&mut out, &tail);
        }

        if self.terminal_emitted || self.valid_finish_reason.is_some() {
            return out;
        }

        if self.has_content || self.has_tool_calls {
            if !self.emitted_repair {
                let reason = if self.has_tool_calls {
                    "tool_calls"
                } else {
                    "stop"
                };
                let repair = self.build_synthetic_chunk(reason);
                self.emit_to(&mut out, &repair);
                self.emitted_repair = true;
                if !self.saw_done {
                    self.emit_to(&mut out, b"data: [DONE]\n\n");
                }
            }
        } else if self.has_reasoning {
            self.aborted_before_output = true;
            self.terminal_emitted = true;
            let err_chunk = self.build_synthetic_chunk("error");
            self.emit_to(&mut out, &err_chunk);
        } else if self.has_data_chunk || self.saw_done {
            self.aborted_before_output = true;
        }

        out
    }

    pub fn raw_upstream_log(&self) -> String {
        let mut s = String::from_utf8_lossy(&self.raw_upstream_capture).into_owned();
        if self.raw_upstream_truncated {
            s.push_str("\n\n... [лог обрезан: превышен лимит 4 MiB] ...");
        }
        s
    }

    pub fn output_sse_log(&self) -> String {
        let mut s = String::from_utf8_lossy(&self.output_sse_capture).into_owned();
        if self.output_sse_truncated {
            s.push_str("\n\n... [лог обрезан: превышен лимит 4 MiB] ...");
        }
        s
    }
}

/// Extracts token usage counts from a JSON response body if present.
pub fn extract_usage(value: &Value) -> TokenUsage {
    let usage = match value.get("usage") {
        Some(u) if u.is_object() => u,
        _ => return TokenUsage::default(),
    };
    TokenUsage {
        prompt_tokens: usage.get("prompt_tokens").and_then(Value::as_u64),
        completion_tokens: usage.get("completion_tokens").and_then(Value::as_u64),
        total_tokens: usage.get("total_tokens").and_then(Value::as_u64),
    }
}

/// Converts a non-streaming OpenAI `chat.completion` JSON object into SSE (`text/event-stream`) text.
/// Returns `None` if the JSON does not look like a valid `chat.completion` object with a `choices` array.
pub fn chat_completion_to_sse(
    completion: &Value,
    fallback_id: u64,
    fallback_model: Option<&str>,
) -> Option<String> {
    let obj = completion.as_object()?;
    let choices = obj.get("choices")?.as_array()?;

    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("chatcmpl-proxy-{fallback_id}"));

    let created = obj
        .get("created")
        .and_then(Value::as_i64)
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0)
        });

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(String::from)
        .or_else(|| fallback_model.map(String::from))
        .unwrap_or_default();

    let system_fingerprint = obj.get("system_fingerprint").cloned();
    let service_tier = obj.get("service_tier").cloned();
    let usage = obj.get("usage").filter(|v| !v.is_null()).cloned();

    let mut sse = String::new();

    let make_chunk_envelope = |choice_payload: Value, include_usage: bool| -> Value {
        let mut chunk = Map::new();
        chunk.insert("id".to_string(), Value::String(id.clone()));
        chunk.insert(
            "object".to_string(),
            Value::String("chat.completion.chunk".to_string()),
        );
        chunk.insert("created".to_string(), json!(created));
        chunk.insert("model".to_string(), Value::String(model.clone()));
        if let Some(ref fp) = system_fingerprint {
            if !fp.is_null() {
                chunk.insert("system_fingerprint".to_string(), fp.clone());
            }
        }
        if let Some(ref tier) = service_tier {
            if !tier.is_null() {
                chunk.insert("service_tier".to_string(), tier.clone());
            }
        }
        chunk.insert("choices".to_string(), Value::Array(vec![choice_payload]));
        if include_usage {
            if let Some(ref u) = usage {
                chunk.insert("usage".to_string(), u.clone());
            }
        }
        Value::Object(chunk)
    };

    if choices.is_empty() {
        // Still emit a valid final chunk so the client stream terminates cleanly.
        let mut chunk = Map::new();
        chunk.insert("id".to_string(), Value::String(id));
        chunk.insert(
            "object".to_string(),
            Value::String("chat.completion.chunk".to_string()),
        );
        chunk.insert("created".to_string(), json!(created));
        chunk.insert("model".to_string(), Value::String(model));
        chunk.insert("choices".to_string(), Value::Array(vec![]));
        if let Some(u) = usage {
            chunk.insert("usage".to_string(), u);
        }
        if let Ok(line) = serde_json::to_string(&Value::Object(chunk)) {
            sse.push_str("data: ");
            sse.push_str(&line);
            sse.push_str("\n\n");
        }
        sse.push_str("data: [DONE]\n\n");
        return Some(sse);
    }

    for (pos, choice) in choices.iter().enumerate() {
        let choice_index = choice
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(pos as u64);

        let finish_reason = choice
            .get("finish_reason")
            .cloned()
            .unwrap_or_else(|| Value::String("stop".to_string()));

        // Build first delta chunk carrying role, content, reasoning_content/reasoning, and indexed tool_calls.
        let mut delta = Map::new();
        let role = choice
            .get("message")
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            .unwrap_or("assistant");
        delta.insert("role".to_string(), Value::String(role.to_string()));

        if let Some(message) = choice.get("message").and_then(Value::as_object) {
            if let Some(content) = message.get("content") {
                if !content.is_null() {
                    delta.insert("content".to_string(), content.clone());
                }
            }
            if let Some(reasoning_content) = message.get("reasoning_content") {
                if !reasoning_content.is_null() {
                    delta.insert("reasoning_content".to_string(), reasoning_content.clone());
                }
            }
            if let Some(reasoning) = message.get("reasoning") {
                if !reasoning.is_null() {
                    delta.insert("reasoning".to_string(), reasoning.clone());
                }
            }
            if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
                if !tool_calls.is_empty() {
                    let indexed_calls: Vec<Value> = tool_calls
                        .iter()
                        .enumerate()
                        .map(|(tc_idx, tc)| {
                            let mut tc_clone = tc.clone();
                            if let Some(tc_obj) = tc_clone.as_object_mut() {
                                tc_obj.insert("index".to_string(), json!(tc_idx));
                            }
                            tc_clone
                        })
                        .collect();
                    delta.insert("tool_calls".to_string(), Value::Array(indexed_calls));
                }
            }
            if let Some(refusal) = message.get("refusal") {
                if !refusal.is_null() {
                    delta.insert("refusal".to_string(), refusal.clone());
                }
            }
        }

        let content_choice = json!({
            "index": choice_index,
            "delta": Value::Object(delta),
            "finish_reason": Value::Null,
        });
        let content_chunk = make_chunk_envelope(content_choice, false);
        sse.push_str("data: ");
        sse.push_str(&serde_json::to_string(&content_chunk).unwrap_or_default());
        sse.push_str("\n\n");

        // Final chunk with empty delta, original finish_reason, and optional usage.
        let final_choice = json!({
            "index": choice_index,
            "delta": {},
            "finish_reason": finish_reason,
        });
        let is_last_choice = pos + 1 == choices.len();
        let final_chunk = make_chunk_envelope(final_choice, is_last_choice);
        sse.push_str("data: ");
        sse.push_str(&serde_json::to_string(&final_chunk).unwrap_or_default());
        sse.push_str("\n\n");
    }

    sse.push_str("data: [DONE]\n\n");
    Some(sse)
}

/// Formats headers for display in the inspector, masking sensitive values.
fn format_headers_masked(headers: &HeaderMap) -> String {
    if headers.is_empty() {
        return "(нет заголовков)".to_string();
    }
    let mut lines: Vec<String> = headers
        .iter()
        .map(|(k, v)| {
            let name = k.as_str();
            let raw_val = v.to_str().unwrap_or("<binary>");
            format!("{name}: {}", mask_header_value(name, raw_val))
        })
        .collect();
    lines.sort();
    lines.join("\n")
}

/// Returns true for hop-by-hop headers that should not be forwarded to upstream or client.
fn is_hop_by_hop_request_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "host"
            | "content-length"
            | "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "upgrade"
            | "accept-encoding"
    )
}

fn is_hop_by_hop_response_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "content-length"
            | "transfer-encoding"
            | "connection"
            | "keep-alive"
            | "content-encoding"
            | "proxy-authenticate"
            | "te"
            | "trailer"
            | "upgrade"
    )
}

fn format_status_text(status: StatusCode) -> String {
    match status.canonical_reason() {
        Some(reason) => format!("{} {reason}", status.as_u16()),
        None => status.as_u16().to_string(),
    }
}

fn build_error_response(status: StatusCode, message: &str) -> (Response, Vec<u8>) {
    let body_json = json!({
        "error": {
            "message": message,
            "type": "proxy_error",
            "code": "upstream_error"
        }
    });
    let bytes = serde_json::to_vec_pretty(&body_json).unwrap_or_default();
    let resp = Response::builder()
        .status(status)
        .header("content-type", "application/json; charset=utf-8")
        .body(Body::from(bytes.clone()))
        .unwrap_or_else(|_| Response::new(Body::empty()));
    (resp, bytes)
}

fn build_passthrough_response(
    status: StatusCode,
    upstream_headers: &HeaderMap,
    body_bytes: Vec<u8>,
) -> Response {
    let mut builder = Response::builder().status(status);
    for (name, value) in upstream_headers.iter() {
        if is_hop_by_hop_response_header(name.as_str()) {
            continue;
        }
        builder = builder.header(name, value);
    }
    builder
        .body(Body::from(body_bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn build_sse_response(status: StatusCode, sse_body: String) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        .header("connection", "keep-alive")
        .header("x-accel-buffering", "no")
        .body(Body::from(sse_body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn build_sse_stream_response(
    status: StatusCode,
    rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        .header("connection", "keep-alive")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(MpscByteStream { rx }))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn send_log(state: &ProxyState, entry: LogEntry) {
    let _ = state.log_tx.send(entry);
    state.egui_ctx.request_repaint();
}

async fn proxy_handler(State(state): State<ProxyState>, req: Request) -> Response {
    let started = Instant::now();
    let id = state.next_id.fetch_add(1, Ordering::Relaxed);
    let timestamp = Local::now().format("%H:%M:%S%.3f").to_string();

    let method = req.method().clone();
    let uri = req.uri().clone();
    let req_path = uri.path().to_string();
    let req_query = uri.query().map(String::from);
    let display_path = match &req_query {
        Some(q) if !q.is_empty() => format!("{req_path}?{q}"),
        _ => req_path.clone(),
    };
    let target_url = build_upstream_url(&state.upstream_base_url, &req_path, req_query.as_deref());

    let client_headers = req.headers().clone();
    let client_headers_display = format_headers_masked(&client_headers);

    let client_body_bytes = match to_bytes(req.into_body(), MAX_REQUEST_BODY_BYTES).await {
        Ok(b) => b.to_vec(),
        Err(e) => {
            let err_msg = format!("Ошибка чтения тела запроса клиента: {e}");
            let (resp, err_bytes) = build_error_response(StatusCode::BAD_REQUEST, &err_msg);
            send_log(
                &state,
                LogEntry {
                    id,
                    timestamp,
                    method: method.to_string(),
                    path: display_path,
                    target_url,
                    model: None,
                    status_code: Some(StatusCode::BAD_REQUEST.as_u16()),
                    status_text: format_status_text(StatusCode::BAD_REQUEST),
                    is_error: true,
                    latency_ms: started.elapsed().as_millis() as u64,
                    usage: TokenUsage::default(),
                    kind: RequestKind::Passthrough,
                    client_request_headers: client_headers_display,
                    client_request_body: String::new(),
                    upstream_request_headers: String::new(),
                    upstream_request_body: String::new(),
                    upstream_response_headers: String::new(),
                    upstream_response_body: pretty_json_or_raw(&err_bytes),
                    emulated_sse: format!("(Запрос не был отправлен на апстрим: {err_msg})"),
                    error_message: Some(err_msg),
                },
            );
            return resp;
        }
    };

    let client_body_display = pretty_json_or_raw(&client_body_bytes);

    // Inspect JSON body if this is a POST .../chat/completions request.
    let mut parsed_request_json: Option<Value> = None;
    let mut model: Option<String> = None;
    let mut kind = RequestKind::Passthrough;

    if method == Method::POST && is_chat_completions_path(&req_path) {
        if let Ok(json_val) = serde_json::from_slice::<Value>(&client_body_bytes) {
            model = json_val
                .get("model")
                .and_then(Value::as_str)
                .map(String::from);
            if json_val.get("stream").and_then(Value::as_bool) == Some(true) {
                kind = match state.mode {
                    ProxyMode::SyncToSse => RequestKind::StreamToSync,
                    ProxyMode::StreamRepair => RequestKind::StreamRepair,
                };
            }
            parsed_request_json = Some(json_val);
        }
    }

    // Prepare upstream request headers.
    let mut upstream_headers = HeaderMap::new();
    for (name, value) in client_headers.iter() {
        let name_str = name.as_str();
        if is_hop_by_hop_request_header(name_str) {
            continue;
        }
        // If user configured an API key in the UI, it overrides the client's Authorization header.
        if state.api_key.is_some() && name_str.eq_ignore_ascii_case("authorization") {
            continue;
        }
        upstream_headers.append(name.clone(), value.clone());
    }

    if let Some(ref api_key) = state.api_key {
        let auth_value = format!("Bearer {api_key}");
        if let Ok(hv) = HeaderValue::from_str(&auth_value) {
            upstream_headers.insert(HeaderName::from_static("authorization"), hv);
        }
    }

    // Prepare upstream request body depending on the selected proxy mode and reasoning effort override.
    let upstream_body_bytes = match kind {
        RequestKind::StreamToSync => {
            upstream_headers.insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("application/json"),
            );
            upstream_headers.insert(
                HeaderName::from_static("accept"),
                HeaderValue::from_static("application/json"),
            );
            let mut modified = parsed_request_json.unwrap_or_else(|| json!({}));
            transform_stream_to_sync(&mut modified);
            apply_reasoning_effort_override(&mut modified, state.reasoning_effort);
            serde_json::to_vec(&modified).unwrap_or_else(|_| client_body_bytes.clone())
        }
        RequestKind::StreamRepair => {
            upstream_headers.insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("application/json"),
            );
            upstream_headers.insert(
                HeaderName::from_static("accept"),
                HeaderValue::from_static("text/event-stream"),
            );
            let mut modified = parsed_request_json.unwrap_or_else(|| json!({}));
            transform_stream_for_repair(&mut modified);
            apply_reasoning_effort_override(&mut modified, state.reasoning_effort);
            serde_json::to_vec(&modified).unwrap_or_else(|_| client_body_bytes.clone())
        }
        RequestKind::Passthrough
        | RequestKind::StreamRepaired
        | RequestKind::ReasoningAborted => {
            if let Some(mut modified) = parsed_request_json {
                if state.reasoning_effort.as_api_value().is_some() {
                    apply_reasoning_effort_override(&mut modified, state.reasoning_effort);
                    serde_json::to_vec(&modified).unwrap_or_else(|_| client_body_bytes.clone())
                } else {
                    client_body_bytes.clone()
                }
            } else {
                client_body_bytes.clone()
            }
        }
    };

    let upstream_headers_display = format_headers_masked(&upstream_headers);
    let upstream_body_display = pretty_json_or_raw(&upstream_body_bytes);

    // Stream Repair mode supports up to 2 automatic retries (1500 ms delay) when upstream
    // fails or closes before delivering any meaningful chunk to the client.
    let upstream_resp = if kind == RequestKind::StreamRepair {
        let mut last_resp: Option<reqwest::Response> = None;
        let mut last_err_msg: Option<String> = None;
        let mut last_upstream_raw = String::new();
        let mut last_upstream_headers_display = "(нет ответа)".to_string();
        let mut last_aborted_empty = false;

        for attempt in 0..=STREAM_REPAIR_MAX_RETRIES {
            let mut req_builder = state
                .client
                .request(method.clone(), &target_url)
                .headers(upstream_headers.clone());
            if !upstream_body_bytes.is_empty() {
                req_builder = req_builder.body(upstream_body_bytes.clone());
            }

            let resp = match req_builder.send().await {
                Ok(r) => r,
                Err(e) => {
                    last_err_msg = Some(format!(
                        "Ошибка соединения с апстримом ({target_url}, попытка {}/{}): {e}",
                        attempt + 1,
                        STREAM_REPAIR_MAX_RETRIES + 1
                    ));
                    last_aborted_empty = false;
                    if attempt < STREAM_REPAIR_MAX_RETRIES {
                        tokio::time::sleep(STREAM_REPAIR_RETRY_DELAY).await;
                        continue;
                    }
                    break;
                }
            };

            let upstream_status = resp.status();
            let upstream_resp_headers = resp.headers().clone();
            let upstream_resp_headers_display = format_headers_masked(&upstream_resp_headers);
            let status_is_error =
                upstream_status.is_client_error() || upstream_status.is_server_error();

            if status_is_error {
                last_resp = Some(resp);
                break;
            }

            // Pre-commit peek: buffer leading comments (e.g. `: ping`) and empty/role-only
            // chunks until the first meaningful chunk arrives, so we can retry cleanly
            // before committing HTTP 200 SSE headers to the client.
            let mut stream = resp.bytes_stream();
            let mut processor = StreamRepairProcessor::new(model.clone());
            let mut pre_commit_buf = Vec::new();
            let mut committed = false;
            let mut pre_commit_err: Option<String> = None;

            while let Some(chunk_res) = stream.next().await {
                match chunk_res {
                    Ok(chunk) => {
                        let out = processor.process_chunk(&chunk);
                        if !out.is_empty() {
                            pre_commit_buf.extend_from_slice(&out);
                        }
                        if processor.has_meaningful_chunk() {
                            committed = true;
                            break;
                        }
                        if processor.saw_done || processor.aborted_before_output {
                            break;
                        }
                    }
                    Err(e) => {
                        pre_commit_err = Some(format!(
                            "Ошибка чтения SSE-потока от апстрима (попытка {}/{}): {e}",
                            attempt + 1,
                            STREAM_REPAIR_MAX_RETRIES + 1
                        ));
                        break;
                    }
                }
            }

            if committed {
                let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
                let state_bg = state.clone();
                let method_str = method.to_string();
                let status_text = format_status_text(upstream_status);
                let attempt_note = if attempt > 0 {
                    Some(format!(
                        "(Успешно после {} повторных попыток)",
                        attempt
                    ))
                } else {
                    None
                };

                tokio::spawn(async move {
                    let mut stream_error: Option<String> = None;
                    let mut client_disconnected = false;

                    if !pre_commit_buf.is_empty()
                        && tx.send(Ok(Bytes::from(pre_commit_buf))).await.is_err()
                    {
                        client_disconnected = true;
                    }

                    if !client_disconnected && !processor.terminal_emitted {
                        while let Some(chunk_res) = stream.next().await {
                            match chunk_res {
                                Ok(chunk) => {
                                    let out = processor.process_chunk(&chunk);
                                    if !out.is_empty()
                                        && tx.send(Ok(Bytes::from(out))).await.is_err()
                                    {
                                        client_disconnected = true;
                                        break;
                                    }
                                    if processor.terminal_emitted {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    let msg = format!("Ошибка чтения SSE-потока от апстрима: {e}");
                                    let _ = tx.send(Err(std::io::Error::other(msg.clone()))).await;
                                    stream_error = Some(msg);
                                    break;
                                }
                            }
                        }
                    }

                    if stream_error.is_none() && !client_disconnected {
                        let tail_and_repair = processor.finish();
                        if !tail_and_repair.is_empty() {
                            let _ = tx.send(Ok(Bytes::from(tail_and_repair))).await;
                        }
                    }

                    drop(tx);

                    let final_kind = processor.final_kind();
                    let is_error =
                        stream_error.is_some() || final_kind == RequestKind::ReasoningAborted;
                    let error_message = stream_error.clone().or_else(|| {
                        if final_kind == RequestKind::ReasoningAborted {
                            Some(
                                "Апстрим оборвал поток на этапе reasoning без content/tool_calls и без finish_reason; клиенту отправлен finish_reason: \"error\" без [DONE]"
                                    .to_string(),
                            )
                        } else {
                            None
                        }
                    });

                    let upstream_raw_log = processor.raw_upstream_log();
                    let mut output_sse_log = processor.output_sse_log();
                    if let Some(ref note) = attempt_note {
                        output_sse_log = format!("{note}\n\n{output_sse_log}");
                    }
                    if let Some(ref err) = stream_error {
                        output_sse_log.push_str(&format!("\n\n({err})"));
                    } else if final_kind == RequestKind::ReasoningAborted {
                        output_sse_log.push_str(
                            "\n\n([REASONING ABORTED] Отправлен finish_reason: \"error\" без data: [DONE])",
                        );
                    } else if client_disconnected {
                        output_sse_log
                            .push_str("\n\n(Клиент разорвал соединение до завершения потока)");
                    }

                    send_log(
                        &state_bg,
                        LogEntry {
                            id,
                            timestamp,
                            method: method_str,
                            path: display_path,
                            target_url,
                            model: processor.model,
                            status_code: Some(upstream_status.as_u16()),
                            status_text,
                            is_error,
                            latency_ms: started.elapsed().as_millis() as u64,
                            usage: processor.usage,
                            kind: final_kind,
                            client_request_headers: client_headers_display,
                            client_request_body: client_body_display,
                            upstream_request_headers: upstream_headers_display,
                            upstream_request_body: upstream_body_display,
                            upstream_response_headers: upstream_resp_headers_display,
                            upstream_response_body: upstream_raw_log,
                            emulated_sse: output_sse_log,
                            error_message,
                        },
                    );
                });

                return build_sse_stream_response(upstream_status, rx);
            }

            // Stream ended or errored before any meaningful chunk was committed to the client.
            let tail = processor.finish();
            if !tail.is_empty() {
                pre_commit_buf.extend_from_slice(&tail);
            }
            last_upstream_headers_display = upstream_resp_headers_display.clone();
            last_upstream_raw = processor.raw_upstream_log();

            // If upstream returned a non-SSE non-empty body on HTTP 200 (no `data:` lines and no `[DONE]`),
            // pass it straight through without wasting retries.
            if pre_commit_err.is_none()
                && !processor.has_data_chunk
                && !processor.saw_done
                && !processor.aborted_before_output
                && !last_upstream_raw.trim().is_empty()
            {
                let raw_bytes = pre_commit_buf;
                let body_display = pretty_json_or_raw(&raw_bytes);
                send_log(
                    &state,
                    LogEntry {
                        id,
                        timestamp,
                        method: method.to_string(),
                        path: display_path,
                        target_url,
                        model: processor.model,
                        status_code: Some(upstream_status.as_u16()),
                        status_text: format_status_text(upstream_status),
                        is_error: false,
                        latency_ms: started.elapsed().as_millis() as u64,
                        usage: processor.usage,
                        kind: RequestKind::StreamRepair,
                        client_request_headers: client_headers_display,
                        client_request_body: client_body_display,
                        upstream_request_headers: upstream_headers_display,
                        upstream_request_body: upstream_body_display,
                        upstream_response_headers: upstream_resp_headers_display,
                        upstream_response_body: body_display.clone(),
                        emulated_sse: format!(
                            "(Ответ апстрима не содержал SSE-событий data:, возвращён клиенту без изменений)\n\n{body_display}"
                        ),
                        error_message: None,
                    },
                );
                return build_passthrough_response(upstream_status, &upstream_resp_headers, raw_bytes);
            }

            if let Some(err) = pre_commit_err {
                last_err_msg = Some(err);
                last_aborted_empty = false;
            } else {
                last_aborted_empty = true;
                last_err_msg = Some(format!(
                    "Апстрим закрыл поток без content/tool_calls и без finish_reason (попытка {}/{})",
                    attempt + 1,
                    STREAM_REPAIR_MAX_RETRIES + 1
                ));
            }

            if attempt < STREAM_REPAIR_MAX_RETRIES {
                tokio::time::sleep(STREAM_REPAIR_RETRY_DELAY).await;
                continue;
            }
        }

        match last_resp {
            Some(r) => r,
            None => {
                let err_msg = last_err_msg.unwrap_or_else(|| {
                    "Апстрим не прислал ни одного чанка данных после всех повторных попыток"
                        .to_string()
                });
                let (resp, err_bytes) = build_error_response(StatusCode::BAD_GATEWAY, &err_msg);
                let final_kind = if last_aborted_empty {
                    RequestKind::ReasoningAborted
                } else {
                    RequestKind::StreamRepair
                };
                send_log(
                    &state,
                    LogEntry {
                        id,
                        timestamp,
                        method: method.to_string(),
                        path: display_path,
                        target_url,
                        model,
                        status_code: Some(StatusCode::BAD_GATEWAY.as_u16()),
                        status_text: format_status_text(StatusCode::BAD_GATEWAY),
                        is_error: true,
                        latency_ms: started.elapsed().as_millis() as u64,
                        usage: TokenUsage::default(),
                        kind: final_kind,
                        client_request_headers: client_headers_display,
                        client_request_body: client_body_display,
                        upstream_request_headers: upstream_headers_display,
                        upstream_request_body: upstream_body_display,
                        upstream_response_headers: last_upstream_headers_display,
                        upstream_response_body: if last_upstream_raw.is_empty() {
                            pretty_json_or_raw(&err_bytes)
                        } else {
                            last_upstream_raw
                        },
                        emulated_sse: format!(
                            "(Клиенту возвращён 502 Bad Gateway после {} попыток; finish_reason: \"stop\" НЕ синтезирован)\n\n{err_msg}",
                            STREAM_REPAIR_MAX_RETRIES + 1
                        ),
                        error_message: Some(err_msg),
                    },
                );
                return resp;
            }
        }
    } else {
        // Build and execute the reqwest request (Sync->SSE and Passthrough).
        let req_builder = state
            .client
            .request(method.clone(), &target_url)
            .headers(upstream_headers);

        let req_builder = if upstream_body_bytes.is_empty() {
            req_builder
        } else {
            req_builder.body(upstream_body_bytes)
        };

        match req_builder.send().await {
            Ok(r) => r,
            Err(e) => {
                let err_msg = format!("Ошибка соединения с апстримом ({target_url}): {e}");
                let (resp, err_bytes) = build_error_response(StatusCode::BAD_GATEWAY, &err_msg);
                send_log(
                    &state,
                    LogEntry {
                        id,
                        timestamp,
                        method: method.to_string(),
                        path: display_path,
                        target_url,
                        model,
                        status_code: Some(StatusCode::BAD_GATEWAY.as_u16()),
                        status_text: format_status_text(StatusCode::BAD_GATEWAY),
                        is_error: true,
                        latency_ms: started.elapsed().as_millis() as u64,
                        usage: TokenUsage::default(),
                        kind,
                        client_request_headers: client_headers_display,
                        client_request_body: client_body_display,
                        upstream_request_headers: upstream_headers_display,
                        upstream_request_body: upstream_body_display,
                        upstream_response_headers: "(нет ответа)".to_string(),
                        upstream_response_body: pretty_json_or_raw(&err_bytes),
                        emulated_sse: format!("(Ошибка апстрима, SSE не сформирован)\n\n{err_msg}"),
                        error_message: Some(err_msg),
                    },
                );
                return resp;
            }
        }
    };

    let upstream_status = upstream_resp.status();
    let upstream_resp_headers = upstream_resp.headers().clone();
    let upstream_resp_headers_display = format_headers_masked(&upstream_resp_headers);
    let status_is_error = upstream_status.is_client_error() || upstream_status.is_server_error();

    let upstream_resp_bytes = match upstream_resp.bytes().await {
        Ok(b) => b.to_vec(),
        Err(e) => {
            let err_msg = format!("Ошибка чтения ответа от апстрима: {e}");
            let (resp, err_bytes) = build_error_response(StatusCode::BAD_GATEWAY, &err_msg);
            send_log(
                &state,
                LogEntry {
                    id,
                    timestamp,
                    method: method.to_string(),
                    path: display_path,
                    target_url,
                    model,
                    status_code: Some(StatusCode::BAD_GATEWAY.as_u16()),
                    status_text: format_status_text(StatusCode::BAD_GATEWAY),
                    is_error: true,
                    latency_ms: started.elapsed().as_millis() as u64,
                    usage: TokenUsage::default(),
                    kind,
                    client_request_headers: client_headers_display,
                    client_request_body: client_body_display,
                    upstream_request_headers: upstream_headers_display,
                    upstream_request_body: upstream_body_display,
                    upstream_response_headers: upstream_resp_headers_display,
                    upstream_response_body: pretty_json_or_raw(&err_bytes),
                    emulated_sse: format!("(Ошибка чтения ответа, SSE не сформирован)\n\n{err_msg}"),
                    error_message: Some(err_msg),
                },
            );
            return resp;
        }
    };

    let upstream_resp_body_display = pretty_json_or_raw(&upstream_resp_bytes);
    let parsed_response_json = serde_json::from_slice::<Value>(&upstream_resp_bytes).ok();
    let usage = parsed_response_json
        .as_ref()
        .map(extract_usage)
        .unwrap_or_default();

    if model.is_none() {
        model = parsed_response_json
            .as_ref()
            .and_then(|v| v.get("model"))
            .and_then(Value::as_str)
            .map(String::from);
    }

    let latency_ms = started.elapsed().as_millis() as u64;

    match kind {
        RequestKind::StreamToSync if !status_is_error => {
            if let Some(ref completion_json) = parsed_response_json {
                if let Some(sse_payload) =
                    chat_completion_to_sse(completion_json, id, model.as_deref())
                {
                    send_log(
                        &state,
                        LogEntry {
                            id,
                            timestamp,
                            method: method.to_string(),
                            path: display_path,
                            target_url,
                            model,
                            status_code: Some(upstream_status.as_u16()),
                            status_text: format_status_text(upstream_status),
                            is_error: false,
                            latency_ms,
                            usage,
                            kind,
                            client_request_headers: client_headers_display,
                            client_request_body: client_body_display,
                            upstream_request_headers: upstream_headers_display,
                            upstream_request_body: upstream_body_display,
                            upstream_response_headers: upstream_resp_headers_display,
                            upstream_response_body: upstream_resp_body_display,
                            emulated_sse: sse_payload.clone(),
                            error_message: None,
                        },
                    );
                    return build_sse_response(upstream_status, sse_payload);
                }
            }

            // Upstream returned non-completion JSON or invalid JSON — forward as-is so the client sees it.
            let note = "(Ответ апстрима не является валидным JSON chat.completion; возвращён клиенту без изменений)";
            send_log(
                &state,
                LogEntry {
                    id,
                    timestamp,
                    method: method.to_string(),
                    path: display_path,
                    target_url,
                    model,
                    status_code: Some(upstream_status.as_u16()),
                    status_text: format_status_text(upstream_status),
                    is_error: true,
                    latency_ms,
                    usage,
                    kind,
                    client_request_headers: client_headers_display,
                    client_request_body: client_body_display,
                    upstream_request_headers: upstream_headers_display,
                    upstream_request_body: upstream_body_display,
                    upstream_response_headers: upstream_resp_headers_display,
                    upstream_response_body: upstream_resp_body_display.clone(),
                    emulated_sse: format!("{note}\n\n{upstream_resp_body_display}"),
                    error_message: Some(note.to_string()),
                },
            );
            build_passthrough_response(upstream_status, &upstream_resp_headers, upstream_resp_bytes)
        }
        RequestKind::StreamToSync
        | RequestKind::StreamRepair
        | RequestKind::StreamRepaired
        | RequestKind::ReasoningAborted => {
            // 4xx/5xx from upstream: pass through status and error body verbatim.
            let note = format!(
                "(Апстрим вернул HTTP {}, ошибка передана клиенту без SSE-эмуляции/ремонта)",
                upstream_status.as_u16()
            );
            send_log(
                &state,
                LogEntry {
                    id,
                    timestamp,
                    method: method.to_string(),
                    path: display_path,
                    target_url,
                    model,
                    status_code: Some(upstream_status.as_u16()),
                    status_text: format_status_text(upstream_status),
                    is_error: true,
                    latency_ms,
                    usage,
                    kind,
                    client_request_headers: client_headers_display,
                    client_request_body: client_body_display,
                    upstream_request_headers: upstream_headers_display,
                    upstream_request_body: upstream_body_display,
                    upstream_response_headers: upstream_resp_headers_display,
                    upstream_response_body: upstream_resp_body_display.clone(),
                    emulated_sse: format!("{note}\n\n{upstream_resp_body_display}"),
                    error_message: Some(note),
                },
            );
            build_passthrough_response(upstream_status, &upstream_resp_headers, upstream_resp_bytes)
        }
        RequestKind::Passthrough => {
            send_log(
                &state,
                LogEntry {
                    id,
                    timestamp,
                    method: method.to_string(),
                    path: display_path,
                    target_url,
                    model,
                    status_code: Some(upstream_status.as_u16()),
                    status_text: format_status_text(upstream_status),
                    is_error: status_is_error,
                    latency_ms,
                    usage,
                    kind,
                    client_request_headers: client_headers_display,
                    client_request_body: client_body_display,
                    upstream_request_headers: upstream_headers_display,
                    upstream_request_body: upstream_body_display,
                    upstream_response_headers: upstream_resp_headers_display,
                    upstream_response_body: upstream_resp_body_display,
                    emulated_sse: "(Запрос выполнен в режиме PASSTHROUGH — SSE-эмуляция не применялась)".to_string(),
                    error_message: if status_is_error {
                        Some(format!("HTTP {}", upstream_status.as_u16()))
                    } else {
                        None
                    },
                },
            );
            build_passthrough_response(upstream_status, &upstream_resp_headers, upstream_resp_bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{format_client_base_url, mask_header_value};

    #[test]
    fn url_joining_deduplicates_v1() {
        assert_eq!(
            build_upstream_url("https://api.openai.com", "/v1/chat/completions", None),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            build_upstream_url("https://api.openai.com/", "/v1/chat/completions", None),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            build_upstream_url("https://api.openai.com/v1", "/v1/chat/completions", None),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            build_upstream_url("https://api.openai.com/v1/", "/v1/chat/completions", None),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            build_upstream_url("https://api.openai.com/v1", "/chat/completions", None),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            build_upstream_url("https://example.com/openai/v1", "/v1/models", Some("limit=10")),
            "https://example.com/openai/v1/models?limit=10"
        );
        assert_eq!(
            build_upstream_url("https://example.com/v1", "/v1", None),
            "https://example.com/v1"
        );
        assert_eq!(
            build_upstream_url("http://localhost:11434", "/v1/models", Some("a=1&b=2")),
            "http://localhost:11434/v1/models?a=1&b=2"
        );
    }

    #[test]
    fn detects_chat_completions_paths() {
        assert!(is_chat_completions_path("/v1/chat/completions"));
        assert!(is_chat_completions_path("/chat/completions"));
        assert!(is_chat_completions_path("/openai/v1/chat/completions/"));
        assert!(!is_chat_completions_path("/v1/models"));
        assert!(!is_chat_completions_path("/v1/completions"));
    }

    #[test]
    fn transforms_stream_request() {
        let mut req = json!({
            "model": "gpt-4o",
            "stream": true,
            "stream_options": { "include_usage": true },
            "messages": [{ "role": "user", "content": "hi" }]
        });
        transform_stream_to_sync(&mut req);
        assert_eq!(req["stream"], json!(false));
        assert!(req.get("stream_options").is_none());
        assert_eq!(req["model"], json!("gpt-4o"));
    }

    #[test]
    fn converts_completion_with_reasoning_and_tool_calls_to_sse() {
        let completion = json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Calling tool",
                    "reasoning_content": "I should call weather tool",
                    "reasoning": "Thought process",
                    "tool_calls": [
                        {
                            "id": "call_a",
                            "type": "function",
                            "function": { "name": "get_weather", "arguments": "{\"city\":\"Berlin\"}" }
                        },
                        {
                            "id": "call_b",
                            "type": "function",
                            "function": { "name": "get_time", "arguments": "{}" }
                        }
                    ]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 40,
                "total_tokens": 65
            }
        });

        let sse = chat_completion_to_sse(&completion, 1, None).expect("should emit SSE");
        assert!(sse.ends_with("data: [DONE]\n\n"));

        let events: Vec<&str> = sse
            .split("\n\n")
            .filter_map(|block| block.strip_prefix("data: "))
            .collect();
        assert_eq!(events.len(), 3);

        let first: Value = serde_json::from_str(events[0]).unwrap();
        assert_eq!(first["object"], "chat.completion.chunk");
        assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(first["choices"][0]["delta"]["content"], "Calling tool");
        assert_eq!(
            first["choices"][0]["delta"]["reasoning_content"],
            "I should call weather tool"
        );
        assert_eq!(first["choices"][0]["delta"]["reasoning"], "Thought process");
        assert_eq!(first["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(first["choices"][0]["delta"]["tool_calls"][1]["index"], 1);
        assert!(first["choices"][0]["finish_reason"].is_null());

        let final_chunk: Value = serde_json::from_str(events[1]).unwrap();
        assert_eq!(final_chunk["object"], "chat.completion.chunk");
        assert_eq!(final_chunk["choices"][0]["delta"], json!({}));
        assert_eq!(final_chunk["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(final_chunk["usage"]["prompt_tokens"], 25);
        assert_eq!(final_chunk["usage"]["completion_tokens"], 40);

        assert_eq!(events[2], "[DONE]");
    }

    #[test]
    fn non_completion_json_returns_none() {
        let error_json = json!({ "error": { "message": "bad request" } });
        assert!(chat_completion_to_sse(&error_json, 1, None).is_none());
    }

    #[test]
    fn masks_sensitive_headers() {
        assert_eq!(
            mask_header_value("Authorization", "Bearer sk-1234567890abcdef"),
            "Bearer sk-1...cdef"
        );
        assert_eq!(mask_header_value("x-api-key", "short"), "***");
        assert_eq!(
            mask_header_value("content-type", "application/json"),
            "application/json"
        );
    }

    #[test]
    fn formats_client_url_correctly() {
        assert_eq!(
            format_client_base_url("127.0.0.1:8787"),
            "http://127.0.0.1:8787/v1"
        );
        assert_eq!(
            format_client_base_url("0.0.0.0:9000"),
            "http://127.0.0.1:9000/v1"
        );
        assert_eq!(
            format_client_base_url("[::]:8787"),
            "http://[::1]:8787/v1"
        );
    }

    #[test]
    fn transforms_stream_request_for_repair() {
        let mut req = json!({
            "model": "gpt-4o",
            "stream": true,
            "stream_options": { "include_usage": true },
            "messages": [{ "role": "user", "content": "hi" }]
        });
        transform_stream_for_repair(&mut req);
        assert_eq!(req["stream"], json!(true));
        assert!(req.get("stream_options").is_none());
        assert_eq!(req["model"], json!("gpt-4o"));
    }

    #[test]
    fn stream_repair_leaves_valid_stream_untouched() {
        let input = concat!(
            ": ping\n\n",
            "data: {\"id\":\"1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
            "data: [DONE]\n\n"
        );
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        assert_eq!(String::from_utf8(out).unwrap(), input);
        assert!(!proc.emitted_repair);
        assert!(!proc.aborted_before_output);
        assert_eq!(proc.valid_finish_reason.as_deref(), Some("stop"));
        assert!(proc.saw_done);
        assert_eq!(proc.response_id.as_deref(), Some("1"));
        assert_eq!(proc.model.as_deref(), Some("m1"));
        assert_eq!(proc.usage.prompt_tokens, Some(5));
        assert_eq!(proc.usage.completion_tokens, Some(2));
        assert_eq!(proc.final_kind(), RequestKind::StreamRepair);
    }

    #[test]
    fn stream_repair_synthesizes_stop_and_done_on_eof() {
        let input = "data: {\"id\":\"1\",\"model\":\"my-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n";
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        let expected = concat!(
            "data: {\"id\":\"1\",\"model\":\"my-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"my-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        assert_eq!(String::from_utf8(out).unwrap(), expected);
        assert!(proc.emitted_repair);
        assert!(proc.has_content);
        assert!(!proc.has_tool_calls);
        assert!(!proc.saw_done);
        assert_eq!(proc.final_kind(), RequestKind::StreamRepaired);
    }

    #[test]
    fn stream_repair_synthesizes_tool_calls_and_adds_missing_indices() {
        let input = "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ls\",\"arguments\":\"{}\"}},{\"id\":\"call_2\",\"type\":\"function\",\"function\":{\"name\":\"pwd\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n";
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        let out_str = String::from_utf8(out).unwrap();
        assert!(proc.emitted_repair);
        assert!(proc.has_tool_calls);
        assert_eq!(proc.final_kind(), RequestKind::StreamRepaired);

        let first_line = out_str.lines().next().unwrap();
        let first_json: Value =
            serde_json::from_str(first_line.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(first_json["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(first_json["choices"][0]["delta"]["tool_calls"][1]["index"], 1);

        assert!(out_str.contains(
            "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"proxy\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
        ));
        assert!(out_str.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn stream_repair_injects_chunk_before_done_without_duplicating_done() {
        let input = concat!(
            "data: {\"id\":\"abc\",\"model\":\"gpt-x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        let out_str = String::from_utf8(out).unwrap();
        assert!(proc.emitted_repair);
        assert!(proc.saw_done);
        assert_eq!(proc.final_kind(), RequestKind::StreamRepaired);
        let repair_pos = out_str
            .find("\"finish_reason\":\"stop\"")
            .expect("repair chunk missing");
        let done_pos = out_str.find("data: [DONE]").unwrap();
        assert!(repair_pos < done_pos);
        assert_eq!(out_str.matches("data: [DONE]").count(), 1);
    }

    #[test]
    fn stream_repair_aborts_on_reasoning_only_with_ping_and_done() {
        let input = concat!(
            "data: {\"id\":\"chatcmpl-r\",\"model\":\"reasoner\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"thinking...\"},\"finish_reason\":null}]}\n\n",
            ": ping\n\n",
            "data: [DONE]\n\n"
        );
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        let out_str = String::from_utf8(out).unwrap();
        assert!(proc.has_reasoning);
        assert!(!proc.has_content);
        assert!(!proc.has_tool_calls);
        assert!(proc.aborted_before_output);
        assert!(proc.terminal_emitted);
        assert!(!proc.emitted_repair);
        assert_eq!(proc.final_kind(), RequestKind::ReasoningAborted);
        assert!(out_str.contains(": ping"));
        assert!(!out_str.contains("\"finish_reason\":\"stop\""));
        assert!(!out_str.contains("data: [DONE]"));
        assert!(out_str.contains(
            "data: {\"id\":\"chatcmpl-r\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"reasoner\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"error\"}]}\n\n"
        ));
    }

    #[test]
    fn stream_repair_aborts_on_reasoning_only_eof() {
        let input = "data: {\"id\":\"chatcmpl-r2\",\"model\":\"r-model\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"step 1\"},\"finish_reason\":null}]}\n\n";
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        let out_str = String::from_utf8(out).unwrap();
        assert!(proc.aborted_before_output);
        assert_eq!(proc.final_kind(), RequestKind::ReasoningAborted);
        assert!(!out_str.contains("\"finish_reason\":\"stop\""));
        assert!(!out_str.contains("data: [DONE]"));
        assert!(out_str.contains("\"finish_reason\":\"error\""));
    }

    #[test]
    fn stream_repair_pre_token_abort_marks_retry_without_stop_chunk() {
        let input = concat!(
            ": ping\n\n",
            "data: {\"id\":\"empty\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
            "data: [DONE]\n\n"
        );
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(input.as_bytes());
        out.extend_from_slice(&proc.finish());

        let out_str = String::from_utf8(out).unwrap();
        assert!(!proc.has_meaningful_chunk());
        assert!(proc.aborted_before_output);
        assert!(!proc.emitted_repair);
        assert_eq!(proc.final_kind(), RequestKind::ReasoningAborted);
        assert!(!out_str.contains("\"finish_reason\":\"stop\""));
        assert!(!out_str.contains("data: [DONE]"));
    }

    #[test]
    fn stream_repair_handles_utf8_and_line_splits_and_missing_trailing_newline() {
        let input = "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Привет\",\"tool_calls\":[]},\"finish_reason\":null}]}";
        let bytes = input.as_bytes();
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = Vec::new();
        // Feed 1 byte at a time to stress-test multi-byte UTF-8 and line boundary handling.
        for b in bytes {
            out.extend_from_slice(&proc.process_chunk(&[*b]));
        }
        out.extend_from_slice(&proc.finish());

        let out_str = String::from_utf8(out).unwrap();
        assert!(proc.emitted_repair);
        assert!(!proc.has_tool_calls);
        assert!(out_str.contains("Привет"));
        assert!(out_str.contains("\n\ndata: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"proxy\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"));
        assert!(out_str.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn stream_repair_skips_synthesis_when_no_data_chunks_seen() {
        let mut proc = StreamRepairProcessor::new(None);
        let mut out = proc.process_chunk(b": keepalive\n\n");
        out.extend_from_slice(&proc.finish());

        assert_eq!(String::from_utf8(out).unwrap(), ": keepalive\n\n");
        assert!(!proc.emitted_repair);
        assert!(!proc.aborted_before_output);
    }

    #[test]
    fn reasoning_effort_override_applies_correctly() {
        let mut req = json!({
            "model": "gpt-5",
            "reasoning_effort": "high",
            "messages": []
        });
        apply_reasoning_effort_override(&mut req, ReasoningEffortOverride::Off);
        assert_eq!(req["reasoning_effort"], json!("high"));

        apply_reasoning_effort_override(&mut req, ReasoningEffortOverride::Low);
        assert_eq!(req["reasoning_effort"], json!("low"));

        apply_reasoning_effort_override(&mut req, ReasoningEffortOverride::Max);
        assert_eq!(req["reasoning_effort"], json!("max"));
    }

    #[test]
    fn app_config_defaults_mode_and_reasoning_effort_when_missing_in_json() {
        let raw = r#"{"host_url":"https://api.openai.com/v1","api_key":"","listen_addr":"127.0.0.1:8787"}"#;
        let cfg: AppConfig = serde_json::from_str(raw).unwrap();
        assert_eq!(cfg.mode, ProxyMode::SyncToSse);
        assert_eq!(cfg.reasoning_effort, ReasoningEffortOverride::Off);
    }

    #[tokio::test]
    async fn stream_repair_end_to_end_over_http() {
        use std::sync::Mutex;

        // Shared capture of the JSON body received by the mock upstream.
        let captured_req = Arc::new(Mutex::new(None::<Value>));
        let captured_req_srv = Arc::clone(&captured_req);

        let mock_app = Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |axum::extract::Json(body): axum::extract::Json<Value>| {
                let captured = Arc::clone(&captured_req_srv);
                async move {
                    *captured.lock().unwrap() = Some(body);
                    // Simulate a broken provider that emits a tool_call delta without index and closes without finish_reason or [DONE].
                    let sse = "data: {\"id\":\"chatcmpl-up\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n";
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        );

        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_app).await;
        });

        let (log_tx, mut log_rx) = mpsc::unbounded_channel();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();

        let state = ProxyState {
            client: reqwest::Client::new(),
            upstream_base_url: format!("http://{mock_addr}/v1"),
            api_key: None,
            mode: ProxyMode::StreamRepair,
            reasoning_effort: ReasoningEffortOverride::Medium,
            log_tx,
            egui_ctx: egui::Context::default(),
            next_id: Arc::new(AtomicU64::new(1)),
        };

        let proxy_app = Router::new()
            .fallback(proxy_handler)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .with_state(state);

        let proxy_task = tokio::spawn(async move {
            let _ = axum::serve(proxy_listener, proxy_app).await;
        });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "test-model",
                "stream": true,
                "reasoning_effort": "high",
                "stream_options": { "include_usage": true },
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let content_type = resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(content_type.starts_with("text/event-stream"));

        let body = resp.text().await.unwrap();
        assert!(body.contains("chatcmpl-up"));
        assert!(body.contains("\"index\":0"));
        assert!(body.contains(
            "data: {\"id\":\"chatcmpl-up\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"
        ));
        assert!(body.ends_with("data: [DONE]\n\n"));

        // Verify upstream request kept stream: true, stripped stream_options, and overrode reasoning_effort.
        let sent_body = captured_req.lock().unwrap().clone().unwrap();
        assert_eq!(sent_body["stream"], json!(true));
        assert!(sent_body.get("stream_options").is_none());
        assert_eq!(sent_body["reasoning_effort"], json!("medium"));

        // Verify logger entry is marked [STREAM REPAIRED].
        let entry = tokio::time::timeout(Duration::from_secs(2), log_rx.recv())
            .await
            .expect("log entry timeout")
            .expect("log channel closed");
        assert_eq!(entry.kind, RequestKind::StreamRepaired);
        assert_eq!(entry.kind.tag(), "[STREAM REPAIRED]");
        assert_eq!(entry.model.as_deref(), Some("test-model"));
        assert!(!entry.is_error);

        proxy_task.abort();
        mock_task.abort();
    }

    #[tokio::test]
    async fn stream_repair_retries_on_empty_abort_then_succeeds() {
        use std::sync::atomic::AtomicUsize;

        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_srv = Arc::clone(&attempts);

        let mock_app = Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let n = attempts_srv.fetch_add(1, Ordering::SeqCst);
                async move {
                    let sse = if n == 0 {
                        // First attempt aborts immediately after : ping and [DONE] (no content/reasoning).
                        ": ping\n\ndata: [DONE]\n\n"
                    } else {
                        // Second attempt produces real content.
                        "data: {\"id\":\"retry-ok\",\"model\":\"test-m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                    };
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        );

        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_app).await;
        });

        let (log_tx, mut log_rx) = mpsc::unbounded_channel();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();

        let state = ProxyState {
            client: reqwest::Client::new(),
            upstream_base_url: format!("http://{mock_addr}/v1"),
            api_key: None,
            mode: ProxyMode::StreamRepair,
            reasoning_effort: ReasoningEffortOverride::Off,
            log_tx,
            egui_ctx: egui::Context::default(),
            next_id: Arc::new(AtomicU64::new(1)),
        };

        let proxy_app = Router::new()
            .fallback(proxy_handler)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .with_state(state);

        let proxy_task = tokio::spawn(async move {
            let _ = axum::serve(proxy_listener, proxy_app).await;
        });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "test-m",
                "stream": true,
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.text().await.unwrap();
        assert!(body.contains("\"Hello\""));
        assert_eq!(attempts.load(Ordering::SeqCst), 2);

        let entry = tokio::time::timeout(Duration::from_secs(2), log_rx.recv())
            .await
            .expect("log entry timeout")
            .expect("log channel closed");
        assert_eq!(entry.kind, RequestKind::StreamRepair);
        assert!(!entry.is_error);

        proxy_task.abort();
        mock_task.abort();
    }

    #[tokio::test]
    async fn stream_repair_end_to_end_reasoning_aborted() {
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async move {
                let sse = concat!(
                    "data: {\"id\":\"chatcmpl-abort\",\"model\":\"r1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm\"},\"finish_reason\":null}]}\n\n",
                    ": ping\n\n",
                    "data: [DONE]\n\n"
                );
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap()
            }),
        );

        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_task = tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_app).await;
        });

        let (log_tx, mut log_rx) = mpsc::unbounded_channel();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();

        let state = ProxyState {
            client: reqwest::Client::new(),
            upstream_base_url: format!("http://{mock_addr}/v1"),
            api_key: None,
            mode: ProxyMode::StreamRepair,
            reasoning_effort: ReasoningEffortOverride::Off,
            log_tx,
            egui_ctx: egui::Context::default(),
            next_id: Arc::new(AtomicU64::new(1)),
        };

        let proxy_app = Router::new()
            .fallback(proxy_handler)
            .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
            .with_state(state);

        let proxy_task = tokio::spawn(async move {
            let _ = axum::serve(proxy_listener, proxy_app).await;
        });

        let resp = reqwest::Client::new()
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .json(&json!({
                "model": "r1",
                "stream": true,
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.text().await.unwrap();
        assert!(body.contains("reasoning_content"));
        assert!(body.contains("\"finish_reason\":\"error\""));
        assert!(!body.contains("\"finish_reason\":\"stop\""));
        assert!(!body.contains("data: [DONE]"));

        let entry = tokio::time::timeout(Duration::from_secs(2), log_rx.recv())
            .await
            .expect("log entry timeout")
            .expect("log channel closed");
        assert_eq!(entry.kind, RequestKind::ReasoningAborted);
        assert_eq!(entry.kind.tag(), "[REASONING ABORTED]");
        assert!(entry.is_error);

        proxy_task.abort();
        mock_task.abort();
    }
}
