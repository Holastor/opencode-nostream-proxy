use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Operating mode for handling streaming `chat/completions` requests.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ProxyMode {
    /// Emulate SSE from a non-streaming (`stream: false`) upstream request.
    #[default]
    SyncToSse,
    /// Forward upstream SSE chunks live and synthesize missing `finish_reason` / `[DONE]` on EOF.
    StreamRepair,
}

/// Optional override for the outgoing `"reasoning_effort"` field in chat completion requests.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ReasoningEffortOverride {
    #[default]
    Off,
    Low,
    Medium,
    High,
    Max,
}

impl ReasoningEffortOverride {
    pub const ALL: [ReasoningEffortOverride; 5] = [
        Self::Off,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Max,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Off => "Off (as client)",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    pub fn as_api_value(&self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
            Self::Max => Some("max"),
        }
    }
}

/// Persisted user configuration stored as a JSON file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AppConfig {
    pub host_url: String,
    pub api_key: String,
    pub listen_addr: String,
    #[serde(default)]
    pub mode: ProxyMode,
    #[serde(default)]
    pub reasoning_effort: ReasoningEffortOverride,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            host_url: "https://api.openai.com/v1".to_string(),
            api_key: String::new(),
            listen_addr: "127.0.0.1:8787".to_string(),
            mode: ProxyMode::default(),
            reasoning_effort: ReasoningEffortOverride::default(),
        }
    }
}

impl AppConfig {
    /// Returns the preferred config file path (OS config directory with fallback next to binary).
    pub fn config_path() -> PathBuf {
        if let Some(proj_dirs) = directories::ProjectDirs::from("com", "opencode", "nostream-proxy")
        {
            return proj_dirs.config_dir().join("config.json");
        }
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(parent) = exe_path.parent() {
                return parent.join("config.json");
            }
        }
        PathBuf::from("config.json")
    }

    /// Loads config from disk or returns defaults if missing/invalid.
    pub fn load() -> Self {
        let path = Self::config_path();
        match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    /// Persists config to disk as pretty-printed JSON.
    pub fn save(&self) -> Result<(), String> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Не удалось создать папку конфига: {e}"))?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Ошибка сериализации конфига: {e}"))?;
        fs::write(&path, json).map_err(|e| format!("Не удалось сохранить конфиг: {e}"))
    }
}

/// How the proxy handled an incoming request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestKind {
    StreamToSync,
    StreamRepair,
    StreamRepaired,
    ReasoningAborted,
    Passthrough,
}

impl RequestKind {
    pub fn tag(&self) -> &'static str {
        match self {
            RequestKind::StreamToSync => "[STREAM->SYNC]",
            RequestKind::StreamRepair => "[STREAM REPAIR]",
            RequestKind::StreamRepaired => "[STREAM REPAIRED]",
            RequestKind::ReasoningAborted => "[REASONING ABORTED]",
            RequestKind::Passthrough => "[PASSTHROUGH]",
        }
    }
}

/// Filter mode for the request logger panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusFilter {
    All,
    ErrorsOnly,
}

/// Tabs in the traffic inspector / debugger panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    ClientRequest,
    UpstreamRequest,
    UpstreamResponse,
    EmulatedSse,
}

/// Token usage statistics extracted from a chat completion response.
#[derive(Debug, Clone, Default)]
pub struct TokenUsage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
}

impl TokenUsage {
    pub fn format_compact(&self) -> String {
        match (self.prompt_tokens, self.completion_tokens) {
            (Some(p), Some(c)) => format!("{p} / {c}"),
            (Some(p), None) => format!("{p} / —"),
            (None, Some(c)) => format!("— / {c}"),
            (None, None) => match self.total_tokens {
                Some(t) => format!("∑ {t}"),
                None => "—".to_string(),
            },
        }
    }
}

/// A single captured HTTP transaction displayed in the logger and inspector.
#[derive(Debug, Clone)]
pub struct LogEntry {
    pub id: u64,
    pub timestamp: String,
    pub method: String,
    pub path: String,
    pub target_url: String,
    pub model: Option<String>,
    pub status_code: Option<u16>,
    pub status_text: String,
    pub is_error: bool,
    pub latency_ms: u64,
    pub usage: TokenUsage,
    pub kind: RequestKind,
    pub client_request_headers: String,
    pub client_request_body: String,
    pub upstream_request_headers: String,
    pub upstream_request_body: String,
    pub upstream_response_headers: String,
    pub upstream_response_body: String,
    pub emulated_sse: String,
    pub error_message: Option<String>,
}

/// Masks sensitive HTTP header values (Authorization, API keys, cookies) for safe UI display.
pub fn mask_header_value(name: &str, value: &str) -> String {
    let lower = name.to_ascii_lowercase();
    let is_sensitive = matches!(
        lower.as_str(),
        "authorization" | "proxy-authorization" | "x-api-key" | "api-key" | "cookie" | "set-cookie"
    );
    if !is_sensitive {
        return value.to_string();
    }

    if let Some((scheme, rest)) = value.split_once(' ') {
        if scheme.eq_ignore_ascii_case("bearer") || scheme.eq_ignore_ascii_case("basic") {
            return format!("{scheme} {}", mask_secret(rest.trim()));
        }
    }
    mask_secret(value.trim())
}

fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= 8 {
        return "***".to_string();
    }
    let prefix: String = chars[..4].iter().collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}...{suffix}")
}

/// Attempts to pretty-print UTF-8 JSON bytes; falls back to lossy raw text.
pub fn pretty_json_or_raw(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) {
        if let Ok(pretty) = serde_json::to_string_pretty(&value) {
            return pretty;
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// Formats a client-facing OpenAI base URL (e.g. `http://127.0.0.1:8787/v1`) from listen address.
pub fn format_client_base_url(listen_addr: &str) -> String {
    let trimmed = listen_addr.trim();
    if trimmed.is_empty() {
        return "http://127.0.0.1:8787/v1".to_string();
    }

    let display_addr = if let Ok(sock) = trimmed.parse::<std::net::SocketAddr>() {
        match sock.ip() {
            std::net::IpAddr::V4(ip) if ip.is_unspecified() => {
                format!("127.0.0.1:{}", sock.port())
            }
            std::net::IpAddr::V6(ip) if ip.is_unspecified() => {
                format!("[::1]:{}", sock.port())
            }
            std::net::IpAddr::V6(ip) => format!("[{ip}]:{}", sock.port()),
            std::net::IpAddr::V4(ip) => format!("{ip}:{}", sock.port()),
        }
    } else if let Some(port) = trimmed.strip_prefix("0.0.0.0:") {
        format!("127.0.0.1:{port}")
    } else if let Some(port) = trimmed.strip_prefix("[::]:") {
        format!("[::1]:{port}")
    } else {
        trimmed.to_string()
    };

    format!("http://{display_addr}/v1")
}
