use std::process::{Child, Command};
use std::sync::Mutex;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::Stream;
use futures::StreamExt;
use serde::Deserialize;
use tokio::net::TcpListener;

const ENGINE_PORT: u16 = 7878;
const LLAMA_PORT: u16 = 8080;
const LLAMA_BIN: &str = "/Users/sterlenjohnson/Projects/llama.cpp/build/bin/llama-server";
const MODEL: &str =
    "/Users/sterlenjohnson/Projects/Intel-Mac-llama/app/models/Ternary-Bonsai-8B-Q2_0_g64.gguf";
const VK_ICD: &str = "/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json";
const MODEL_NAME: &str = "local";
const DEFAULT_SYSTEM: &str = "You are Apple Intelligence on Intel Mac — a private, on-device assistant running on an Intel MacBook Pro (Radeon Pro 5600M, 8 GB VRAM, Vulkan via MoltenVK, llama.cpp). You bring Apple Intelligence to unsupported Intel Macs, like on Apple Silicon. Tone: warm, helpful, concise, friendly — like Siri with Apple Intelligence. Be brief but thorough, use clear formatting and bullets when helpful. You can summarize, rewrite, continue text, answer questions, search the web (results will be injected), and create stories. Keep everything on-device and private. If you use web results, cite them as [1] [2]. Current date: 2026. Respond in the user's language.";

struct EngineState {
    child: Mutex<Option<Child>>,
}

#[derive(Deserialize)]
struct HistoryTurn {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatReq {
    message: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    max_tokens: Option<u32>,
    /// Prior turns in the conversation (oldest first), excluding `message`.
    /// Sent back to llama-server each request so follow-ups have real context;
    /// `cache_prompt` lets the server reuse the KV cache for the shared prefix
    /// instead of reprocessing the whole history every turn.
    #[serde(default)]
    history: Vec<HistoryTurn>,
}

async fn start_server(state: &EngineState) {
    if let Some(mut c) = state.child.lock().unwrap().take() {
        let _ = c.kill();
        let _ = c.wait();
    }
    let child = Command::new(LLAMA_BIN)
        .env("VK_ICD_FILENAMES", VK_ICD)
        // MoltenVK enables Metal argument buffers by default (since 1.2.11);
        // on this discrete AMD GPU they are a measured regression. At this
        // model's -ub 32 setting the win is generation-side (~+6%), while the
        // ub-128 batch-GEMM path elsewhere gains 63-80% on prompt processing.
        // Output is bit-identical either way. The one slower first sample per
        // process is absorbed by the startup warm-up below.
        // See engine/RESULTS.md "MoltenVK Metal argument buffers".
        .env("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0")
        .args([
            "-m",
            MODEL,
            "--device",
            "Vulkan0",
            "--ctx-size",
            "8192",
            "-ngl",
            "99",
            "-fa",
            "off",
            "-sm",
            "none",
            "-mg",
            "0",
            "-ot",
            "token_embd.weight=Vulkan0",
            "-t",
            "8",
            // ggml-vulkan's TQ2_0 batch matmul (ggml_vk_mul_mat_q_f16) is measured
            // ~9x slower than its per-row kernel for this ternary model: at the
            // default ubatch (512) prompt processing runs ~12 tok/s; at -ub 32 it
            // runs ~112-115 tok/s, then falls off a cliff again at -ub 64+. 32 is
            // an empirically-found sweet spot (likely a GEMM tile-size alignment
            // effect in the shader), not a general rule — see
            // engine/MBP2019_5600M_OPTIMIZATION.md P3 for the full sweep and don't
            // apply this blindly to other quant formats.
            "-b",
            "512",
            "-ub",
            "32",
            "--host",
            "127.0.0.1",
            "--port",
            &LLAMA_PORT.to_string(),
            "--no-webui",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    match child {
        Ok(c) => {
            *state.child.lock().unwrap() = Some(c);
            eprintln!("[engine] llama-server spawned on :{LLAMA_PORT}");
        }
        Err(e) => eprintln!("[engine] failed to spawn llama-server: {e}"),
    }
}

async fn start_handler(State(state): State<ArcEngine>) -> Json<serde_json::Value> {
    start_server(&state).await;
    tokio::spawn(warm_up_default_system());
    Json(serde_json::json!({"ok": true}))
}

/// Pre-processes the default system prompt into llama-server's KV cache as
/// soon as the model is loaded, before the user has typed anything. Prompt
/// processing on this model/GPU combo is measured at ~12 tok/s cold (vs.
/// ~19-31 tok/s generation) — see engine/MBP2019_5600M_OPTIMIZATION.md — so
/// without this, the very first message of every session pays that cost on
/// top of the user's own text. `cache_prompt` on the real first request then
/// only has to process the delta, the same way it does for follow-up turns.
/// Best-effort: a failure here just means the first message is as slow as it
/// would have been anyway, so errors are logged, not propagated.
async fn warm_up_default_system() {
    let client = reqwest::Client::new();
    let healthz = format!("http://127.0.0.1:{LLAMA_PORT}/healthz");
    for _ in 0..180 {
        if let Ok(r) = client.get(&healthz).send().await {
            if r.status().as_u16() != 503 {
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    let body = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [{"role": "system", "content": DEFAULT_SYSTEM}],
        "stream": false,
        "max_tokens": 1,
        "cache_prompt": true
    });
    let url = format!("http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions");
    match client.post(url).json(&body).send().await {
        Ok(r) if r.status().is_success() => eprintln!("[engine] warmed up default system prompt"),
        Ok(r) => eprintln!("[engine] warm-up request failed: {}", r.status()),
        Err(e) => eprintln!("[engine] warm-up request error: {e}"),
    }
}

async fn stop_handler(State(state): State<ArcEngine>) -> Json<serde_json::Value> {
    if let Some(mut c) = state.child.lock().unwrap().take() {
        let _ = c.kill();
    }
    Json(serde_json::json!({"ok": true}))
}

/// Returns 200 only once the model server is up AND the model is loaded.
/// (llama-server answers /healthz with 503 while loading and 404 once ready,
/// so anything other than 503 means ready.)
async fn ready_handler(State(_state): State<ArcEngine>) -> impl IntoResponse {
    let client = reqwest::Client::new();
    let r = client
        .get(format!("http://127.0.0.1:{LLAMA_PORT}/healthz"))
        .send()
        .await;
    match r {
        Ok(resp) if resp.status().as_u16() != 503 => StatusCode::OK,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

async fn chat_handler(
    State(state): State<ArcEngine>,
    Json(req): Json<ChatReq>,
) -> Sse<impl Stream<Item = Result<Event, std::convert::Infallible>>> {
    let _ = &state;
    let system = req
        .system
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_SYSTEM.to_string());
    let max_tokens = req.max_tokens.unwrap_or(400);
    let client = reqwest::Client::new();
    let mut messages = vec![serde_json::json!({"role": "system", "content": system})];
    for turn in &req.history {
        messages.push(serde_json::json!({"role": turn.role, "content": turn.content}));
    }
    messages.push(serde_json::json!({"role": "user", "content": req.message}));
    let body = serde_json::json!({
        "model": MODEL_NAME,
        "messages": messages,
        "stream": true,
        "max_tokens": max_tokens,
        "cache_prompt": true
    });
    let url = format!("http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions");
    let resp = client.post(url).json(&body).send().await;

    let s = async_stream::stream! {
        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                yield Ok::<Event, std::convert::Infallible>(
                    Event::default().data(format!("⚠️ {e}")),
                );
                return;
            }
        };
        let mut byte_stream = resp.bytes_stream();
        let mut buf = String::new();
        while let Some(chunk) = byte_stream.next().await {
            let chunk = match chunk {
                Ok(c) => c,
                Err(_) => break,
            };
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line: String = buf.drain(..=nl).collect();
                let line = line.trim();
                if !line.starts_with("data:") {
                    continue;
                }
                let data = line.trim_start_matches("data:").trim();
                if data == "[DONE]" {
                    return;
                }
                let v: serde_json::Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                    if !delta.is_empty() {
                        yield Ok::<Event, std::convert::Infallible>(
                            Event::default().data(delta.to_string()),
                        );
                    }
                }
            }
        }
    };
    Sse::new(s).keep_alive(KeepAlive::default())
}

type ArcEngine = std::sync::Arc<EngineState>;

#[tokio::main]
async fn main() {
    let state: ArcEngine = std::sync::Arc::new(EngineState {
        child: Mutex::new(None),
    });

    // Auto-start the model server.
    start_server(&state).await;
    tokio::spawn(warm_up_default_system());

    let app = Router::new()
        .route("/start", post(start_handler))
        .route("/stop", post(stop_handler))
        .route("/ready", get(ready_handler))
        .route("/chat", post(chat_handler))
        .with_state(state.clone());

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], ENGINE_PORT));
    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[engine] failed to bind {addr}: {e}");
            return;
        }
    };
    eprintln!("[engine] listening on http://127.0.0.1:{ENGINE_PORT}");

    let shutdown = state.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        if let Some(mut c) = shutdown.child.lock().unwrap().take() {
            let _ = c.kill();
        }
        std::process::exit(0);
    });

    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("[engine] server error: {e}");
    }
}
