# Apple-Intel Assistant

A local, on-device "Apple Intelligence"-style conversational assistant for Intel Macs
(2019 16" / Radeon Pro 5600M, 16 GB RAM). Built as a **native Swift/AppKit** menubar
app driving `llama-server` (llama.cpp server mode) over the proven Vulkan/MoltenVK GPU
path — no WebView, no Electron, no bundled browser runtime.

This project is the product app. The inference foundation (benchmark harness, 5600M
tuning) lives in the sibling repo `Intel-Mac-llama`. Key decisions (from the wayfinder
map at `Intel-Mac-llama/.scratch/apple-intel-assistant/map.md`):

- Model: **Ternary-Bonsai-8B-Q2_0** (Prism ML, 1.58-bit / 2.18 GiB) — the lightweight ternary variant of Bonsai 8B; fits the 5600M VRAM with huge headroom (preferred model).
- Runtime: **llama-server** (llama.cpp server mode), run as a managed sidecar.
- App shell: **native Swift + AppKit** — chosen over Tauri for a lighter footprint and
  direct access to macOS APIs (global hotkeys, Services, login items) with no WebView
  layer in between. The earlier Tauri (Rust + WebView) prototype has been removed.
- Context: **VRAM-envelope invariant** — full GPU offload (`-ngl 99`), bounded
  `-c 8192`, Q8_0 KV; never spill to system RAM.
- Local docs: not yet ported to the Swift app (was a Tauri-only RAG feature); see
  "Known gaps" below.

## Layout

```
swift/                  native AppKit app (the product)
  Sources/Assistant/
    main.swift              entry point
    AppDelegate.swift        status bar, engine lifecycle, Services, login item
    HotkeyManager.swift       Carbon global hotkeys (no Accessibility required)
    PaletteController.swift  floating "Quick Ask" panel
    ChatController.swift     full chat window with history
    EngineClient.swift       talks to rust-core over localhost HTTP/SSE; native web search
    Glow.swift, ScreenGlow.swift   visual chrome
  Info.plist              bundle metadata + NSServices (Summarize/Rewrite/Complete/Ask)
  package.sh              builds Swift + rust-core, assembles dist/*.app, code-signs
  scripts/create-dev-cert.sh  one-time: stable local codesign identity (run yourself)

rust-core/               thin Rust engine (axum): spawns llama-server, proxies
                         /v1/chat/completions as SSE on http://127.0.0.1:7878
models/                  GGUF weights (gitignored; fetch-models.sh downloads them)
scripts/fetch-models.sh  downloads the chat + embedding models
searxng/                 optional self-hosted search (native DuckDuckGo/Open-Meteo
                         fallback works with no container at all — see searxng/README.md)
prototype/               throwaway HTML/JS UI explorations, not part of the build
```

## Setup

```sh
./scripts/fetch-models.sh          # downloads Ternary-Bonsai-8B-Q2_0 + nomic-embed-text v1.5
cd swift
./scripts/create-dev-cert.sh       # one-time, run yourself: stable codesign identity
                                    # so Accessibility grants survive rebuilds
./package.sh                       # builds Swift + rust-core, produces dist/*.app
open "../dist/Apple Intel Assistant.app"
```

`rust-core` (`assistant-core`) is launched by the Swift app on startup; it spawns
`llama-server` on `:8080` (GPU/Vulkan, chat model) and proxies chat as SSE on
`:7878`. Point it at a different engine binary with `LLAMA_SERVER_BIN`, or hardcode
elsewhere in `rust-core/src/main.rs` for now.

The app is a **menubar (tray) app**: `LSUIElement` hides the dock icon. Quick Ask is
bound to `⌥Space` / `⌘⇧Space` (alias) via Carbon's `RegisterEventHotKey`, which does
**not** require Accessibility permission — see `HotkeyManager.swift`. `⌥⇧C` opens
Quick Ask pre-filled with the clipboard. macOS Services (Summarize/Rewrite/Complete/Ask)
are wired up via `NSServices` in `Info.plist` and `AppDelegate.processText`. "Start at
Login" (menu bar) uses `SMAppService` so the model can be warm before first use.

## Known gaps (carried over from the removed Tauri app)

- **Local-docs RAG** (`nomic-embed-text-v1.5` + `sqlite-vec`, 512-token chunks, k=4–5)
  was implemented in the Tauri app's `rag.rs`/`commands.rs` and has not been ported to
  the Swift/rust-core stack. `scripts/fetch-models.sh` still fetches the embedding
  model in anticipation of this.
- No settings UI yet for model path / context size / port — currently hardcoded in
  `rust-core/src/main.rs`.

## Acceptance (MVP)

1. Builds and launches on the 2019 16" / 5600M / 16 GB target.
2. Engine starts `llama-server` with the Vulkan/MoltenVK env; model loads fully into
   VRAM (no spill) within <=6.5 GiB.
3. A user message returns a streamed response, with real multi-turn memory.
4. Long chats stay within the context budget; VRAM never exceeds the envelope.
5. Everything local/on-device.
