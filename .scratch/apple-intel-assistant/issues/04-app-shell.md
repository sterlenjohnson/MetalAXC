Type: grilling
Status: resolved
Blocked by: (none)
Claimed by: opencode (2026-08-26)

## Resolution

**Tauri (Rust + system WebView) chosen** as the lightweight app shell (per user, "lightweight option", 2026-08-26). Small bundle and low RAM footprint (system WKWebView, no bundled Chromium) leaves the 8 GB VRAM for the model; the Rust backend spawns/manages the `llama-server` sidecar and relays SSE to the UI. Rejected: Electron (heavy Chromium — incompatible with the 16 GB budget alongside the model); SwiftUI kept as the most-native alternative but heavier to distribute/less portable; minimal raw webview considered but Tauri gives bundling/signing/updater for free.

## Question

What is the app shell / UI for the assistant on an Intel Mac? Options to weigh: native **SwiftUI menubar + window** app, **Tauri** (Rust + system webview), **Electron**, or a minimal native webview. Decide on the shell that best matches an "Apple Intelligence"-like feel while staying buildable and light enough to coexist with the 8 GB VRAM budget the model needs. Consider distribution, signing, and how it will host the chosen runtime.
