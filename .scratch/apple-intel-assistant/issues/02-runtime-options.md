Type: research
Status: resolved
Blocked by: (none)

## Resolution

**`llama-server` (llama.cpp server mode)** is the runtime: built-in SSE streaming, full 8 GB memory control (`-ngl 99 -c 2048 --fit`), and a ready tool-use path (`--jinja` + OpenAI `tools`/MCP). The app is a thin streaming HTTP client. **Rejected:** Ollama (official Intel-Mac build is CPU-only; macOS Vulkan broken on AMD per issues #13127/#13591) and llama-cpp-python (Vulkan must be source-built on macOS; heavy Python runtime in a native app). Full detail + sources: [research/runtime-options.md](../research/runtime-options.md).

## Question

How should the app drive llama.cpp inference programmatically on macOS Intel + Vulkan, for an Apple-Intelligence-like assistant (streaming chat now, tool use later)? Compare the realistic options — llama.cpp **server mode** (REST/streaming), **llama-cpp-python** bindings, **Ollama**, and raw **llama.cpp** bindings — on: integration from a Swift/Rust/app shell, streaming support, Vulkan/MoltenVK compatibility on the 5600M, memory control, and upgrade path to tool calling. Cite primary sources (llama.cpp server docs, llama-cpp-python, Ollama). Output a comparison the later runtime-choice ticket can decide on.
