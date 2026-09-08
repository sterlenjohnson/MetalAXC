Type: grilling
Status: resolved
Blocked by: 02
Claimed by: opencode (2026-08-26)

## Resolution

**llama-server (llama.cpp server mode) confirmed** as the runtime (per user, 2026-08-26). It is the only option that pairs the proven Vulkan/MoltenVK 5600M path with OpenAI-compatible SSE streaming, full 8 GB VRAM control (`-ngl 99 -c 2048 --fit`), and a built-in tool-use path (`--jinja` + `tools`/MCP) for later growth. Beats: Ollama (CPU-only on Intel Mac — macOS Vulkan broken on AMD), LM Studio (bloated GUI, no headless service model), llama-cpp-python (source-built Vulkan on macOS, heavy Python runtime), MLC LLM (no AMD macOS Vulkan support). The app is a thin SSE client to this server; the server runs as a managed sidecar/background process.

## Question

Pick the inference runtime for the assistant, given the comparison in `02-runtime-options`. The decision must respect: the proven Vulkan/MoltenVK 5600M path, streaming chat, tight memory control under 8 GB VRAM + 16 GB RAM, and a future tool-use upgrade. Confirm the choice and the reasons it beats the alternatives for *this* hardware.
