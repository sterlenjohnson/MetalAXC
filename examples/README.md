# Settings for agents

Start the server for two agents with 65,536 tokens each:

    python3 tools/serve.py MODEL.gguf --slots 2 --ctx 65536

or for one with 131,072: leave both options out and set 131072 below.

- **Pi**: `pi/models.json` goes into `~/.pi/agent/models.json` (merge it with what is there), or into a folder of
  its own used with `pi --agent-dir`. Then `pi --provider metalaxc --model qwen4-35b-a3b`.
- **OpenCode**: `opencode/opencode.json` goes into the project folder. Its background summary is off: it would push
  the conversation out of VRAM.
- **Claude Code** and other Anthropic clients: base URL `http://127.0.0.1:8090`, any key.
- **Ollama clients**: host `http://127.0.0.1:8090`.
