# SearXNG — native first, container optional

This project is **native-first**: `EngineClient.searchAndChat` in Swift does **no Docker dependency** for search.

- **Weather** (`weather Berlin`) → native **Open-Meteo** geocoding + forecast in Swift (`geocoding-api.open-meteo.com` → `api.open-meteo.com`), injected into the LLM context, then streamed via the on-device `llama.cpp` model.
- **General web** → tries `http://127.0.0.1:9090` (local SearXNG if you run one), then falls back to **DuckDuckGo HTML** parsing (`html.duckduckgo.com`), all in Swift (`URLSession`, no container).

So the chat's 🔍 **Search** button and any `weather` query work out of the box, even with no container running.

## Optional self-hosted SearXNG (for private search)

If you want private, on-device search instead of public DuckDuckGo, run a local SearXNG. Pick one:

### Docker (OrbStack / Docker Desktop)

```bash
cd app/searxng
docker compose up -d
curl -s "http://localhost:9090/search?q=hello&format=json" | head
```

### Podman on macOS (quadlet via launchd)

Podman on macOS runs inside a VM (`podman machine`). Quadlet (`~/.config/containers/systemd/*.container`) is Linux-only (systemd). On macOS we provide a `launchd` plist instead:

```bash
# init machine if needed
podman machine init --cpus 2 --memory 2048
podman machine start

# install launchd job (runs SearXNG at login)
mkdir -p ~/Library/LaunchAgents
cp app/searxng/launchd/com.apple-intel.searxng.plist ~/Library/LaunchAgents/
launchctl load -w ~/Library/LaunchAgents/com.apple-intel.searxng.plist
# logs: /tmp/searxng.log
```

### Podman on Fedora / RHEL / Linux (real quadlet)

```bash
mkdir -p ~/.config/containers/systemd
cp app/searxng/podman/quadlet/*.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start apple-intel-searxng
podman ps
```

In all cases the app will auto-discover the local instance on `:9090` and prefer it over the native fallback.

## Test

In the app: click **🔍 Search** or send `weather in Berlin`. You should see live data (e.g. `22.3°C, wind 10 km/h`) cited, then an Apple-Intelligence-styled answer. Without a local SearXNG, the same queries still work via the native fallback.
