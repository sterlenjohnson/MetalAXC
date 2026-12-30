# Container clients on macOS

These Compose files run Open WebUI as a client and send its OpenAI-compatible
requests to MetalAXC on the Mac. Docker Desktop and Podman 5 use different host
names inside a container:

- Docker Desktop: `host.docker.internal`
- Podman 5 with a Podman machine: `host.containers.internal`

This is Phase 0 only: the model runs on MetalAXC on macOS; no GPU is passed into
the container.

## Start the server

Start MetalAXC first. On macOS, Docker Desktop and Podman 5 (`gvproxy`) forward
`host.docker.internal` / `host.containers.internal` from a host-side proxy to
`127.0.0.1`, so keeping the default loopback bind with `--allow-host` is the
safest option:

```sh
# Docker Desktop (recommended: loopback-only listener)
python3 tools/serve.py MODEL.gguf \
  --allow-host host.docker.internal

# Podman 5 (recommended: loopback-only listener)
python3 tools/serve.py MODEL.gguf \
  --allow-host host.containers.internal
```

If your container runtime routes to a specific private interface on the Mac
instead of loopback, pass that concrete private IPv4 address via `--listen`
(never `0.0.0.0`, a public address, or a hostname); a non-loopback `--listen`
also requires `--allow-host`:

```sh
python3 tools/serve.py MODEL.gguf \
  --listen MAC_PRIVATE_IPV4 \
  --allow-host host.docker.internal
```

The server deliberately does not accept wildcard/all-interface binds. The
`--allow-host` value must match the host name used in the corresponding Compose
file; it changes request `Host` authorization only. Foreign browser `Origin`
values remain refused.

The runtime names are resolved inside the container, not by macOS. Check the
route before starting the model server:

```sh
docker run --rm alpine nslookup host.docker.internal
podman run --rm alpine nslookup host.containers.internal

# Each command should reach the Mac's HTTP listener (a 503 from /health is
# still a successful connection if the engine is not ready):
docker run --rm alpine wget -S -O /dev/null http://host.docker.internal:8090/health
podman run --rm alpine wget -S -O /dev/null http://host.containers.internal:8090/health
```

If a runtime name resolves to a runtime-only gateway rather than an address
assigned to the Mac, a concrete Mac bind cannot be assumed to work. Do not
substitute a wildcard bind; use a runtime-supported host-networking or proxy
arrangement and debug that route instead.

## Start the client

Set a stable, random secret; both files require it and publish Open WebUI only
on the Mac's loopback interface:

```sh
export WEBUI_SECRET_KEY="$(openssl rand -hex 32)"
cd compose

docker compose -f docker-desktop.yaml up -d
# Or, with Podman 5 and an external Compose provider (podman-compose or
# docker-compose):
podman compose -f podman5.yaml up -d
```

Open WebUI is then at `http://127.0.0.1:3000`. Set `DEFAULT_MODELS` to the
actual model ID if it differs from the example's `qwen4-35b-a3b` default.
MetalAXC accepts any API key, so the example's `local` key is only a placeholder.

**Security note:** Host and Origin checks are browser/DNS-rebinding protections,
not authentication. A non-loopback listener can be reachable by other devices.
Keep it on a trusted container network and use the macOS firewall or a
source-restricted proxy; do not expose it to an untrusted network.
