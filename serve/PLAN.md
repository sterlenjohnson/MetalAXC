# serve/: the 5600M as a LAN OpenAI-compatible endpoint

Adapts the openwrt-nvidia idea (a GPU box answering LLM requests over the network) to
this machine: Fedora (T2 kernel) on the 2019 16" MBP, Radeon Pro 5600M, 8 GB VRAM.
Unlike that project the router does not host the GPU; it only does addressing and
WAN isolation. Inference stays on the laptop's Vulkan **backend** (`Vulkan0`).

## Architecture
clients (WiFi/LAN) -> firewalld (LAN subnet only) -> llama-server `--host <LAN ip>` (Bearer key)
-> Vulkan0. llama-server already speaks `/v1/chat/completions`, so no proxy is added.
Optional: Avahi advert (`_http._tcp`, path `/v1`), OpenWrt DHCP reservation.

## Decisions
- **Launcher is bash, same style as engine/**; `serve-llama.sh` is sourceable and has `DRY_RUN=1`.
- **VRAM envelope kept**: `--device Vulkan0 -ngl 99 -sm none -mg 0 -fa off --no-mmap -np 1`,
  ctx capped at 8192 (override flag required). One slot: concurrent clients queue rather
  than growing KV. Flags mirror the controlled runs in engine/RESULTS.md.
- **System unit, not user unit**: it must start at boot before login, bind a specific
  network interface, and read a root-only key. `DynamicUser` + `LoadCredential` means the
  service never runs as root yet the key file stays root:0600. Needs `render`/`video`
  groups and a `/dev/dri` allowlist. Cost: `ProtectHome=read-only` means model and
  binary must be readable under /home (they are, via world-x on the path or move to /opt).
- **Key**: mandatory, >= 32 chars, in a 0600/0400 env file (parsed, never `source`d),
  passed to llama-server via `--api-key-file` so it is absent from `ps`.
- **Bind**: explicit LAN IP or interface name only; no default; `0.0.0.0` refused unless
  `LLAMA_ALLOW_WILDCARD=1`. IPv4 only.
- **Discovery** is convenience only; it authenticates nothing.

## Threat model
In scope: other hosts on the same WiFi/LAN (guests, compromised IoT), key leakage via
process list or file permissions, accidental WAN exposure, resource abuse of the GPU.
Mitigations: key + subnet-scoped firewalld rule + bind address + no WAN forward + systemd
sandbox + single slot + MemoryMax.
Out of scope / residual: traffic is plaintext HTTP, so anyone on the WiFi segment can
sniff the key and prompts (WPA2/3 only protects against outsiders; put a TLS reverse proxy
or WireGuard in front for hostile LANs; not implemented). No rate limiting or per-client
keys. A key holder can monopolize the GPU. llama-server `/props` and `/health` are
unauthenticated by upstream design. Thermals: sustained serving throttles the laptop.
Laptop sleep drops the service; lid/sleep settings are not handled here.

## Files
serve-llama.sh, llama-serve.service, llama-serve.env.example, firewalld-llama-serve.sh.txt,
llama-serve.avahi.service, OPENWRT.md (untested), test_serve.sh.

## Install (manual, root; none of it done by this change)
install -d /opt/llama-serve; install serve-llama.sh there; install -m600 -o root env example
to /etc/llama-serve/serve.env and fill it; apply firewall snippet; copy unit; `systemctl
enable --now llama-serve`. Client: `curl -H "Authorization: Bearer $KEY" http://IP:8080/v1/models`.
