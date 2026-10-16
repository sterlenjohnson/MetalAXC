#!/usr/bin/env bash
# Installs t2fan-gpu in place of t2fanrd. Run with sudo. Undo: sudo ./install.sh --uninstall
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
  systemctl disable --now t2fan-gpu.service || true
  rm -f /etc/systemd/system/t2fan-gpu.service /usr/local/bin/t2fan-gpu
  systemctl daemon-reload
  systemctl enable --now t2fanrd.service
  echo "t2fan-gpu removed, t2fanrd re-enabled (/etc/t2fan-gpu.conf left in place)"
  exit 0
fi

install -m 0755 "$HERE/t2fan-gpu.sh" /usr/local/bin/t2fan-gpu
install -m 0644 "$HERE/t2fan-gpu.service" /etc/systemd/system/t2fan-gpu.service
[ -e /etc/t2fan-gpu.conf ] || cat > /etc/t2fan-gpu.conf <<'EOF'
# t2fan-gpu: fans follow max(CPU package, GPU edge, GPU junction - JUNCTION_OFFSET)
LOW_C=55          # at or below: fans at their minimum RPM
HIGH_C=85         # at or above: fans at their maximum RPM (linear in between)
JUNCTION_OFFSET=10
MIN_FRAC=0        # floor as a percent of the min..max range (e.g. 30 keeps a baseline airflow)
INTERVAL=2
DOWN_STEP=3       # max fan slowdown per interval, percent of range (speed-ups are immediate)
MODE=auto         # auto | full   (full = both fans at max, for benchmarks)
EOF
systemctl daemon-reload
systemctl disable --now t2fanrd.service
systemctl enable --now t2fan-gpu.service
sleep 3
systemctl --no-pager --lines=5 status t2fan-gpu.service
