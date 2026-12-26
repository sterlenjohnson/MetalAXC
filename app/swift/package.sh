#!/usr/bin/env bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SWIFT_DIR="$ROOT/swift"
RUST_DIR="$ROOT/rust-core"
OUT="$ROOT/dist/Apple Intel Assistant.app"
SWIFT_BIN="$ROOT/swift/.build/release/Assistant"
RUST_BIN="$ROOT/rust-core/target/release/assistant-core"

echo "== building swift =="
( cd "$SWIFT_DIR" && swift build -c release )
echo "== building rust engine =="
( cd "$RUST_DIR" && cargo build --release )

rm -rf "$OUT"
mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources"
cp "$SWIFT_BIN" "$OUT/Contents/MacOS/Assistant"
cp "$RUST_BIN" "$OUT/Contents/MacOS/assistant-core"
cp "$SWIFT_DIR/Info.plist" "$OUT/Contents/Info.plist"
cp "$SWIFT_DIR/Resources/AppIcon.icns" "$OUT/Contents/Resources/AppIcon.icns"

DEFAULT_IDENTITY="Apple Intel Assistant Dev Signing"
if [ -n "${CODESIGN_IDENTITY:-}" ]; then
  IDENTITY="$CODESIGN_IDENTITY"
elif security find-identity -v -p codesigning 2>/dev/null | grep -q "$DEFAULT_IDENTITY"; then
  IDENTITY="$DEFAULT_IDENTITY"
else
  IDENTITY="-"
fi

if [ "$IDENTITY" = "-" ]; then
  echo "== ad-hoc signing (Accessibility grant will need re-approval after each rebuild) =="
  echo "   run ./scripts/create-dev-cert.sh once to fix this permanently"
else
  echo "== signing with stable identity: $IDENTITY =="
fi
codesign --force --deep --sign "$IDENTITY" "$OUT" 2>&1 | tail -2 || true

echo "Built: $OUT"
