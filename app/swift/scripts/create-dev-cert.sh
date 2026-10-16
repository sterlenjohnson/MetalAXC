#!/usr/bin/env bash
# Creates a stable, local, self-signed code-signing certificate so that
# rebuilding the app doesn't invalidate the Accessibility grant every time.
#
# Why this matters: `codesign --sign -` (ad-hoc signing, what package.sh used
# before) computes the code signature purely from the binary's own hash. Every
# `swift build` produces a slightly different binary, so the ad-hoc "identity"
# changes on every rebuild — and macOS ties the TCC (Accessibility/etc.) grant
# to that identity, so it silently revokes it after each build.
#
# A real (even if self-signed) certificate gives the app a *stable* signing
# identity independent of the binary's contents, so a grant made once keeps
# working across rebuilds. This is the standard fix indie/dev-tool authors
# use for exactly this problem.
#
# This script only touches your OWN login keychain (not System/admin trust
# stores) and only adds trust for the code-signing usage of one certificate
# you generate here. Run it yourself — it prompts for your login keychain
# password via the standard macOS "security"/Keychain Access UI, which this
# assistant does not have access to.
set -euo pipefail

CERT_NAME="Apple Intel Assistant Dev Signing"
KEYCHAIN="${HOME}/Library/Keychains/login.keychain-db"

if security find-identity -v -p codesigning "$KEYCHAIN" 2>/dev/null | grep -q "$CERT_NAME"; then
  echo "Certificate '$CERT_NAME' already exists in $KEYCHAIN — nothing to do."
  echo "Build with: CODESIGN_IDENTITY=\"$CERT_NAME\" ./package.sh"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/codesign.conf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = ${CERT_NAME}
[ext]
basicConstraints=critical,CA:false
keyUsage=critical,digitalSignature
extendedKeyUsage=critical,codeSigning
EOF

echo "== generating self-signed code-signing certificate =="
openssl req -x509 -newkey rsa:2048 -keyout "$TMP/key.pem" -out "$TMP/cert.pem" \
  -days 3650 -nodes -config "$TMP/codesign.conf" -extensions ext

openssl pkcs12 -export -out "$TMP/cert.p12" -legacy \
  -inkey "$TMP/key.pem" -in "$TMP/cert.pem" -passout pass:temporary

echo "== importing into your login keychain (may prompt for your login password) =="
security import "$TMP/cert.p12" -k "$KEYCHAIN" -P temporary -T /usr/bin/codesign -A

echo "== trusting it for code signing only (may prompt for confirmation) =="
security add-trusted-cert -p codeSign -k "$KEYCHAIN" "$TMP/cert.pem"

echo
echo "Created and trusted: $CERT_NAME"
echo "Rebuild with:"
echo "  CODESIGN_IDENTITY=\"$CERT_NAME\" ./package.sh"
echo "Then grant Accessibility once in System Settings — it will now survive rebuilds."
