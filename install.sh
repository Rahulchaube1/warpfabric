#!/usr/bin/env sh
# Universal WarpFabric CLI installer for Linux x86-64 and macOS Apple Silicon.
# Verifies SHA-256 against the official GitHub Release before installing.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/warpfabric/main/install.sh | sh
#   WARPFABRIC_VERSION=0.1.0 WARPFABRIC_INSTALL_DIR=$HOME/.local/bin sh install.sh
set -eu

REPO="Rahulchaube1/warpfabric"
VERSION="${WARPFABRIC_VERSION:-0.1.0}"
INSTALL_DIR="${WARPFABRIC_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
  Linux:x86_64|Linux:amd64)
    ASSET="warpfabric-cli-linux-x86_64.tar.gz"
    SUM_FILE="SHA256SUMS.txt"
    ;;
  Darwin:arm64|Darwin:aarch64)
    ASSET="warpfabric-cli-macos-arm64.tar.gz"
    SUM_FILE="SHA256SUMS-desktop.txt"
    ;;
  *)
    echo "Unsupported prebuilt target: ${OS} ${ARCH}." >&2
    echo "Install from source with: cargo install warpfabric-cli" >&2
    exit 1
    ;;
esac

BASE_URL="https://github.com/${REPO}/releases/download/v${VERSION}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading WarpFabric v${VERSION} (${ASSET})..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/${SUM_FILE}" -o "${TMP_DIR}/${SUM_FILE}"

EXPECTED_SHA="$(awk -v f="${ASSET}" '$2 == f { print $1 }' "${TMP_DIR}/${SUM_FILE}")"
if [ -z "${EXPECTED_SHA}" ]; then
  echo "Error: checksum entry for ${ASSET} not found in ${SUM_FILE}." >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{ print $1 }')"
else
  echo "Error: sha256sum or shasum is required to verify download integrity." >&2
  exit 1
fi

if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
  echo "Error: SHA-256 mismatch for ${ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual:   ${ACTUAL_SHA}" >&2
  exit 1
fi

mkdir -p "${INSTALL_DIR}"
tar -xzf "${TMP_DIR}/${ASSET}" -C "${TMP_DIR}"
install -m 0755 "${TMP_DIR}/warpfabric" "${INSTALL_DIR}/warpfabric"

echo "Verified and installed warpfabric v${VERSION} to ${INSTALL_DIR}/warpfabric"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
"${INSTALL_DIR}/warpfabric" --version
