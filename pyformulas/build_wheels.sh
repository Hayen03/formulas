#!/usr/bin/env bash
# Build pyformulas wheels for macOS, Linux and Windows from a single machine.
#
# Usage:  ./build_wheels.sh [mac] [linux] [windows]   (default: all three)
#
# Requirements:
#   - maturin            pip install maturin
#   - Linux targets      pip install ziglang        (cross-linking via zig)
#   - Windows targets    cargo install cargo-xwin   (MSVC SDK via xwin)
#   - macOS targets      must run on macOS
#
# Env overrides:
#   PYTHONS   Python versions to build for (default: "3.9 3.10 3.11 3.12 3.13 3.14")
#   OUT       output directory              (default: pyformulas/dist)
#   MATURIN   maturin executable            (default: ../.env/bin/maturin or maturin)

set -uo pipefail
cd "$(dirname "$0")"

PYTHONS=${PYTHONS:-"3.9 3.10 3.11 3.12 3.13 3.14"}
OUT=${OUT:-dist}
if [[ -z "${MATURIN:-}" ]]; then
    if [[ -x ../.env/bin/maturin ]]; then MATURIN=../.env/bin/maturin; else MATURIN=maturin; fi
fi
command -v "$MATURIN" >/dev/null || { echo "maturin not found (pip install maturin)"; exit 1; }
# Put maturin's venv first on PATH so `python3 -m ziglang` resolves in the same env.
export PATH="$(cd "$(dirname "$(command -v "$MATURIN")")" && pwd):$PATH"

PLATFORMS=("$@")
[[ ${#PLATFORMS[@]} -eq 0 ]] && PLATFORMS=(mac linux windows)

INTERPRETERS=()
for v in $PYTHONS; do INTERPRETERS+=("python$v"); done

built=()
failed=()

build() { # build <label> <rust-target> [extra maturin args...]
    local label=$1 target=$2; shift 2
    echo "==> $label ($target)"
    rustup target add "$target" >/dev/null 2>&1
    if "$MATURIN" build --release --strip --target "$target" --out "$OUT" \
        -i "${INTERPRETERS[@]}" "$@"; then
        built+=("$label")
    else
        failed+=("$label")
    fi
}

for platform in "${PLATFORMS[@]}"; do
    case $platform in
    mac)
        if [[ $(uname) != Darwin ]]; then
            echo "skipping mac: needs to run on macOS"; failed+=("mac (not on macOS)"); continue
        fi
        rustup target add x86_64-apple-darwin aarch64-apple-darwin >/dev/null 2>&1
        build "macos-universal2" universal2-apple-darwin
        ;;
    linux)
        if ! command -v zig >/dev/null && ! python3 -m ziglang version >/dev/null 2>&1; then
            echo "skipping linux: zig not found (pip install ziglang)"; failed+=("linux (no zig)"); continue
        fi
        for arch in x86_64 aarch64; do
            build "linux-$arch-manylinux" "$arch-unknown-linux-gnu" --zig --compatibility manylinux2014
            build "linux-$arch-musllinux" "$arch-unknown-linux-musl" --zig
        done
        ;;
    windows)
        if [[ $(uname) != MINGW* && $(uname) != MSYS* ]] && ! command -v cargo-xwin >/dev/null; then
            echo "skipping windows: cargo-xwin not found (cargo install cargo-xwin)"; failed+=("windows (no cargo-xwin)"); continue
        fi
        build "windows-x86_64" x86_64-pc-windows-msvc
        build "windows-arm64" aarch64-pc-windows-msvc
        ;;
    *)
        echo "unknown platform '$platform' (expected mac, linux or windows)"; exit 1
        ;;
    esac
done

"$MATURIN" sdist --out "$OUT" >/dev/null && built+=("sdist")

echo
echo "Built:  ${built[*]:-none}"
[[ ${#failed[@]} -gt 0 ]] && echo "Failed: ${failed[*]}"
echo "Wheels in $(cd "$OUT" && pwd):"
ls -1 "$OUT"/*.whl 2>/dev/null
[[ ${#failed[@]} -eq 0 ]]
