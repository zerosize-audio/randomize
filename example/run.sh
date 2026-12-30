#!/usr/bin/env bash
# Takes a copy of the example synth through every step, small: a check of the whole path in some minutes.
# usage: run.sh EMPTY_DIR PYTHON [SEARCH_SECONDS]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
dir="$1"; python="$2"; seconds="${3:-60}"
mkdir -p "$dir"
if [[ -n "$(ls -A "$dir")" ]]; then echo "$dir isn't empty" >&2; exit 1; fi
(cd "$repo/example" && cp -R Cargo.toml src examples tests igfx assets "$dir")
cd "$dir"
sed -i.bak "s#path = \"..\"#path = \"$repo\"#" Cargo.toml && rm Cargo.toml.bak
printf '\n[sizes]\nslots = 16\nspares = 8\nracks = 4\n' >> igfx/profile.toml
cargo build --release --example igfx_harness
harness=target/release/examples/igfx_harness
"$harness" --write-manifest igfx/param_manifest.json
"$harness" --write-presets igfx/presets.json
export PYTHONPATH="$repo/training" PYTHONDONTWRITEBYTECODE=1
step() { echo; echo "== $*"; "$python" -m randomizer "$@"; }
step check
step search --seconds "$seconds" --batch 600
step breed kick --seconds 30 --batch 600
step breed bass --seconds 20 --batch 600
step breed sequence --seconds 15 --batch 600
step bank
step train first --steps 2500
step refine first second --steps 1500
step evaluate first second --each 48
step install second | tee install.txt
sed '/^\/\/GENERATED/q' src/igfx_map.rs > igfx_map.new
sed '1,/^\/\/ For igfx_map.rs/d' install.txt >> igfx_map.new
mv igfx_map.new src/igfx_map.rs
cargo test --release
echo; echo "The whole path works."
