#!/usr/bin/env bash
# Translate fcs-raw/src/geometry.rs to Lean (Charon, Aeneas), check GeometryProofs.lean
# against it, then check a deliberately broken copy is rejected. The pinned tools come
# from the repo's tools/verification/setup.sh.
# shortcut: shares that setup script; copy it in if fcs-raw is split into its own repo.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
cache="${FCS_LEAN_CACHE:-$HOME/.cache/fcs-lean-pilot}"
backend="$cache/aeneas/backends/lean"
export PATH="$cache/lean-4.36.0-linux/bin:$HOME/.cargo/bin:$PATH"
export RUSTUP_HOME="$cache/rustup"
export RUSTUP_TOOLCHAIN=nightly-2026-09-17
export RUST_LOG=warn CHARON_LOG=warn

# Translate the crate in $1 into $2 and compile the model.
translate() {
    mkdir -p "$2"
    (cd "$1" && "$cache/aeneas/charon" cargo --preset=aeneas --sysroot default \
        --dest-file "$2/fcs_raw_geometry.llbc" -- --lib --target-dir "$cache/fcs-raw-target")
    "$cache/aeneas/aeneas" -backend lean -dest "$2" \
        -abort-on-error -warnings-as-errors -no-progress-bar "$2/fcs_raw_geometry.llbc"
    LEAN_PATH="$2" lake -d "$backend" env lean -DwarningAsError=true \
        --root="$2" -o "$2/FcsRawGeometry.olean" "$2/FcsRawGeometry.lean"
}

build="$cache/fcs-raw"
translate "$here" "$build"
LEAN_PATH="$build" lake -d "$backend" env lean -DwarningAsError=true "$here/GeometryProofs.lean"
echo 'Lean proved fcs-raw geometry'

# A crop check that lets the crop run one pixel past the area must fail the proofs.
mutant="$cache/fcs-raw-mutation"
mkdir -p "$mutant/src" "$mutant/verification"
cp "$here/Cargo.toml" "$here/Cargo.lock" "$here/lib.rs" "$mutant/verification/"
sed 's/w <= width - x/w <= width - x + 1/' "$here/../src/geometry.rs" > "$mutant/src/geometry.rs"
if cmp -s "$here/../src/geometry.rs" "$mutant/src/geometry.rs"; then
    echo 'Mutation did not change the source' >&2
    exit 1
fi
translate "$mutant/verification" "$mutant/build"
if LEAN_PATH="$mutant/build" lake -d "$backend" env lean -DwarningAsError=true \
    "$here/GeometryProofs.lean" > "$mutant/proof.log" 2>&1; then
    echo 'Lean accepted the deliberately broken crop' >&2
    exit 1
fi
if ! grep -Eq 'scalar_tac failed to prove|unsolved goals' "$mutant/proof.log"; then
    cat "$mutant/proof.log" >&2
    exit 1
fi
echo 'Lean rejected the deliberately broken crop'
