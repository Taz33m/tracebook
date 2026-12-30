#!/usr/bin/env bash
# Build pinned upstream trees outside the checkout. Both sides use the same adapter.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?pass a fresh output directory}
mkdir "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$here/../rust_protocol" "$work/rust_protocol"
export CARGO_TARGET_DIR="$work/target" CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0
while read -r family repo before after; do
  for rev in "$before" "$after"; do
    dir="$work/$rev"
    mkdir "$dir"
    cd "$dir"
    git init -q upstream
    git -C upstream fetch -q --depth 1 "https://github.com/$repo.git" "$rev"
    git -C upstream checkout -q --detach FETCH_HEAD
    test "$(git -C upstream rev-parse HEAD)" = "$rev"
    if [[ "$family" == go ]]; then
      cp "$here"/../intrepid_orderbook/{*.go,go.mod,go.sum} .
      go mod edit -replace=github.com/intrepidkarthi/orderbook=./upstream
      go build -mod=readonly -ldflags="-X main.engineVersion=$rev" -o "$out/$rev" .
    else
      mkdir src
      cp "$here"/../orderbook_rs/src/{lib,server,adapter}.rs "$here/main.rs" src/
      flags=(--locked)
      if [[ "$family" == legacy ]]; then
        price=0.8.0
        flags=(--locked --features legacy-api)
      else
        price=0.9.1
      fi
      sed "s/PRICELEVEL/$price/" "$here/Cargo.toml.in" > Cargo.toml
      cp "$here/$family.lock" Cargo.lock
      ENGINE_REVISION="$rev" cargo +1.100.0 build "${flags[@]}"
      cp "$CARGO_TARGET_DIR/debug/regression-pair" "$out/$rev"
    fi
  done
done < "$here/revisions.txt"
