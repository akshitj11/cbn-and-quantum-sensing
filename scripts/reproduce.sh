#!/usr/bin/env bash
# Rebuild every magnetometer number and figure from a clean checkout.
#
#   scripts/reproduce.sh          tests, the four magnetometer sweeps, the figures
#   scripts/reproduce.sh --all    the same, plus the n-body sweep and federated run
#
# CSVs land in results/ and figures in docs/figures/. Every run is seeded, so a
# rerun gives the same numbers apart from the timing columns.
set -euo pipefail

cd "$(dirname "$0")/.."

all=false
case "${1:-}" in
  --all) all=true ;;
  "") ;;
  *)
    echo "usage: $0 [--all]" >&2
    exit 2
    ;;
esac

run() {
  printf '\n==> %s\n' "$*"
  "$@"
}

run cargo test --all
for bin in train_magnetometer train_mag_misspec train_mag_efficiency train_mag_shots; do
  run cargo run --release -q -p clifford-nn --bin "$bin"
done
run cargo run --release -q -p clifford-nn --bin plot_mag_results

if "$all"; then
  run cargo run --release -q -p clifford-nn --bin train_nbody
  run cargo run --release -q -p clifford-net --bin federated_nbody
fi
