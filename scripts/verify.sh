#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
echo '== Python unit and API tests =='
python3 -m unittest discover -s tests -v
echo '== JavaScript syntax =='
node --check web/app.js
echo '== Rust test suite =='
cargo test --manifest-path analysis/Cargo.toml
echo '== CLI argument parsing == '
python3 -m optimizer.cli --help >/dev/null
echo '== CUDA development container compiler =='
docker run --rm nvidia/cuda:12.8.0-devel-ubuntu24.04 nvcc --version
echo '== Docker build and runtime correctness =='
docker compose build
docker compose run --rm kernelforge python3 -m backend.cli --preset quick --iterations 10
echo '== Autonomous GPU search: actual kernels and numerical validation =='
docker compose run --rm kernelforge python3 -m optimizer.cli --size 256 --budget 4 --iterations 10 --confirmations 2
echo '== Results stored locally =='
ls -lh results/*.json
printf '\nPASS: CPU tests, Rust tests, JS syntax, nvcc, container build, CUDA GEMM, and autonomous GPU search.\n'
