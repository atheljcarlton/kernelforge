#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
echo '=== Host prerequisites ==='
command -v docker
command -v python3
command -v git
docker info >/dev/null
if ! command -v unzip >/dev/null;then echo 'unzip missing; install with sudo apt-get install unzip';exit 1;fi
echo '=== CPU checks ==='
python3 -m unittest discover -s tests -v
if command -v node >/dev/null;then node --check web/app.js;fi
echo '=== CUDA developer image / compile ==='
docker compose build
echo '=== nvcc availability ==='
docker compose run --rm kernelforge nvcc --version
echo '=== GPU search smoke test ==='
docker compose run --rm kernelforge python3 -m optimizer.cli --size 256 --budget 4 --iterations 10 --confirmations 2
echo '=== Result artifacts ==='
find results/optimization -maxdepth 1 -name '*.json' -type f -printf '%f\n'
echo '=== Startup ==='
echo 'Run: docker compose up -d'
echo 'Then open: http://localhost:8765'
