# KernelForge — CUDA Kernel Search & Verification Lab

A reproducible, local-first GPU benchmarking, numerical verification, and configuration-search workbench: statically compiled CUDA SGEMM kernel families, pedantic cuBLAS + independent CPU FP64 validation, randomized interleaved CUDA-event benchmarking with 95% bootstrap confidence intervals, an offline Rust analyzer, and a localhost research dashboard.

> **Experimental evidence:** See [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) for verified measurements, sanitizer logs, factorial ablations, negative results, and reproduction commands on an NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`, CUDA 12.8). Raw JSON records under `results/` are excluded from Git by default.

## Architecture

```text
Browser UI (web/index.html, style.css, app.js) — 127.0.0.1:8765 only
   ⇅ HTTP JSON (/api/health, /api/results, /api/optimizations, /api/evaluations)
Python Standard-Library API (backend/server.py, backend/core.py)
   ⇅ subprocess (strict parameter allowlist + live nvidia-smi telemetry)
Native C++17 / CUDA Binary (cuda/bench.cu -> build/kernelbench)
   ├─ Baselines: naive SGEMM, fixed 16×16 tiled SGEMM, cuBLAS (CUBLAS_PEDANTIC_MATH)
   ├─ Shared family (18 variants): 1×1 tile ∈ {8,16,32}, BK ∈ {8,16,32}, unroll ∈ {0,1}
   └─ Register-blocked family (32 variants): BM,BN ∈ {64,128}, BK ∈ {8,16},
      bank-conflict-padded transposed As, strided LDS.128, vec4 ∈ {0,1}, dbuf ∈ {0,1}
   ↓ NaN-poisoned dC + cuBLAS & CPU FP64 check + randomized interleaved blocks
Optimizer & Evaluator (optimizer/search.py, cli.py, evaluate.py)
   ↓ Paired 95% bootstrap CIs + atomic 0644 JSON records (results/)
Offline Rust Analyzer (analysis/src/main.rs -> kernelforge-analyze)
```

## Key Engineering Features (v0.3)

- **50 statically compiled, auditable CUDA kernels** — zero untrusted or LLM-generated code execution.
- **Hardened numerical correctness gate** — poisons `dC` with IEEE-754 quiet NaN (`0xFF`) prior to every kernel run, explicitly rejects non-finite outputs, validates full matrices against cuBLAS (`CUBLAS_PEDANTIC_MATH`), and independently verifies 256 stratified coordinates against CPU FP64 accumulation across four distributions (`deterministic`, `uniform`, `normal`, `adversarial`) and odd/prime matrix shapes.
- **Statistically defensible benchmarking** — in-process randomized interleaved A/B blocks (`--interleaved`), optional L2 cache flushing (`--flush-l2`), nonparametric paired 95% bootstrap confidence intervals, CUDA runtime register/shared-memory/occupancy introspection, and `nvidia-smi` clock/thermal/power/load telemetry.
- **Falsifiable search evaluation** — supports both inverse-distance surrogate + novelty (`--policy surrogate`) and uniform random sampling (`--policy random`) for controlled search ablations.

## Quick Start (Docker + NVIDIA GPU)

Requirements: WSL2 / Linux + Docker with NVIDIA Container Toolkit + GPU matching `NVCCFLAGS` (defaults to `sm_120` in `Dockerfile` and `Makefile`; adjust `-gencode` for other architectures).

```bash
# Build CUDA 12.8 container and check compiler
docker compose build
docker compose run --rm kernelforge nvcc --version

# Run register-tiled search at N=1024 with 9 interleaved confirmation blocks
docker compose run --rm kernelforge python3 -m optimizer.cli \
  --size 1024 --family regtile --dist uniform --budget 16 --iterations 20 --interleaved 9 --seed 42

# Freeze the winner and evaluate across unseen power-of-two and odd/adversarial sizes
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 128,256,512,1024,2048 --interleaved 9 --dist uniform --tag std-holdout
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 127,255,509,1023 --interleaved 9 --dist adversarial --tag odd-adversarial

# Start the localhost dashboard (http://127.0.0.1:8765)
docker compose up -d
```

## Verification & Offline Analysis

```bash
# CPU unit tests, JS syntax check, and Rust analyzer tests
python3 -m unittest discover -s tests -v
node --check web/app.js
cargo test --manifest-path analysis/Cargo.toml

# Summarize any benchmark, optimization, or holdout evaluation artifact
cargo run --release --manifest-path analysis/Cargo.toml -- results/optimization/<run-id>.json
cargo run --release --manifest-path analysis/Cargo.toml -- results/evaluation/<run-id>-std-holdout.json

# Run NVIDIA compute-sanitizer (memcheck + racecheck) inside the container
docker compose run --rm kernelforge compute-sanitizer --tool memcheck \
  ./build/kernelbench --size 127 --iterations 1 --warmups 0 --candidate-only \
  --family regtile --bm 128 --bn 128 --bk 16 --vec4 1 --dbuf 1 --dist adversarial
```

## Security & Scope Boundaries

- Binds strictly to `127.0.0.1:8765` by default (`compose.yaml` publishes localhost-only with `no-new-privileges:true`). **Do not expose the API publicly.**
- Strict parameter allowlists on all CLI and HTTP inputs; single active GPU job lock; `textContent`-only DOM rendering.
- No cloud credentials, telemetry, or runtime PyPI dependencies required.
- Current scope is square FP32 SIMT SGEMM; Tensor Core (WMMA/MMA), rectangular `M×N×K`, and Triton/`torch.compile` comparisons are explicit future work.

MIT License. See [LICENSE](LICENSE).
