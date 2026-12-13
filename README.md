<p align="center">
  <img src="docs/assets/kernelforge-mascot.png" width="176" alt="KernelForge pixel mascot" />
</p>

<h1 align="center">kernelforge</h1>

<p align="center">
  <em>Statically compiled CUDA SGEMM search, numerical verification, and microarchitecture analysis.</em>
</p>

<p align="center">
  <a href="docs/EXPERIMENT_REPORT.md">Experiment Report</a> ·
  <a href="#empirical-snapshot">Results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#verification">Verification</a>
</p>

---

**KernelForge** is a local-first, zero-dependency GPU systems laboratory for exploring handwritten CUDA matrix multiplication kernels against NVIDIA cuBLAS. It compiles **50 auditable FP32 SIMT kernel specializations**, enforces a NaN-poisoned correctness gate against both pedantic cuBLAS and an independent CPU FP64 reference, runs in-process randomized interleaved timing with nonparametric 95% bootstrap confidence intervals, and pairs a localhost workbench with an offline Rust analyzer.

No LLM-generated CUDA source. No fabricated numbers. Every speedup and failure mode is measured on real silicon.

---

## Empirical Snapshot

Measured on **NVIDIA GeForce RTX 5050 Laptop GPU** (`sm_120`, 20 SMs, 32 MiB L2, CUDA 12.8, `CUBLAS_PEDANTIC_MATH`, 9 randomized interleaved paired blocks, `uniform [-1, 1]` inputs). Full methodology, telemetry, factorial main effects, and negative results are documented in [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

| Matrix `N` | Winner (`rt-128x128-k8-v1-d1`) | Throughput | vs Fixed `tiled` (95% CI) | vs cuBLAS FP32 (95% CI) | CPU FP64 Err |
|---:|---:|---:|---:|---:|---:|
| `128` | `0.0221 ms` | `190.1 GF/s` | `0.69× [0.66, 0.78]` | `1.51× [1.30, 1.91]` | `7.00e-6` |
| `256` | `0.0394 ms` | `851.3 GF/s` | `1.05× [0.90, 1.16]` | `1.23× [1.05, 1.78]` | `8.00e-6` |
| `512` | `0.0892 ms` | `3,009.0 GF/s` | `3.99× [3.70, 4.73]` | `1.81× [1.56, 2.44]` | `1.70e-5` |
| `1024` | `0.5300 ms` | `4,051.6 GF/s` | `5.72× [5.40, 6.08]` | `0.83× [0.73, 0.88]` | `3.30e-5` |
| `2048` | `3.5249 ms` | `4,873.9 GF/s` | **`6.49× [6.35, 6.74]`** | **`0.82× [0.78, 0.84]`** | `5.30e-5` |
| `1023` *(odd, adv.)* | `0.8523 ms` | `2,512.3 GF/s` | `3.39× [3.15, 3.54]` | `0.49× [0.45, 0.49]` | `8.10e-5` |

**Three key findings:**
- **Blackwell 128-register occupancy cliff:** Dropping `BK` from `16 → 8` on `128×128` (`vec4=1, dbuf=1`) reduces register usage from `130 → 119` regs/thread, doubling active blocks/SM (`1 → 2`, occupancy `17% → 33%`) and jumping throughput **2.40×** (`2,068.5 → 4,956.9 GF/s` at `N=1024`).
- **Smooth surrogates struggle near hardware cliffs:** Across 100 seeds on the measured 32-variant landscape, inverse-distance surrogate search has *higher* regret than uniform random search at budgets `B = 8..16` (`29.5%` vs `21.5%` at `B=16`) before overtaking random at `B = 24` (`4.1%` vs `11.2%`; `87%` vs `67%` optimum hit rate).
- **Honest generalization limits:** `128×128` under-utilizes the 20 SMs at `N ≤ 256` (`0.69×` vs fixed `16×16` tiled at `N=128`), and odd `N % 4 != 0` falls back to scalar loads (`-38%` at `N=1023`).

---

## Architecture

```text
web/ (index.html, style.css, app.js)            127.0.0.1:8765 only · textContent-only DOM
   ⇅ HTTP JSON (/api/health, /api/results, /api/optimizations, /api/evaluations)
backend/ (server.py, core.py, cli.py)           stdlib HTTP · allowlists · nvidia-smi telemetry
   ⇅ subprocess (fixed argument allowlist)
cuda/bench.cu -> build/kernelbench              C++17 / CUDA (sm_120) · 50 compiled variants
   ├─ baselines: naive_mm · tiled_mm<16> · cuBLAS SGEMM (CUBLAS_PEDANTIC_MATH)
   ├─ shared (18):  1×1 tile ∈ {8,16,32} · BK ∈ {8,16,32} · unroll ∈ {0,1}
   └─ regtile (32): BM,BN ∈ {64,128} · BK ∈ {8,16} · padded transposed As · LDS.128 · vec4 · dbuf
   ↓ NaN-poisoned dC · cuBLAS + CPU FP64 gate · randomized interleaved blocks · occupancy API
optimizer/ (search.py, cli.py, evaluate.py)     surrogate vs random · paired 95% bootstrap CIs
   ↓ atomic 0644 JSON artifacts (results/, gitignored)
analysis/ (Cargo.toml, src/main.rs)             independent offline Rust reporter
```

---

## Quick Start

Requires Linux/WSL2 + Docker with NVIDIA Container Toolkit. `Dockerfile` and `Makefile` default to `sm_120`; override `NVCCFLAGS` for other GPU architectures.

```bash
# Build CUDA 12.8 container and check nvcc
docker compose build
docker compose run --rm kernelforge nvcc --version

# Run register-tiled search at N=1024 with 9 interleaved confirmation blocks
docker compose run --rm kernelforge python3 -m optimizer.cli \
  --size 1024 --family regtile --dist uniform --budget 16 --iterations 20 --interleaved 9 --seed 42

# Freeze the winner and evaluate on unseen & odd/adversarial sizes
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 128,256,512,1024,2048 --interleaved 9 --dist uniform --tag std-holdout
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 127,255,509,1023 --interleaved 9 --dist adversarial --tag odd-adversarial

# Launch the localhost dashboard at http://127.0.0.1:8765
docker compose up -d
```

---

## Verification

```bash
# Host CPU tests, JS syntax, and offline Rust analyzer tests
python3 -m unittest discover -s tests -v
node --check web/app.js
cargo test --manifest-path analysis/Cargo.toml

# Independent Rust summaries for any saved artifact
cargo run --release --manifest-path analysis/Cargo.toml -- results/optimization/<id>.json
cargo run --release --manifest-path analysis/Cargo.toml -- results/evaluation/<id>-std-holdout.json

# NVIDIA compute-sanitizer (memcheck + racecheck) on aligned & odd prime shapes
docker compose run --rm kernelforge compute-sanitizer --tool memcheck \
  ./build/kernelbench --size 127 --iterations 1 --warmups 0 --candidate-only \
  --family regtile --bm 128 --bn 128 --bk 16 --vec4 1 --dbuf 1 --dist adversarial
docker compose run --rm kernelforge compute-sanitizer --tool racecheck \
  ./build/kernelbench --size 127 --iterations 1 --warmups 0 --candidate-only \
  --family regtile --bm 128 --bn 128 --bk 16 --vec4 1 --dbuf 1 --dist adversarial
```

---

## Scope & Safety

- **Local-only:** Binds strictly to `127.0.0.1:8765` (`compose.yaml` publishes localhost-only with `no-new-privileges:true`). Do not expose publicly.
- **Auditable execution:** Static compilation only, strict input allowlists, single active GPU job lock, zero PyPI runtime dependencies, no credentials or telemetry.
- **Explicit non-goals (v0.3):** Square FP32 SIMT SGEMM only; Tensor Cores (WMMA/MMA), rectangular `M×N×K`, and Triton / `torch.compile` comparisons are deferred to future work.

<p align="center">
  <sub>MIT License · See <a href="LICENSE">LICENSE</a></sub>
</p>
