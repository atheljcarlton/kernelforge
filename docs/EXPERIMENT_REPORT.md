# KernelForge Experimental Validation & Systems Report

**Scope:** Reproducible GPU validation, baseline diagnosis (v0.2), kernel and statistical-methodology upgrades (v0.3), and falsifiable empirical evaluation on local NVIDIA Blackwell (`sm_120`) hardware. Every measurement below comes directly from observed command outputs and saved JSON artifacts under `results/`; no numbers are interpolated or fabricated.

---

## 1. System Architecture Map

```text
Browser UI (web/index.html, style.css, app.js) — 127.0.0.1:8765 only, textContent-only DOM
   ⇅ HTTP JSON (/api/health, /api/results, /api/optimizations, /api/evaluations, /api/run, /api/optimize)
Python Standard-Library Server & Runner (backend/server.py, backend/core.py)
   ├─ Single active GPU job lock + strict parameter allowlists + origin enforcement
   ├─ Live nvidia-smi clock / thermal / power / utilization snapshots
   └─ Atomic 0644 JSON artifact persistence (results/, results/optimization/, results/evaluation/)
   ⇅ Subprocess (fixed CLI allowlist)
Native CUDA/C++17 Binary (cuda/bench.cu -> build/kernelbench, compiled for sm_120)
   ├─ Baselines: naive_mm, tiled_mm<16>, cuBLAS SGEMM (CUBLAS_PEDANTIC_MATH)
   ├─ Family "shared"  (18 variants): 1×1 shared-memory tile ∈ {8,16,32}, BK ∈ {8,16,32}, unroll ∈ {0,1}
   ├─ Family "regtile" (32 variants): 2D register-blocked BM,BN ∈ {64,128}, BK ∈ {8,16}, vec4 ∈ {0,1}, dbuf ∈ {0,1}
   ├─ Correctness gate: NaN-poisoned dC + full cuBLAS diff + independent CPU FP64 spot-check (256 coords)
   ├─ Timing: CUDA events, in-process randomized interleaved A/B blocks, optional L2 cache flush
   └─ Introspection: cudaFuncGetAttributes (regs, smem) + cudaOccupancyMaxActiveBlocksPerMultiprocessor
   ↓
Autotuner & Evaluator (optimizer/search.py, cli.py, evaluate.py)
   ├─ Policies: inverse-distance surrogate + novelty vs. uniform random baseline
   └─ Nonparametric paired 95% bootstrap confidence intervals
   ↓
Offline Rust Analyzer (analysis/src/main.rs -> kernelforge-analyze)
   └─ Independent read-only reporter for benchmark, optimization, and holdout evaluation JSON
```

---

## 2. Hardware, Toolchain, and Host Environment

| Component | Observed Value |
|---|---|
| Host OS | Linux `6.6.87.2-microsoft-standard-WSL2-x86_64` (Ubuntu 24.04 container) |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU (`8151 MiB` VRAM) |
| Compute Capability | `12.0` (`sm_120`, Blackwell) |
| Hardware Properties (CUDA Runtime) | `20` SMs, `32 MiB` L2 (`33,554,432` B), `48 KiB` static smem/block, `1536` max threads/SM, `128`-bit memory bus, `12001 MHz` memory clock, `384.03 GB/s` theoretical peak memory bandwidth |
| NVIDIA Driver | `595.95` (`nvidia-smi 595.61`, host CUDA runtime 13.2) |
| Container CUDA Compiler | `nvcc` release `12.8`, `V12.8.61` (`Build cuda_12.8.r12.8/compiler.35404655_0`) |
| Docker Base Image | `nvidia/cuda:12.8.0-devel-ubuntu24.04` |
| Python (Container / Host) | `3.12.3` (zero runtime PyPI dependencies) |
| Rust Toolchain | `cargo` / `rustc` (`analysis/Cargo.toml`, `serde_json 1.0.157`) |
| Optional ML Stacks | `torch`, `triton`, `numpy` not installed on host/container (not installed globally per project rules) |

### Host Contention & Thermal Disclosure
During the initial baseline session, `nvidia-smi` recorded an active Windows host GPU consumer using `~4,063–7,753 MiB` of VRAM and `73%–100%` GPU utilization (`53–60 °C`, `28–40 W`, `2775–2790 MHz` graphics clock vs. `3090 MHz` max). During the v0.3 factorial census and holdout evaluations, background GPU utilization ranged from `11%–98%` (`51–67 °C`, `20.2–79.0 W`, `2745–2797 MHz` graphics clock, `9001–12001 MHz` memory clock). Because laptop boost clocks and shared host load drift over seconds, non-interleaved sequential comparisons exhibit high variance; all v0.3 headline comparisons therefore use **in-process randomized interleaved paired blocks** with **95% nonparametric bootstrap confidence intervals**.

---

## 3. Baseline Validation & Diagnosis (v0.2)

### 3.1 Bugs Identified and Repaired During Baseline Validation
1. **Container Artifact Permission Bug (`0600` files unreadable on WSL host):** Both `optimizer/search.py:save_atomic` and `backend/core.py:execute` used `tempfile.NamedTemporaryFile(..., delete=False)` without `os.chmod(..., 0o644)`. Files written by the container root user were mapped to `nobody:nogroup` with mode `0600`, blocking host inspection and `kernelforge-analyze`. Fixed by explicitly setting `0o644` prior to `os.replace`.
2. **Unpoisoned Output Buffer in `cuda/bench.cu`:** `dC` held the cuBLAS reference output when subsequent kernels ran; a no-op kernel that failed to write `dC` would erroneously pass validation with `0.000000` error. Fixed in v0.3 via `cudaMemset(dC, 0xFF, bytes)` (IEEE-754 quiet NaN) before every kernel execution, combined with explicit `!std::isfinite` failure detection.
3. **Single Periodic Input & Single Reference:** Baseline v0.2 only tested one periodic deterministic distribution (`(i%31-15)/31`) against cuBLAS alone. Fixed in v0.3 by adding seeded `uniform`, `normal`, and `adversarial` distributions plus an independent CPU FP64 spot-check reference (256 stratified coordinates including corners, tile boundaries, and interior samples).

### 3.2 Baseline Verification Results (v0.2)
- **All 18 baseline `shared` specializations** compiled on `sm_120` and passed correctness at `N=256` (`18/18 ok=True`). `compute-sanitizer --tool memcheck` on `t32-k32-u1` (`N=256`) reported **0 errors**.
- **Smoke search (`N=256`, budget=4, `b43ed3bf86cf`):** Winner `t16-k16-u1` (`0.03551 ms` median, `0.928×` vs tiled, `7.560×` vs cuBLAS — small-`N` launch/dispatch overhead artifact).
- **N=512 12-trial search (`1b49bfb71b7d`, 30 iterations, 3 confirmations, seed=42):**
  - All `12/12` trials passed correctness.
  - Finalists: `t16-k16-u1` (`1.2440 ms`), `t16-k32-u1` (`1.4024 ms`), `t32-k16-u1` (`1.5563 ms`).
  - Winner `t16-k16-u1` achieved `0.526×` vs fixed `tiled` (`0.6549 ms` measured earlier) and `0.355×` vs cuBLAS (`0.4418 ms`), illustrating both non-interleaved drift and the architectural ceiling of 1×1 thread-per-element shared tiling.
- **Baseline Frozen-Winner Holdout (`1b49bfb71b7d-holdout.json`, `t16-k16-u1`, 3 repeats, sequential):**

| Size `N` | Winner `t16-k16-u1` Median (ms) | Fixed `tiled` (ms) | `cuBLAS` (ms) | vs `tiled` | vs `cuBLAS` |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.1427 (`[0.0424, 0.1464]`) | 0.1309 | 0.2842 | 0.918× | 1.992× |
| 256 | 0.0913 (`[0.0605, 0.2092]`) | 0.1510 | 0.4119 | 1.653× | 4.510× |
| 1024 | 9.9674 (`[9.7830, 10.0078]`) | 10.0703 | 1.6617 | 1.010× | 0.167× |
| 2048 | 79.7174 (`[75.4602, 83.2540]`) | 67.0340 | 8.1755 | 0.841× | 0.103× |

- **Baseline Standard Preset (`caa045756c34`, analyzed via `kernelforge-analyze`):** Geometric mean `tiled / naive` speedup across `N ∈ {128, 256, 512, 1024}` was **`1.417×`**, while `tiled` achieved only `450.6 GF/s` vs cuBLAS `3,140.5 GF/s` at `N=1024`.

**Baseline Diagnosis (Negative Result for v0.2):** The v0.2 18-variant `shared` family computes only 1 output element per thread (`TM=TN=1`), lacks vectorized global loads and double buffering, and incurs shared-memory bank conflicts. Consequently, even its winning variant trails fixed `tiled` at `N=2048` (`0.841×`) and reaches only **`10.3%` of cuBLAS**.

---

## 4. Kernel & Methodology Upgrades (v0.3)

To address the v0.2 ceiling without sacrificing safety or auditability, v0.3 adds a statically compiled, 32-variant factorial **`regtile`** SGEMM family (`2×2×2×2×2`: `BM ∈ {64,128}`, `BN ∈ {64,128}`, `BK ∈ {8,16}`, `vec4 ∈ {0,1}`, `dbuf ∈ {0,1}`, `256` threads/block, `TM = BM/16`, `TN = BN/16`) featuring:
1. **2D Register Blocking (Thread Coarsening):** 16–64 FP32 FMA accumulators per thread, multiplying arithmetic intensity per shared-memory load by 4×–8×.
2. **Bank-Conflict-Free Shared Memory Layout:** Transposed `As[STAGES][BK][BM+4]` and row-major `Bs[STAGES][BK][BN+4]` (`alignas(16)`), paired with strided 4-float output strips per thread so `LDS.128` (`float4`) loads access all 32 shared-memory banks without conflicts and `STG.128` stores remain coalesced.
3. **Vectorized `float4` LDG/STG with Boundary-Safe Scalar Fallback:** Activates when `N % 4 == 0` on interior tiles, cleanly falling back to guarded scalar loads/stores for odd/prime dimensions and partial edge tiles.
4. **2-Stage Shared-Memory Ping-Pong Double Buffering (`dbuf=1`):** Halves `__syncthreads()` barriers per K-tile (from 2 to 1) and overlaps global loads for tile `k+1` with FMAs for tile `k`.
5. **Pedantic Apples-to-Apples FP32 Baseline:** `cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH)` enforces IEEE FP32 SIMT math on cuBLAS.

### 4.1 Device Sanitizer Verification (`compute-sanitizer`)
All sanitizer checks ran inside the CUDA 12.8 container on `rt-128x128-k16-v1-d1`:
- `memcheck` (`N=256`, `normal`): **`0 errors`**, `cpu_fp64_max_abs_error = 7.0e-6`, `correct = true`.
- `memcheck` (`N=127`, odd prime, `adversarial`): **`0 errors`**, `cpu_fp64_max_abs_error = 9.0e-6`, `correct = true`.
- `racecheck` (`N=127`, odd prime, `adversarial`): **`0 hazards displayed (0 errors, 0 warnings)`**.

---

## 5. Empirical Findings (v0.3)

### 5.1 Complete 32-Variant Factorial Census at `N=1024` (`uniform`)
Artifact: `results/evaluation/regtile-factorial-1024.json` (`32/32` variants passed both cuBLAS and 256-point CPU FP64 validation with `cpu_fp64_max_abs_error = 2.30e-5`).

**Top 6 vs. Register-Cliff Neighbors:**

| Variant | Time (ms) | GFLOP/s | Regs/Thr | Shared Mem (B) | Active Blk/SM | Theor. Occ |
|---|---:|---:|---:|---:|---:|---:|
| **`rt-128x128-k8-v1-d1`** | **0.4332** | **4,956.9** | **119** | **16,896** | **2** | **33%** |
| `rt-128x64-k16-v1-d1` | 0.5691 | 3,773.3 | 70 | 25,600 | 3 | 50% |
| `rt-128x128-k8-v1-d0` | 0.5866 | 3,660.6 | 125 | 8,448 | 2 | 33% |
| `rt-64x64-k16-v1-d1` | 0.6053 | 3,548.0 | 51 | 17,408 | 4 | 67% |
| `rt-64x128-k8-v1-d1` | 0.6248 | 3,437.2 | 79 | 12,800 | 3 | 50% |
| `rt-128x128-k16-v1-d1` *(cliff)* | 1.0382 | 2,068.5 | **130** | 33,792 | **1** | **17%** |
| `rt-128x128-k16-v1-d0` *(cliff)* | 1.1586 | 1,853.6 | **151** | 16,896 | **1** | **17%** |

**Microarchitectural Finding — The 128-Register Occupancy Cliff on `sm_120`:**
With 256 threads/block on a 65,536-register SM, `128` registers/thread is a sharp hardware allocation boundary (`256 × 128 = 32,768` regs/block → 2 blocks/SM = 33% occupancy). Increasing `BK` from `8` to `16` on `128×128` (`vec4=1, dbuf=1`) pushes register usage by just 11 registers (`119 → 130`), crossing the 128-register cliff, halving occupancy (`33% → 17%`), and cutting throughput by **2.40×** (`4,956.9 → 2,068.5 GFLOP/s`).

**Factorial Main Effects (32 Variants, `N=1024`, `uniform`):**

| Factor | Level A Median (Mean) GF/s | Level B Median (Mean) GF/s | Observation |
|---|---:|---:|---|
| `vec4` | `False`: `2,177.2` (`2,331.7`) | `True`: **`3,351.7`** (`3,219.4`) | Largest smooth main effect (**+54% median**) |
| `bk` | `8`: `2,566.4` (`2,674.8`) | `16`: `3,022.2` (`2,876.3`) | Positive overall, but **reverses at `128×128`** due to register cliff |
| `bm` | `64`: `3,010.9` (`2,835.9`) | `128`: `2,627.4` (`2,715.2`) | Lower median at `128` despite containing the global peak |
| `bn` | `64`: `2,909.5` (`2,792.2`) | `128`: `2,752.7` (`2,758.9`) | Slight edge to `64` in median; `128×128` wins peak |
| `dbuf` | `False`: `3,050.9` (`2,773.7`) | `True`: `2,573.9` (`2,777.4`) | Hurts when `vec4=0`; **essential** for the top `vec4=1` peak (`+35%` on `128×128-k8-v1`) |

### 5.2 Falsifiable Research Question: Does Surrogate + Novelty Outperform Uniform Random Search?
**Hypothesis:** On a 32-configuration discrete GPU kernel space, inverse-distance surrogate + novelty search will achieve lower latency regret than uniform random sampling at matched evaluation budgets (`B ∈ {4, 8, 12, 16, 24}`).

**Result (Mixed / Partially Refuted — Honest Negative Result at Small Budgets):**
1. **Live Matched Hardware Runs (`N=1024`, `budget=16`, `interleaved=9`, `seed=42`):**
   - Surrogate (`63cf5e572b3b`): selected `rt-128x64-k8-v1-d0` → `5.509×` vs tiled `[5.107×, 5.895×]`, `0.811×` vs cuBLAS `[0.710×, 0.934×]`.
   - Random (`ba87ec2343b0`): selected `rt-64x128-k16-v1-d0` → `5.967×` vs tiled `[4.951×, 6.430×]`, `0.820×` vs cuBLAS `[0.661×, 0.958×]`.
   - Neither visited the global peak `rt-128x128-k8-v1-d1` within 16 trials.
2. **100-Seed Controlled Ablation on the Measured `N=1024` Factorial Landscape (`regtile-factorial-1024.json`):**

| Budget `B` | Surrogate Median (ms) | Surrogate Mean Regret | Surrogate Optimum Hit % | Random Median (ms) | Random Mean Regret | Random Optimum Hit % |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.5866 | **39.9%** | 0% | 0.6295 | 42.4% | **12%** |
| 8 | 0.5866 | 35.4% | 0% | 0.5866 | **31.6%** | **20%** |
| 12 | 0.5866 | 35.4% | 0% | 0.5691 | **26.6%** | **27%** |
| 16 | 0.5866 | 29.5% | 15% | 0.5691 | **21.5%** | **39%** |
| 24 | 0.4332 | **4.1%** | **87%** | 0.4332 | 11.2% | 67% |

**Mechanism:** Because the global optimum `rt-128x128-k8-v1-d1` sits adjacent to discontinuous slow neighbors (`k16` register cliff at `2,069 GF/s`, `v0` neighbors at `1,426–1,523 GF/s`), an isotropic distance-smoothing surrogate penalizes its neighborhood and underperforms uniform random sampling for `B = 8..16`. Only once novelty pushes exploration into that basin (`B = 24`) does the surrogate outperform random (`4.1%` vs `11.2%` mean regret; `87%` vs `67%` optimum hit rate). A hardware-aware surrogate incorporating analytical occupancy/register cliffs (e.g., tree-based or occupancy-conditioned features) is a clear direction for future work.

### 5.3 Exhaustive Search (`9f2843097340`) & Frozen-Winner Holdout Evaluation
Exhaustive `N=1024` search (`9f2843097340`, 32/32 valid, 9 interleaved confirmation blocks) confirmed **`rt-128x128-k8-v1-d1`** (`119` regs, `16,896 B` smem, `33%` occupancy) with median `0.5571 ms` (`3,855.0 GF/s`), **`5.728×`** vs fixed tiled `[5.354×, 6.032×]`, and **`0.821×`** vs cuBLAS `[0.802×, 0.980×]`.

**Frozen-Winner Standard Holdout (`9f2843097340-std-holdout.json`, `uniform`, 9 interleaved paired blocks):**

| Size `N` | Winner Median (ms) | Throughput (GF/s) | vs Fixed Tiled (95% CI) | vs cuBLAS FP32 (95% CI) | CPU FP64 Max Err |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.0221 | 190.1 | `0.692× [0.663×, 0.785×]` | `1.509× [1.296×, 1.908×]` | `7.00e-6` |
| 256 | 0.0394 | 851.3 | `1.054× [0.903×, 1.162×]` | `1.230× [1.047×, 1.778×]` | `8.00e-6` |
| 512 | 0.0892 | 3,009.0 | `3.991× [3.702×, 4.730×]` | `1.814× [1.563×, 2.436×]` | `1.70e-5` |
| 1024 | 0.5300 | 4,051.6 | `5.715× [5.398×, 6.081×]` | `0.831× [0.726×, 0.876×]` | `3.30e-5` |
| **2048** | **3.5249** | **4,873.9** | **`6.487× [6.353×, 6.740×]`** | **`0.817× [0.776×, 0.843×]`** | `5.30e-5` |

*Geometric mean across all 5 sizes (via `kernelforge-analyze`): `2.551×` vs fixed tiled, `1.180×` vs cuBLAS (the >1× geomean vs cuBLAS reflects lower launch overhead at `N ≤ 512`; at compute-bound sizes `N ∈ {1024, 2048}`, our FP32 SIMT kernel reaches **81.7%–83.1%** of cuBLAS).*

**Cold-L2 Flush Ablation (`9f2843097340-l2flush.json`, `64 MiB` L2 flush before every timed block, `uniform`, 9 interleaved blocks):**

| Size `N` | Warm-L2 Median (ms) | Cold-L2 Median (ms) | Cold-L2 GF/s | Cold vs Tiled (95% CI) | Cold vs cuBLAS (95% CI) |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.5300 | 0.4771 | 4,500.7 | `5.79× [5.66×, 6.19×]` | `0.827× [0.761×, 0.889×]` |
| 2048 | 3.5249 | 3.6126 | 4,755.6 | `6.25× [6.09×, 6.49×]` | `0.768× [0.726×, 0.789×]` |

*(At `N=2048`, total A+B+C footprint is `48 MiB > 32 MiB` L2, so flushing L2 reduces throughput modestly by `-2.4%` and shifts cuBLAS ratio from `0.817×` to `0.768×`.)*

**Odd / Prime Adversarial Shape Holdout (`9f2843097340-odd-adversarial.json`, `adversarial` wide-range distribution, 9 interleaved blocks):**

| Size `N` | Winner Median (ms) | Throughput (GF/s) | vs Fixed Tiled (95% CI) | vs cuBLAS (95% CI) | CPU FP64 Max Err | Gate |
|---:|---:|---:|---:|---:|---:|---|
| 127 | 0.0421 | 97.4 | `0.344× [0.308×, 0.481×]` | `0.803× [0.749×, 0.988×]` | `1.70e-5` | PASS |
| 255 | 0.0895 | 370.5 | `0.496× [0.479×, 0.546×]` | `0.558× [0.374×, 0.685×]` | `3.20e-5` | PASS |
| 509 | 0.2251 | 1,171.7 | `1.719× [1.581×, 1.865×]` | `0.807× [0.697×, 0.869×]` | `7.60e-5` | PASS |
| 1023 | 0.8523 | 2,512.3 | `3.394× [3.147×, 3.541×]` | `0.488× [0.450×, 0.491×]` | `8.10e-5` | PASS |

**Honest Generalization Limitations Exposed by Holdout Testing:**
1. **Small-`N` Wave Under-Utilization (`N ≤ 256`):** A `128×128` tile launches only 1 block at `N=128` and 4 blocks at `N=256` on a 20-SM GPU, leaving 80%–95% of SMs idle (`0.69×` vs fixed `16×16` tiled at `N=128`). A size-conditional dispatcher (e.g., `64×64` for `N ≤ 256`, `128×128` for `N ≥ 512`) is required for uniform small-to-large performance.
2. **Non-Multiple-of-4 Vectorization Fallback (`N=1023` vs `N=1024`):** Because `regtile_mm` gates `float4` global loads on `(n & 3) == 0`, odd dimensions fall back to scalar loads across the entire matrix rather than only boundary tiles, dropping throughput by `-38%` (`4,051.6 → 2,512.3 GF/s`).

---

## 6. Limitations & Scope Boundaries

- **Precision & Hardware Units:** All kernels and cuBLAS comparisons use strict IEEE FP32 SIMT (`CUBLAS_PEDANTIC_MATH`). Tensor Cores (TF32/FP16/BF16/FP8 WMMA/MMA) and `cp.async` / TMA asynchronous copies are intentionally out of scope for v0.3.
- **No External ML Compiler Comparison:** `torch.compile` and Triton autotuning were not installed in the base CUDA image or host WSL environment and were not installed globally.
- **Thermal / Shared-Host Variability:** Measurements were collected on a laptop GPU (`RTX 5050 Laptop`) subject to dynamic boost clocks and background Windows GPU activity; absolute GFLOP/s will differ on an idle desktop/datacenter GPU, though paired interleaved speedups and the 128-register occupancy cliff are structural.
- **Square Matrices Only:** Current CLI benchmarks `N×N` square GEMM; rectangular (`M×N×K`) GEMM shapes are future work.

---

## 7. Exact Reproduction Commands

```bash
# 1. Host CPU tests, JS syntax check, and Rust analyzer tests
python3 -m unittest discover -s tests -v
node --check web/app.js
cargo test --manifest-path analysis/Cargo.toml

# 2. Build CUDA 12.8 container (targets sm_120) and verify compiler
docker compose build
docker compose run --rm kernelforge nvcc --version

# 3. Device sanitizer checks (aligned + odd prime adversarial)
docker compose run --rm kernelforge compute-sanitizer --tool memcheck \
  ./build/kernelbench --size 127 --iterations 1 --warmups 0 --candidate-only \
  --family regtile --bm 128 --bn 128 --bk 16 --vec4 1 --dbuf 1 --dist adversarial
docker compose run --rm kernelforge compute-sanitizer --tool racecheck \
  ./build/kernelbench --size 127 --iterations 1 --warmups 0 --candidate-only \
  --family regtile --bm 128 --bn 128 --bk 16 --vec4 1 --dbuf 1 --dist adversarial

# 4. Baseline v0.2-family search (N=512, 12 trials)
docker compose run --rm kernelforge python3 -m optimizer.cli \
  --size 512 --family shared --budget 12 --iterations 30 --confirmations 3 --interleaved 0 --seed 42

# 5. Upgraded v0.3 regtile search (N=1024, interleaved=9) & holdout evaluations
docker compose run --rm kernelforge python3 -m optimizer.cli \
  --size 1024 --family regtile --policy surrogate --dist uniform --budget 32 --iterations 20 --interleaved 9 --seed 42
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 128,256,512,1024,2048 --interleaved 9 --iterations 20 --dist uniform --tag std-holdout
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 127,255,509,1023 --interleaved 9 --iterations 20 --dist adversarial --tag odd-adversarial
docker compose run --rm kernelforge python3 -m optimizer.evaluate \
  --sizes 1024,2048 --interleaved 9 --iterations 15 --dist uniform --flush-l2 --tag l2flush

# 6. Independent Rust experiment summaries
cargo run --release --manifest-path analysis/Cargo.toml -- results/optimization/<run-id>.json
cargo run --release --manifest-path analysis/Cargo.toml -- results/evaluation/<run-id>-std-holdout.json

# 7. Localhost dashboard (127.0.0.1:8765)
docker compose up -d
```
