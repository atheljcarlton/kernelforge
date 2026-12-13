# KernelForge development agent instructions

This repository is a portfolio-grade GPU systems project, not a benchmark marketing demo.

## Ground rules
- Never fabricate benchmark numbers, claims of speedup, CUDA compilation, or experiment results.
- Do not push to GitHub, delete repositories, modify credentials or install global tools without user approval.
- Do not run untrusted or arbitrary generated CUDA code. Only evolve the bounded, audited kernel configurations unless a human reviews a code change.
- Never store tokens in code, logs, Docker image layers, screenshots, or result JSON.
- Keep the local API bound to 127.0.0.1 and constrain CPU/GPU workload parameters.
- Run CPU unit tests and JavaScript syntax check after code changes; run GPU tests only when a CUDA-enabled host is available.
- Preserve independent correctness validation and never allow failed kernels to win.
- Keep train/search selection separate from evaluation on new matrix sizes.
- Record hardware, driver/toolchain, methodology, wall-clock variability, and potential thermal effects when reporting performance.

## Project layout
- `cuda/bench.cu`: NVIDIA CUDA GEMM kernels, cuBLAS reference, CUDA-event timing, statically compiled kernel family.
- `optimizer/search.py`: measurement-driven surrogate + novelty exploration, correctness gating, finalist confirmation, JSON artifacts.
- `optimizer/evaluate.py`: frozen-winner evaluation across matrix sizes.
- `backend/`: local API / background jobs / benchmark runner.
- `web/`: local dashboard.
- `analysis/`: Rust JSON experiment reporter.
- `tests/`: CPU-only tests; mock measurements are *not* actual GPU evidence.
- `results/`: local experimental evidence, excluded from version control.

## Run commands
```bash
python3 -m unittest discover -s tests -v
node --check web/app.js
cargo test --manifest-path analysis/Cargo.toml
docker compose build
docker compose run --rm kernelforge nvcc --version
docker compose run --rm kernelforge python3 -m optimizer.cli --size 512 --budget 12 --iterations 30
docker compose run --rm kernelforge python3 -m optimizer.evaluate --sizes 128,256,1024 --repeats 3
docker compose up
```

## Next serious research milestones
1. Validate that `nvcc` compiles all 18 specialization pairs on SM120, with device sanitizer checks.
2. Add randomized input generators and adversarial shapes with independent CPU/FP64 reference, not only cuBLAS.
3. Add randomized interleaving of baseline/candidate measurements, clocks and temperature metadata, confidence intervals.
4. Compare against cuBLAS, Triton autotuning, and torch.compile under matched accuracy, precision, and workload constraints.
5. Extend search to warp-level primitives, vectorized loads, occupancy and register-use modeling and Tensor Core support.
6. Pre-register a falsifiable research question; report negative results and limitations. A competitive portfolio needs real evidence, not cosmetic changes.

## Acceptance criteria for changes
- Check CPU tests, Rust tests, JS syntax, and CUDA build when available.
- For GPU optimizations: correctness at all proposed sizes, repeatable measurements, defensible baselines, machine metadata, reproducible command.
- Show actual command output and commit with a descriptive message only after review.
