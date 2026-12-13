# Antigravity mission: validate and advance KernelForge

Start by reading `README.md` and `AGENTS.md` in full. You are operating within the Linux WSL repository, not Windows PowerShell. Do not confuse Docker image toolchains with the WSL host toolchains.

1. Inspect the repository and produce a short architecture map. Do not install duplicate Python/CUDA toolchains globally.
2. Run CPU unit tests, JS syntax, Rust tests, `docker compose build`, then `docker compose run --rm kernelforge nvcc --version`.
3. Run a 4-trial smoke search at N=256, check every candidate's numeric correctness, timing and JSON schema. Fix actual compile/runtime bugs, then rerun.
4. Run a 12-trial search at N=512 with 30 iterations and 3 finalist confirmations.
5. Freeze the winner and evaluate it at N=128,256,1024 (and 2048 if feasible) with 3 independent repetitions. Preserve all JSON files under results/.
6. Check the dashboard at http://localhost:8765 and test `/api/health`, `/api/optimizations`, and job progress. Never expose the service publicly.
7. Write `docs/EXPERIMENT_REPORT.md` grounded exclusively in observed outputs. Include GPU/driver/CUDA versions, timings and variability, baseline comparisons, failures, limitations, and full reproduction commands.
8. Implement follow-up improvements only after benchmarking confirms the baseline; prioritize numerical robustness, measurement reliability, and comparisons to Triton autotune before styling.
9. Run all tests, capture logs, and provide a concise pass/fail matrix. Do not push, grant access to credentials, or publish without asking.

Your primary goal is a scientifically defensible GPU performance experiment, not an inflated claim of AI novelty or SOTA results.
