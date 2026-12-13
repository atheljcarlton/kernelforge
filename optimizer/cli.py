"""CLI for correctness-gated CUDA kernel search.

Examples:
    python3 -m optimizer.cli --size 1024 --family regtile --budget 16 --interleaved 7
    python3 -m optimizer.cli --size 512 --family all --budget 20 --dist uniform --seed 42
"""
from __future__ import annotations

import argparse

from backend.core import DISTRIBUTIONS
from .search import FAMILIES, POLICIES, optimize


def main() -> None:
    p = argparse.ArgumentParser(description="Correctness-gated GPU kernel autotuning")
    p.add_argument("--size", type=int, default=512, choices=[128, 256, 512, 1024, 2048])
    p.add_argument("--family", default="regtile", choices=list(FAMILIES))
    p.add_argument("--policy", default="surrogate", choices=list(POLICIES))
    p.add_argument("--dist", default="uniform", choices=list(DISTRIBUTIONS))
    p.add_argument("--budget", type=int, default=12)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--confirmations", type=int, default=3)
    p.add_argument("--interleaved", type=int, default=7,
                   help="Randomized interleaved A/B blocks for finalist confirmation (0 disables)")
    p.add_argument("--flush-l2", action="store_true", help="Flush GPU L2 cache before each timed block")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    def progress(i: int, total: int, r: dict) -> None:
        key = r["candidate"]["key"]
        if r.get("correct"):
            regs = r.get("num_regs")
            occ = r.get("theoretical_occupancy")
            extra = f"  regs={regs:3d} occ={occ*100:4.0f}%" if regs is not None and occ is not None else ""
            print(f"[{i:2d}/{total}] {key:22s} {r['ms']:8.5f} ms  {r['gflops']:7.1f} GF/s{extra}", flush=True)
        else:
            print(f"[{i:2d}/{total}] {key:22s} INVALID ({r.get('error', 'numerical failure')})", flush=True)

    doc = optimize(
        size=args.size,
        family=args.family,
        policy=args.policy,
        dist=args.dist,
        budget=args.budget,
        iterations=args.iterations,
        warmups=args.warmups,
        confirmations=args.confirmations,
        interleaved=args.interleaved,
        flush_l2=args.flush_l2,
        seed=args.seed,
        progress=progress,
    )
    winner = doc["winner"]
    if not winner:
        print("\nRESULT: No valid kernel")
    else:
        print(f"\nRESULT: {winner['candidate']['key']} median={winner['median_ms']:.5f} ms ({winner['gflops']:.1f} GF/s)")
        ci_t = winner.get("speedup_vs_tiled_ci95")
        ci_b = winner.get("speedup_vs_cublas_ci95")
        if ci_t and ci_b:
            print(
                f"vs tiled:  {ci_t['point']:.3f}x  [95% CI: {ci_t['ci95_low']:.3f}x, {ci_t['ci95_high']:.3f}x]"
            )
            print(
                f"vs cuBLAS: {ci_b['point']:.3f}x  [95% CI: {ci_b['ci95_low']:.3f}x, {ci_b['ci95_high']:.3f}x]"
            )
        else:
            print("vs tiled:", doc["speedup_vs_tiled"], "vs cuBLAS:", doc["speedup_vs_cublas"])
    print("Experiment:", doc["id"])


if __name__ == "__main__":
    main()
