"""Out-of-search-size evaluation of a frozen CUDA kernel winner.

Compare the frozen winner against fixed-tile and cuBLAS baselines at new matrix
sizes (including non-power-of-two / adversarial shapes) using paired randomized
interleaving and nonparametric 95% bootstrap confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from backend.core import BINARY, DISTRIBUTIONS, RESULTS, gpu_telemetry
from .search import (
    Candidate,
    bootstrap_ratio_ci,
    measure,
    measure_interleaved,
    reference,
    save_atomic,
)


def evaluate(
    record: dict,
    sizes: tuple[int, ...] = (128, 256, 512, 1024),
    repeats: int = 3,
    interleaved: int = 7,
    iterations: int = 20,
    warmups: int = 5,
    dist: str = "uniform",
    seed: int = 42,
    flush_l2: bool = False,
    binary: Path = BINARY,
) -> dict:
    if type(repeats) is not int or not 1 <= repeats <= 15:
        raise ValueError("repeats must be 1..15")
    if type(interleaved) is not int or not 0 <= interleaved <= 25:
        raise ValueError("interleaved must be 0..25")
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution: {dist}")
    winner = record.get("winner")
    if not winner:
        raise ValueError("No validated winner in search record")

    c = Candidate.from_dict(winner["candidate"])
    telemetry_before = gpu_telemetry()
    measurements = []

    for idx, n in enumerate(sizes):
        if type(n) is not int or not 16 <= n <= 4096:
            raise ValueError(f"Unsupported evaluation size: {n}")
        # Scale iteration count down gracefully for large matrices so runtime stays bounded
        iters = iterations if n <= 1024 else min(iterations, 10)
        if interleaved > 0:
            inter = measure_interleaved(
                c, n, iterations=iters, warmups=warmups, blocks=interleaved,
                binary=binary, dist=dist, seed=seed + idx * 17, flush_l2=flush_l2,
            )
            cand = inter["candidate"]
            if not cand["correct"]:
                raise ValueError(f"Winner failed numerical validation at size {n}")
            cand_samples = [float(x) for x in cand["samples_ms"]]
            tiled_samples = [float(x) for x in inter["tiled"]["samples_ms"]]
            cublas_samples = [float(x) for x in inter["cublas"]["samples_ms"]]
            med = statistics.median(cand_samples)
            ci_tiled = bootstrap_ratio_ci(tiled_samples, cand_samples, seed=seed + idx)
            ci_cublas = bootstrap_ratio_ci(cublas_samples, cand_samples, seed=seed + idx + 100)
            measurements.append({
                "size": n,
                "iterations": iters,
                "interleaved_blocks": interleaved,
                "samples_ms": cand_samples,
                "median_ms": med,
                "min_ms": min(cand_samples),
                "max_ms": max(cand_samples),
                "gflops": 2.0 * (n ** 3) / (med * 1e6),
                "max_abs_error": cand["max_abs_error"],
                "max_scaled_error": cand["max_scaled_error"],
                "cpu_fp64_max_abs_error": cand.get("cpu_fp64_max_abs_error"),
                "cpu_fp64_max_rel_error": cand.get("cpu_fp64_max_rel_error"),
                "correct": cand["correct"],
                "num_regs": cand.get("num_regs"),
                "shared_bytes": cand.get("shared_bytes"),
                "theoretical_occupancy": cand.get("theoretical_occupancy"),
                "speedup_vs_tiled": ci_tiled["point"],
                "speedup_vs_tiled_ci95": ci_tiled,
                "speedup_vs_cublas": ci_cublas["point"],
                "speedup_vs_cublas_ci95": ci_cublas,
                "reference": {
                    "tiled": inter["tiled"],
                    "cublas": inter["cublas"],
                },
            })
        else:
            samples = []
            last_r = None
            for rep in range(repeats):
                r = measure(c, n, iterations=iters, warmups=warmups, binary=binary, dist=dist, seed=seed + rep, flush_l2=flush_l2)
                if not r["correct"]:
                    raise ValueError(f"Winner failed independent numerical validation at size {n}")
                samples.append(r["ms"])
                last_r = r
            base = reference(n, iterations=iters, warmups=warmups, binary=binary, dist=dist, seed=seed, flush_l2=flush_l2)
            median = statistics.median(samples)
            measurements.append({
                "size": n,
                "iterations": iters,
                "interleaved_blocks": 0,
                "samples_ms": samples,
                "median_ms": median,
                "min_ms": min(samples),
                "max_ms": max(samples),
                "gflops": 2.0 * (n ** 3) / (median * 1e6),
                "max_abs_error": last_r["max_abs_error"] if last_r else None,
                "cpu_fp64_max_abs_error": last_r.get("cpu_fp64_max_abs_error") if last_r else None,
                "correct": True,
                "speedup_vs_tiled": base["kernels"]["tiled"]["ms"] / median,
                "speedup_vs_cublas": base["kernels"]["cublas"]["ms"] / median,
                "reference": base["kernels"],
            })

    telemetry_after = gpu_telemetry()
    return {
        "schema_version": 2,
        "type": "evaluation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "search_id": record["id"],
        "frozen_candidate": winner["candidate"],
        "dist": dist,
        "seed": seed,
        "repeats": repeats,
        "interleaved_blocks": interleaved,
        "l2_flushed": flush_l2,
        "gpu": record.get("gpu"),
        "compute_capability": record.get("compute_capability"),
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "evaluations": measurements,
        "note": "Frozen-winner holdout evaluation on unseen matrix sizes and selected input distribution.",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a frozen KernelForge winner across matrix sizes")
    p.add_argument("--record", help="Path to saved optimization JSON, defaults to newest")
    p.add_argument("--sizes", default="128,256,512,1024,2048")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--interleaved", type=int, default=7)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--dist", default="uniform", choices=list(DISTRIBUTIONS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flush-l2", action="store_true")
    p.add_argument("--tag", default="holdout", help="Output filename suffix")
    args = p.parse_args()

    paths = sorted((RESULTS / "optimization").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not args.record and not paths:
        p.error("No optimization records yet; run python3 -m optimizer.cli first")
    target = Path(args.record) if args.record else paths[0]
    record = json.loads(target.read_text(encoding="utf-8"))
    sizes = tuple(int(v) for v in args.sizes.split(","))
    doc = evaluate(
        record,
        sizes,
        repeats=args.repeats,
        interleaved=args.interleaved,
        iterations=args.iterations,
        warmups=args.warmups,
        dist=args.dist,
        seed=args.seed,
        flush_l2=args.flush_l2,
    )
    output = RESULTS / "evaluation" / f"{record['id']}-{args.tag}.json"
    save_atomic(output, doc)
    for item in doc["evaluations"]:
        ci_t = item.get("speedup_vs_tiled_ci95")
        ci_b = item.get("speedup_vs_cublas_ci95")
        if ci_t and ci_b:
            print(
                f"N={item['size']:4d}  median={item['median_ms']:8.4f} ms ({item['gflops']:6.1f} GF/s) | "
                f"vs tiled={ci_t['point']:.2f}x [{ci_t['ci95_low']:.2f}, {ci_t['ci95_high']:.2f}] | "
                f"vs cuBLAS={ci_b['point']:.3f}x [{ci_b['ci95_low']:.3f}, {ci_b['ci95_high']:.3f}] | "
                f"cpu_fp64_err={item.get('cpu_fp64_max_abs_error', 0):.2e}"
            )
        else:
            print(
                f"N={item['size']:4d}  median={item['median_ms']:.6f} ms; "
                f"vs tiled={item['speedup_vs_tiled']:.3f}x; vs cuBLAS={item['speedup_vs_cublas']:.3f}x"
            )
    print("Saved:", output)


if __name__ == "__main__":
    main()
