"""Autonomous, measurement-driven configuration search over auditable CUDA kernel families.

All candidate kernels are statically compiled in cuda/bench.cu; no untrusted or
generated CUDA source is executed. Every candidate must pass NaN-poisoned output
validation against both cuBLAS and an independent CPU FP64 spot-check reference.
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import statistics
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from backend.core import BINARY, DISTRIBUTIONS, RESULTS, gpu_telemetry

VALUES = (8, 16, 32)
REGTILE_SIZES = (64, 128)
REGTILE_BK = (8, 16)
FAMILIES = ("shared", "regtile", "all")
POLICIES = ("surrogate", "random")
ALLOWED_SIZES = (128, 256, 512, 1024, 2048)


@dataclass(frozen=True, order=True)
class Candidate:
    """A statically compiled, auditable CUDA GEMM kernel configuration.

    Supports two families:
    - family="shared":  1x1 thread-per-element shared tiling (tile, bk, unroll)
    - family="regtile": 2D register-blocked SGEMM (bm, bn, bk, vec4, dbuf)
    """
    tile: int = 16
    bk: int = 16
    unroll: bool = True
    family: str = "shared"
    bm: int = 0
    bn: int = 0
    vec4: bool = False
    dbuf: bool = False

    def __post_init__(self):
        if self.family == "shared":
            if self.tile not in VALUES or self.bk not in VALUES or type(self.unroll) is not bool:
                raise ValueError("Shared candidate is outside the verified finite search space")
        elif self.family == "regtile":
            if (
                self.bm not in REGTILE_SIZES
                or self.bn not in REGTILE_SIZES
                or self.bk not in REGTILE_BK
                or type(self.vec4) is not bool
                or type(self.dbuf) is not bool
            ):
                raise ValueError("Regtile candidate is outside the verified finite search space")
        else:
            raise ValueError(f"Unsupported kernel family: {self.family}")

    @classmethod
    def regtile(cls, bm: int, bn: int, bk: int, vec4: bool = True, dbuf: bool = True) -> "Candidate":
        return cls(tile=16, bk=bk, unroll=True, family="regtile", bm=bm, bn=bn, vec4=vec4, dbuf=dbuf)

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        fam = d.get("family", "shared")
        if fam == "regtile":
            return cls.regtile(int(d["bm"]), int(d["bn"]), int(d["bk"]), bool(d["vec4"]), bool(d["dbuf"]))
        return cls(int(d["tile"]), int(d["bk"]), bool(d["unroll"]))

    @property
    def key(self) -> str:
        if self.family == "regtile":
            return f"rt-{self.bm}x{self.bn}-k{self.bk}-v{int(self.vec4)}-d{int(self.dbuf)}"
        return f"t{self.tile}-k{self.bk}-u{int(self.unroll)}"

    def to_dict(self) -> dict:
        if self.family == "regtile":
            return {
                "family": "regtile",
                "bm": self.bm,
                "bn": self.bn,
                "bk": self.bk,
                "tm": self.bm // 16,
                "tn": self.bn // 16,
                "vec4": self.vec4,
                "dbuf": self.dbuf,
                "key": self.key,
            }
        return {
            "family": "shared",
            "tile": self.tile,
            "bk": self.bk,
            "unroll": self.unroll,
            "key": self.key,
        }


SHARED_SPACE = tuple(Candidate(t, k, u) for t in VALUES for k in VALUES for u in (False, True))
REGTILE_SPACE = tuple(
    Candidate.regtile(bm, bn, bk, v4, db)
    for bm in REGTILE_SIZES
    for bn in REGTILE_SIZES
    for bk in REGTILE_BK
    for v4 in (False, True)
    for db in (False, True)
)
ALL_SPACE = SHARED_SPACE + REGTILE_SPACE
# Backward-compatible default export for v0.2 callers/tests
SPACE = SHARED_SPACE


def get_space(family: str = "shared") -> tuple[Candidate, ...]:
    if family == "shared":
        return SHARED_SPACE
    if family == "regtile":
        return REGTILE_SPACE
    if family == "all":
        return ALL_SPACE
    raise ValueError(f"Unsupported family: {family}")


def distance(a: Candidate, b: Candidate) -> float:
    if a.family != b.family:
        return 3.0 + abs(math.log2(a.bk / b.bk))
    if a.family == "shared":
        return abs(math.log2(a.tile / b.tile)) + abs(math.log2(a.bk / b.bk)) + (0.6 if a.unroll != b.unroll else 0.0)
    return (
        abs(math.log2(a.bm / b.bm))
        + abs(math.log2(a.bn / b.bn))
        + abs(math.log2(a.bk / b.bk))
        + (0.7 if a.vec4 != b.vec4 else 0.0)
        + (0.5 if a.dbuf != b.dbuf else 0.0)
    )


def propose(
    history: list[dict],
    seed: int = 0,
    space: tuple[Candidate, ...] | None = None,
    policy: str = "surrogate",
) -> Candidate:
    """Select the next untested configuration under the requested search policy.

    - 'surrogate': inverse-distance regression on log(latency) with a bounded novelty bonus.
    - 'random': uniform random sampling without replacement (baseline for search ablation).
    """
    if policy not in POLICIES:
        raise ValueError(f"Unsupported policy: {policy}")
    candidates = space if space is not None else SPACE
    tested = {h["candidate"]["key"] for h in history}
    remaining = [c for c in candidates if c.key not in tested]
    if not remaining:
        raise ValueError("Search space exhausted")

    rng = random.Random(seed + 7919 * len(history))
    if policy == "random":
        return rng.choice(remaining)

    if not history:
        # Sensible deterministic anchor depending on the active space
        for anchor in (Candidate(16, 16, True), Candidate.regtile(64, 64, 8, True, False)):
            if anchor in remaining:
                return anchor
        return remaining[0]

    valid = [h for h in history if h.get("correct") and h.get("ms", 0) > 0]
    if not valid:
        return random.Random(seed + len(history)).choice(remaining)

    measurements = [(Candidate.from_dict(h["candidate"]), math.log(h["ms"])) for h in valid]

    def acquisition(c: Candidate) -> float:
        weights = [(1.0 / (0.35 + distance(c, p)) ** 2, y) for p, y in measurements]
        pred = sum(w * y for w, y in weights) / sum(w for w, _ in weights)
        novelty = min(distance(c, p) for p, _ in measurements)
        return pred - 0.24 * novelty + rng.uniform(-0.02, 0.02)

    return min(remaining, key=acquisition)


def bootstrap_ratio_ci(
    baseline_samples: list[float],
    candidate_samples: list[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Nonparametric paired (when lengths match) or unpaired bootstrap 95% CI for speedup = base / cand."""
    if not baseline_samples or not candidate_samples:
        return {"point": None, "ci95_low": None, "ci95_high": None, "paired": False}
    paired = len(baseline_samples) == len(candidate_samples)
    rng = random.Random(seed)
    ratios = []
    if paired:
        k = len(baseline_samples)
        pair_ratios = [b / c for b, c in zip(baseline_samples, candidate_samples) if c > 0]
        if not pair_ratios:
            return {"point": None, "ci95_low": None, "ci95_high": None, "paired": True}
        point = statistics.median(pair_ratios)
        if k == 1:
            return {"point": point, "ci95_low": point, "ci95_high": point, "paired": True}
        for _ in range(n_resamples):
            sample = [pair_ratios[rng.randrange(k)] for _ in range(k)]
            ratios.append(statistics.median(sample))
    else:
        nb, nc = len(baseline_samples), len(candidate_samples)
        point = statistics.median(baseline_samples) / statistics.median(candidate_samples)
        for _ in range(n_resamples):
            sb = statistics.median(baseline_samples[rng.randrange(nb)] for _ in range(nb))
            sc = statistics.median(candidate_samples[rng.randrange(nc)] for _ in range(nc))
            if sc > 0:
                ratios.append(sb / sc)
    ratios.sort()
    lo = ratios[int(0.025 * len(ratios))]
    hi = ratios[min(len(ratios) - 1, int(0.975 * len(ratios)))]
    return {"point": point, "ci95_low": lo, "ci95_high": hi, "paired": paired}


def _candidate_cli_args(candidate: Candidate) -> list[str]:
    if candidate.family == "regtile":
        return [
            "--family", "regtile",
            "--bm", str(candidate.bm),
            "--bn", str(candidate.bn),
            "--bk", str(candidate.bk),
            "--vec4", str(int(candidate.vec4)),
            "--dbuf", str(int(candidate.dbuf)),
        ]
    return [
        "--family", "shared",
        "--tile", str(candidate.tile),
        "--bk", str(candidate.bk),
        "--unroll", str(int(candidate.unroll)),
    ]


def _extract_candidate_record(doc: dict, candidate: Candidate, size: int) -> dict:
    if doc.get("size") != size:
        raise ValueError("Unexpected GPU benchmark size")
    matches = [r for r in doc.get("results", []) if r.get("kernel") == "candidate"]
    if len(matches) != 1:
        raise ValueError("Unexpected GPU benchmark output")
    record = matches[0]
    if not isinstance(record.get("correct"), bool) or not math.isfinite(float(record["ms"])) or float(record["ms"]) <= 0:
        raise ValueError("Invalid GPU timing or correctness result")
    if candidate.family == "shared":
        if (record.get("tile"), record.get("bk"), record.get("unroll")) != (candidate.tile, candidate.bk, candidate.unroll):
            raise ValueError("CUDA executor measured a different shared configuration")
    else:
        actual = (record.get("bm"), record.get("bn"), record.get("bk"), record.get("vec4"), record.get("dbuf"))
        expected = (candidate.bm, candidate.bn, candidate.bk, candidate.vec4, candidate.dbuf)
        if actual != expected:
            raise ValueError("CUDA executor measured a different regtile configuration")
    out = {
        "candidate": candidate.to_dict(),
        "ms": record["ms"],
        "gflops": record["gflops"],
        "correct": record["correct"],
        "max_abs_error": record["max_abs_error"],
        "max_scaled_error": record["max_scaled_error"],
    }
    for opt_key in (
        "samples_ms",
        "min_ms",
        "max_ms",
        "cpu_fp64_max_abs_error",
        "cpu_fp64_max_rel_error",
        "cpu_fp64_samples",
        "has_nonfinite",
        "num_regs",
        "shared_bytes",
        "block_threads",
        "max_active_blocks_per_sm",
        "theoretical_occupancy",
    ):
        if opt_key in record:
            out[opt_key] = record[opt_key]
    return out


def measure(
    candidate: Candidate,
    size: int,
    iterations: int,
    warmups: int,
    binary: Path = BINARY,
    runner: Callable = subprocess.run,
    dist: str = "deterministic",
    seed: int = 42,
    flush_l2: bool = False,
) -> dict:
    if not binary.is_file():
        raise FileNotFoundError(f"Missing CUDA binary: {binary}. Run docker compose build first.")
    args = [
        str(binary),
        "--candidate-only",
        "--size", str(size),
        "--iterations", str(iterations),
        "--warmups", str(warmups),
    ] + _candidate_cli_args(candidate)
    if dist != "deterministic":
        args.extend(["--dist", dist, "--seed", str(seed)])
    if flush_l2:
        args.append("--flush-l2")
    cp = runner(args, capture_output=True, text=True, timeout=180, check=True)
    doc = json.loads(cp.stdout)
    return _extract_candidate_record(doc, candidate, size)


def measure_interleaved(
    candidate: Candidate,
    size: int,
    iterations: int,
    warmups: int,
    blocks: int = 5,
    binary: Path = BINARY,
    runner: Callable = subprocess.run,
    dist: str = "deterministic",
    seed: int = 42,
    flush_l2: bool = False,
) -> dict:
    """Run an in-process randomized interleaved comparison of tiled, cuBLAS, and candidate."""
    if not binary.is_file():
        raise FileNotFoundError(f"Missing CUDA binary: {binary}. Run docker compose build first.")
    args = [
        str(binary),
        "--candidate-only",
        "--size", str(size),
        "--iterations", str(iterations),
        "--warmups", str(warmups),
        "--interleaved", str(blocks),
        "--dist", dist,
        "--seed", str(seed),
    ] + _candidate_cli_args(candidate)
    if flush_l2:
        args.append("--flush-l2")
    cp = runner(args, capture_output=True, text=True, timeout=240, check=True)
    doc = json.loads(cp.stdout)
    cand_rec = _extract_candidate_record(doc, candidate, size)
    by_name = {r["kernel"]: r for r in doc["results"]}
    if "tiled" not in by_name or "cublas" not in by_name:
        raise ValueError("Interleaved output missing baseline kernels")
    if not by_name["tiled"]["correct"] or not by_name["cublas"]["correct"]:
        raise ValueError("Baseline kernel failed correctness check during interleaved evaluation")
    return {
        "candidate": cand_rec,
        "tiled": by_name["tiled"],
        "cublas": by_name["cublas"],
        "device_props": doc.get("device_props"),
        "gpu": doc.get("gpu"),
        "compute_capability": doc.get("compute_capability"),
    }


def reference(
    size: int,
    iterations: int,
    warmups: int,
    binary: Path = BINARY,
    runner: Callable = subprocess.run,
    dist: str = "deterministic",
    seed: int = 42,
    interleaved: int = 0,
    flush_l2: bool = False,
) -> dict:
    args = [
        str(binary),
        "--size", str(size),
        "--iterations", str(iterations),
        "--warmups", str(warmups),
    ]
    if dist != "deterministic":
        args.extend(["--dist", dist, "--seed", str(seed)])
    if interleaved > 0:
        args.extend(["--interleaved", str(interleaved)])
    if flush_l2:
        args.append("--flush-l2")
    cp = runner(args, capture_output=True, text=True, timeout=240, check=True)
    doc = json.loads(cp.stdout)
    baseline = {r["kernel"]: r for r in doc["results"]}
    if doc.get("size") != size or set(baseline) != {"naive", "tiled", "cublas"} or not all(r["correct"] for r in baseline.values()):
        raise ValueError("Baseline correctness check failed")
    return {
        "gpu": doc["gpu"],
        "compute_capability": doc["compute_capability"],
        "device_props": doc.get("device_props"),
        "kernels": baseline,
    }


def save_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        temporary = Path(f.name)
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def optimize(
    *,
    size: int = 512,
    budget: int = 12,
    iterations: int = 30,
    warmups: int = 5,
    seed: int = 42,
    confirmations: int = 3,
    family: str = "shared",
    policy: str = "surrogate",
    dist: str = "deterministic",
    interleaved: int = 0,
    flush_l2: bool = False,
    binary: Path = BINARY,
    output_dir=None,
    progress=None,
    evaluator=None,
    baseliner=None,
) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"dist must be one of {DISTRIBUTIONS}")
    space = get_space(family)
    if type(size) is not int or not 16 <= size <= 4096:
        raise ValueError("size must be an integer in [16, 4096]")
    if size not in ALLOWED_SIZES and evaluator is None and not binary.is_file():
        raise ValueError(f"size must be one of {ALLOWED_SIZES}")
    if type(size) is not int or size not in ALLOWED_SIZES:
        # Keep strict API/search validation on standard power-of-two sizes unless explicitly evaluated via evaluate.py
        raise ValueError("size must be one of 128,256,512,1024,2048")
    if type(budget) is not int or not 1 <= budget <= len(space):
        raise ValueError(f"budget must be between 1 and {len(space)}")
    if type(iterations) is not int or not 1 <= iterations <= 300:
        raise ValueError("iterations out of range")
    if type(warmups) is not int or not 0 <= warmups <= 50:
        raise ValueError("warmups out of range")
    if type(confirmations) is not int or not 1 <= confirmations <= 15:
        raise ValueError("confirmations out of range")
    if type(interleaved) is not int or not 0 <= interleaved <= 25:
        raise ValueError("interleaved out of range")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed out of range")

    telemetry_before = gpu_telemetry() if evaluator is None else None
    base_fn = baseliner or (lambda: reference(size, iterations, warmups, binary, dist=dist, seed=seed, flush_l2=flush_l2))
    eval_fn = evaluator or (lambda c: measure(c, size, iterations, warmups, binary, dist=dist, seed=seed, flush_l2=flush_l2))
    baseline = base_fn()

    run_id = uuid.uuid4().hex[:12]
    records = []
    for i in range(budget):
        candidate = propose(records, seed, space=space, policy=policy)
        try:
            item = eval_fn(candidate)
            if item["candidate"]["key"] != candidate.key or type(item["correct"]) is not bool:
                raise ValueError("Invalid evaluator response")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, KeyError, OSError) as ex:
            item = {
                "candidate": candidate.to_dict(),
                "correct": False,
                "error": f"{type(ex).__name__}: {str(ex)[:300]}",
            }
        item["trial"] = i + 1
        records.append(item)
        if progress:
            progress(i + 1, budget, item)

    valid = sorted((r for r in records if r.get("correct") and r.get("ms", 0) > 0), key=lambda r: r["ms"])
    finalists = []
    for trial in valid[: min(3, len(valid))]:
        c = Candidate.from_dict(trial["candidate"])
        if interleaved > 0 and evaluator is None:
            inter = measure_interleaved(
                c, size, iterations=iterations, warmups=warmups, blocks=interleaved,
                binary=binary, dist=dist, seed=seed, flush_l2=flush_l2,
            )
            cand_res = inter["candidate"]
            if cand_res["correct"]:
                samples = [float(x) for x in cand_res["samples_ms"]]
                tiled_samples = [float(x) for x in inter["tiled"]["samples_ms"]]
                cublas_samples = [float(x) for x in inter["cublas"]["samples_ms"]]
                ci_tiled = bootstrap_ratio_ci(tiled_samples, samples, seed=seed)
                ci_cublas = bootstrap_ratio_ci(cublas_samples, samples, seed=seed + 1)
                finalists.append({
                    "candidate": trial["candidate"],
                    "samples_ms": samples,
                    "median_ms": statistics.median(samples),
                    "min_ms": min(samples),
                    "max_ms": max(samples),
                    "gflops": 2.0 * (size ** 3) / (statistics.median(samples) * 1e6),
                    "interleaved_blocks": interleaved,
                    "paired_tiled_ms": tiled_samples,
                    "paired_cublas_ms": cublas_samples,
                    "speedup_vs_tiled_ci95": ci_tiled,
                    "speedup_vs_cublas_ci95": ci_cublas,
                    "num_regs": cand_res.get("num_regs"),
                    "shared_bytes": cand_res.get("shared_bytes"),
                    "theoretical_occupancy": cand_res.get("theoretical_occupancy"),
                })
        else:
            samples = []
            for _ in range(confirmations):
                r = eval_fn(c)
                if not r["correct"]:
                    samples = []
                    break
                samples.append(float(r["ms"]))
            if samples:
                med = statistics.median(samples)
                finalists.append({
                    "candidate": trial["candidate"],
                    "samples_ms": samples,
                    "median_ms": med,
                    "min_ms": min(samples),
                    "max_ms": max(samples),
                    "gflops": 2.0 * (size ** 3) / (med * 1e6),
                    "num_regs": trial.get("num_regs"),
                    "shared_bytes": trial.get("shared_bytes"),
                    "theoretical_occupancy": trial.get("theoretical_occupancy"),
                })

    finalists.sort(key=lambda x: x["median_ms"])
    winner = finalists[0] if finalists else None
    telemetry_after = gpu_telemetry() if evaluator is None else None

    if winner and "speedup_vs_tiled_ci95" in winner:
        speedup_vs_tiled = winner["speedup_vs_tiled_ci95"]["point"]
        speedup_vs_cublas = winner["speedup_vs_cublas_ci95"]["point"]
    else:
        reference_ms = baseline["kernels"]["cublas"]["ms"]
        fixed_ms = baseline["kernels"]["tiled"]["ms"]
        speedup_vs_tiled = fixed_ms / winner["median_ms"] if winner else None
        speedup_vs_cublas = reference_ms / winner["median_ms"] if winner else None

    algo_desc = (
        "finite-space inverse-distance surrogate + novelty exploration"
        if policy == "surrogate"
        else "uniform random sampling without replacement (ablation baseline)"
    )

    doc = {
        "schema_version": 2,
        "type": "optimization",
        "id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": algo_desc,
        "family": family,
        "policy": policy,
        "dist": dist,
        "interleaved_blocks": interleaved,
        "l2_flushed": flush_l2,
        "limitations": [
            "Timing depends on GPU boost clocks, thermals, and host GPU load; results are hardware-specific",
            "Search covers a finite statically compiled FP32 SIMT family (no Tensor Cores / FP16)",
            "The selected kernel may still be slower than vendor cuBLAS",
            "No LLM-generated source, no reinforcement learning",
        ],
        "seed": seed,
        "size": size,
        "budget": budget,
        "iterations": iterations,
        "warmups": warmups,
        "confirmations": confirmations,
        "host": platform.node(),
        "gpu": baseline["gpu"],
        "compute_capability": baseline["compute_capability"],
        "device_props": baseline.get("device_props"),
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "reference": baseline["kernels"],
        "trials": records,
        "finalists": finalists,
        "winner": winner,
        "speedup_vs_tiled": speedup_vs_tiled,
        "speedup_vs_cublas": speedup_vs_cublas,
        "valid_count": len(valid),
        "search_space": len(space),
    }
    target = Path(output_dir) if output_dir is not None else RESULTS / "optimization"
    save_atomic(target / (run_id + ".json"), doc)
    return doc


def optimization_history(limit: int = 20, output_dir=None) -> list[dict]:
    root = Path(output_dir) if output_dir is not None else RESULTS / "optimization"
    if not root.exists():
        return []
    records = []
    for path in sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("type") == "optimization" and d.get("schema_version") == 2:
                records.append(d)
        except (ValueError, OSError):
            continue
    return records


def evaluation_history(limit: int = 20, output_dir=None) -> list[dict]:
    root = Path(output_dir) if output_dir is not None else RESULTS / "evaluation"
    if not root.exists():
        return []
    records = []
    for path in sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("evaluations"), list):
                records.append(d)
        except (ValueError, OSError):
            continue
    return records
