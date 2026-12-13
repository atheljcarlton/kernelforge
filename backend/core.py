"""GPU experiment execution, hardware telemetry, and immutable result storage."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("KERNELFORGE_RESULTS", ROOT / "results"))
BINARY = Path(os.environ.get("KERNELFORGE_BINARY", ROOT / "build" / "kernelbench"))
PRESETS = {
    "quick": (128, 256, 512),
    "standard": (128, 256, 512, 1024),
    "large": (256, 512, 1024, 2048),
}
DISTRIBUTIONS = ("deterministic", "uniform", "normal", "adversarial")
_lock = threading.Lock()


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def gpu_telemetry() -> dict | None:
    """Capture a point-in-time GPU clock/thermal/utilization snapshot via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    fields = (
        "name",
        "driver_version",
        "pstate",
        "clocks.current.graphics",
        "clocks.current.memory",
        "clocks.max.graphics",
        "temperature.gpu",
        "power.draw",
        "utilization.gpu",
        "memory.used",
        "memory.total",
    )
    try:
        with subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as proc:
            out, _ = proc.communicate(timeout=5)
            if proc.returncode != 0 or not out.strip():
                return None
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        if len(parts) < len(fields):
            return None

        def num(v: str) -> float | None:
            try:
                return float(v)
            except ValueError:
                return None

        return {
            "captured_at": timestamp(),
            "name": parts[0],
            "driver_version": parts[1],
            "pstate": parts[2],
            "graphics_clock_mhz": num(parts[3]),
            "memory_clock_mhz": num(parts[4]),
            "max_graphics_clock_mhz": num(parts[5]),
            "temperature_c": num(parts[6]),
            "power_draw_w": num(parts[7]),
            "utilization_gpu_pct": num(parts[8]),
            "memory_used_mib": num(parts[9]),
            "memory_total_mib": num(parts[10]),
        }
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def execute(preset: str = "quick", iterations: int = 30, dist: str = "deterministic", interleaved: int = 0) -> dict:
    if preset not in PRESETS:
        raise ValueError("Unknown preset")
    if type(iterations) is not int or not 1 <= iterations <= 300:
        raise ValueError("Iterations must be an integer in [1, 300]")
    if dist not in DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution: {dist}")
    if type(interleaved) is not int or not 0 <= interleaved <= 20:
        raise ValueError("interleaved must be an integer in [0, 20]")
    if not BINARY.is_file():
        raise FileNotFoundError("CUDA executable not compiled. Run 'make build' or use Docker.")

    experiment_id = uuid.uuid4().hex[:12]
    telemetry_before = gpu_telemetry()
    runs = []
    for size in PRESETS[preset]:
        cmd = [str(BINARY), "--size", str(size), "--iterations", str(iterations), "--warmups", "5"]
        if dist != "deterministic":
            cmd.extend(["--dist", dist])
        if interleaved > 0:
            cmd.extend(["--interleaved", str(interleaved)])
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=True)
        record = json.loads(cp.stdout)
        if record.get("size") != size or not all("correct" in x for x in record.get("results", [])):
            raise RuntimeError("Unexpected CUDA benchmark response")
        runs.append(record)
    telemetry_after = gpu_telemetry()

    doc = {
        "id": experiment_id,
        "created_at": timestamp(),
        "preset": preset,
        "dist": dist,
        "interleaved_blocks": interleaved,
        "host": platform.node(),
        "runtime": "CUDA",
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "measurements": runs,
        "all_correct": all(x["correct"] for r in runs for x in r["results"]),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f"{experiment_id}.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=RESULTS, suffix=".tmp", delete=False) as tmp:
        json.dump(doc, tmp, indent=2)
        tmp.write("\n")
        temp_path = tmp.name
    os.chmod(temp_path, 0o644)
    os.replace(temp_path, target)
    return doc


def history(limit: int = 30) -> list[dict]:
    if not RESULTS.exists():
        return []
    output = []
    for p in sorted(RESULTS.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
        try:
            with p.open(encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict) and isinstance(obj.get("measurements"), list):
                output.append(obj)
        except (OSError, ValueError):
            continue
    return output


def environment() -> dict:
    def version(args: list[str]) -> str | None:
        if not shutil.which(args[0]):
            return None
        try:
            cp = subprocess.run(args, capture_output=True, text=True, timeout=6)
            return (cp.stdout or cp.stderr).strip().splitlines()[-1][:200] if cp.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired, IndexError):
            return None

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nvcc": version(["nvcc", "--version"]),
        "nvidia_smi": version(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
        "docker": version(["docker", "--version"]),
        "git": version(["git", "--version"]),
        "benchmark_compiled": BINARY.is_file(),
        "presets": list(PRESETS),
        "distributions": list(DISTRIBUTIONS),
        "telemetry": gpu_telemetry(),
    }
