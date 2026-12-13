"""Inference efficiency benchmarking (latency, FPS, and peak VRAM/RAM)."""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.models.detectors import SUPPORTED_MODELS, build_detector

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def benchmark_inference(
    model_name: str,
    device: str = "cpu",
    frames_per_video: int = 16,
    input_size: int = 224,
    warmup_runs: int = 10,
    measure_runs: int = 50,
    pretrained: bool = False,
) -> Dict[str, Any]:
    """Measure ms/frame, ms/video, FPS, peak VRAM, and peak Python RAM allocation."""
    if torch is None:
        raise ImportError(
            "PyTorch is required to run inference benchmarks. "
            "Install dependencies from requirements.txt."
        )

    target_device = torch.device(
        device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    model = build_detector(model_name=model_name, pretrained=pretrained).to(target_device)
    model.eval()

    sample = torch.randn(1, 3, input_size, input_size, device=target_device)

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.predict_proba(sample)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
            torch.cuda.reset_peak_memory_stats(target_device)

        tracemalloc.start()
        latencies_sec: List[float] = []
        for _ in range(measure_runs):
            t0 = time.perf_counter()
            _ = model.predict_proba(sample)
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            latencies_sec.append(time.perf_counter() - t0)
        _, peak_ram_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    mean_sec_per_frame = float(np.mean(latencies_sec))
    ms_per_frame = mean_sec_per_frame * 1000.0
    ms_per_video = ms_per_frame * frames_per_video
    fps = 1.0 / mean_sec_per_frame if mean_sec_per_frame > 0 else float("inf")

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
        if target_device.type == "cuda"
        else 0.0
    )

    return {
        "model": model_name,
        "device": str(target_device),
        "frames_per_video": frames_per_video,
        "warmup_runs": warmup_runs,
        "measure_runs": measure_runs,
        "ms_per_frame": round(ms_per_frame, 4),
        "ms_per_video": round(ms_per_video, 4),
        "fps": round(fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 4),
        "peak_traced_ram_mb": round(peak_ram_bytes / (1024**2), 4),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for inference benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark detector inference efficiency.")
    parser.add_argument(
        "--model",
        type=str,
        default="mesonet",
        choices=list(SUPPORTED_MODELS),
        help="Detector architecture to benchmark.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Target device (cpu/cuda).")
    parser.add_argument("--frames-per-video", type=int, default=16, help="Frames per video.")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-up iterations.")
    parser.add_argument("--runs", type=int, default=50, help="Measured iterations.")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    stats = benchmark_inference(
        model_name=args.model,
        device=args.device,
        frames_per_video=args.frames_per_video,
        warmup_runs=args.warmup,
        measure_runs=args.runs,
    )
    print(json.dumps(stats, indent=2))
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
