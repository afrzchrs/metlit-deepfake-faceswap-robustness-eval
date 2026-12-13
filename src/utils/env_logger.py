"""Environment and hardware metadata logger for experiment reproducibility."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def _get_package_version(module_name: str) -> Optional[str]:
    """Return installed version string for a module, or None if unavailable."""
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, "__version__", "installed (version unknown)")
    except ImportError:
        return None


def _get_git_commit_hash() -> Optional[str]:
    """Return the current Git commit hash if inside a Git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _get_total_ram_gb() -> Optional[float]:
    """Return total system RAM in GB using OS-native APIs without extra deps."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 2)
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
    except Exception:
        return None
    return None


def _get_cuda_info() -> Dict[str, Any]:
    """Collect CUDA availability and GPU device details if PyTorch is installed."""
    try:
        import torch

        available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if available else 0
        devices = [torch.cuda.get_device_name(i) for i in range(device_count)]
        return {
            "cuda_available": available,
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": device_count,
            "devices": devices,
        }
    except ImportError:
        return {
            "cuda_available": False,
            "cuda_version": None,
            "device_count": 0,
            "devices": [],
            "note": "PyTorch not installed in current environment",
        }


def log_environment(
    output_path: Optional[str | Path] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect Python, library, hardware, CUDA, and Git metadata.

    Args:
        output_path: Optional path to write the JSON report.
        run_id: Optional experiment run identifier.

    Returns:
        Dictionary containing the collected environment metadata.
    """
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "git_commit_hash": _get_git_commit_hash(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": _get_total_ram_gb(),
        "packages": {
            "torch": _get_package_version("torch"),
            "torchvision": _get_package_version("torchvision"),
            "timm": _get_package_version("timm"),
            "cv2": _get_package_version("cv2"),
            "PIL": _get_package_version("PIL"),
            "imagehash": _get_package_version("imagehash"),
            "numpy": _get_package_version("numpy"),
            "pandas": _get_package_version("pandas"),
            "sklearn": _get_package_version("sklearn"),
            "scipy": _get_package_version("scipy"),
        },
        "cuda": _get_cuda_info(),
    }

    print(json.dumps(info, indent=2))

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    return info


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for environment logging."""
    parser = argparse.ArgumentParser(
        description="Log Python, ML library, CUDA, hardware, and Git commit metadata."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON file path to save environment metadata.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional experiment run_id to attach to the log.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    log_environment(output_path=args.output, run_id=args.run_id)


if __name__ == "__main__":
    main()
