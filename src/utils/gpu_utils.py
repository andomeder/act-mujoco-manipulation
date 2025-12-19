"""GPU detection and configuration utilities for multi-vendor support."""

import logging
import subprocess
import sys

import torch

logger = logging.getLogger(__name__)


def detect_gpu_vendor() -> str:
    """Detect the primary GPU vendor."""
    try:
        if torch.cuda.is_available():
            return "nvidia"

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "intel"

        if hasattr(torch, "hip") and torch.hip.is_available():
            return "amd"

        # Fallback: check via lspci
        result = subprocess.run(["lspci", "-nn"], capture_output=True, text=True)
        if "NVIDIA" in result.stdout:
            return "nvidia"
        elif "AMD" in result.stdout and "Radeon" in result.stdout:
            return "amd"
        elif "Intel" in result.stdout and (
            "Arc" in result.stdout or "Xe" in result.stdout
        ):
            return "intel"

    except Exception as e:
        logger.warning(f"GPU detection failed: {e}")

    return "cpu"


def get_device() -> torch.device:
    """Get the appropriate torch device."""
    vendor = detect_gpu_vendor()

    if vendor == "nvidia" and torch.cuda.is_available():
        return torch.device("cuda")
    elif vendor == "intel" and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    elif vendor == "amd" and hasattr(torch, "hip"):
        return torch.device("hip")
    else:
        return torch.device("cpu")


def install_gpu_dependencies():
    """Install GPU-specific dependencies based on detected hardware."""
    vendor = detect_gpu_vendor()

    if vendor == "nvidia":
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements/nvidia.txt"]
        )
    elif vendor == "intel":
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements/intel.txt"]
        )
    elif vendor == "amd":
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements/amd.txt"]
        )

    print(f"✓ Installed dependencies for {vendor.upper()} GPU")


def build_docker_image():
    """Build appropriate Docker image based on GPU."""
    vendor = detect_gpu_vendor()
    dockerfile = f"docker/Dockerfile.{vendor}"

    cmd = ["docker", "build", "-f", dockerfile, "-t", f"vla-robotics:{vendor}", "."]

    subprocess.run(cmd, check=True)
    print(f"✓ Built Docker image for {vendor.upper()} GPU")


def display_gpu_info():
    """Display comprehensive GPU information."""
    vendor = detect_gpu_vendor()
    device = get_device()

    print("🔍 GPU Information:")
    print(f"   Vendor: {vendor.upper()}")
    print(f"   Device: {device}")

    if vendor == "nvidia":
        print(f"   CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA Version: {torch.version.cuda}")  # type: ignore
            print(f"   GPU Count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"   GPU {i}: {props.name} ({props.total_memory / 1e9:.1f}GB)")

    elif vendor == "intel":
        print(f"   Intel XPU Available: {torch.xpu.is_available()}")
        if torch.xpu.is_available():
            # print(f"   XPU Version: {torch.xpu.version()}") # type: ignore
            print(f"   XPU Count: {torch.xpu.device_count()}")
            for i in range(torch.xpu.device_count()):
                props = torch.xpu.get_device_properties(i)
                print(f"   XPU {i}: {props.name} ({props.total_memory / 1e9:.1f}GB)")

    elif vendor == "amd":
        if hasattr(torch, "hip"):
            print(f"   ROCm/HIP Available: {torch.hip.is_available()}")


def detect_and_configure_gpu():
    """Auto-detect and configure GPU settings."""
    vendor = detect_gpu_vendor()
    device = get_device()

    import os

    if vendor == "nvidia":
        os.environ["GPU_TYPE"] = "nvidia"
        os.environ["TORCH_DEVICE"] = "cuda"
    elif vendor == "intel":
        os.environ["GPU_TYPE"] = "intel-arc"
        os.environ["TORCH_DEVICE"] = "xpu"
    elif vendor == "amd":
        os.environ["GPU_TYPE"] = "amd-mi50"
        os.environ["TORCH_DEVICE"] = "hip"
    else:
        os.environ["GPU_TYPE"] = "cpu"
        os.environ["TORCH_DEVICE"] = "cpu"

    print(f"✓ Configured for {vendor.upper()} GPU")
    return vendor, device
