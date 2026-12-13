"""Phase 1 - runtime setup.

One call, `setup()`, gives every notebook the same starting state:
Drive mounted, project folders created, seeds fixed, device and dtype chosen.

Storage rule for this project:
  * Drive  (durable, slow)  -> raw/processed datasets, tokenizer, checkpoints, logs
  * /content (fast, wiped when the session ends) -> working copies read during training
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

PROJECT = "slm-project"
SUBDIRS = ("data/raw", "data/processed", "tokenizer", "checkpoints", "logs")


@dataclass(frozen=True)
class Runtime:
    in_colab: bool
    root: Path        # durable project folder (Drive on Colab)
    scratch: Path     # fast local disk
    device: torch.device
    dtype: torch.dtype  # autocast dtype for training

    def path(self, name: str) -> Path:
        """Durable sub-folder, e.g. rt.path("checkpoints")."""
        return self.root / name


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def pick_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        # T4 only emulates bf16 (slow) -> fp16 + GradScaler. A100/L4 -> native bf16.
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if native_bf16 else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda"), dtype
    return torch.device("cpu"), torch.float32


def setup(seed: int = 1337, mount_drive: bool = True, verbose: bool = True) -> Runtime:
    colab = in_colab()
    if colab:
        if mount_drive:
            from google.colab import drive
            drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive") / PROJECT
        scratch = Path("/content/work")
    else:
        root = Path.cwd() / "artifacts"
        scratch = Path.cwd() / ".scratch"

    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    device, dtype = pick_device_and_dtype()
    rt = Runtime(colab, root, scratch, device, dtype)
    if verbose:
        report(rt)
    return rt


def report(rt: Runtime) -> None:
    print(f"colab      : {rt.in_colab}")
    print(f"torch      : {torch.__version__}")
    print(f"device     : {rt.device}", end="")
    if rt.device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"  ({props.name}, {props.total_memory / 2**30:.1f} GiB)")
    else:
        print("  <- no GPU: Runtime > Change runtime type > T4 GPU")
    print(f"amp dtype  : {rt.dtype}")
    print(f"durable    : {rt.root}")
    print(f"scratch    : {rt.scratch}")
