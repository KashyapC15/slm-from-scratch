"""Phase 5 - pretraining.

Two steps: `tokenize_dataset()` turns the text shards into flat files of token
ids, then `pretrain()` trains on random windows of them.

Colab sessions die without warning, so a run must be able to stop anywhere:
  * Batches depend only on (seed, step), so a resumed run sees the same data.
  * Checkpoints alternate between two files. If a session dies while one is being
    written, the other is still good. Files are overwritten in place, because
    deleting files on Drive fills its trash, which counts against the quota.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from slm.data import iter_texts, load_stats
from slm.model import GPT, ModelConfig
from slm.tokenizer import Tokenizer

TOKENS_META = "meta.json"
SLOTS = ("ckpt-a.pt", "ckpt-b.pt")
BEST = "best.pt"


# --- token files ------------------------------------------------------------

def tokenizer_id(tok: Tokenizer) -> str:
    """Short fingerprint of the vocabulary, stored with token files and checkpoints."""
    key = json.dumps([tok.pattern, tok.merges, list(tok.special)])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def tokenize_dataset(data_dir: Path, tok: Tokenizer, out_dir: Path, scratch_dir: Path) -> dict:
    """Write {split}.bin: every story as uint16 ids, each followed by <|endoftext|>.

    Returns the metadata. Does nothing if the files already match this dataset
    and tokenizer.
    """
    if tok.vocab_size > 2**16:
        raise ValueError("token ids do not fit in uint16")
    data_dir, out_dir, scratch_dir = Path(data_dir), Path(out_dir), Path(scratch_dir)
    meta_path = out_dir / TOKENS_META
    source = {"tokenizer": tokenizer_id(tok), "dataset": load_stats(data_dir)}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sizes_ok = all(
            (out_dir / f"{split}.bin").exists() and (out_dir / f"{split}.bin").stat().st_size == 2 * n
            for split, n in meta["tokens"].items()
        )
        if meta["source"] == source and sizes_ok:
            return meta

    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("val", "train"):
        local = scratch_dir / f"{split}.bin"
        counts[split] = 0
        with open(local, "wb") as f:
            for text in iter_texts(data_dir, split):
                ids = tok.encode(text)
                ids.append(tok.eot_id)
                np.asarray(ids, dtype=np.uint16).tofile(f)
                counts[split] += len(ids)
        shutil.copyfile(local, out_dir / f"{split}.bin")
    meta = {"source": source, "tokens": counts}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_tokens(token_dir: Path, scratch_dir: Path) -> dict[str, np.ndarray]:
    """Copy token files to fast local disk if needed, then read them into memory."""
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in ("train", "val"):
        src, local = Path(token_dir) / f"{split}.bin", scratch_dir / f"{split}.bin"
        if not local.exists() or local.stat().st_size != src.stat().st_size:
            shutil.copyfile(src, local)
        out[split] = np.fromfile(local, dtype=np.uint16)
    return out


# --- config -----------------------------------------------------------------

@dataclass(frozen=True)
class TrainConfig:
    max_steps: int = 12_000
    batch_size: int = 64       # sequences per optimizer step
    micro_batch: int = 32      # sequences on the GPU at once; lower it if memory runs out
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 500      # validate and save a checkpoint
    eval_batches: int = 25     # micro-batches of val data per evaluation
    log_every: int = 50
    seed: int = 1337

    def __post_init__(self):
        if self.batch_size % self.micro_batch:
            raise ValueError("batch_size must be divisible by micro_batch")

    @classmethod
    def from_json(cls, path: Path) -> TrainConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


# Settings that may change between sessions without changing what is being trained.
_FREE_SETTINGS = {"micro_batch", "eval_batches", "eval_every", "log_every"}


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


# --- batches ----------------------------------------------------------------

def _windows(data: np.ndarray, starts: np.ndarray, context: int, device: torch.device) -> tuple[Tensor, Tensor]:
    rows = torch.from_numpy(np.stack([data[s : s + context + 1] for s in starts]).astype(np.int64))
    if device.type == "cuda":
        rows = rows.pin_memory().to(device, non_blocking=True)
    return rows[:, :-1], rows[:, 1:]


def train_batch(data: np.ndarray, step: int, cfg: TrainConfig, context: int, device) -> tuple[Tensor, Tensor]:
    """The batch for `step`: random windows that depend only on the seed and step."""
    rng = np.random.default_rng((cfg.seed, step))
    return _windows(data, rng.integers(0, len(data) - context, cfg.batch_size), context, device)


def val_batches(data: np.ndarray, cfg: TrainConfig, context: int, device) -> Iterator[tuple[Tensor, Tensor]]:
    """The same evenly spaced windows every time, so val losses are comparable."""
    n = min(cfg.eval_batches * cfg.micro_batch, (len(data) - 1) // context)
    starts = np.linspace(0, len(data) - context - 1, n).astype(np.int64)
    for i in range(0, n, cfg.micro_batch):
        yield _windows(data, starts[i : i + cfg.micro_batch], context, device)


def _autocast(device: torch.device, dtype: torch.dtype):
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate_loss(model: GPT, data: np.ndarray, cfg: TrainConfig, device, dtype) -> float:
    was_training = model.training
    model.eval()
    total, rows = 0.0, 0
    for x, y in val_batches(data, cfg, model.cfg.context, device):
        with _autocast(device, dtype):
            total += model(x, y)[1].item() * len(x)
        rows += len(x)
    model.train(was_training)
    return total / rows


# --- checkpoints ------------------------------------------------------------

def _save(obj: dict, dest: Path, scratch_dir: Path) -> None:
    """Write locally first, so only a plain copy touches Drive."""
    local = Path(scratch_dir) / f"_{dest.name}"
    torch.save(obj, local)
    shutil.copyfile(local, dest)


def _read(path: Path) -> dict | None:
    """A checkpoint, or None if the file is missing or was cut off."""
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # a truncated file can fail in many different ways
        print(f"ignoring unreadable checkpoint {path.name}: {type(e).__name__}")
        return None


def latest_checkpoint(ckpt_dir: Path) -> tuple[dict | None, str]:
    """The newest readable checkpoint, and the slot that should be overwritten next."""
    found = {slot: _read(Path(ckpt_dir) / slot) for slot in SLOTS}
    steps = {slot: ck["step"] if ck else -1 for slot, ck in found.items()}
    newest = max(SLOTS, key=steps.get)
    oldest = next(s for s in SLOTS if s != newest)
    return (found[newest], oldest) if found[newest] else (None, SLOTS[0])


def load_model(path: Path, device: torch.device | str = "cpu") -> GPT:
    """Load a trained model (best.pt or a full checkpoint) for inference or fine-tuning."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


# --- training ---------------------------------------------------------------

def _optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    # Weight decay is for matrices only; it would just pull the norm gains towards zero.
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    gains = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": matrices, "weight_decay": cfg.weight_decay}, {"params": gains, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


def _check_same_run(ck: dict, model_cfg: ModelConfig, cfg: TrainConfig, tok_id: str) -> None:
    old = {k: v for k, v in ck["train_config"].items() if k not in _FREE_SETTINGS}
    new = {k: v for k, v in asdict(cfg).items() if k not in _FREE_SETTINGS}
    if ck["model_config"] != model_cfg.to_dict() or old != new or ck["tokenizer"] != tok_id:
        raise ValueError(
            "the saved checkpoint belongs to a run with different settings or a different "
            "tokenizer; use a new checkpoint folder to start another run"
        )


def pretrain(
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    tokens: dict[str, np.ndarray],
    tok_id: str,
    ckpt_dir: Path,
    scratch_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    stop_at: int | None = None,
) -> dict:
    """Train to cfg.max_steps, resuming from ckpt_dir if a checkpoint is there.

    Stopping the cell is safe: it loses only the steps since the last checkpoint.
    `stop_at` ends the session early at that step. Returns {"step", "best_val", "history", "resumes"}.
    """
    ckpt_dir, scratch_dir = Path(ckpt_dir), Path(scratch_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    model = GPT(model_cfg).to(device)
    opt = _optimizer(model, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and dtype == torch.float16)
    state = {"step": 0, "best_val": math.inf, "history": [], "resumes": []}

    ck, slot = latest_checkpoint(ckpt_dir)
    if ck is not None:
        _check_same_run(ck, model_cfg, cfg, tok_id)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler.is_enabled() and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        state = {k: ck[k] for k in state}
        if state["step"] < cfg.max_steps:
            state["resumes"].append(state["step"])
        print(f"resuming from step {state['step']:,}")
    del ck

    def common() -> dict:
        return {"model": model.state_dict(), "model_config": model_cfg.to_dict(), "tokenizer": tok_id, "step": state["step"]}

    def save() -> None:
        nonlocal slot
        full = {**common(), **state, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "train_config": asdict(cfg)}
        _save(full, ckpt_dir / slot, scratch_dir)
        slot = next(s for s in SLOTS if s != slot)

    def validate(train_loss: float | None) -> None:
        val = evaluate_loss(model, tokens["val"], cfg, device, dtype)
        state["history"].append({"step": state["step"], "train": train_loss, "val": val})
        print(f"step {state['step']:>6,}  val loss {val:.4f}", flush=True)
        if val < state["best_val"]:
            state["best_val"] = val
            if state["step"]:
                _save({**common(), "val_loss": val}, ckpt_dir / BEST, scratch_dir)

    last = min(cfg.max_steps, stop_at if stop_at is not None else cfg.max_steps)
    if state["step"] == 0 and last > 0:
        validate(None)

    model.train()
    accum = cfg.batch_size // cfg.micro_batch
    running = torch.zeros((), device=device)  # summed on the GPU to avoid waiting for it
    since_eval, count = 0.0, 0
    t0, t_steps = time.time(), 0
    saved_step = state["step"]
    try:
        while state["step"] < last:
            step = state["step"]
            for group in opt.param_groups:
                group["lr"] = lr_at(step, cfg)
            x, y = train_batch(tokens["train"], step, cfg, model_cfg.context, device)
            for xb, yb in zip(x.split(cfg.micro_batch), y.split(cfg.micro_batch)):
                with _autocast(device, dtype):
                    loss = model(xb, yb)[1] / accum
                scaler.scale(loss).backward()
                running += loss.detach()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            state["step"] = step = step + 1
            t_steps += 1

            at_eval = step % cfg.eval_every == 0 or step == cfg.max_steps
            if step % cfg.log_every == 0 or at_eval:
                total = running.item()
                if not math.isfinite(total):
                    raise FloatingPointError(f"loss became {total} near step {step}; the last checkpoint is still good")
                since_eval, count = since_eval + total, count + t_steps
                rate = t_steps / (time.time() - t0)
                print(
                    f"step {step:>6,}/{cfg.max_steps:,}  loss {total / t_steps:.4f}  lr {lr_at(step - 1, cfg):.1e}  "
                    f"{rate * cfg.batch_size * model_cfg.context:,.0f} tok/s  {(last - step) / rate / 60:.0f} min left",
                    flush=True,
                )
                running.zero_()
                if at_eval:
                    validate(since_eval / count)
                    save()
                    saved_step, since_eval, count = step, 0.0, 0
                t0, t_steps = time.time(), 0
    except KeyboardInterrupt:
        # The interrupt can land inside a step, when the weights may be half updated.
        # The last checkpoint is always consistent, so fall back to that.
        print(f"\ninterrupted; run the cell again to continue from step {saved_step:,}")
        raise
    if state["step"] > saved_step:
        save()
    return state


def plot_losses(history: list[dict], path: Path | None = None):
    """Train and val loss against step."""
    import matplotlib.pyplot as plt

    ink, muted = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
    ends = []
    for key, label, color in (("train", "Train", "#f47230"), ("val", "Validation", "#257de0")):
        points = [(h["step"], h[key]) for h in history if h["step"] and h[key] is not None]
        if points:
            ax.plot(*zip(*points), color=color, linewidth=2, label=label)
            ends.append((points[-1][1], points[-1][0], label))
    for i, (y, x, label) in enumerate(sorted(ends)):  # lower line labelled below, upper above
        ax.annotate(f"{label} {y:.2f}", (x, y), xytext=(8, 9 if i else -9), textcoords="offset points",
                    va="center", color=ink, fontsize=10)
    ax.set_title("Pretraining loss", loc="left", color=ink)
    ax.set_xlabel("Step", color=muted)
    ax.set_ylabel("Cross-entropy loss", color=muted)
    ax.tick_params(colors=muted, length=0)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.margins(x=0.02)
    ax.legend(frameon=False, labelcolor=ink)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
