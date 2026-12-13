"""Phase 4 - decoder-only Transformer, written from scratch.

tokens -> embedding -> N x [attention + feed-forward] -> norm -> next-token logits

Pre-norm blocks with RMSNorm, rotary positions (RoPE), SwiGLU feed-forward, no
biases, and one weight matrix shared by the embedding and the output layer.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

IGNORE_INDEX = -100  # target positions with this value do not count towards the loss


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    context: int = 512      # longest sequence the model can see
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024        # about 8/3 * d_model: SwiGLU has three matrices, not two
    dropout: float = 0.0
    rope_base: float = 10_000.0

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE needs an even head size (d_model / n_heads)")

    def num_params(self) -> int:
        """Parameter count worked out by hand; the tests compare it with the real model."""
        attention = 4 * self.d_model**2
        feed_forward = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model
        embedding = self.vocab_size * self.d_model  # shared with the output layer
        return embedding + self.n_layers * (attention + feed_forward + norms) + self.d_model

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: Path) -> ModelConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned gain."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        h = x.float()  # squares can overflow in fp16
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (h * self.gain).type_as(x)


def rope_table(head_dim: int, context: int, base: float) -> tuple[Tensor, Tensor]:
    """cos and sin of every rotation angle, each (context, head_dim / 2)."""
    freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(context).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate pairs of channels by an angle proportional to position.

    The dot product of two rotated vectors depends only on their distance apart,
    which is how attention learns about word order.
    """
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos.type_as(x), sin.type_as(x)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, C = x.shape
        # (B, T, 3C) -> three tensors of (B, heads, T, head_dim)
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # softmax(q @ k^T / sqrt(head_dim)) @ v with future positions masked, using
        # PyTorch's fused kernel. The tests check it against the written-out formula.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    """SwiGLU: one projection gates another, then project back."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.out = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ff_norm = RMSNorm(cfg.d_model)
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin))
        return x + self.drop(self.ff(self.ff_norm(x)))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)

        cos, sin = rope_table(cfg.d_model // cfg.n_heads, cfg.context, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)  # recomputed, so not in checkpoints
        self.register_buffer("sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)
        # Two layers per block add to the same stream; shrink them so it does not grow with depth.
        for block in self.blocks:
            for layer in (block.attn.out, block.ff.out):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * self.cfg.n_layers))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def hidden(self, tokens: Tensor) -> Tensor:
        T = tokens.shape[1]
        if T > self.cfg.context:
            raise ValueError(f"sequence of {T} tokens is longer than the context ({self.cfg.context})")
        x = self.drop(self.embed(tokens))
        for block in self.blocks:
            x = block(x, self.cos[:T], self.sin[:T])
        return self.norm(x)

    def forward(self, tokens: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """tokens (B, T) -> logits (B, T, vocab), plus the mean loss if targets are given.

        `targets` is the input shifted left by one: targets[:, t] follows tokens[:, t].
        """
        logits = F.linear(self.hidden(tokens), self.embed.weight)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        tokens: Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        stop_id: int | None = None,
    ) -> Tensor:
        """Continue `tokens` (B, T). temperature=0 always picks the likeliest token."""
        was_training = self.training
        self.eval()
        done = torch.zeros(len(tokens), dtype=torch.bool, device=tokens.device)
        for _ in range(max_new_tokens):
            last = self.hidden(tokens[:, -self.cfg.context:])[:, -1]
            logits = F.linear(last, self.embed.weight).float()
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, -math.inf)
                nxt = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
            if stop_id is not None:
                nxt = nxt.masked_fill(done, stop_id)  # finished rows are padded with stop_id
                done |= nxt == stop_id
            tokens = torch.cat((tokens, nxt[:, None]), dim=1)
            if stop_id is not None and done.all():
                break
        self.train(was_training)
        return tokens
