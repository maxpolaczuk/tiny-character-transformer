"""Shared model + tokenizer. Supports multiple size configs."""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "input.txt"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---- Configs -----------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    name: str
    block_size: int
    d_model: int
    n_head: int
    d_ff: int
    n_layer: int

    @property
    def ckpt(self) -> Path:
        return ROOT / f"best_{self.name}.pt"


CONFIGS: dict[str, Config] = {
    "10k":  Config(name="10k",  block_size=32,  d_model=28,  n_head=2, d_ff=56,  n_layer=1),
    "100k": Config(name="100k", block_size=128, d_model=64,  n_head=4, d_ff=256, n_layer=2),
    "1M":   Config(name="1M",   block_size=256, d_model=128, n_head=4, d_ff=512, n_layer=5),
}


# ---- Tokenizer ---------------------------------------------------------------
text = DATA_PATH.read_text()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}


def encode(s: str) -> list[int]:
    return [stoi[c] for c in s if c in stoi]


def decode(ids) -> str:
    return "".join(itos[int(i)] for i in ids)


# ---- Model -------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, idx, targets=None):
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = x @ self.tok_emb.weight.T + self.head_bias
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None and top_k < logits.size(-1):
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            yield int(nxt.item())


def load_model(size: str, device=DEVICE) -> TinyGPT:
    cfg = CONFIGS[size]
    if not cfg.ckpt.exists():
        raise FileNotFoundError(f"no checkpoint at {cfg.ckpt}. train with: python3 train.py --{size}")
    model = TinyGPT(cfg).to(device)
    state = torch.load(cfg.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model
