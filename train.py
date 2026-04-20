"""Train a char-level transformer on Tiny Shakespeare via Apple MPS.

Usage:  python3 train.py --10k    # tiny (~9k params)
        python3 train.py --100k   # medium (~112k params)
"""

import argparse
import math
import time

import torch

from model import CONFIGS, DEVICE, TinyGPT, decode, encode, text, vocab_size


# ---- CLI ---------------------------------------------------------------------
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--10k",  dest="size", action="store_const", const="10k")
group.add_argument("--100k", dest="size", action="store_const", const="100k")
group.add_argument("--1M",   dest="size", action="store_const", const="1M")
args = parser.parse_args()
cfg = CONFIGS[args.size]

# ---- Training hyperparameters (shared) --------------------------------------
# LR is per-size: smaller model tolerates a higher LR cleanly.
LR_BY_SIZE = {"10k": 3e-3, "100k": 1e-3, "1M": 5e-4}

BATCH_SIZE = 64
LR         = LR_BY_SIZE[cfg.name]
MIN_LR     = LR / 10
WARMUP     = 200
STEPS      = 100_000      # upper bound; early-stop usually fires first
EVAL_EVERY = 500
EVAL_ITERS = 100
PATIENCE   = 20
SEED       = 1337

torch.manual_seed(SEED)

# ---- Data --------------------------------------------------------------------
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split: str):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.block_size - 1, (BATCH_SIZE,))
    x = torch.stack([d[i : i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


# ---- Model -------------------------------------------------------------------
model = TinyGPT(cfg).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(
    f"config={cfg.name}  vocab={vocab_size}  device={DEVICE}  params={n_params:,}  "
    f"block={cfg.block_size}  d_model={cfg.d_model}  n_layer={cfg.n_layer}  lr={LR}"
)


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


opt = torch.optim.AdamW(model.parameters(), lr=LR)


def lr_at(step: int) -> float:
    if step < WARMUP:
        return LR * step / WARMUP
    progress = min(1.0, (step - WARMUP) / max(1, STEPS - WARMUP))
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * progress))


best_val = float("inf")
best_state = None
best_step = 0
no_improve = 0
t0 = time.time()
for step in range(1, STEPS + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)

    if step % EVAL_EVERY == 0 or step == 1:
        l = estimate_loss()
        dt = time.time() - t0
        marker = ""
        if l["val"] < best_val - 1e-4:
            best_val = l["val"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_step = step
            no_improve = 0
            marker = "  *"
        else:
            no_improve += 1
        bpc = l["val"] / math.log(2)   # val loss is nats/char → bits/char
        print(
            f"step {step:6d} | lr {lr_at(step):.2e} | train {l['train']:.4f} | "
            f"val {l['val']:.4f} ({bpc:.3f} bpc) | {dt:6.1f}s{marker}"
        )
        if no_improve >= PATIENCE:
            print(f"early stop: no val improvement for {PATIENCE} evals")
            break

    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

if best_state is not None:
    model.load_state_dict(best_state)
    torch.save(best_state, cfg.ckpt)
    best_bpc = best_val / math.log(2)
    print(
        f"\nbest checkpoint step {best_step} | val {best_val:.4f} ({best_bpc:.3f} bpc) "
        f"→ {cfg.ckpt.name}"
    )

# ---- Sample ------------------------------------------------------------------
print("\n----- sample -----")
ctx = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
tokens = [int(ctx[0, 0].item())]
for tok in model.generate(ctx, max_new_tokens=500):
    tokens.append(tok)
print(decode(tokens))
