"""Interactive sampler. Type a prefix, watch Shakespeare(-ish) stream out.

Usage:  python3 generate.py --10k
        python3 generate.py --100k    (default)
        python3 generate.py --1M

REPL commands:
  :q                quit
  :n <int>          set max new tokens (default 400)
  :t <float>        set sampling temperature (default 1.0)
  :k <int|-1>       set top-k (-1 disables, default -1)
  :seed <int>       set RNG seed for reproducible rolls
  :                 (no text) show current settings
"""

import argparse
import sys

import torch

from model import CONFIGS, DEVICE, itos, load_model, stoi


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--10k",  dest="size", action="store_const", const="10k")
    group.add_argument("--100k", dest="size", action="store_const", const="100k")
    group.add_argument("--1M",   dest="size", action="store_const", const="1M")
    parser.set_defaults(size="100k")
    args = parser.parse_args()

    try:
        model = load_model(args.size)
    except FileNotFoundError as e:
        sys.exit(str(e))

    cfg = CONFIGS[args.size]
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {cfg.ckpt.name}  device={DEVICE}  params={n_params:,}  block={cfg.block_size}")
    print("type a prefix and hit enter. :q to quit, :? for help.\n")

    max_new = 400
    temperature = 1.0
    top_k: int | None = None

    while True:
        try:
            line = input("prompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if line.startswith(":"):
            cmd, *rest = line[1:].split(maxsplit=1)
            arg = rest[0] if rest else ""
            if cmd in ("q", "quit", "exit"):
                return
            if cmd in ("?", "h", "help"):
                print(__doc__)
                continue
            if cmd == "n":
                max_new = int(arg); print(f"max_new_tokens = {max_new}"); continue
            if cmd == "t":
                temperature = float(arg); print(f"temperature = {temperature}"); continue
            if cmd == "k":
                v = int(arg); top_k = None if v <= 0 else v; print(f"top_k = {top_k}"); continue
            if cmd == "seed":
                torch.manual_seed(int(arg)); print(f"seed = {arg}"); continue
            if cmd == "":
                print(f"max_new={max_new}  temp={temperature}  top_k={top_k}"); continue
            print(f"unknown command :{cmd}"); continue

        unknown = sorted({c for c in line if c not in stoi})
        if unknown:
            print(f"  (dropping chars not in vocab: {''.join(unknown)!r})")

        prefix = line if line else "\n"
        ids = [stoi[c] for c in prefix if c in stoi] or [stoi["\n"]]
        ctx = torch.tensor([ids], dtype=torch.long, device=DEVICE)

        sys.stdout.write("".join(itos[i] for i in ids))
        sys.stdout.flush()
        for tok in model.generate(ctx, max_new_tokens=max_new, temperature=temperature, top_k=top_k):
            sys.stdout.write(itos[tok])
            sys.stdout.flush()
        print("\n")


if __name__ == "__main__":
    main()
