# tiny-character-transformer

A char-level transformer trained on [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) on Apple MPS. Two sizes ship with trained checkpoints.

## Configs

| size   | params    | block | d_model | n_head | n_layer | lr   | best val loss | bits/char |
|--------|-----------|-------|---------|--------|---------|------|---------------|-----------|
| `10k`  | 9,417     | 32    | 28      | 2      | 1       | 3e-3 | 1.9538        | ~2.82     |
| `100k` | 112,513   | 128   | 64      | 4      | 2       | 1e-3 | 1.5926        | 2.298     |
| `1M`   | 1,032,769 | 256   | 128     | 4      | 5       | 5e-4 | 1.6326        | 2.355     |

The `1M` run peaked at step 9,500 and then val loss climbed fast as train loss kept dropping — at 1.1 MB of text, a 1M-param model saturates to memorization before it can keep generalizing. Its best val is actually *worse* than the 100k's (1.6326 vs 1.5926), despite ~9× the capacity: the sweet spot for this dataset is somewhere around 100k.

Vocab: 65 characters (the set present in `input.txt`). Both runs used AdamW with cosine LR decay, 200-step warmup, batch size 64, and early stopping on val loss (patience 20 evals). Seed 1337.

## Usage

```bash
python3 train.py --10k            # or --100k
python3 generate.py --10k         # interactive REPL; --100k is default
```

In the REPL: `:t 0.8` sets temperature, `:k 40` top-k, `:seed 42` for reproducible rolls, `:q` quits.

## Samples

Both generated from a newline prefix with `seed=42`, `temperature=1.0`, no top-k.

**10k** — learns letter frequencies, word shapes, and speaker-tag structure, but not actual words:

```
-royal so comet bainushas all glous hoter,
But me sall.
No me thy mother; his Chuswer blang, For stroumes off
To is of your of my him near, exlepues heavy you rusciaul the saixend.
I am he wond
How are and that my thy; me, mincer were tror. Your had;
Genteving I will his shoul the do west tesold you newlick, begween you faties as samock cond die of Heart
sit, not the and to
Than dead eye had may t
```

**100k** — most tokens are real words, play formatting is consistent, and short phrases scan as plausible pseudo-Shakespeare:

```
-royal king, at madam! as I will back,
Or, tush the points of thy mother;
And Clarence, and, First mortal of Latone,
And gentleman, all on temper easing
Lord, am could tongue observe as they
bear, against him to the which sounder were to
report his power to great his hangs: see that hath might ramed
newly leave we his fatal ta'en on accor of differe,
as you many strannots, my feasure down.
What er
```

**1M** — sentences parse at the clause level, vocabulary is broader, and the meter occasionally lands, but it's over-fitting the corpus and doesn't improve over 100k on held-out loss:

```
Lady on kings
Come, uncuse thigh made to death me? Let's a sider,
Shall remember bend to prince please an or breath,
As yet of mine else earerly cease:
'Eashy,' quickly descenvensing as he;
This that which my sovereign, beseecher,
As farswell as he we break of it ill--having thee
To such might then sounds, he lew this fair issue,
To four office it the strength some grace.
Force and I dowbrother en
```

## Files

- `model.py` — `TinyGPT` (tied token-embedding output head), tokenizer, config table
- `train.py` — training loop with warmup + cosine decay, early stopping, best-checkpoint save
- `generate.py` — streaming REPL sampler
- `best_10k.pt`, `best_100k.pt`, `best_1M.pt` — trained weights
- `train.log`, `train_100k.log`, `train_1M.log` — training logs
- `input.txt` — Tiny Shakespeare corpus
