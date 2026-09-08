"""Train the Transformer on the toy English -> Spanish corpus with teacher forcing.

Each step:

1. the encoder reads the English sentence,
2. the decoder receives the Spanish target *shifted right*
   (``<start> + target[:-1]``) and predicts every next token in parallel,
3. cross-entropy between the predictions and the un-shifted target
   (``target[1:] ... <end>``), ignoring ``<pad>`` positions,
4. Adam update, with the warmup-then-inverse-sqrt learning-rate schedule from
   the paper (``--schedule noam``) or a plain constant rate.

Usage::

    python train.py                       # ~1 minute on a laptop CPU
    python train.py --epochs 30 --d-model 128 --layers 3
    python train.py --schedule noam --warmup 400
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from data import Vocab, iterate_batches, load_pairs, make_batch, split_pairs
from transformer import Transformer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--layers", type=int, default=2, help="encoder and decoder depth (N)")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3, help="constant learning rate (ignored with --schedule noam)")
    p.add_argument("--schedule", choices=["constant", "noam"], default="constant")
    p.add_argument("--warmup", type=int, default=400, help="warmup steps for the noam schedule")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("checkpoints/model.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def noam_lr(step: int, d_model: int, warmup: int) -> float:
    """lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)  (paper, eq. 3)."""
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


@torch.no_grad()
def evaluate(model: Transformer, pairs, src_vocab: Vocab, tgt_vocab: Vocab, criterion, device) -> tuple[float, float]:
    """Return (mean loss per token, token accuracy) with teacher forcing."""
    model.eval()
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    for batch in iterate_batches(pairs, src_vocab, tgt_vocab, batch_size=128, shuffle=False):
        batch = batch.to(device)
        logits = model(batch.src, batch.tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))
        mask = batch.tgt_out != tgt_vocab.pad_idx
        n = int(mask.sum())
        total_loss += float(loss) * n
        total_correct += int(((logits.argmax(-1) == batch.tgt_out) & mask).sum())
        total_tokens += n
    return total_loss / max(total_tokens, 1), total_correct / max(total_tokens, 1)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # ---- data --------------------------------------------------------------
    pairs = load_pairs()
    train_pairs, val_pairs = split_pairs(pairs, val_fraction=0.1, seed=args.seed)
    src_vocab = Vocab.build([en for en, _ in pairs])
    tgt_vocab = Vocab.build([es for _, es in pairs])
    print(f"pairs: {len(train_pairs)} train / {len(val_pairs)} val | "
          f"vocab: {len(src_vocab)} en / {len(tgt_vocab)} es tokens")

    # ---- model -------------------------------------------------------------
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=args.d_model,
        num_layers=args.layers,
        num_heads=args.heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_len=64,
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
    ).to(device)
    print(f"model: d_model={args.d_model} N={args.layers} heads={args.heads} d_ff={args.d_ff} "
          f"-> {model.count_parameters():,} parameters")

    # Padding positions carry no signal, so they are excluded from the loss.
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_idx, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr if args.schedule == "constant" else 1.0,
        betas=(0.9, 0.98),
        eps=1e-9,
    )

    # ---- training loop -----------------------------------------------------
    step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for batch in iterate_batches(train_pairs, src_vocab, tgt_vocab, args.batch_size, shuffle=True, seed=args.seed + epoch):
            batch = batch.to(device)
            step += 1
            if args.schedule == "noam":
                for g in optimizer.param_groups:
                    g["lr"] = noam_lr(step, args.d_model, args.warmup)

            logits = model(batch.src, batch.tgt_in)               # (B, T, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss)
            n_batches += 1

        val_loss, val_acc = evaluate(model, val_pairs, src_vocab, tgt_vocab, criterion, device)
        print(f"epoch {epoch:3d} | train loss {epoch_loss / n_batches:.3f} | "
              f"val loss {val_loss:.3f} | val token acc {val_acc:.3%} | {time.time() - t0:5.1f}s")

    # ---- save --------------------------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "d_model": args.d_model,
                "num_layers": args.layers,
                "num_heads": args.heads,
                "d_ff": args.d_ff,
                "dropout": args.dropout,
                "max_len": 64,
            },
            "src_vocab": src_vocab.to_dict(),
            "tgt_vocab": tgt_vocab.to_dict(),
        },
        args.out,
    )
    print(f"saved checkpoint to {args.out}")

    # A quick qualitative look, using the same greedy decoder as translate.py.
    from translate import greedy_decode  # local import keeps train.py importable without a checkpoint

    model.eval()
    for en, es in val_pairs[:5]:
        hyp = greedy_decode(model, en, src_vocab, tgt_vocab, device=device)
        mark = "OK " if hyp == es else "-- "
        print(f"{mark}{en!r:40} -> {hyp!r}   (ref: {es!r})")


if __name__ == "__main__":
    main()
