"""Autoregressive inference: translate English sentences with a trained checkpoint.

At inference time there is no target sentence to shift right, so generation
happens one token at a time:

    encoder runs ONCE on the source sentence -> memory
    step 1: decoder(<start>)              -> "hola"
    step 2: decoder(<start> hola)         -> "mi"
    step 3: decoder(<start> hola mi)      -> "amigo"
    step 4: decoder(<start> hola mi amigo)-> <end>   (stop)

Each step feeds the model's own previous predictions back in.  Greedy decoding
takes the arg-max token at every step; beam search would keep the top-k
partial sentences instead but the loop is otherwise identical.

Usage::

    python translate.py "hello my friend"
    python translate.py "the cat drinks milk at night" --trace
    python translate.py --interactive
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from data import Vocab
from transformer import Transformer


def load_checkpoint(path: Path, device: torch.device) -> Tuple[Transformer, Vocab, Vocab]:
    ckpt = torch.load(path, map_location=device)
    src_vocab = Vocab.from_dict(ckpt["src_vocab"])
    tgt_vocab = Vocab.from_dict(ckpt["tgt_vocab"])
    cfg = ckpt["config"]
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
        max_len=cfg["max_len"],
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_vocab, tgt_vocab


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    sentence: str,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    max_len: int = 20,
    device: Optional[torch.device] = None,
    trace: bool = False,
) -> str:
    """Translate one sentence with greedy autoregressive decoding."""
    device = device or next(model.parameters()).device
    model.eval()

    src = torch.tensor([src_vocab.encode(sentence)], dtype=torch.long, device=device)
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)  # encoder runs exactly once

    generated: List[int] = [tgt_vocab.start_idx]
    for step in range(1, max_len + 1):
        tgt = torch.tensor([generated], dtype=torch.long, device=device)
        logits = model.decode(tgt, memory, src_mask)          # (1, len, V)
        next_id = int(logits[0, -1].argmax())                 # only the last position matters
        if trace:
            probs = torch.softmax(logits[0, -1], dim=-1)
            top = torch.topk(probs, k=3)
            candidates = ", ".join(
                f"{tgt_vocab.itos[i]} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist())
            )
            print(f"  step {step}: decoder({tgt_vocab.decode(generated, strip_specials=False)}) "
                  f"-> {tgt_vocab.itos[next_id]!r}   [top-3: {candidates}]")
        generated.append(next_id)
        if next_id == tgt_vocab.end_idx:
            break

    return tgt_vocab.decode(generated)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sentence", nargs="?", help="English sentence to translate")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model.pt"))
    p.add_argument("--trace", action="store_true", help="print every decoding step")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, src_vocab, tgt_vocab = load_checkpoint(args.checkpoint, device)

    def run(text: str) -> None:
        unknown = [t for t in text.lower().split() if t not in src_vocab.stoi]
        if unknown:
            print(f"  (words not in the toy vocabulary, mapped to <unk>: {unknown})")
        print(f"{text!r} -> {greedy_decode(model, text, src_vocab, tgt_vocab, device=device, trace=args.trace)!r}")

    if args.interactive:
        print("type an English sentence (empty line to quit)")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                break
            run(line)
    elif args.sentence:
        run(args.sentence)
    else:
        p.error("give a sentence or use --interactive")


if __name__ == "__main__":
    main()
