"""A tiny English -> Spanish parallel corpus, a word-level vocabulary, and the
batching logic that produces the *shifted-right* decoder input.

Why a synthetic corpus?  The point of this project is the model, not the
dataset.  Sentences are generated from a small grammar
(``subject verb object [adverb]``) with a fixed word-by-word translation
table, so the whole corpus is a few thousand consistent pairs that a
~200k-parameter Transformer can learn on a laptop CPU in about a minute, and
translations can be checked exactly.  Swap ``load_pairs`` for any real
tab-separated corpus and the rest of the pipeline is unchanged.

Teacher forcing and the "shift right"
------------------------------------
For a target sentence ``hola mi amigo`` the decoder is trained on::

    decoder input : <start> hola  mi    amigo
    expected out  : hola    mi    amigo <end>

i.e. the input is the target shifted one position to the right with ``<start>``
prepended, and the label at position ``t`` is the token the decoder should
produce *after* seeing positions ``0..t``.  Combined with the causal mask this
lets every position be trained in one parallel pass, while inference feeds the
model its own previous predictions one at a time.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

import torch
from torch import Tensor

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
SPECIALS = [PAD, START, END, UNK]

# --------------------------------------------------------------------------
# Grammar: every entry is (english, spanish)
# --------------------------------------------------------------------------
SUBJECTS = [
    ("the cat", "el gato"),
    ("the dog", "el perro"),
    ("the boy", "el niño"),
    ("the girl", "la niña"),
    ("my friend", "mi amigo"),
    ("my mother", "mi madre"),
    ("the teacher", "el maestro"),
    ("the doctor", "la doctora"),
]
VERBS = [
    ("eats", "come"),
    ("drinks", "bebe"),
    ("wants", "quiere"),
    ("has", "tiene"),
    ("sees", "ve"),
    ("buys", "compra"),
]
OBJECTS = [
    ("an apple", "una manzana"),
    ("the book", "el libro"),
    ("water", "agua"),
    ("bread", "pan"),
    ("the car", "el coche"),
    ("milk", "leche"),
    ("a house", "una casa"),
]
ADVERBS = [
    ("", ""),
    ("today", "hoy"),
    ("now", "ahora"),
    ("at home", "en casa"),
    ("at night", "por la noche"),
]
# A handful of fixed phrases that do not follow the grammar.
PHRASES = [
    ("hello my friend", "hola mi amigo"),
    ("hello", "hola"),
    ("good morning", "buenos días"),
    ("good night", "buenas noches"),
    ("thank you", "gracias"),
    ("how are you", "cómo estás"),
    ("i am fine", "estoy bien"),
    ("see you tomorrow", "hasta mañana"),
]


def load_pairs() -> List[Tuple[str, str]]:
    """Return every (english, spanish) sentence pair the grammar can produce."""
    pairs: List[Tuple[str, str]] = []
    for (s_en, s_es), (v_en, v_es), (o_en, o_es), (a_en, a_es) in itertools.product(
        SUBJECTS, VERBS, OBJECTS, ADVERBS
    ):
        en = " ".join(t for t in (s_en, v_en, o_en, a_en) if t)
        es = " ".join(t for t in (s_es, v_es, o_es, a_es) if t)
        pairs.append((en, es))
    # The grammar produces ~1400 pairs; repeat the fixed phrases so that they are
    # seen about as often as any single grammar word and get learned too.
    pairs.extend(PHRASES * 40)
    return pairs


def split_pairs(
    pairs: Sequence[Tuple[str, str]], val_fraction: float = 0.1, seed: int = 0
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    n_val = int(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    return text.lower().split()


class Vocab:
    """Word-level vocabulary with the four special tokens fixed at ids 0-3."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.itos: List[str] = list(SPECIALS)
        seen = set(SPECIALS)
        for tok in tokens:
            if tok not in seen:
                seen.add(tok)
                self.itos.append(tok)
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

    @classmethod
    def build(cls, sentences: Sequence[str]) -> "Vocab":
        return cls(sorted({tok for s in sentences for tok in tokenize(s)}))

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD]

    @property
    def start_idx(self) -> int:
        return self.stoi[START]

    @property
    def end_idx(self) -> int:
        return self.stoi[END]

    def encode(self, text: str, add_start: bool = False, add_end: bool = False) -> List[int]:
        ids = [self.stoi.get(tok, self.stoi[UNK]) for tok in tokenize(text)]
        if add_start:
            ids = [self.start_idx] + ids
        if add_end:
            ids = ids + [self.end_idx]
        return ids

    def decode(self, ids: Sequence[int], strip_specials: bool = True) -> str:
        toks = [self.itos[i] for i in ids]
        if strip_specials:
            toks = [t for t in toks if t not in (PAD, START, END)]
        return " ".join(toks)

    def to_dict(self) -> Dict[str, List[str]]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d: Dict[str, List[str]]) -> "Vocab":
        v = cls([])
        v.itos = list(d["itos"])
        v.stoi = {tok: i for i, tok in enumerate(v.itos)}
        return v


# --------------------------------------------------------------------------
# Batching
# --------------------------------------------------------------------------
@dataclass
class Batch:
    src: Tensor      # (B, S)          source token ids
    tgt_in: Tensor   # (B, T)          <start> + target[:-1]   -> decoder input
    tgt_out: Tensor  # (B, T)          target[1:] ... <end>     -> labels

    def to(self, device: torch.device) -> "Batch":
        return Batch(self.src.to(device), self.tgt_in.to(device), self.tgt_out.to(device))


def pad_sequences(seqs: Sequence[Sequence[int]], pad_idx: int) -> Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_idx, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def make_batch(
    pairs: Sequence[Tuple[str, str]], src_vocab: Vocab, tgt_vocab: Vocab
) -> Batch:
    src = pad_sequences([src_vocab.encode(en) for en, _ in pairs], src_vocab.pad_idx)
    # Full target = <start> ... <end>; the decoder input drops the last token,
    # the labels drop the first.  That single slice *is* the shift right.
    full_tgt = pad_sequences(
        [tgt_vocab.encode(es, add_start=True, add_end=True) for _, es in pairs],
        tgt_vocab.pad_idx,
    )
    return Batch(src=src, tgt_in=full_tgt[:, :-1], tgt_out=full_tgt[:, 1:])


def iterate_batches(
    pairs: Sequence[Tuple[str, str]],
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 0,
) -> Iterator[Batch]:
    order = list(range(len(pairs)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [pairs[j] for j in order[i : i + batch_size]]
        yield make_batch(chunk, src_vocab, tgt_vocab)
