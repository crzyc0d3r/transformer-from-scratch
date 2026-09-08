"""Encoder and decoder stacks, masks, and the full Transformer.

The two main components:

- **Encoder** -- reads the whole source sentence (e.g. English) and produces
  one contextual vector per source token.  ``N`` identical ``EncoderLayer``
  blocks stacked on top of each other (``N = 6`` in the paper).
- **Decoder** -- generates the target sentence (e.g. Spanish) one token at a
  time, attending both to what it has produced so far and to the encoder's
  output.  ``N`` identical ``DecoderLayer`` blocks.

Both stacks are fed ``embedding * sqrt(d_model) + positional encoding``.  The
decoder output goes through a final linear layer to produce a logit per
vocabulary entry.

Masks (``True`` = attend, ``False`` = block):

- ``make_pad_mask``    hides ``<pad>`` tokens so attention never spends
  probability mass on padding.  Shape ``(batch, 1, 1, seq_len)`` broadcasts
  over heads and query positions.
- ``make_causal_mask`` is a lower-triangular matrix so target position ``t``
  can only see positions ``<= t``.  This is what lets the decoder be trained
  on all positions in parallel while still behaving autoregressively.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from .layers import DecoderLayer, EncoderLayer
from .positional_encoding import PositionalEncoding


def make_pad_mask(seq: Tensor, pad_idx: int) -> Tensor:
    """``(batch, seq_len)`` token ids -> ``(batch, 1, 1, seq_len)`` boolean mask."""
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(size: int, device: Optional[torch.device] = None) -> Tensor:
    """``(1, 1, size, size)`` lower-triangular boolean mask."""
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(self, src: Tensor, src_mask: Optional[Tensor]) -> Tensor:
        x = self.positional_encoding(self.embedding(src) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        dropout: float,
        max_len: int,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        src_mask: Optional[Tensor],
        tgt_mask: Optional[Tensor],
    ) -> Tensor:
        x = self.positional_encoding(self.embedding(tgt) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


class Transformer(nn.Module):
    """The full encoder-decoder model.

    ``forward(src, tgt_in)`` returns logits of shape
    ``(batch, tgt_len, tgt_vocab_size)`` where ``tgt_in`` is the target
    sequence *shifted right* (it starts with ``<start>`` and omits the final
    token).  See ``data.py`` for how the shift is produced and ``train.py`` for
    how the logits are compared against the un-shifted target.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        src_pad_idx: int = 0,
        tgt_pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx
        self.encoder = Encoder(
            src_vocab_size, d_model, num_layers, num_heads, d_ff, dropout, max_len, src_pad_idx
        )
        self.decoder = Decoder(
            tgt_vocab_size, d_model, num_layers, num_heads, d_ff, dropout, max_len, tgt_pad_idx
        )
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self) -> None:
        # Xavier/Glorot initialisation for every matrix, as is customary for
        # the original architecture.  Embedding rows for <pad> stay zero.
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embedding" not in name:
                nn.init.xavier_uniform_(p)

    # ---- masks -----------------------------------------------------------
    def make_src_mask(self, src: Tensor) -> Tensor:
        return make_pad_mask(src, self.src_pad_idx)

    def make_tgt_mask(self, tgt: Tensor) -> Tensor:
        pad_mask = make_pad_mask(tgt, self.tgt_pad_idx)  # (B, 1, 1, T)
        causal = make_causal_mask(tgt.size(1), tgt.device)  # (1, 1, T, T)
        return pad_mask & causal  # (B, 1, T, T)

    # ---- the two halves, exposed separately for inference ---------------
    def encode(self, src: Tensor, src_mask: Optional[Tensor] = None) -> Tensor:
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        return self.encoder(src, src_mask)

    def decode(
        self,
        tgt: Tensor,
        memory: Tensor,
        src_mask: Tensor,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)
        return self.generator(self.decoder(tgt, memory, src_mask, tgt_mask))

    # ---- training forward pass -------------------------------------------
    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        memory = self.encoder(src, src_mask)
        out = self.decoder(tgt, memory, src_mask, tgt_mask)
        return self.generator(out)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
