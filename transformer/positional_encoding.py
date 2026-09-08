"""Sinusoidal positional encoding -- teaching the model about word order.

Attention is permutation-invariant: shuffle the input tokens and the set of
(query, key, value) pairs is unchanged.  Without extra information the model
cannot tell "dog bites man" from "man bites dog".  The fix is to add a
position-dependent vector to every token embedding::

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

Even dimensions get sines, odd dimensions get cosines, and each pair of
dimensions oscillates at its own wavelength (from 2*pi up to 10000*2*pi).  Two
properties make this a good choice: every position gets a unique vector, and
the encoding of ``pos + k`` is a fixed linear function of the encoding of
``pos``, so relative offsets are easy for attention to learn.  Nothing here is
trained -- the table is computed once and registered as a buffer.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len).unsqueeze(1).float()  # (max_len, 1)
        # 1 / 10000^(2i / d_model), computed in log space for stability.
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Shape (1, max_len, d_model) so it broadcasts over the batch dimension.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        """Add the encoding for positions ``0 .. seq_len-1`` to ``x``.

        Args:
            x: token embeddings, ``(batch, seq_len, d_model)``
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)
