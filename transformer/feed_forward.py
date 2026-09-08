"""Position-wise feed-forward network -- the "thinking" layer.

Attention decides *where* to look; this layer does the per-position
computation on what was gathered::

    FFN(x) = max(0, x W1 + b1) W2 + b2

It is applied to every position independently and identically (hence
"position-wise"), expanding from ``d_model`` to a wider ``d_ff`` (2048 for a
512-dim model in the paper, i.e. 4x) and contracting back.  Linear -> ReLU ->
Linear: a two-layer MLP shared across positions.
"""

from __future__ import annotations

from torch import Tensor, nn


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))
