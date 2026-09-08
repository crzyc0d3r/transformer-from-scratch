"""Scaled dot-product attention and multi-head attention.

The heart of the Transformer is one formula::

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

- ``Q`` (queries) is what the current position is looking for,
- ``K`` (keys) is what every position offers to be matched against,
- ``V`` (values) is the information that actually gets mixed together.

Dividing by ``sqrt(d_k)`` keeps the dot products from growing with the head
size, which would otherwise push the softmax into regions with tiny
gradients.

Multi-head attention runs ``h`` of these attentions in parallel on ``h``
different learned projections of the input, then concatenates the results and
projects them back to ``d_model``.  Each head can specialise -- one might track
subject/verb agreement, another adjective/noun pairs, another long-range
dependencies -- and the concatenation lets the layer use all of them at once.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Optional[Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[Tensor, Tensor]:
    """Compute ``softmax(QK^T / sqrt(d_k)) V``.

    Args:
        query: ``(batch, heads, q_len, d_k)``
        key:   ``(batch, heads, k_len, d_k)``
        value: ``(batch, heads, k_len, d_v)``
        mask:  boolean tensor broadcastable to ``(batch, heads, q_len, k_len)``;
            ``True`` means *attend*, ``False`` means *block*.  Blocked positions
            receive a large negative score so their softmax weight is ~0.
        dropout: optional dropout applied to the attention weights.

    Returns:
        ``(output, attention_weights)`` with shapes
        ``(batch, heads, q_len, d_v)`` and ``(batch, heads, q_len, k_len)``.
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)
    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return torch.matmul(weights, value), weights


class MultiHeadAttention(nn.Module):
    """``h`` attention heads run in parallel, concatenated, then projected.

    The same module serves all three attention flavours in the model; only the
    inputs differ:

    - encoder self-attention:        ``q = k = v = encoder input``
    - decoder masked self-attention: ``q = k = v = decoder input`` (+ causal mask)
    - encoder-decoder attention:     ``q = decoder state``, ``k = v = encoder output``
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # One projection per role.  Projecting to d_model and then splitting
        # into heads is equivalent to h separate (d_model -> d_k) projections
        # but runs as a single matmul.
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Populated on every forward pass so callers can inspect what the
        # heads attended to (used by translate.py --trace).
        self.last_attention: Optional[Tensor] = None

    def split_heads(self, x: Tensor) -> Tensor:
        """``(batch, seq, d_model)`` -> ``(batch, heads, seq, d_k)``."""
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def combine_heads(self, x: Tensor) -> Tensor:
        """``(batch, heads, seq, d_k)`` -> ``(batch, seq, d_model)``."""
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        q = self.split_heads(self.w_q(query))
        k = self.split_heads(self.w_k(key))
        v = self.split_heads(self.w_v(value))

        context, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        self.last_attention = weights.detach()

        return self.w_o(self.combine_heads(context))
