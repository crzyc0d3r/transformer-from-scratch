"""One encoder layer and one decoder layer.

Every sub-layer (attention or feed-forward) is wrapped the same way::

    x = LayerNorm(x + Dropout(SubLayer(x)))

The residual connection lets gradients flow straight through a deep stack and
lets each layer learn a *refinement* of its input rather than a replacement;
layer normalisation keeps the activations well-scaled.  This is the post-norm
arrangement used in the original paper.

Encoder layer (2 sub-layers)
    1. multi-head self-attention over the source sequence
    2. position-wise feed-forward network

Decoder layer (3 sub-layers)
    1. *masked* multi-head self-attention over the target prefix -- the causal
       mask stops position ``t`` from peeking at ``t+1 ...``
    2. encoder-decoder ("cross") attention: queries come from the decoder,
       keys and values from the encoder output -- this is where the target
       side reads the source sentence
    3. position-wise feed-forward network
"""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from .attention import MultiHeadAttention
from .feed_forward import PositionWiseFeedForward


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, src_mask: Optional[Tensor]) -> Tensor:
        # Sub-layer 1: self-attention (q = k = v = x)
        attn_out = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        # Sub-layer 2: feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        src_mask: Optional[Tensor],
        tgt_mask: Optional[Tensor],
    ) -> Tensor:
        # Sub-layer 1: masked self-attention over the target prefix
        attn_out = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        # Sub-layer 2: cross-attention -- queries from the decoder,
        # keys/values from the encoder output ("memory")
        cross_out = self.cross_attn(x, memory, memory, src_mask)
        x = self.norm2(x + self.dropout(cross_out))
        # Sub-layer 3: feed-forward
        ff_out = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_out))
        return x
