"""A from-scratch PyTorch implementation of the original encoder-decoder
Transformer ("Attention Is All You Need", Vaswani et al., 2017).

The package is split along the same lines as the paper:

- ``attention``           scaled dot-product attention and multi-head attention
- ``feed_forward``        the position-wise feed-forward network
- ``positional_encoding`` sinusoidal positional encodings
- ``layers``              one encoder layer and one decoder layer
- ``model``               encoder / decoder stacks, masks and the full model
"""

from .attention import MultiHeadAttention, scaled_dot_product_attention
from .feed_forward import PositionWiseFeedForward
from .layers import DecoderLayer, EncoderLayer
from .model import Decoder, Encoder, Transformer, make_causal_mask, make_pad_mask
from .positional_encoding import PositionalEncoding

__all__ = [
    "Decoder",
    "DecoderLayer",
    "Encoder",
    "EncoderLayer",
    "MultiHeadAttention",
    "PositionWiseFeedForward",
    "PositionalEncoding",
    "Transformer",
    "make_causal_mask",
    "make_pad_mask",
    "scaled_dot_product_attention",
]
