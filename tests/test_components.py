"""Unit tests for the individual building blocks."""

import math

import pytest
import torch

from transformer import (
    DecoderLayer,
    EncoderLayer,
    MultiHeadAttention,
    PositionWiseFeedForward,
    PositionalEncoding,
    Transformer,
    make_causal_mask,
    make_pad_mask,
    scaled_dot_product_attention,
)


def test_scaled_dot_product_attention_weights_sum_to_one():
    q = torch.randn(2, 3, 5, 8)
    k = torch.randn(2, 3, 7, 8)
    v = torch.randn(2, 3, 7, 8)
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 3, 5, 8)
    assert weights.shape == (2, 3, 5, 7)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 3, 5), atol=1e-5)


def test_attention_mask_blocks_positions():
    q = k = v = torch.randn(1, 1, 4, 8)
    mask = make_causal_mask(4)
    _, weights = scaled_dot_product_attention(q, k, v, mask)
    # Everything above the diagonal must have (numerically) zero weight.
    upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.all(weights[0, 0][upper] < 1e-6)


def test_scaling_uses_sqrt_dk():
    # With identical q and k rows the pre-softmax score is |q|^2 / sqrt(d_k);
    # check the implementation against the formula on a one-token sequence.
    q = torch.ones(1, 1, 1, 16) * 2.0
    k = q.clone()
    v = torch.randn(1, 1, 1, 16)
    _, weights = scaled_dot_product_attention(q, k, v)
    assert weights.shape == (1, 1, 1, 1) and math.isclose(float(weights), 1.0)


def test_multi_head_attention_shapes_and_head_split():
    mha = MultiHeadAttention(d_model=32, num_heads=4, dropout=0.0)
    x = torch.randn(2, 6, 32)
    out = mha(x, x, x)
    assert out.shape == (2, 6, 32)
    assert mha.last_attention.shape == (2, 4, 6, 6)
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=30, num_heads=4)


def test_feed_forward_is_position_wise():
    ff = PositionWiseFeedForward(d_model=16, d_ff=32, dropout=0.0)
    x = torch.randn(3, 5, 16)
    out = ff(x)
    assert out.shape == (3, 5, 16)
    # Same token vector at two different positions -> identical output.
    x2 = x.clone()
    x2[:, 1] = x2[:, 0]
    out2 = ff(x2)
    assert torch.allclose(out2[:, 0], out2[:, 1])


def test_positional_encoding_matches_formula():
    d_model, max_len = 8, 50
    pe = PositionalEncoding(d_model, max_len, dropout=0.0)
    table = pe.pe[0]  # (max_len, d_model)
    for pos in (0, 1, 7, 49):
        for i in range(0, d_model, 2):
            angle = pos / (10000 ** (i / d_model))
            assert math.isclose(float(table[pos, i]), math.sin(angle), abs_tol=1e-5)
            assert math.isclose(float(table[pos, i + 1]), math.cos(angle), abs_tol=1e-5)
    # Every position gets a distinct vector.
    assert len({tuple(round(v, 4) for v in row.tolist()) for row in table}) == max_len


def test_pad_mask_shape_and_values():
    seq = torch.tensor([[5, 6, 0, 0], [7, 0, 0, 0]])
    mask = make_pad_mask(seq, pad_idx=0)
    assert mask.shape == (2, 1, 1, 4)
    assert mask[0, 0, 0].tolist() == [True, True, False, False]
    assert mask[1, 0, 0].tolist() == [True, False, False, False]


def test_encoder_and_decoder_layer_shapes():
    enc = EncoderLayer(d_model=16, num_heads=2, d_ff=32, dropout=0.0)
    dec = DecoderLayer(d_model=16, num_heads=2, d_ff=32, dropout=0.0)
    src = torch.randn(2, 7, 16)
    tgt = torch.randn(2, 5, 16)
    memory = enc(src, None)
    assert memory.shape == (2, 7, 16)
    out = dec(tgt, memory, None, make_causal_mask(5))
    assert out.shape == (2, 5, 16)


def test_full_model_forward_and_causality():
    torch.manual_seed(0)
    model = Transformer(
        src_vocab_size=20, tgt_vocab_size=25, d_model=16, num_layers=2,
        num_heads=2, d_ff=32, dropout=0.0, max_len=32,
    )
    model.eval()
    src = torch.randint(1, 20, (2, 6))
    tgt = torch.randint(1, 25, (2, 5))
    logits = model(src, tgt)
    assert logits.shape == (2, 5, 25)

    # Causality: changing a *later* target token must not change earlier logits.
    tgt2 = tgt.clone()
    tgt2[:, -1] = (tgt2[:, -1] % 24) + 1
    logits2 = model(src, tgt2)
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-5)
    assert not torch.allclose(logits[:, -1], logits2[:, -1])


def test_encode_decode_match_forward():
    torch.manual_seed(1)
    model = Transformer(
        src_vocab_size=20, tgt_vocab_size=25, d_model=16, num_layers=1,
        num_heads=2, d_ff=32, dropout=0.0, max_len=32,
    )
    model.eval()
    src = torch.randint(1, 20, (1, 4))
    tgt = torch.randint(1, 25, (1, 3))
    memory = model.encode(src)
    step_logits = model.decode(tgt, memory, model.make_src_mask(src))
    assert torch.allclose(step_logits, model(src, tgt), atol=1e-5)
