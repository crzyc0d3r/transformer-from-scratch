"""Tests for the data pipeline (shift-right) and a tiny end-to-end training smoke test."""

import torch
from torch import nn

from data import END, PAD, START, Vocab, load_pairs, make_batch, split_pairs
from transformer import Transformer
from translate import greedy_decode


def test_corpus_is_consistent():
    pairs = load_pairs()
    assert len(pairs) > 1000
    assert all(en and es for en, es in pairs)
    train, val = split_pairs(pairs, 0.1, seed=0)
    assert len(train) + len(val) == len(pairs)


def test_vocab_round_trip():
    v = Vocab.build(["hola mi amigo", "buenos días"])
    assert v.itos[:4] == [PAD, START, END, "<unk>"]
    ids = v.encode("hola mi amigo", add_start=True, add_end=True)
    assert ids[0] == v.start_idx and ids[-1] == v.end_idx
    assert v.decode(ids) == "hola mi amigo"
    assert v.encode("desconocido") == [v.stoi["<unk>"]]
    assert Vocab.from_dict(v.to_dict()).stoi == v.stoi


def test_batch_is_target_shifted_right():
    src_vocab = Vocab.build(["hello my friend"])
    tgt_vocab = Vocab.build(["hola mi amigo"])
    batch = make_batch([("hello my friend", "hola mi amigo")], src_vocab, tgt_vocab)
    assert tgt_vocab.decode(batch.tgt_in[0].tolist(), strip_specials=False) == "<start> hola mi amigo"
    assert tgt_vocab.decode(batch.tgt_out[0].tolist(), strip_specials=False) == "hola mi amigo <end>"
    # Label at position t is the decoder input at position t+1.
    assert batch.tgt_in[0, 1:].tolist() == batch.tgt_out[0, :-1].tolist()


def test_training_reduces_loss_and_learns_a_phrase():
    torch.manual_seed(0)
    pairs = [("hello my friend", "hola mi amigo"), ("good morning", "buenos días"),
             ("thank you", "gracias"), ("the cat eats bread", "el gato come pan")]
    src_vocab = Vocab.build([en for en, _ in pairs])
    tgt_vocab = Vocab.build([es for _, es in pairs])
    model = Transformer(
        src_vocab_size=len(src_vocab), tgt_vocab_size=len(tgt_vocab), d_model=32,
        num_layers=1, num_heads=2, d_ff=64, dropout=0.0, max_len=16,
        src_pad_idx=src_vocab.pad_idx, tgt_pad_idx=tgt_vocab.pad_idx,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    batch = make_batch(pairs, src_vocab, tgt_vocab)

    losses = []
    for _ in range(150):
        model.train()
        logits = model(batch.src, batch.tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss))

    assert losses[-1] < losses[0] * 0.2
    model.eval()
    assert greedy_decode(model, "hello my friend", src_vocab, tgt_vocab) == "hola mi amigo"
