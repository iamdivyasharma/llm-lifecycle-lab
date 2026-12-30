"""Stage 2: train a byte-level BPE tokenizer and measure how well it compresses text.

Compression matters for cost: fewer tokens per word means more text per context window and fewer
training and inference FLOPs for the same content. Compared on held-out text with established
tokenizers (GPT-2, 50k vocab; Qwen2.5, 151k vocab): bytes per token (higher = better) and tokens per
word (lower = better).
"""

from __future__ import annotations

from collections.abc import Iterable

SPECIAL = ["<|endoftext|>", "<|pad|>"]


def train_bpe(texts: Iterable[str], vocab_size: int = 16_384, min_frequency: int = 2):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def compression(encode, texts: list[str]) -> dict[str, float]:
    """`encode(text) -> list[int]`. Works for tokenizers.Tokenizer, transformers and tiktoken-style encoders."""
    n_tok = sum(len(encode(t)) for t in texts)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_words = sum(len(t.split()) for t in texts)
    return {"bytes_per_token": n_bytes / n_tok, "tokens_per_word": n_tok / n_words, "tokens": n_tok}


def roundtrip_ok(tok, texts: list[str]) -> bool:
    return all(tok.decode(tok.encode(t).ids) == t for t in texts)
