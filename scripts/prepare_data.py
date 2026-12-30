"""Stages 1-2: curate a pre-training corpus from FineWeb-Edu, train a tokenizer, tokenize to binary shards.

    python scripts/prepare_data.py --docs 60000 --out data/pretrain
Writes data/pretrain/{train.bin,val.bin,tokenizer.json} and results/data_tokenizer.md (+ .json).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from lifecycle.curate import curate, stream_fineweb_edu
from lifecycle.tokenizer import compression, roundtrip_ok, train_bpe


def eval_texts() -> list[str]:
    """Texts later stages are evaluated on: GSM8K test questions and answers."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [r["question"] + " " + r["answer"] for r in ds]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=int, default=60_000)
    p.add_argument("--vocab", type=int, default=16_384)
    p.add_argument("--out", type=Path, default=Path("data/pretrain"))
    p.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.results.mkdir(parents=True, exist_ok=True)

    raw = list(stream_fineweb_edu(a.docs))
    # inject a few exact and near duplicates and one leaked test item, so every filter is exercised and visible
    rng = random.Random(0)
    tests = eval_texts()
    raw += rng.sample(raw, 200) + [d.replace(".", ",", 3) for d in rng.sample(raw, 200)] + [raw[0] + " " + tests[0]]
    docs, funnel, rejected = curate(raw, tests)
    rng.shuffle(docs)
    n_val = max(200, len(docs) // 100)
    val, train = docs[:n_val], docs[n_val:]

    tok = train_bpe(train, vocab_size=a.vocab)
    tok.save(str(a.out / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    for name, part in (("train", train), ("val", val)):
        ids = []
        for d in part:
            ids.extend(tok.encode(d).ids)
            ids.append(eot)
        np.array(ids, dtype=np.uint16).tofile(a.out / f"{name}.bin")
        print(name, f"{len(ids):,} tokens")

    sample = val[:500]
    comp = {"ours (BPE, 16k)": compression(lambda t: tok.encode(t).ids, sample)}
    from transformers import AutoTokenizer

    for name, hub in (("GPT-2 (50k)", "openai-community/gpt2"), ("Qwen2.5 (151k)", "Qwen/Qwen2.5-0.5B")):
        t = AutoTokenizer.from_pretrained(hub)
        comp[name] = compression(lambda x, t=t: t.encode(x, add_special_tokens=False), sample)
    out = {"funnel": funnel.steps, "rejected_by_rule": rejected, "tokenizer": comp,
           "roundtrip_ok": roundtrip_ok(tok, sample[:50]),
           "train_tokens": int((a.out / "train.bin").stat().st_size // 2), "val_tokens": int((a.out / "val.bin").stat().st_size // 2)}
    (a.results / "data_tokenizer.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    L = ["# Stages 1-2: data curation and tokenizer", "", f"Source: FineWeb-Edu (sample-10BT, educational score >= 3), {a.docs:,} documents streamed, "
         "plus 400 injected duplicates and 1 document containing a GSM8K test item, so each filter is exercised.", "",
         funnel.markdown(), "", "Documents rejected by each quality rule (a document can fail several): "
         + ", ".join(f"{k} {v:,}" for k, v in sorted(rejected.items(), key=lambda kv: -kv[1])), "",
         "| Tokenizer | Bytes per token (higher = better) | Tokens per word (lower = better) |", "| --- | --- | --- |"]
    L += [f"| {k} | {v['bytes_per_token']:.2f} | {v['tokens_per_word']:.2f} |" for k, v in comp.items()]
    L += ["", f"Train {out['train_tokens']:,} tokens, validation {out['val_tokens']:,} tokens. Byte-level round trip exact: {out['roundtrip_ok']}."]
    (a.results / "data_tokenizer.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
