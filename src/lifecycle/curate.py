"""Stage 1: turn raw web text into a pre-training corpus, and report what every step removed.

Pipeline (the same kinds of steps used for public corpora such as C4, Gopher's MassiveText and FineWeb):
1. quality heuristics  - length, word length, symbol and bullet ratios, alphabetic share, stop words,
                          repeated lines (rules in the style of Gopher / C4)
2. exact dedup         - hash of whitespace- and case-normalised text
3. near-dedup          - MinHash over word 5-grams with LSH (Jaccard >= 0.8 counts as a duplicate)
4. decontamination     - drop any document sharing a 13-gram with an evaluation set (GSM8K test, ...),
                          so later scores are not inflated by test questions seen in training
Each step logs documents and approximate tokens kept, so the funnel can be reported.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

WORD = re.compile(r"\b\w+\b")
STOP = {"the", "be", "to", "of", "and", "that", "have", "with", "this", "is", "in", "for", "it", "on", "as", "are"}


@dataclass
class Funnel:
    steps: list[dict] = field(default_factory=list)

    def log(self, step: str, docs: int, tokens: int) -> None:
        self.steps.append({"step": step, "docs": docs, "tokens": tokens})

    def markdown(self) -> str:
        first = self.steps[0]
        rows = ["| Step | Documents | Tokens (approx.) | Tokens kept vs raw |", "| --- | --- | --- | --- |"]
        rows += [f"| {s['step']} | {s['docs']:,} | {s['tokens']:,} | {s['tokens'] / max(1, first['tokens']):.1%} |" for s in self.steps]
        return "\n".join(rows)


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def quality_reasons(text: str) -> list[str]:
    """Why a document fails the heuristics (empty list = keep). Thresholds follow Gopher's published rules."""
    words = WORD.findall(text)
    n = len(words)
    reasons = []
    if not 50 <= n <= 100_000:
        reasons.append("length")
        return reasons
    mean_len = sum(map(len, words)) / n
    if not 3 <= mean_len <= 10:
        reasons.append("word_length")
    if (text.count("#") + text.count("...")) / n > 0.1:
        reasons.append("symbols")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and sum(ln.startswith(("•", "-", "*")) for ln in lines) / len(lines) > 0.9:
        reasons.append("bullets")
    if lines and sum(ln.endswith(("...", "…")) for ln in lines) / len(lines) > 0.3:
        reasons.append("ellipsis_lines")
    alpha = sum(any(c.isalpha() for c in w) for w in words) / n
    if alpha < 0.8:
        reasons.append("non_alphabetic")
    if len(STOP & {w.lower() for w in words}) < 2:
        reasons.append("no_stop_words")
    if lines and len(lines) >= 5 and 1 - len(set(lines)) / len(lines) > 0.3:
        reasons.append("repeated_lines")
    return reasons


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def exact_key(text: str) -> str:
    return hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 5) -> set[str]:
    w = WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


class NearDedup:
    """MinHash + LSH. A document whose estimated Jaccard similarity with an earlier one is >= threshold is dropped."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 128) -> None:
        from datasketch import MinHash, MinHashLSH

        self._mh, self.num_perm = MinHash, num_perm
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.count = 0

    def is_duplicate(self, text: str) -> bool:
        m = self._mh(num_perm=self.num_perm)
        for s in shingles(text):
            m.update(s.encode("utf-8"))
        if self.lsh.query(m):
            return True
        self.lsh.insert(str(self.count), m)
        self.count += 1
        return False


class Decontaminator:
    """Index every 13-gram of the evaluation texts; a training document sharing any of them is dropped."""

    def __init__(self, eval_texts: Iterable[str], n: int = 13) -> None:
        self.n = n
        self.grams: set[str] = set()
        for t in eval_texts:
            w = WORD.findall(t.lower())
            self.grams.update(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))

    def contaminated(self, text: str) -> bool:
        w = WORD.findall(text.lower())
        return any(" ".join(w[i:i + self.n]) in self.grams for i in range(len(w) - self.n + 1))


def curate(docs: Iterable[str], eval_texts: Iterable[str] = (), near_threshold: float = 0.8) -> tuple[list[str], Funnel, dict]:
    docs = list(docs)
    funnel, rejected = Funnel(), {}
    funnel.log("raw", len(docs), sum(map(approx_tokens, docs)))

    kept = []
    for d in docs:
        r = quality_reasons(d)
        for x in r:
            rejected[x] = rejected.get(x, 0) + 1
        if not r:
            kept.append(d)
    funnel.log("quality filters", len(kept), sum(map(approx_tokens, kept)))

    seen, uniq = set(), []
    for d in kept:
        k = exact_key(d)
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    funnel.log("exact dedup", len(uniq), sum(map(approx_tokens, uniq)))

    nd = NearDedup(near_threshold)
    near = [d for d in uniq if not nd.is_duplicate(d)]
    funnel.log("near dedup (MinHash)", len(near), sum(map(approx_tokens, near)))

    dc = Decontaminator(eval_texts)
    clean = [d for d in near if not dc.contaminated(d)] if dc.grams else near
    funnel.log("decontamination (13-gram)", len(clean), sum(map(approx_tokens, clean)))
    return clean, funnel, rejected


def stream_fineweb_edu(limit: int, min_edu_score: int = 3) -> Iterator[str]:
    """FineWeb-Edu 10B-token sample, streamed (nothing large is downloaded). Documents already carry an
    educational-quality score from a classifier; keeping score >= 3 is the dataset authors' recommended cut."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    n = 0
    for row in ds:
        if row.get("int_score", 0) >= min_edu_score:
            yield row["text"]
            n += 1
            if n >= limit:
                return
