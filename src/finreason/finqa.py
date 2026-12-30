"""Load FinQA from the official repository and render each question as a prompt.

Source: https://github.com/czyssrs/FinQA (Chen et al., EMNLP 2021). Files are downloaded on first use and cached;
they are not stored in this repository.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{split}.json"
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    pre_text: tuple[str, ...]
    post_text: tuple[str, ...]
    table: tuple[tuple[str, ...], ...]
    program: str
    answer: float | str  # gold executed answer (exe_ans): a number, or 'yes'/'no'

    @property
    def table_lists(self) -> list[list[str]]:
        return [list(r) for r in self.table]


def download(split: str, cache: str | Path = "data/finqa") -> Path:
    if split not in SPLITS:
        raise ValueError(split)
    path = Path(cache) / f"{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(split=split), path)
    return path


def parse(record: dict) -> Example:
    qa = record["qa"]
    return Example(
        id=record["id"], question=qa["question"].strip(),
        pre_text=tuple(record.get("pre_text", [])), post_text=tuple(record.get("post_text", [])),
        table=tuple(tuple(str(c) for c in row) for row in record.get("table", [])),
        program=qa["program"].strip(), answer=qa["exe_ans"],
    )


def load(split: str, cache: str | Path = "data/finqa", path: str | Path | None = None) -> list[Example]:
    p = Path(path) if path else download(split, cache)
    return [parse(r) for r in json.loads(p.read_text(encoding="utf-8"))]


def _clean(sentences) -> str:
    return " ".join(s.strip() for s in sentences if s.strip() and s.strip() != ".")


def render_table(table) -> str:
    return "\n".join(" | ".join(c.strip() for c in row) for row in table)


def context(ex: Example) -> str:
    parts = [_clean(ex.pre_text), "Table:\n" + render_table(ex.table) if ex.table else "", _clean(ex.post_text)]
    return "\n\n".join(p for p in parts if p)
