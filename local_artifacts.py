from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


LOCAL_MODELS_DIR = Path("models/local")
TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)


def ensure_local_models_dir() -> Path:
    LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return LOCAL_MODELS_DIR


def artifact_file(name: str) -> Path:
    return ensure_local_models_dir() / name


def save_pickle(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(payload, f)


def load_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    ref_counts: dict[str, int] = {}
    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1

    overlap = 0
    for token, count in pred_counts.items():
        overlap += min(count, ref_counts.get(token, 0))
    if overlap == 0:
        return 0.0

    precision = overlap / max(len(pred_tokens), 1)
    recall = overlap / max(len(ref_tokens), 1)
    return (2 * precision * recall) / max(precision + recall, 1e-9)


@dataclass
class NearestTextIndex:
    vectorizer: Any
    matrix: Any
    entries: list[dict[str, Any]]
    text_field: str

    @classmethod
    def from_artifact(cls, artifact: dict[str, Any]) -> "NearestTextIndex":
        return cls(
            vectorizer=artifact["vectorizer"],
            matrix=artifact["matrix"],
            entries=artifact["entries"],
            text_field=artifact.get("text_field", "text"),
        )

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.entries:
            return []
        q = self.vectorizer.transform([normalize_text(query)])
        scores = cosine_similarity(q, self.matrix).ravel()
        top_k = max(1, min(top_k, len(self.entries)))
        top_ids = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_ids:
            row = dict(self.entries[int(idx)])
            row["score"] = float(scores[int(idx)])
            results.append(row)
        return results
