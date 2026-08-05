from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_artifacts import artifact_file, normalize_text, save_json, save_pickle, token_f1
from stage1_document_processing.rhetorical_labeler import DEFAULT_LABELS, RhetoricalRoleLabeler


@dataclass
class GateResult:
    passed: bool
    name: str
    metrics: dict
    artifact_path: str | None = None
    reason: str = ""


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def fit_tfidf_index(entries: list[dict], text_field: str) -> tuple[TfidfVectorizer, any]:
    texts = [normalize_text(row.get(text_field, "")) for row in entries]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        min_df=1,
        ngram_range=(1, 2),
        max_features=50000,
    )
    matrix = vectorizer.fit_transform(texts)
    matrix = normalize(matrix)
    return vectorizer, matrix


def train_stage1_rhetorical_model(
    case_data_path: str,
    min_macro_f1: float,
    min_accuracy: float,
) -> GateResult:
    labeler = RhetoricalRoleLabeler(local_checkpoint="", allow_download=False)
    cases = read_json(case_data_path)
    sentences: list[str] = []
    labels: list[str] = []
    for case in cases:
        for sentence in labeler.split_sentences(case.get("text", "")):
            label = labeler.label_sentence(sentence)
            if label not in {"Facts", "Issue", "Decision"}:
                label = "Other"
            sentences.append(normalize_text(sentence))
            labels.append(label)

    X_train, X_test, y_train, y_test = train_test_split(
        sentences,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    vectorizer = TfidfVectorizer(
        lowercase=True,
        min_df=2,
        ngram_range=(1, 2),
        max_features=60000,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(
        max_iter=400,
        class_weight="balanced",
        n_jobs=None,
    )
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)
    metrics = {
        "samples": len(sentences),
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "labels": sorted(set(labels)),
    }
    passed = metrics["accuracy"] >= min_accuracy and metrics["macro_f1"] >= min_macro_f1
    artifact_path = artifact_file("stage1_rhetorical_role.pkl")
    if passed:
        save_pickle(
            artifact_path,
            {
                "kind": "stage1_rhetorical_role",
                "vectorizer": vectorizer,
                "classifier": clf,
                "labels": DEFAULT_LABELS,
                "metrics": metrics,
            },
        )
        save_json(artifact_file("stage1_rhetorical_role.metrics.json"), metrics)
        return GateResult(True, "stage1_rhetorical_role", metrics, str(artifact_path))
    return GateResult(False, "stage1_rhetorical_role", metrics, reason="metrics below gate")


def build_stage2_indexes(
    statutory_path: str,
    case_path: str,
    min_statute_self_recall: float,
    min_case_label_consistency: float,
) -> list[GateResult]:
    results: list[GateResult] = []

    statutes = read_json(statutory_path)
    statute_entries = [
        {**row, "text": normalize_text(row.get("text", ""))}
        for row in statutes
        if normalize_text(row.get("text", ""))
    ]
    stat_vectorizer, stat_matrix = fit_tfidf_index(statute_entries, "text")
    self_scores = []
    for idx, row in enumerate(statute_entries):
        q = stat_vectorizer.transform([row["text"]])
        sims = (q @ stat_matrix.T).toarray().ravel()
        best = int(np.argmax(sims))
        self_scores.append(1.0 if best == idx else 0.0)
    stat_metrics = {
        "entries": len(statute_entries),
        "self_recall_at_1": float(np.mean(self_scores)) if self_scores else 0.0,
    }
    stat_path = artifact_file("stage2_statutes_tfidf.pkl")
    if stat_metrics["self_recall_at_1"] >= min_statute_self_recall:
        save_pickle(
            stat_path,
            {
                "kind": "stage2_statutes_tfidf",
                "vectorizer": stat_vectorizer,
                "matrix": stat_matrix,
                "entries": statute_entries,
                "text_field": "text",
                "metrics": stat_metrics,
            },
        )
        save_json(artifact_file("stage2_statutes_tfidf.metrics.json"), stat_metrics)
        results.append(GateResult(True, "stage2_statutes_tfidf", stat_metrics, str(stat_path)))
    else:
        results.append(
            GateResult(False, "stage2_statutes_tfidf", stat_metrics, reason="metrics below gate")
        )

    cases = read_json(case_path)
    case_entries = [
        {**row, "text": normalize_text(row.get("text", ""))}
        for row in cases
        if normalize_text(row.get("text", ""))
    ]
    case_vectorizer, case_matrix = fit_tfidf_index(case_entries, "text")
    label_hits = []
    for idx, row in enumerate(case_entries):
        q = case_vectorizer.transform([row["text"]])
        sims = (q @ case_matrix.T).toarray().ravel()
        top_ids = np.argsort(sims)[::-1]
        filtered = [i for i in top_ids if i != idx][:5]
        if not filtered:
            label_hits.append(0.0)
            continue
        row_label = str(row.get("label", ""))
        same_label = any(str(case_entries[i].get("label", "")) == row_label for i in filtered)
        label_hits.append(1.0 if same_label else 0.0)
    case_metrics = {
        "entries": len(case_entries),
        "label_consistency_at_5": float(np.mean(label_hits)) if label_hits else 0.0,
    }
    case_path_out = artifact_file("stage2_cases_tfidf.pkl")
    if case_metrics["label_consistency_at_5"] >= min_case_label_consistency:
        save_pickle(
            case_path_out,
            {
                "kind": "stage2_cases_tfidf",
                "vectorizer": case_vectorizer,
                "matrix": case_matrix,
                "entries": case_entries,
                "text_field": "text",
                "metrics": case_metrics,
            },
        )
        save_json(artifact_file("stage2_cases_tfidf.metrics.json"), case_metrics)
        results.append(GateResult(True, "stage2_cases_tfidf", case_metrics, str(case_path_out)))
    else:
        results.append(
            GateResult(False, "stage2_cases_tfidf", case_metrics, reason="metrics below gate")
        )
    return results


def train_stage3_memory(
    stage3_jsonl_path: str,
    key_name: str,
    query_fn,
    value_fn,
    artifact_name: str,
    min_token_f1: float,
) -> GateResult:
    candidate_paths = [
        Path(stage3_jsonl_path),
        Path("stage3_generation/outputs/stage3_50rows_openai.jsonl"),
        Path("stage3_generation/outputs/stage3_sample_v3.jsonl"),
        Path("stage3_generation/outputs/stage3_50rows.jsonl"),
    ]
    entries = []
    selected_path = None
    for candidate in candidate_paths:
        if not candidate.exists():
            continue
        rows = read_jsonl(candidate)
        candidate_entries = []
        for row in rows:
            query = normalize_text(query_fn(row))
            value = value_fn(row)
            if query and value:
                candidate_entries.append(
                    {
                        "id": row.get("id"),
                        "query": query,
                        "value": value,
                    }
                )
        if len(candidate_entries) > len(entries):
            entries = candidate_entries
            selected_path = str(candidate)

    if len(entries) < 5:
        return GateResult(
            False,
            key_name,
            {"examples": len(entries), "source_path": selected_path},
            reason="not enough labeled examples",
        )

    train_entries, test_entries = train_test_split(entries, test_size=0.2, random_state=42)
    vectorizer, train_matrix = fit_tfidf_index(train_entries, "query")
    scores = []
    for row in test_entries:
        q = vectorizer.transform([row["query"]])
        sims = (q @ train_matrix.T).toarray().ravel()
        best = int(np.argmax(sims))
        pred = train_entries[best]["value"]
        scores.append(token_f1(pred, row["value"]))
    metrics = {
        "examples": len(entries),
        "source_path": selected_path,
        "mean_token_f1": float(np.mean(scores)) if scores else 0.0,
    }
    passed = metrics["mean_token_f1"] >= min_token_f1
    artifact_path = artifact_file(artifact_name)
    if passed:
        full_vectorizer, full_matrix = fit_tfidf_index(entries, "query")
        save_pickle(
            artifact_path,
            {
                "kind": key_name,
                "vectorizer": full_vectorizer,
                "matrix": full_matrix,
                "entries": entries,
                "text_field": "query",
                "value_field": "value",
                "metrics": metrics,
            },
        )
        save_json(artifact_file(f"{artifact_name}.metrics.json"), metrics)
        return GateResult(True, key_name, metrics, str(artifact_path))
    return GateResult(False, key_name, metrics, reason="metrics below gate")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train local, acceptance-gated models/assets.")
    parser.add_argument("--case-data", default="data/case_data.json")
    parser.add_argument("--statutory-data", default="data/statutory_data.json")
    parser.add_argument("--stage3-jsonl", default="stage3_generation/outputs/stage3_50rows.jsonl")
    parser.add_argument("--min-stage1-macro-f1", type=float, default=0.80)
    parser.add_argument("--min-stage1-accuracy", type=float, default=0.88)
    parser.add_argument("--min-stage2-case-label-consistency", type=float, default=0.70)
    parser.add_argument("--min-stage2-statute-self-recall", type=float, default=0.50)
    parser.add_argument("--min-stage3-qa-token-f1", type=float, default=0.30)
    parser.add_argument("--min-stage3-draft-token-f1", type=float, default=0.22)
    args = parser.parse_args()

    results: list[GateResult] = []
    results.append(
        train_stage1_rhetorical_model(
            case_data_path=args.case_data,
            min_macro_f1=args.min_stage1_macro_f1,
            min_accuracy=args.min_stage1_accuracy,
        )
    )
    results.extend(
        build_stage2_indexes(
            statutory_path=args.statutory_data,
            case_path=args.case_data,
            min_statute_self_recall=args.min_stage2_statute_self_recall,
            min_case_label_consistency=args.min_stage2_case_label_consistency,
        )
    )
    results.append(
        train_stage3_memory(
            stage3_jsonl_path=args.stage3_jsonl,
            key_name="stage3_qa_memory",
            query_fn=lambda row: " ".join(
                [
                    normalize_text(((row.get("legal_qa", {}) or {}).get("question", ""))),
                    " ".join(
                        normalize_text(c.get("text_snippet", ""))
                        for c in ((row.get("legal_qa", {}) or {}).get("citations", []) or [])[:4]
                    ),
                ]
            ),
            value_fn=lambda row: normalize_text(((row.get("legal_qa", {}) or {}).get("answer", ""))),
            artifact_name="stage3_qa_memory.pkl",
            min_token_f1=args.min_stage3_qa_token_f1,
        )
    )
    results.append(
        train_stage3_memory(
            stage3_jsonl_path=args.stage3_jsonl,
            key_name="stage3_draft_memory",
            query_fn=lambda row: normalize_text(row.get("query", "")),
            value_fn=lambda row: normalize_text(json.dumps(row.get("generated_draft", {}), ensure_ascii=False, sort_keys=True)),
            artifact_name="stage3_draft_memory.pkl",
            min_token_f1=args.min_stage3_draft_token_f1,
        )
    )

    summary = {
        "accepted": [r.__dict__ for r in results if r.passed],
        "rejected": [r.__dict__ for r in results if not r.passed],
    }
    save_json(artifact_file("training_summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
