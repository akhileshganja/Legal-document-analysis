import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from local_artifacts import NearestTextIndex, load_pickle


class SimilarCaseRetriever:
    def __init__(
        self,
        index_path: str = "data/case_index.faiss",
        meta_path: str = "data/case_data.json",
        model_name: str = "all-MiniLM-L6-v2",
        allow_model_download: bool = False,
        artifact_path: str = "models/local/stage2_cases_tfidf.pkl",
    ) -> None:
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.local_index = None

        artifact = Path(artifact_path)
        if artifact.exists():
            try:
                payload = load_pickle(artifact)
                self.local_index = NearestTextIndex.from_artifact(payload)
                self.cases = payload["entries"]
            except Exception:
                self.local_index = None

        if not self.index_path.exists() and self.local_index is None:
            raise FileNotFoundError(f"Case index not found: {self.index_path}")
        if not self.meta_path.exists() and self.local_index is None:
            raise FileNotFoundError(f"Case metadata not found: {self.meta_path}")

        self.index = None
        self.model = None
        if self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as f:
                self.cases = json.load(f)
        if self.index_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                self.model = SentenceTransformer(
                    model_name,
                    local_files_only=not allow_model_download,
                )
            except Exception:
                self.index = None
                self.model = None

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        sparse_scores = None
        if self.local_index is not None:
            q_sparse = self.local_index.vectorizer.transform([query])
            sparse_scores = (q_sparse @ self.local_index.matrix.T).toarray().ravel()
            if sparse_scores.max() > 0:
                sparse_scores = sparse_scores / (sparse_scores.max() + 1e-9)

        combined = np.array(sparse_scores, dtype="float32") if sparse_scores is not None else np.zeros(len(self.cases), dtype="float32")
        if self.model is not None and self.index is not None:
            q_emb = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype("float32")
            scores, ids = self.index.search(q_emb, min(top_k * 4, len(self.cases)))
            dense_norm = np.zeros(len(self.cases), dtype="float32")
            for rank, idx in enumerate(ids[0]):
                if idx < 0:
                    continue
                dense_norm[idx] = max(dense_norm[idx], scores[0][rank])
            if dense_norm.max() > 0:
                dense_norm = dense_norm / (dense_norm.max() + 1e-9)
            combined = (0.55 * dense_norm) + (0.45 * combined)

        top_ids = combined.argsort()[::-1][:top_k]
        out = []
        for idx in top_ids:
            if idx < 0:
                continue
            row = dict(self.cases[int(idx)])
            row["score"] = float(combined[int(idx)])
            out.append(row)
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieve similar ILDC cases using Sentence-BERT + FAISS cosine.")
    parser.add_argument("--query", required=True, help="Free-text case query")
    parser.add_argument("--top-k", type=int, default=5, help="Top K similar cases")
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading embedding model from Hugging Face.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retriever = SimilarCaseRetriever(allow_model_download=args.allow_model_download)
    results = retriever.retrieve(args.query, top_k=args.top_k)
    for r in results:
        print(f"{r.get('id')} | score={r['score']:.4f} | label={r.get('label', '')}")
        print(f"  text: {r.get('text', '')[:220]}")


if __name__ == "__main__":
    main()
