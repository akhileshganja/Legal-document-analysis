import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from local_artifacts import NearestTextIndex, artifact_file, load_pickle

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None


class HybridStatutoryRetriever:
    def __init__(
        self,
        data_path: str = "data/statutory_data.json",
        index_path: str = "data/statutory_index.faiss",
        model_name: str = "all-MiniLM-L6-v2",
        allow_model_download: bool = False,
        artifact_path: str = "models/local/stage2_statutes_tfidf.pkl",
    ) -> None:
        self.data_path = Path(data_path)
        self.index_path = Path(index_path)
        self.model_name = model_name
        self.local_index = None
        self.bm25 = None
        self.embed_model = None
        self.index = None
        artifact = Path(artifact_path)
        if artifact.exists():
            try:
                payload = load_pickle(artifact)
                self.local_index = NearestTextIndex.from_artifact(payload)
                self.statutory_data = payload["entries"]
            except Exception:
                self.local_index = None

        if not self.data_path.exists() and self.local_index is None:
            raise FileNotFoundError(f"Missing statutory data file: {self.data_path}")
        if not self.index_path.exists() and self.local_index is None:
            raise FileNotFoundError(f"Missing statutory index file: {self.index_path}")

        if self.data_path.exists():
            with self.data_path.open("r", encoding="utf-8") as f:
                self.statutory_data = json.load(f)

        self.texts = [d["text"] for d in self.statutory_data]
        self.tokenized = [t.lower().split() for t in self.texts]
        if BM25Okapi is not None:
            self.bm25 = BM25Okapi(self.tokenized)
        if self.index_path.exists():
            try:
                self.embed_model = SentenceTransformer(
                    self.model_name, local_files_only=not allow_model_download
                )
                self.index = faiss.read_index(str(self.index_path))
            except Exception:
                self.embed_model = None
                self.index = None

    def retrieve(self, query: str, top_k: int = 5, alpha: float = 0.5) -> list[dict]:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        top_k = max(1, top_k)
        sparse_scores = np.zeros(len(self.texts), dtype="float32")
        if self.local_index is not None:
            q_sparse = self.local_index.vectorizer.transform([query])
            sparse_scores = (q_sparse @ self.local_index.matrix.T).toarray().ravel().astype("float32")
            if sparse_scores.max() > 0:
                sparse_scores = sparse_scores / (sparse_scores.max() + 1e-9)

        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(query.lower().split()).astype("float32")
            if bm25_scores.max() > 0:
                bm25_norm = bm25_scores / (bm25_scores.max() + 1e-9)
            else:
                bm25_norm = np.zeros_like(bm25_scores)
        else:
            bm25_norm = np.zeros(len(self.texts), dtype="float32")
            q_tokens = set(query.lower().split())
            for idx, text_tokens in enumerate(self.tokenized):
                overlap = len(q_tokens.intersection(text_tokens))
                bm25_norm[idx] = float(overlap)
            if bm25_norm.max() > 0:
                bm25_norm = bm25_norm / (bm25_norm.max() + 1e-9)

        dense_norm = np.zeros(len(self.texts), dtype="float32")
        if self.embed_model is not None and self.index is not None:
            q_embed = self.embed_model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype("float32")
            sim_scores, faiss_ids = self.index.search(q_embed, min(top_k * 4, len(self.texts)))
            for rank, idx in enumerate(faiss_ids[0]):
                if idx < 0:
                    continue
                dense_norm[idx] = max(dense_norm[idx], sim_scores[0][rank])
            if dense_norm.max() > 0:
                dense_norm = dense_norm / (dense_norm.max() + 1e-9)

        combined = (0.45 * dense_norm) + (0.30 * bm25_norm) + (0.25 * sparse_scores)
        top_indices = combined.argsort()[::-1][:top_k]

        results = []
        for i in top_indices:
            row = dict(self.statutory_data[i])
            row["scores"] = {
                "combined": float(combined[i]),
                "dense": float(dense_norm[i]),
                "bm25": float(bm25_norm[i]),
                "sparse": float(sparse_scores[i]),
            }
            results.append(row)
        return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid retrieve from statutory knowledge base.")
    parser.add_argument("--query", required=True, help="User/legal query")
    parser.add_argument("--top-k", type=int, default=5, help="Top K results")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dense/BM25 interpolation weight. 1=dense only, 0=bm25 only.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading embedding model from Hugging Face.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retriever = HybridStatutoryRetriever(allow_model_download=args.allow_model_download)
    results = retriever.retrieve(args.query, top_k=args.top_k, alpha=args.alpha)
    for r in results:
        print(f"{r.get('section', r.get('id'))} | score={r['scores']['combined']:.4f}")
        print(f"  text: {r['text'][:180]}")
        if r.get("linked_ipc"):
            print(f"  linked_ipc: {r['linked_ipc']}")


if __name__ == "__main__":
    main()
