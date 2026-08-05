import argparse
import csv
import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build similar-case FAISS cosine index from ILDC CSV.")
    parser.add_argument("--input-csv", default="data/ILDC_multi_train.csv", help="ILDC source CSV")
    parser.add_argument("--id-column", default="id", help="Document ID column")
    parser.add_argument("--text-column", default="text", help="Document text column")
    parser.add_argument("--label-column", default="label", help="Label column (optional)")
    parser.add_argument("--limit", type=int, default=0, help="Optional doc limit")
    parser.add_argument("--model-name", default="all-MiniLM-L6-v2", help="Embedding model")
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading embedding model from Hugging Face.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--index-out", default="data/case_index.faiss", help="FAISS output path")
    parser.add_argument("--meta-out", default="data/case_data.json", help="Metadata output path")
    parser.add_argument(
        "--embeddings-out", default="data/case_embeddings.npy", help="Dense matrix output path"
    )
    return parser.parse_args()


def load_rows(
    csv_path: Path,
    id_column: str,
    text_column: str,
    label_column: str,
    limit: int,
) -> list[dict]:
    csv.field_size_limit(min(2**31 - 1, sys.maxsize))
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if limit and idx >= limit:
                break
            text = (row.get(text_column) or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "id": (row.get(id_column) or f"row_{idx}").strip(),
                    "label": (row.get(label_column) or "").strip(),
                    "text": text,
                }
            )
    return rows


def main() -> None:
    args = parse_args()

    csv_path = Path(args.input_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    rows = load_rows(
        csv_path=csv_path,
        id_column=args.id_column,
        text_column=args.text_column,
        label_column=args.label_column,
        limit=args.limit,
    )

    model = SentenceTransformer(
        args.model_name,
        local_files_only=not args.allow_model_download,
    )
    texts = [r["text"] for r in rows]
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_out = Path(args.index_out)
    meta_out = Path(args.meta_out)
    embeddings_out = Path(args.embeddings_out)
    index_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    embeddings_out.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_out))
    np.save(embeddings_out, embeddings)
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Built case index with {len(rows)} documents.")
    print(f"Index: {index_out}")
    print(f"Meta:  {meta_out}")
    print(f"Embeddings: {embeddings_out}")


if __name__ == "__main__":
    main()
