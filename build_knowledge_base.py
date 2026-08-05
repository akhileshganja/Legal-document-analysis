import argparse
import csv
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_statutory_data_from_mapping(mapping_csv: Path) -> list[dict]:
    if not mapping_csv.exists():
        raise FileNotFoundError(f"Mapping CSV not found: {mapping_csv}")

    rows = []
    with mapping_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            bns_section = (r.get("bns_section") or "").strip()
            ipc_section = (r.get("ipc_section") or "").strip()
            subject = (r.get("bns_subject") or "").strip()
            summary = (r.get("comparison_summary") or "").strip()
            if not bns_section or not summary:
                continue
            rows.append(
                {
                    "id": f"BNS_{bns_section}",
                    "section": f"BNS {bns_section}",
                    "linked_ipc": ipc_section,
                    "subject": subject,
                    "text": summary,
                }
            )
    return rows


def load_statutory_data(statutes_json: Path | None, mapping_csv: Path) -> list[dict]:
    if statutes_json and statutes_json.exists():
        with statutes_json.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Statutory JSON must be a list of objects.")
        return data
    return load_statutory_data_from_mapping(mapping_csv)


def build_index(
    statutory_data: list[dict],
    model_name: str,
    allow_model_download: bool,
    index_path: Path,
    data_path: Path,
    embeddings_path: Path,
) -> None:
    model = SentenceTransformer(model_name, local_files_only=not allow_model_download)
    texts = [d["text"] for d in statutory_data]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))
    np.save(embeddings_path, embeddings)
    with data_path.open("w", encoding="utf-8") as f:
        json.dump(statutory_data, f, ensure_ascii=False, indent=2)

    print(f"Knowledge base built with {len(statutory_data)} entries.")
    print(f"Index: {index_path}")
    print(f"Data:  {data_path}")
    print(f"Embeddings: {embeddings_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build statutory knowledge base FAISS index.")
    parser.add_argument(
        "--statutes-json",
        default="",
        help="Optional prebuilt statutory JSON list with fields id/section/text.",
    )
    parser.add_argument(
        "--mapping-csv",
        default="data/ipc_bns_mapping.csv",
        help="Fallback source mapping CSV (used when statutes-json is absent).",
    )
    parser.add_argument(
        "--model-name",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading embedding model from Hugging Face.",
    )
    parser.add_argument(
        "--index-out",
        default="data/statutory_index.faiss",
        help="Output FAISS path.",
    )
    parser.add_argument(
        "--data-out",
        default="data/statutory_data.json",
        help="Output statutory JSON path.",
    )
    parser.add_argument(
        "--embeddings-out",
        default="data/statutory_embeddings.npy",
        help="Output dense embedding matrix path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    statutes_json = Path(args.statutes_json) if args.statutes_json else None
    mapping_csv = Path(args.mapping_csv)

    statutory_data = load_statutory_data(statutes_json, mapping_csv)
    build_index(
        statutory_data=statutory_data,
        model_name=args.model_name,
        allow_model_download=args.allow_model_download,
        index_path=Path(args.index_out),
        data_path=Path(args.data_out),
        embeddings_path=Path(args.embeddings_out),
    )


if __name__ == "__main__":
    main()
