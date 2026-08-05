import argparse
import json
from pathlib import Path

from retriever import HybridStatutoryRetriever
from similar_case_retriever import SimilarCaseRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Stage 2 pipeline: KB build + hybrid retrieval + similar case retrieval."
    )
    parser.add_argument(
        "--skip-build-kb",
        action="store_true",
        help="Skip statutory knowledge base/index build.",
    )
    parser.add_argument(
        "--skip-build-cases",
        action="store_true",
        help="Skip similar-case index build.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading models from Hugging Face.",
    )
    parser.add_argument(
        "--case-limit",
        type=int,
        default=500,
        help="Number of ILDC cases to index for similar-case retrieval.",
    )
    parser.add_argument(
        "--hybrid-query",
        default="punishment for murder under Indian law",
        help="Test query for hybrid statutory retrieval.",
    )
    parser.add_argument(
        "--case-query",
        default="dowry harassment and cruelty by husband",
        help="Test query for similar-case retrieval.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieval size.")
    parser.add_argument(
        "--output-json",
        default="stage2_rag/outputs/stage2_pipeline_results.json",
        help="Summary output JSON path.",
    )
    return parser.parse_args()


def run_subcommand(command: str) -> None:
    import subprocess
    import sys

    full = [sys.executable] + command.split()
    result = subprocess.run(full, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(full)}")


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_build_kb:
        cmd = "stage2_rag/build_knowledge_base.py"
        if args.allow_model_download:
            cmd += " --allow-model-download"
        run_subcommand(cmd)

    if not args.skip_build_cases:
        cmd = (
            "stage2_rag/build_case_index.py "
            f"--input-csv data/ILDC_multi_train.csv --limit {args.case_limit}"
        )
        if args.allow_model_download:
            cmd += " --allow-model-download"
        run_subcommand(cmd)

    statutory_retriever = HybridStatutoryRetriever(
        allow_model_download=args.allow_model_download
    )
    hybrid_results = statutory_retriever.retrieve(args.hybrid_query, top_k=args.top_k)

    case_retriever = SimilarCaseRetriever(allow_model_download=args.allow_model_download)
    case_results = case_retriever.retrieve(args.case_query, top_k=args.top_k)

    payload = {
        "hybrid_query": args.hybrid_query,
        "case_query": args.case_query,
        "top_k": args.top_k,
        "hybrid_results": hybrid_results,
        "similar_case_results": case_results,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Stage 2 pipeline completed. Results saved to: {output_path}")
    print("\nHybrid top result:")
    if hybrid_results:
        print(f"- {hybrid_results[0].get('section')} | score={hybrid_results[0]['scores']['combined']:.4f}")
    else:
        print("- No hybrid results")
    print("Similar-case top result:")
    if case_results:
        print(f"- {case_results[0].get('id')} | score={case_results[0]['score']:.4f}")
    else:
        print("- No similar-case results")


if __name__ == "__main__":
    main()
