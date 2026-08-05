import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage2_rag.retriever import HybridStatutoryRetriever
from stage2_rag.similar_case_retriever import SimilarCaseRetriever
from stage3_generation.legal_qa import LegalQAModule
from stage3_generation.legal_generator import LegalDraftGenerator
from stage3_generation.role_aware_summarizer import RoleAwareSummarizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3 generation: combine Stage 1 signals + Stage 2 retrieval into final drafts."
    )
    parser.add_argument(
        "--stage1-jsonl",
        default="stage1_document_processing/outputs/stage1_50rows.jsonl",
        help="Input Stage 1 output JSONL",
    )
    parser.add_argument(
        "--output-jsonl",
        default="stage3_generation/outputs/stage3_generated_legal_drafts.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading models for retrieval/generation",
    )
    parser.add_argument(
        "--generator-model",
        default="google/flan-t5-base",
        help="Seq2seq generator model",
    )
    parser.add_argument(
        "--generator-provider",
        default="auto",
        choices=["auto", "openai", "local"],
        help="Generation provider.",
    )
    parser.add_argument(
        "--qa-provider",
        default="auto",
        choices=["auto", "openai", "extractive"],
        help="Legal QA provider.",
    )
    parser.add_argument("--top-k-statutes", type=int, default=5, help="Top statutes per case")
    parser.add_argument("--top-k-cases", type=int, default=5, help="Top similar cases per case")
    parser.add_argument(
        "--qa-question",
        default="What is the likely legal outcome and what provisions support it?",
        help="Open-ended legal QA query.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional record limit")
    return parser.parse_args()


def build_case_query(record: dict) -> str:
    seg = record.get("rhetorical_segments", {}) or {}
    issues = " ".join(seg.get("Issue", [])[:3])
    facts = " ".join(seg.get("Facts", [])[:2])
    sections = record.get("sections", {}) or {}
    ipc = ", ".join(sections.get("IPC", [])[:5])
    bns = ", ".join(sections.get("BNS", [])[:5])
    query = (
        f"Issues: {issues}. Facts: {facts}. "
        f"Relevant IPC sections: {ipc}. Relevant BNS sections: {bns}."
    ).strip()
    return query[:1200]


def main() -> None:
    args = parse_args()
    stage1_path = Path(args.stage1_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not stage1_path.exists():
        raise FileNotFoundError(f"Stage 1 JSONL not found: {stage1_path}")

    statutory_retriever = HybridStatutoryRetriever(
        allow_model_download=args.allow_model_download
    )
    case_retriever = SimilarCaseRetriever(
        allow_model_download=args.allow_model_download
    )
    generator = LegalDraftGenerator(
        provider=args.generator_provider,
        model_name=args.generator_model,
        allow_model_download=args.allow_model_download,
    )
    role_summarizer = RoleAwareSummarizer(allow_model_download=args.allow_model_download)
    qa_module = LegalQAModule(provider=args.qa_provider)

    with stage1_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for i, line in enumerate(tqdm(fin, desc="Stage3")):
            if args.limit and i >= args.limit:
                break
            row = json.loads(line)
            case_id = row.get("id", f"row_{i}")
            seg = row.get("rhetorical_segments", {}) or {}
            facts = seg.get("Facts", [])
            issues = seg.get("Issue", [])
            decisions = seg.get("Decision", [])
            role_summary = role_summarizer.summarize(seg)

            query = build_case_query(row)
            statutes = statutory_retriever.retrieve(query, top_k=args.top_k_statutes)
            similar_cases = case_retriever.retrieve(query, top_k=args.top_k_cases)
            qa_answer = qa_module.answer(args.qa_question, statutes, similar_cases)

            generated = generator.generate(
                case_id=case_id,
                facts=facts,
                issues=issues,
                decisions=decisions,
                statutes=statutes,
                similar_cases=similar_cases,
            )

            payload = {
                "id": case_id,
                "query": query,
                "retrieved_statutes": statutes,
                "retrieved_similar_cases": similar_cases,
                "role_aware_summary": role_summary,
                "legal_qa": qa_answer,
                "generated_draft": generated,
            }
            fout.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print(f"Stage 3 completed. Output saved to: {output_path}")


if __name__ == "__main__":
    main()
