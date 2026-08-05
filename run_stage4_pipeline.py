import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage4_output.multilingual import MultilingualGenerator
from stage4_output.personalizer import ReadabilityPersonalizer
from stage4_output.tts_generator import TTSGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 4 output pipeline: normalize Stage 3 outputs and build final deliverables."
    )
    parser.add_argument(
        "--input-jsonl",
        default="stage3_generation/outputs/stage3_50rows.jsonl",
        help="Input Stage 3 JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        default="stage4_output/outputs",
        help="Directory for Stage 4 final outputs.",
    )
    parser.add_argument(
        "--readability-level",
        default="student",
        choices=["basic", "student", "advanced"],
        help="Readability control mode.",
    )
    parser.add_argument(
        "--enable-multilingual",
        action="store_true",
        help="Generate multilingual fields (Hindi + Telugu).",
    )
    parser.add_argument(
        "--enable-tts",
        action="store_true",
        help="Generate optional TTS MP3 for English summary.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading translation model files.",
    )
    parser.add_argument(
        "--translation-provider",
        default="auto",
        choices=["auto", "openai", "local"],
        help="Translation provider.",
    )
    return parser.parse_args()


def clean_text(value: str) -> str:
    text = (value or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def list_to_text(items, max_items: int = 6) -> str:
    if not isinstance(items, list):
        return ""
    out = []
    for item in items[:max_items]:
        if isinstance(item, str):
            out.append(clean_text(item))
        elif isinstance(item, dict):
            out.append(clean_text(json.dumps(item, ensure_ascii=False)))
        else:
            out.append(clean_text(str(item)))
    return " | ".join([x for x in out if x])


def normalize_draft(draft: dict) -> dict:
    if not isinstance(draft, dict):
        draft = {}
    return {
        "executive_summary": clean_text(draft.get("executive_summary", "")),
        "key_issues": draft.get("key_issues", []),
        "applicable_law": draft.get("applicable_law", []),
        "reasoning": clean_text(draft.get("reasoning", "")),
        "tentative_outcome": clean_text(draft.get("tentative_outcome", "")),
        "supporting_similar_cases": draft.get("supporting_similar_cases", []),
    }


def write_case_markdown(case: dict, output_md: Path) -> None:
    draft = case["generated_draft"]
    statutes = case.get("retrieved_statutes", [])
    sim_cases = case.get("retrieved_similar_cases", [])
    multilingual = case.get("multilingual", {})
    tts = case.get("tts", {})

    lines = [
        f"# Case {case['id']}",
        "",
        "## Executive Summary",
        draft["executive_summary"] or "N/A",
        "",
        "## Executive Summary (Personalized)",
        draft.get("executive_summary_personalized", "") or "N/A",
        "",
        "## Key Issues",
    ]
    if draft["key_issues"]:
        for item in draft["key_issues"][:8]:
            if isinstance(item, str):
                lines.append(f"- {clean_text(item)}")
            else:
                lines.append(f"- {clean_text(json.dumps(item, ensure_ascii=False))}")
    else:
        lines.append("- N/A")

    lines += [
        "",
        "## Applicable Law",
    ]
    if draft["applicable_law"]:
        for item in draft["applicable_law"][:8]:
            if isinstance(item, dict):
                section = item.get("section", "N/A")
                snippet = clean_text(item.get("snippet", ""))
                lines.append(f"- {section}: {snippet}")
            else:
                lines.append(f"- {clean_text(str(item))}")
    else:
        lines.append("- N/A")

    lines += [
        "",
        "## Reasoning",
        draft["reasoning"] or "N/A",
        "",
        "## Reasoning (Personalized)",
        draft.get("reasoning_personalized", "") or "N/A",
        "",
        "## Tentative Outcome",
        draft["tentative_outcome"] or "N/A",
        "",
        "## Tentative Outcome (Personalized)",
        draft.get("tentative_outcome_personalized", "") or "N/A",
        "",
        "## Retrieved Statutes",
    ]
    if statutes:
        for s in statutes[:8]:
            sec = s.get("section", s.get("id", "N/A"))
            txt = clean_text(s.get("text", ""))[:280]
            lines.append(f"- {sec}: {txt}")
    else:
        lines.append("- N/A")

    lines += [
        "",
        "## Retrieved Similar Cases",
    ]
    if sim_cases:
        for c in sim_cases[:8]:
            cid = c.get("id", "N/A")
            score = c.get("score", 0.0)
            txt = clean_text(c.get("text", ""))[:220]
            lines.append(f"- {cid} (score={score:.4f}): {txt}")
    else:
        lines.append("- N/A")

    lines += ["", "## Multilingual Output"]
    lines.append(f"- Hindi: {clean_text(multilingual.get('hindi', '')) or 'N/A'}")
    lines.append(f"- Telugu: {clean_text(multilingual.get('telugu', '')) or 'N/A'}")

    lines += ["", "## TTS Output"]
    lines.append(f"- Summary audio (EN): {tts.get('summary_en_mp3', '') or 'N/A'}")

    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    out_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Stage 3 input not found: {input_path}")

    final_jsonl = out_dir / "final_case_outputs.jsonl"
    final_csv = out_dir / "final_case_outputs.csv"
    summary_json = out_dir / "final_summary.json"
    cases_dir = out_dir / "cases_markdown"
    tts_dir = out_dir / "tts_audio"

    out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir.mkdir(parents=True, exist_ok=True)
    tts_dir.mkdir(parents=True, exist_ok=True)

    personalizer = ReadabilityPersonalizer(level=args.readability_level)
    multilingual = MultilingualGenerator(
        provider=args.translation_provider,
        allow_model_download=args.allow_model_download,
    )
    tts = TTSGenerator(enabled=args.enable_tts)

    records = []
    statute_counter = Counter()
    with input_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            row["generated_draft"] = normalize_draft(row.get("generated_draft", {}))
            row["generated_draft"] = personalizer.apply(row["generated_draft"])

            if args.enable_multilingual:
                summary_text = row["generated_draft"].get("executive_summary_personalized", "")
                row["multilingual"] = {
                    "hindi": multilingual.translate(summary_text, "hin_Deva"),
                    "telugu": multilingual.translate(summary_text, "tel_Telu"),
                }
            else:
                row["multilingual"] = {}

            if args.enable_tts:
                audio_en = tts.synthesize(
                    row["generated_draft"].get("executive_summary_personalized", ""),
                    tts_dir / f"{row.get('id', 'unknown')}_summary_en.mp3",
                    lang="en",
                )
                audio_hi = tts.synthesize(
                    row.get("multilingual", {}).get("hindi", ""),
                    tts_dir / f"{row.get('id', 'unknown')}_summary_hi.mp3",
                    lang="hi",
                )
                audio_te = tts.synthesize(
                    row.get("multilingual", {}).get("telugu", ""),
                    tts_dir / f"{row.get('id', 'unknown')}_summary_te.mp3",
                    lang="te",
                )
                row["tts"] = {
                    "summary_en_mp3": audio_en,
                    "summary_hi_mp3": audio_hi,
                    "summary_te_mp3": audio_te,
                    "voice_provider": tts.provider,
                }
            else:
                row["tts"] = {}

            records.append(row)
            for s in row.get("retrieved_statutes", []):
                section = s.get("section", "").strip()
                if section:
                    statute_counter[section] += 1

    # JSONL output
    with final_jsonl.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # CSV output
    fieldnames = [
        "id",
        "query",
        "executive_summary",
        "key_issues_text",
        "applicable_law_text",
        "reasoning",
        "tentative_outcome",
        "readability_level",
        "summary_fk_grade",
        "reasoning_fk_grade",
        "outcome_fk_grade",
        "executive_summary_personalized",
        "reasoning_personalized",
        "tentative_outcome_personalized",
        "hindi_summary",
        "telugu_summary",
        "tts_summary_en_mp3",
        "tts_summary_hi_mp3",
        "tts_summary_te_mp3",
        "retrieved_statutes_text",
        "retrieved_similar_cases_text",
    ]
    with final_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            draft = row["generated_draft"]
            writer.writerow(
                {
                    "id": row.get("id", ""),
                    "query": clean_text(row.get("query", "")),
                    "executive_summary": draft["executive_summary"],
                    "key_issues_text": list_to_text(draft["key_issues"], max_items=8),
                    "applicable_law_text": list_to_text(draft["applicable_law"], max_items=8),
                    "reasoning": draft["reasoning"],
                    "tentative_outcome": draft["tentative_outcome"],
                    "readability_level": draft.get("readability_level", ""),
                    "summary_fk_grade": (draft.get("readability_metrics", {}) or {}).get("summary_fk_grade", ""),
                    "reasoning_fk_grade": (draft.get("readability_metrics", {}) or {}).get("reasoning_fk_grade", ""),
                    "outcome_fk_grade": (draft.get("readability_metrics", {}) or {}).get("outcome_fk_grade", ""),
                    "executive_summary_personalized": draft.get("executive_summary_personalized", ""),
                    "reasoning_personalized": draft.get("reasoning_personalized", ""),
                    "tentative_outcome_personalized": draft.get("tentative_outcome_personalized", ""),
                    "hindi_summary": row.get("multilingual", {}).get("hindi", ""),
                    "telugu_summary": row.get("multilingual", {}).get("telugu", ""),
                    "tts_summary_en_mp3": row.get("tts", {}).get("summary_en_mp3", ""),
                    "tts_summary_hi_mp3": row.get("tts", {}).get("summary_hi_mp3", ""),
                    "tts_summary_te_mp3": row.get("tts", {}).get("summary_te_mp3", ""),
                    "retrieved_statutes_text": list_to_text(row.get("retrieved_statutes", []), max_items=6),
                    "retrieved_similar_cases_text": list_to_text(
                        row.get("retrieved_similar_cases", []), max_items=6
                    ),
                }
            )

    # Per-case markdown outputs
    for row in records:
        md_path = cases_dir / f"{row.get('id', 'unknown')}.md"
        write_case_markdown(row, md_path)

    summary = {
        "total_cases": len(records),
        "cases_with_summary": sum(
            1 for r in records if r["generated_draft"]["executive_summary"]
        ),
        "cases_with_tentative_outcome": sum(
            1 for r in records if r["generated_draft"]["tentative_outcome"]
        ),
        "avg_retrieved_statutes_per_case": round(
            sum(len(r.get("retrieved_statutes", [])) for r in records) / max(len(records), 1),
            2,
        ),
        "avg_retrieved_similar_cases_per_case": round(
            sum(len(r.get("retrieved_similar_cases", [])) for r in records) / max(len(records), 1),
            2,
        ),
        "readability_level": args.readability_level,
        "multilingual_enabled": args.enable_multilingual,
        "tts_enabled": args.enable_tts,
        "cases_with_tts": sum(1 for r in records if r.get("tts", {}).get("summary_en_mp3")),
        "top_retrieved_statutes": statute_counter.most_common(20),
        "outputs": {
            "final_jsonl": str(final_jsonl),
            "final_csv": str(final_csv),
            "summary_json": str(summary_json),
            "cases_markdown_dir": str(cases_dir),
            "tts_audio_dir": str(tts_dir),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Stage 4 completed. Final outputs written to: {out_dir}")
    print(f"- JSONL: {final_jsonl}")
    print(f"- CSV: {final_csv}")
    print(f"- Summary: {summary_json}")
    print(f"- Case markdown files: {cases_dir}")


if __name__ == "__main__":
    main()
