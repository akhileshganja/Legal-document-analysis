import argparse
import csv
import json
from pathlib import Path
import sys

from tqdm import tqdm

try:
    from .glossary_extractor import LegalGlossaryExtractor
    from .rhetorical_labeler import RhetoricalRoleLabeler
    from .section_extractor import LegalSectionExtractor
    from .temporal_ner import TemporalExtractor
except ImportError:
    from glossary_extractor import LegalGlossaryExtractor
    from rhetorical_labeler import RhetoricalRoleLabeler
    from section_extractor import LegalSectionExtractor
    from temporal_ner import TemporalExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Stage 1 pipeline: rhetorical roles + section extraction + temporal NER."
    )
    parser.add_argument(
        "--input-csv",
        default="data/ILDC_multi_train.csv",
        help="Input ILDC CSV path.",
    )
    parser.add_argument(
        "--output-jsonl",
        default="stage1_document_processing/outputs/stage1_pipeline_output.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--id-column",
        default="id",
        help="ID column name in CSV.",
    )
    parser.add_argument(
        "--text-column",
        default="text",
        help="Text column name in CSV.",
    )
    parser.add_argument(
        "--mapping-csv",
        default="data/ipc_bns_mapping.csv",
        help="IPC-BNS mapping CSV path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row limit for quick runs. 0 = all rows.",
    )
    parser.add_argument(
        "--disable-rhetorical",
        action="store_true",
        help="Skip rhetorical role labeling.",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow downloading model files from Hugging Face for rhetorical labeling.",
    )
    parser.add_argument(
        "--disable-temporal",
        action="store_true",
        help="Skip temporal NER and timeline extraction.",
    )
    parser.add_argument(
        "--rhetorical-checkpoint",
        default="",
        help="Optional local/remote checkpoint for a fine-tuned rhetorical role classifier.",
    )
    return parser.parse_args()


def process_row(
    row: dict,
    id_column: str,
    text_column: str,
    section_extractor: LegalSectionExtractor,
    glossary_extractor: LegalGlossaryExtractor,
    rhetorical_labeler: RhetoricalRoleLabeler | None,
    temporal_extractor: TemporalExtractor | None,
) -> dict:
    doc_id = row.get(id_column, "")
    text = row.get(text_column, "") or ""

    result = {
        "id": doc_id,
        "sections": section_extractor.extract_sections(text),
        "glossary_terms": glossary_extractor.extract(text),
    }

    if rhetorical_labeler is not None:
        result["rhetorical_segments"] = rhetorical_labeler.segment_judgment(text)

    if temporal_extractor is not None:
        result["timeline"] = temporal_extractor.build_timeline(text)

    return result


def main() -> None:
    args = parse_args()
    csv.field_size_limit(min(2**31 - 1, sys.maxsize))

    input_csv = Path(args.input_csv)
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    section_extractor = LegalSectionExtractor(mapping_csv_path=args.mapping_csv)
    glossary_extractor = LegalGlossaryExtractor()
    rhetorical_labeler = (
        None
        if args.disable_rhetorical
        else RhetoricalRoleLabeler(
            local_checkpoint=args.rhetorical_checkpoint,
            allow_download=args.allow_model_download,
        )
    )
    temporal_extractor = None if args.disable_temporal else TemporalExtractor(prefer_trf=True)

    with input_csv.open("r", encoding="utf-8", newline="") as f_in, output_jsonl.open(
        "w", encoding="utf-8"
    ) as f_out:
        reader = csv.DictReader(f_in)
        for idx, row in enumerate(tqdm(reader, desc="Stage1")):
            if args.limit and idx >= args.limit:
                break
            result = process_row(
                row=row,
                id_column=args.id_column,
                text_column=args.text_column,
                section_extractor=section_extractor,
                glossary_extractor=glossary_extractor,
                rhetorical_labeler=rhetorical_labeler,
                temporal_extractor=temporal_extractor,
            )
            f_out.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Saved output to: {output_jsonl}")


if __name__ == "__main__":
    main()
