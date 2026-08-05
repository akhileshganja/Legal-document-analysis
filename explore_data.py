import argparse
import csv
from pathlib import Path
import sys


def main() -> None:
    csv.field_size_limit(min(2**31 - 1, sys.maxsize))

    parser = argparse.ArgumentParser(description="Preview ILDC CSV rows.")
    parser.add_argument(
        "--input-csv",
        default="data/ILDC_multi_train.csv",
        help="Path to ILDC CSV file.",
    )
    parser.add_argument(
        "--text-column",
        default="text",
        help="Column that contains the judgment text.",
    )
    parser.add_argument(
        "--id-column",
        default="id",
        help="Column used as document identifier.",
    )
    parser.add_argument("--limit", type=int, default=3, help="Rows to print.")
    args = parser.parse_args()

    csv_path = Path(args.input_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= args.limit:
                break
            doc_id = row.get(args.id_column, f"row_{i}")
            text = row.get(args.text_column, "") or ""
            print(f"\n--- {doc_id} ---")
            print(text[:500])


if __name__ == "__main__":
    main()
