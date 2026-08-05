import argparse
import csv
import re
from pathlib import Path

import pdfplumber


BNS_SECTION_RE = re.compile(
    r"^\d+[A-Za-z]?(?:\(\d+[A-Za-z]?\))*?(?:\([a-z]\))*$"
)


def clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    replacements = {
        "â€œ": '"',
        "â€": '"',
        "â€˜": "'",
        "â€™": "'",
        "â€“": "-",
        "â€”": "-",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text


def looks_like_section(value: str) -> bool:
    return bool(BNS_SECTION_RE.match(value))


def extract_rows(pdf_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                for raw_row in table:
                    if not raw_row:
                        continue

                    row = [clean_cell(cell) for cell in raw_row]
                    if len(row) == 1:
                        continue

                    # Most pages are 4-column rows: BNS, Subject, IPC, Summary.
                    # Page 1 is a 6-column header table with data at columns 2,4,5,6.
                    if len(row) >= 6:
                        bns_section = row[0] if looks_like_section(row[0]) else row[1]
                        subject = row[3]
                        ipc_section = row[4]
                        summary = row[5]
                    else:
                        while len(row) < 4:
                            row.append("")
                        bns_section = row[0]
                        subject = row[1]
                        ipc_section = row[2]
                        summary = row[3]

                    # Skip table headers and static labels.
                    if bns_section.lower() in {"bns", "sections/", "subsecti"}:
                        continue
                    if subject.lower() == "subject" or ipc_section.lower() == "ipc sections":
                        continue
                    if summary.lower() == "summary of comparison":
                        continue

                    if looks_like_section(bns_section):
                        current = {
                            "bns_section": bns_section,
                            "bns_subject": subject,
                            "ipc_section": ipc_section,
                            "comparison_summary": summary,
                        }
                        rows.append(current)
                        continue

                    # Continuation lines usually have empty section and only more text.
                    if current is not None:
                        if subject:
                            current["bns_subject"] = (
                                f"{current['bns_subject']} {subject}".strip()
                            )
                        if ipc_section:
                            current["ipc_section"] = (
                                f"{current['ipc_section']} {ipc_section}".strip()
                            )
                        if summary:
                            current["comparison_summary"] = (
                                f"{current['comparison_summary']} {summary}".strip()
                            )

    return rows


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bns_section",
                "bns_subject",
                "ipc_section",
                "comparison_summary",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract BNS-IPC correspondence table from a PDF to CSV."
    )
    parser.add_argument("--pdf", required=True, help="Path to source PDF")
    parser.add_argument("--out", required=True, help="Path to output CSV")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_path = Path(args.out)

    rows = extract_rows(pdf_path)
    write_csv(rows, out_path)
    print(f"Extracted {len(rows)} mapping rows to {out_path}")


if __name__ == "__main__":
    main()
