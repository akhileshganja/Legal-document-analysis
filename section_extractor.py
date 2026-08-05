import csv
import re
from pathlib import Path


SECTION_REF_PATTERN = re.compile(
    r"\b(?:section|sec\.?|u/s|under section)\s*"
    r"([0-9]{1,3}[A-Za-z]?)\s*"
    r"(?:of\s+the\s+)?"
    r"(ipc|indian penal code|bns|bharatiya nyaya sanhita|crpc|code of criminal procedure|bnss|bharatiya nagarik suraksha sanhita)?",
    re.IGNORECASE,
)

STATUTE_FIRST_PATTERN = re.compile(
    r"\b(ipc|indian penal code|bns|bharatiya nyaya sanhita|crpc|code of criminal procedure|bnss|bharatiya nagarik suraksha sanhita)"
    r"\s*(?:section|sec\.?)\s*([0-9]{1,3}[A-Za-z]?)",
    re.IGNORECASE,
)


def _norm_statute(raw: str) -> str | None:
    key = (raw or "").strip().lower()
    if key in {"ipc", "indian penal code"}:
        return "IPC"
    if key in {"bns", "bharatiya nyaya sanhita"}:
        return "BNS"
    if key in {"crpc", "code of criminal procedure"}:
        return "CrPC"
    if key in {"bnss", "bharatiya nagarik suraksha sanhita"}:
        return "BNSS"
    return None


def _norm_section(section: str) -> str:
    return section.strip().upper().replace(" ", "")


class LegalSectionExtractor:
    def __init__(self, mapping_csv_path: str = "data/ipc_bns_mapping.csv") -> None:
        self.mapping_csv_path = Path(mapping_csv_path)
        self.ipc_to_bns = self._load_ipc_to_bns()

    def _split_ipc_values(self, raw: str) -> list[str]:
        cleaned = raw.replace("/", ",").replace("&", ",")
        cleaned = re.sub(r"\band\b", ",", cleaned, flags=re.IGNORECASE)
        tokens = [t.strip() for t in cleaned.split(",") if t.strip()]
        result = []
        for token in tokens:
            token = token.replace("Section", "").replace("section", "").strip()
            token = _norm_section(token)
            if token:
                result.append(token)
        return result

    def _load_ipc_to_bns(self) -> dict[str, set[str]]:
        if not self.mapping_csv_path.exists():
            return {}

        mapping: dict[str, set[str]] = {}
        with self.mapping_csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bns_section = _norm_section(row.get("bns_section", ""))
                ipc_value = row.get("ipc_section", "")
                if not bns_section or not ipc_value:
                    continue
                for ipc_sec in self._split_ipc_values(ipc_value):
                    mapping.setdefault(ipc_sec, set()).add(bns_section)
        return mapping

    def extract_sections(self, text: str) -> dict:
        sections = {
            "IPC": set(),
            "BNS": set(),
            "CrPC": set(),
            "BNSS": set(),
            "cross_referenced": [],
        }

        for m in SECTION_REF_PATTERN.finditer(text):
            sec = _norm_section(m.group(1))
            statute = _norm_statute(m.group(2) or "")
            if statute and sec:
                sections[statute].add(sec)

        for m in STATUTE_FIRST_PATTERN.finditer(text):
            statute = _norm_statute(m.group(1))
            sec = _norm_section(m.group(2))
            if statute and sec:
                sections[statute].add(sec)

        for ipc_sec in sorted(sections["IPC"]):
            bns_equivs = sorted(self.ipc_to_bns.get(ipc_sec, set()))
            if bns_equivs:
                sections["cross_referenced"].append(
                    {"IPC": ipc_sec, "BNS_equivalent": bns_equivs}
                )

        return {
            "IPC": sorted(sections["IPC"]),
            "BNS": sorted(sections["BNS"]),
            "CrPC": sorted(sections["CrPC"]),
            "BNSS": sorted(sections["BNSS"]),
            "cross_referenced": sections["cross_referenced"],
        }
