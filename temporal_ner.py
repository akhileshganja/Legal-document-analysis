import re

import dateparser
import spacy


LEGAL_DATE_PATTERNS = [
    r"\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}",
    r"\d{1,2}(?:st|nd|rd|th)?\s+\w+,?\s+\d{4}",
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}",
]


class TemporalExtractor:
    def __init__(self, prefer_trf: bool = True) -> None:
        self.nlp = self._load_spacy_model(prefer_trf=prefer_trf)

    def _load_spacy_model(self, prefer_trf: bool = True):
        if prefer_trf:
            try:
                return spacy.load("en_core_web_trf")
            except Exception:
                pass
        return spacy.load("en_core_web_sm")

    def _parse_date(self, text: str) -> str | None:
        parsed = dateparser.parse(
            text,
            settings={
                "PREFER_DAY_OF_MONTH": "first",
                "PREFER_DATES_FROM": "past",
            },
        )
        return parsed.strftime("%Y-%m-%d") if parsed else None

    def _is_reasonable_date(self, parsed_date: str | None) -> bool:
        if not parsed_date:
            return False
        try:
            year = int(parsed_date[:4])
            return 1800 <= year <= 2100
        except Exception:
            return False

    def _looks_like_date_text(self, raw_text: str) -> bool:
        text = raw_text.strip()
        if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", text, re.IGNORECASE):
            return True
        if re.search(r"\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}", text):
            return True
        if re.search(r"\b\d{4}\b", text):
            return True
        return False

    def extract_dates_regex(self, text: str) -> list[dict]:
        found = []
        for pattern in LEGAL_DATE_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                raw = match.group()
                found.append(
                    {
                        "raw_text": raw,
                        "parsed_date": self._parse_date(raw),
                        "char_start": match.start(),
                        "char_end": match.end(),
                        "source": "regex",
                    }
                )
        return found

    def extract_dates_spacy(self, text: str) -> list[dict]:
        doc = self.nlp(text)
        found = []
        for ent in doc.ents:
            if ent.label_ in {"DATE", "TIME"}:
                if not self._looks_like_date_text(ent.text):
                    continue
                found.append(
                    {
                        "raw_text": ent.text,
                        "parsed_date": self._parse_date(ent.text),
                        "char_start": ent.start_char,
                        "char_end": ent.end_char,
                        "source": "spacy",
                    }
                )
        return found

    def get_event_context(self, text: str, char_start: int, window: int = 120) -> str:
        left = max(0, char_start - window)
        right = min(len(text), char_start + window)
        return re.sub(r"\s+", " ", text[left:right]).strip()

    def deduplicate_dates(self, dates: list[dict]) -> list[dict]:
        # Prefer spaCy extraction when both hit exact span.
        ranked = sorted(dates, key=lambda d: (d["char_start"], d["char_end"], d["source"] != "spacy"))
        seen = set()
        out = []
        for d in ranked:
            key = (d["char_start"], d["char_end"])
            if key in seen:
                continue
            seen.add(key)
            out.append(d)
        return out

    def build_timeline(self, text: str) -> list[dict]:
        all_dates = self.extract_dates_regex(text) + self.extract_dates_spacy(text)
        unique = self.deduplicate_dates(all_dates)

        timeline = []
        for d in unique:
            if not self._is_reasonable_date(d["parsed_date"]):
                continue
            timeline.append(
                {
                    "date": d["parsed_date"],
                    "raw_text": d["raw_text"],
                    "event_context": self.get_event_context(text, d["char_start"]),
                    "source": d["source"],
                }
            )

        timeline.sort(key=lambda x: x["date"] or "9999-99-99")
        return timeline
