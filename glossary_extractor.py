import re
from dataclasses import dataclass, field


DEFAULT_LEGAL_GLOSSARY = {
    "procedural_terms": [
        "appeal",
        "petition",
        "writ petition",
        "revision",
        "bail",
        "charge sheet",
        "fir",
        "judgment",
        "order",
        "trial court",
        "high court",
        "supreme court",
    ],
    "criminal_law_terms": [
        "murder",
        "culpable homicide",
        "cheating",
        "cruelty",
        "rape",
        "kidnapping",
        "forgery",
        "abetment",
        "conspiracy",
        "dowry",
    ],
    "party_terms": [
        "appellant",
        "petitioner",
        "respondent",
        "accused",
        "complainant",
        "prosecution",
        "defence",
        "witness",
    ],
}


@dataclass
class LegalGlossaryExtractor:
    glossary: dict[str, list[str]] = field(default_factory=lambda: DEFAULT_LEGAL_GLOSSARY)

    def extract(self, text: str) -> dict[str, list[str]]:
        text_lower = (text or "").lower()
        matches: dict[str, list[str]] = {}
        for category, terms in self.glossary.items():
            found = []
            for term in terms:
                if re.search(rf"\b{re.escape(term.lower())}\b", text_lower):
                    found.append(term)
            matches[category] = sorted(set(found))
        matches["all_terms"] = sorted(
            {
                term
                for category_terms in matches.values()
                if isinstance(category_terms, list)
                for term in category_terms
            }
        )
        return matches
