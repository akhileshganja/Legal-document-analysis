import re
from dataclasses import dataclass


@dataclass
class ReadabilityPersonalizer:
    level: str = "student"  # basic | student | advanced

    def __post_init__(self) -> None:
        try:
            import textstat  # type: ignore

            self.textstat = textstat
        except Exception:
            self.textstat = None

    def apply(self, draft: dict) -> dict:
        draft = dict(draft or {})
        level = (self.level or "student").lower()

        summary = draft.get("executive_summary", "") or ""
        reasoning = draft.get("reasoning", "") or ""
        outcome = draft.get("tentative_outcome", "") or ""

        readability = {
            "summary_fk_grade": self._grade(summary),
            "reasoning_fk_grade": self._grade(reasoning),
            "outcome_fk_grade": self._grade(outcome),
        }

        draft["executive_summary_personalized"] = self._rewrite(summary, level)
        draft["reasoning_personalized"] = self._rewrite(reasoning, level)
        draft["tentative_outcome_personalized"] = self._rewrite(outcome, level)
        draft["readability_level"] = level
        draft["readability_metrics"] = readability
        return draft

    def _grade(self, text: str) -> float | None:
        if not text or self.textstat is None:
            return None
        try:
            return float(self.textstat.flesch_kincaid_grade(text))
        except Exception:
            return None

    def _rewrite(self, text: str, level: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        if level == "basic":
            return self._simplify_text(text)
        if level == "advanced":
            return f"Advanced legal analysis: {text}"
        return f"Student view: {text}"

    def _simplify_text(self, text: str) -> str:
        text = re.sub(r"\bhereinafter\b", "from here on", text, flags=re.IGNORECASE)
        text = re.sub(r"\btherefore\b", "so", text, flags=re.IGNORECASE)
        text = re.sub(r"\bappellant\b", "person filing the appeal", text, flags=re.IGNORECASE)
        text = re.sub(r"\brespondent\b", "other side", text, flags=re.IGNORECASE)
        return f"In simple words: {text}"
