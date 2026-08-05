from dataclasses import dataclass, field

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


@dataclass
class RoleAwareSummarizer:
    allow_model_download: bool = False
    role_models: dict[str, list[str]] = field(
        default_factory=lambda: {
            "Facts": ["google/pegasus-xsum", "sshleifer/distilbart-cnn-12-6"],
            "Issue": ["google/pegasus-xsum", "sshleifer/distilbart-cnn-12-6"],
            "Decision": ["google/pegasus-xsum", "sshleifer/distilbart-cnn-12-6"],
            "Other": ["google/pegasus-xsum", "sshleifer/distilbart-cnn-12-6"],
        }
    )
    max_input_chars: int = 2500
    max_new_tokens: int = 96

    def __post_init__(self) -> None:
        self._cache: dict[str, tuple] = {}

    def _load_model(self, model_name: str):
        if model_name in self._cache:
            return self._cache[model_name]
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=not self.allow_model_download,
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                local_files_only=not self.allow_model_download,
            )
            model.eval()
            self._cache[model_name] = (tokenizer, model, model_name)
            return self._cache[model_name]
        except Exception:
            self._cache[model_name] = (None, None, model_name)
            return self._cache[model_name]

    def _candidate_models(self, role: str) -> list[str]:
        return list(self.role_models.get(role, ["google/pegasus-xsum"]))

    def summarize(self, rhetorical_segments: dict) -> dict:
        rhetorical_segments = rhetorical_segments or {}
        return {
            "facts_summary": self._summarize_role("Facts", rhetorical_segments.get("Facts", []) or []),
            "issues_summary": self._summarize_role("Issue", rhetorical_segments.get("Issue", []) or []),
            "decision_summary": self._summarize_role("Decision", rhetorical_segments.get("Decision", []) or []),
            "other_summary": self._summarize_role("Other", rhetorical_segments.get("Other", []) or []),
        }

    def _summarize_role(self, role: str, sentences: list[str]) -> str:
        if not sentences:
            return ""
        text = " ".join(s.strip() for s in sentences if s.strip())[: self.max_input_chars]
        candidates = [self._extractive_summary(sentences)]
        for model_name in self._candidate_models(role):
            tokenizer, model, _ = self._load_model(model_name)
            if tokenizer is None or model is None:
                continue
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=4,
                )
            summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
            if summary:
                candidates.append(summary)
        return self._select_best_summary(text, candidates)

    def _extractive_summary(self, sentences: list[str]) -> str:
        return " ".join(sentences[:4]).strip()

    def _select_best_summary(self, source_text: str, candidates: list[str]) -> str:
        source_tokens = set(source_text.lower().split())
        best_summary = ""
        best_score = float("-inf")
        for candidate in candidates:
            summary = (candidate or "").strip()
            if not summary:
                continue
            summary_tokens = set(summary.lower().split())
            coverage = len(summary_tokens.intersection(source_tokens)) / max(len(summary_tokens), 1)
            compression = len(summary) / max(len(source_text), 1)
            score = (1.4 * coverage) - abs(compression - 0.28)
            if score > best_score:
                best_score = score
                best_summary = summary
        return best_summary or candidates[0]
