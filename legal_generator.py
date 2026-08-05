import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from local_artifacts import NearestTextIndex, load_pickle


@dataclass
class LegalDraftGenerator:
    provider: str = "auto"  # auto | openai | local
    model_name: str = "google/flan-t5-base"
    openai_model: str = "gpt-4o-mini"
    allow_model_download: bool = False
    max_input_chars: int = 6000
    max_new_tokens: int = 320
    local_artifact_path: str = "models/local/stage3_draft_memory.pkl"

    def __post_init__(self) -> None:
        self.tokenizer = None
        self.model = None
        self.local_index = None
        self.active_provider = "fallback"
        self._load_model()

    def _load_model(self) -> None:
        artifact = Path(self.local_artifact_path)
        if artifact.exists():
            try:
                payload = load_pickle(artifact)
                self.local_index = NearestTextIndex.from_artifact(payload)
                self.active_provider = "memory"
                return
            except Exception:
                self.local_index = None

        wants_openai = self.provider in {"auto", "openai"} and bool(os.getenv("OPENAI_API_KEY"))
        if wants_openai:
            self.active_provider = "openai"
            return

        if self.provider in {"auto", "local"}:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=not self.allow_model_download,
                )
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    local_files_only=not self.allow_model_download,
                )
                self.model.eval()
                self.active_provider = "local"
                return
            except Exception:
                self.tokenizer = None
                self.model = None

        self.active_provider = "fallback"

    def _build_prompt(
        self,
        case_id: str,
        facts: list[str],
        issues: list[str],
        decisions: list[str],
        statutes: list[dict],
        similar_cases: list[dict],
    ) -> str:
        facts_text = " ".join(facts[:6])[:1200]
        issues_text = " ".join(issues[:6])[:900]
        decisions_text = " ".join(decisions[:6])[:900]
        statutes_text = "\n".join(
            f"- {s.get('section', s.get('id', 'N/A'))}: {s.get('text', '')[:220]}"
            for s in statutes[:5]
        )
        cases_text = "\n".join(
            f"- {c.get('id', 'N/A')} (score={c.get('score', 0):.3f}): {c.get('text', '')[:220]}"
            for c in similar_cases[:5]
        )
        return f"""
You are a legal assistant. Create a structured legal explanation draft.
Return STRICT JSON with keys:
executive_summary, key_issues, applicable_law, reasoning, tentative_outcome.

Case ID: {case_id}
Facts:
{facts_text}
Issues:
{issues_text}
Existing decision snippets:
{decisions_text}
Retrieved statutory context:
{statutes_text}
Retrieved similar cases:
{cases_text}
""".strip()[: self.max_input_chars]

    def _build_memory_query(
        self,
        facts: list[str],
        issues: list[str],
        decisions: list[str],
        statutes: list[dict],
        similar_cases: list[dict],
    ) -> str:
        facts_text = " ".join(facts[:4])
        issues_text = " ".join(issues[:4])
        decisions_text = " ".join(decisions[:2])
        statutes_text = " ".join(
            s.get("section", s.get("id", "N/A")) for s in statutes[:4]
        )
        cases_text = " ".join(c.get("id", "N/A") for c in similar_cases[:4])
        return f"Issues: {issues_text}. Facts: {facts_text}. Decisions: {decisions_text}. Statutes: {statutes_text}. Cases: {cases_text}.".strip()

    def _fallback_draft(
        self,
        case_id: str,
        facts: list[str],
        issues: list[str],
        decisions: list[str],
        statutes: list[dict],
        similar_cases: list[dict],
    ) -> dict:
        return {
            "executive_summary": f"Case {case_id}: Extractive draft generated from retrieved legal context.",
            "key_issues": issues[:5] if issues else ["Issue statements were not clearly identified."],
            "applicable_law": [
                {
                    "section": s.get("section", s.get("id", "N/A")),
                    "snippet": s.get("text", "")[:220],
                }
                for s in statutes[:5]
            ],
            "reasoning": "Reasoning is synthesized from facts, issue statements, statutory context, and similar-case retrieval.",
            "tentative_outcome": decisions[0][:280] if decisions else "Outcome cannot be confidently inferred from current extracted signals.",
            "supporting_similar_cases": [{"id": c.get("id"), "score": c.get("score", 0.0)} for c in similar_cases[:5]],
            "generation_provider": self.active_provider,
        }

    def _generate_openai(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI()
        response = client.responses.create(
            model=self.openai_model,
            input=prompt,
        )
        return response.output_text

    def _generate_local(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=4,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def generate(self, case_id: str, facts: list[str], issues: list[str], decisions: list[str], statutes: list[dict], similar_cases: list[dict]) -> dict:
        prompt = self._build_prompt(case_id, facts, issues, decisions, statutes, similar_cases)
        candidates: list[tuple[str, dict]] = []
        memory_query = self._build_memory_query(
            facts=facts,
            issues=issues,
            decisions=decisions,
            statutes=statutes,
            similar_cases=similar_cases,
        )
        if self.local_index is not None:
            results = self.local_index.search(memory_query, top_k=1)
            parsed = self._parse_generated_text((results[0].get("value", "") if results else "") or "")
            if parsed:
                candidates.append(("memory", parsed))

        if self.active_provider == "openai":
            try:
                parsed = self._parse_generated_text(self._generate_openai(prompt))
            except Exception:
                parsed = None
            if parsed:
                candidates.append(("openai", parsed))
        elif self.active_provider == "local" and self.model is not None and self.tokenizer is not None:
            parsed = self._parse_generated_text(self._generate_local(prompt))
            if parsed:
                candidates.append(("local", parsed))

        candidates.append(
            (
                "fallback",
                self._fallback_draft(case_id, facts, issues, decisions, statutes, similar_cases),
            )
        )
        return self._merge_drafts(candidates)

    def _parse_generated_text(self, text: str) -> dict | None:
        if not text:
            return None
        try:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start : end + 1])
        except Exception:
            return None
        return None

    def _merge_drafts(self, candidates: list[tuple[str, dict]]) -> dict:
        fields = [
            "executive_summary",
            "key_issues",
            "applicable_law",
            "reasoning",
            "tentative_outcome",
            "supporting_similar_cases",
        ]
        merged: dict = {}
        providers = []
        for provider, draft in candidates:
            if not draft:
                continue
            providers.append(provider)
            for field in fields:
                current = merged.get(field)
                candidate = draft.get(field)
                if self._is_better_field(field, candidate, current):
                    merged[field] = candidate
        merged["generation_provider"] = f"ensemble({'+'.join(providers)})"
        return merged

    def _is_better_field(self, field: str, candidate, current) -> bool:
        if current in (None, "", [], {}):
            return candidate not in (None, "", [], {})
        if candidate in (None, "", [], {}):
            return False
        if isinstance(candidate, list) and isinstance(current, list):
            return len(candidate) > len(current)
        if isinstance(candidate, str) and isinstance(current, str):
            candidate_placeholder = "fallback mode" in candidate.lower() or "cannot be confidently inferred" in candidate.lower()
            current_placeholder = "fallback mode" in current.lower() or "cannot be confidently inferred" in current.lower()
            if current_placeholder and not candidate_placeholder:
                return True
            return len(candidate) > len(current)
        return False
