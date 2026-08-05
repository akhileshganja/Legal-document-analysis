import os
from dataclasses import dataclass
from pathlib import Path

from local_artifacts import NearestTextIndex, load_pickle


@dataclass
class LegalQAModule:
    provider: str = "auto"  # auto | openai | extractive
    openai_model: str = "gpt-4o-mini"
    max_citations: int = 5
    local_artifact_path: str = "models/local/stage3_qa_memory.pkl"

    def __post_init__(self) -> None:
        self.local_index = None
        artifact = Path(self.local_artifact_path)
        if artifact.exists():
            try:
                payload = load_pickle(artifact)
                self.local_index = NearestTextIndex.from_artifact(payload)
            except Exception:
                self.local_index = None

        if self.provider == "openai" and os.getenv("OPENAI_API_KEY"):
            self.active_provider = "openai"
        elif self.provider == "extractive":
            self.active_provider = "extractive"
        elif self.local_index is not None:
            self.active_provider = "memory"
        elif self.provider in {"auto", "openai"} and os.getenv("OPENAI_API_KEY"):
            self.active_provider = "openai"
        else:
            self.active_provider = "extractive"

    def answer(self, question: str, statutes: list[dict], similar_cases: list[dict]) -> dict:
        question = (question or "").strip() or "What are the legally relevant points in this case?"
        statutes = statutes or []
        similar_cases = similar_cases or []
        citations = self._build_citations(statutes, similar_cases)
        memory_query = " ".join(
            [
                question,
                " ".join((c.get("text_snippet", "") or "") for c in citations[:4]),
            ]
        ).strip()

        candidates: list[tuple[str, str]] = []
        memory_answer = self._answer_memory(memory_query)
        if memory_answer:
            candidates.append(("memory", memory_answer))

        extractive_answer = self._extractive_answer(question, statutes, similar_cases)
        if extractive_answer:
            candidates.append(("extractive", extractive_answer))

        if self.active_provider == "openai":
            try:
                openai_answer = self._answer_openai(question, citations)
            except Exception:
                openai_answer = ""
            if openai_answer:
                candidates.append(("openai", openai_answer))

        answer_text, provider = self._fuse_answers(candidates)

        return {
            "question": question,
            "answer": answer_text,
            "citations": citations,
            "provider": provider,
        }

    def _fuse_answers(self, candidates: list[tuple[str, str]]) -> tuple[str, str]:
        usable = [(name, (text or "").strip()) for name, text in candidates if (text or "").strip()]
        if not usable:
            return "", "none"
        if len(usable) == 1:
            return usable[0][1], usable[0][0]

        sentences: list[str] = []
        seen = set()
        provider_names = []
        for name, text in usable:
            provider_names.append(name)
            for part in text.replace("\n", " ").split(". "):
                sentence = part.strip().rstrip(".")
                key = sentence.lower()
                if len(sentence) < 20 or key in seen:
                    continue
                seen.add(key)
                sentences.append(sentence)
                if len(sentences) >= 5:
                    break
            if len(sentences) >= 5:
                break
        fused = ". ".join(sentences).strip()
        if fused and not fused.endswith("."):
            fused += "."
        return fused or usable[0][1], f"ensemble({'+'.join(provider_names)})"

    def _answer_memory(self, question: str) -> str:
        if self.local_index is None:
            return ""
        results = self.local_index.search(question, top_k=1)
        if not results:
            return ""
        return (results[0].get("value", "") or "").strip()

    def _build_citations(self, statutes: list[dict], similar_cases: list[dict]) -> list[dict]:
        citations = []
        for s in statutes[: self.max_citations]:
            citations.append(
                {
                    "type": "statute",
                    "id": s.get("id"),
                    "section": s.get("section"),
                    "text_snippet": (s.get("text", "") or "")[:220],
                }
            )
        for c in similar_cases[: self.max_citations]:
            citations.append(
                {
                    "type": "case",
                    "id": c.get("id"),
                    "score": c.get("score", 0.0),
                    "text_snippet": (c.get("text", "") or "")[:220],
                }
            )
        return citations

    def _extractive_answer(self, question: str, statutes: list[dict], similar_cases: list[dict]) -> str:
        statute_lines = [
            f"[Statute: {s.get('section', s.get('id', 'N/A'))}] {(s.get('text', '') or '')[:180]}"
            for s in statutes[:3]
        ]
        case_lines = [
            f"[Case: {c.get('id', 'N/A')}] {(c.get('text', '') or '')[:140]}"
            for c in similar_cases[:3]
        ]
        return (
            f"Question: {question} "
            f"Relevant statutory support: {'; '.join(statute_lines)}. "
            f"Closest similar-case context: {'; '.join(case_lines)}."
        )

    def _answer_openai(self, question: str, citations: list[dict]) -> str:
        from openai import OpenAI

        client = OpenAI()
        prompt = (
            "Answer the legal question in plain language and cite the provided sources inline. "
            f"Question: {question}\nSources:\n{citations}"
        )
        response = client.responses.create(
            model=self.openai_model,
            input=prompt,
        )
        return response.output_text
