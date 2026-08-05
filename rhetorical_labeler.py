import re
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from local_artifacts import artifact_file, load_pickle


DEFAULT_LABELS = [
    "Facts",
    "Issue",
    "ArgumentPetitioner",
    "ArgumentRespondent",
    "Analysis",
    "Decision",
    "None",
]


@dataclass
class RhetoricalRoleLabeler:
    model_name: str = "law-ai/InLegalBERT"
    local_checkpoint: str = ""
    labels: list[str] | None = None
    allow_download: bool = False
    ensemble_mode: bool = True

    def __post_init__(self) -> None:
        self.labels = self.labels or DEFAULT_LABELS
        self.tokenizer = None
        self.model = None
        self.vectorizer = None
        self.classifier = None
        self.model_loaded = False
        self.model_source = "heuristic"
        self._load_model()

    def _load_model(self) -> None:
        checkpoint_candidates = []
        if self.local_checkpoint:
            checkpoint_candidates.append(Path(self.local_checkpoint))
        checkpoint_candidates.append(artifact_file("stage1_rhetorical_role.pkl"))

        for checkpoint_path in checkpoint_candidates:
            if checkpoint_path.exists() and checkpoint_path.suffix == ".pkl":
                try:
                    payload = load_pickle(checkpoint_path)
                    self.vectorizer = payload["vectorizer"]
                    self.classifier = payload["classifier"]
                    self.model_loaded = True
                    self.model_source = str(checkpoint_path)
                except Exception:
                    self.vectorizer = None
                    self.classifier = None
        try:
            source = self.local_checkpoint or self.model_name
            self.tokenizer = AutoTokenizer.from_pretrained(
                source,
                local_files_only=not self.allow_download,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                source,
                local_files_only=not self.allow_download,
            )
            self.model.eval()
            self.model_loaded = True
            if self.model_source == "heuristic":
                self.model_source = source
        except Exception:
            if self.vectorizer is None or self.classifier is None:
                self.tokenizer = None
                self.model = None
                self.model_loaded = False
                self.model_source = "heuristic"

    def _predict_local_classifier(self, sentence: str) -> str | None:
        if self.vectorizer is None or self.classifier is None:
            return None
        features = self.vectorizer.transform([sentence])
        return str(self.classifier.predict(features)[0])

    def _predict_transformer(self, sentence: str) -> str | None:
        if self.model is None or self.tokenizer is None:
            return None
        inputs = self.tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
        if pred < len(self.labels):
            return self.labels[pred]
        return "None"

    def _vote_labels(self, sentence: str) -> str:
        votes: dict[str, int] = {}

        def add_vote(label: str | None, weight: int) -> None:
            if not label:
                return
            votes[label] = votes.get(label, 0) + weight

        add_vote(self._predict_local_classifier(sentence), 3)
        add_vote(self._predict_transformer(sentence), 2)
        add_vote(self._heuristic_label(sentence), 1)
        if not votes:
            return "None"
        return max(votes.items(), key=lambda item: (item[1], item[0] != "None"))[0]

    def _heuristic_label(self, sentence: str) -> str:
        text = sentence.lower()
        if any(k in text for k in ["held that", "therefore", "we hold", "ordered"]):
            return "Decision"
        if any(k in text for k in ["issue", "question for consideration", "whether"]):
            return "Issue"
        if any(k in text for k in ["petitioner", "appellant", "learned counsel for the petitioner"]):
            return "ArgumentPetitioner"
        if any(k in text for k in ["respondent", "state submits", "learned counsel for the respondent"]):
            return "ArgumentRespondent"
        if any(k in text for k in ["analysis", "considered", "reasoning", "in view of"]):
            return "Analysis"
        if any(k in text for k in ["facts", "brief facts", "factual matrix"]):
            return "Facts"
        return "None"

    def label_sentence(self, sentence: str) -> str:
        if not sentence.strip():
            return "None"

        if self.ensemble_mode:
            return self._vote_labels(sentence)

        local_label = self._predict_local_classifier(sentence)
        if local_label is not None:
            return local_label

        transformer_label = self._predict_transformer(sentence)
        if transformer_label is not None:
            return transformer_label

        return self._heuristic_label(sentence)

    def split_sentences(self, text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def segment_judgment(self, text: str) -> dict[str, list[str]]:
        segments = {
            "Facts": [],
            "Issue": [],
            "Decision": [],
            "Other": [],
            "_meta": {
                "model_loaded": self.model_loaded,
                "model_source": self.model_source,
            },
        }
        for sentence in self.split_sentences(text):
            label = self.label_sentence(sentence)
            if label == "Facts":
                segments["Facts"].append(sentence)
            elif label == "Issue":
                segments["Issue"].append(sentence)
            elif label == "Decision":
                segments["Decision"].append(sentence)
            else:
                segments["Other"].append(sentence)
        return segments
