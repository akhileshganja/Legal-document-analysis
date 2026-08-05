import os
from dataclasses import dataclass


@dataclass
class MultilingualGenerator:
    provider: str = "auto"  # auto | openai | local
    allow_model_download: bool = False
    model_name: str = "ai4bharat/indictrans2-en-indic-dist-200M"
    fallback_model_name: str = "facebook/nllb-200-distilled-600M"

    def __post_init__(self) -> None:
        self.primary_tokenizer = None
        self.primary_model = None
        self.fallback_tokenizer = None
        self.fallback_model = None
        self.active_provider = "fallback"
        self._load_model()

    def _load_model(self) -> None:
        if self.provider in {"auto", "openai"} and os.getenv("OPENAI_API_KEY"):
            self.active_provider = "openai"
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.primary_tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                local_files_only=not self.allow_model_download,
            )
            self.primary_model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                local_files_only=not self.allow_model_download,
            )
            self.primary_model.eval()
        except Exception:
            self.primary_tokenizer = None
            self.primary_model = None

        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.fallback_tokenizer = AutoTokenizer.from_pretrained(
                self.fallback_model_name,
                local_files_only=not self.allow_model_download,
            )
            self.fallback_model = AutoModelForSeq2SeqLM.from_pretrained(
                self.fallback_model_name,
                local_files_only=not self.allow_model_download,
            )
            self.fallback_model.eval()
        except Exception:
            self.fallback_tokenizer = None
            self.fallback_model = None

        if self.primary_model is not None or self.fallback_model is not None:
            self.active_provider = "local"
        elif self.provider in {"auto", "openai"} and os.getenv("OPENAI_API_KEY"):
            self.active_provider = "openai"
        else:
            self.active_provider = "fallback"

    def translate(self, text: str, target_lang: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        candidates = []
        if self.primary_model is not None and self.primary_tokenizer is not None:
            translated = self._translate_primary(text, target_lang)
            if translated:
                candidates.append(("primary", translated))
        if self.fallback_model is not None and self.fallback_tokenizer is not None:
            translated = self._translate_nllb(text, target_lang)
            if translated:
                candidates.append(("fallback", translated))
        if self.provider in {"auto", "openai"} and os.getenv("OPENAI_API_KEY"):
            try:
                translated = self._translate_openai(text, target_lang)
            except Exception:
                translated = ""
            if translated:
                candidates.append(("openai", translated))
        if not candidates:
            return f"[{target_lang} translation pending] {text}"
        return self._select_translation(candidates, target_lang)

    def _translate_primary(self, text: str, target_lang: str) -> str:
        prompt = f"<2{target_lang}> {text}"
        inputs = self.primary_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        output_ids = self.primary_model.generate(**inputs, max_new_tokens=256, do_sample=False)
        return self.primary_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def _translate_nllb(self, text: str, target_lang: str) -> str:
        src_lang = "eng_Latn"
        forced_map = {"hin_Deva": "hin_Deva", "tel_Telu": "tel_Telu"}
        tgt_lang = forced_map.get(target_lang, "hin_Deva")
        inputs = self.fallback_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            src_lang=src_lang,
        )
        forced_bos_token_id = self.fallback_tokenizer.convert_tokens_to_ids(tgt_lang)
        output_ids = self.fallback_model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=256,
            do_sample=False,
        )
        return self.fallback_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def _select_translation(self, candidates: list[tuple[str, str]], target_lang: str) -> str:
        best_text = candidates[0][1]
        best_score = float("-inf")
        for _, text in candidates:
            candidate = (text or "").strip()
            if not candidate:
                continue
            score = len(candidate)
            score += 40 * self._script_ratio(candidate, target_lang)
            if score > best_score:
                best_score = score
                best_text = candidate
        return best_text

    def _script_ratio(self, text: str, target_lang: str) -> float:
        if not text:
            return 0.0
        def in_range(ch: str) -> bool:
            code = ord(ch)
            if target_lang == "hin_Deva":
                return 0x0900 <= code <= 0x097F
            if target_lang == "tel_Telu":
                return 0x0C00 <= code <= 0x0C7F
            return ch.isalpha()
        matches = sum(1 for ch in text if in_range(ch))
        return matches / max(len(text), 1)

    def _translate_openai(self, text: str, target_lang: str) -> str:
        from openai import OpenAI

        lang_name = {"hin_Deva": "Hindi", "tel_Telu": "Telugu"}.get(target_lang, target_lang)
        client = OpenAI()
        response = client.responses.create(
            model="gpt-4o-mini",
            input=f"Translate the following text to {lang_name}. Return only the translation.\n\n{text}",
        )
        return response.output_text.strip()
