from dataclasses import dataclass
from pathlib import Path


@dataclass
class TTSGenerator:
    enabled: bool = False
    provider: str = "gtts"

    def synthesize(self, text: str, output_file: Path, lang: str = "en") -> str:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.enabled:
            return ""
        text = (text or "").strip()
        if not text:
            return ""

        if self.provider == "gtts":
            return self._synthesize_gtts(text, output_file, lang)
        return ""

    def _synthesize_gtts(self, text: str, output_file: Path, lang: str) -> str:
        try:
            from gtts import gTTS

            tts = gTTS(text=text[:4000], lang=lang)
            tts.save(str(output_file))
            return str(output_file)
        except Exception:
            return ""

    def supported_voices(self) -> dict[str, str]:
        return {
            "en": "gTTS English",
            "hi": "gTTS Hindi",
            "te": "gTTS Telugu",
        }
